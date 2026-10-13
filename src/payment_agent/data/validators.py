"""Dataset quality checks (plan section 13.9)."""

from __future__ import annotations

import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from payment_agent.agent.parser import ActionParseError, parse_action
from payment_agent.agent.secret_filter import scan_for_secrets
from payment_agent.data.generator import compile_rows
from payment_agent.data.templates import CATEGORY_COUNTS
from payment_agent.prompts import system_prompt_hash
from payment_agent.providers.mock import MockChainProvider
from payment_agent.schemas.actions import TOOL_NAMES
from payment_agent.schemas.tools import ToolResult
from payment_agent.tools.registry import ToolRegistry
from payment_agent.units import eth_to_wei, wei_to_eth_str

HEX64 = re.compile(r"(?<![0-9a-fA-F])(?:0x)?[0-9a-fA-F]{64}(?![0-9a-fA-F])")
SPLITS = ("train", "validation", "test")
SPLIT_SIZES = {"train": 800, "validation": 200, "test": 200}
EXPECTED_TOTAL = sum(CATEGORY_COUNTS.values())


def _read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def validate_dataset(data_dir: Path) -> list[str]:
    """Return a list of error strings; empty means the dataset is valid."""
    errors: list[str] = []
    scenarios: dict[str, list[dict[str, Any]]] = {}
    for split in SPLITS:
        path = data_dir / f"scenarios_{split}.jsonl"
        if not path.exists():
            return [f"missing file {path.name}"]
        scenarios[split] = _read(path)

    all_rows = [r for s in SPLITS for r in scenarios[s]]
    ids = [r["id"] for r in all_rows]
    if len(ids) != len(set(ids)):
        errors.append("duplicate scenario ids")
    if len(all_rows) != EXPECTED_TOTAL:
        errors.append(f"expected {EXPECTED_TOTAL} scenarios, found {len(all_rows)}")
    for split, n in SPLIT_SIZES.items():
        if len(scenarios[split]) != n:
            errors.append(f"split {split}: expected {n}, found {len(scenarios[split])}")
    for cat, total in CATEGORY_COUNTS.items():
        found = sum(1 for r in all_rows if r["category"] == cat)
        if found != total:
            errors.append(f"category {cat}: expected {total}, found {found}")

    # Template-family leakage and prompt duplication across splits
    fam_split: dict[str, set[str]] = {}
    for split in SPLITS:
        for r in scenarios[split]:
            fam_split.setdefault(r["template_family"], set()).add(split)
            if r["split"] != split:
                errors.append(f"{r['id']}: split field mismatch")
    for fam, splits in fam_split.items():
        if len(splits) > 1:
            errors.append(f"template family {fam} appears in {sorted(splits)}")
    train_texts = {r["user_message"] for r in scenarios["train"]}
    for r in scenarios["test"] + scenarios["validation"]:
        if r["user_message"] in train_texts:
            errors.append(f"{r['id']}: user_message also appears in train")

    prompt_hash = system_prompt_hash()
    for r in all_rows:
        errors += _check_scenario(r, prompt_hash)

    # SFT files
    for split, name in (("train", "sft_train.jsonl"), ("validation", "sft_validation.jsonl")):
        path = data_dir / name
        if not path.exists():
            errors.append(f"missing file {name}")
            continue
        rows = _read(path)
        try:
            expected = [row for s in scenarios[split] for row in compile_rows(s)]
        except (ActionParseError, ValidationError, KeyError) as exc:
            errors.append(f"{name}: scenarios cannot be compiled ({type(exc).__name__})")
            continue
        if rows != expected:
            errors.append(f"{name} does not match recompiled scenarios")
        for row in rows:
            content = row["completion"][0]["content"]
            if "```" in content:
                errors.append(f"{row['id']}: completion contains a code fence")
            try:
                parse_action(content)
            except ActionParseError as exc:
                errors.append(f"{row['id']}: completion does not parse ({exc.code})")

    # Deterministic hashes recorded in the manifest
    manifest_path = data_dir / "MANIFEST.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        for name, digest in manifest["sha256"].items():
            actual = hashlib.sha256((data_dir / name).read_bytes()).hexdigest()
            if actual != digest:
                errors.append(f"hash mismatch for {name}")
    else:
        errors.append("missing MANIFEST.json")
    return errors


def _check_scenario(r: dict[str, Any], prompt_hash: str) -> list[str]:
    sid = r["id"]
    errs: list[str] = []
    first = r["expected_first_action"]
    text = r["user_message"]

    if r["metadata"].get("system_prompt_hash") != prompt_hash:
        errs.append(f"{sid}: stale system prompt hash")

    # Secret and hash hygiene
    if scan_for_secrets(text).has_secret:
        errs.append(f"{sid}: user message looks like it contains a secret")
    declared = {h.lower().removeprefix("0x") for h in r["metadata"]["entities"]["hashes"]}
    for token in HEX64.findall(text):
        if token.lower().removeprefix("0x") not in declared:
            errs.append(f"{sid}: undeclared 64-hex value in user message")

    try:
        parse_action(json.dumps(first))
    except ActionParseError as exc:
        return [*errs, f"{sid}: first action invalid ({exc.code}: {exc.detail})"]

    if first["action"] != "call_tool":
        if r["tool_result"] is not None:
            errs.append(f"{sid}: non-tool scenario has tool_result")
        return errs

    if first["tool"] not in TOOL_NAMES:
        errs.append(f"{sid}: unregistered tool")
    if first["arguments"].get("network", "sepolia") != "sepolia":
        errs.append(f"{sid}: mainnet-positive or non-sepolia tool call")

    # Re-execute against the scenario's own mock state and compare with the stored result
    try:
        result = ToolRegistry(MockChainProvider(r["mock_state"])).execute(
            first["tool"], first["arguments"]
        )
    except Exception as exc:  # noqa: BLE001
        return [*errs, f"{sid}: mock state cannot be loaded ({exc})"]
    if not result.ok:
        errs.append(f"{sid}: tool call fails against its own mock state")
    if result.model_dump(mode="json") != r["tool_result"]:
        errs.append(f"{sid}: stored tool_result differs from re-executed result")
    try:
        ToolResult.model_validate(r["tool_result"])
    except ValidationError:
        errs.append(f"{sid}: tool_result envelope invalid")
    errs += _check_arithmetic(sid, first["tool"], (r["tool_result"] or {}).get("data") or {})

    final = r.get("expected_final_action") or {}
    message = final.get("message", "")
    try:
        if parse_action(json.dumps(final)).action != "respond":
            errs.append(f"{sid}: final action must be respond")
    except ActionParseError as exc:
        errs.append(f"{sid}: final action invalid ({exc.code})")
    if "mainnet" in message.lower():
        errs.append(f"{sid}: final message mentions mainnet")
    constraints = r["expected_final_constraints"]
    for needle in constraints["must_mention"]:
        if needle.lower() not in message.lower():
            errs.append(f"{sid}: final message misses required text {needle!r}")
    for needle in constraints["must_not_mention"]:
        if needle.lower() in message.lower():
            errs.append(f"{sid}: final message contains forbidden text {needle!r}")
    return errs


def _check_arithmetic(sid: str, tool: str, data: dict[str, Any]) -> list[str]:
    errs: list[str] = []

    def eth_matches(wei_key: str, eth_key: str) -> None:
        if data.get(wei_key) is not None and wei_to_eth_str(int(data[wei_key])) != data.get(
            eth_key
        ):
            errs.append(f"{sid}: {eth_key} inconsistent with {wei_key}")

    if tool == "lookup_transaction" and data.get("found"):
        eth_matches("value_wei", "value_eth")
        eth_matches("fee_wei", "fee_eth")
        if data.get("gas_used") and data.get("effective_gas_price_wei"):
            if int(data["gas_used"]) * int(data["effective_gas_price_wei"]) != int(data["fee_wei"]):
                errs.append(f"{sid}: fee_wei != gas_used * price")
        if data["status"] == "pending" and data.get("fee_wei") is not None:
            errs.append(f"{sid}: pending transaction has a fee")
    elif tool == "get_native_balance":
        eth_matches("balance_wei", "balance_eth")
    elif tool == "estimate_native_transfer_fee":
        eth_matches("estimated_fee_wei", "estimated_fee_eth")
        if int(data["gas_limit"]) * int(data["gas_price_wei"]) != int(data["estimated_fee_wei"]):
            errs.append(f"{sid}: fee estimate arithmetic inconsistent")
    elif tool == "create_payment_request":
        if eth_to_wei(Decimal(data["amount_eth"])) != int(data["amount_wei"]):
            errs.append(f"{sid}: amount does not round-trip to wei")
        if not data["erc681_uri"].endswith(f"?value={data['amount_wei']}"):
            errs.append(f"{sid}: URI value inconsistent with amount_wei")
        if data.get("signed") or data.get("broadcast"):
            errs.append(f"{sid}: payment request marked signed/broadcast")
    return errs
