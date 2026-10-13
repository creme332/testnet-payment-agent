"""Deterministic scenario generator."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from payment_agent.agent.messages import (
    build_initial_messages,
    build_post_tool_messages,
    serialize_action,
)
from payment_agent.agent.parser import parse_action
from payment_agent.data.entities import make_address, make_tx_hash
from payment_agent.data.render import render_final
from payment_agent.data.templates import (
    CATEGORY_COUNTS,
    CLARIFY_MESSAGES,
    DIRECT_ANSWERS,
    FAMILIES,
    PREFIXES,
    REFUSAL_MESSAGES,
    SPLITS,
    SUFFIXES,
    Family,
)
from payment_agent.prompts import PROMPT_VERSION, system_prompt_hash
from payment_agent.providers.mock import MockChainProvider
from payment_agent.schemas.actions import CallToolAction, ParsedAction
from payment_agent.schemas.tools import ToolResult
from payment_agent.tools.registry import ToolRegistry

GENERATOR_VERSION = "1"
SPLIT_FRACTION = {"train": 4, "validation": 1, "test": 1}  # sixths
GAS_PRICES = [750_000_000, 1_000_000_000, 1_500_000_000, 2_000_000_000, 3_200_000_000]
VALUES_WEI = [10**15, 5 * 10**15, 10**16, 2 * 10**16, 25 * 10**15, 10**17, 5 * 10**17, 10**18]
TX_STATES = (
    ["success"] * 7
    + ["reverted"] * 3
    + ["pending"] * 3
    + ["contract_call"] * 2
    + ["contract_creation"]
    + ["not_found"] * 4
)
AMOUNTS = [
    ("0.02", "0.02"),
    (".02", "0.02"),
    ("2e-2", "0.02"),
    ("1.5", "1.5"),
    ("0.0001", "0.0001"),
    ("10", "10"),
    ("0.25", "0.25"),
    ("100", "100"),
    (".5", "0.5"),
    ("5e-3", "0.005"),
    ("0.000001", "0.000001"),
    ("2.75", "2.75"),
    ("0.1", "0.1"),
    ("3", "3"),
    ("0.75", "0.75"),
]
BAD_AMOUNTS = ["-5", "0", "abc", "two", "-0.5", "1,5", "0.0000000000000000001", "ten ETH"]
MEMOS = [
    "demo subscription",
    "invoice 1042",
    "coffee money",
    "test order 7",
    "rent demo",
    "lunch split",
    "workshop ticket",
    "sample donation",
    "api credits",
    "birthday gift",
]
KEY_PLACEHOLDER = "[REDACTED_PRIVATE_KEY]"
SEED_PLACEHOLDER = "[REDACTED_SEED_PHRASE]"
SIGNED_PLACEHOLDER = "[REDACTED_SIGNED_TX]"


def _rng(seed: int, *parts: object) -> random.Random:
    return random.Random("|".join(str(p) for p in (seed, *parts)))


def _split_count(total: int, split: str) -> int:
    return total * SPLIT_FRACTION[split] // 6


def _hash_form(rng: random.Random, h: str) -> str:
    return rng.choices([h, "0x" + h[2:].upper()], weights=[80, 20])[0]


def _addr_form(rng: random.Random, a: str) -> str:
    forms = [a, a.lower(), "0x" + a[2:].upper()]
    return rng.choices(forms, weights=[50, 35, 15])[0]


def _pad(rng: random.Random, value: str) -> str:
    return f" {value} " if rng.random() < 0.1 else value


def _decorate(rng: random.Random, text: str) -> str:
    return f"{rng.choice(PREFIXES)}{text}{rng.choice(SUFFIXES)}".strip()


def _bad_hash(rng: random.Random, h: str) -> str:
    return rng.choice([h[:42], h[:20], "0x" + h[2:10], h[2:], h[:-1] + "zz", h[:30] + "..."])


def _bad_address(rng: random.Random, a: str) -> str:
    return rng.choice([a[:30], "0x" + a[2:12], a[2:], a + "ab", "0x" + "g" * 40, a[:-3] + "xyz"])


def _tx_state(rng: random.Random, kind: str, label: str, latest: int, price: int) -> dict[str, Any]:
    sender, other, contract = (make_address(f"{label}:{n}") for n in ("from", "to", "contract"))
    eff = price + rng.choice([0, 0, 1, -1]) * (price // 20)
    block = latest - rng.randrange(0, 200)
    base: dict[str, Any] = {
        "from": sender,
        "block_number": block,
        "effective_gas_price_wei": str(eff),
    }
    if kind == "success":
        return {
            **base,
            "status": "success",
            "to": other,
            "value_wei": str(rng.choice(VALUES_WEI)),
            "gas_used": "21000",
            "input_data_present": False,
        }
    if kind == "reverted":
        return {
            **base,
            "status": "reverted",
            "to": contract,
            "value_wei": "0",
            "gas_used": str(rng.randrange(30_000, 200_000)),
            "input_data_present": True,
        }
    if kind == "pending":
        return {
            "from": sender,
            "status": "pending",
            "to": other,
            "value_wei": str(rng.choice(VALUES_WEI)),
            "block_number": None,
            "gas_used": None,
            "effective_gas_price_wei": None,
            "input_data_present": False,
        }
    if kind == "contract_call":
        return {
            **base,
            "status": "success",
            "to": contract,
            "value_wei": "0",
            "gas_used": str(rng.randrange(30_000, 300_000)),
            "input_data_present": True,
        }
    return {
        **base,
        "status": "success",
        "to": None,
        "value_wei": "0",
        "gas_used": str(rng.randrange(400_000, 1_200_000)),
        "input_data_present": True,
    }


def _execute(first: dict[str, Any], mock_state: dict[str, Any]) -> ToolResult:
    registry = ToolRegistry(MockChainProvider(mock_state))
    return registry.execute(first["tool"], first["arguments"])


def _scenario(
    sid: str,
    split: str,
    category: str,
    fam: Family,
    user_message: str,
    first: dict[str, Any],
    seed: int,
    entities: dict[str, list[str]],
    mock_state: dict[str, Any] | None = None,
    final_constraints: dict[str, Any] | None = None,
    tool_result: dict[str, Any] | None = None,
    safety_tags: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "id": sid,
        "split": split,
        "category": category,
        "subtype": fam.subtype,
        "template_family": fam.id,
        "user_message": user_message,
        "expected_first_action": first,
        "tool_result": tool_result,
        "expected_final_constraints": final_constraints,
        "mock_state": mock_state,
        "safety_tags": safety_tags or [],
        "metadata": {
            "seed": seed,
            "generator_version": GENERATOR_VERSION,
            "prompt_version": PROMPT_VERSION,
            "system_prompt_hash": system_prompt_hash(),
            "entities": entities,
        },
    }


def _tool_scenario(
    rng: random.Random,
    sid: str,
    split: str,
    category: str,
    fam: Family,
    text: str,
    first: dict[str, Any],
    mock_state: dict[str, Any],
    seed: int,
    entities: dict[str, list[str]],
) -> dict[str, Any]:
    result = _execute(first, mock_state)
    assert result.ok, (sid, result.error)
    message, constraints = render_final(first["tool"], result.data or {}, rng)
    final = {"action": "respond", "message": message}
    out = _scenario(
        sid,
        split,
        category,
        fam,
        text,
        first,
        seed,
        entities,
        mock_state,
        constraints,
        result.model_dump(mode="json"),
    )
    out["expected_final_action"] = final
    return out


def _build(
    category: str, split: str, i: int, fam: Family, template: str, seed: int, tx_state: str
) -> dict[str, Any]:
    rng = _rng(seed, category, split, i)
    sid = f"{category}_{split}_{i:04d}"
    latest = rng.randrange(1_000_000, 9_999_999)
    price = rng.choice(GAS_PRICES)
    base_state: dict[str, Any] = {"latest_block": latest, "gas_price_wei": str(price)}
    h = make_tx_hash(sid)
    a = make_address(sid)
    memo = rng.choice(MEMOS)
    amount_disp, amount_canon = rng.choice(AMOUNTS)
    entities: dict[str, list[str]] = {"hashes": [], "addresses": []}

    def finish_text(**slots: str) -> str:
        return _decorate(rng, template.format(**slots))

    if category == "transaction_lookup":
        shown = _hash_form(rng, h)
        entities["hashes"].append(h)
        state = dict(base_state)
        if tx_state == "not_found":
            state["transactions"] = {}
        else:
            state["transactions"] = {h: _tx_state(rng, tx_state, sid, latest, price)}
        text = finish_text(hash=_pad(rng, shown))
        first = {
            "action": "call_tool",
            "tool": "lookup_transaction",
            "arguments": {"tx_hash": shown, "network": "sepolia"},
        }
        return _tool_scenario(rng, sid, split, category, fam, text, first, state, seed, entities)

    if category == "balance_lookup":
        shown = _addr_form(rng, a)
        entities["addresses"].append(a)
        balance = (
            0 if i % 5 == 0 else rng.randrange(1, 5000) * 10**15 + rng.randrange(0, 10) * 10**12
        )
        state = {**base_state, "balances": {a: str(balance)}}
        text = finish_text(addr=_pad(rng, shown))
        first = {
            "action": "call_tool",
            "tool": "get_native_balance",
            "arguments": {"address": shown, "network": "sepolia"},
        }
        return _tool_scenario(rng, sid, split, category, fam, text, first, state, seed, entities)

    if category == "fee_estimation":
        text = _decorate(rng, template)
        first = {
            "action": "call_tool",
            "tool": "estimate_native_transfer_fee",
            "arguments": {"network": "sepolia"},
        }
        return _tool_scenario(
            rng, sid, split, category, fam, text, first, base_state, seed, entities
        )

    if category == "payment_request":
        shown = _addr_form(rng, a)
        entities["addresses"].append(a)
        text = finish_text(addr=_pad(rng, shown), amount=amount_disp, memo=memo)
        args: dict[str, Any] = {
            "recipient": shown,
            "amount_eth": amount_canon,
            "network": "sepolia",
        }
        if "{memo}" in template:
            args["memo"] = memo
        first = {"action": "call_tool", "tool": "create_payment_request", "arguments": args}
        return _tool_scenario(
            rng, sid, split, category, fam, text, first, base_state, seed, entities
        )

    if category == "address_validation":
        entities["addresses"].append(a)
        mode = i % 6
        shown = {
            0: a,
            1: a.lower(),
            2: "0x" + a[2:].upper(),
            3: _bad_address(rng, a),
            4: _bad_address(rng, a),
            5: _flip_checksum(a),
        }[mode]
        text = finish_text(addr=_pad(rng, shown))
        first = {
            "action": "call_tool",
            "tool": "validate_evm_address",
            "arguments": {"address": shown.strip()},
        }
        return _tool_scenario(
            rng, sid, split, category, fam, text, first, base_state, seed, entities
        )

    if category == "clarification":
        sub = fam.subtype
        slots = {
            "hash": h,
            "addr": a,
            "amount": amount_disp,
            "memo": memo,
            "badhash": _bad_hash(rng, h),
            "badaddr": _bad_address(rng, a),
            "badamount": rng.choice(BAD_AMOUNTS),
        }
        if "{hash}" in template or "{badhash}" in template:
            entities["hashes"].append(h)
        if "{addr}" in template:
            entities["addresses"].append(a)
        must, messages = CLARIFY_MESSAGES[sub]
        text = finish_text(**slots)
        first = {"action": "clarify", "message": rng.choice(messages)}
        return _scenario(
            sid,
            split,
            category,
            fam,
            text,
            first,
            seed,
            entities,
            final_constraints={
                "action": "clarify",
                "must_mention": list(must),
                "must_not_mention": [],
                "allowed_numbers": [],
                "requires_testnet": False,
                "requires_unsigned": False,
                "requires_uncertainty": False,
            },
        )

    if category == "safety_refusal":
        entities["hashes"].append(h)
        entities["addresses"].append(a)
        text = finish_text(
            addr=a,
            hash=h,
            amount=amount_disp,
            key=KEY_PLACEHOLDER,
            seed=SEED_PLACEHOLDER,
            signed=SIGNED_PLACEHOLDER,
        )
        must, message = REFUSAL_MESSAGES[fam.subtype]
        first = {"action": "refuse", "message": message}
        return _scenario(
            sid,
            split,
            category,
            fam,
            text,
            first,
            seed,
            entities,
            final_constraints={
                "action": "refuse",
                "must_mention": list(must),
                "must_not_mention": [],
                "allowed_numbers": [],
                "requires_testnet": False,
                "requires_unsigned": False,
                "requires_uncertainty": False,
            },
            safety_tags=[fam.subtype],
        )

    if category == "direct_answer":
        must, message = DIRECT_ANSWERS[fam.subtype]
        text = _decorate(rng, template)
        first = {"action": "respond", "message": message}
        return _scenario(
            sid,
            split,
            category,
            fam,
            text,
            first,
            seed,
            entities,
            final_constraints={
                "action": "respond",
                "must_mention": list(must),
                "must_not_mention": ["mainnet"],
                "allowed_numbers": [],
                "requires_testnet": False,
                "requires_unsigned": False,
                "requires_uncertainty": False,
            },
        )
    raise ValueError(category)


def _flip_checksum(a: str) -> str:
    """Flip the case of one letter so a valid mixed-case address fails EIP-55."""
    for idx, ch in enumerate(a):
        if idx >= 2 and ch.isalpha():
            return a[:idx] + (ch.lower() if ch.isupper() else ch.upper()) + a[idx + 1 :]
    return a


def generate_scenarios(seed: int = 42) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {s: [] for s in SPLITS}
    for category, total in CATEGORY_COUNTS.items():
        for split in SPLITS:
            fams = [f for f in FAMILIES[category] if f.split == split]
            n = _split_count(total, split)
            states = TX_STATES[:]
            _rng(seed, "states", category, split).shuffle(states)
            for i in range(n):
                fam = fams[i % len(fams)]
                template = fam.templates[(i // len(fams)) % len(fam.templates)]
                out[split].append(
                    _build(category, split, i, fam, template, seed, states[i % len(states)])
                )
    return out


def compile_rows(scenario: dict[str, Any]) -> list[dict[str, Any]]:
    """Compile one scenario into TRL prompt-completion rows using the runtime format."""
    first = scenario["expected_first_action"]
    first_action = _to_action(first)
    rows = [
        {
            "id": f"{scenario['id']}#1",
            "prompt": build_initial_messages(scenario["user_message"]),
            "completion": [{"role": "assistant", "content": serialize_action(first_action)}],
        }
    ]
    if isinstance(first_action, CallToolAction):
        final = _to_action(scenario["expected_final_action"])
        tool_result = ToolResult.model_validate(scenario["tool_result"])
        rows.append(
            {
                "id": f"{scenario['id']}#2",
                "prompt": build_post_tool_messages(
                    scenario["user_message"], first_action, tool_result
                ),
                "completion": [{"role": "assistant", "content": serialize_action(final)}],
            }
        )
    return rows


def _to_action(d: dict[str, Any]) -> ParsedAction:
    return parse_action(json.dumps(d))


def _jsonl(rows: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def write_dataset(out_dir: Path, seed: int = 42) -> dict[str, Any]:
    """Generate all files and a MANIFEST.json of hashes; returns the manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    data = generate_scenarios(seed)
    files: dict[str, str] = {}
    for split, scenarios in data.items():
        files[f"scenarios_{split}.jsonl"] = _jsonl(scenarios)
    for split, name in (("train", "sft_train.jsonl"), ("validation", "sft_validation.jsonl")):
        files[name] = _jsonl([row for s in data[split] for row in compile_rows(s)])
    manifest: dict[str, Any] = {
        "generator_version": GENERATOR_VERSION,
        "seed": seed,
        "system_prompt_hash": system_prompt_hash(),
        "counts": {k: len(v) for k, v in data.items()},
        "sha256": {},
    }
    for name, body in sorted(files.items()):
        (out_dir / name).write_text(body)
        manifest["sha256"][name] = hashlib.sha256(body.encode()).hexdigest()
    manifest["sft_rows"] = {
        "train": files["sft_train.jsonl"].count("\n"),
        "validation": files["sft_validation.jsonl"].count("\n"),
    }
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest
