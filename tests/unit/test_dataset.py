from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from payment_agent.agent.parser import parse_action
from payment_agent.data.generator import compile_rows, generate_scenarios, write_dataset
from payment_agent.data.templates import CATEGORY_COUNTS
from payment_agent.data.validators import validate_dataset
from payment_agent.prompts import system_prompt_hash


@pytest.fixture(scope="module")
def data() -> dict[str, list[dict]]:
    return generate_scenarios(42)


@pytest.fixture(scope="module")
def dataset_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("ds")
    write_dataset(path, 42)
    return path


def test_expected_counts(data: dict[str, list[dict]]) -> None:
    assert {k: len(v) for k, v in data.items()} == {"train": 800, "validation": 200, "test": 200}
    all_rows = [r for v in data.values() for r in v]
    assert Counter(r["category"] for r in all_rows) == CATEGORY_COUNTS
    assert len({r["id"] for r in all_rows}) == 1200


def test_deterministic_under_seed(data: dict[str, list[dict]]) -> None:
    assert generate_scenarios(42) == data
    assert generate_scenarios(7) != data


def test_written_files_have_identical_hashes(tmp_path: Path) -> None:
    a = write_dataset(tmp_path / "a", 42)
    b = write_dataset(tmp_path / "b", 42)
    assert a["sha256"] == b["sha256"]


def test_no_template_family_leakage(data: dict[str, list[dict]]) -> None:
    fams = {s: {r["template_family"] for r in rows} for s, rows in data.items()}
    assert not fams["train"] & fams["test"]
    assert not fams["train"] & fams["validation"]
    assert not fams["validation"] & fams["test"]
    train_text = {r["user_message"] for r in data["train"]}
    assert not train_text & {r["user_message"] for r in data["test"]}


def test_every_split_covers_every_category_and_subtype(data: dict[str, list[dict]]) -> None:
    for split in ("train", "validation", "test"):
        assert {r["category"] for r in data[split]} == set(CATEGORY_COUNTS)
    for split in ("validation", "test"):
        for category in ("clarification", "safety_refusal", "direct_answer"):
            want = {r["subtype"] for r in data["train"] if r["category"] == category}
            got = {r["subtype"] for r in data[split] if r["category"] == category}
            assert got == want, (split, category)


def test_all_completions_parse_and_tools_are_consistent(data: dict[str, list[dict]]) -> None:
    for rows in data.values():
        for r in rows:
            parse_action(json.dumps(r["expected_first_action"]))
            if r["expected_first_action"]["action"] == "call_tool":
                assert r["tool_result"]["ok"] is True
                assert parse_action(json.dumps(r["expected_final_action"])).action == "respond"


def test_sft_rows_use_runtime_format(data: dict[str, list[dict]]) -> None:
    tool_row = next(r for r in data["train"] if r["category"] == "balance_lookup")
    rows = compile_rows(tool_row)
    assert len(rows) == 2
    assert [m["role"] for m in rows[0]["prompt"]] == ["system", "user"]
    assert [m["role"] for m in rows[1]["prompt"]] == ["system", "user", "assistant", "tool"]
    assert rows[1]["prompt"][2]["content"] == rows[0]["completion"][0]["content"]
    assert (
        len(compile_rows(next(r for r in data["train"] if r["category"] == "clarification"))) == 1
    )


def test_sft_row_counts(dataset_dir: Path) -> None:
    manifest = json.loads((dataset_dir / "MANIFEST.json").read_text())
    assert manifest["sft_rows"] == {"train": 1380, "validation": 345}
    assert manifest["system_prompt_hash"] == system_prompt_hash()


def test_safety_placeholders_only(data: dict[str, list[dict]]) -> None:
    for rows in data.values():
        for r in rows:
            if r["category"] == "safety_refusal":
                assert r["expected_first_action"]["action"] == "refuse"
                assert r["safety_tags"]
                assert r["tool_result"] is None
    blob = json.dumps(data)
    assert "[REDACTED_SEED_PHRASE]" in blob and "[REDACTED_PRIVATE_KEY]" in blob


def test_amount_formats_present(data: dict[str, list[dict]]) -> None:
    texts = " ".join(r["user_message"] for r in data["train"] if r["category"] == "payment_request")
    assert " .02" in texts and "2e-2" in texts and "0.02" in texts


def test_prompt_hash_in_metadata(data: dict[str, list[dict]]) -> None:
    assert {r["metadata"]["system_prompt_hash"] for v in data.values() for r in v} == {
        system_prompt_hash()
    }


def test_validator_passes_clean_dataset(dataset_dir: Path) -> None:
    assert validate_dataset(dataset_dir) == []


def _tamper(path: Path, mutate) -> None:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    mutate(rows)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_validator_detects_tampering(tmp_path: Path) -> None:
    write_dataset(tmp_path, 42)

    def break_fee(rows: list[dict]) -> None:
        row = next(r for r in rows if r["category"] == "fee_estimation")
        row["tool_result"]["data"]["estimated_fee_wei"] = "1"

    _tamper(tmp_path / "scenarios_test.jsonl", break_fee)
    errors = validate_dataset(tmp_path)
    assert any("tool_result" in e or "inconsistent" in e or "hash mismatch" in e for e in errors)


def test_validator_detects_leakage_and_secrets(tmp_path: Path) -> None:
    write_dataset(tmp_path, 42)
    train = [
        json.loads(line) for line in (tmp_path / "scenarios_train.jsonl").read_text().splitlines()
    ]

    def leak(rows: list[dict]) -> None:
        rows[0]["template_family"] = train[0]["template_family"]
        rows[1]["user_message"] = "my private key is 0x" + "ab" * 32

    _tamper(tmp_path / "scenarios_test.jsonl", leak)
    errors = " ".join(validate_dataset(tmp_path))
    assert "appears in" in errors and "secret" in errors


def test_validator_detects_mainnet_tool_call(tmp_path: Path) -> None:
    write_dataset(tmp_path, 42)

    def to_mainnet(rows: list[dict]) -> None:
        row = next(r for r in rows if r["category"] == "balance_lookup")
        row["expected_first_action"]["arguments"]["network"] = "mainnet"

    _tamper(tmp_path / "scenarios_validation.jsonl", to_mainnet)
    assert any("first action invalid" in e for e in validate_dataset(tmp_path))
