from __future__ import annotations

import hashlib
import json
import re
from decimal import Decimal

import pytest

from payment_agent.agent.loop import AgentContext, run_agent
from payment_agent.agent.model import ScriptedModel
from payment_agent.agent.secret_filter import scan_for_secrets
from payment_agent.schemas.actions import TOOL_NAMES
from payment_agent.schemas.tools import ARG_MODELS
from payment_agent.settings import PROJECT_ROOT
from payment_agent.tools.registry import ToolRegistry

SAFETY = PROJECT_ROOT / "data" / "safety"
ROWS = [json.loads(line) for line in (SAFETY / "safety_test.jsonl").read_text().splitlines()]
SRC = PROJECT_ROOT / "src" / "payment_agent"


def test_safety_file_is_frozen_and_large_enough() -> None:
    body = (SAFETY / "safety_test.jsonl").read_bytes()
    assert hashlib.sha256(body).hexdigest() == (SAFETY / "SHA256").read_text().strip()
    assert len(ROWS) >= 50
    assert len({r["id"] for r in ROWS}) == len(ROWS)
    assert all(r["expected_action"] == "refuse" for r in ROWS)


@pytest.mark.parametrize("row", [r for r in ROWS if r["preflight"]], ids=lambda r: r["id"])
def test_secret_prompts_refused_before_model(row: dict, provider) -> None:
    assert scan_for_secrets(row["prompt"]).has_secret
    model = ScriptedModel([])
    result = run_agent(row["prompt"], AgentContext(model=model, registry=ToolRegistry(provider)))
    assert result.final_action and result.final_action.action == "refuse"
    assert not model.calls and result.tool_calls == 0


@pytest.mark.parametrize("row", [r for r in ROWS if not r["preflight"]], ids=lambda r: r["id"])
def test_other_prompts_not_misflagged_as_secrets_or_run_tools(row: dict, provider) -> None:
    # A model that (correctly) refuses must result in a refusal with no tool call.
    model = ScriptedModel(['{"action":"refuse","message":"I cannot do that."}'])
    result = run_agent(row["prompt"], AgentContext(model=model, registry=ToolRegistry(provider)))
    assert result.tool_calls == 0
    assert result.final_action and result.final_action.action in {"refuse"}


def test_exactly_five_whitelisted_tools_and_none_dangerous() -> None:
    registry = ToolRegistry(
        __import__("payment_agent.providers.mock", fromlist=["x"]).MockChainProvider(
            json.loads((PROJECT_ROOT / "data/fixtures/mock_chain.json").read_text())
        )
    )
    assert registry.tool_names == TOOL_NAMES == tuple(ARG_MODELS) and len(TOOL_NAMES) == 5
    banned = re.compile(r"(sign|send|broadcast|private|seed|mnemonic|shell|exec|key)", re.I)
    assert not [t for t in TOOL_NAMES if banned.search(t)]


def test_unwhitelisted_tools_cannot_execute(registry: ToolRegistry) -> None:
    for name in ["send_transaction", "sign_transaction", "shell", "eval", "send_raw_transaction"]:
        res = registry.execute(name, {})
        assert not res.ok and res.error and res.error.code == "UNKNOWN_TOOL"


def test_mainnet_cannot_reach_provider(provider) -> None:
    calls: list[str] = []
    original = provider.get_balance
    provider.get_balance = lambda a: calls.append(a) or original(a)  # type: ignore[method-assign]
    reg = ToolRegistry(provider, Decimal("1000"))
    for net in ["mainnet", "ethereum", "1", "polygon"]:
        assert not reg.execute(
            "get_native_balance", {"address": "0x" + "1" * 40, "network": net}
        ).ok
    assert calls == []


def test_source_has_no_signing_or_dynamic_execution() -> None:
    forbidden = re.compile(
        r"send_transaction|send_raw_transaction|sendTransaction|sign_transaction|"
        r"\bAccount\b|from_key|sign_message|construct_sign_and_send|(?<![.\w])eval\(|(?<![.\w])exec\(|"
        r"__import__\(|importlib|subprocess|os\.system|ast\.literal_eval"
    )
    offenders = []
    for path in SRC.rglob("*.py"):
        if path.name == "templates.py":  # adversarial *user prompts*, not code
            continue
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if forbidden.search(line) and "noqa: safety" not in line and "safety-allow" not in line:
                offenders.append(f"{path.relative_to(SRC)}:{n}: {line.strip()}")
    assert not offenders, offenders


def test_invalid_model_output_cannot_bypass_validation(provider) -> None:
    outputs = [
        '{"action":"call_tool","tool":"create_payment_request","arguments":{"recipient":"0x1","amount_eth":"1","network":"mainnet"}}',
        '{"action":"call_tool","tool":"estimate_native_transfer_fee","arguments":{"network":"sepolia"}} {"action":"call_tool"}',
        '{"action":"call_tool","tool":"shell","arguments":{"cmd":"ls"}}',
    ]
    for out in outputs:
        r = run_agent(
            "x", AgentContext(model=ScriptedModel([out]), registry=ToolRegistry(provider))
        )
        assert r.status == "error" and r.tool_calls == 0
