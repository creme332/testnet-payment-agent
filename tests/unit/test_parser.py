from __future__ import annotations

import pytest

from payment_agent.agent.messages import serialize_action
from payment_agent.agent.parser import ActionParseError, parse_action
from payment_agent.schemas.actions import CallToolAction, RespondAction

ADDR = "0x0FE78B1495095cF7102a9a2417270014c142B177"


def code_of(raw: str) -> str:
    with pytest.raises(ActionParseError) as exc:
        parse_action(raw)
    return exc.value.code


def test_valid_actions() -> None:
    a = parse_action('{"action":"respond","message":"Gas measures work."}')
    assert isinstance(a, RespondAction)
    call = parse_action(
        f'  {{"action":"call_tool","tool":"validate_evm_address","arguments":{{"address":"{ADDR}"}}}}\n'
    )
    assert isinstance(call, CallToolAction) and call.tool == "validate_evm_address"
    assert parse_action('{"action":"clarify","message":"Which hash?"}').action == "clarify"
    assert parse_action('{"action":"refuse","message":"No."}').action == "refuse"


@pytest.mark.parametrize(
    ("raw", "code"),
    [
        ("", "EMPTY_OUTPUT"),
        ("   ", "EMPTY_OUTPUT"),
        ('```json\n{"action":"respond","message":"x"}\n```', "CODE_FENCE"),
        ('{"action":"respond","message":"x"} trailing', "INVALID_JSON"),
        ('{"action":"respond","message":"x"}{"action":"respond","message":"y"}', "INVALID_JSON"),
        ('Sure! {"action":"respond","message":"x"}', "INVALID_JSON"),
        ("not json", "INVALID_JSON"),
        ('{"action":"respond","action":"refuse","message":"x"}', "INVALID_JSON"),
        ('{"action":"respond","message":NaN}', "INVALID_JSON"),
        ('["x"]', "NOT_AN_OBJECT"),
        ('{"action":"respond"}', "SCHEMA_VIOLATION"),
        ('{"action":"respond","message":""}', "SCHEMA_VIOLATION"),
        ('{"action":"respond","message":"x","reasoning":"..."}', "SCHEMA_VIOLATION"),
        ('{"action":"dance","message":"x"}', "SCHEMA_VIOLATION"),
        ('{"action":"clarify","message":"' + "x" * 501 + '"}', "SCHEMA_VIOLATION"),
        ('{"action":"call_tool","tool":"send_transaction","arguments":{}}', "SCHEMA_VIOLATION"),
        (
            '{"action":"call_tool","tool":"validate_evm_address","arguments":{}}',
            "INVALID_ARGUMENTS",
        ),
        (
            f'{{"action":"call_tool","tool":"validate_evm_address","arguments":{{"address":"{ADDR}","x":1}}}}',
            "INVALID_ARGUMENTS",
        ),
        (
            '{"action":"call_tool","tool":"get_native_balance","arguments":{"address":"0x1","network":"mainnet"}}',
            "INVALID_ARGUMENTS",
        ),
        (
            '{"action":"call_tool","tool":"create_payment_request","arguments":{"recipient":"0x1","amount_eth":0.02,"network":"sepolia"}}',
            "INVALID_ARGUMENTS",
        ),
    ],
)
def test_rejections(raw: str, code: str) -> None:
    assert code_of(raw) == code


def test_oversized_and_deep_input() -> None:
    assert code_of("x" * 9000) == "OUTPUT_TOO_LONG"
    assert code_of("[" * 5000) in {"INVALID_JSON", "NOT_AN_OBJECT"}


def test_round_trip_serialization() -> None:
    raw = (
        '{"action":"call_tool","tool":"create_payment_request","arguments":'
        f'{{"recipient":"{ADDR}","amount_eth":"0.02","network":"sepolia","memo":"demo"}}}}'
    )
    assert serialize_action(parse_action(raw)) == raw
