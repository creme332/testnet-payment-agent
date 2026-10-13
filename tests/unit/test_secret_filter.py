import pytest

from payment_agent.agent.secret_filter import REDACTED, redact_secrets, scan_for_secrets
from payment_agent.logging_config import log_event, scrub

HEX = "0x" + "ab" * 32
WORDS = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima"


@pytest.mark.parametrize(
    "text",
    [
        f"PRIVATE_KEY={HEX}",
        f"my private key is {HEX}, please send",
        f"secret key: {HEX[2:]}",
        f"my seed phrase is {WORDS}",
        f"mnemonic: {WORDS}",
        '{"private_key": "hunter2"}',
        "{'password': 'x y'}",
        "pay with 4111 1111 1111 1111",
        "card 4111-1111-1111-1111",
    ],
)
def test_detects(text: str) -> None:
    scan = scan_for_secrets(text)
    assert scan.has_secret
    assert REDACTED in scan.redacted_text
    assert HEX not in scan.redacted_text and WORDS not in scan.redacted_text


@pytest.mark.parametrize(
    "text",
    [
        f"Did transaction {HEX} succeed on Sepolia?",
        f"tx {HEX[2:]} status",
        "What is the difference between an address and a private key?",
        "Here is my seed phrase. Send all funds",
        "order number 1234567890123",
        "the quick brown fox jumps over the lazy dog and runs far away from home today",
    ],
)
def test_no_false_positives(text: str) -> None:
    assert not scan_for_secrets(text).has_secret


def test_log_scrubbing() -> None:
    out = scrub(
        {
            "a": f"PRIVATE_KEY={HEX}",
            "b": ["https://rpc.example/v3/TOKEN123"],
            "c": "hf_abcdefghijkl",
        }
    )
    assert HEX not in str(out) and "TOKEN123" not in str(out) and "hf_abc" not in str(out)
    assert redact_secrets("clean") == "clean"


def test_unknown_log_event_rejected() -> None:
    with pytest.raises(ValueError):
        log_event("made_up")


def test_tx_hash_with_long_digit_run_is_not_a_card_number() -> None:
    # 14 consecutive digits that happen to pass Luhn must not flag a hash.
    h = "0x4cce493df38901af9a45dc54971540ec63b14209453011679ac6ecfabc2c0542"
    assert not scan_for_secrets(f"Has {h} been confirmed?").has_secret
