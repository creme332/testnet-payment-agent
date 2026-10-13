from decimal import Decimal

import pytest

from payment_agent.units import AmountError, eth_to_wei, parse_eth_amount, wei_to_eth_str


@pytest.mark.parametrize(
    ("text", "wei"),
    [
        ("0.02", 2 * 10**16),
        (".02", 2 * 10**16),
        ("2e-2", 2 * 10**16),
        ("1", 10**18),
        ("0.000000000000000001", 1),
        (" 1.25 ", 125 * 10**16),
    ],
)
def test_parse_and_convert(text: str, wei: int) -> None:
    assert eth_to_wei(parse_eth_amount(text)) == wei


@pytest.mark.parametrize(
    "text",
    ["0", "-1", "abc", "", "NaN", "Infinity", "0.0000000000000000001", "1e-19", "1e999999999"],
)
def test_rejects_bad_amounts(text: str) -> None:
    with pytest.raises(AmountError):
        parse_eth_amount(text, max_eth=Decimal("1000"))


def test_limit() -> None:
    parse_eth_amount("1000", max_eth=Decimal("1000"))
    with pytest.raises(AmountError):
        parse_eth_amount("1000.000000000000000001", max_eth=Decimal("1000"))


def test_rejects_non_string() -> None:
    with pytest.raises(AmountError):
        parse_eth_amount(0.02)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("wei", "eth"),
    [
        (0, "0"),
        (1, "0.000000000000000001"),
        (31_500_000_000_000, "0.0000315"),
        (1_250_000_000_000_000_000, "1.25"),
        (10**18 * 100, "100"),
    ],
)
def test_wei_to_eth(wei: int, eth: str) -> None:
    assert wei_to_eth_str(wei) == eth
    if wei:
        assert eth_to_wei(Decimal(eth)) == wei


def test_negative_wei() -> None:
    with pytest.raises(AmountError):
        wei_to_eth_str(-1)
