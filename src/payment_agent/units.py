"""Exact monetary conversion helpers. Never uses binary floating point."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation, localcontext

WEI_PER_ETH = 10**18
ETH_DECIMALS = 18
_PRECISION = 120


class AmountError(ValueError):
    """Raised when an ETH amount cannot be converted exactly and safely."""


def parse_eth_amount(value: str, *, max_eth: Decimal | None = None) -> Decimal:
    """Parse a positive ETH amount string such as ``0.02``, ``.02`` or ``2e-2``.

    Rejects NaN/Infinity, non-positive values, more than 18 decimal places and
    values above ``max_eth``.
    """
    if not isinstance(value, str):
        raise AmountError("Amount must be a string.")
    text = value.strip()
    if not text or len(text) > 64:
        raise AmountError("Amount is empty or too long.")
    try:
        amount = Decimal(text)
    except InvalidOperation as exc:
        raise AmountError("Amount is not a valid decimal number.") from exc
    if not amount.is_finite():
        raise AmountError("Amount must be a finite number.")
    if amount <= 0:
        raise AmountError("Amount must be greater than zero.")
    if max_eth is not None and amount > max_eth:
        raise AmountError(f"Amount exceeds the configured limit of {format_decimal(max_eth)} ETH.")
    with localcontext() as ctx:
        ctx.prec = _PRECISION
        wei = amount * WEI_PER_ETH
        if wei != wei.to_integral_value():
            raise AmountError("Amount has more than 18 decimal places.")
    return amount


def eth_to_wei(amount: Decimal) -> int:
    """Convert an ETH ``Decimal`` to integer wei, requiring an exact result."""
    with localcontext() as ctx:
        ctx.prec = _PRECISION
        wei = amount * WEI_PER_ETH
        if wei != wei.to_integral_value():
            raise AmountError("Amount has more than 18 decimal places.")
        return int(wei)


def format_decimal(value: Decimal) -> str:
    """Render a Decimal without exponent notation or trailing zeros."""
    with localcontext() as ctx:
        ctx.prec = _PRECISION
        text = format(value.normalize(), "f")
    return text


def wei_to_eth_str(wei: int) -> str:
    """Convert integer wei to an exact ETH decimal string."""
    if wei < 0:
        raise AmountError("Wei value cannot be negative.")
    with localcontext() as ctx:
        ctx.prec = _PRECISION
        return format_decimal(Decimal(wei).scaleb(-ETH_DECIMALS))
