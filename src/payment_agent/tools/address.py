"""validate_evm_address, plus the shared address checker."""

from __future__ import annotations

import re

from web3 import Web3

from payment_agent.schemas.tools import AddressData, ToolResult, ValidateAddressArgs

_HEX40 = re.compile(r"^0x[0-9a-fA-F]{40}$")


def check_address(raw: str) -> AddressData:
    """Validate an address without inferring or repairing anything."""
    text = raw.strip()
    if not text.startswith(("0x", "0X")) or text[:2] != "0x":
        return AddressData(
            valid=False,
            normalized_address=None,
            input_was_checksum_valid=None,
            reason="Address must start with 0x.",
        )
    if not _HEX40.match(text):
        return AddressData(
            valid=False,
            normalized_address=None,
            input_was_checksum_valid=None,
            reason="Address must contain 40 hexadecimal characters after 0x.",
        )
    body = text[2:]
    has_lower = any(c.islower() for c in body)
    has_upper = any(c.isupper() for c in body)
    if has_lower and has_upper:
        if not Web3.is_checksum_address(text):
            return AddressData(
                valid=False,
                normalized_address=None,
                input_was_checksum_valid=False,
                reason="Mixed-case address fails the EIP-55 checksum; it may contain a typo.",
            )
        return AddressData(
            valid=True,
            normalized_address=Web3.to_checksum_address(text),
            input_was_checksum_valid=True,
        )
    # Single-case input carries no checksum to verify.
    return AddressData(
        valid=True,
        normalized_address=Web3.to_checksum_address(text),
        input_was_checksum_valid=None,
    )


def validate_evm_address(args: ValidateAddressArgs) -> ToolResult:
    return ToolResult.success("validate_evm_address", check_address(args.address))
