"""Whitelisted tool registry: exactly five tools, strict argument validation."""

from __future__ import annotations

from collections.abc import Callable
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ValidationError

from payment_agent.schemas.actions import TOOL_NAMES
from payment_agent.schemas.provider import ChainProvider, ProviderError
from payment_agent.schemas.tools import (
    ARG_MODELS,
    CreatePaymentRequestArgs,
    EstimateFeeArgs,
    GetBalanceArgs,
    LookupTransactionArgs,
    ToolResult,
    ValidateAddressArgs,
)
from payment_agent.tools.address import validate_evm_address
from payment_agent.tools.balance import get_native_balance
from payment_agent.tools.fee import estimate_native_transfer_fee
from payment_agent.tools.payment_request import create_payment_request
from payment_agent.tools.transaction import lookup_transaction


class ToolRegistry:
    def __init__(self, provider: ChainProvider, max_payment_eth: Decimal = Decimal("1000")) -> None:
        self.provider = provider
        self._impl: dict[str, Callable[[Any], ToolResult]] = {
            "validate_evm_address": lambda a: validate_evm_address(a),
            "lookup_transaction": lambda a: lookup_transaction(a, provider),
            "get_native_balance": lambda a: get_native_balance(a, provider),
            "estimate_native_transfer_fee": lambda a: estimate_native_transfer_fee(a, provider),
            "create_payment_request": lambda a: create_payment_request(a, max_payment_eth),
        }
        assert tuple(self._impl) == TOOL_NAMES == tuple(ARG_MODELS)

    @property
    def tool_names(self) -> tuple[str, ...]:
        return tuple(self._impl)

    @staticmethod
    def validate_arguments(tool: str, arguments: dict[str, object]) -> BaseModel:
        """Validate against the tool's own model; raises KeyError/ValidationError."""
        return ARG_MODELS[tool].model_validate(arguments)

    def execute(self, tool: str, arguments: dict[str, object]) -> ToolResult:
        """Execute one whitelisted tool and always return the common envelope."""
        if tool not in self._impl:
            return ToolResult.failure(tool, "UNKNOWN_TOOL", "That tool is not available.")
        try:
            args = self.validate_arguments(tool, arguments)
        except ValidationError:
            return ToolResult.failure(
                tool, "INVALID_INPUT", "The tool arguments are missing, invalid or not allowed."
            )
        try:
            return self._impl[tool](args)
        except ProviderError as exc:
            return ToolResult.failure(tool, exc.code, exc.message, exc.retryable)
        except Exception:  # noqa: BLE001 - never leak raw exceptions to the model
            return ToolResult.failure(tool, "INTERNAL_ERROR", "The tool failed unexpectedly.")


__all__ = [
    "ToolRegistry",
    "ValidateAddressArgs",
    "LookupTransactionArgs",
    "GetBalanceArgs",
    "EstimateFeeArgs",
    "CreatePaymentRequestArgs",
]
