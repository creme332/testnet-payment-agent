"""Read-only Sepolia provider over web3 (plan 11.2-11.3).

Safety properties: no account object, no signing middleware, no write methods, request
timeouts, bounded retries for transient transport errors only, chain id verified at start-up,
and the RPC URL (which often embeds an API token) is never stored in logs or error messages.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any, TypeVar

from eth_typing import HexStr
from eth_utils.address import to_checksum_address
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from payment_agent.providers.base import classify_transaction
from payment_agent.schemas.provider import (
    BalanceResult,
    GasPriceResult,
    Network,
    NormalizedTransaction,
    ProviderError,
)
from payment_agent.settings import SEPOLIA_CHAIN_ID, redact_rpc_url

T = TypeVar("T")
_HASH = re.compile(r"^0x[0-9a-fA-F]{64}$")
_ADDRESS = re.compile(r"^0x[0-9a-fA-F]{40}$")


class _Transient(Exception):
    """Internal marker for errors worth retrying; carries the mapped ProviderError."""

    def __init__(self, error: ProviderError) -> None:
        super().__init__(error.message)
        self.error = error


def map_exception(exc: Exception) -> ProviderError:
    """Translate library exceptions into stable application error codes (plan 11.3)."""
    import requests
    from web3 import exceptions as w3x

    if isinstance(exc, ProviderError):
        return exc
    if isinstance(exc, (requests.exceptions.Timeout, w3x.TimeExhausted, TimeoutError)):
        return ProviderError("RPC_TIMEOUT", "The Sepolia RPC request timed out.", retryable=True)
    if isinstance(exc, w3x.InvalidAddress):
        return ProviderError("INVALID_INPUT", "The address is not valid.")
    if isinstance(
        exc, (requests.exceptions.RequestException, ConnectionError, OSError, w3x.Web3RPCError)
    ):
        return ProviderError("RPC_UNAVAILABLE", "The Sepolia RPC is unavailable.", retryable=True)
    return ProviderError("RPC_RESPONSE_ERROR", "The Sepolia RPC returned an unexpected response.")


class Web3SepoliaProvider:
    network: Network = "sepolia"
    chain_id: int = SEPOLIA_CHAIN_ID

    def __init__(
        self,
        rpc_url: str,
        *,
        timeout: float = 10.0,
        max_attempts: int = 3,
        w3: Any | None = None,
    ) -> None:
        """``w3`` is injectable for tests; production code leaves it unset."""
        self.redacted_url = redact_rpc_url(rpc_url)
        self._max_attempts = max_attempts
        if w3 is None:
            from web3 import Web3

            w3 = Web3(Web3.HTTPProvider(rpc_url, request_kwargs={"timeout": timeout}))
        self._w3 = w3
        self.verify_chain()

    # -- plumbing ---------------------------------------------------------------------
    def _call(self, fn: Callable[[], T]) -> T:
        """Run ``fn`` with bounded retries on transient errors; map everything else."""

        from web3.exceptions import TransactionNotFound

        @retry(
            retry=retry_if_exception_type(_Transient),
            stop=stop_after_attempt(self._max_attempts),
            wait=wait_exponential(multiplier=0.3, max=3),
            reraise=True,
        )
        def attempt() -> T:
            try:
                return fn()
            except TransactionNotFound:
                raise  # a normal "not found" result, handled by the caller; never retried
            except Exception as exc:  # noqa: BLE001 - mapped below, never leaked raw
                error = map_exception(exc)
                if error.retryable:
                    raise _Transient(error) from None
                raise error from None

        try:
            return attempt()
        except _Transient as exc:
            raise exc.error from None

    def verify_chain(self) -> None:
        """Refuse to run against anything but Sepolia (chain id 11155111)."""
        actual = self._call(lambda: int(self._w3.eth.chain_id))
        if actual != SEPOLIA_CHAIN_ID:
            raise ProviderError(
                "WRONG_NETWORK",
                f"The RPC endpoint is chain {actual}, not Sepolia ({SEPOLIA_CHAIN_ID}).",
            )

    # -- read methods -----------------------------------------------------------------
    def get_latest_block_number(self) -> int:
        return self._call(lambda: int(self._w3.eth.block_number))

    def get_gas_price(self) -> GasPriceResult:
        block = self.get_latest_block_number()
        price = self._call(lambda: int(self._w3.eth.gas_price))
        return GasPriceResult(gas_price_wei=price, block_number=block)

    def get_balance(self, address: str) -> BalanceResult:
        if not _ADDRESS.match(address):
            raise ProviderError("INVALID_INPUT", "The address is not valid.")
        checksum = to_checksum_address(address.lower())
        block = self.get_latest_block_number()
        wei = self._call(lambda: int(self._w3.eth.get_balance(checksum, block_identifier=block)))
        return BalanceResult(address=address, balance_wei=wei, block_number=block)

    def get_transaction(self, tx_hash: str) -> NormalizedTransaction:
        from web3.exceptions import TransactionNotFound

        if not _HASH.match(tx_hash):
            raise ProviderError("INVALID_INPUT", "The transaction hash is not valid.")
        try:
            tx = self._call(lambda: self._w3.eth.get_transaction(HexStr(tx_hash)))
        except TransactionNotFound:
            return _not_found(tx_hash)
        try:
            return self._normalise(tx_hash, tx)
        except (KeyError, TypeError, ValueError, AttributeError):
            raise ProviderError(
                "RPC_RESPONSE_ERROR", "The Sepolia RPC returned an unexpected response."
            ) from None

    # -- helpers ----------------------------------------------------------------------
    def _normalise(self, tx_hash: str, tx: Any) -> NormalizedTransaction:
        from web3.exceptions import TransactionNotFound

        to_raw = tx["to"]
        to_address = None if to_raw is None else to_checksum_address(to_raw)
        input_present = len(_to_bytes(tx["input"])) > 0
        base: dict[str, Any] = {
            "tx_hash": tx_hash,
            "from_address": to_checksum_address(tx["from"]),
            "to_address": to_address,
            "value_wei": int(tx["value"]),
            "input_data_present": input_present,
            "transaction_kind": classify_transaction(
                to_address=to_address, input_data_present=input_present
            ),
        }
        block = tx["blockNumber"]
        if block is None:
            return NormalizedTransaction(found=True, status="pending", block_number=None, **base)
        try:
            receipt = self._call(lambda: self._w3.eth.get_transaction_receipt(HexStr(tx_hash)))
        except TransactionNotFound:
            # Seen in a block but receipt not yet available (race/reorg): report as pending.
            return NormalizedTransaction(
                found=True,
                status="pending",
                block_number=None,
                assumptions=["The receipt was not available yet; treated as pending."],
                **base,
            )
        status = "success" if int(receipt["status"]) == 1 else "reverted"
        return NormalizedTransaction(
            found=True,
            status=status,
            block_number=int(block),
            gas_used=int(receipt["gasUsed"]),
            effective_gas_price_wei=int(receipt["effectiveGasPrice"]),
            **base,
        )


def _to_bytes(value: Any) -> bytes:
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    text = str(value)
    return bytes.fromhex(text[2:] if text.startswith("0x") else text)


def _not_found(tx_hash: str) -> NormalizedTransaction:
    return NormalizedTransaction(found=False, status="not_found", tx_hash=tx_hash)
