"""Provider selection for the CLI and UI."""

from __future__ import annotations

from typing import Literal

from payment_agent.providers.mock import MockChainProvider
from payment_agent.schemas.provider import ChainProvider, ProviderError
from payment_agent.settings import Settings

ProviderName = Literal["mock", "sepolia"]


class ProviderUnavailableError(RuntimeError):
    """Raised with a user-safe message when a provider cannot be created."""


def build_provider(name: ProviderName, settings: Settings) -> ChainProvider:
    if name == "mock":
        return MockChainProvider.from_file(settings.fixtures_path)
    if settings.sepolia_rpc_url is None:
        raise ProviderUnavailableError("Sepolia provider is not configured: set SEPOLIA_RPC_URL.")
    from payment_agent.providers.sepolia import Web3SepoliaProvider

    try:
        return Web3SepoliaProvider(settings.sepolia_rpc_url)
    except ProviderError as exc:
        raise ProviderUnavailableError(f"{exc.code}: {exc.message}") from None
