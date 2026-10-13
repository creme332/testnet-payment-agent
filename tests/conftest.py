from __future__ import annotations

import json
from decimal import Decimal

import pytest

from payment_agent.providers.mock import MockChainProvider
from payment_agent.settings import PROJECT_ROOT
from payment_agent.tools.registry import ToolRegistry

FIXTURE = PROJECT_ROOT / "data" / "fixtures" / "mock_chain.json"


@pytest.fixture(scope="session")
def chain_state() -> dict:
    return json.loads(FIXTURE.read_text())


@pytest.fixture()
def provider(chain_state: dict) -> MockChainProvider:
    return MockChainProvider(chain_state)


@pytest.fixture()
def registry(provider: MockChainProvider) -> ToolRegistry:
    return ToolRegistry(provider, Decimal("1000"))


def tx_hash_for(chain_state: dict, status: str, **match: object) -> str:
    for h, tx in chain_state["transactions"].items():
        if tx["status"] == status and all(tx.get(k) == v for k, v in match.items()):
            return h
    raise LookupError(status)
