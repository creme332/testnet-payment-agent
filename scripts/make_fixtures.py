"""Regenerate data/fixtures/mock_chain.json deterministically."""

from __future__ import annotations

import json
from pathlib import Path

from payment_agent.data.entities import make_address, make_tx_hash

OUT = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "mock_chain.json"
PRICE = 1_500_000_000


def main() -> None:
    a, b, c = (make_address(f"fixture_{n}") for n in "abc")
    state = {
        "chain_id": 11155111,
        "latest_block": 1_234_567,
        "gas_price_wei": str(PRICE),
        "addresses": {"alice": a, "bob": b, "contract": c},
        "balances": {a: str(1_250_000_000_000_000_000), b: "0", c: str(10**15)},
        "transactions": {
            make_tx_hash("fixture_success"): dict(
                status="success",
                **{"from": a},
                to=b,
                value_wei=str(2 * 10**16),
                block_number=1_234_553,
                gas_used="21000",
                effective_gas_price_wei=str(PRICE),
                input_data_present=False,
            ),
            make_tx_hash("fixture_reverted"): dict(
                status="reverted",
                **{"from": a},
                to=c,
                value_wei="0",
                block_number=1_234_500,
                gas_used="52000",
                effective_gas_price_wei=str(PRICE),
                input_data_present=True,
            ),
            make_tx_hash("fixture_pending"): dict(
                status="pending",
                **{"from": a},
                to=b,
                value_wei=str(10**16),
                block_number=None,
                gas_used=None,
                effective_gas_price_wei=None,
                input_data_present=False,
            ),
            make_tx_hash("fixture_contract_call"): dict(
                status="success",
                **{"from": a},
                to=c,
                value_wei="0",
                block_number=1_234_560,
                gas_used="64000",
                effective_gas_price_wei=str(PRICE),
                input_data_present=True,
            ),
            make_tx_hash("fixture_contract_creation"): dict(
                status="success",
                **{"from": a},
                to=None,
                value_wei="0",
                block_number=1_234_400,
                gas_used="520000",
                effective_gas_price_wei=str(PRICE),
                input_data_present=True,
            ),
        },
        "not_found_tx_hash": make_tx_hash("fixture_missing"),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(state, indent=2) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
