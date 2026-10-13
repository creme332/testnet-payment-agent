"""Deterministic synthetic entities (hashes and addresses). Never real keys."""

from __future__ import annotations

import hashlib

from web3 import Web3


def make_tx_hash(label: str) -> str:
    return "0x" + hashlib.sha256(f"tx:{label}".encode()).hexdigest()


def make_address(label: str) -> str:
    raw = hashlib.sha256(f"addr:{label}".encode()).hexdigest()[:40]
    return Web3.to_checksum_address("0x" + raw)
