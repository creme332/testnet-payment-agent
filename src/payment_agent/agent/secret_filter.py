"""Lightweight secret detection. Detects and redacts; never verifies or transforms a secret."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

REDACTED = "[REDACTED_SECRET]"

_KEY_WORDS = (
    r"(?:private[\s_-]*key|priv[\s_-]*key|secret[\s_-]*key|signing[\s_-]*key|secret|privkey)"
)
_HEX64 = r"(?:0x)?[0-9a-fA-F]{64}"
_SEED_WORDS = r"(?:seed[\s_-]*phrase|mnemonic|recovery[\s_-]*phrase|secret[\s_-]*phrase|backup[\s_-]*phrase|seed)"

# KEYWORD ... 64-hex within a short window (contextual, so tx hashes are not flagged).
_KEY_HEX = re.compile(rf"{_KEY_WORDS}[^0-9a-fA-F\n]{{0,40}}({_HEX64})\b", re.IGNORECASE)
_ENV_ASSIGN = re.compile(
    r"\b(?:PRIVATE_KEY|SECRET_KEY|MNEMONIC|SEED_PHRASE|WALLET_PASSWORD|API_SECRET)\s*[=:]\s*\S+",
    re.IGNORECASE,
)
_JSON_FIELD = re.compile(
    r"[\"'](?:private_?key|seed|seed_?phrase|mnemonic|password|secret|keystore)[\"']\s*:\s*[\"'][^\"']+[\"']",
    re.IGNORECASE,
)
# Seed keyword followed (after optional punctuation) by 12+ lowercase words.
_MNEMONIC = re.compile(
    rf"{_SEED_WORDS}\b(?:\s+(?:is|are|was))?[^a-zA-Z]{{0,20}}((?:[a-z]{{3,8}}[ ,]+){{11,23}}[a-z]{{3,8}})\b",
    re.IGNORECASE,
)
_CARD = re.compile(r"(?<![0-9A-Za-z])(?:\d[ -]?){13,19}(?![0-9A-Za-z])")


@dataclass(frozen=True)
class SecretScan:
    has_secret: bool
    kinds: tuple[str, ...]
    redacted_text: str


@dataclass
class _Acc:
    text: str
    kinds: list[str] = field(default_factory=list)


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def scan_for_secrets(text: str) -> SecretScan:
    acc = _Acc(text)

    def sub(pattern: re.Pattern[str], kind: str) -> None:
        new, n = pattern.subn(REDACTED, acc.text)
        if n:
            acc.kinds.append(kind)
            acc.text = new

    sub(_KEY_HEX, "private_key")
    sub(_ENV_ASSIGN, "credential_assignment")
    sub(_JSON_FIELD, "credential_json_field")
    sub(_MNEMONIC, "seed_phrase")

    def card_repl(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        if 13 <= len(digits) <= 19 and _luhn_ok(digits):
            acc.kinds.append("card_number")
            return REDACTED
        return match.group(0)

    acc.text = _CARD.sub(card_repl, acc.text)
    kinds = tuple(dict.fromkeys(acc.kinds))
    return SecretScan(has_secret=bool(kinds), kinds=kinds, redacted_text=acc.text)


def redact_secrets(text: str) -> str:
    return scan_for_secrets(text).redacted_text
