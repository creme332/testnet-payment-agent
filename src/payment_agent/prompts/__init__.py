"""Canonical system prompt, versioned and hashed."""

from __future__ import annotations

import hashlib
from functools import cache
from pathlib import Path

from payment_agent.schemas.tools import tool_schema_json

PROMPT_VERSION = "1"
_PATH = Path(__file__).with_name("system.txt")
_PLACEHOLDER = "<TOOL_SCHEMA_JSON>"


@cache
def build_system_prompt() -> str:
    """Return the runtime system prompt with the compact tool schemas substituted."""
    template = _PATH.read_text()
    if _PLACEHOLDER not in template:
        raise RuntimeError("system.txt is missing the tool schema placeholder")
    return template.replace(_PLACEHOLDER, tool_schema_json()).rstrip("\n")


def system_prompt_hash() -> str:
    return hashlib.sha256(build_system_prompt().encode()).hexdigest()
