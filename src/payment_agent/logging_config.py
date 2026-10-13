"""Structured, redacting logger."""

from __future__ import annotations

import logging
import re
from typing import Any

import orjson

from payment_agent.agent.secret_filter import redact_secrets

EVENT_TYPES = frozenset(
    {
        "request_received",
        "request_refused_preflight",
        "model_generation_started",
        "model_generation_completed",
        "action_parse_failed",
        "action_parsed",
        "tool_started",
        "tool_completed",
        "tool_failed",
        "request_completed",
        "training_started",
        "training_checkpoint",
        "training_completed",
        "evaluation_completed",
    }
)

_RPC_URL = re.compile(r"(https?|wss?)://[^\s\"']+")
_HF_TOKEN = re.compile(r"\bhf_[A-Za-z0-9]{10,}\b")

logger = logging.getLogger("payment_agent")


def scrub(value: Any) -> Any:
    """Recursively redact secrets, RPC URLs and Hugging Face tokens in log fields."""
    if isinstance(value, str):
        text = redact_secrets(value)
        text = _RPC_URL.sub(lambda m: m.group(1) + "://<redacted>", text)
        return _HF_TOKEN.sub("[REDACTED_TOKEN]", text)
    if isinstance(value, dict):
        return {k: scrub(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [scrub(v) for v in value]
    return value


def log_event(event: str, **fields: Any) -> None:
    if event not in EVENT_TYPES:
        raise ValueError(f"unknown log event {event!r}")
    logger.info(orjson.dumps({"event": event, **scrub(fields)}, default=str).decode())


def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(level=level, format="%(message)s")
    logger.setLevel(level)
