"""Tokenization of prompt-completion rows (plan 18.7).

Training and inference share ``render_prompt``/``encode_prompt``: the prompt ids seen during
training are exactly the ids the model receives at inference time, and the completion is the
canonical action JSON followed by the end-of-turn token. Nothing is truncated silently.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from payment_agent.agent.messages import build_initial_messages

EMPTY_THINK_BLOCK = "<think>\n\n</think>\n\n"


class RowTooLongError(ValueError):
    def __init__(self, row_id: str, length: int, max_length: int) -> None:
        super().__init__(f"row {row_id} has {length} tokens, above max_length={max_length}")
        self.row_id = row_id
        self.length = length


def read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
                if limit is not None and len(rows) >= limit:
                    break
    return rows


def render_prompt(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    """Official chat template, generation prompt appended, thinking disabled."""
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return str(rendered)


def assert_non_thinking(tokenizer: Any) -> None:
    """Fail fast if the rendered prompt would ask the model for a reasoning block."""
    rendered = render_prompt(tokenizer, build_initial_messages("ping"))
    if rendered.rstrip().endswith("<think>"):
        raise RuntimeError("chat template leaves an open <think> block; thinking is not disabled")
    if "enable_thinking" in (getattr(tokenizer, "chat_template", None) or ""):
        if not rendered.endswith(EMPTY_THINK_BLOCK):
            raise RuntimeError("enable_thinking=False did not produce an empty think block")


def encode_prompt(tokenizer: Any, messages: list[dict[str, str]]) -> list[int]:
    ids = tokenizer(render_prompt(tokenizer, messages), add_special_tokens=False)["input_ids"]
    return [int(i) for i in ids]


def encode_completion(tokenizer: Any, content: str) -> list[int]:
    """Completion = action JSON + end-of-turn token (``<|im_end|>`` for Qwen3)."""
    ids = tokenizer(content + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    return [int(i) for i in ids]


def tokenize_row(tokenizer: Any, row: dict[str, Any], max_length: int) -> dict[str, Any]:
    prompt_ids = encode_prompt(tokenizer, row["prompt"])
    completion_ids = encode_completion(tokenizer, row["completion"][0]["content"])
    total = len(prompt_ids) + len(completion_ids)
    if total > max_length:
        raise RowTooLongError(str(row["id"]), total, max_length)
    return {
        "id": row["id"],
        "input_ids": prompt_ids + completion_ids,
        "completion_mask": [0] * len(prompt_ids) + [1] * len(completion_ids),
    }


def tokenize_rows(
    tokenizer: Any, rows: Iterable[dict[str, Any]], max_length: int
) -> list[dict[str, Any]]:
    return [tokenize_row(tokenizer, row, max_length) for row in rows]


def length_stats(tokenized: list[dict[str, Any]]) -> dict[str, float]:
    lengths = sorted(len(t["input_ids"]) for t in tokenized)
    if not lengths:
        return {"n": 0}
    return {
        "n": len(lengths),
        "min": lengths[0],
        "median": lengths[len(lengths) // 2],
        "p95": lengths[min(len(lengths) - 1, int(len(lengths) * 0.95))],
        "max": lengths[-1],
    }
