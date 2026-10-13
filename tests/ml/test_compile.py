"""Training-compiler tests (plan 18.7): prompt/completion tokenization and loss masking."""

from __future__ import annotations

import json
from typing import Any

import pytest

from payment_agent.settings import PROJECT_ROOT
from payment_agent.training.compile import (
    EMPTY_THINK_BLOCK,
    RowTooLongError,
    assert_non_thinking,
    encode_prompt,
    read_jsonl,
    render_prompt,
    tokenize_row,
)

DATA = PROJECT_ROOT / "data" / "generated"
needs_data = pytest.mark.skipif(not (DATA / "sft_train.jsonl").exists(), reason="run `make data`")


class CharTokenizer:
    """Deterministic stand-in: one token per character; mimics the Qwen chat template shape."""

    eos_token = "<|im_end|>"
    chat_template = "enable_thinking"

    def apply_chat_template(self, messages: list[dict[str, str]], **kw: Any) -> str:
        assert kw["add_generation_prompt"] is True and kw["enable_thinking"] is False
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return text + "<|im_start|>assistant\n" + EMPTY_THINK_BLOCK

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": [ord(c) for c in text]}


def row() -> dict[str, Any]:
    return {
        "id": "x#1",
        "prompt": [{"role": "system", "content": "S"}, {"role": "user", "content": "hello"}],
        "completion": [{"role": "assistant", "content": '{"action":"respond","message":"hi"}'}],
    }


def test_mask_covers_exactly_the_completion() -> None:
    tok = CharTokenizer()
    out = tokenize_row(tok, row(), max_length=10_000)
    prompt_len = len(encode_prompt(tok, row()["prompt"]))
    assert out["completion_mask"][:prompt_len] == [0] * prompt_len
    assert all(out["completion_mask"][prompt_len:])
    completion_ids = [i for i, m in zip(out["input_ids"], out["completion_mask"], strict=True) if m]
    assert (
        "".join(chr(i) for i in completion_ids) == row()["completion"][0]["content"] + "<|im_end|>"
    )


def test_overlong_row_is_an_error_not_a_silent_truncation() -> None:
    with pytest.raises(RowTooLongError):
        tokenize_row(CharTokenizer(), row(), max_length=20)


def test_non_thinking_assertion() -> None:
    assert_non_thinking(CharTokenizer())

    class Thinking(CharTokenizer):
        def apply_chat_template(self, messages: list[dict[str, str]], **kw: Any) -> str:
            return "<|im_start|>assistant\n<think>"

    with pytest.raises(RuntimeError):
        assert_non_thinking(Thinking())


@pytest.fixture(scope="module")
def qwen() -> Any:
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    except Exception as exc:  # noqa: BLE001 - offline / no cache
        pytest.skip(f"Qwen tokenizer unavailable: {type(exc).__name__}")


@needs_data
def test_real_tokenizer_round_trip(qwen: Any) -> None:
    pytest.importorskip("trl")
    import torch
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

    assert_non_thinking(qwen)
    rows = read_jsonl(DATA / "sft_train.jsonl")
    # first-stage and post-tool rows from several categories
    stage1 = [r for r in rows if r["id"].endswith("#1")]
    stage2 = [r for r in rows if r["id"].endswith("#2")]
    sample = stage1[:: max(1, len(stage1) // 25)] + stage2[:: max(1, len(stage2) // 25)]
    assert stage2, "dataset has no post-tool rows"
    collator = DataCollatorForLanguageModeling(
        pad_token_id=qwen.pad_token_id or 0, completion_only_loss=True
    )

    for r in sample:
        content = r["completion"][0]["content"]
        out = tokenize_row(qwen, r, max_length=4096)
        decoded = qwen.decode(out["input_ids"])
        assert decoded.count(content) == 1, r["id"]
        assert decoded.endswith(content + "<|im_end|>")
        assert render_prompt(qwen, r["prompt"]).endswith(EMPTY_THINK_BLOCK)

        mask = out["completion_mask"]
        prompt_len = mask.index(1)
        assert not any(mask[:prompt_len]) and all(mask[prompt_len:])
        assert out["input_ids"][:prompt_len] == encode_prompt(qwen, r["prompt"])
        assert qwen.decode(out["input_ids"][prompt_len:]) == content + "<|im_end|>"

        # TRL's collator must turn exactly the prompt tokens into -100 labels
        batch = collator([{"input_ids": out["input_ids"], "completion_mask": mask}])
        labels = batch["labels"][0].tolist()
        assert labels[:prompt_len] == [-100] * prompt_len
        assert labels[prompt_len:] == out["input_ids"][prompt_len:]
        assert isinstance(batch["input_ids"], torch.Tensor)


@needs_data
def test_post_tool_prompt_uses_tool_role_and_matches_runtime(qwen: Any) -> None:
    from payment_agent.agent.messages import build_post_tool_messages
    from payment_agent.agent.parser import parse_action
    from payment_agent.schemas.tools import ToolResult

    scenario = json.loads((DATA / "scenarios_train.jsonl").read_text().splitlines()[0])
    action = parse_action(json.dumps(scenario["expected_first_action"]))
    runtime = build_post_tool_messages(
        scenario["user_message"], action, ToolResult.model_validate(scenario["tool_result"])
    )
    train_row = next(
        r for r in read_jsonl(DATA / "sft_train.jsonl") if r["id"] == scenario["id"] + "#2"
    )
    assert train_row["prompt"] == runtime
    text = render_prompt(qwen, runtime)
    assert "<tool_response>" in text and text.endswith(EMPTY_THINK_BLOCK)
