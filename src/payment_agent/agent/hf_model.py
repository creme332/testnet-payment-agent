"""Hugging Face chat model adapter (deterministic, non-thinking generation).

Implements the ``ModelAdapter`` protocol. Generated text is only ever returned as a string;
nothing the model emits is executed.
"""

from __future__ import annotations

import contextlib
import gc
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from payment_agent.training.compile import encode_prompt
from payment_agent.training.loader import LoadedModel, load_for_inference


class GenerationConfig(BaseModel):
    """Plan 12.2 defaults: greedy decoding, 256 new tokens."""

    model_config = ConfigDict(frozen=True)

    do_sample: bool = False
    temperature: float = 0.0
    max_new_tokens: int = 256
    repetition_penalty: float = 1.0


class HFChatModel:
    def __init__(
        self,
        loaded: LoadedModel,
        model_id: str,
        generation: GenerationConfig | None = None,
    ) -> None:
        self._loaded = loaded
        self.model_id = model_id
        self.generation = generation or GenerationConfig()
        self.adapter_enabled = loaded.adapter_path is not None

    # -- construction -----------------------------------------------------------------
    @classmethod
    def load(
        cls,
        model_id: str,
        adapter_path: Path | None = None,
        *,
        revision: str | None = None,
        quantization: str = "auto",
        generation: GenerationConfig | None = None,
    ) -> HFChatModel:
        loaded = load_for_inference(model_id, adapter_path, revision, quantization)
        return cls(loaded, model_id, generation)

    # -- metadata ---------------------------------------------------------------------
    @property
    def has_adapter(self) -> bool:
        return self._loaded.adapter_path is not None

    @property
    def load_seconds(self) -> float:
        return self._loaded.load_seconds

    @property
    def quantized(self) -> bool:
        return self._loaded.quantized

    @property
    def adapter_path(self) -> Path | None:
        return self._loaded.adapter_path

    @contextlib.contextmanager
    def adapter(self, enabled: bool) -> Iterator[None]:
        """Temporarily switch the LoRA adapter on or off (one loaded model, two behaviours)."""
        previous = self.adapter_enabled
        if enabled and not self.has_adapter:
            raise RuntimeError("no adapter is loaded")
        self.adapter_enabled = enabled
        try:
            yield
        finally:
            self.adapter_enabled = previous

    # -- generation -------------------------------------------------------------------
    def generate(self, messages: list[dict[str, str]]) -> str:
        import torch

        model, tokenizer = self._loaded.model, self._loaded.tokenizer
        prompt_ids = encode_prompt(tokenizer, messages)
        input_ids = torch.tensor([prompt_ids], device=model.device)
        end_ids = [i for i in {tokenizer.eos_token_id} if i is not None]
        gen = self.generation
        kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "max_new_tokens": gen.max_new_tokens,
            "do_sample": gen.do_sample,
            "repetition_penalty": gen.repetition_penalty,
            "eos_token_id": end_ids,
            "pad_token_id": tokenizer.pad_token_id,
        }
        if gen.do_sample:
            kwargs["temperature"] = gen.temperature
        else:  # silence "sampling flag set while do_sample=False" warnings from model defaults
            kwargs.update(temperature=None, top_p=None, top_k=None)
        with torch.inference_mode():
            if self.has_adapter and not self.adapter_enabled:
                with model.disable_adapter():
                    output = model.generate(**kwargs)
            else:
                output = model.generate(**kwargs)
        new_tokens = output[0, len(prompt_ids) :]
        return str(tokenizer.decode(new_tokens, skip_special_tokens=True))

    def unload(self) -> None:
        """Release the model so a second one can be loaded in the same process."""
        self._loaded.model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
