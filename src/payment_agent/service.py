"""Shared runtime service used by the CLI chat and the Gradio UI.

One loaded model can serve both variants: the LoRA adapter is switched on and off per request
(``HFChatModel.adapter``), which keeps VRAM use to a single model.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Literal

from payment_agent.agent.loop import AgentContext, AgentRun, run_agent
from payment_agent.agent.model import ModelAdapter
from payment_agent.providers.factory import ProviderName, build_provider
from payment_agent.schemas.provider import ChainProvider
from payment_agent.settings import Settings
from payment_agent.tools.registry import ToolRegistry

Variant = Literal["base", "adapter"]


class _Switched:
    """View of a shared HFChatModel with the adapter fixed on or off."""

    def __init__(self, model: object, enabled: bool) -> None:
        self._model = model
        self._enabled = enabled

    def generate(self, messages: list[dict[str, str]]) -> str:
        with self._model.adapter(self._enabled):  # type: ignore[attr-defined]
            return str(self._model.generate(messages))  # type: ignore[attr-defined]


class AgentService:
    def __init__(self, settings: Settings, models: dict[str, ModelAdapter]) -> None:
        if not models:
            raise ValueError("at least one model variant is required")
        self.settings = settings
        self._models = models
        self._providers: dict[str, ChainProvider] = {}
        self._lock = threading.Lock()  # one generation at a time on a single GPU

    @classmethod
    def from_hf(cls, settings: Settings, adapter_path: Path | None) -> AgentService:
        from payment_agent.agent.hf_model import GenerationConfig, HFChatModel

        hf = HFChatModel.load(
            settings.model_id,
            adapter_path,
            generation=GenerationConfig(max_new_tokens=settings.max_new_tokens),
        )
        models: dict[str, ModelAdapter] = {"base": _Switched(hf, False)}
        if hf.has_adapter:
            models["adapter"] = _Switched(hf, True)
        return cls(settings, models)

    @property
    def variants(self) -> list[str]:
        return list(self._models)

    def provider(self, name: ProviderName) -> ChainProvider:
        """Providers are created lazily (and the Sepolia chain id verified) once per process."""
        if name not in self._providers:
            self._providers[name] = build_provider(name, self.settings)
        return self._providers[name]

    def run(self, text: str, variant: str, provider_name: ProviderName) -> AgentRun:
        if variant not in self._models:
            raise ValueError(f"variant {variant!r} is not loaded")
        registry = ToolRegistry(self.provider(provider_name), self.settings.max_payment_eth)
        context = AgentContext(
            model=self._models[variant],
            registry=registry,
            max_input_chars=self.settings.max_input_chars,
        )
        with self._lock:
            return run_agent(text, context)
