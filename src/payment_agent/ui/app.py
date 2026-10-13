"""Compact Gradio page (plan 16.2). Stateless: nothing is persisted after the process exits."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any

from payment_agent.providers.factory import ProviderUnavailableError
from payment_agent.qr import uri_to_qr_image
from payment_agent.service import AgentService
from payment_agent.settings import Settings

BANNER = "**Testnet only. This application cannot sign or send transactions.**"
EXPERIMENT_NOTE = (
    "Experimental fine-tuning demo. Never paste private keys, seed phrases or passwords."
)
MODEL_LABELS = {"Base": "base", "Fine-tuned adapter": "adapter"}
PROVIDER_LABELS = {"Mock": "mock", "Sepolia": "sepolia"}
GENERIC_ERROR = "Something went wrong while handling that request. Please try again."

logger = logging.getLogger("payment_agent")


@dataclass
class UIResult:
    message: str
    debug: dict[str, Any] = field(default_factory=dict)
    qr_image: Any = None


def _dump(model: Any) -> Any:
    return None if model is None else model.model_dump(mode="json")


def respond(service: AgentService, text: str, model_label: str, provider_label: str) -> UIResult:
    """Run one request and shape the result for display. Never raises, never shows a traceback."""
    variant = MODEL_LABELS.get(model_label, "base")
    provider = PROVIDER_LABELS.get(provider_label, "mock")
    if variant not in service.variants:
        return UIResult("No fine-tuned adapter is loaded. Start the app with --adapter-path.")
    try:
        run = service.run(text, variant, provider)  # type: ignore[arg-type]
    except ProviderUnavailableError as exc:
        return UIResult(str(exc))
    except Exception as exc:  # noqa: BLE001 - UI boundary: log the type only, show a generic note
        logger.error("ui_request_failed type=%s", type(exc).__name__)
        return UIResult(GENERIC_ERROR)

    debug = {
        "status": run.status,
        "error_code": run.error_code,
        "first_action": _dump(run.first_action),
        "tool_result": _dump(run.tool_result),
        "final_action": _dump(run.final_action),
        "generations": run.generations,
        "tool_calls": run.tool_calls,
        "latency_s": {"first": run.first_latency_s, "post_tool": run.second_latency_s},
    }
    qr = None
    result = run.tool_result
    if result is not None and result.ok and result.tool == "create_payment_request" and result.data:
        uri = result.data.get("erc681_uri")
        if isinstance(uri, str):
            qr = uri_to_qr_image(uri)
    return UIResult(run.user_message, debug, qr)


def build_demo(service: AgentService, default_provider: str = "mock") -> Any:
    import gradio as gr

    default_model = "Fine-tuned adapter" if "adapter" in service.variants else "Base"
    with gr.Blocks(title="Testnet Payment Agent", analytics_enabled=False) as demo:
        gr.Markdown(f"# Testnet Payment Agent\n{BANNER}\n\n{EXPERIMENT_NOTE}")
        text = gr.Textbox(label="Request", lines=3, max_length=service.settings.max_input_chars)
        with gr.Row():
            model = gr.Radio(list(MODEL_LABELS), value=default_model, label="Model")
            provider = gr.Radio(
                list(PROVIDER_LABELS), value=default_provider.capitalize(), label="Provider"
            )
        submit = gr.Button("Submit", variant="primary")
        answer = gr.Textbox(label="Response", lines=6, interactive=False)
        qr = gr.Image(
            label="Payment request QR (unsigned, testnet)", visible=True, interactive=False
        )
        with gr.Accordion("Debug", open=False):
            debug = gr.JSON(label="First action, tool result, final action, latency")

        def on_submit(t: str, m: str, p: str) -> tuple[str, Any, dict[str, Any]]:
            result = respond(service, t, m, p)
            return result.message, result.qr_image, result.debug

        submit.click(on_submit, [text, model, provider], [answer, qr, debug], api_name=False)
        text.submit(on_submit, [text, model, provider], [answer, qr, debug], api_name=False)
    demo.queue(default_concurrency_limit=1)
    return demo


def launch(
    service: AgentService,
    settings: Settings,
    host: str | None = None,
    port: int | None = None,
    default_provider: str = "mock",
) -> None:
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    demo = build_demo(service, default_provider)
    auth = None
    if settings.gradio_username and settings.gradio_password:
        auth = (settings.gradio_username, settings.gradio_password)
    demo.launch(
        server_name=host or settings.gradio_server_name,
        server_port=port or settings.gradio_server_port,
        auth=auth,
        show_error=False,
        share=False,
    )
