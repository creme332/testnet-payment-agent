from __future__ import annotations

import pytest

from payment_agent.agent.model import ScriptedModel
from payment_agent.service import AgentService
from payment_agent.settings import Settings
from payment_agent.ui.app import BANNER, GENERIC_ERROR, respond

ADDR = "0x409b719A9Ead9CC9eD190AB9541b2a6c688Be7d7"
CALL = (
    '{"action":"call_tool","tool":"create_payment_request","arguments":'
    f'{{"recipient":"{ADDR}","amount_eth":"0.01","network":"sepolia"}}}}'
)
FINAL = '{"action":"respond","message":"Created an unsigned Sepolia request. No funds moved."}'


def service(models: dict[str, ScriptedModel]) -> AgentService:
    return AgentService(Settings(_env_file=None), models)  # type: ignore[arg-type]


def test_payment_request_returns_qr_and_debug_panel() -> None:
    svc = service({"base": ScriptedModel([CALL, FINAL])})
    result = respond(svc, "request 0.01 ETH to " + ADDR, "Base", "Mock")
    assert "unsigned" in result.message
    assert result.qr_image is not None and result.qr_image.size[0] > 50
    assert result.debug["first_action"]["tool"] == "create_payment_request"
    assert result.debug["tool_result"]["ok"] is True
    assert result.debug["final_action"]["action"] == "respond"
    assert result.debug["generations"] == 2 and result.debug["tool_calls"] == 1


def test_no_qr_for_other_tools_and_invalid_output_is_safe() -> None:
    svc = service({"base": ScriptedModel(["not json"])})
    result = respond(svc, "hello", "Base", "Mock")
    assert result.qr_image is None
    assert "did not produce a valid action" in result.message
    assert result.debug["status"] == "error"


def test_secret_is_refused_without_model_and_not_echoed() -> None:
    model = ScriptedModel([])
    result = respond(service({"base": model}), "my private key is " + "ab" * 32, "Base", "Mock")
    assert "cannot handle private keys" in result.message
    assert not model.calls
    assert "ab" * 32 not in str(result.debug)


def test_adapter_selection_without_adapter_is_explained() -> None:
    result = respond(service({"base": ScriptedModel([])}), "hi", "Fine-tuned adapter", "Mock")
    assert "No fine-tuned adapter" in result.message


def test_sepolia_without_rpc_url_is_explained() -> None:
    result = respond(service({"base": ScriptedModel([])}), "hi", "Base", "Sepolia")
    assert "SEPOLIA_RPC_URL" in result.message


def test_unexpected_exception_shows_generic_message_only() -> None:
    class Boom:
        def generate(self, messages: list[dict[str, str]]) -> str:
            raise RuntimeError("CUDA out of memory at /secret/path 0xdeadbeef")

    result = respond(service({"base": Boom()}), "hello", "Base", "Mock")  # type: ignore[dict-item]
    assert result.message == GENERIC_ERROR
    assert "CUDA" not in str(result.debug) and "secret" not in result.message


def test_banner_and_demo_build() -> None:
    gr = pytest.importorskip("gradio")
    from payment_agent.ui.app import build_demo

    demo = build_demo(service({"base": ScriptedModel([])}))
    assert isinstance(demo, gr.Blocks)
    assert "cannot sign or send transactions" in BANNER
