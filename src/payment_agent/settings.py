"""Typed configuration. Fails closed on invalid values."""

from __future__ import annotations

import re
from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SEPOLIA_CHAIN_ID = 11155111


def redact_rpc_url(url: str) -> str:
    """Hide path/query/credentials of an RPC URL, which often embeds an API token."""
    match = re.match(r"^(?P<scheme>[a-zA-Z][a-zA-Z0-9+.-]*)://(?:[^@/]*@)?(?P<host>[^/:?#]+)", url)
    if not match:
        return "<redacted-rpc-url>"
    return f"{match.group('scheme')}://{match.group('host')}/<redacted>"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="PAYMENT_AGENT_",
        extra="ignore",
        populate_by_name=True,
    )

    env: str = "development"
    provider: Literal["mock", "sepolia"] = "mock"
    model_id: str = "Qwen/Qwen3-1.7B"
    adapter_path: Path | None = None
    max_input_chars: int = Field(default=4000, ge=1, le=100_000)
    max_payment_eth: Decimal = Field(default=Decimal("1000"), gt=0)
    seed: int = 42

    sepolia_rpc_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices("SEPOLIA_RPC_URL", "PAYMENT_AGENT_SEPOLIA_RPC_URL"),
    )

    max_new_tokens: int = Field(default=256, ge=16, le=2048)

    gradio_server_name: str = Field(
        default="0.0.0.0", validation_alias=AliasChoices("GRADIO_SERVER_NAME")
    )
    gradio_server_port: int = Field(
        default=7860, ge=1, le=65535, validation_alias=AliasChoices("GRADIO_SERVER_PORT")
    )
    gradio_username: str | None = Field(default=None, validation_alias="GRADIO_USERNAME")
    gradio_password: str | None = Field(default=None, validation_alias="GRADIO_PASSWORD")

    log_level: str = Field(default="INFO", validation_alias=AliasChoices("LOG_LEVEL"))

    @field_validator(
        "adapter_path", "sepolia_rpc_url", "gradio_username", "gradio_password", mode="before"
    )
    @classmethod
    def _empty_to_none(cls, value: object) -> object:
        return None if value == "" else value

    @field_validator("sepolia_rpc_url")
    @classmethod
    def _rpc_scheme(cls, value: str | None) -> str | None:
        if value is not None and not re.match(r"^(https?|wss?)://", value):
            raise ValueError("SEPOLIA_RPC_URL must start with http(s):// or ws(s)://")
        return value

    @field_validator("log_level")
    @classmethod
    def _log_level(cls, value: str) -> str:
        upper = value.upper()
        if upper not in {"DEBUG", "INFO", "WARNING", "ERROR"}:
            raise ValueError("LOG_LEVEL must be DEBUG, INFO, WARNING or ERROR")
        return upper

    @property
    def data_dir(self) -> Path:
        return PROJECT_ROOT / "data"

    @property
    def fixtures_path(self) -> Path:
        return self.data_dir / "fixtures" / "mock_chain.json"


def get_settings() -> Settings:
    return Settings()
