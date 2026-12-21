"""Run configuration. Unknown keys are errors so that a typo can never change an experiment."""

from __future__ import annotations

import ipaddress
from pathlib import Path
from typing import Annotated, Any, Literal, Self
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from prism.types import Stage


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# Keys Prism owns, plus anything that would add state, tools or hidden context to a request.
_FORBIDDEN_EXTRA = frozenset(
    {
        "model", "messages", "seed", "stream", "stream_options", "temperature", "top_p", "top_k",
        "max_tokens", "max_completion_tokens", "stop", "presence_penalty", "frequency_penalty",
        "repeat_penalty", "n", "store", "previous_response_id", "conversation", "tools",
        "tool_choice", "functions", "integrations", "preset", "system_prompt", "ttl",
    }
)  # fmt: skip


def is_loopback(url: str) -> bool:
    host = urlsplit(url).hostname or ""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class MockProvider(Frozen):
    kind: Literal["mock"]
    latency_s: float = Field(default=0.0, ge=0)
    scenario: str = "correct"


class OpenAIProvider(Frozen):
    kind: Literal["openai_compatible"]
    flavor: Literal["lmstudio", "generic"] = "lmstudio"
    base_url: str = "http://127.0.0.1:1234"  # server root, without /v1
    allow_remote: bool = False
    api_key_env: str | None = None  # NAME of an environment variable; the key is never stored

    @model_validator(mode="after")
    def _local_only(self) -> Self:
        parts = urlsplit(self.base_url)
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            raise ValueError("base_url must be an http(s) URL")
        if parts.username or parts.password or parts.query or parts.fragment:
            raise ValueError("base_url must not contain credentials, a query or a fragment")
        if parts.path.rstrip("/"):
            raise ValueError("base_url must be the server root (no /v1)")
        if not self.allow_remote and not is_loopback(self.base_url):
            raise ValueError("base_url is not loopback; set allow_remote: true to permit it")
        return self


ProviderConfig = Annotated[MockProvider | OpenAIProvider, Field(discriminator="kind")]


class ModelConfig(Frozen):
    """Descriptive fields are operator-declared and must be backed by `documentation`."""

    id: str = Field(min_length=1)  # identifier sent to the server
    family: str | None = None
    total_parameters: int | None = Field(default=None, gt=0)
    active_parameters: int | None = Field(default=None, gt=0)
    language_orientation: str | None = None
    documentation: tuple[str, ...] = ()
    license: str | None = None
    revision: str | None = None
    notes: str | None = None
    # e.g. {"quantization": "4bit", "context_length": 8192}; preflight halts on a mismatch
    expected_environment: dict[str, Any] = Field(default_factory=dict)


class Sampling(Frozen):
    """None means "not sent"; the manifest records it as a backend default, not as controlled."""

    temperature: float = Field(ge=0, le=2)
    max_tokens: int = Field(gt=0)
    top_p: float | None = Field(default=None, gt=0, le=1)
    top_k: int | None = Field(default=None, ge=0)
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    repeat_penalty: float | None = Field(default=None, gt=0)
    stop: tuple[str, ...] = ()
    extra_body: dict[str, Any] = Field(default_factory=dict)  # e.g. reasoning controls, verbatim

    @field_validator("extra_body")
    @classmethod
    def _no_overrides(cls, value: dict[str, Any]) -> dict[str, Any]:
        if bad := sorted(_FORBIDDEN_EXTRA & value.keys()):
            raise ValueError(f"extra_body may not set {bad}")
        return value


class Execution(Frozen):
    concurrency: int = Field(default=1, ge=1, le=64)
    request_timeout_s: float = Field(default=600.0, gt=0)
    max_retries: int = Field(default=2, ge=0, le=10)  # extra attempts after a transport error
    retry_timeouts: bool = False
    backoff_initial_s: float = Field(default=1.0, ge=0)
    backoff_max_s: float = Field(default=30.0, ge=0)
    max_consecutive_failures: int = Field(default=3, ge=1)  # then halt instead of burning trials
    warmup_requests: int = Field(default=1, ge=0, le=10)


class Selection(Frozen):
    categories: tuple[str, ...] | None = None
    difficulties: tuple[str, ...] | None = None
    item_ids: tuple[str, ...] | None = None


class RunConfig(Frozen):
    name: str = Field(min_length=1)
    stage: Stage
    dataset: str  # path to the dataset manifest, relative to the config file
    prompts: str  # path to the prompt set, relative to the config file
    provider: ProviderConfig
    models: tuple[ModelConfig, ...] = Field(min_length=1)
    languages: tuple[str, ...] = Field(default=("ko", "en", "ja"), min_length=1)
    selection: Selection = Selection()
    repeats: int = Field(ge=1)
    run_seed: int
    scheduler_seed: int
    sampling: Sampling
    execution: Execution = Execution()

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if len({m.id for m in self.models}) != len(self.models):
            raise ValueError("duplicate model id")
        if len(set(self.languages)) != len(self.languages):
            raise ValueError("duplicate language")
        if (self.stage is Stage.MOCK) != (self.provider.kind == "mock"):
            raise ValueError("stage 'mock' and provider kind 'mock' must be used together")
        if self.stage is Stage.MAIN and (
            self.sampling.top_p is None or self.sampling.top_k is None
        ):
            raise ValueError("main runs must fix top_p and top_k explicitly")
        return self


def load_config(path: Path) -> RunConfig:
    return RunConfig.model_validate(yaml.safe_load(path.read_text("utf-8")))
