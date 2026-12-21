"""Stateless, streaming OpenAI-compatible inference."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
from collections.abc import Awaitable, Callable
from pathlib import Path
from time import perf_counter

import httpx

from prism.config import OpenAIProvider, is_loopback
from prism.providers.base import (
    ContextOverflow,
    FatalError,
    ProviderError,
    RequestTimeout,
    TransientError,
)
from prism.types import ChatRequest, EnvironmentInfo, JsonDict, ProviderResult


def _object(value: object) -> JsonDict:
    return value if isinstance(value, dict) else {}


def _list(value: object) -> list[object]:
    return value if isinstance(value, list) else []


def _field[T](source: JsonDict, name: str, kind: type[T]) -> T | None:
    value = source.get(name)
    return value if isinstance(value, kind) and (kind is not int or type(value) is int) else None


_FATAL_DIAGNOSTIC = re.compile(
    r"\boom\b|out of memory|insufficient memory|not enough memory|"
    r"no models? loaded|failed to load model|model must be loaded|"
    r"model[^.\n]{0,80}(?:not (?:currently )?loaded|isn't loaded|unloaded|"
    r"not found|crashed|process exited)"
)
_CONTEXT_DIAGNOSTIC = re.compile(
    r"context (?:length|window|overflow|size|limit|exceeded)|"
    r"exceeds the context|too many tokens for"
)
_CLIENT_ERROR_DIAGNOSTIC = re.compile(
    r"authentication error|invalid api key|permission denied|invalid request error"
)


def _classify_error(status: int | None, body: str, *, raw: str, latency_s: float) -> ProviderError:
    """Use the same HTTP retry policy and diagnostics for response and SSE errors."""
    message = " ".join(body.lower().replace("_", " ").replace("-", " ").split())
    error: type[ProviderError]
    if status is not None and 300 <= status < 400:
        error, reason = FatalError, "Backend redirected the request"
    elif _FATAL_DIAGNOSTIC.search(message):
        error, reason = FatalError, "Backend reported a model loading, crash, or memory error"
    elif _CONTEXT_DIAGNOSTIC.search(message):
        error, reason = ContextOverflow, "Backend reported a context limit"
    elif status is None and _CLIENT_ERROR_DIAGNOSTIC.search(message):
        error, reason = FatalError, "Backend rejected the request"
    elif status in {408, 429, 500, 502, 503, 504} or status is None:
        error, reason = TransientError, "Backend reported a retryable error"
    else:
        error, reason = FatalError, "Backend rejected the request"
    return error(reason, http_status=status, partial_raw=raw, latency_s=latency_s)


RuntimeProbe = Callable[[], Awaitable[list[str] | None]]


def parse_selected_runtimes(output: str) -> list[str]:
    """Names with versions of the engines marked as selected by `lms runtime ls`."""
    return sorted(line.split()[0] for line in output.splitlines() if "✓" in line)


async def _probe_runtimes() -> list[str] | None:
    """The REST API does not expose engine versions, and an auto-update would change results."""
    lms = shutil.which("lms") or str(Path.home() / ".lmstudio/bin/lms")
    try:
        process = await asyncio.create_subprocess_exec(
            lms,
            "runtime",
            "ls",
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
    except OSError:
        return None
    try:
        async with asyncio.timeout(15.0):
            output, _ = await process.communicate()
    except TimeoutError:
        process.kill()
        await process.wait()
        return None
    runtimes = parse_selected_runtimes(output.decode("utf-8", errors="replace"))
    return runtimes if process.returncode == 0 and runtimes else None


async def _no_runtimes() -> list[str] | None:
    return None


class OpenAICompatibleProvider:
    def __init__(
        self,
        config: OpenAIProvider,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        runtime_probe: RuntimeProbe | None = None,
    ) -> None:
        local = transport is None and is_loopback(config.base_url)
        self._runtime_probe = runtime_probe or (_probe_runtimes if local else _no_runtimes)
        self._flavor = config.flavor
        self._api_key = os.environ.get(config.api_key_env) if config.api_key_env else None
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else None
        self._client = httpx.AsyncClient(
            base_url=config.base_url,
            headers=headers,
            trust_env=False,
            follow_redirects=False,
            timeout=None,
            transport=transport,
        )

    def _redact(self, text: str) -> str:
        if not self._api_key:
            return text
        escaped_key = json.dumps(self._api_key, ensure_ascii=False)[1:-1]
        return text.replace(escaped_key, "[REDACTED]").replace(self._api_key, "[REDACTED]")

    def _safe_detail(self, value: object) -> object:
        if isinstance(value, str):
            return self._redact(value)
        if isinstance(value, dict):
            return {self._redact(str(key)): self._safe_detail(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._safe_detail(item) for item in value]
        return value

    def _safe_details(self, fields: JsonDict) -> JsonDict:
        return _object(self._safe_detail(fields))

    async def aclose(self) -> None:
        await self._client.aclose()

    async def preflight(self, model: str) -> EnvironmentInfo:
        endpoint = "/api/v1/models" if self._flavor == "lmstudio" else "/v1/models"
        start = perf_counter()
        try:
            async with asyncio.timeout(30.0):
                response = await self._client.get(endpoint)
        except (TimeoutError, httpx.HTTPError):
            raise FatalError("Could not query the backend model list") from None
        if not response.is_success:
            raw = self._redact(response.text)
            raise _classify_error(
                response.status_code, raw, raw=raw, latency_s=perf_counter() - start
            )
        try:
            data = _object(response.json())
        except ValueError:
            raise FatalError("Backend returned an invalid model list") from None

        if self._flavor == "generic":
            advertised = data.get("data")
            listed = (
                any(_object(entry).get("id") == model for entry in advertised)
                if isinstance(advertised, list)
                else None
            )
            return EnvironmentInfo(
                {"engine": "openai_compatible", "loaded_state": None},
                {"listed": listed},
                ("The model list cannot verify whether the model is loaded.",),
            )
        return self._loaded_model(model, data, await self._runtime_probe())

    def _loaded_model(
        self, model: str, data: JsonDict, runtimes: list[str] | None
    ) -> EnvironmentInfo:
        models = [entry for value in _list(data.get("models")) if (entry := _object(value))]
        loaded = [
            (entry, instance)
            for entry in models
            for value in _list(entry.get("loaded_instances"))
            if (instance := _object(value))
        ]
        matches = [
            (entry, instance) for entry, instance in loaded if instance.get("id") == model
        ] or [(entry, instance) for entry, instance in loaded if entry.get("key") == model]
        if len(matches) != 1:
            raise FatalError(
                "No unique loaded instance matched. Load the model in LM Studio and use its "
                "loaded instance ID."
            )

        entry, instance = matches[0]
        runtime = _object(instance.get("config"))
        quantization = _object(entry.get("quantization"))
        bits = quantization.get("bits_per_weight")
        variant = entry.get("selected_variant")
        fields = self._safe_details(
            {
                "engine": "lmstudio",
                "loaded_state": True,
                "selected_runtimes": runtimes,
                "key": _field(entry, "key", str),
                "type": _field(entry, "type", str),
                "instance_id": _field(instance, "id", str),
                "instance_engine": _field(instance, "engine", str),
                "architecture": _field(entry, "architecture", str),
                "format": _field(entry, "format", str),
                "quantization": _field(quantization, "name", str),
                "bits_per_weight": bits if type(bits) in (int, float) else None,
                "params_string": _field(entry, "params_string", str),
                "size_bytes": _field(entry, "size_bytes", int),
                "max_context_length": _field(entry, "max_context_length", int),
                "selected_variant": variant if isinstance(variant, (str, dict)) else None,
                "context_length": _field(runtime, "context_length", int),
                "parallel": _field(runtime, "parallel", int),
                "eval_batch_size": _field(runtime, "eval_batch_size", int),
                "flash_attention": _field(runtime, "flash_attention", bool),
            }
        )
        capabilities = entry.get("capabilities")
        details = self._safe_details(
            {"capabilities": capabilities if isinstance(capabilities, (dict, list)) else None}
        )
        other_llms = any(
            candidate.get("type") == "llm" and candidate_instance is not instance
            for candidate, candidate_instance in loaded
        )
        warnings = []
        if other_llms:
            warnings.append("Other LLM instances are also loaded in LM Studio.")
        if runtimes is None:
            warnings.append("The inference engine version could not be determined.")
        return EnvironmentInfo(fields, details, tuple(warnings))

    async def complete(self, request: ChatRequest) -> ProviderResult:
        start = perf_counter()
        first_delta: float | None = None
        last_delta: float | None = None
        data_lines: list[str] = []
        event_type = ""
        raw_events: list[str] = []
        content: list[str] = []
        reasoning: list[str] = []
        finish_reason: str | None = None
        response_model: str | None = None
        usage: JsonDict = {}
        stats: JsonDict | None = None

        def partial_raw() -> str:
            return self._redact("\n".join(raw_events + data_lines))

        try:
            async with (
                asyncio.timeout(request.timeout_s),
                self._client.stream(
                    "POST", "/v1/chat/completions", json=request.payload
                ) as response,
            ):
                if not response.is_success:
                    body = (await response.aread()).decode("utf-8", errors="replace")
                    raise _classify_error(
                        response.status_code,
                        body,
                        raw=self._redact(body),
                        latency_s=perf_counter() - start,
                    )
                response.encoding = "utf-8"
                async for line in response.aiter_lines():
                    if line:
                        field, separator, value = line.partition(":")
                        value = value.removeprefix(" ") if separator else ""
                        if field == "event":
                            event_type = value
                        elif field == "data":
                            data_lines.append(value)
                        continue
                    labeled_error = event_type == "error"
                    event_type = ""
                    if not data_lines:
                        continue
                    event = "\n".join(data_lines)
                    data_lines.clear()
                    raw_events.append(event)
                    if event.strip() == "[DONE]":
                        break
                    try:
                        chunk = _object(json.loads(event))
                    except ValueError:
                        raise TransientError(
                            "Invalid SSE data",
                            partial_raw=partial_raw(),
                            latency_s=perf_counter() - start,
                        ) from None
                    if labeled_error or chunk.get("error") is not None:
                        error = _object(chunk.get("error", chunk))
                        code = error.get("status", error.get("status_code", error.get("code")))
                        status = code if type(code) is int else None
                        if (
                            isinstance(code, str)
                            and len(code) == 3
                            and code.isascii()
                            and code.isdigit()
                        ):
                            status = int(code)
                        raise _classify_error(
                            status,
                            self._redact(event),
                            raw=partial_raw(),
                            latency_s=perf_counter() - start,
                        )
                    response_model = _field(chunk, "model", str) or response_model
                    # Observed: LM Studio answers an unknown model name with whichever model is
                    # loaded, so a swap during a run would otherwise mix models silently.
                    if (
                        self._flavor == "lmstudio"
                        and response_model is not None
                        and response_model != request.payload.get("model")
                    ):
                        raise FatalError(
                            "The backend answered with a different model than requested",
                            partial_raw=partial_raw(),
                            latency_s=perf_counter() - start,
                        )
                    usage = _field(chunk, "usage", dict) or usage
                    stats = _field(chunk, "stats", dict) or stats
                    choices = _list(chunk.get("choices"))
                    if not choices:
                        continue
                    choice = _object(choices[0])
                    finish_reason = _field(choice, "finish_reason", str) or finish_reason
                    delta = _object(choice.get("delta"))
                    text = _field(delta, "content", str)
                    trace = _field(delta, "reasoning_content", str) or _field(
                        delta, "reasoning", str
                    )
                    if text or trace:
                        last_delta = perf_counter()
                        if first_delta is None:
                            first_delta = last_delta
                    if text:
                        content.append(text)
                    if trace:
                        reasoning.append(trace)
        except TimeoutError:
            # Once finish_reason has arrived the answer is final. Asking again because only the
            # usage chunk or [DONE] is missing would replace a finished response.
            if finish_reason is None:
                raise RequestTimeout(
                    "Inference deadline exceeded",
                    partial_raw=partial_raw(),
                    latency_s=perf_counter() - start,
                ) from None
        except (httpx.HTTPError, UnicodeError):
            if finish_reason is None:
                raise TransientError(
                    "Inference transport failed",
                    partial_raw=partial_raw(),
                    latency_s=perf_counter() - start,
                ) from None

        latency = perf_counter() - start
        if finish_reason is None:
            raise TransientError(
                "Inference stream ended early", partial_raw=partial_raw(), latency_s=latency
            )
        return ProviderResult(
            content=self._redact("".join(content)),
            reasoning=self._redact("".join(reasoning)) if reasoning else None,
            finish_reason=self._redact(finish_reason),
            input_tokens=_field(usage, "prompt_tokens", int),
            output_tokens=_field(usage, "completion_tokens", int),
            total_tokens=_field(usage, "total_tokens", int),
            reasoning_tokens=_field(
                _object(usage.get("completion_tokens_details")), "reasoning_tokens", int
            ),
            latency_s=latency,
            ttft_s=first_delta - start if first_delta is not None else None,
            generation_s=(
                last_delta - first_delta
                if last_delta is not None and first_delta is not None
                else None
            ),
            raw_response=partial_raw(),
            response_model=self._redact(response_model) if response_model is not None else None,
            backend_stats=self._safe_details(stats) if stats is not None else None,
        )
