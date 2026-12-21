from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

import httpx
import pytest
from pydantic import ValidationError

from prism.config import MockProvider, OpenAIProvider
from prism.providers.base import ContextOverflow, FatalError, RequestTimeout, TransientError
from prism.providers.factory import build_provider
from prism.providers.mock import MockChatProvider
from prism.providers.openai_compatible import OpenAICompatibleProvider, parse_selected_runtimes
from prism.types import ChatRequest, JsonDict


def _request(timeout_s: float = 2) -> ChatRequest:
    return ChatRequest(
        {
            "model": "model-loaded",
            "messages": [
                {"role": "system", "content": "System"},
                {"role": "user", "content": "User"},
            ],
            "stream": True,
            "stream_options": {"include_usage": True},
            "seed": 2,
        },
        timeout_s,
    )


def _config() -> OpenAIProvider:
    return OpenAIProvider(kind="openai_compatible", base_url="http://localhost:40123")


def test_factory_and_remote_urls() -> None:
    assert isinstance(build_provider(MockProvider(kind="mock")), MockChatProvider)
    with pytest.raises(ValidationError, match="not loopback"):
        OpenAIProvider(kind="openai_compatible", base_url="https://example.invalid")


async def test_sse_events_crlf_comments_usage_and_raw_payload() -> None:
    data = [
        ' {"model": "model-loaded", "choices":[{"delta":{"reasoning":"思考 "}}],',
        ' "usage": null}',
        '{"choices":[{"delta":{"reasoning_content":"추론","content":"答え\\"です"},"finish_reason":"stop"}]}',
        '{"choices":[],"usage":{"prompt_tokens":8,"completion_tokens":3,"total_tokens":11,'
        '"completion_tokens_details":{"reasoning_tokens":2}}}',
    ]
    response_text = (
        f": heartbeat\r\ndata: {data[0]}\r\n: note\r\ndata: {data[1]}\r\n\r\n"
        f"data:{data[2]}\r\n\r\ndata: {data[3]}\r\n\r\ndata: [DONE]\r\n\r\n"
    )

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        assert json.loads(request.content) == _request().payload
        return httpx.Response(200, content=response_text.encode())

    provider = OpenAICompatibleProvider(_config(), transport=httpx.MockTransport(handle))
    try:
        result = await provider.complete(_request())
    finally:
        await provider.aclose()
    assert result.content == '答え"です'
    assert result.reasoning == "思考 추론"
    assert result.finish_reason == "stop"
    assert result.raw_response == "\n".join([*data, "[DONE]"])
    assert (
        result.input_tokens,
        result.output_tokens,
        result.total_tokens,
        result.reasoning_tokens,
    ) == (8, 3, 11, 2)
    assert result.ttft_s is not None and result.generation_s is not None


async def test_stream_without_finish_reason_is_transient_and_keeps_partial_data() -> None:
    data = '{"choices":[{"delta":{"content":"部分"}}]}'
    provider = OpenAICompatibleProvider(
        _config(),
        transport=httpx.MockTransport(lambda r: httpx.Response(200, text=f"data: {data}\n\n")),
    )
    try:
        with pytest.raises(TransientError, match="ended early") as exc:
            await provider.complete(_request())
    finally:
        await provider.aclose()
    assert exc.value.partial_raw == data


class FinishedThenBroken(httpx.AsyncByteStream):
    def __init__(self, ending: str) -> None:
        self.ending = ending

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield (b'data: {"choices":[{"delta":{"content":"FINAL: 12"},"finish_reason":"stop"}]}\n\n')
        if self.ending == "reset":
            raise httpx.ReadError("connection reset")
        if self.ending == "hang":
            await asyncio.sleep(5)


@pytest.mark.parametrize("ending", ["eof", "reset", "hang"])
async def test_finished_answer_survives_a_lost_tail(ending: str) -> None:
    """Retrying here would replace a finished response with a second sample."""
    provider = OpenAICompatibleProvider(
        _config(),
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, stream=FinishedThenBroken(ending))
        ),
    )
    try:
        result = await provider.complete(_request(0.05))
    finally:
        await provider.aclose()
    assert (result.content, result.finish_reason) == ("FINAL: 12", "stop")
    assert result.input_tokens is None and result.output_tokens is None


def test_selected_runtimes_are_parsed() -> None:
    output = (
        "LLM ENGINE             SELECTED    MODEL FORMAT\n"
        "llama.cpp-mac@2.84.0      ✓            GGUF    \n"
        "llama.cpp-mac@2.83.0                   GGUF    \n"
        "mlx-llm-mac@1.15.2        ✓            MLX     \n"
    )
    assert parse_selected_runtimes(output) == ["llama.cpp-mac@2.84.0", "mlx-llm-mac@1.15.2"]


async def test_engine_version_changes_the_fingerprint() -> None:
    body = {"models": [{"type": "llm", "key": "m", "loaded_instances": [{"id": "m"}]}]}

    async def fingerprint(version: str) -> str:
        async def probe() -> list[str] | None:
            return [version]

        provider = OpenAICompatibleProvider(
            _config(),
            transport=httpx.MockTransport(lambda r: httpx.Response(200, json=body)),
            runtime_probe=probe,
        )
        try:
            return (await provider.preflight("m")).fingerprint
        finally:
            await provider.aclose()

    assert await fingerprint("mlx@1") == await fingerprint("mlx@1")
    assert await fingerprint("mlx@1") != await fingerprint("mlx@2")


@pytest.mark.parametrize(
    ("status", "message", "error"),
    [
        (408, "request timed out", TransientError),
        (429, "rate limited", TransientError),
        (500, "temporary problem", TransientError),
        (502, "temporary problem", TransientError),
        (503, "temporary problem", TransientError),
        (504, "temporary problem", TransientError),
        (503, "Model is not loaded", FatalError),
        (500, "out of memory", FatalError),
        (502, "model process crashed", FatalError),
        (400, "maximum context length exceeded", ContextOverflow),
        (503, "context_length_exceeded", ContextOverflow),
        (400, "bad request", FatalError),
        (401, "unauthorized", FatalError),
        (307, "redirect", FatalError),
    ],
)
async def test_http_error_mapping_and_redirects(
    status: int,
    message: str,
    error: type[Exception],
) -> None:
    seen: list[httpx.URL] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request.url)
        return httpx.Response(
            status, text=message, headers={"location": "https://unreachable.invalid"}
        )

    provider = OpenAICompatibleProvider(_config(), transport=httpx.MockTransport(handle))
    try:
        with pytest.raises(error):
            await provider.complete(_request())
    finally:
        await provider.aclose()
    assert len(seen) == 1


@pytest.mark.parametrize(
    ("code", "message", "error"),
    [
        ("503", "failed to load model", FatalError),
        (429, "retry", TransientError),
        (400, "context window exceeded", ContextOverflow),
    ],
)
async def test_midstream_errors_use_same_mapping(
    code: int | str,
    message: str,
    error: type[Exception],
) -> None:
    chunk = '{"choices":[{"delta":{"content":"partial"}}]}'
    data = json.dumps({"error": {"message": message, "code": code}})
    provider = OpenAICompatibleProvider(
        _config(),
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, text=f"data: {chunk}\n\ndata: {data}\n\n")
        ),
    )
    try:
        with pytest.raises(error) as exc:
            await provider.complete(_request())
    finally:
        await provider.aclose()
    assert isinstance(exc.value, (FatalError, TransientError, ContextOverflow))
    assert exc.value.partial_raw == chunk + "\n" + data


class DripStream(httpx.AsyncByteStream):
    async def __aiter__(self) -> AsyncIterator[bytes]:
        for _ in range(5):
            await asyncio.sleep(0.01)
            yield b": heartbeat\n\n"
        yield b'data: {"choices":[{"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'


async def test_deadline_is_total_and_external_cancellation_survives() -> None:
    provider = OpenAICompatibleProvider(
        _config(), transport=httpx.MockTransport(lambda r: httpx.Response(200, stream=DripStream()))
    )
    try:
        with pytest.raises(RequestTimeout):
            await provider.complete(_request(0.03))
        task = asyncio.create_task(provider.complete(_request()))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        await provider.aclose()


async def test_api_key_redacted_from_results_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "secret-code-9283"
    monkeypatch.setenv("PRISM_TEST_SECRET", secret)
    replies = iter(
        [
            httpx.Response(503, text=f"Error: {secret}"),
            httpx.Response(
                200,
                text=f'data: {{"choices":[{{"delta":{{"content":"{secret}"}},'
                '"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
            ),
        ]
    )

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer " + secret
        return next(replies)

    config = _config().model_copy(update={"api_key_env": "PRISM_TEST_SECRET"})
    provider = OpenAICompatibleProvider(config, transport=httpx.MockTransport(handle))
    monkeypatch.setenv("PRISM_TEST_SECRET", "changed-after-construction")
    try:
        with pytest.raises(TransientError) as exc:
            await provider.complete(_request())
        result = await provider.complete(_request())
        assert all(
            secret not in str(value)
            for value in (
                exc.value,
                exc.value.partial_raw,
                result,
                repr(provider),
                repr(config),
            )
        )
        assert result.content == "[REDACTED]"
    finally:
        await provider.aclose()


async def test_lmstudio_uses_instance_id_before_key_and_warns_on_other_models() -> None:
    models: list[JsonDict] = [
        {
            "type": "llm",
            "key": "alias",
            "architecture": "test",
            "format": "gguf",
            "quantization": {"name": "Q4", "bits_per_weight": 4.5},
            "size_bytes": 123,
            "loaded_instances": [
                {"id": "model-loaded", "config": {"context_length": 4096, "parallel": 2}}
            ],
        },
        {"type": "llm", "key": "model-loaded", "loaded_instances": [{"id": "other"}]},
    ]
    provider = OpenAICompatibleProvider(
        _config(),
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"models": models})),
    )
    try:
        environment = await provider.preflight("model-loaded")
        assert environment.fingerprint_fields["architecture"] == "test"
        assert environment.fingerprint_fields["quantization"] == "Q4"
        assert environment.fingerprint_fields["context_length"] == 4096
        assert environment.fingerprint_fields["parallel"] == 2
        assert environment.fingerprint_fields["flash_attention"] is None
        assert environment.fingerprint_fields["max_context_length"] is None
        assert environment.warnings
        models[0]["loaded_instances"].append({"id": "second"})
        with pytest.raises(FatalError, match="Load the model"):
            await provider.preflight("alias")
    finally:
        await provider.aclose()


async def test_generic_preflight_marks_loading_state_unknown() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET" and request.url.path == "/v1/models"
        return httpx.Response(200, json={"data": [{"id": "model-loaded"}]})

    config = _config().model_copy(update={"flavor": "generic"})
    provider = OpenAICompatibleProvider(config, transport=httpx.MockTransport(handle))
    try:
        info = await provider.preflight("model-loaded")
    finally:
        await provider.aclose()
    assert info.fingerprint_fields["loaded_state"] is None
    assert info.details["listed"] is True


async def test_named_error_event_without_error_wrapper() -> None:
    data = '{"status_code":503,"message":"The requested model is not currently loaded"}'
    provider = OpenAICompatibleProvider(
        _config(),
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, text=f"event: error\ndata: {data}\n\n"),
        ),
    )
    try:
        with pytest.raises(FatalError) as exc:
            await provider.complete(_request())
    finally:
        await provider.aclose()
    assert exc.value.partial_raw == data
    assert exc.value.http_status == 503


async def test_answer_from_another_model_is_fatal() -> None:
    chunk = '{"model":"other","choices":[{"delta":{"content":"FINAL: 1"},"finish_reason":"stop"}]}'
    provider = OpenAICompatibleProvider(
        _config(),
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, text=f"data: {chunk}\n\ndata: [DONE]\n\n")
        ),
    )
    try:
        with pytest.raises(FatalError, match="different model"):
            await provider.complete(ChatRequest({"model": "wanted", "messages": []}, 5))
    finally:
        await provider.aclose()
