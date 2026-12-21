"""Synthetic responses for exercising the real execution path without network access."""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Mapping
from copy import deepcopy
from fractions import Fraction
from time import perf_counter

from prism.config import MockProvider
from prism.providers.base import ContextOverflow, FatalError, RequestTimeout, TransientError
from prism.types import (
    ChatRequest,
    EnvironmentInfo,
    JsonDict,
    ProviderResult,
    canonical_json,
    sha256_text,
)

WARMUP_MESSAGES = [
    {"role": "system", "content": "Follow the user's instruction."},
    {"role": "user", "content": "Reply with the word Ready."},
]

_SCENARIOS = (
    "correct",
    "wrong",
    "malformed",
    "missing_marker",
    "language_mismatch",
    "truncated",
    "no_usage",
    "transport_error",
    "transient_then_ok",
    "timeout",
    "fatal",
    "context_error",
    "empty",
)


class MockChatProvider:
    def __init__(self, config: MockProvider, answers: Mapping[str, str] | None = None) -> None:
        if config.scenario not in (*_SCENARIOS, "mixed"):
            raise ValueError(f"Unknown mock scenario: {config.scenario}")
        self._config = config
        self._answers = dict(answers or {})
        self._seen: Counter[str] = Counter()
        self.received_payloads: list[JsonDict] = []

    async def preflight(self, model: str) -> EnvironmentInfo:
        return EnvironmentInfo(
            {"engine": "mock", "synthetic": True, "scenario": self._config.scenario},
            {"model": model, "synthetic": True},
        )

    async def complete(self, request: ChatRequest) -> ProviderResult:
        start = perf_counter()
        payload = request.payload
        self.received_payloads.append(deepcopy(payload))
        try:
            async with asyncio.timeout(request.timeout_s):
                await asyncio.sleep(self._config.latency_s)
        except TimeoutError:
            raise RequestTimeout(
                "Synthetic inference deadline exceeded", latency_s=perf_counter() - start
            ) from None
        elapsed = perf_counter() - start
        user_message = str(payload["messages"][1]["content"])
        answer = self._answers.get(user_message)
        scenario = self._config.scenario
        key = canonical_json(payload)
        self._seen[key] += 1
        if scenario == "mixed":
            # Each payload keeps its scenario, so `fatal` here would make the run unfinishable.
            choices = [name for name in _SCENARIOS if name != "fatal"]
            scenario = choices[int(sha256_text(key)[:8], 16) % len(choices)]
        if payload["messages"] == WARMUP_MESSAGES:
            scenario, answer = "correct", "Ready"
        if answer is None:
            raise FatalError(
                "No synthetic answer is indexed for this user message", latency_s=elapsed
            )
        if scenario == "transport_error" or (
            scenario == "transient_then_ok" and self._seen[key] == 1
        ):
            raise TransientError("Synthetic transport error", latency_s=elapsed)
        if scenario == "timeout":
            raise RequestTimeout("Synthetic inference deadline exceeded", latency_s=elapsed)
        if scenario == "fatal":
            raise FatalError("Synthetic fatal error", latency_s=elapsed)
        if scenario == "context_error":
            raise ContextOverflow("Synthetic context error", latency_s=elapsed)

        wrong = "Y" if answer == "Z" else "Z"
        if scenario == "wrong" and len(answer) <= 64 and set(answer) <= set("0123456789./-+"):
            try:
                wrong = str(Fraction(answer) + 1)
            except (ValueError, ZeroDivisionError):
                pass
        system = payload["messages"][0]["content"]
        east_asian = any(
            "\u3040" <= char <= "\u9fff" or "\uac00" <= char <= "\ud7a3" for char in system
        )
        content = {
            "wrong": f"FINAL: {wrong}",
            "malformed": "FINAL:",
            "missing_marker": answer,
            "language_mismatch": (
                (
                    "한국어 문장으로만 문제 풀이 과정을 자세히 설명하겠습니다. "
                    "먼저 주어진 조건을 정리한 다음 계산 결과를 확인하겠습니다. "
                )
                if not east_asian
                else (
                    "The solution follows from the stated conditions. "
                    "I checked the answer against the original question. "
                )
            )
            + f"\nFINAL: {answer}",
            "empty": "",
        }.get(scenario, f"FINAL: {answer}")
        finish = "length" if scenario == "truncated" else "stop"
        raw = {"content": content, "finish_reason": finish, "synthetic": True}
        return ProviderResult(
            content=content,
            reasoning=None,
            finish_reason=finish,
            input_tokens=None if scenario == "no_usage" else 12,
            output_tokens=None if scenario == "no_usage" else 4,
            total_tokens=None if scenario == "no_usage" else 16,
            reasoning_tokens=None,
            latency_s=elapsed,
            ttft_s=None,
            generation_s=None,
            raw_response=canonical_json(raw),
            response_model=str(payload["model"]),
            backend_stats={"synthetic": True},
        )

    async def aclose(self) -> None:
        pass
