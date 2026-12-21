"""Provider contract and the error taxonomy that drives retry decisions."""

from __future__ import annotations

from typing import Protocol

from prism.types import AttemptOutcome, ChatRequest, EnvironmentInfo, ProviderResult


class ProviderError(Exception):
    """No valid finished response. Whatever arrived is kept for the audit log."""

    outcome: AttemptOutcome = AttemptOutcome.TRANSPORT_ERROR

    def __init__(
        self,
        message: str,
        *,
        http_status: int | None = None,
        partial_raw: str | None = None,
        latency_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.http_status = http_status
        self.partial_raw = partial_raw
        self.latency_s = latency_s


class TransientError(ProviderError):
    """Network trouble, 408/429/5xx, or a stream that ended early. Bounded retry."""


class RequestTimeout(ProviderError):
    """Total wall-clock deadline exceeded. Retried only if the manifest says so."""

    outcome = AttemptOutcome.TIMEOUT


class ContextOverflow(ProviderError):
    """The backend rejected this trial for context size. Terminal for the trial, never retried."""

    outcome = AttemptOutcome.CONTEXT_ERROR


class FatalError(ProviderError):
    """Configuration, model-not-loaded, auth or OOM. Halts the run; the trial stays pending."""

    outcome = AttemptOutcome.FATAL_ERROR


class Provider(Protocol):
    async def preflight(self, model: str) -> EnvironmentInfo:
        """Verify the model is ALREADY loaded and describe it. Never trigger a load."""
        ...

    async def complete(self, request: ChatRequest) -> ProviderResult: ...

    async def aclose(self) -> None: ...
