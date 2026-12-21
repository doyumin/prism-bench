"""Shared contracts. Every module depends on these; change them deliberately.

Nothing here performs I/O.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

JsonDict = dict[str, Any]


class Stage(StrEnum):
    MOCK = "mock"
    PILOT = "pilot"
    MAIN = "main"
    EXPLORATORY = "exploratory"


class RunStatus(StrEnum):
    CREATED = "created"
    RUNNING = "running"
    PAUSED = "paused"  # operator pause or clean interrupt; resumable
    HALTED = "halted"  # configuration/server problem; resumable after a fix
    CANCELLED = "cancelled"  # terminal
    COMPLETED = "completed"  # terminal


class TrialState(StrEnum):
    PENDING = "pending"
    COMPLETED = "completed"  # the model produced a finished response (right, wrong or truncated)
    TECHNICAL_FAILURE = "technical_failure"  # transport retries exhausted
    TIMEOUT = "timeout"
    CONTEXT_ERROR = "context_error"  # prompt/output rejected for context size


class AttemptOutcome(StrEnum):
    COMPLETED = "completed"
    TRANSPORT_ERROR = "transport_error"
    TIMEOUT = "timeout"
    CONTEXT_ERROR = "context_error"
    FATAL_ERROR = "fatal_error"
    INTERRUPTED = "interrupted"


class Correctness(StrEnum):
    CORRECT = "correct"
    INCORRECT = "incorrect"
    UNRESOLVED = "unresolved"


class FormatStatus(StrEnum):
    OK = "ok"
    DECORATED = "decorated"  # marker found but wrapped in markdown/LaTeX or a variant spelling
    NOT_LAST_LINE = "not_last_line"
    MULTIPLE_MARKERS = "multiple_markers"
    NEXT_LINE = "next_line"  # marker value continued on the next nonempty line
    BOXED_FALLBACK = "boxed_fallback"  # no marker, so the visible LaTeX box was considered
    MALFORMED = "malformed"  # marker present, value empty or unparseable
    MISSING = "missing"


class GenerationStatus(StrEnum):
    COMPLETE = "complete"
    TRUNCATED = "truncated"  # finish_reason == "length"
    EMPTY = "empty"
    OTHER = "other"  # unrecognised or absent finish reason


class LanguageStatus(StrEnum):
    COMPLIANT = "compliant"
    MISMATCH = "mismatch"
    MIXED = "mixed"
    UNKNOWN = "unknown"


def canonical_json(value: Any) -> str:
    """Stable serialisation used for every hash. Keeps Korean/Japanese text unescaped."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def trial_seed(run_seed: int, item_id: str, repeat: int) -> int:
    """Seed for one trial. Language and model are excluded ON PURPOSE so matched versions pair."""
    digest = hashlib.sha256(canonical_json([run_seed, item_id, repeat]).encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


@dataclass(frozen=True, slots=True, order=True)
class TrialKey:
    model: str  # RunConfig.models[].id
    item_id: str
    language: str
    repeat: int  # zero-based


def schedule_rank(scheduler_seed: int, key: TrialKey) -> str:
    """Hash-based shuffle rank: reproducible across Python versions, unlike random.shuffle."""
    return sha256_text(
        canonical_json([scheduler_seed, key.model, key.repeat, key.item_id, key.language])
    )


@dataclass(frozen=True, slots=True)
class ChatRequest:
    """One stateless request. `payload` is the exact JSON body that is sent and persisted."""

    payload: JsonDict
    timeout_s: float


@dataclass(frozen=True, slots=True)
class ProviderResult:
    """A finished response. Unknown metrics are None, never 0. Times are client-observed."""

    content: str
    reasoning: str | None
    finish_reason: str | None
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    reasoning_tokens: int | None
    latency_s: float
    ttft_s: float | None  # first reasoning OR content delta
    generation_s: float | None  # first delta to last delta
    raw_response: str  # verbatim body, or verbatim SSE data payloads joined by "\n"
    response_model: str | None = None
    backend_stats: JsonDict | None = None


@dataclass(frozen=True, slots=True)
class EnvironmentInfo:
    """What preflight observed for one model. `fingerprint_fields` must be stable across calls."""

    fingerprint_fields: JsonDict  # e.g. quantization, format, context_length, engine
    details: JsonDict = field(default_factory=dict)
    warnings: tuple[str, ...] = ()

    @property
    def fingerprint(self) -> str:
        return sha256_text(canonical_json(self.fingerprint_fields))


@dataclass(frozen=True, slots=True)
class Grade:
    correctness: Correctness
    generation_status: GenerationStatus
    format_status: FormatStatus
    language_status: LanguageStatus
    parsed_answer: str | None  # normalised, for consistency analysis
    reason: str  # short machine-stable code, optionally ": detail"
    needs_review: bool
    scorer_version: str
    language_detail: JsonDict = field(default_factory=dict)
