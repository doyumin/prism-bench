"""Export a run as CSV/JSONL plus its manifest.

Missing values are empty in CSV and null in JSON, never 0. Text is written as stored (UTF-8, no
normalisation). The automatic grade, the human review and the final correctness are separate fields.
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any, Literal

from prism import __version__
from prism.storage import Storage
from prism.types import JsonDict, canonical_json, sha256_text

ExportFormat = Literal["csv", "jsonl", "all"]

REVIEW_NONE = "none"
REVIEW_CURRENT = "current"
REVIEW_STALE = "stale"  # the review judged an older grade; it does not carry over

TRIAL_COLUMNS: tuple[str, ...] = (
    "run_id", "stage", "synthetic",
    "trial_id", "position", "model", "item_id", "item_group", "origin_language", "source_kind",
    "category", "subcategory", "difficulty", "language", "repeat", "seed",
    "state", "attempt_count", "attempt_outcomes",
    "system_prompt", "user_prompt", "expected_answer",
    "temperature", "max_tokens", "top_p", "top_k", "request_json",
    "attempt_id", "attempt_no", "environment_id", "environment_fingerprint", "in_flight",
    "started_at", "ended_at", "outcome", "latency_s", "ttft_s", "generation_s",
    "tokens_per_second", "input_tokens", "output_tokens", "total_tokens", "reasoning_tokens",
    "finish_reason", "response_model", "http_status", "error_type", "error_message",
    "response_content", "response_reasoning", "raw_response",
    "grade_id", "scorer_version", "graded_at", "auto_correctness", "parsed_answer",
    "grade_reason", "needs_review", "generation_status", "format_status", "language_status",
    "language_detail",
    "review_id", "review_state", "review_grade_id", "review_decision", "review_reviewer",
    "review_reason", "reviewed_at", "review_scorer_version",
    "final_correctness", "final_source",
)  # fmt: skip


@dataclass(frozen=True, slots=True)
class Resolution:
    """What counts as the answer's correctness for one trial."""

    final: str | None  # None: no grade (pending, failed, or not yet graded)
    source: str | None  # "review" | "grade" | None
    review_state: str  # REVIEW_NONE | REVIEW_CURRENT | REVIEW_STALE


def resolve_final(trial: Mapping[str, Any]) -> Resolution:
    """A review of the CURRENT grade wins; a review of an older grade is stale, not inherited."""
    grade = trial.get("grade")
    review = trial.get("review")
    if review is None:
        state = REVIEW_NONE
    elif grade is not None and review["grade_id"] == grade["id"]:
        state = REVIEW_CURRENT
    else:
        state = REVIEW_STALE
    if grade is None:
        return Resolution(None, None, state)
    if state == REVIEW_CURRENT and review is not None:
        return Resolution(str(review["decision"]), "review", state)
    return Resolution(str(grade["correctness"]), "grade", state)


def _tokens_per_second(attempt: Mapping[str, Any] | None) -> float | None:
    if attempt is None:
        return None
    tokens, seconds = attempt.get("output_tokens"), attempt.get("generation_s")
    if tokens is None or seconds is None or seconds <= 0:
        return None
    return float(tokens) / float(seconds)


def _json_or_none(text: str | None) -> Any:
    return None if text is None else json.loads(text)


def _stamp(run: Mapping[str, Any]) -> JsonDict:
    return {"run_id": run["id"], "stage": run["stage"], "synthetic": bool(run["synthetic"])}


def trial_rows(storage: Storage, run_id: str) -> list[JsonDict]:
    """One row per logical trial of every state, ordered by schedule position."""
    run = storage.get_run(run_id)
    items = storage.get_items(run_id)
    trials = storage.get_trials(run_id)
    attempts_by_trial: dict[int, list[JsonDict]] = {}
    for attempt in storage.get_attempts(run_id):
        attempts_by_trial.setdefault(attempt["trial_id"], []).append(attempt)
    fingerprints = {env["id"]: env["fingerprint"] for env in storage.get_environments(run_id)}
    stamp = _stamp(run)
    rows: list[JsonDict] = []
    for trial in trials:
        item = items[trial["item_id"]]
        request = trial["request"]
        messages = request.get("messages", [])
        attempts = attempts_by_trial.get(trial["id"], [])
        # The evidence the grade is about: the latest attempt that has a result.
        final = next((a for a in reversed(attempts) if a["outcome"] is not None), None)
        grade, review = trial["grade"], trial["review"]
        resolution = resolve_final(trial)
        environment_id = final["environment_id"] if final else None
        rows.append(
            {
                **stamp,
                "trial_id": trial["id"],
                "position": trial["position"],
                "model": trial["model"],
                "item_id": trial["item_id"],
                "item_group": item["item_group"],
                "origin_language": item["origin_language"],
                "source_kind": item["source"]["kind"],
                "category": item["category"],
                "subcategory": item.get("subcategory"),
                "difficulty": item["difficulty"],
                "language": trial["language"],
                "repeat": trial["repeat"],
                "seed": trial["seed"],
                "state": trial["state"],
                "attempt_count": len(attempts),
                "attempt_outcomes": [a["outcome"] for a in attempts],
                "system_prompt": messages[0]["content"] if len(messages) > 0 else None,
                "user_prompt": messages[1]["content"] if len(messages) > 1 else None,
                "expected_answer": item["answer"],
                "temperature": request.get("temperature"),
                "max_tokens": request.get("max_tokens"),
                "top_p": request.get("top_p"),
                "top_k": request.get("top_k"),
                "request_json": request,
                "attempt_id": final["id"] if final else None,
                "attempt_no": final["attempt_no"] if final else None,
                "environment_id": environment_id,
                "environment_fingerprint": fingerprints.get(environment_id)
                if environment_id is not None
                else None,
                "in_flight": final["in_flight"] if final else None,
                "started_at": final["started_at"] if final else None,
                "ended_at": final["ended_at"] if final else None,
                "outcome": final["outcome"] if final else None,
                "latency_s": final["latency_s"] if final else None,
                "ttft_s": final["ttft_s"] if final else None,
                "generation_s": final["generation_s"] if final else None,
                "tokens_per_second": _tokens_per_second(final),
                "input_tokens": final["input_tokens"] if final else None,
                "output_tokens": final["output_tokens"] if final else None,
                "total_tokens": final["total_tokens"] if final else None,
                "reasoning_tokens": final["reasoning_tokens"] if final else None,
                "finish_reason": final["finish_reason"] if final else None,
                "response_model": final["response_model"] if final else None,
                "http_status": final["http_status"] if final else None,
                "error_type": final["error_type"] if final else None,
                "error_message": final["error_message"] if final else None,
                "response_content": final["content"] if final else None,
                "response_reasoning": final["reasoning"] if final else None,
                "raw_response": final["raw_response"] if final else None,
                "grade_id": grade["id"] if grade else None,
                "scorer_version": grade["scorer_version"] if grade else None,
                "graded_at": grade["graded_at"] if grade else None,
                "auto_correctness": grade["correctness"] if grade else None,
                "parsed_answer": grade["parsed_answer"] if grade else None,
                "grade_reason": grade["reason"] if grade else None,
                "needs_review": bool(grade["needs_review"]) if grade else None,
                "generation_status": grade["generation_status"] if grade else None,
                "format_status": grade["format_status"] if grade else None,
                "language_status": grade["language_status"] if grade else None,
                "language_detail": _json_or_none(grade["language_detail_json"]) if grade else None,
                "review_id": review["id"] if review else None,
                "review_state": resolution.review_state,
                "review_grade_id": review["grade_id"] if review else None,
                "review_decision": review["decision"] if review else None,
                "review_reviewer": review["reviewer"] if review else None,
                "review_reason": review["reason"] if review else None,
                "reviewed_at": review["reviewed_at"] if review else None,
                "review_scorer_version": review["scorer_version"] if review else None,
                "final_correctness": resolution.final,
                "final_source": resolution.source,
            }
        )
    return rows


def attempt_rows(storage: Storage, run_id: str) -> list[JsonDict]:
    run = storage.get_run(run_id)
    stamp = _stamp(run)
    trials = {trial["id"]: trial for trial in storage.list_trials(run_id)}
    rows = []
    for attempt in storage.get_attempts(run_id):
        trial = trials[attempt["trial_id"]]
        rows.append(
            {
                **stamp,
                "attempt_id": attempt["id"],
                "trial_id": attempt["trial_id"],
                "model": trial["model"],
                "item_id": trial["item_id"],
                "language": trial["language"],
                "repeat": trial["repeat"],
                "attempt_no": attempt["attempt_no"],
                "environment_id": attempt["environment_id"],
                "in_flight": attempt["in_flight"],
                "started_at": attempt["started_at"],
                "ended_at": attempt["ended_at"],
                "outcome": attempt["outcome"],
                "content": attempt["content"],
                "reasoning": attempt["reasoning"],
                "finish_reason": attempt["finish_reason"],
                "input_tokens": attempt["input_tokens"],
                "output_tokens": attempt["output_tokens"],
                "total_tokens": attempt["total_tokens"],
                "reasoning_tokens": attempt["reasoning_tokens"],
                "latency_s": attempt["latency_s"],
                "ttft_s": attempt["ttft_s"],
                "generation_s": attempt["generation_s"],
                "response_model": attempt["response_model"],
                "backend_stats": _json_or_none(attempt["backend_stats_json"]),
                "http_status": attempt["http_status"],
                "error_type": attempt["error_type"],
                "error_message": attempt["error_message"],
                "raw_response": attempt["raw_response"],
            }
        )
    return rows


def event_rows(storage: Storage, run_id: str) -> list[JsonDict]:
    stamp = _stamp(storage.get_run(run_id))
    return [
        {
            **stamp,
            "event_id": event["id"],
            "at": event["at"],
            "kind": event["kind"],
            "detail": event["detail"],
        }
        for event in storage.get_events(run_id)
    ]


def manifest_document(storage: Storage, run_id: str, files: Mapping[str, int]) -> JsonDict:
    run = storage.get_run(run_id)
    manifest = run["manifest"]
    return {
        **_stamp(run),
        "status": run["status"],
        "control": run["control"],
        "created_at": run["created_at"],
        "exported_at": datetime.now(UTC).isoformat(),
        "exported_by_prism_version": __version__,
        "manifest_sha256": run["manifest_sha256"],
        # The stored manifest is canonical JSON; its hash must reproduce.
        "manifest_sha256_verified": sha256_text(canonical_json(manifest)) == run["manifest_sha256"],
        "dataset_sha256": run["dataset_sha256"],
        "scheduler_seed": run["scheduler_seed"],
        "manifest": manifest,
        "models": storage.get_models(run_id),
        "environments": storage.get_environments(run_id),
        "files": dict(files),
    }


# --- serialisation ---------------------------------------------------------------------------


def csv_cell(value: object) -> str:
    """None is an empty cell; booleans are true/false; containers are JSON text."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list, tuple)):
        return canonical_json(value)
    return str(value)


def json_line(row: Mapping[str, Any]) -> str:
    # U+2028/2029 are legal inside JSON strings but some readers treat them as line breaks.
    text = json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return text.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def _write_csv(handle: IO[str], rows: Iterable[Mapping[str, Any]], columns: Sequence[str]) -> None:
    writer = csv.writer(handle, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow([csv_cell(row.get(column)) for column in columns])


def _write_jsonl(handle: IO[str], rows: Iterable[Mapping[str, Any]]) -> None:
    for row in rows:
        handle.write(json_line(row) + "\n")


def _write_atomic(path: Path, writer: Any, *, bom: bool) -> None:
    encoding = "utf-8-sig" if bom else "utf-8"
    descriptor, temp_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "w", encoding=encoding, newline="") as handle:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise


def _planned_files(formats: ExportFormat) -> list[str]:
    names = []
    if formats in ("csv", "all"):
        names.append("trials.csv")
    if formats in ("jsonl", "all"):
        names.append("trials.jsonl")
    return [*names, "attempts.jsonl", "events.jsonl", "items.jsonl", "manifest.json"]


def export_run(
    storage: Storage,
    run_id: str,
    out_dir: Path,
    formats: ExportFormat = "all",
    *,
    force: bool = False,
    bom: bool = False,
) -> dict[str, int]:
    """Write the export files; returns {file name: row count}. Nothing is written if a target
    exists and `force` is false."""
    storage.get_run(run_id)  # KeyError for an unknown run, before anything is touched
    names = _planned_files(formats)
    existing = [name for name in names if (out_dir / name).exists()]
    if existing and not force:
        raise FileExistsError(
            f"{out_dir} already holds {', '.join(existing)}; use --force to overwrite"
        )
    trials = trial_rows(storage, run_id)
    attempts = attempt_rows(storage, run_id)
    events = event_rows(storage, run_id)
    items = list(storage.get_items(run_id).values())  # provenance, licence, translations
    counts = {
        "trials.csv": len(trials),
        "trials.jsonl": len(trials),
        "attempts.jsonl": len(attempts),
        "events.jsonl": len(events),
        "items.jsonl": len(items),
        "manifest.json": 1,
    }
    document = manifest_document(storage, run_id, {name: counts[name] for name in names})
    out_dir.mkdir(parents=True, exist_ok=True)
    plans: Iterator[tuple[str, Any]] = iter(
        [
            ("trials.csv", lambda h: _write_csv(h, trials, TRIAL_COLUMNS)),
            ("trials.jsonl", lambda h: _write_jsonl(h, trials)),
            ("attempts.jsonl", lambda h: _write_jsonl(h, attempts)),
            ("events.jsonl", lambda h: _write_jsonl(h, events)),
            ("items.jsonl", lambda h: _write_jsonl(h, items)),
            (
                "manifest.json",
                lambda h: h.write(
                    json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
                ),
            ),
        ]
    )
    for name, writer in plans:
        if name in names:
            _write_atomic(out_dir / name, writer, bom=bom)
    return {name: counts[name] for name in names}
