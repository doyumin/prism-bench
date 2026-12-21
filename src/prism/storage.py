"""SQLite storage for immutable trial definitions and append-only evidence."""

from __future__ import annotations

import fcntl
import json
import sqlite3
import zlib
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import TracebackType
from typing import Literal, Self

from prism.providers.base import ProviderError
from prism.types import (
    AttemptOutcome,
    Correctness,
    EnvironmentInfo,
    Grade,
    JsonDict,
    ProviderResult,
    RunStatus,
    TrialState,
    canonical_json,
    sha256_text,
)

Control = Literal["run", "pause", "cancel"]


class ExecutionLocked(RuntimeError):
    """Another executor owns this database."""


def utc_now() -> datetime:
    return datetime.now(UTC)


class Storage:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path).resolve()
        self._db = sqlite3.connect(self.path, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        try:
            self._db.execute("PRAGMA journal_mode = WAL")
            self._db.execute("PRAGMA synchronous = FULL")
            self._db.execute("PRAGMA foreign_keys = ON")
            self._db.executescript(Path(__file__).with_name("schema.sql").read_text("utf-8"))
        except BaseException:
            self._db.close()
            raise

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    @contextmanager
    def execution_lock(self) -> Iterator[None]:
        lock = self.path.with_name(f"{self.path.name}.lock")
        with lock.open("ab") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ExecutionLocked(f"An executor already owns {self.path.name}") from None
            yield

    @contextmanager
    def _transaction(self, *, write: bool = True) -> Iterator[sqlite3.Connection]:
        self._db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        try:
            yield self._db
            self._db.commit()
        except BaseException:
            self._db.rollback()
            raise

    def _insert(self, sql: str, parameters: Sequence[object]) -> int:
        row_id = self._db.execute(sql, parameters).lastrowid
        assert row_id is not None
        return row_id

    def insert_run(
        self,
        run_id: str,
        manifest: JsonDict,
        items: Sequence[JsonDict],
        models: Sequence[JsonDict],
        trials: Sequence[JsonDict],
    ) -> None:
        encoded = canonical_json(manifest)
        with self._transaction() as db:
            db.execute(
                """INSERT INTO runs (id, stage, synthetic, manifest_json, manifest_sha256,
                                     dataset_sha256, scheduler_seed, created_at, status)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    run_id,
                    manifest["stage"],
                    manifest["synthetic"],
                    encoded,
                    sha256_text(encoded),
                    manifest["dataset"]["sha256"],
                    manifest["config"]["scheduler_seed"],
                    utc_now().isoformat(),
                    RunStatus.CREATED,
                ),
            )
            db.executemany(
                """INSERT INTO items (run_id, item_id, item_group, category, difficulty,
                                  origin_language, source_kind, item_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    (
                        run_id,
                        item["id"],
                        item["item_group"],
                        item["category"],
                        item["difficulty"],
                        item["origin_language"],
                        item["source"]["kind"],
                        json.dumps(item, ensure_ascii=False, separators=(",", ":")),
                    )
                    for item in items
                ),
            )
            db.executemany(
                """INSERT INTO run_models (run_id, model, position, metadata_json)
                   VALUES (?, ?, ?, ?)""",
                (
                    (run_id, model["id"], position, canonical_json(model))
                    for position, model in enumerate(models)
                ),
            )
            db.executemany(
                """INSERT INTO trials (run_id, model, item_id, language, repeat, position, seed,
                                       request_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    (
                        run_id,
                        trial["model"],
                        trial["item_id"],
                        trial["language"],
                        trial["repeat"],
                        position,
                        trial["seed"],
                        canonical_json(trial["payload"]),
                    )
                    for position, trial in enumerate(trials)
                ),
            )

    def get_run(self, run_id: str) -> JsonDict:
        row = self._db.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown run: {run_id}")
        result = dict(row)
        result["manifest"] = json.loads(result.pop("manifest_json"))
        return result

    def get_items(self, run_id: str) -> dict[str, JsonDict]:
        return {
            row["item_id"]: json.loads(row["item_json"])
            for row in self._db.execute(
                "SELECT item_id, item_json FROM items WHERE run_id = ?", (run_id,)
            )
        }

    def get_models(self, run_id: str) -> list[JsonDict]:
        return [
            json.loads(row["metadata_json"])
            for row in self._db.execute(
                "SELECT metadata_json FROM run_models WHERE run_id = ? ORDER BY position", (run_id,)
            )
        ]

    def list_trials(
        self,
        run_id: str,
        *,
        state: TrialState | None = None,
        model: str | None = None,
    ) -> list[JsonDict]:
        clauses = ["run_id = ?"]
        params: list[object] = [run_id]
        if state is not None:
            clauses.append("state = ?")
            params.append(state)
        if model is not None:
            clauses.append("model = ?")
            params.append(model)
        rows = self._db.execute(
            f"SELECT * FROM trials WHERE {' AND '.join(clauses)} ORDER BY position", params
        )
        trials = []
        for row in rows:
            trial = dict(row)
            trial["request"] = json.loads(trial["request_json"])
            trials.append(trial)
        return trials

    def get_trials(self, run_id: str, *, state: TrialState | None = None) -> list[JsonDict]:
        """Trials with their latest evidence. Raw provider text is only in `get_attempts`."""
        with self._transaction(write=False):
            trials = self.list_trials(run_id, state=state)
            evidence = self._db.execute(
                """SELECT t.id AS trial_id, r.attempt_id, g.id AS grade_id, v.id AS review_id
                   FROM trials t
                   LEFT JOIN attempt_results r ON r.attempt_id = (
                     SELECT a.id FROM attempts a JOIN attempt_results ar ON ar.attempt_id = a.id
                     WHERE a.trial_id = t.id ORDER BY a.attempt_no DESC LIMIT 1
                   )
                   LEFT JOIN grades g ON g.id = (SELECT MAX(id) FROM grades WHERE trial_id = t.id)
                   LEFT JOIN reviews v ON v.id = (SELECT MAX(id) FROM reviews WHERE trial_id = t.id)
                   WHERE t.run_id = ?""",
                (run_id,),
            )
            by_trial = {row["trial_id"]: row for row in evidence}
            for trial in trials:
                row = by_trial[trial["id"]]
                trial["result"] = self._evidence_row(
                    "attempt_results", "attempt_id", row["attempt_id"]
                )
                if trial["result"]:
                    del trial["result"]["raw_response_zlib"]
                trial["grade"] = self._evidence_row("grades", "id", row["grade_id"])
                trial["review"] = self._evidence_row("reviews", "id", row["review_id"])
            return trials

    def _evidence_row(self, table: str, column: str, row_id: int | None) -> JsonDict | None:
        if row_id is None:
            return None
        return dict(
            self._db.execute(f"SELECT * FROM {table} WHERE {column} = ?", (row_id,)).fetchone()
        )

    def get_attempts(self, run_id: str, *, trial_id: int | None = None) -> list[JsonDict]:
        rows = self._db.execute(
            """SELECT a.*, r.*
               FROM attempts a JOIN trials t ON t.id = a.trial_id
               LEFT JOIN attempt_results r ON r.attempt_id = a.id
               WHERE t.run_id = ? AND (? IS NULL OR a.trial_id = ?) ORDER BY a.id""",
            (run_id, trial_id, trial_id),
        )
        attempts = []
        for row in rows:
            attempt = dict(row)
            packed = attempt.pop("raw_response_zlib")
            attempt["raw_response"] = zlib.decompress(packed).decode() if packed else None
            attempts.append(attempt)
        return attempts

    def get_events(self, run_id: str) -> list[JsonDict]:
        events = []
        for row in self._db.execute(
            "SELECT * FROM run_events WHERE run_id = ? ORDER BY id", (run_id,)
        ):
            event = dict(row)
            event["detail"] = json.loads(event.pop("detail_json"))
            events.append(event)
        return events

    def status_counts(self, run_id: str) -> dict[TrialState, int]:
        counts = dict.fromkeys(TrialState, 0)
        for row in self._db.execute(
            "SELECT state, COUNT(*) AS n FROM trials WHERE run_id = ? GROUP BY state", (run_id,)
        ):
            counts[TrialState(row["state"])] = row["n"]
        return counts

    def recent_throughput(
        self,
        run_id: str,
        *,
        window_s: float = 60.0,
        model: str | None = None,
    ) -> tuple[float | None, int]:
        """Completions per second and sample count over a trailing wall-time window."""
        if window_s <= 0:
            raise ValueError("The throughput window must be positive")
        now = utc_now()
        cutoff = now - timedelta(seconds=window_s)
        row = self._db.execute(
            """SELECT COUNT(*), MIN(a.started_at)
               FROM attempt_results r JOIN attempts a ON a.id = r.attempt_id
               JOIN trials t ON t.id = a.trial_id
               WHERE t.run_id = ? AND (? IS NULL OR t.model = ?) AND r.outcome = ?
                     AND r.ended_at >= ?""",
            (run_id, model, model, AttemptOutcome.COMPLETED, cutoff.isoformat()),
        ).fetchone()
        count: int = row[0]
        if not count:
            return None, 0
        duration = (now - max(cutoff, datetime.fromisoformat(row[1]))).total_seconds()
        return (count / duration if duration > 0 else None), count

    def get_control(self, run_id: str) -> Control:
        row = self._db.execute("SELECT control FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown run: {run_id}")
        control: Control = row["control"]
        return control

    def set_control(self, run_id: str, control: Control) -> None:
        cursor = self._db.execute("UPDATE runs SET control = ? WHERE id = ?", (control, run_id))
        if not cursor.rowcount:
            raise KeyError(f"Unknown run: {run_id}")

    def begin_execution(self, run_id: str) -> RunStatus:
        with self._transaction() as db:
            row = self.get_run(run_id)
            previous = RunStatus(row["status"])
            if previous in (RunStatus.COMPLETED, RunStatus.CANCELLED):
                raise ValueError(f"Run is already {previous}")
            if previous is not RunStatus.CREATED and row["control"] == "pause":
                db.execute("UPDATE runs SET control = 'run' WHERE id = ?", (run_id,))
            db.execute("UPDATE runs SET status = ? WHERE id = ?", (RunStatus.RUNNING, run_id))
            self.add_event(run_id, "start" if previous is RunStatus.CREATED else "resume")
            return previous

    def finish_execution(self, run_id: str, status: RunStatus, **detail: object) -> RunStatus:
        with self._transaction() as db:
            control = self.get_control(run_id)
            if control == "cancel":
                status = RunStatus.CANCELLED
            elif control == "pause" and status is RunStatus.COMPLETED:
                status = RunStatus.PAUSED
            db.execute("UPDATE runs SET status = ? WHERE id = ?", (status, run_id))
            self.add_event(run_id, status.value, **detail)
        return status

    def add_event(self, run_id: str, kind: str, **detail: object) -> int:
        return self._insert(
            "INSERT INTO run_events (run_id, at, kind, detail_json) VALUES (?, ?, ?, ?)",
            (run_id, utc_now().isoformat(), kind, canonical_json(detail)),
        )

    def record_environment(self, run_id: str, model: str, info: EnvironmentInfo) -> int:
        return self._insert(
            """INSERT INTO environments (run_id, model, observed_at, fingerprint, info_json)
               VALUES (?, ?, ?, ?, ?)""",
            (run_id, model, utc_now().isoformat(), info.fingerprint, canonical_json(asdict(info))),
        )

    def get_environments(self, run_id: str, *, model: str | None = None) -> list[JsonDict]:
        environments = []
        for row in self._db.execute(
            """SELECT * FROM environments WHERE run_id = ? AND (? IS NULL OR model = ?)
               ORDER BY id""",
            (run_id, model, model),
        ):
            environment = dict(row)
            environment["info"] = json.loads(environment.pop("info_json"))
            environments.append(environment)
        return environments

    def start_attempt(self, trial_id: int, environment_id: int, in_flight: int) -> int | None:
        cursor = self._db.execute(
            """INSERT INTO attempts (trial_id, attempt_no, environment_id, started_at, in_flight)
               SELECT t.id,
                      (SELECT COALESCE(MAX(attempt_no), 0) + 1
                       FROM attempts WHERE trial_id = t.id),
                      ?, ?, ?
               FROM trials t JOIN runs r ON r.id = t.run_id
               WHERE t.id = ? AND t.state = 'pending' AND r.control = 'run'""",
            (environment_id, utc_now().isoformat(), in_flight, trial_id),
        )
        return cursor.lastrowid if cursor.rowcount else None

    def finish_attempt(
        self,
        trial_id: int,
        attempt_id: int,
        outcome: AttemptOutcome,
        *,
        state: TrialState = TrialState.PENDING,
        result: ProviderResult | None = None,
        error: ProviderError | None = None,
        latency_s: float | None = None,
    ) -> None:
        raw = result.raw_response if result else error.partial_raw if error else None
        with self._transaction() as db:
            db.execute(
                """INSERT INTO attempt_results (
                    attempt_id, outcome, ended_at, content, reasoning, finish_reason,
                    input_tokens, output_tokens, total_tokens, reasoning_tokens,
                    latency_s, ttft_s, generation_s, response_model, backend_stats_json,
                    raw_response_zlib,
                    http_status, error_type, error_message)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    attempt_id,
                    outcome,
                    utc_now().isoformat(),
                    result.content if result else None,
                    result.reasoning if result else None,
                    result.finish_reason if result else None,
                    result.input_tokens if result else None,
                    result.output_tokens if result else None,
                    result.total_tokens if result else None,
                    result.reasoning_tokens if result else None,
                    result.latency_s
                    if result
                    else (
                        error.latency_s
                        if error is not None and error.latency_s is not None
                        else latency_s
                    ),
                    result.ttft_s if result else None,
                    result.generation_s if result else None,
                    result.response_model if result else None,
                    canonical_json(result.backend_stats)
                    if result and result.backend_stats is not None
                    else None,
                    zlib.compress(raw.encode()) if raw is not None else None,
                    error.http_status if error else None,
                    type(error).__name__ if error else None,
                    str(error) if error else None,
                ),
            )
            if state is not TrialState.PENDING:
                db.execute("UPDATE trials SET state = ? WHERE id = ?", (state, trial_id))

    def recover_interrupted(self, run_id: str) -> int:
        with self._transaction() as db:
            cursor = db.execute(
                """INSERT INTO attempt_results (attempt_id, outcome, ended_at)
                   SELECT a.id, ?, ? FROM attempts a JOIN trials t ON t.id = a.trial_id
                   LEFT JOIN attempt_results r ON a.id = r.attempt_id
                   WHERE t.run_id = ? AND r.attempt_id IS NULL""",
                (AttemptOutcome.INTERRUPTED, utc_now().isoformat(), run_id),
            )
            count = cursor.rowcount
            if count:
                self.add_event(run_id, "interrupted_attempts_recovered", count=count)
            return count

    def ungraded_results(self, run_id: str) -> list[JsonDict]:
        return [
            dict(row)
            for row in self._db.execute(
                """SELECT t.id AS trial_id, t.item_id, t.language,
                          a.id AS attempt_id, r.content, r.finish_reason
                   FROM trials t JOIN attempts a ON t.id = a.trial_id
                   JOIN attempt_results r ON a.id = r.attempt_id
                   WHERE t.run_id = ? AND t.state = ? AND r.outcome = ?
                     AND NOT EXISTS (SELECT 1 FROM grades g WHERE g.trial_id = t.id)
                   ORDER BY t.position""",
                (run_id, TrialState.COMPLETED, AttemptOutcome.COMPLETED),
            )
        ]

    def append_grade(self, trial_id: int, attempt_id: int, grade: Grade) -> int:
        with self._transaction() as db:
            valid = db.execute(
                """SELECT 1 FROM attempts a JOIN attempt_results r ON a.id = r.attempt_id
                   WHERE a.id = ? AND a.trial_id = ? AND r.outcome = ?""",
                (attempt_id, trial_id, AttemptOutcome.COMPLETED),
            ).fetchone()
            if not valid:
                raise ValueError("Grade requires a completed attempt for this trial")
            return self._insert(
                """INSERT INTO grades (trial_id, attempt_id, scorer_version, graded_at,
                         correctness, generation_status, format_status, language_status,
                         language_detail_json, parsed_answer, reason, needs_review)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    trial_id,
                    attempt_id,
                    grade.scorer_version,
                    utc_now().isoformat(),
                    grade.correctness,
                    grade.generation_status,
                    grade.format_status,
                    grade.language_status,
                    canonical_json(grade.language_detail),
                    grade.parsed_answer,
                    grade.reason,
                    grade.needs_review,
                ),
            )

    def append_review(
        self,
        trial_id: int,
        grade_id: int,
        reviewer: str,
        decision: Correctness,
        reason: str,
    ) -> int:
        with self._transaction() as db:
            grade = db.execute(
                "SELECT scorer_version FROM grades WHERE id = ? AND trial_id = ?",
                (grade_id, trial_id),
            ).fetchone()
            if grade is None:
                raise ValueError("Review requires a grade for this trial")
            return self._insert(
                """INSERT INTO reviews (trial_id, grade_id, reviewed_at, reviewer, decision,
                                       reason, scorer_version) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (trial_id, grade_id, utc_now().isoformat(), reviewer, decision, reason, grade[0]),
            )

    def requeue_failures(self, run_id: str) -> int:
        with self._transaction() as db:
            trial_ids = [
                row[0]
                for row in db.execute(
                    "SELECT id FROM trials WHERE run_id = ? AND state IN (?, ?)",
                    (run_id, TrialState.TECHNICAL_FAILURE, TrialState.TIMEOUT),
                )
            ]
            cursor = db.execute(
                "UPDATE trials SET state = ? WHERE run_id = ? AND state IN (?, ?)",
                (TrialState.PENDING, run_id, TrialState.TECHNICAL_FAILURE, TrialState.TIMEOUT),
            )
            row = db.execute(
                """SELECT COALESCE(MAX(a.id), 0) FROM attempts a
                   JOIN trials t ON t.id = a.trial_id WHERE t.run_id = ?""",
                (run_id,),
            ).fetchone()
            self.add_event(
                run_id,
                "requeue_failures",
                count=cursor.rowcount,
                trial_ids=trial_ids,
                through_attempt_id=row[0],
            )
            return cursor.rowcount

    def recent_failure_streak(self, run_id: str, *, limit: int) -> int:
        rows = self._db.execute(
            """SELECT t.state FROM trials t
               JOIN attempts a ON a.id = (SELECT MAX(id) FROM attempts WHERE trial_id = t.id)
               JOIN attempt_results r ON r.attempt_id = a.id
               WHERE t.run_id = ? AND t.state != ? AND r.ended_at > COALESCE(
                   (SELECT MAX(at) FROM run_events WHERE run_id = ? AND kind = 'halted'), ''
               )
               ORDER BY r.ended_at DESC, a.id DESC LIMIT ?""",
            (run_id, TrialState.PENDING, run_id, limit),
        )
        streak = 0
        for row in rows:
            if row[0] not in (TrialState.TECHNICAL_FAILURE, TrialState.TIMEOUT):
                break
            streak += 1
        return streak

    def retry_history(self, run_id: str) -> dict[int, int]:
        """Count retryable failures since each trial's most recent terminal result."""
        # A requeued trial's last terminal result marks a new retry window. The event's
        # explicit trial IDs, when present, preserve that boundary on later resumes.
        boundaries: dict[int, int] = {}
        for event in self.get_events(run_id):
            if event["kind"] == "requeue_failures":
                for trial_id in event["detail"].get("trial_ids", []):
                    boundaries[trial_id] = event["detail"]["through_attempt_id"]
        counts: dict[int, int] = {}
        attempts = self._db.execute(
            """SELECT a.id, a.trial_id FROM attempts a
               JOIN trials t ON a.trial_id = t.id JOIN attempt_results r ON r.attempt_id = a.id
               WHERE t.run_id = ? AND t.state = ? AND r.outcome IN (?, ?)""",
            (run_id, TrialState.PENDING, AttemptOutcome.TRANSPORT_ERROR, AttemptOutcome.TIMEOUT),
        )
        for attempt in attempts:
            trial_id = attempt["trial_id"]
            if attempt["id"] > boundaries.get(trial_id, 0):
                counts[trial_id] = counts.get(trial_id, 0) + 1
        return counts
