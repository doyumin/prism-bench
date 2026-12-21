"""Command line interface. Prints counts with denominators; it adds no statistics."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sqlite3
import sys
import time
from collections import Counter, deque
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import IO, Any, cast
from urllib.parse import quote

import yaml
from pydantic import ValidationError

from prism.config import load_config
from prism.dataset import DatasetError, Item, load_dataset
from prism.export import ExportFormat, export_run, resolve_final
from prism.storage import Control, ExecutionLocked, Storage
from prism.types import (
    Correctness,
    JsonDict,
    RunStatus,
    Stage,
    TrialState,
)

DEFAULT_DB = "artifacts/prism.db"
EXIT_OK, EXIT_PROBLEM, EXIT_HALTED, EXIT_PAUSED, EXIT_CANCELLED = 0, 1, 2, 3, 4
_STATUS_EXIT = {
    RunStatus.COMPLETED: EXIT_OK,
    RunStatus.HALTED: EXIT_HALTED,
    RunStatus.PAUSED: EXIT_PAUSED,
    RunStatus.CANCELLED: EXIT_CANCELLED,
}
_TERMINAL = (RunStatus.COMPLETED, RunStatus.CANCELLED)
_NOT_MODEL_RESPONSE = (
    TrialState.TECHNICAL_FAILURE,
    TrialState.TIMEOUT,
    TrialState.CONTEXT_ERROR,
)
SYNTHETIC_BANNER = "*** SYNTHETIC: software-test data. These are NOT research results. ***"


class CliError(Exception):
    """An expected, user-facing problem: one line on stderr and exit code 1."""


# --- small helpers ---------------------------------------------------------------------------


def _line(text: str) -> str:
    return " ".join(text.split())


def _fmt_duration(seconds: float) -> str:
    seconds = max(0.0, seconds)
    if seconds < 90:
        return f"{seconds:.1f}s" if seconds < 10 else f"{seconds:.0f}s"
    minutes = seconds / 60
    if minutes < 90:
        return f"{minutes:.1f}min"
    return f"{minutes / 60:.1f}h"


def _short(digest: str) -> str:
    return digest[:12]


def _db_path(args: argparse.Namespace) -> Path:
    return Path(args.db)


def _require_db(args: argparse.Namespace) -> Path:
    path = _db_path(args)
    if not path.is_file():
        raise CliError(f"Database not found: {path} (nothing was created)")
    return path


def _open_existing(args: argparse.Namespace) -> Storage:
    return Storage(_require_db(args))


def _read_only(path: Path) -> sqlite3.Connection:
    """Read-only connection for queries Storage does not offer. Never creates a file."""
    connection = sqlite3.connect(f"file:{quote(str(path.resolve()))}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def _executor_active(storage: Storage) -> bool:
    try:
        with storage.execution_lock():
            return False
    except ExecutionLocked:
        return True


def _banner(synthetic: bool) -> None:
    if synthetic:
        print(SYNTHETIC_BANNER)


def _parse_time(text: str) -> datetime:
    return datetime.fromisoformat(text)


def _count_text(counts: Mapping[str, int], order: Sequence[str] = ()) -> str:
    keys = [*order, *sorted(k for k in counts if k not in order)]
    parts = [f"{key}={counts[key]}" for key in keys if counts.get(key)]
    return ", ".join(parts) or "(none)"


# --- validate --------------------------------------------------------------------------------


def cmd_validate(args: argparse.Namespace) -> int:
    path = Path(args.dataset)
    if path.suffix == ".jsonl":
        manifest_path = path.with_name("manifest.json")
        if not manifest_path.is_file():
            raise CliError(f"No manifest.json next to {path}")
        try:
            declared = json.loads(manifest_path.read_text("utf-8")).get("items_file")
        except (OSError, ValueError, AttributeError) as exc:
            raise CliError(f"Cannot read {manifest_path}: {exc}") from exc
        if not isinstance(declared, str) or (
            (manifest_path.parent / declared).resolve() != path.resolve()
        ):
            raise CliError(
                f"{manifest_path.name} declares items_file {declared!r}, which is not {path.name}"
            )
    else:
        manifest_path = path
    if not manifest_path.is_file():
        raise CliError(f"Manifest not found: {manifest_path}")
    try:
        dataset = load_dataset(manifest_path)
    except DatasetError as error:
        print(f"INVALID dataset: {len(error.problems)} problem(s)")
        for problem in error.problems:
            print(f"  problem: {problem}")
        return EXIT_PROBLEM
    items = dataset.items
    manifest = dataset.manifest
    print(f"Dataset {manifest.name} version {manifest.version}: valid")
    print(f"  sha256: {dataset.sha256}")
    print(f"  items: {len(items)}   languages: {', '.join(manifest.languages)}")
    _banner(manifest.synthetic)
    print(f"  synthetic: {manifest.synthetic}")
    for label, counts in (
        ("category", Counter(str(i.category) for i in items)),
        ("difficulty", Counter(str(i.difficulty) for i in items)),
        ("origin language", Counter(i.origin_language for i in items)),
        ("item review status", Counter(str(i.review_status) for i in items)),
    ):
        print(f"  by {label}: {_count_text(counts)}")
    translation = Counter(str(t.review_status) for i in items for t in i.translations.values())
    print(f"  translation review status: {_count_text(translation)}")
    print("  problems: none")
    return EXIT_OK


# --- plan ------------------------------------------------------------------------------------


def _merged_seconds(intervals: list[tuple[datetime, datetime]]) -> float:
    """Wall time covered by the union of intervals, so concurrent requests count once."""
    total = 0.0
    current_start: datetime | None = None
    current_end: datetime | None = None
    for start, end in sorted(intervals):
        if current_end is None or start > current_end:
            if current_start is not None and current_end is not None:
                total += (current_end - current_start).total_seconds()
            current_start, current_end = start, end
        elif end > current_end:
            current_end = end
    if current_start is not None and current_end is not None:
        total += (current_end - current_start).total_seconds()
    return total


def _timing_from_run(path: Path, run_id: str) -> tuple[JsonDict, dict[str, tuple[float, int]]]:
    """Per model: (wall seconds covered by completed attempts, completed trial count)."""
    connection = _read_only(path)
    try:
        run = connection.execute(
            "SELECT id, stage, synthetic, status FROM runs WHERE id = ?", (run_id,)
        ).fetchone()
        if run is None:
            raise KeyError(f"Unknown run: {run_id}")
        rows = connection.execute(
            """SELECT t.model, a.started_at, r.ended_at
               FROM trials t JOIN attempts a ON a.trial_id = t.id
               JOIN attempt_results r ON r.attempt_id = a.id
               WHERE t.run_id = ? AND t.state = 'completed' AND r.outcome = 'completed'""",
            (run_id,),
        ).fetchall()
    finally:
        connection.close()
    intervals: dict[str, list[tuple[datetime, datetime]]] = {}
    for row in rows:
        intervals.setdefault(row["model"], []).append(
            (_parse_time(row["started_at"]), _parse_time(row["ended_at"]))
        )
    timing = {model: (_merged_seconds(spans), len(spans)) for model, spans in intervals.items()}
    return dict(run), timing


def cmd_plan(args: argparse.Namespace) -> int:
    from prism.prompts import load_prompts
    from prism.runner.manifest import plan

    config_path = Path(args.config)
    planned = plan(config_path)  # no network, no database
    config, manifest = planned.config, planned.manifest
    prompt_set = load_prompts((config_path.resolve().parent / config.prompts).resolve())
    print(f"Plan {config.name}   (no network, no database was touched)")
    print(f"  stage: {config.stage}")
    _banner(bool(manifest["synthetic"]))
    print(
        f"  synthetic: {manifest['synthetic']}   dataset synthetic: {manifest['dataset_synthetic']}"
        f"   provider synthetic: {manifest['provider_synthetic']}"
    )
    dataset = manifest["dataset"]
    print(
        f"  dataset: {dataset['name']} version {dataset['version']}"
        f" sha256 {_short(dataset['sha256'])}"
    )
    print(
        f"  prompts: version {prompt_set.version} sha256 {_short(prompt_set.sha256)}"
        f"   status: {prompt_set.status}"
        + ("   (DRAFT: not frozen for a main run)" if prompt_set.status == "draft" else "")
    )
    print(f"  scorer version: {manifest['scorer_version']}   provider: {config.provider.kind}")
    print(f"  models: {', '.join(model.id for model in config.models)}")
    print(f"  languages: {', '.join(config.languages)}")
    categories = Counter(item["category"] for item in planned.items)
    print(f"  items: {len(planned.items)}   per category: {_count_text(categories)}")
    per_model = Counter(trial["model"] for trial in planned.trials)
    print(
        f"  repeats: {config.repeats}   planned trials: {planned.planned_count}"
        f"   (per model: {_count_text(per_model)})"
    )
    sampling = config.sampling.model_dump(mode="json")
    extra_body = sampling.pop("extra_body")
    not_sent = list(manifest["sampling_not_sent"])
    sent = {key: value for key, value in sampling.items() if key not in not_sent}
    print(f"  sampling sent: {json.dumps(sent, ensure_ascii=False)}")
    if extra_body:
        print(f"  extra_body sent: {json.dumps(extra_body, ensure_ascii=False)}")
    print(f"  seed: requested per trial ({manifest['seed_status']})")
    print(
        "  NOT sent (backend default, not controlled): "
        + (", ".join(not_sent) if not_sent else "(nothing)")
    )
    print(f"  execution policy: {json.dumps(config.execution.model_dump(mode='json'))}")
    if args.from_run:
        _print_estimate(args, planned.config.models, per_model)
    else:
        print("  time estimate: none (add --from-run RUN to extrapolate from a finished pilot)")
    return EXIT_OK


def _print_estimate(
    args: argparse.Namespace, models: Sequence[Any], per_model: Counter[str]
) -> None:
    run, timing = _timing_from_run(_require_db(args), args.from_run)
    print(f"  estimate from run {run['id']} (stage {run['stage']}, status {run['status']}):")
    if run["synthetic"]:
        print(f"    {SYNTHETIC_BANNER}")
        print("    A synthetic or mock run says nothing about real model speed.")
    print(
        "    method: wall time covered by the union of completed attempts' [start, end] intervals"
        " per model, divided by completed trials. Concurrency is counted once; pauses and model"
        " load time are excluded."
    )
    for model in models:
        seconds_total, count = timing.get(model.id, (0.0, 0))
        if count == 0 or seconds_total <= 0:
            print(f"    {model.id}: no completed trials in that run: no estimate (not guessing)")
            continue
        per_trial = seconds_total / count
        total = per_trial * per_model[model.id]
        print(
            f"    {model.id}: {per_trial:.2f} s/trial from {count} completed trial(s);"
            f" {per_model[model.id]} planned trials ~ {_fmt_duration(total)}"
            f" (excluding model load time; a rough extrapolation, not an interval)"
        )


# --- run / pilot / resume --------------------------------------------------------------------


class Progress:
    """Progress on stderr: done/total, rolling rate, ETA with its sample count, state counts."""

    WINDOW = 30

    def __init__(
        self,
        counts: dict[TrialState, int],
        stream: IO[str],
        *,
        interval_s: float = 2.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.counts: Counter[str] = Counter({state.value: n for state, n in counts.items() if n})
        self.total = sum(counts.values())
        self.stream = stream
        self.interval_s = interval_s
        self.clock = clock
        self.finished_at: deque[float] = deque(maxlen=self.WINDOW)
        self.tty = stream.isatty()
        self.last_print = float("-inf")
        self.dirty = False

    @property
    def pending(self) -> int:
        return self.counts[TrialState.PENDING.value]

    def __call__(self, trial_id: int, state: TrialState) -> None:
        self.counts[TrialState.PENDING.value] -= 1
        self.counts[state.value] += 1
        self.finished_at.append(self.clock())
        now = self.clock()
        if self.pending == 0 or now - self.last_print >= (0.2 if self.tty else self.interval_s):
            self.render(now)
        else:
            self.dirty = True

    def render(self, now: float | None = None) -> None:
        self.last_print = self.clock() if now is None else now
        self.dirty = False
        done = self.total - self.pending
        text = f"[{done}/{self.total}]"
        samples = len(self.finished_at)
        if samples >= 2 and self.finished_at[-1] > self.finished_at[0]:
            rate = (samples - 1) / (self.finished_at[-1] - self.finished_at[0])
            eta = _fmt_duration(self.pending / rate) if self.pending else "0s"
            text += f" {rate:.2f} trials/s, ETA {eta} (rolling, n={samples})"
        else:
            text += f" ETA unknown (n={samples})"
        states = _count_text(self.counts, [s.value for s in TrialState])
        text += f"  {states}"
        if self.tty:
            self.stream.write(f"\r{text}\x1b[K")
        else:
            self.stream.write(text + "\n")
        self.stream.flush()

    def close(self) -> None:
        if self.dirty:
            self.render()
        if self.tty:
            self.stream.write("\n")
            self.stream.flush()


def _execute_with_progress(
    storage: Storage,
    run_id: str,
    *,
    requeue_failures: bool = False,
    accept_changed_environment: bool = False,
) -> int:
    from prism.runner.executor import execute

    warnings: list[str] = []
    progress = Progress(storage.status_counts(run_id), sys.stderr)
    try:
        status = asyncio.run(
            execute(
                storage,
                run_id,
                trial_done=progress,
                warnings=warnings,
                requeue_failures=requeue_failures,
                accept_changed_environment=accept_changed_environment,
            )
        )
    finally:
        progress.close()
    for warning in warnings:
        print(f"warning: {_line(warning)}", file=sys.stderr)
    print()
    print_summary(storage, run_id)
    if status is not RunStatus.COMPLETED:
        print(f"Run {run_id} ended as {status.value}.")
        if status in (RunStatus.PAUSED, RunStatus.HALTED):
            print(f"  resume with: prism resume --run {run_id}")
    return _STATUS_EXIT.get(status, EXIT_HALTED)


def cmd_run(args: argparse.Namespace, *, pilot: bool = False) -> int:
    from prism.runner.manifest import create_run, plan

    config_path = Path(args.config)
    config = load_config(config_path)
    if pilot and config.stage is not Stage.PILOT:
        raise CliError(
            f"'pilot' needs stage pilot, but {config_path.name} has stage {config.stage}"
        )
    if not pilot and config.stage is Stage.PILOT:
        raise CliError(
            f"{config_path.name} has stage pilot: use 'prism pilot --config {config_path}'"
        )
    plan(config_path)  # everything is validated before a database file can appear
    db = _db_path(args)
    db.parent.mkdir(parents=True, exist_ok=True)
    with Storage(db) as storage:
        run_id = create_run(storage, config_path)
        print(f"run id: {run_id}", flush=True)
        run = storage.get_run(run_id)
        _banner(bool(run["synthetic"]))
        print(
            f"stage {run['stage']}, {run['manifest']['planned_count']} planned trials, db {db}",
            flush=True,
        )
        return _execute_with_progress(storage, run_id)


def cmd_resume(args: argparse.Namespace) -> int:
    with _open_existing(args) as storage:
        run = storage.get_run(args.run)
        status = RunStatus(run["status"])
        if status in _TERMINAL:
            raise ValueError(f"Run {args.run} is already {status.value}; it cannot be resumed")
        print(f"resuming run {args.run} (status {status.value})", flush=True)
        _banner(bool(run["synthetic"]))
        return _execute_with_progress(
            storage,
            args.run,
            requeue_failures=args.requeue_failures,
            accept_changed_environment=args.accept_changed_environment,
        )


# --- pause / cancel --------------------------------------------------------------------------


def cmd_pause(args: argparse.Namespace) -> int:
    with _open_existing(args) as storage:
        status = RunStatus(storage.get_run(args.run)["status"])
        if status in _TERMINAL:
            raise ValueError(f"Run {args.run} is already {status.value}")
        if not _executor_active(storage):
            print(
                f"No executor is running for {args.run} (status {status.value}); nothing to pause."
            )
            if status is RunStatus.RUNNING:
                print(f"The process died. Resume with: prism resume --run {args.run}")
            return EXIT_OK
        control: Control = "pause"
        storage.set_control(args.run, control)
        print(f"Pause requested for {args.run}. New trials stop; in-flight requests settle first.")
    return EXIT_OK


def cmd_cancel(args: argparse.Namespace) -> int:
    with _open_existing(args) as storage:
        status = RunStatus(storage.get_run(args.run)["status"])
        if status in _TERMINAL:
            raise ValueError(f"Run {args.run} is already {status.value}")
        if not args.yes:
            if not sys.stdin.isatty():
                raise CliError("Cancelling is permanent: pass --yes to confirm")
            answer = input(f"Cancel run {args.run} permanently? Type 'yes' to confirm: ")
            if answer.strip().lower() != "yes":
                print("Not cancelled.")
                return EXIT_PROBLEM
        try:
            with storage.execution_lock():
                current = RunStatus(storage.get_run(args.run)["status"])
                if current in _TERMINAL:
                    raise ValueError(f"Run {args.run} is already {current.value}")
                storage.set_control(args.run, "cancel")
                recovered = storage.recover_interrupted(args.run)
                storage.finish_execution(args.run, RunStatus.CANCELLED, by="cli")
            print(
                f"Run {args.run} is cancelled (no executor held the lock;"
                f" {recovered} open attempt(s) marked interrupted)."
            )
        except ExecutionLocked:
            storage.set_control(args.run, "cancel")
            print(
                f"Cancel requested for {args.run}. The executor stops dispatching, lets in-flight"
                " requests settle and then marks the run cancelled."
            )
    return EXIT_OK


# --- summaries and status --------------------------------------------------------------------


def compute_summary(storage: Storage, run_id: str) -> JsonDict:
    trials = storage.get_trials(run_id)
    states = Counter(str(t["state"]) for t in trials)
    completed = [t for t in trials if t["state"] == TrialState.COMPLETED]
    final: Counter[str] = Counter()
    auto: Counter[str] = Counter()
    fmt: Counter[str] = Counter()
    language: Counter[str] = Counter()
    generation: Counter[str] = Counter()
    ungraded = open_for_review = stale_reviews = reviewed = 0
    strict_format_correct = 0
    for trial in completed:
        grade = trial["grade"]
        resolution = resolve_final(trial)
        stale_reviews += resolution.review_state == "stale"
        reviewed += resolution.review_state == "current"
        if grade is None:
            ungraded += 1
            continue
        final[str(resolution.final)] += 1
        strict_format_correct += (
            resolution.final == Correctness.CORRECT and grade["format_status"] == "ok"
        )
        auto[str(grade["correctness"])] += 1
        fmt[str(grade["format_status"])] += 1
        language[str(grade["language_status"])] += 1
        generation[str(grade["generation_status"])] += 1
        if (grade["needs_review"] or grade["correctness"] == Correctness.UNRESOLVED) and (
            resolution.review_state != "current"
        ):
            open_for_review += 1
    return {
        "total": len(trials),
        "states": states,
        "completed": len(completed),
        "final": final,
        "auto": auto,
        "format": fmt,
        "strict_format_correct": strict_format_correct,
        "language": language,
        "generation": generation,
        "ungraded": ungraded,
        "open_for_review": open_for_review,
        "stale_reviews": stale_reviews,
        "reviewed": reviewed,
    }


def summary_lines(summary: JsonDict) -> list[str]:
    states: Counter[str] = summary["states"]
    total, completed = summary["total"], summary["completed"]
    final: Counter[str] = summary["final"]
    correct, incorrect, unresolved = (final[k] for k in ("correct", "incorrect", "unresolved"))
    outside = {s.value: states[s.value] for s in _NOT_MODEL_RESPONSE}
    lines = [
        f"trials by state: {_count_text(states, [s.value for s in TrialState])} (total {total})",
        f"coverage: {completed} of {total} planned trials produced a model response;"
        f" outside the accuracy denominator: {_count_text(outside)}"
        f", pending={states[TrialState.PENDING.value]}",
        f"strict accuracy: {correct} correct of {completed} completed trials"
        f" (incorrect {incorrect}, unresolved {unresolved}, ungraded {summary['ungraded']};"
        " unresolved and ungraded count as failures)",
        f"among resolved only: {correct} correct of {correct + incorrect}"
        f" (excludes {unresolved} unresolved)",
        f"strict format: {summary['strict_format_correct']} correct with format ok"
        f" of {completed} completed trials",
        f"final correctness: {_count_text(final, ['correct', 'incorrect', 'unresolved'])}"
        "   automatic grade: "
        + _count_text(summary["auto"], ["correct", "incorrect", "unresolved"]),
        f"format: {_count_text(summary['format'])}",
        f"language: {_count_text(summary['language'])}",
        f"generation: {_count_text(summary['generation'])}",
        f"unresolved (final): {unresolved}   awaiting review: {summary['open_for_review']}"
        f"   reviews of the current grade: {summary['reviewed']}"
        f"   stale reviews: {summary['stale_reviews']}",
    ]
    return lines


def print_summary(storage: Storage, run_id: str) -> None:
    run = storage.get_run(run_id)
    print(f"Summary of run {run_id} (stage {run['stage']}, status {run['status']})")
    _banner(bool(run["synthetic"]))
    for line in summary_lines(compute_summary(storage, run_id)):
        print(f"  {line}")
    print("  (counts only: no confidence intervals or significance tests are computed here)")


def _list_runs(path: Path) -> int:
    connection = _read_only(path)
    try:
        runs = connection.execute(
            "SELECT id, stage, synthetic, status, created_at, manifest_json FROM runs"
            " ORDER BY created_at, id"
        ).fetchall()
        done = {
            row["run_id"]: row["n"]
            for row in connection.execute(
                "SELECT run_id, COUNT(*) AS n FROM trials WHERE state != 'pending' GROUP BY run_id"
            )
        }
        totals = {
            row["run_id"]: row["n"]
            for row in connection.execute(
                "SELECT run_id, COUNT(*) AS n FROM trials GROUP BY run_id"
            )
        }
    finally:
        connection.close()
    if not runs:
        print("No runs in this database.")
        return EXIT_OK
    for row in runs:
        name = json.loads(row["manifest_json"])["config"]["name"]
        flag = "  SYNTHETIC" if row["synthetic"] else ""
        print(
            f"{row['id']}  {row['status']:<9} stage={row['stage']:<11}"
            f" trials {done.get(row['id'], 0)}/{totals.get(row['id'], 0)}"
            f"  {row['created_at']}  {name}{flag}"
        )
    return EXIT_OK


def cmd_status(args: argparse.Namespace) -> int:
    if not args.run:
        return _list_runs(_require_db(args))
    with _open_existing(args) as storage:
        run = storage.get_run(args.run)
        status = RunStatus(run["status"])
        active = _executor_active(storage)
        print(f"Run {args.run}: {status.value}  (control: {run['control']}, stage: {run['stage']})")
        _banner(bool(run["synthetic"]))
        if status is RunStatus.RUNNING and not active:
            print(
                "  The process died: the status is 'running' but no executor holds the lock."
                f" Resume is possible: prism resume --run {args.run}"
            )
        elif status is RunStatus.RUNNING:
            print("  An executor is running.")
        for line in summary_lines(compute_summary(storage, args.run)):
            print(f"  {line}")
        counts = storage.status_counts(args.run)
        pending = counts[TrialState.PENDING]
        if status is RunStatus.RUNNING and active and pending:
            rate, samples = storage.recent_throughput(args.run, window_s=300)
            if rate:
                print(
                    f"  ETA: {_fmt_duration(pending / rate)} for {pending} pending trials"
                    f" ({rate:.2f} completions/s over the last 5 min, n={samples})"
                )
            else:
                print(f"  ETA: unknown (n={samples} completions in the last 5 min)")
        print("  last events:")
        for event in storage.get_events(args.run)[-5:]:
            detail = json.dumps(event["detail"], ensure_ascii=False)
            print(f"    {event['at']}  {event['kind']}  {detail[:160]}")
    return EXIT_OK


# --- rescore ---------------------------------------------------------------------------------


def cmd_rescore(args: argparse.Namespace) -> int:
    from prism.scoring.graders import SCORER_VERSION, grade_response

    with _open_existing(args) as storage:
        run = storage.get_run(args.run)
        with storage.execution_lock():  # ExecutionLocked: refused while an executor is running
            items = storage.get_items(args.run)
            before: Counter[str] = Counter()
            changed: Counter[str] = Counter()
            stale = 0
            for trial in storage.get_trials(args.run, state=TrialState.COMPLETED):
                grade, result = trial["grade"], trial["result"]
                if result is None or result["outcome"] != "completed":
                    continue
                old = "none" if grade is None else str(grade["scorer_version"])
                if not args.force and old == SCORER_VERSION:
                    continue
                new = grade_response(
                    Item.model_validate(items[trial["item_id"]]),
                    trial["language"],
                    result["content"] or "",
                    result["finish_reason"],
                )
                new_id = storage.append_grade(trial["id"], result["attempt_id"], new)
                before[old] += 1
                if grade is not None and (
                    grade["correctness"] != new.correctness
                    or grade["needs_review"] != new.needs_review
                ):
                    changed["grade_changed"] += 1
                review = trial["review"]
                stale += review is not None and review["grade_id"] != new_id
            total = sum(before.values())
            storage.add_event(
                args.run,
                "rescore",
                scorer_version=SCORER_VERSION,
                rescored=total,
                from_versions=dict(before),
                forced=bool(args.force),
                grade_changed=changed["grade_changed"],
                reviews_now_stale=stale,
            )
    _banner(bool(run["synthetic"]))
    print(
        f"Rescored {total} trial(s) with scorer version {SCORER_VERSION}"
        f" (from: {_count_text(before)}); {changed['grade_changed']} got a different"
        f" correctness or review flag; old grades are kept."
    )
    if stale:
        print(f"{stale} existing review(s) now judge an older grade and are flagged stale.")
    return EXIT_OK


# --- review ----------------------------------------------------------------------------------


def _expected_answer_text(item: JsonDict) -> str:
    """The expected answer without any language label, so it cannot reveal the language."""
    answer = item["answer"]
    kind = answer["type"]
    if kind == "short_text":
        forms = sorted({form for forms in answer["accepted"].values() for form in forms})
        return f"short text, any of: {' | '.join(forms)}"
    text = f"{kind}: {answer['value']}"
    if kind == "decimal" and answer.get("tolerance") is not None:
        text += f" (tolerance {answer['tolerance']})"
    units = sorted({u for units in answer.get("accepted_units", {}).values() for u in units})
    if units:
        text += f"   accepted units: {' | '.join(units)}"
    return text


def cmd_review_list(args: argparse.Namespace) -> int:
    with _open_existing(args) as storage:
        run = storage.get_run(args.run)
        items = storage.get_items(args.run)
        queue = []
        for trial in storage.get_trials(args.run, state=TrialState.COMPLETED):
            grade = trial["grade"]
            if grade is None or resolve_final(trial).review_state == "current":
                continue
            if grade["needs_review"] or grade["correctness"] == Correctness.UNRESOLVED:
                queue.append(trial)
    _banner(bool(run["synthetic"]))
    print(
        f"BLINDED review queue for run {args.run}: {len(queue)} trial(s) without a review of the"
        " current grade."
    )
    print("The model and the requested language are hidden.")
    print("The language can only be inferred from the text itself.")
    print("Decide with: prism review set --trial ID --decision ... --reviewer ... --reason ...")
    for trial in queue:
        result = trial["result"] or {}
        print("=" * 72)
        print(f"trial id: {trial['id']}")
        print("--- prompt")
        print(trial["request"]["messages"][1]["content"])
        print("--- expected answer")
        print(_expected_answer_text(items[trial["item_id"]]))
        print("--- response")
        print(result.get("content") or "(empty)")
        print("--- grader")
        grade = trial["grade"]
        print(
            f"{grade['reason']}   (format {grade['format_status']},"
            f" generation {grade['generation_status']})"
        )
    return EXIT_OK


def cmd_review_set(args: argparse.Namespace) -> int:
    if not args.reviewer.strip() or not args.reason.strip():
        raise CliError("--reviewer and --reason must not be blank")
    path = _require_db(args)
    connection = _read_only(path)
    try:
        row = connection.execute(
            """SELECT t.run_id, t.state, (SELECT MAX(id) FROM grades WHERE trial_id = t.id) AS gid
               FROM trials t WHERE t.id = ?""",
            (args.trial,),
        ).fetchone()
    finally:
        connection.close()
    if row is None:
        raise CliError(f"Unknown trial id: {args.trial}")
    if row["gid"] is None:
        raise CliError(f"Trial {args.trial} has no grade to review (state {row['state']})")
    with Storage(path) as storage:
        with storage.execution_lock():  # ExecutionLocked: review after the executor has stopped
            review_id = storage.append_review(
                args.trial, row["gid"], args.reviewer, Correctness(args.decision), args.reason
            )
    print(
        f"Review {review_id} recorded for trial {args.trial}: {args.decision}"
        f" (judges grade {row['gid']}; the automatic grade is unchanged)"
    )
    return EXIT_OK


# --- export ----------------------------------------------------------------------------------


def cmd_export(args: argparse.Namespace) -> int:
    out = Path(args.out) if args.out else Path("artifacts/exports") / args.run
    with _open_existing(args) as storage:
        run = storage.get_run(args.run)
        if RunStatus(run["status"]) is RunStatus.RUNNING and _executor_active(storage):
            print("warning: the run is still running; this export is a snapshot", file=sys.stderr)
        fmt = cast("ExportFormat", args.format)
        written = export_run(storage, args.run, out, fmt, force=args.force, bom=args.bom)
    _banner(bool(run["synthetic"]))
    print(f"Exported run {args.run} (status {run['status']}, stage {run['stage']}) to {out}")
    for name, count in written.items():
        print(f"  {name}: {count} row(s)")
    return EXIT_OK


def cmd_analyze(args: argparse.Namespace) -> int:
    from prism.analysis import analyze_runs

    out = Path(args.out)
    summary = analyze_runs(_require_db(args), args.run, out, force=args.force)
    flags = " ".join(summary["flags"])
    print(f"Analyzed {summary['n_trials']} planned trials to {out} {flags}".rstrip())
    return EXIT_OK


# --- argument parsing and entry point --------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prism", description="Local-first multilingual LLM reasoning benchmark."
    )
    parser.add_argument("--db", default=DEFAULT_DB, help=f"SQLite database (default {DEFAULT_DB})")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def command(name: str, handler: Callable[[argparse.Namespace], int], help_: str) -> Any:
        p = sub.add_parser(name, help=help_, description=help_)
        p.add_argument("--db", default=argparse.SUPPRESS, help="SQLite database")
        p.set_defaults(handler=handler)
        return p

    p = command("validate", cmd_validate, "validate a dataset (manifest.json or items.jsonl)")
    p.add_argument("--dataset", required=True)
    p = command("plan", cmd_plan, "show what a config would run; no network, no database")
    p.add_argument("--config", required=True)
    p.add_argument("--from-run", metavar="RUN", help="estimate time from this finished run")
    p = command("run", lambda a: cmd_run(a), "create and execute a run (not for stage pilot)")
    p.add_argument("--config", required=True)
    p = command("pilot", lambda a: cmd_run(a, pilot=True), "create and execute a pilot run")
    p.add_argument("--config", required=True)
    p = command("resume", cmd_resume, "resume a paused, halted or killed run")
    p.add_argument("--run", required=True)
    p.add_argument("--requeue-failures", action="store_true")
    p.add_argument("--accept-changed-environment", action="store_true")
    p = command("pause", cmd_pause, "ask a running run to pause")
    p.add_argument("--run", required=True)
    p = command("cancel", cmd_cancel, "cancel a run permanently")
    p.add_argument("--run", required=True)
    p.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    p = command("status", cmd_status, "list runs, or show one run")
    p.add_argument("--run")
    p = command("rescore", cmd_rescore, "append grades from the current scorer version")
    p.add_argument("--run", required=True)
    p.add_argument("--force", action="store_true", help="rescore even with the same version")

    review = sub.add_parser("review", help="blinded review of unresolved trials")
    review_sub = review.add_subparsers(dest="review_command", required=True, metavar="ACTION")
    p = review_sub.add_parser("list", help="list trials that need review")
    p.add_argument("--db", default=argparse.SUPPRESS)
    p.add_argument("--run", required=True)
    p.set_defaults(handler=cmd_review_list)
    p = review_sub.add_parser("set", help="record a decision")
    p.add_argument("--db", default=argparse.SUPPRESS)
    p.add_argument("--trial", type=int, required=True)
    p.add_argument("--decision", choices=[c.value for c in Correctness], required=True)
    p.add_argument("--reviewer", required=True)
    p.add_argument("--reason", required=True)
    p.set_defaults(handler=cmd_review_set)

    p = command("export", cmd_export, "export a run as CSV/JSONL plus manifest")
    p.add_argument("--run", required=True)
    p.add_argument("--format", choices=["csv", "jsonl", "all"], default="all")
    p.add_argument("--out", help="output directory (default artifacts/exports/RUN)")
    p.add_argument("--force", action="store_true", help="overwrite existing files")
    p.add_argument("--bom", action="store_true", help="write a UTF-8 BOM (for Excel)")
    p = command("analyze", cmd_analyze, "analyze one or more comparable runs")
    p.add_argument("--run", action="append", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--force", action="store_true", help="overwrite analysis files")
    return parser


def _one_line_error(error: BaseException) -> str:
    if isinstance(error, DatasetError):
        head = error.problems[0] if error.problems else "invalid dataset"
        more = (
            f" (+{len(error.problems) - 1} more; see 'prism validate')"
            if len(error.problems) > 1
            else ""
        )
        return f"{_line(head)}{more}"
    if isinstance(error, ValidationError):
        detail = error.errors()[0]
        where = ".".join(str(p) for p in detail["loc"])
        extra = f" (+{error.error_count() - 1} more)" if error.error_count() > 1 else ""
        return f"invalid configuration: {where}: {_line(str(detail['msg']))}{extra}"
    if isinstance(error, KeyError) and error.args:
        return _line(str(error.args[0]))
    return _line(str(error)) or type(error).__name__


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        code = int(args.handler(args))
        sys.stdout.flush()
        return code
    except BrokenPipeError:  # e.g. `| head`; stop quietly, also at interpreter shutdown
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return EXIT_PROBLEM
    except (
        CliError,
        DatasetError,
        ValidationError,
        KeyError,
        ExecutionLocked,
        ValueError,  # includes PromptError and JSON errors
        OSError,  # includes FileExistsError, missing files
        yaml.YAMLError,
        sqlite3.Error,
    ) as error:
        print(f"error: {_one_line_error(error)}", file=sys.stderr)
        return EXIT_PROBLEM
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return EXIT_PAUSED


if __name__ == "__main__":
    sys.exit(main())
