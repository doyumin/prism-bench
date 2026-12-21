"""CLI behaviour: argument handling, safety rules, the review queue and the progress meter."""

from __future__ import annotations

import io
import json
import signal
import sqlite3
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import yaml

from prism.cli import Progress, main
from prism.runner.manifest import create_run
from prism.scoring.graders import SCORER_VERSION
from prism.storage import Storage
from prism.types import RunStatus, TrialState

REPO = Path(__file__).resolve().parent.parent
SAMPLE_MANIFEST = REPO / "datasets" / "sample" / "manifest.json"
PROMPTS = REPO / "configs" / "prompts" / "v0.1-draft.yaml"
# One integer item and one multiple-choice item of the synthetic sample dataset.
TWO_ITEMS = ("math-synth-0001", "logic-synth-0001")


def write_config(
    directory: Path,
    *,
    name: str = "cli-test",
    scenario: str = "correct",
    latency_s: float = 0.0,
    repeats: int = 2,
    items: Sequence[str] | None = TWO_ITEMS,
    models: Sequence[str] = ("mock-model",),
    stage: str = "mock",
    execution: dict[str, Any] | None = None,
) -> Path:
    """A config for the REAL sample dataset and prompts, with absolute paths."""
    config: dict[str, Any] = {
        "name": name,
        "stage": stage,
        "dataset": str(SAMPLE_MANIFEST),
        "prompts": str(PROMPTS),
        "provider": (
            {"kind": "mock", "scenario": scenario, "latency_s": latency_s}
            if stage == "mock"
            else {"kind": "openai_compatible"}
        ),
        "models": [{"id": model} for model in models],
        "languages": ["ko", "en", "ja"],
        "repeats": repeats,
        "run_seed": 20261221,
        "scheduler_seed": 20261222,
        "sampling": {"temperature": 0.4, "max_tokens": 512},
        "execution": {"warmup_requests": 0, "backoff_initial_s": 0, **(execution or {})},
    }
    if items is not None:
        config["selection"] = {"item_ids": list(items)}
    path = directory / f"{name}.yaml"
    path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return path


@dataclass
class Result:
    code: int
    out: str
    err: str


CliRunner = Callable[..., Result]


@pytest.fixture
def db(tmp_path: Path) -> Path:
    return tmp_path / "data" / "prism.db"


@pytest.fixture
def cli(capsys: pytest.CaptureFixture[str], db: Path) -> CliRunner:
    def run(*argv: str, database: Path | None = None) -> Result:
        code = main(["--db", str(database or db), *argv])
        captured = capsys.readouterr()
        return Result(code, captured.out, captured.err)

    return run


def run_id_of(db: Path) -> str:
    with sqlite3.connect(db) as connection:
        row = connection.execute("SELECT id FROM runs").fetchone()
    assert row is not None
    return str(row[0])


def query(db: Path, sql: str, *params: object) -> list[tuple[Any, ...]]:
    connection = sqlite3.connect(db)
    try:
        return connection.execute(sql, params).fetchall()
    finally:
        connection.close()


def start_run_process(db: Path, config: Path) -> tuple[subprocess.Popen[str], str]:
    """Start `python -m prism run`; returns the process and the run id it printed at once."""
    process = subprocess.Popen(
        [sys.executable, "-m", "prism", "--db", str(db), "run", "--config", str(config)],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
    )
    assert process.stdout is not None
    first = process.stdout.readline()
    assert first.startswith("run id: "), first
    return process, first.split(": ", 1)[1].strip()


def wait_for_completed(db: Path, count: int, timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            if query(db, "SELECT COUNT(*) FROM trials WHERE state = 'completed'")[0][0] >= count:
                return
        except sqlite3.Error:
            pass
        time.sleep(0.05)
    pytest.fail(f"fewer than {count} trials completed within {timeout_s}s")


# --- validate --------------------------------------------------------------------------------


def test_validate_prints_counts_and_synthetic_flag(cli: CliRunner) -> None:
    result = cli("validate", "--dataset", str(SAMPLE_MANIFEST))
    assert result.code == 0
    assert "SYNTHETIC" in result.out and "synthetic: True" in result.out
    assert "by category: commonsense=2, linguistic=2, logic=2, math=2, spatial=2" in result.out
    assert "by difficulty: easy=4, hard=2, medium=4" in result.out
    assert "by item review status: draft=10" in result.out
    assert "problems: none" in result.out


def test_validate_accepts_the_jsonl_next_to_its_manifest(cli: CliRunner) -> None:
    result = cli("validate", "--dataset", str(SAMPLE_MANIFEST.with_name("items.jsonl")))
    assert result.code == 0 and "items: 10" in result.out


def test_validate_rejects_a_jsonl_the_manifest_does_not_declare(
    cli: CliRunner, tmp_path: Path
) -> None:
    folder = tmp_path / "ds"
    folder.mkdir()
    manifest = json.loads(SAMPLE_MANIFEST.read_text("utf-8"))
    manifest["items_file"] = "other.jsonl"
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (folder / "items.jsonl").write_text("", encoding="utf-8")
    result = cli("validate", "--dataset", str(folder / "items.jsonl"))
    assert result.code == 1
    assert "other.jsonl" in result.err and "Traceback" not in result.err


def test_validate_lists_every_problem_and_exits_one(cli: CliRunner, write_dataset: Any) -> None:
    manifest_path = write_dataset(["{not json", "[1]"], item_count=2)
    result = cli("validate", "--dataset", str(manifest_path))
    assert result.code == 1
    assert "INVALID dataset: 2 problem(s)" in result.out
    assert result.out.count("problem: line ") == 2


# --- missing database and refusals -----------------------------------------------------------


@pytest.mark.parametrize(
    "argv",
    [
        ("status",),
        ("status", "--run", "x"),
        ("resume", "--run", "x"),
        ("pause", "--run", "x"),
        ("cancel", "--run", "x", "--yes"),
        ("rescore", "--run", "x"),
        ("review", "list", "--run", "x"),
        (
            "review",
            "set",
            "--trial",
            "1",
            "--decision",
            "correct",
            "--reviewer",
            "a",
            "--reason",
            "b",
        ),
        ("export", "--run", "x"),
    ],
)
def test_commands_never_create_a_missing_database(
    cli: CliRunner, db: Path, argv: tuple[str, ...]
) -> None:
    result = cli(*argv)
    assert result.code == 1
    assert "Database not found" in result.err and "Traceback" not in result.err
    assert not db.exists() and not db.parent.exists()


def test_plan_from_run_needs_an_existing_database(cli: CliRunner, db: Path, tmp_path: Path) -> None:
    config = write_config(tmp_path)
    result = cli("plan", "--config", str(config), "--from-run", "x")
    assert result.code == 1 and "Database not found" in result.err
    assert not db.parent.exists()


def test_run_refuses_a_pilot_config_and_pilot_refuses_others(
    cli: CliRunner, db: Path, tmp_path: Path
) -> None:
    pilot = write_config(tmp_path, name="p", stage="pilot")
    refused = cli("run", "--config", str(pilot))
    assert refused.code == 1 and "prism pilot" in refused.err
    mock = write_config(tmp_path, name="m")
    refused = cli("pilot", "--config", str(mock))
    assert refused.code == 1 and "needs stage pilot" in refused.err
    assert not db.parent.exists()  # neither refusal left a database behind


def test_bad_inputs_are_one_line_errors_without_a_database(
    cli: CliRunner, db: Path, tmp_path: Path
) -> None:
    broken = tmp_path / "broken.yaml"
    broken.write_text("name: [unclosed", encoding="utf-8")
    unknown_key = tmp_path / "typo.yaml"
    unknown_key.write_text(
        yaml.safe_dump({**yaml.safe_load(write_config(tmp_path).read_text()), "repeatz": 3}),
        encoding="utf-8",
    )
    unknown_item = write_config(tmp_path, name="u", items=("no-such-item",))
    for config in (broken, unknown_key, unknown_item, tmp_path / "missing.yaml"):
        result = cli("run", "--config", str(config))
        assert result.code == 1, config
        assert result.err.startswith("error: ") and result.err.count("\n") == 1, result.err
        assert not db.parent.exists()


def test_unknown_run_is_a_clear_error(cli: CliRunner, tmp_path: Path) -> None:
    assert cli("run", "--config", str(write_config(tmp_path))).code == 0
    result = cli("status", "--run", "nope")
    assert result.code == 1 and result.err.strip() == "error: Unknown run: nope"


# --- plan ------------------------------------------------------------------------------------


def test_plan_shows_the_experiment_and_creates_nothing(
    cli: CliRunner, db: Path, tmp_path: Path
) -> None:
    result = cli("plan", "--config", str(write_config(tmp_path)))
    assert result.code == 0
    # 2 items x 3 languages x 2 repeats x 1 model
    assert "planned trials: 12" in result.out
    assert "per category: logic=1, math=1" in result.out
    assert "status: draft" in result.out and "DRAFT" in result.out
    assert "SYNTHETIC" in result.out
    assert 'sampling sent: {"temperature": 0.4, "max_tokens": 512}' in result.out
    not_sent = next(line for line in result.out.splitlines() if "NOT sent" in line)
    for field in ("top_p", "top_k", "presence_penalty", "frequency_penalty", "repeat_penalty"):
        assert field in not_sent
    assert "temperature" not in not_sent
    assert not db.parent.exists()


def _insert_timed_attempt(
    db: Path, trial_id: int, start: str, end: str, state: str = "completed"
) -> None:
    connection = sqlite3.connect(db)
    try:
        cursor = connection.execute(
            "INSERT INTO attempts (trial_id, attempt_no, started_at, in_flight) VALUES (?,1,?,1)",
            (trial_id, start),
        )
        connection.execute(
            "INSERT INTO attempt_results (attempt_id, outcome, ended_at, latency_s)"
            " VALUES (?, 'completed', ?, 1.0)",
            (cursor.lastrowid, end),
        )
        connection.execute("UPDATE trials SET state = ? WHERE id = ?", (state, trial_id))
        connection.commit()
    finally:
        connection.close()


def test_plan_estimate_uses_wall_time_not_the_latency_sum(
    cli: CliRunner, db: Path, tmp_path: Path
) -> None:
    config = write_config(tmp_path, models=("alpha", "beta"))
    db.parent.mkdir(parents=True)
    with Storage(db) as storage:
        run_id = create_run(storage, config)
        ids = [row["id"] for row in storage.list_trials(run_id, model="alpha")]
    base = "2026-12-21T09:00:"
    # Two overlapping 4 s requests cover 6 s of wall time; a third, 58 s later, covers 2 s.
    _insert_timed_attempt(db, ids[0], base + "00+00:00", base + "04+00:00")
    _insert_timed_attempt(db, ids[1], base + "02+00:00", base + "06+00:00")
    _insert_timed_attempt(db, ids[2], "2026-12-21T09:01:04+00:00", "2026-12-21T09:01:06+00:00")
    result = cli("plan", "--config", str(config), "--from-run", run_id)
    assert result.code == 0
    # 8 s of covered wall time / 3 trials = 2.67 s/trial (the latency sum would give 3.33).
    # alpha has 12 planned trials: 12 x 8/3 = 32 s.
    assert "alpha: 2.67 s/trial from 3 completed trial(s); 12 planned trials ~ 32s" in result.out
    assert "excluding model load time" in result.out
    assert "beta: no completed trials in that run: no estimate" in result.out
    assert "SYNTHETIC" in result.out


# --- progress meter --------------------------------------------------------------------------


def test_progress_reports_rate_eta_and_sample_count() -> None:
    now = [0.0]
    stream = io.StringIO()
    counts = dict.fromkeys(TrialState, 0) | {TrialState.PENDING: 5}
    progress = Progress(counts, stream, interval_s=2.0, clock=lambda: now[0])
    for moment in (0.0, 1.0, 2.0):
        now[0] = moment
        progress(1, TrialState.COMPLETED)
    lines = stream.getvalue().splitlines()
    # Printed at t=0 and t=2 (throttled in between). At t=2: 3 completions over 2 s span.
    assert lines[0].startswith("[1/5] ETA unknown (n=1)")
    assert lines[-1].startswith("[3/5] 1.00 trials/s, ETA 2.0s (rolling, n=3)")
    assert "completed=3" in lines[-1] and "pending=2" in lines[-1]


# --- run control -----------------------------------------------------------------------------


def _created_run(db: Path, tmp_path: Path) -> str:
    db.parent.mkdir(parents=True, exist_ok=True)
    with Storage(db) as storage:
        return create_run(storage, write_config(tmp_path))


def test_cancel_needs_confirmation_and_finalises_when_no_executor(
    cli: CliRunner, db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = _created_run(db, tmp_path)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))  # not a TTY
    refused = cli("cancel", "--run", run_id)
    assert refused.code == 1 and "--yes" in refused.err
    with Storage(db) as storage:
        assert storage.get_run(run_id)["status"] == RunStatus.CREATED
    done = cli("cancel", "--run", run_id, "--yes")
    assert done.code == 0 and "is cancelled" in done.out
    with Storage(db) as storage:
        run = storage.get_run(run_id)
        assert run["status"] == RunStatus.CANCELLED and run["control"] == "cancel"
        assert storage.get_events(run_id)[-1]["kind"] == "cancelled"
    again = cli("cancel", "--run", run_id, "--yes")
    assert again.code == 1 and "already cancelled" in again.err
    resumed = cli("resume", "--run", run_id)
    assert resumed.code == 1 and "cannot be resumed" in resumed.err


def test_cancel_and_pause_only_set_control_while_an_executor_holds_the_lock(
    cli: CliRunner, db: Path, tmp_path: Path
) -> None:
    run_id = _created_run(db, tmp_path)
    with Storage(db) as owner, owner.execution_lock():
        paused = cli("pause", "--run", run_id)
        assert paused.code == 0 and "Pause requested" in paused.out
        assert owner.get_control(run_id) == "pause"
        refused = cli("rescore", "--run", run_id)
        assert refused.code == 1 and "already owns" in refused.err
        cancelled = cli("cancel", "--run", run_id, "--yes")
        assert cancelled.code == 0 and "Cancel requested" in cancelled.out
        assert owner.get_control(run_id) == "cancel"
        assert owner.get_run(run_id)["status"] == RunStatus.CREATED  # the executor finalises


def test_pause_without_an_executor_changes_nothing(
    cli: CliRunner, db: Path, tmp_path: Path
) -> None:
    run_id = _created_run(db, tmp_path)
    result = cli("pause", "--run", run_id)
    assert result.code == 0 and "nothing to pause" in result.out
    with Storage(db) as storage:
        assert storage.get_control(run_id) == "run"


def test_status_reports_a_dead_process(cli: CliRunner, db: Path, tmp_path: Path) -> None:
    run_id = _created_run(db, tmp_path)
    with Storage(db) as storage:
        storage.begin_execution(run_id)  # status running, but nobody holds the lock
    result = cli("status", "--run", run_id)
    assert result.code == 0
    assert "The process died" in result.out and f"prism resume --run {run_id}" in result.out


def test_status_lists_runs_without_touching_them(cli: CliRunner, db: Path, tmp_path: Path) -> None:
    run_id = _created_run(db, tmp_path)
    result = cli("status")
    assert result.code == 0
    assert run_id in result.out and "created" in result.out and "0/12" in result.out
    assert "SYNTHETIC" in result.out


def test_halted_run_exits_two_and_resume_requeues_failures(
    cli: CliRunner, tmp_path: Path, db: Path
) -> None:
    config = write_config(tmp_path, scenario="transport_error")
    halted = cli("run", "--config", str(config))
    assert halted.code == 2
    assert "technical_failure=3" in halted.out and "pending=9" in halted.out
    assert "coverage: 0 of 12" in halted.out
    run_id = run_id_of(db)
    again = cli("resume", "--run", run_id, "--requeue-failures")
    assert again.code == 2  # the same mock still fails; nothing was hidden
    attempts = query(db, "SELECT COUNT(*) FROM attempts")[0][0]
    assert attempts == 9 + 9  # three trials x (1 + 2 retries), twice; never more trials started
    assert query(db, "SELECT COUNT(*) FROM trials")[0][0] == 12


def test_sigint_pauses_with_exit_three_and_resume_completes(
    cli: CliRunner, tmp_path: Path, db: Path
) -> None:
    config = write_config(tmp_path, latency_s=0.25)
    process, run_id = start_run_process(db, config)
    try:
        wait_for_completed(db, 2)
        process.send_signal(signal.SIGINT)
        process.communicate(timeout=30)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    assert process.returncode == 3
    with Storage(db) as storage:
        assert storage.get_run(run_id)["status"] == RunStatus.PAUSED
        assert 2 <= storage.status_counts(run_id)[TrialState.COMPLETED] < 12
    resumed = cli("resume", "--run", run_id)
    assert resumed.code == 0
    assert query(db, "SELECT COUNT(*) FROM trials WHERE state = 'completed'")[0][0] == 12


# --- rescore and review ----------------------------------------------------------------------


def test_rescore_appends_grades_and_never_alters_old_ones(
    cli: CliRunner, db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert cli("run", "--config", str(write_config(tmp_path))).code == 0
    run_id = run_id_of(db)
    first = cli("rescore", "--run", run_id)
    assert "Rescored 0 trial(s)" in first.out
    old = query(db, "SELECT id, scorer_version, correctness FROM grades ORDER BY id")
    assert len(old) == 12 and {row[1] for row in old} == {SCORER_VERSION}
    monkeypatch.setattr("prism.scoring.graders.SCORER_VERSION", "99")
    second = cli("rescore", "--run", run_id)
    assert second.code == 0 and "Rescored 12 trial(s) with scorer version 99" in second.out
    after = query(db, "SELECT id, scorer_version, correctness FROM grades ORDER BY id")
    assert after[:12] == old  # old grades untouched
    assert [row[1] for row in after[12:]] == ["99"] * 12
    third = cli("rescore", "--run", run_id)
    assert "Rescored 0 trial(s)" in third.out  # already current
    forced = cli("rescore", "--run", run_id, "--force")
    assert "Rescored 12 trial(s)" in forced.out
    assert query(db, "SELECT COUNT(*) FROM grades")[0][0] == 36
    with Storage(db) as storage:
        kinds = [e["kind"] for e in storage.get_events(run_id)]
        assert kinds.count("rescore") == 4


def test_review_queue_is_blinded_and_a_review_survives_until_the_grade_changes(
    cli: CliRunner, db: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = write_config(
        tmp_path, scenario="missing_marker", repeats=1, items=("math-synth-0001",)
    )
    assert cli("run", "--config", str(config)).code == 0
    run_id = run_id_of(db)
    listed = cli("review", "list", "--run", run_id)
    assert listed.code == 0
    assert "BLINDED" in listed.out and "3 trial(s)" in listed.out
    assert "language can only be inferred from the text itself" in listed.out
    assert "mock-model" not in listed.out  # the model is hidden
    assert "integer: 47" in listed.out  # expected answer
    assert "--- response\n47\n" in listed.out
    assert "missing" in listed.out  # the grader's reason
    assert "The final answer must be an integer." in listed.out  # prompt text

    trial_id = query(db, "SELECT id FROM trials ORDER BY id")[0][0]
    bad = cli("review", "set", "--trial", str(trial_id), "--decision", "correct",
              "--reviewer", "dh", "--reason", "  ")  # fmt: skip
    assert bad.code == 1
    ok = cli("review", "set", "--trial", str(trial_id), "--decision", "correct",
             "--reviewer", "dh", "--reason", "47 is right")  # fmt: skip
    assert ok.code == 0 and "automatic grade is unchanged" in ok.out
    assert "2 trial(s)" in cli("review", "list", "--run", run_id).out
    assert query(db, "SELECT correctness FROM grades WHERE trial_id = ?", trial_id) == [
        ("unresolved",)
    ]

    monkeypatch.setattr("prism.scoring.graders.SCORER_VERSION", "99")
    assert cli("rescore", "--run", run_id).code == 0
    # The review judged grade 1; the new grade makes it stale and the trial returns to the queue.
    assert "3 trial(s)" in cli("review", "list", "--run", run_id).out
    status = cli("status", "--run", run_id)
    assert "stale reviews: 1" in status.out


def test_review_set_rejects_unknown_trials_and_running_executors(
    cli: CliRunner, db: Path, tmp_path: Path
) -> None:
    assert cli("run", "--config", str(write_config(tmp_path, repeats=1))).code == 0
    unknown = cli("review", "set", "--trial", "9999", "--decision", "correct", "--reviewer", "a",
                  "--reason", "r")  # fmt: skip
    assert unknown.code == 1 and "Unknown trial id" in unknown.err
    with Storage(db) as owner, owner.execution_lock():
        locked = cli("review", "set", "--trial", "1", "--decision", "correct", "--reviewer", "a",
                     "--reason", "r")  # fmt: skip
        assert locked.code == 1 and "already owns" in locked.err


def test_db_option_is_accepted_before_and_after_the_command(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    config = write_config(tmp_path, repeats=1)
    db = tmp_path / "x" / "a.db"
    assert main(["run", "--config", str(config), "--db", str(db)]) == 0
    assert main(["--db", str(db), "status"]) == 0
    assert "completed" in capsys.readouterr().out
