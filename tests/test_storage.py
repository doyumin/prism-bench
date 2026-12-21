import sqlite3
from pathlib import Path

import pytest

from prism.runner.executor import execute
from prism.storage import ExecutionLocked, Storage
from prism.types import Correctness, TrialState
from runner_helpers import RUN_ID, fake_grade, make_run


async def test_append_only_evidence_and_read_methods(tmp_path: Path) -> None:
    path = tmp_path / "run.db"
    with Storage(path) as storage:
        make_run(storage, repeats=1)
        await execute(storage, RUN_ID, grader=fake_grade)
        trials = storage.get_trials(RUN_ID)
        trial = trials[0]
        result = trial["result"]
        grade = trial["grade"]
        first = storage.append_review(
            trial["id"], grade["id"], "R1", Correctness.UNRESOLVED, "check the marker"
        )
        latest = storage.append_review(
            trial["id"], grade["id"], "R2", Correctness.CORRECT, "marker confirmed"
        )
        with pytest.raises(ValueError, match="grade for this trial"):
            storage.append_review(
                trials[1]["id"], grade["id"], "R3", Correctness.CORRECT, "invalid"
            )
        with pytest.raises(ValueError, match="attempt for this trial"):
            storage.append_grade(
                trials[1]["id"],
                result["attempt_id"],
                fake_grade({"answer": {"value": 1}}, "en", "FINAL: 1", "stop"),
            )
        assert latest > first
        assert storage.get_trials(RUN_ID)[0]["review"]["id"] == latest
        assert storage.get_trials(RUN_ID, state=TrialState.TIMEOUT) == []
        assert len(storage.get_attempts(RUN_ID, trial_id=trial["id"])) == 1
        assert storage.status_counts(RUN_ID)[TrialState.COMPLETED] == 6
        rate, count = storage.recent_throughput(RUN_ID)
        assert rate is not None and rate > 0 and count == 6
        assert storage.recent_throughput(RUN_ID, model="unknown") == (None, 0)
        with sqlite3.connect(path) as db:
            assert db.execute("PRAGMA journal_mode").fetchone() == ("wal",)
            targets = {
                "attempts": "attempt_no",
                "attempt_results": "content",
                "grades": "reason",
                "reviews": "reason",
            }
            for table, column in targets.items():
                with pytest.raises(sqlite3.IntegrityError, match="append-only"):
                    db.execute(f"UPDATE {table} SET {column} = {column}")
                with pytest.raises(sqlite3.IntegrityError, match="append-only"):
                    db.execute(f"DELETE FROM {table}")
            with pytest.raises(sqlite3.IntegrityError, match="trial definition"):
                db.execute("UPDATE trials SET request_json = '{}'")
            with pytest.raises(sqlite3.IntegrityError, match="completed trial"):
                db.execute("UPDATE trials SET state = 'pending'")
            with pytest.raises(sqlite3.IntegrityError, match="manifest"):
                db.execute("UPDATE runs SET manifest_json = '{}'")


def test_lock_is_shared_between_connections(tmp_path: Path) -> None:
    path = tmp_path / "run.db"
    with Storage(path) as first, Storage(path) as second:
        with first.execution_lock(), pytest.raises(ExecutionLocked), second.execution_lock():
            pytest.fail("Second acquired the same lock")
        with second.execution_lock():
            assert second.get_events("unknown") == []
