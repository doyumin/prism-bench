"""SPEC section 11, Milestone A: end to end with the real dataset, prompts, scorer, mock provider
and CLI. Expected values are worked out by hand from the sample dataset and the draft prompts.

Items used: `math-synth-0001` (integer, 47) and `logic-synth-0001` (multiple choice, B), in ko, en
and ja, two repeats, one model: 2 x 3 x 2 x 1 = 12 logical trials.
"""

from __future__ import annotations

import csv
import json
import signal
import socket
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from prism.cli import main
from prism.dataset import load_dataset
from prism.prompts import load_prompts
from prism.runner.scheduler import build_schedule
from prism.types import canonical_json, trial_seed
from test_cli import (
    PROMPTS,
    REPO,
    SAMPLE_MANIFEST,
    TWO_ITEMS,
    query,
    start_run_process,
    wait_for_completed,
    write_config,
)

LANGUAGES = ("ko", "en", "ja")
EN_MATH_PROMPT = (
    "A bakery puts 6 rolls into each bag. It fills 7 bags completely and has 5 rolls left over. "
    "How many rolls did the bakery have in total?\n\nThe final answer must be an integer."
)
KO_SYSTEM = (
    "문제를 충분히 검토하고 한국어로 풀이하세요. 마지막 줄에는 FINAL: 뒤에 최종 정답만 적으세요."
)


class Harness:
    def __init__(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        self.tmp = tmp_path
        self.capsys = capsys
        self.db = tmp_path / "state" / "prism.db"

    def cli(self, *argv: str) -> tuple[int, str, str]:
        code = main(["--db", str(self.db), *argv])
        captured = self.capsys.readouterr()
        return code, captured.out, captured.err

    def run(self, **config: Any) -> tuple[int, str]:
        path = write_config(self.tmp, **config)
        code, out, _ = self.cli("run", "--config", str(path))
        return code, out

    def run_id(self) -> str:
        return str(query(self.db, "SELECT id FROM runs")[0][0])

    def export(self, name: str = "export") -> Path:
        out = self.tmp / name
        code, _, err = self.cli("export", "--run", self.run_id(), "--out", str(out))
        assert code == 0, err
        return out

    def trials(self) -> list[dict[str, Any]]:
        return read_jsonl(self.export() / "trials.jsonl")


@pytest.fixture
def harness(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> Harness:
    return Harness(tmp_path, capsys)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text("utf-8").split("\n")[:-1]]


# --- exactly 12 independent trials -----------------------------------------------------------


def test_two_items_three_languages_two_repeats_make_exactly_twelve_independent_trials(
    harness: Harness,
) -> None:
    code, out = harness.run()
    assert code == 0 and "planned trials" in out
    rows = harness.trials()
    assert len(rows) == 12
    assert {(r["item_id"], r["language"], r["repeat"]) for r in rows} == {
        (item, lang, repeat) for item in TWO_ITEMS for lang in LANGUAGES for repeat in (0, 1)
    }
    assert len({r["request_json"] and canonical_json(r["request_json"]) for r in rows}) == 12
    assert [r["position"] for r in rows] == list(range(12))

    dataset = load_dataset(SAMPLE_MANIFEST)
    prompts = {item.id: item.prompts for item in dataset.items}
    prompt_set = load_prompts(PROMPTS)
    for row in rows:
        payload = row["request_json"]
        # Exactly [system, user]: no earlier trial, answer or response can be in a request.
        assert [m["role"] for m in payload["messages"]] == ["system", "user"]
        assert set(payload) == {
            "model", "messages", "seed", "stream", "stream_options", "temperature", "max_tokens"
        }  # fmt: skip
        assert payload["messages"][0]["content"] == prompt_set.system[row["language"]]
        user = payload["messages"][1]["content"]
        assert user.startswith(prompts[row["item_id"]][row["language"]])
        assert "FINAL:" not in user
        if row["item_id"] == "math-synth-0001":
            assert "47" not in user  # the answer is never in the request
        assert payload["seed"] == row["seed"]
        assert row["seed"] == trial_seed(20261221, row["item_id"], row["repeat"])
    by = {(r["item_id"], r["language"], r["repeat"]): r for r in rows}
    en = by["math-synth-0001", "en", 0]["request_json"]["messages"]
    assert en[1]["content"] == EN_MATH_PROMPT
    assert by["math-synth-0001", "ko", 1]["request_json"]["messages"][0]["content"] == KO_SYSTEM
    # Matched versions share a seed; repeats do not.
    for item in TWO_ITEMS:
        for repeat in (0, 1):
            assert len({by[item, lang, repeat]["seed"] for lang in LANGUAGES}) == 1
        assert by[item, "ko", 0]["seed"] != by[item, "ko", 1]["seed"]


# --- mock scenarios --------------------------------------------------------------------------

# (exit code, trial states, attempts, auto correctness, format status, generation status)
COMPLETED12 = Counter({"completed": 12})
SCENARIOS: dict[str, tuple[int, Counter[str], int, str | None, str | None, str | None]] = {
    "correct": (0, COMPLETED12, 12, "correct", "ok", "complete"),
    "wrong": (0, COMPLETED12, 12, "incorrect", "ok", "complete"),
    "malformed": (0, COMPLETED12, 12, "unresolved", "malformed", "complete"),
    "missing_marker": (0, COMPLETED12, 12, "unresolved", "missing", "complete"),
    "empty": (0, COMPLETED12, 12, "unresolved", "missing", "empty"),
    "truncated": (0, COMPLETED12, 12, "correct", "ok", "truncated"),
    "no_usage": (0, COMPLETED12, 12, "correct", "ok", "complete"),
    "language_mismatch": (0, COMPLETED12, 12, "correct", "ok", "complete"),
    # A transport error is retried twice (3 attempts), then the third failed trial in a row halts.
    "transport_error": (2, Counter(technical_failure=3, pending=9), 9, None, None, None),
    "timeout": (2, Counter(timeout=3, pending=9), 3, None, None, None),
    "fatal": (2, Counter(pending=12), 1, None, None, None),
    # Context errors are terminal for the trial but not a server fault: the run goes on.
    "context_error": (0, Counter(context_error=12), 12, None, None, None),
    "transient_then_ok": (0, COMPLETED12, 24, "correct", "ok", "complete"),
}


@pytest.mark.parametrize("scenario", sorted(SCENARIOS))
def test_each_mock_scenario_gives_the_expected_grade_and_state(
    harness: Harness, scenario: str
) -> None:
    exit_code, states, attempts, correctness, fmt, generation = SCENARIOS[scenario]
    code, out = harness.run(scenario=scenario)
    assert code == exit_code, out
    assert "SYNTHETIC" in out
    rows = harness.trials()
    assert len(rows) == 12  # every logical trial is exported, whatever its state
    assert Counter(r["state"] for r in rows) == states
    assert query(harness.db, "SELECT COUNT(*) FROM attempts")[0][0] == attempts
    assert query(harness.db, "SELECT COUNT(*) FROM trials")[0][0] == 12  # retries add no trials
    graded = [r for r in rows if r["state"] == "completed"]
    for row in graded:
        assert (row["auto_correctness"], row["format_status"], row["generation_status"]) == (
            correctness, fmt, generation
        )  # fmt: skip
        assert row["final_correctness"] == correctness and row["review_state"] == "none"
        assert row["needs_review"] is (correctness == "unresolved")
    for row in rows:
        if row["state"] != "completed":
            assert row["grade_id"] is None and row["final_correctness"] is None
    if scenario == "language_mismatch":
        assert {r["language_status"] for r in graded} == {"mismatch"}
        assert all(r["auto_correctness"] == "correct" for r in graded)  # correct, wrong language
    if scenario == "correct":
        assert {r["parsed_answer"] for r in graded} == {"47", "B"}
        assert {r["language_status"] for r in graded} <= {"unknown", "compliant"}
    if scenario == "no_usage":
        assert all(r["input_tokens"] is None and r["total_tokens"] is None for r in graded)
    if scenario == "truncated":
        assert {r["finish_reason"] for r in graded} == {"length"}
    if scenario == "transient_then_ok":
        assert {tuple(r["attempt_outcomes"]) for r in rows} == {("transport_error", "completed")}
    if scenario == "wrong":
        assert {len(r["attempt_outcomes"]) for r in rows} == {1}  # never re-asked for a right one
    if scenario == "fatal":
        assert query(harness.db, "SELECT outcome FROM attempt_results") == [("fatal_error",)]
    if scenario == "transport_error":
        assert {r["attempt_count"] for r in rows if r["state"] == "technical_failure"} == {3}
        assert "coverage: 0 of 12" in out and "technical_failure=3" in out
    if scenario == "context_error":
        assert "coverage: 0 of 12" in out and "context_error=12" in out


def test_summary_counts_have_denominators_and_unresolved_counts_as_failure(
    harness: Harness,
) -> None:
    code, out = harness.run(scenario="missing_marker")
    assert code == 0
    assert "strict accuracy: 0 correct of 12 completed trials" in out
    assert "unresolved 12" in out and "awaiting review: 12" in out
    assert "%" not in out  # counts only


# --- interrupt and resume --------------------------------------------------------------------


def test_kill_minus_nine_then_resume_leaves_no_duplicates(harness: Harness, tmp_path: Path) -> None:
    config = write_config(tmp_path, latency_s=0.3)
    process, run_id = start_run_process(harness.db, config)
    try:
        wait_for_completed(harness.db, 2)
        process.send_signal(signal.SIGKILL)
        process.communicate(timeout=30)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    assert process.returncode == -signal.SIGKILL
    done_before = query(harness.db, "SELECT COUNT(*) FROM trials WHERE state = 'completed'")[0][0]
    assert 2 <= done_before < 12

    code, out, _ = harness.cli("status", "--run", run_id)
    assert code == 0 and "The process died" in out and "prism resume" in out

    code, out, _ = harness.cli("resume", "--run", run_id)
    assert code == 0, out
    assert query(harness.db, "SELECT COUNT(*) FROM trials")[0][0] == 12
    assert query(harness.db, "SELECT COUNT(*) FROM trials WHERE state = 'completed'")[0][0] == 12
    per_trial = query(
        harness.db,
        """SELECT t.id, COUNT(r.attempt_id) FROM trials t JOIN attempts a ON a.trial_id = t.id
           JOIN attempt_results r ON r.attempt_id = a.id AND r.outcome = 'completed'
           GROUP BY t.id""",
    )
    assert len(per_trial) == 12 and {count for _, count in per_trial} == {1}  # no duplicates
    assert query(harness.db, "SELECT COUNT(*), COUNT(DISTINCT trial_id) FROM grades") == [(12, 12)]
    interrupted = query(
        harness.db, "SELECT COUNT(*) FROM attempt_results WHERE outcome = 'interrupted'"
    )[0][0]
    assert interrupted <= 1  # at most the one request that was in flight at the kill
    assert query(harness.db, "SELECT COUNT(*) FROM attempts")[0][0] == 12 + interrupted
    assert query(harness.db, "SELECT COUNT(*) FROM attempts a LEFT JOIN attempt_results r "
                 "ON r.attempt_id = a.id WHERE r.attempt_id IS NULL") == [(0,)]  # fmt: skip
    kinds = [e[0] for e in query(harness.db, "SELECT kind FROM run_events ORDER BY id")]
    assert kinds[0] == "start" and "resume" in kinds and kinds[-1] == "completed"


# --- exports ---------------------------------------------------------------------------------


def test_export_round_trips_korean_and_japanese_text(harness: Harness) -> None:
    assert harness.run()[0] == 0
    out = harness.export()
    dataset = load_dataset(SAMPLE_MANIFEST)
    item = next(i for i in dataset.items if i.id == "math-synth-0001")
    expected = {lang: item.prompts[lang] for lang in ("ko", "ja")}
    assert expected["ko"].startswith("한 빵집에서") and expected["ja"].startswith("あるパン屋が")
    json_rows = read_jsonl(out / "trials.jsonl")
    with (out / "trials.csv").open(encoding="utf-8", newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == len(json_rows) == 12
    for csv_row, json_row in zip(csv_rows, json_rows, strict=True):
        assert csv_row["trial_id"] == str(json_row["trial_id"])
        assert csv_row["user_prompt"] == json_row["user_prompt"]
        assert csv_row["response_content"] == json_row["response_content"]
        if csv_row["item_id"] == "math-synth-0001" and csv_row["language"] in expected:
            assert csv_row["user_prompt"].startswith(expected[csv_row["language"]])
            assert csv_row["response_content"] == "FINAL: 47"
    raw = (out / "trials.csv").read_bytes()
    assert expected["ko"].encode() in raw and expected["ja"].encode() in raw
    assert b"\\ud55c" not in raw and b"\\u3042" not in raw  # not ASCII-escaped
    manifest = json.loads((out / "manifest.json").read_text("utf-8"))
    assert manifest["manifest"]["config"]["languages"] == list(LANGUAGES)


def test_planned_conditions_can_be_rebuilt_from_the_exported_manifest(harness: Harness) -> None:
    assert harness.run()[0] == 0
    out = harness.export()
    document = json.loads((out / "manifest.json").read_text("utf-8"))
    manifest = document["manifest"]
    config = manifest["config"]
    schedule = build_schedule(
        [model["id"] for model in config["models"]],
        manifest["item_ids"],
        config["languages"],
        config["repeats"],
        config["scheduler_seed"],
    )
    assert manifest["planned_count"] == len(schedule) == 12
    rows = sorted(read_jsonl(out / "trials.jsonl"), key=lambda r: r["position"])
    assert [(k.model, k.item_id, k.language, k.repeat) for k in schedule] == [
        (r["model"], r["item_id"], r["language"], r["repeat"]) for r in rows
    ]
    assert [trial_seed(config["run_seed"], k.item_id, k.repeat) for k in schedule] == [
        r["seed"] for r in rows
    ]
    assert manifest["item_ids"] == list(TWO_ITEMS)
    assert document["manifest_sha256_verified"] is True
    stored = query(harness.db, "SELECT manifest_sha256 FROM runs")[0][0]
    assert document["manifest_sha256"] == stored


def test_export_refuses_to_overwrite_without_force(harness: Harness) -> None:
    assert harness.run()[0] == 0
    out = harness.export()
    code, _, err = harness.cli("export", "--run", harness.run_id(), "--out", str(out))
    assert code == 1 and "--force" in err and "Traceback" not in err
    code, _, _ = harness.cli("export", "--run", harness.run_id(), "--out", str(out), "--force")
    assert code == 0


# --- dry run ---------------------------------------------------------------------------------


def test_plan_opens_no_socket_and_creates_no_database(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: object, **kwargs: object) -> Any:
        raise AssertionError(f"network access attempted: {args!r}")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    configs = [
        REPO / "configs" / "mock.example.yaml",
        REPO / "configs" / "pilot.example.yaml",  # a real LM Studio provider: still no network
        write_config(harness.tmp, stage="pilot"),
    ]
    for config in configs:
        code, out, err = harness.cli("plan", "--config", str(config))
        assert code == 0 and "planned trials" in out, err
    assert not harness.db.parent.exists()


def test_pilot_command_never_reaches_a_server_when_it_is_refused(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: object, **kwargs: object) -> Any:
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    code, _, err = harness.cli("pilot", "--config", str(write_config(harness.tmp)))  # stage mock
    assert code == 1 and "needs stage pilot" in err
    assert not harness.db.parent.exists()


def test_database_is_plain_sqlite_readable_after_the_run(harness: Harness) -> None:
    assert harness.run()[0] == 0
    with sqlite3.connect(harness.db) as connection:
        assert connection.execute("SELECT COUNT(*) FROM trials").fetchone() == (12,)
