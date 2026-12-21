"""Export: lossless text, missing values, review/grade separation, overwrite safety."""

from __future__ import annotations

import asyncio
import csv
import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from prism.config import MockProvider
from prism.export import csv_cell, export_run, json_line, resolve_final, trial_rows
from prism.providers.mock import MockChatProvider
from prism.runner.executor import execute, mock_answer_lookup
from prism.storage import Storage
from prism.types import (
    ChatRequest,
    Correctness,
    ProviderResult,
    RunStatus,
    canonical_json,
    sha256_text,
)
from runner_helpers import RUN_ID, SCORER, fake_grade, make_run

TRICKY = '풀이: 먼저 計算する。 둘째 줄\r\n"인용", 쉼표, 日本語のテキスト 😀 é\nFINAL: 38'


class TextProvider(MockChatProvider):
    """The mock provider with a chosen response text and timing."""

    def __init__(self, config: MockProvider, answers: dict[str, str], **fields: Any) -> None:
        super().__init__(config, answers)
        self.fields = fields

    async def complete(self, request: ChatRequest) -> ProviderResult:
        result = await super().complete(request)
        content = self.fields.get("content", result.content)
        raw = json.dumps({"content": content, "原文": "한국어"}, ensure_ascii=False)
        return dataclasses.replace(
            result, **{**self.fields, "content": content, "raw_response": raw}
        )


def run_to_end(
    tmp_path: Path, *, scenario: str = "correct", execute_run: bool = True, **fields: Any
) -> tuple[Storage, MockProvider]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    storage = Storage(tmp_path / "run.db")
    config = make_run(storage, scenario=scenario, execution={"backoff_initial_s": 0})
    assert isinstance(config.provider, MockProvider)
    if execute_run:
        provider = TextProvider(config.provider, mock_answer_lookup(storage, RUN_ID), **fields)
        status = asyncio.run(execute(storage, RUN_ID, provider, grader=fake_grade))
        assert status is RunStatus.COMPLETED
    return storage, config.provider


def read_csv(path: Path, encoding: str = "utf-8") -> list[dict[str, str]]:
    with path.open(encoding=encoding, newline="") as handle:
        return list(csv.DictReader(handle))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    text = path.read_text("utf-8")
    assert text.endswith("\n")
    return [json.loads(line) for line in text.split("\n")[:-1]]


def test_korean_japanese_and_awkward_text_round_trip(tmp_path: Path) -> None:
    storage, _ = run_to_end(tmp_path, content=TRICKY)
    with storage:
        out = tmp_path / "out"
        written = export_run(storage, RUN_ID, out, "all")
    assert written["trials.csv"] == written["trials.jsonl"] == 12
    csv_rows = read_csv(out / "trials.csv")
    json_rows = read_jsonl(out / "trials.jsonl")
    assert len(csv_rows) == len(json_rows) == 12
    for csv_row, json_row in zip(csv_rows, json_rows, strict=True):
        assert csv_row["response_content"] == json_row["response_content"] == TRICKY
        assert json.loads(csv_row["raw_response"])["content"] == TRICKY
        assert json_row["raw_response"] == json.dumps(
            {"content": TRICKY, "原文": "한국어"}, ensure_ascii=False
        )
    # JSON lines survive readers that treat U+2028 as a line break.
    assert len((out / "trials.jsonl").read_text("utf-8").splitlines()) == 12
    assert b"\r\n" in (out / "trials.csv").read_bytes()  # embedded CRLF kept verbatim
    assert "한국어".encode() in (out / "attempts.jsonl").read_bytes()


def test_bom_is_optional(tmp_path: Path) -> None:
    storage, _ = run_to_end(tmp_path, content=TRICKY)
    with storage:
        export_run(storage, RUN_ID, tmp_path / "plain", "csv")
        export_run(storage, RUN_ID, tmp_path / "bom", "csv", bom=True)
    assert not (tmp_path / "plain" / "trials.csv").read_bytes().startswith(b"\xef\xbb\xbf")
    assert (tmp_path / "bom" / "trials.csv").read_bytes().startswith(b"\xef\xbb\xbf")
    assert read_csv(tmp_path / "bom" / "trials.csv", "utf-8-sig") == read_csv(
        tmp_path / "plain" / "trials.csv"
    )
    assert not (tmp_path / "plain" / "trials.jsonl").exists()  # --format csv


def test_missing_values_are_empty_or_null_never_zero(tmp_path: Path) -> None:
    storage, _ = run_to_end(tmp_path, execute_run=False)
    with storage:
        export_run(storage, RUN_ID, tmp_path / "out", "all")
    row = read_csv(tmp_path / "out" / "trials.csv")[0]
    jrow = read_jsonl(tmp_path / "out" / "trials.jsonl")[0]
    assert row["state"] == "pending" and row["attempt_count"] == "0"
    for column in (
        "attempt_id", "latency_s", "input_tokens", "output_tokens", "total_tokens",
        "reasoning_tokens", "ttft_s", "generation_s", "tokens_per_second", "finish_reason",
        "response_content", "raw_response", "grade_id", "auto_correctness", "needs_review",
        "review_decision", "final_correctness", "final_source",
    ):  # fmt: skip
        assert row[column] == "", column
        assert jrow[column] is None, column
    assert row["synthetic"] == "true" and jrow["synthetic"] is True
    assert row["stage"] == jrow["stage"] == "mock"


def test_unreported_usage_and_timing_stay_null(tmp_path: Path) -> None:
    storage, _ = run_to_end(tmp_path, scenario="no_usage")
    with storage:
        export_run(storage, RUN_ID, tmp_path / "out", "all")
    row = read_jsonl(tmp_path / "out" / "trials.jsonl")[0]
    assert row["state"] == "completed" and row["response_content"] is not None
    for column in ("input_tokens", "output_tokens", "total_tokens", "reasoning_tokens", "ttft_s",
                   "generation_s", "tokens_per_second"):  # fmt: skip
        assert row[column] is None, column
    assert row["latency_s"] is not None  # client-observed latency is always known


def test_tokens_per_second_only_when_both_values_exist(tmp_path: Path) -> None:
    storage, _ = run_to_end(tmp_path, output_tokens=40, generation_s=2.0)
    with storage:
        rows = trial_rows(storage, RUN_ID)
    assert {row["tokens_per_second"] for row in rows} == {20.0}  # 40 tokens / 2.0 s
    storage, _ = run_to_end(tmp_path / "zero", output_tokens=40, generation_s=0.0)
    with storage:
        assert {row["tokens_per_second"] for row in trial_rows(storage, RUN_ID)} == {None}


def test_grade_review_and_final_correctness_are_separate(tmp_path: Path) -> None:
    storage, _ = run_to_end(tmp_path, content="no marker here")  # fake_grade: unresolved
    with storage:
        trials = storage.get_trials(RUN_ID)
        target = trials[0]
        grade = target["grade"]
        assert grade["correctness"] == "unresolved"
        storage.append_review(target["id"], grade["id"], "dh", Correctness.CORRECT, "looks right")
        rows = {row["trial_id"]: row for row in trial_rows(storage, RUN_ID)}
        row = rows[target["id"]]
        assert (row["auto_correctness"], row["review_decision"]) == ("unresolved", "correct")
        assert (row["review_state"], row["final_correctness"], row["final_source"]) == (
            "current", "correct", "review"
        )  # fmt: skip
        other = rows[trials[1]["id"]]
        assert (other["review_state"], other["final_correctness"], other["final_source"]) == (
            "none", "unresolved", "grade"
        )  # fmt: skip

        # A newer grade makes the old review stale: flagged, kept, and NOT inherited.
        newer = dataclasses.replace(
            fake_grade({"answer": {"value": 1}}, "ko", "FINAL: 7", None),
            scorer_version="v2",
        )
        assert newer.correctness is Correctness.INCORRECT
        storage.append_grade(target["id"], grade["attempt_id"], newer)
        row = {r["trial_id"]: r for r in trial_rows(storage, RUN_ID)}[target["id"]]
        assert row["review_decision"] == "correct" and row["review_state"] == "stale"
        assert row["scorer_version"] == "v2" and row["auto_correctness"] == "incorrect"
        assert (row["final_correctness"], row["final_source"]) == ("incorrect", "grade")
        assert row["review_grade_id"] == grade["id"] != row["grade_id"]


def test_resolve_final_rules() -> None:
    grade = {"id": 5, "correctness": "incorrect"}
    assert resolve_final({"grade": None, "review": None}).final is None
    assert resolve_final({"grade": grade, "review": None}).final == "incorrect"
    current = {"grade_id": 5, "decision": "correct"}
    assert resolve_final({"grade": grade, "review": current}).final == "correct"
    stale = {"grade_id": 4, "decision": "correct"}
    result = resolve_final({"grade": grade, "review": stale})
    assert (result.final, result.review_state) == ("incorrect", "stale")


def test_cell_and_line_serialisation() -> None:
    assert csv_cell(None) == "" and csv_cell(True) == "true" and csv_cell(False) == "false"
    assert csv_cell(0) == "0" and csv_cell(0.25) == "0.25" and csv_cell("") == ""
    assert csv_cell({"b": "한", "a": [1]}) == '{"a":[1],"b":"한"}'
    assert json_line({"x": "a b "}) == '{"x":"a\\u2028b\\u2029"}'
    assert json.loads(json_line({"x": "a b"}))["x"] == "a b"


def test_attempts_events_and_manifest_files(tmp_path: Path) -> None:
    storage, _ = run_to_end(tmp_path, scenario="transient_then_ok")
    with storage:
        export_run(storage, RUN_ID, tmp_path / "out", "jsonl")
        stored = storage.get_run(RUN_ID)
    out = tmp_path / "out"
    trials = read_jsonl(out / "trials.jsonl")
    attempts = read_jsonl(out / "attempts.jsonl")
    assert len(trials) == 12 and len(attempts) == 24  # a retry is an attempt, not a trial
    assert {tuple(t["attempt_outcomes"]) for t in trials} == {("transport_error", "completed")}
    assert {a["trial_id"] for a in attempts} == {t["trial_id"] for t in trials}
    failed = [a for a in attempts if a["outcome"] == "transport_error"]
    done = [a for a in attempts if a["outcome"] == "completed"]
    assert len(failed) == len(done) == 12
    assert all(a["raw_response"] is None and a["content"] is None for a in failed)
    assert all(a["raw_response"] and a["error_type"] is None for a in done)
    assert all(a["error_type"] == "TransientError" for a in failed)
    events = read_jsonl(out / "events.jsonl")
    assert [e["kind"] for e in events] == ["start", "completed"]
    for row in (*trials, *attempts, *events):
        assert (row["run_id"], row["stage"], row["synthetic"]) == (RUN_ID, "mock", True)
    document = json.loads((out / "manifest.json").read_text("utf-8"))
    assert document["manifest"] == stored["manifest"]  # stored manifest unchanged
    assert document["manifest_sha256"] == stored["manifest_sha256"]
    assert sha256_text(canonical_json(document["manifest"])) == document["manifest_sha256"]
    assert document["manifest_sha256_verified"] is True
    assert document["status"] == "completed" and document["run_id"] == RUN_ID
    assert document["environments"] and document["environments"][0]["model"] == "test-model"
    assert document["files"] == {
        "trials.jsonl": 12, "attempts.jsonl": 24, "events.jsonl": 2, "items.jsonl": 2,
        "manifest.json": 1
    }  # fmt: skip
    assert SCORER == document["manifest"]["scorer_version"]


def test_existing_files_are_never_overwritten_without_force(tmp_path: Path) -> None:
    storage, _ = run_to_end(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "manifest.json").write_text("precious", encoding="utf-8")
    with storage:
        with pytest.raises(FileExistsError, match=r"manifest\.json"):
            export_run(storage, RUN_ID, out, "all")
        assert sorted(p.name for p in out.iterdir()) == ["manifest.json"]  # nothing half-written
        assert (out / "manifest.json").read_text("utf-8") == "precious"
        export_run(storage, RUN_ID, out, "all", force=True)
    assert json.loads((out / "manifest.json").read_text("utf-8"))["run_id"] == RUN_ID
    assert not [p for p in out.iterdir() if p.name.endswith(".tmp")]


def test_unknown_run_exports_nothing(tmp_path: Path) -> None:
    storage, _ = run_to_end(tmp_path)
    with storage, pytest.raises(KeyError, match="Unknown run"):
        export_run(storage, "nope", tmp_path / "out")
    assert not (tmp_path / "out").exists()
