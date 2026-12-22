"""Hand-worked statistics and generated artifacts from a temporary mock run."""

from __future__ import annotations

import csv
import json
import sys
import warnings
from pathlib import Path

import pytest
import yaml
from PIL import Image

from prism.analysis.statistics import compute_tables, estimate, holm, permutation
from prism.cli import main
from prism.runner.manifest import create_run
from prism.storage import Storage
from prism.types import JsonDict
from test_cli import query, write_config

LANGUAGES = ("ko", "en", "ja")


def _trial(
    item: str,
    category: str,
    language: str,
    correctness: str,
    *,
    repeat: int = 0,
    state: str = "completed",
    model: str = "A",
) -> JsonDict:
    return {
        "model": model,
        "language": language,
        "item_id": item,
        "item_group": item,
        "category": category,
        "origin_language": "ko",
        "difficulty": "easy",
        "source_kind": "original",
        "repeat": repeat,
        "state": state,
        "final_correctness": correctness,
        "format_status": "ok",
        "language_status": "compliant",
        "generation_status": "complete",
        "review_state": "none",
        "parsed_answer": "1",
        "input_tokens": None,
        "output_tokens": None,
        "reasoning_tokens": None,
        "latency_s": None,
        "tokens_per_second": None,
    }


def test_denominators_weights_and_direction() -> None:
    rows = [
        _trial(
            item, category, lang, "correct" if lang == "ko" or category == "logic" else "unresolved"
        )
        for item, category in (("a", "math"), ("b", "math"), ("c", "logic"))
        for lang in LANGUAGES
    ]
    rows += [
        _trial("a", "math", "ko", "correct", repeat=1, state="timeout"),
        _trial("b", "math", "ko", "correct", repeat=1, state="pending"),
        _trial("d", "logic", "ko", "incorrect"),
        _trial("d", "logic", "en", "correct", state="technical_failure"),
        _trial("d", "logic", "ja", "correct", state="context_error"),
    ]
    tables = compute_tables(rows, {"A": {"concurrency": 2}}, LANGUAGES, 2)
    overall = {
        (row["language"], row["sample"], row["scenario"]): row
        for row in tables["accuracy"]
        if row["scope"] == "overall"
    }
    assert overall["ko", "available", "completed"]["estimate"] == 75.0
    assert overall["ko", "available", "timeout_as_zero"]["estimate"] == 62.5
    assert overall["en", "available", "terminal_failures_as_zero"]["estimate"] == 25.0
    assert overall["ko", "matched", "completed"]["estimate"] == 100.0
    assert overall["en", "matched", "completed"]["estimate"] == 50.0
    assert overall["ko", "matched", "completed"]["n"] == 3
    assert overall["ko", "matched", "completed"]["ci_low"] is None
    assert tables["coverage"][0]["coverage"] == 4 / 6
    assert tables["dropped_items"][0]["missing_languages"] == ["en", "ja"]
    gaps = [row for row in tables["language_gaps"] if row["label"] == "primary"]
    assert [(row["left"], row["right"], row["estimate"]) for row in gaps] == [
        ("ko", "en", 50.0),
        ("ja", "en", 0.0),
        ("ko", "ja", 50.0),
    ]
    missing = tables["metrics"][0]
    assert missing["n"] == 0 and missing["missing"] == 4 and missing["mean"] is None


def test_strict_format_sensitivity_keeps_the_primary_denominator() -> None:
    rows = [_trial("a", "math", "en", "correct", repeat=i) for i in range(4)]
    for row, status in zip(rows, ("ok", "boxed_fallback", "next_line", "missing"), strict=True):
        row.update(format_status=status, scorer_version="2")
    tables = compute_tables(rows, {"A": {"concurrency": 1}}, ("en",), 4)
    overall = {
        row["scenario"]: row
        for row in tables["accuracy"]
        if row["scope"] == "overall" and row["sample"] == "available"
    }
    # A missing FINAL line scores 0 in the primary measure even when a reviewer accepted it.
    assert overall["completed"]["estimate"] == 75.0
    assert overall["reviewed_semantic"]["estimate"] == 100.0
    assert overall["strict_format"]["estimate"] == 25.0
    assert overall["completed"]["n_trials"] == overall["strict_format"]["n_trials"] == 4


def test_pairing_between_models_and_metric_pairs() -> None:
    rows = [
        _trial(item, "math", lang, "correct", model=model)
        for model in ("A", "B")
        for item in ("x", "y", "z")
        for lang in LANGUAGES
    ]
    for row in rows:
        if row["model"] == "B" and row["item_id"] == "z" and row["language"] == "ja":
            row["state"] = "pending"
        if row["model"] == "B" and row["language"] == "en":
            row["final_correctness"] = "incorrect"
        row["output_tokens"] = {"ko": 10, "en": 5, "ja": 0}[row["language"]]
    rows[1]["output_tokens"] = 0
    models = {
        "A": {"family": "F", "total_parameters": 3, "concurrency": 1},
        "B": {"family": "F", "total_parameters": 7, "concurrency": 2},
    }
    tables = compute_tables(rows, models, LANGUAGES, 1)
    first = tables["e2"][0]
    assert first["n"] == 2 and first["estimate"] == 100
    assert first["baseline_gap_pp"] == 0 and first["comparison_gap_pp"] == 100
    assert first["dropped_items"] == ["z"]
    stat = next(
        row
        for row in tables["metric_pairs"]
        if row["model"] == "A"
        and row["language"] == "ko"
        and row["metric"] == "output_tokens"
        and row["measure"] == "ratio"
    )
    assert stat["estimate"] == 2 and stat["n_pairs"] == 2 and stat["missing_pairs"] == 1
    assert tables["consistency"][0]["estimate"] is None


def test_holm_and_sign_flips() -> None:
    assert holm([0.04, 0.01, 0.03]) == pytest.approx([0.06, 0.03, 0.06])
    assert holm([None, 0.01, None]) == [None, 0.03, None]
    keys = [("math", "g1", "a"), ("math", "g1", "a2"), ("math", "g2", "b")]
    assert permutation(keys, [1, 1, 1]) == (0.5, "exact", 4)
    assert permutation(keys, [0, 0, 0]) == (1, "exact", 4)
    assert permutation([], []) == (None, None, 0)
    many = [("math", str(i), str(i)) for i in range(16)]
    result = permutation(many, [1] * len(many))
    assert 0 < result[0] <= 0.002
    assert result[1:] == ("monte_carlo", 20_000)
    assert result == permutation(many, [1] * len(many))


def test_group_bootstrap_preserves_pairs_and_unequal_weights() -> None:
    keys = [
        ("logic", "a", "1"),
        ("logic", "a", "2"),
        ("logic", "b", "3"),
        ("math", "c", "4"),
        ("math", "d", "5"),
    ]
    rows = [(100, 90), (100, 90), (0, -10), (0, -10), (0, -10)]
    first, second, spread = estimate(keys, rows, spread=True)
    assert first["estimate"] == pytest.approx(100 / 3)
    assert first["ci_low"] == 0 and first["ci_high"] == 50
    assert second["estimate"] == pytest.approx(first["estimate"] - 10)
    assert (spread["ci_low"], spread["ci_high"]) == pytest.approx((10, 10))
    empty_ci = estimate(keys[:2], rows[:2])[0]
    assert empty_ci["ci_low"] is None and empty_ci["n_groups"] == 1


def test_analyze_rejects_incompatible_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    db = tmp_path / "test.db"
    out = tmp_path / "report"
    first = write_config(tmp_path, name="first", repeats=1)
    second = write_config(tmp_path, name="second", repeats=2)
    config = yaml.safe_load(second.read_text(encoding="utf-8"))
    config["sampling"]["temperature"] = 0.8
    second.write_text(yaml.safe_dump(config), encoding="utf-8")
    with Storage(db) as storage:
        a = create_run(storage, first)
        b = create_run(storage, second)
    assert main(["analyze", "--db", str(db), "--run", a, "--run", b, "--out", str(out)]) == 1
    err = capsys.readouterr().err
    assert all(field in err for field in ("Incompatible runs", "repeats", "sampling", "mock-model"))
    assert not out.exists()


def test_analyze_cli_mock(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = tmp_path / "temp.db"
    out = tmp_path / "report"
    model_a, model_b = "테스트 3B", "日本語 7B"
    for i, name in enumerate((model_a, model_b)):
        config_path = write_config(tmp_path, name=f"sample-{i}", items=None, models=(name,))
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        config["models"][0].update(family="검증용", total_parameters=(3 + 4 * i) * 10**9)
        config_path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
        assert main(["--db", str(db), "run", "--config", str(config_path)]) == 0
    a, b = [row[0] for row in query(db, "SELECT id FROM runs ORDER BY created_at")]
    argv = ["analyze", "--db", str(db), "--run", a, "--run", b, "--out", str(out)]
    with warnings.catch_warnings():
        if sys.platform == "darwin":
            warnings.filterwarnings("error", message=r"Glyph .* missing from font")
        assert main(argv) == 0
    assert "SYNTHETIC" in capsys.readouterr().out
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["flags"] == ["SYNTHETIC"]
    assert summary["gap_axis"] == "total_parameters"
    assert summary["seed"] == 20261221 and summary["bootstrap_resamples"] == 10_000
    assert len(summary["tables"]["e2"]) == 3
    primary = [row for row in summary["tables"]["language_gaps"] if row["label"] == "primary"]
    assert len(primary) == 6 and all(row["holm_p"] == 1 for row in primary)
    with (out / "coverage.csv").open(encoding="utf-8", newline="") as csv_file:
        coverage = list(csv.DictReader(csv_file))
    assert len(coverage) == 6 and coverage[0]["n"] == "20"
    assert summary["tables"]["metrics"][0]["concurrency"] == 1
    html = (out / "report.html").read_text(encoding="utf-8")
    assert "Prism 분석 보고서 · SYNTHETIC" in html and "data:image/svg+xml;base64," in html
    for name in summary["charts"]:
        with Image.open(out / f"{name}.png") as png:
            assert png.size == (2560, 1440)
            assert png.info["dpi"] == pytest.approx((200, 200), abs=0.01)
        assert (out / f"{name}.svg").is_file()
    assert main(argv) == 1


def test_analyze_unfinished_pilot(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = tmp_path / "test.db"
    out = tmp_path / "report"
    config = write_config(tmp_path, stage="pilot")
    with Storage(db) as storage:
        run_id = create_run(storage, config)
    args = ["analyze", "--db", str(db), "--run", run_id, "--out", str(out)]
    assert main(args) == 0
    assert "PILOT INCOMPLETE" in capsys.readouterr().out
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["flags"] == ["SYNTHETIC", "PILOT", "INCOMPLETE"]
    assert summary["gap_axis"] == "model"
    assert summary["tables"]["language_gaps"][0]["p"] is None
    assert summary["tables"]["coverage"][0]["pending"] == 4
    assert "INCOMPLETE" in (out / "report.html").read_text(encoding="utf-8")
    assert "INCOMPLETE" in (out / "e2.csv").read_text(encoding="utf-8")
    assert "INCOMPLETE" in (out / "accuracy.svg").read_text(encoding="utf-8")
    assert query(db, "SELECT status FROM runs") == [("created",)]
