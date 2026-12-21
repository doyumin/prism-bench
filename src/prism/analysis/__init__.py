"""Read a consistent run snapshot and write Prism's analysis artifacts."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from prism.export import trial_rows
from prism.storage import Storage
from prism.types import JsonDict


class _ReadSnapshot(Storage):
    """Reuse Storage's readers without its schema initialization or write pragmas."""

    def __init__(self, path: Path) -> None:
        self.path = path.resolve()
        self._db = sqlite3.connect(f"{self.path.as_uri()}?mode=ro", uri=True)
        self._db.row_factory = sqlite3.Row

    @contextmanager
    def _transaction(self, *, write: bool = True) -> Iterator[sqlite3.Connection]:
        if write:
            raise RuntimeError("Analysis storage is read-only")
        # get_trials also requests a read transaction. Reuse the enclosing snapshot.
        if self._db.in_transaction:
            yield self._db
        else:
            with super()._transaction(write=False) as db:
                yield db


def _compatibility(run: JsonDict) -> JsonDict:
    manifest = run["manifest"]
    config = manifest["config"]
    return {
        "dataset_sha256": manifest["dataset"]["sha256"],
        "prompt_sha256": manifest["prompts"]["sha256"],
        "sampling": config["sampling"],
        "languages": sorted(config["languages"]),
        "repeats": config["repeats"],
        "scorer_version": manifest["scorer_version"],
        "stage": run["stage"],
        "synthetic": bool(run["synthetic"]),
    }


def _load(path: Path, run_ids: Sequence[str]) -> tuple[JsonDict, list[JsonDict]]:
    if not run_ids or len(set(run_ids)) != len(run_ids):
        raise ValueError("Provide at least one --run and specify each run only once")

    models: dict[str, JsonDict] = {}
    rows: list[JsonDict] = []
    differences: list[str] = []
    run_details = []
    grade_versions: set[str] = set()
    with _ReadSnapshot(path) as storage, storage._transaction(write=False):
        runs = [storage.get_run(run_id) for run_id in run_ids]
        common = _compatibility(runs[0])
        for run in runs:
            run_id = run["id"]
            fields = _compatibility(run)
            for key, expected in common.items():
                if fields[key] != expected:
                    differences.append(
                        f"{key}: {run_ids[0]}={expected!r}, {run_id}={fields[key]!r}"
                    )
            concurrency = run["manifest"]["config"]["execution"]["concurrency"]
            for model in storage.get_models(run_id):
                name = model["id"]
                if name in models:
                    differences.append(
                        f"model {name!r} is in both {models[name]['run_id']} and {run_id}"
                    )
                models[name] = {**model, "run_id": run_id, "concurrency": concurrency}
        if differences:
            raise ValueError("Incompatible runs: " + " | ".join(differences))
        for run in runs:
            run_id = run["id"]
            data = trial_rows(storage, run_id)
            versions = sorted({row["scorer_version"] for row in data if row["scorer_version"]})
            grade_versions.update(versions)
            incomplete = run["status"] != "completed" or any(
                row["state"] == "pending"
                or (row["state"] == "completed" and row["final_correctness"] is None)
                for row in data
            )
            run_details.append(
                {
                    "run_id": run_id,
                    "status": run["status"],
                    "n_trials": len(data),
                    "incomplete": incomplete,
                    "grade_scorer_versions": versions,
                }
            )
            rows.extend(data)
    if len(grade_versions) > 1:
        detail = ", ".join(f"{r['run_id']}={r['grade_scorer_versions']}" for r in run_details)
        raise ValueError(f"Incompatible active grade scorer_version values: {detail}")

    incomplete = any(run["incomplete"] for run in run_details)
    flags = [
        label
        for label, applies in (
            ("SYNTHETIC", common["synthetic"]),
            ("PILOT", common["stage"] == "pilot"),
            ("INCOMPLETE", incomplete),
            ("EXPLORATORY", common["stage"] == "exploratory"),
        )
        if applies
    ]
    return {
        **common,
        "languages": runs[0]["manifest"]["config"]["languages"],
        "flags": flags,
        "incomplete": incomplete,
        "runs": run_details,
        "models": models,
        "n_trials": len(rows),
        "grade_scorer_version": next(iter(grade_versions), None),
        "gap_axis": "total_parameters"
        if models and all(m.get("total_parameters") is not None for m in models.values())
        else "model",
    }, rows


def analyze_runs(path: Path, run_ids: Sequence[str], out: Path, *, force: bool = False) -> JsonDict:
    from prism.analysis.report import write_report
    from prism.analysis.statistics import BOOTSTRAPS, FLIPS, SEED, compute_tables

    summary, rows = _load(path, run_ids)
    tables = compute_tables(rows, summary["models"], summary["languages"], summary["repeats"])
    warnings = sorted(
        {row["warning"] for data in tables.values() for row in data if row.get("warning")}
    )
    if summary["incomplete"]:
        warnings.append("incomplete_run")
    if not tables["e2"]:
        warnings.append("no_documented_within_family_model_pair")
    if summary["grade_scorer_version"] not in {None, summary["scorer_version"]}:
        warnings.append("active_grades_rescored_since_manifest")
    if len({m["concurrency"] for m in summary["models"].values()}) > 1:
        warnings.append("mixed_concurrency")
    summary.update(
        tables=tables,
        warnings=warnings,
        seed=SEED,
        bootstrap_resamples=BOOTSTRAPS,
        monte_carlo_flips=FLIPS,
        confidence_level=0.95,
        chart_dpi=200,
        chart_aspect_ratio="16:9",
    )
    write_report(summary, out, force=force, database=path)
    return summary
