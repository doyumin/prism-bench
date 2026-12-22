"""Item-weighted estimates and paired resampling, independent of storage and plotting."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from itertools import combinations
from math import isfinite
from statistics import mean
from unicodedata import normalize

import numpy as np

from prism.types import JsonDict

SEED = 20261221
BOOTSTRAPS = 10_000
FLIPS = 20_000
EXACT_LIMIT = 15
PAIRS = (("ko", "en"), ("ja", "en"), ("ko", "ja"))
STATES = ("completed", "timeout", "technical_failure", "context_error", "pending")
METRICS = ("input_tokens", "output_tokens", "reasoning_tokens", "latency_s", "tokens_per_second")
STATUS_FIELDS = ("format_status", "language_status", "generation_status")
ItemKey = tuple[str, str, str]  # category, group, item id


def _strata(keys: Sequence[ItemKey]) -> dict[str, dict[str, list[int]]]:
    strata: dict[str, dict[str, list[int]]] = {}
    for index, (category, group, _) in enumerate(keys):
        strata.setdefault(category, {}).setdefault(group, []).append(index)
    return strata


def _interval_warning(strata: dict[str, dict[str, list[int]]], n_groups: int) -> str | None:
    if not strata:
        return "no_observations"
    if n_groups < sum(map(len, strata.values())):
        return "cross_category_group"
    if any(len(groups) < 2 for groups in strata.values()):
        return "fewer_than_two_groups_in_category"
    return None


def estimate(
    keys: Sequence[ItemKey], values: Sequence[Sequence[float]], *, spread: bool = False
) -> list[JsonDict]:
    """One column per paired condition. Optionally append the max–min spread."""
    matrix = np.asarray(values, dtype=np.float64)
    strata = _strata(keys)
    n_groups = len({group for _, group, _ in keys})
    counts = {"n": len(keys), "n_groups": n_groups, "n_categories": len(strata)}
    points = None
    samples = None
    warning = _interval_warning(strata, n_groups)
    if keys:
        points = np.mean(
            [
                matrix[[i for indices in groups.values() for i in indices]].mean(axis=0)
                for groups in strata.values()
            ],
            axis=0,
        )
        if warning is None:
            rng = np.random.default_rng(SEED)
            samples = np.zeros((BOOTSTRAPS, len(values[0])))
            for groups in strata.values():
                indices_by_group = list(groups.values())
                sums = np.asarray([matrix[indices].sum(axis=0) for indices in indices_by_group])
                sizes = np.asarray([len(indices) for indices in indices_by_group])
                # Bound temporary arrays for larger datasets.
                for start in range(0, BOOTSTRAPS, 500):
                    batch = samples[start : start + 500]
                    picks = rng.integers(len(groups), size=(len(batch), len(groups)))
                    batch += sums[picks].sum(axis=1) / sizes[picks].sum(axis=1)[:, None]
            samples /= len(strata)
        if spread:
            points = np.append(points, np.ptp(points))
            if samples is not None:
                samples = np.column_stack((samples, np.ptp(samples, axis=1)))
    limits = np.percentile(samples, [2.5, 97.5], axis=0) if samples is not None else None
    columns = len(points) if points is not None else len(values[0]) + spread if values else 0
    return [
        {
            **counts,
            "estimate": float(points[i]) if points is not None else None,
            "ci_low": float(limits[0, i]) if limits is not None else None,
            "ci_high": float(limits[1, i]) if limits is not None else None,
            "warning": warning,
        }
        for i in range(columns)
    ]


def _empty_estimate() -> JsonDict:
    return dict(
        n=0,
        n_groups=0,
        n_categories=0,
        estimate=None,
        ci_low=None,
        ci_high=None,
        warning="no_observations",
    )


def _columns(
    keys: Sequence[ItemKey], columns: Sequence[Sequence[float]], *, spread: bool = False
) -> list[JsonDict]:
    if not keys:
        return [_empty_estimate() for _ in range(len(columns) + spread)]
    return estimate(keys, list(zip(*columns, strict=True)), spread=spread)


def permutation(
    keys: Sequence[ItemKey], differences: Sequence[float]
) -> tuple[float | None, str | None, int]:
    if not keys:
        return None, None, 0
    strata = _strata(keys)
    contributions: dict[str, float] = defaultdict(float)
    for groups in strata.values():
        category_size = sum(map(len, groups.values()))
        for group, indices in groups.items():
            # Group mean times its item weight in the category, then equal category weight.
            contributions[group] += (
                sum(differences[i] for i in indices) / category_size / len(strata)
            )
    weights = np.asarray(list(contributions.values()))
    n = len(weights)
    observed = abs(float(weights.sum()))
    threshold = observed - np.finfo(float).eps * max(1.0, float(np.abs(weights).sum())) * 8
    exact = n <= EXACT_LIMIT
    draws = 2**n if exact else FLIPS
    rng = np.random.default_rng(SEED)
    hits = 0
    for start in range(0, draws, 500):
        stop = min(start + 500, draws)
        bits = (
            (np.arange(start, stop)[:, None] >> np.arange(n)) & 1
            if exact
            else rng.integers(2, size=(stop - start, n), dtype=np.int8)
        )
        hits += int(np.count_nonzero(np.abs(((2 * bits - 1) * weights).sum(axis=1)) >= threshold))
    if exact:
        return hits / draws, "exact", draws
    return (hits + 1) / (draws + 1), "monte_carlo", draws


def holm(p_values: Sequence[float | None]) -> list[float | None]:
    ordered = sorted((p, i) for i, p in enumerate(p_values) if p is not None)
    adjusted: list[float | None] = [None] * len(p_values)
    running = 0.0
    for rank, (p, index) in enumerate(ordered):
        running = max(running, min(1.0, (len(p_values) - rank) * p))
        adjusted[index] = running
    return adjusted


def _key(row: JsonDict) -> ItemKey:
    return row["category"], row["item_group"], row["item_id"]


def _score(row: JsonDict) -> float:
    """Strict primary score (analysis plan): a missing or malformed answer is 0 even if a
    reviewer accepts its content; `_semantic_score` reports the reviewer's decision."""
    return float(
        row["final_correctness"] == "correct"
        and row.get("generation_status") not in {"empty", "truncated"}
        and row.get("format_status") not in {"missing", "malformed"}
    )


def _strict_format_score(row: JsonDict) -> float:
    return _score(row) if row.get("format_status") == "ok" else 0.0


def _semantic_score(row: JsonDict) -> float:
    """Final decision only: a human may accept an answer whose format failed."""
    return float(row["final_correctness"] == "correct")


def _item_means(
    rows: Sequence[JsonDict],
    states: Sequence[str],
    score: Callable[[JsonDict], float] = _score,
) -> dict[ItemKey, float]:
    scores: dict[ItemKey, list[float]] = defaultdict(list)
    for row in rows:
        if row["state"] in states:
            scores[_key(row)].append(score(row) if row["state"] == "completed" else 0.0)
    return {key: 100 * mean(values) for key, values in scores.items()}


def _one(values: dict[ItemKey, float]) -> JsonDict:
    return _columns(list(values), [list(values.values())])[0]


def _accuracy(tables: dict[str, list[JsonDict]], condition: JsonDict, rows: list[JsonDict]) -> None:
    done = [row for row in rows if row["state"] == "completed"]
    by_state = Counter(row["state"] for row in rows)
    tables["coverage"].append(
        {
            **condition,
            "n": len(rows),
            "coverage": len(done) / len(rows) if rows else None,
            **{state: by_state[state] for state in STATES},
            "ungraded": sum(row["final_correctness"] is None for row in done),
            "unresolved": sum(row["final_correctness"] == "unresolved" for row in done),
            "reviewed": sum(row["review_state"] == "current" for row in done),
            "stale_reviews": sum(row["review_state"] == "stale" for row in done),
        }
    )
    for scenario, states, score in (
        ("completed", ("completed",), _score),
        ("strict_format", ("completed",), _strict_format_score),
        ("reviewed_semantic", ("completed",), _semantic_score),
        ("timeout_as_zero", ("completed", "timeout"), _score),
        ("terminal_failures_as_zero", STATES[:-1], _score),
    ):
        tables["accuracy"].append(
            {
                **condition,
                "scope": "overall",
                "level": None,
                "scenario": scenario,
                "sample": "available",
                "n_trials": sum(by_state[state] for state in states),
                **_one(_item_means(rows, states, score)),
            }
        )

    for field in ("category", "difficulty", "origin_language", "source_kind"):
        levels = sorted({row[field] for row in rows})
        for level in levels:
            subset = [row for row in done if row[field] == level]
            tables["accuracy"].append(
                {
                    **condition,
                    "scope": field,
                    "level": level,
                    "scenario": "completed",
                    "sample": "available",
                    "n_trials": len(subset),
                    "missing_trials": sum(row[field] == level for row in rows) - len(subset),
                    **_one(_item_means(subset, ("completed",))),
                }
            )

    for field in STATUS_FIELDS:
        counts = Counter(row[field] or "missing" for row in done)
        for status, count in sorted(counts.items()):
            tables["status_counts"].append(
                {
                    **condition,
                    "field": field,
                    "status": status,
                    "count": count,
                    "n": len(done),
                }
            )


def _matched(
    tables: dict[str, list[JsonDict]],
    model: str,
    languages: Sequence[str],
    scores: dict[str, dict[ItemKey, float]],
    planned: set[ItemKey],
    rows_by_language: dict[str, list[JsonDict]],
) -> None:
    keys = sorted(set.intersection(*(set(scores[lang]) for lang in languages)))
    dropped = planned.difference(keys)
    for key in sorted(dropped):
        dropped_category, group, item = key
        tables["dropped_items"].append(
            {
                "model": model,
                "item_id": item,
                "category": dropped_category,
                "item_group": group,
                "missing_languages": [lang for lang in languages if key not in scores[lang]],
            }
        )
    pairs = [(a, b) for a, b in PAIRS if a in languages and b in languages]
    selected = set(keys)
    for category in (None, *sorted({key[0] for key in planned})):
        subset = [key for key in keys if category is None or key[0] == category]
        columns = [[scores[lang][key] for key in subset] for lang in languages]
        stats = _columns(subset, columns, spread=True)
        for language, stat in zip(languages, stats[:-1], strict=True):
            trials = rows_by_language[language]
            n_trials = sum(
                row["state"] == "completed"
                and _key(row) in selected
                and (category is None or row["category"] == category)
                for row in trials
            )
            tables["accuracy"].append(
                {
                    "model": model,
                    "language": language,
                    "scope": "overall" if category is None else "category",
                    "level": category,
                    "scenario": "completed",
                    "sample": "matched",
                    "n_trials": n_trials,
                    **stat,
                }
            )
        if category is None:
            actual = {lang: stat["estimate"] for lang, stat in zip(languages, stats, strict=False)}
            tables["max_min"].append({"model": model, "accuracy_pct": actual, **stats[-1]})

        comparisons = []
        for left, right in pairs:
            delta = [scores[left][key] - scores[right][key] for key in subset]
            stat = _columns(subset, [delta])[0]
            comparison = {
                "model": model,
                "left": left,
                "right": right,
                "category": category,
                "label": "primary" if category is None else "exploratory",
                **stat,
            }
            if category is None:
                p, method, draws = permutation(subset, delta)
                comparison.update(p=p, permutation_method=method, permutation_draws=draws)
            comparisons.append(comparison)
        if category is None:
            for row, adjusted in zip(comparisons, holm([r["p"] for r in comparisons]), strict=True):
                row["holm_p"] = adjusted
        tables["language_gaps"].extend(comparisons)


def _between_models(
    tables: dict[str, list[JsonDict]],
    models: dict[str, JsonDict],
    scores: dict[str, dict[str, dict[ItemKey, float]]],
    languages: Sequence[str],
    planned: dict[str, set[ItemKey]],
) -> None:
    for earlier, later in combinations(models, 2):
        family = models[earlier].get("family")
        if not family or family != models[later].get("family"):
            continue
        first, second = earlier, later
        sizes = (models[first].get("total_parameters"), models[second].get("total_parameters"))
        if sizes[0] is not None and sizes[1] is not None and sizes[0] > sizes[1]:
            first, second = second, first
        keys = sorted(
            set.intersection(
                *(set(scores[model][lang]) for model in (first, second) for lang in languages)
            )
        )
        for left, right in PAIRS:
            if left not in languages or right not in languages:
                continue
            gap = {
                model: [scores[model][left][key] - scores[model][right][key] for key in keys]
                for model in (first, second)
            }
            delta = [b - a for a, b in zip(gap[first], gap[second], strict=True)]
            base, comparison, change = _columns(keys, [gap[first], gap[second], delta])
            tables["e2"].append(
                {
                    "family": family,
                    "baseline_model": first,
                    "comparison_model": second,
                    "baseline_parameters": models[first].get("total_parameters"),
                    "comparison_parameters": models[second].get("total_parameters"),
                    "left": left,
                    "right": right,
                    **change,
                    "baseline_gap_pp": base["estimate"],
                    "baseline_ci_low": base["ci_low"],
                    "baseline_ci_high": base["ci_high"],
                    "comparison_gap_pp": comparison["estimate"],
                    "comparison_ci_low": comparison["ci_low"],
                    "comparison_ci_high": comparison["ci_high"],
                    "dropped_items": sorted(
                        key[2] for key in (planned[first] | planned[second]) - set(keys)
                    ),
                }
            )


def _observed(rows: Sequence[JsonDict], metric: str) -> dict[tuple[ItemKey, int], float]:
    return {
        (_key(row), row["repeat"]): float(row[metric])
        for row in rows
        if row["state"] == "completed" and row[metric] is not None and isfinite(row[metric])
    }


def _metric_summary(observed: dict[tuple[ItemKey, int], float]) -> JsonDict:
    """Summarize observed trials, resampling whole groups for the raw trial statistics."""
    ordered = sorted(observed, key=observed.__getitem__)
    values = np.asarray([observed[key] for key in ordered])
    strata = _strata([item for item, _ in ordered])
    n_groups = len({item[1] for item, _ in ordered})
    result: JsonDict = {
        "n": len(values),
        "n_groups": n_groups,
        "mean": float(values.mean()) if ordered else None,
        "median": float(np.median(values)) if ordered else None,
        "mean_ci_low": None,
        "mean_ci_high": None,
        "median_ci_low": None,
        "median_ci_high": None,
        "distribution": None,
        "warning": _interval_warning(strata, n_groups),
    }
    if not ordered:
        return result

    q1, med, q3 = np.percentile(values, [25, 50, 75])
    iqr = q3 - q1
    inside = values[(values >= q1 - 1.5 * iqr) & (values <= q3 + 1.5 * iqr)]
    lo, hi = min(float(inside[0]), float(q1)), max(float(inside[-1]), float(q3))
    result["distribution"] = {
        "q1": float(q1),
        "med": float(med),
        "q3": float(q3),
        "whislo": lo,
        "whishi": hi,
        "fliers": values[(values < lo) | (values > hi)].tolist(),
    }
    if result["warning"]:
        return result

    rng = np.random.default_rng(SEED)
    # Columns represent ordered observed trials. Every trial of a sampled group
    # gets the same multiplicity, including when group sizes differ.
    group_sizes = [len(groups) for groups in strata.values()]
    group_index = np.empty(len(values), dtype=np.intp)
    cursor = 0
    for groups in strata.values():
        for indices in groups.values():
            group_index[indices] = cursor
            cursor += 1
    samples = np.empty((BOOTSTRAPS, 2))
    batch_size = min(500, max(1, 250_000 // len(values)))
    for start in range(0, BOOTSTRAPS, batch_size):
        batch = samples[start : start + batch_size]
        counts = np.column_stack(
            [
                rng.multinomial(size, np.full(size, 1 / size), size=len(batch))
                for size in group_sizes
            ]
        )
        weights = counts[:, group_index]
        cumulative = weights.cumsum(axis=1)
        total = cumulative[:, -1]
        batch[:, 0] = (weights * values).sum(axis=1) / total
        lower = np.argmax(cumulative > ((total - 1) // 2)[:, None], axis=1)
        upper = np.argmax(cumulative > (total // 2)[:, None], axis=1)
        batch[:, 1] = (values[lower] + values[upper]) / 2
    limits = np.percentile(samples, [2.5, 97.5], axis=0)
    for i, metric in enumerate(("mean", "median")):
        result[f"{metric}_ci_low"] = float(limits[0, i])
        result[f"{metric}_ci_high"] = float(limits[1, i])
    return result


def _performance(
    tables: dict[str, list[JsonDict]],
    condition: JsonDict,
    rows: list[JsonDict],
    english: list[JsonDict],
    concurrency: int,
    repeats: int,
) -> None:
    done = [row for row in rows if row["state"] == "completed"]
    answers: dict[ItemKey, list[str]] = defaultdict(list)
    for row in done:
        if row["parsed_answer"] is not None and row["format_status"] not in {
            "missing",
            "malformed",
        }:
            # The scorer already canonicalizes numeric values and option labels.
            # Preserve signs and separators (e.g. -1 versus 1 and 1/2 versus 12).
            answer = " ".join(normalize("NFKC", row["parsed_answer"]).casefold().split())
            if answer:
                answers[_key(row)].append(answer)
    modal = {}
    agreement = {}
    for key, parsed in answers.items():
        most_common = Counter(parsed).most_common(1)[0][1]
        if len(parsed) >= 2:
            modal[key] = 100 * most_common / len(parsed)
        if repeats >= 2 and len(parsed) == repeats:
            agreement[key] = 100.0 * (most_common == repeats)
    for metric, values in (("modal_share_pct", modal), ("all_repeats_agreement_pct", agreement)):
        tables["consistency"].append(
            {
                **condition,
                "metric": metric,
                "planned_items": len({_key(row) for row in rows}),
                "missing_items": len({_key(row) for row in rows} - values.keys()),
                "missing_parsed_trials": len(rows) - sum(map(len, answers.values())),
                **_one(values),
            }
        )

    for metric in METRICS:
        observed_here = _observed(done, metric)
        baseline = _observed(english, metric)
        tables["metrics"].append(
            {
                **condition,
                "metric": metric,
                "concurrency": concurrency,
                "missing": len(done) - len(observed_here),
                "n_completed": len(done),
                **_metric_summary(observed_here),
            }
        )
        if condition["language"] == "en":
            continue
        differences: dict[ItemKey, list[float]] = defaultdict(list)
        ratios: dict[ItemKey, list[float]] = defaultdict(list)
        for pair in sorted(observed_here.keys() & baseline.keys()):
            item, _ = pair
            differences[item].append(observed_here[pair] - baseline[pair])
            if baseline[pair] != 0:
                ratios[item].append(observed_here[pair] / baseline[pair])
        for measure, effects in (("difference", differences), ("ratio", ratios)):
            tables["metric_pairs"].append(
                {
                    **condition,
                    "metric": metric,
                    "concurrency": concurrency,
                    "baseline": "en",
                    "measure": measure,
                    "n_pairs": sum(map(len, effects.values())),
                    "missing_pairs": len(rows) - sum(map(len, effects.values())),
                    **_one({key: mean(values) for key, values in effects.items()}),
                }
            )


def compute_tables(
    rows: Sequence[JsonDict],
    models: dict[str, JsonDict],
    languages: Sequence[str],
    repeats: int,
) -> dict[str, list[JsonDict]]:
    tables: dict[str, list[JsonDict]] = {
        name: []
        for name in (
            "accuracy",
            "coverage",
            "dropped_items",
            "language_gaps",
            "max_min",
            "e2",
            "consistency",
            "metrics",
            "metric_pairs",
            "status_counts",
        )
    }
    by_condition: dict[tuple[str, str], list[JsonDict]] = defaultdict(list)
    for row in rows:
        by_condition[row["model"], row["language"]].append(row)
    scores = {}
    planned = {}
    for model, metadata in models.items():
        by_language = {lang: by_condition[model, lang] for lang in languages}
        scores[model] = {
            lang: _item_means(subset, ("completed",)) for lang, subset in by_language.items()
        }
        planned[model] = {_key(row) for subset in by_language.values() for row in subset}
        for lang, subset in by_language.items():
            condition = {"model": model, "language": lang}
            _accuracy(tables, condition, subset)
            _performance(
                tables,
                condition,
                subset,
                by_language.get("en", []),
                metadata["concurrency"],
                repeats,
            )
        _matched(tables, model, languages, scores[model], planned[model], by_language)
    _between_models(tables, models, scores, languages, planned)
    for data in tables.values():
        for row in data:
            row.setdefault("label", "exploratory")
    return tables
