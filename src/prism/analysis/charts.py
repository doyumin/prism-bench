"""Headless, presentation-sized figures for the analysis report."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from prism.analysis.statistics import STATUS_FIELDS
from prism.types import JsonDict

COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#444444")
LANGUAGES = {"ko": "한국어", "en": "English", "ja": "日本語"}
CATEGORIES = {
    "math": "수학",
    "logic": "논리",
    "linguistic": "언어",
    "spatial": "공간",
    "commonsense": "상식",
}
STATUS_TITLES = ("형식", "응답 언어", "생성 상태")


def _fonts() -> list[str]:
    mac_fonts = Path("/System/Library/Fonts")
    for path in [mac_fonts / "AppleSDGothicNeo.ttc", *mac_fonts.glob("*W3.ttc")]:
        if path.is_file():
            font_manager.fontManager.addfont(str(path))
    installed = font_manager.get_font_names()
    candidates = [
        "Apple SD Gothic Neo",
        "Hiragino Sans",
        "Hiragino Kaku Gothic ProN",
        "Noto Sans CJK KR",
        "Noto Sans CJK JP",
        "NanumGothic",
        "Malgun Gothic",
        "Yu Gothic",
        "Arial Unicode MS",
    ]
    return [name for name in candidates if name in installed] + ["DejaVu Sans"]


def _figure(title: str, summary: JsonDict) -> Figure:
    flags = "  ·  ".join(summary["flags"])
    fig = Figure(figsize=(12.8, 7.2), dpi=200, layout="constrained")
    FigureCanvasAgg(fig)
    prefix = f"{flags}   |   " if flags else ""
    subtitle = f"{prefix}{summary['stage']}  ·  계획 시행 n={summary['n_trials']}"
    fig.suptitle(f"{title}\n{subtitle}", fontsize=19, color="#183047")
    if flags:
        fig.text(
            0.5,
            0.5,
            flags,
            ha="center",
            va="center",
            fontsize=46,
            rotation=15,
            color="#9A340B",
            alpha=0.27,
            weight="bold",
            zorder=100,
        )
    return fig


def _language(code: str) -> str:
    return LANGUAGES.get(code, code)


def _accuracy_axis(ax: Axes) -> None:
    ax.set_ylim(0, 116)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("정확도 (%)")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)


def _point_ci(ax: Axes, x: float, row: JsonDict, color: str, *, point: bool = True) -> None:
    if row["estimate"] is None:
        return
    if row["ci_low"] is not None:
        ax.vlines(x, row["ci_low"], row["ci_high"], color=color, linewidth=1.8)
        ax.hlines([row["ci_low"], row["ci_high"]], x - 0.035, x + 0.035, color=color)
    if point:
        ax.scatter(x, row["estimate"], color=color, zorder=3)


def _accuracy(summary: JsonDict) -> Figure:
    fig = _figure("언어별 정확도 · 공통 문항", summary)
    ax = fig.subplots()
    languages = summary["languages"]
    models = list(summary["models"])
    data = {
        (r["model"], r["language"]): r
        for r in summary["tables"]["accuracy"]
        if r["sample"] == "matched" and r["scope"] == "overall"
    }
    width = 0.76 / len(languages)
    for i, lang in enumerate(languages):
        color = COLORS[i % len(COLORS)]
        for j, model in enumerate(models):
            row = data[model, lang]
            x = j + width * (i - (len(languages) - 1) / 2)
            if row["estimate"] is not None:
                ax.bar(x, row["estimate"], width * 0.92, color=color)
                _point_ci(ax, x, row, "#18252F", point=False)
            ax.text(
                x,
                (row["ci_high"] or row["estimate"] or 0) + 2,
                f"n={row['n']}",
                ha="center",
                fontsize=9,
            )
    ax.set_xticks(range(len(models)), models, rotation=15, ha="right")
    ax.set_xlim(-0.5, len(models) - 0.5)
    _accuracy_axis(ax)
    handles = [
        Patch(facecolor=COLORS[i % len(COLORS)], label=_language(lang))
        for i, lang in enumerate(languages)
    ]
    ax.legend(handles=handles, loc="upper center", ncols=len(languages))
    return fig


def _heatmap(summary: JsonDict, model: str, scope: str) -> Figure:
    is_category = scope == "category"
    title = "범주별 정확도 · 공통 문항" if is_category else "원문 언어 × 제시 언어 정확도"
    fig = _figure(f"{title} · {model}", summary)
    ax = fig.subplots()
    languages = summary["languages"]
    sample = "matched" if is_category else "available"
    data = {
        (r["level"], r["language"]): r
        for r in summary["tables"]["accuracy"]
        if r["model"] == model and r["scope"] == scope and r["sample"] == sample
    }
    levels = sorted({level for level, _ in data})
    values = np.full((len(levels), len(languages)), np.nan)
    if not levels:
        ax.text(0.5, 0.5, "표본 없음 (n=0)", ha="center", transform=ax.transAxes)
        ax.set_axis_off()
        return fig
    for i, level in enumerate(levels):
        for j, lang in enumerate(languages):
            row = data.get((level, lang), {"estimate": None, "n": 0})
            value = row["estimate"]
            if value is not None:
                values[i, j] = value
            label = f"{value:.1f}%" if value is not None else "—"
            ax.text(
                j,
                i,
                f"{label}\nn={row['n']}",
                ha="center",
                va="center",
                color="white" if value is not None and value < 45 else "#142839",
            )
    plotted = ax.imshow(values, cmap="cividis", vmin=0, vmax=100, aspect="auto")
    fig.colorbar(plotted, ax=ax, label="정확도 (%)")
    ax.set_xticks(range(len(languages)), [_language(lang) for lang in languages])
    labels = [CATEGORIES.get(level, level) if is_category else _language(level) for level in levels]
    ax.set_yticks(range(len(levels)), labels)
    ax.set_xlabel("제시 언어")
    return fig


def _gaps(summary: JsonDict) -> Figure:
    fig = _figure("언어별 정확도의 최대–최소 격차", summary)
    ax = fig.subplots()
    data = summary["tables"]["max_min"]
    for i, row in enumerate(data):
        _point_ci(ax, i, row, COLORS[0])
        y = row["ci_high"] or row["estimate"] or 0
        ax.annotate(f"n={row['n']}", (i, y), xytext=(0, 9), textcoords="offset points", ha="center")
    ax.set_xticks(range(len(data)), [r["model"] for r in data], rotation=15, ha="right")
    ax.set_ylim(-5, 111)
    ax.set_ylabel("격차 (%p)")
    ax.grid(axis="y", alpha=0.25)
    return fig


def _e2(summary: JsonDict) -> Figure:
    fig = _figure("E2 · 동일 계열 모델의 언어 격차 · 공통 문항", summary)
    axes = fig.subplots(1, 3, sharey=True)
    models = list(summary["models"])
    sized = summary["gap_axis"] == "total_parameters"
    data = summary["tables"]["e2"]
    families = sorted({row["family"] for row in data})
    pairs = (("ko", "en"), ("ja", "en"), ("ko", "ja"))
    for ax, (left, right) in zip(axes, pairs, strict=True):
        subset = [row for row in data if row["left"] == left and row["right"] == right]
        ax.axhline(0, color="#8796A7", linewidth=1)
        for row in subset:
            if not row["n"]:
                continue
            family = row["family"]
            color = COLORS[families.index(family) % len(COLORS)]
            xs = [
                row[f"{key}_parameters"] / 1e9 if sized else models.index(row[f"{key}_model"])
                for key in ("baseline", "comparison")
            ]
            ys = [row["baseline_gap_pp"], row["comparison_gap_pp"]]
            ax.plot(xs, ys, color=color, alpha=0.8)
            for x, y, key in zip(xs, ys, ("baseline", "comparison"), strict=True):
                _point_ci(
                    ax,
                    x,
                    {
                        "estimate": y,
                        "ci_low": row[f"{key}_ci_low"],
                        "ci_high": row[f"{key}_ci_high"],
                    },
                    color,
                )
            ax.annotate(
                f"{family} · n={row['n']}",
                (sum(xs) / 2, sum(ys) / 2),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
        if not any(r["n"] for r in subset):
            ax.text(0.5, 0.58, "표본 없음 (n=0)", ha="center", transform=ax.transAxes)
        if sized:
            ax.set_xlabel("전체 매개변수 (십억)")
        else:
            ax.set_xticks(range(len(models)), models, rotation=25, ha="right")
        ax.set_title(f"{_language(left)} − {_language(right)}")
    lo, hi = axes[0].get_ylim()
    axes[0].set_ylim(min(-5, lo), max(5, hi))
    axes[0].set_ylabel("언어 격차 (%p)")
    return fig


def _distributions(summary: JsonDict, model: str) -> Figure:
    concurrency = summary["models"][model]["concurrency"]
    fig = _figure(f"토큰과 지연 시간 · {model} · 동시 요청 {concurrency}", summary)
    axes = fig.subplots(1, 3)
    languages = summary["languages"]
    metrics = (
        ("output_tokens", "출력 토큰"),
        ("reasoning_tokens", "추론 토큰"),
        ("latency_s", "지연 시간 (초)"),
    )
    data = {
        (row["language"], row["metric"]): row
        for row in summary["tables"]["metrics"]
        if row["model"] == model
    }
    for ax, (metric, label) in zip(axes, metrics, strict=True):
        names = []
        for i, lang in enumerate(languages):
            row = data[lang, metric]
            names.append(f"{_language(lang)}\nn={row['n']}")
            if row["distribution"] is not None:
                box = ax.bxp(
                    [row["distribution"]],
                    positions=[i],
                    widths=0.54,
                    patch_artist=True,
                    manage_ticks=False,
                    medianprops={"color": "#151515"},
                )
                box["boxes"][0].set_facecolor(COLORS[i % len(COLORS)])
        ax.set_xticks(range(len(languages)), names)
        ax.set_xlim(-0.5, len(languages) - 0.5)
        ax.set_title(label)
        if not any(data[lang, metric]["n"] for lang in languages):
            ax.text(0.5, 0.54, "관측값 없음", ha="center", transform=ax.transAxes)
            ax.set_yticks([])
        elif metric.endswith("_tokens"):
            lo, hi = ax.get_ylim()
            if hi - lo < 2:
                midpoint = (lo + hi) / 2
                ax.set_ylim(max(0, midpoint - 1), midpoint + 1)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y", alpha=0.25)
    return fig


def _compliance(summary: JsonDict, model: str) -> Figure:
    fig = _figure(f"형식 · 언어 · 생성 상태 분포 · {model}", summary)
    axes = fig.subplots(1, 3, sharey=True)
    languages = summary["languages"]
    for ax, field, title in zip(axes, STATUS_FIELDS, STATUS_TITLES, strict=True):
        rows = [
            r
            for r in summary["tables"]["status_counts"]
            if r["model"] == model and r["field"] == field
        ]
        totals = {r["language"]: r["n"] for r in rows}
        bottom = np.zeros(len(languages))
        for i, status in enumerate(sorted({r["status"] for r in rows})):
            counts = {r["language"]: r["count"] for r in rows if r["status"] == status}
            heights = np.array(
                [100 * counts.get(lang, 0) / totals.get(lang, 1) for lang in languages]
            )
            ax.bar(
                range(len(languages)),
                heights,
                bottom=bottom,
                color=COLORS[i % len(COLORS)],
                label=status,
            )
            bottom += heights
        ax.set_title(title)
        ax.set_xticks(
            range(len(languages)),
            [f"{_language(lang)}\nn={totals.get(lang, 0)}" for lang in languages],
        )
        ax.set_ylim(0, 127)
        ax.set_yticks(range(0, 101, 20))
        if rows:
            ax.legend(loc="upper center", ncols=2, fontsize=7.5)
    axes[0].set_ylabel("완료 시행 중 비율 (%)")
    return fig


def write_charts(summary: JsonDict, out: Path) -> list[str]:
    names = []

    def save(fig: Figure, name: str) -> None:
        fig.savefig(out / f"{name}.png", dpi=200, facecolor="white")
        fig.savefig(out / f"{name}.svg", facecolor="white")
        fig.clear()
        names.append(name)

    with mpl.rc_context(
        {
            "font.family": _fonts(),
            "font.size": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "path",
            "axes.unicode_minus": False,
            "text.parse_math": False,
        }
    ):
        save(_accuracy(summary), "accuracy")
        save(_gaps(summary), "gap")
        save(_e2(summary), "e2")
        for i, model in enumerate(summary["models"], start=1):
            save(_heatmap(summary, model, "category"), f"category-{i}")
            save(_heatmap(summary, model, "origin_language"), f"origin-{i}")
            save(_distributions(summary, model), f"distributions-{i}")
            save(_compliance(summary, model), f"compliance-{i}")
    return names
