"""Two summary figures for the presentation, from results/ only.

Usage: scripts/presentation_figures.py
"""

import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt

R = Path(__file__).resolve().parents[1] / "results"
LANGS = ("ko", "en", "ja")
NAMES = {"ko": "한국어", "en": "영어", "ja": "일본어"}
COLORS = {"ko": "#0072B2", "en": "#D55E00", "ja": "#009E73"}
plt.rcParams.update(
    {
        "font.family": "Apple SD Gothic Neo",
        "font.size": 13,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def bars(ax, groups, values, title):
    width = 0.26
    for j, lang in enumerate(LANGS):
        xs = [i + (j - 1) * width for i in range(len(groups))]
        ys = [values[g][lang] for g in groups]
        ax.bar(xs, ys, width * 0.92, color=COLORS[lang], label=NAMES[lang])
        for x, y in zip(xs, ys, strict=True):
            ax.text(x, y + 1.2, f"{y:.0f}", ha="center", fontsize=11)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylim(0, 105)
    ax.set_ylabel("정답률 (%)")
    ax.set_title(title, loc="left", fontsize=14)
    ax.grid(axis="y", color="#e6e6e6")
    ax.set_axisbelow(True)


def main_figure():
    acc = {}
    for r in csv.DictReader(open(R / "main/accuracy.csv")):
        if r["scope"] == "overall" and r["sample"] == "available":
            acc[(r["model"], r["language"], r["scenario"])] = float(r["estimate"])
    models = {"Gemma 4 E2B": "google/gemma-4-e2b", "Gemma 4 E4B": "google/gemma-4-e4b"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, (scenario, title) in zip(
        axes,
        (
            ("completed", "기본 점수 (형식을 어기면 0점)"),
            ("reviewed_semantic", "사람 확인 반영 (내용만 봄)"),
        ),
        strict=True,
    ):
        bars(
            ax,
            list(models),
            {k: {lang: acc[(v, lang, scenario)] for lang in LANGS} for k, v in models.items()},
            title,
        )
    axes[0].legend(frameon=False, ncols=3, loc="upper left", bbox_to_anchor=(0, 1.0))
    fig.suptitle(
        "주 실험: 같은 문제 50개를 세 언어로 3번씩", x=0.06, ha="left", fontsize=16, weight="bold"
    )
    fig.tight_layout()
    fig.savefig(R / "figures/main.png", dpi=200)


def supplement_figure():
    names = {
        "qwen3-8b": "Qwen3\n(다국어)",
        "exaone-deep-7.8b": "EXAONE\n(한국어)",
        "qwen3-swallow-8b-rl-v0.2": "Swallow\n(일본어)",
        "olmo-3-7b-think": "Olmo\n(영어)",
    }
    values = {v: {} for v in names.values()}
    for line in open(R / "last-line-scores.txt", encoding="utf-8"):
        if m := re.match(r"\s+(\S+)\s+(ko|en|ja)\s+correct\s+(\d+)/(\d+)", line):
            if m.group(1) in names:
                values[names[m.group(1)]][m.group(2)] = 100 * int(m.group(3)) / int(m.group(4))
    fig, ax = plt.subplots(figsize=(12, 5))
    bars(
        ax,
        list(values),
        values,
        "부 실험: 언어 특화 모델 4개, 50문항 × 세 언어 × 1번 (마지막 줄 규칙, 참고용)",
    )
    ax.legend(frameon=False, ncols=3, loc="upper right", bbox_to_anchor=(1, 1.13))
    fig.tight_layout()
    fig.savefig(R / "figures/supplement.png", dpi=200)


main_figure()
supplement_figure()
