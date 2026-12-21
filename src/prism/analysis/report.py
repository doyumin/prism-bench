"""Write portable CSV, JSON, and a self-contained Korean HTML report."""

from __future__ import annotations

import base64
import csv
import json
import re
from collections.abc import Sequence
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

from prism.analysis.charts import write_charts
from prism.export import csv_cell
from prism.types import JsonDict

TABLE_TITLES = {
    "accuracy": "정확도와 민감도 분석",
    "coverage": "완료율 및 누락·검토 건수",
    "dropped_items": "언어 비교의 공통 표본에서 제외한 문항",
    "language_gaps": "E1 · 언어별 정확도 차이",
    "max_min": "언어 간 최대–최소 정확도 차이",
    "e2": "E2 · 모델 간 언어 격차 차이",
    "consistency": "반복 응답 일관성",
    "metrics": "토큰 수, 지연 시간 및 생성 속도",
    "metric_pairs": "영어 대비 토큰 수, 지연 시간 및 생성 속도",
    "status_counts": "형식·언어·생성 상태별 빈도",
}
WARNINGS = {
    "cross_category_group": "범주에 걸친 문항군 때문에 신뢰구간이 비어 있습니다.",
    "fewer_than_two_groups_in_category": "문항군이 하나인 범주의 추정치에는 구간이 없습니다.",
    "no_observations": "관측이 없는 조건의 값은 비어 있습니다.",
    "incomplete_run": "미완료 실행에서는 진행에 따라 수치가 달라질 수 있습니다.",
    "no_documented_within_family_model_pair": "같은 계열의 모델 쌍이 없어 E2 수치가 비어 있습니다.",
    "active_grades_rescored_since_manifest": "실행 이후 재채점된 버전의 결과를 사용했습니다.",
    "mixed_concurrency": "동시 요청 설정이 모델별로 다릅니다.",
}
EMPTY_COLUMNS = {
    "dropped_items": ("model", "item_id", "category", "item_group", "missing_languages", "label"),
    "status_counts": ("model", "language", "field", "status", "count", "n", "label"),
    "e2": (
        "family",
        "baseline_model",
        "comparison_model",
        "baseline_parameters",
        "comparison_parameters",
        "left",
        "right",
        "n",
        "n_groups",
        "n_categories",
        "estimate",
        "ci_low",
        "ci_high",
        "baseline_gap_pp",
        "baseline_ci_low",
        "baseline_ci_high",
        "comparison_gap_pp",
        "comparison_ci_low",
        "comparison_ci_high",
        "dropped_items",
        "warning",
        "label",
    ),
}
CHART_FILE = re.compile(
    r"(?:accuracy|gap|e2|(?:category|origin|distributions|compliance)-\d+)\.(?:png|svg)"
)

METHODS = """
<dl>
<dt>정확도와 분모</dt>
<dd>완료된 시행 중 최종 판정이 정답인 경우 1점을 줍니다. 미판정, 빈 응답, 잘린 응답은
0점입니다. 채점 버전 1은 누락되거나 해석할 수 없는 형식도 0점으로 처리합니다.
strict_format은 기본 정확도와 같은 분모를 사용하며 형식 상태가 ok인 정답에만 1점을
줍니다. 문항마다 반복 점수의 평균을 구하고, 범주 안에서 문항에 같은
가중치를, 전체 집계에서 범주에 같은 가중치를 줍니다. 정확도를 100배 하여 %로 표시합니다.
available은 해당 언어의 관측 문항을, matched는 모델 내 모든 요청 언어에서 한 번 이상
완료된 공통 문항을 뜻합니다. n은 문항 수, n_groups는 문항군 수, n_trials는 시행 수입니다.</dd>
<dt>완료율과 민감도</dt>
<dd>완료율은 완료 시행 수를 계획 시행 수로 나눈 값입니다. 기본 정확도는 기술 실패,
시간 초과, 컨텍스트 오류를 제외합니다. 시간 초과만 0점으로 넣은 정확도와 세 종류의
실패를 모두 0점으로 넣은 정확도를 함께 표시합니다. 대기 중인 시행은 민감도 분석에서도
제외합니다. 검토 수는 현재 채점에 적용되는 검토를 셉니다.</dd>
<dt>신뢰구간</dt>
<dd>각 범주 안에서 관측된 수만큼 문항군을 복원 추출합니다. 뽑힌 문항군의 문항 및
짝지은 조건을 함께 가져와 통계량을 다시 계산합니다. 10,000개 통계량의 2.5번째와
97.5번째 백분위수가 95% 구간입니다. 단일 문항군 범주가 포함되면 구간을 비웁니다.</dd>
<dt>E1 · 언어 격차</dt>
<dd>왼쪽 언어 정확도에서 오른쪽 언어 정확도를 빼서 %p로 표시합니다.
문항군 내 차이의 평균에 문항군의 범주 내 문항 비중과 범주의 동일 가중치를 곱합니다.
각 문항군 값의 부호를 뒤집어 얻은 격차의 절댓값을 관측값의 절댓값과 비교합니다.
문항군 15개 이하는 가능한 모든 부호 조합 중 관측값 이상인 비율이 p값이고,
그보다 큰 표본은 (관측값 이상 횟수 + 1) ÷ (20,000 + 1)을 사용합니다.
Holm 보정은 p값을 작은 순서로 정렬해 각각 3, 2, 1을 곱한 후, 앞선 보정값의
최댓값을 유지하며 1을 상한으로 둡니다. 전체 언어 쌍만 사전에 정한 주 분석(primary)입니다.
나머지는 탐색 분석(exploratory)입니다.</dd>
<dt>최대–최소 격차 및 E2</dt>
<dd>가장 높은 언어 정확도에서 가장 낮은 언어 정확도를 뺍니다.
표본이 작으면 관측 오차의 영향으로 격차가 커 보일 수 있습니다.
E2는 같은 계열 두 모델 모두에서 모든 요청 언어가 완료된 공통 문항을 사용합니다.
비교 모델의 언어 격차에서 기준 모델의 언어 격차를 뺍니다. 선언된 크기 두 개가 있으면
작은 쪽을 기준으로 두며, 나머지 경우에는 실행의 모델 순서를 따릅니다.
크기 축은 모든 모델의 전체 매개변수 수가 선언되었을 때 표시합니다.</dd>
<dt>난이도·원문 언어·출처</dt>
<dd>조건에 해당하는 문항만 골라 같은 정확도 공식을 적용합니다.
원문 언어 × 제시 언어 표에서 두 언어가 같은 칸은 원문 조건입니다.</dd>
<dt>반복 응답 일관성</dt>
<dd>정규화된 답변이 두 개 이상 있는 문항에서 최빈 답변 횟수를 관측 답변 수로 나눕니다.
전체 일치율은 예정된 반복이 두 번 이상이고 모두 파싱된 문항 중 답변이 전부 같은
문항의 비율입니다. 두 지표는 범주별 평균을 같은 비중으로 집계합니다.</dd>
<dt>토큰 수·시간·생성 속도</dt>
<dd>완료 시행에서 값이 관측된 시행의 산술평균과 중앙값입니다. 이 두 구간은 문항군을
다시 뽑은 뒤 관측 시행 단위로 계산합니다. 생성 속도는 출력 토큰 수를
생성 시간(초)으로 나눈 값입니다. 영어 대비 비교는 같은 문항의 같은 반복 번호를
짝지어 차이(제시 언어 − 영어)와 비율(제시 언어 ÷ 영어)을 구합니다. 영어 값이 0인
짝은 비율에서 제외합니다. 짝별 차이와 비율은 문항별 평균을 먼저 구한 뒤 범주를 균등하게
가중합니다. 상자 그림의 중앙선은 중앙값이며, 상자와 수염은 각각 사분위 범위와 그
범위의 1.5배 안에 있는 관측 범위를 뜻합니다. 토큰 수의 비교 기준은 모델별 토크나이저입니다.</dd>
<dt>상태 분포</dt>
<dd>형식, 언어, 생성 상태별로 완료 시행 수를 셉니다. 막대의 비율은 각 상태 수를
완료 시행 수로 나눈 값입니다. 상태 정보가 없는 시행은 missing으로 집계합니다.</dd>
</dl>
"""


def _columns(rows: Sequence[JsonDict], name: str) -> list[str]:
    return list(dict.fromkeys(key for row in rows for key in row)) or list(
        EMPTY_COLUMNS.get(name, ())
    )


def _cell(value: object) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.6g}"
    return escape(csv_cell(value))


def _html_table(rows: Sequence[JsonDict], name: str) -> str:
    if not rows:
        return "<p>해당 표본 없음 (n=0)</p>"
    columns = _columns(rows, name)
    header = "".join(f"<th scope='col'>{escape(key)}</th>" for key in columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{_cell(row.get(key))}</td>" for key in columns) + "</tr>"
        for row in rows
    )
    return (
        f"<div class='scroll'><table><thead><tr>{header}</tr></thead>"
        f"<tbody>{body}</tbody></table></div>"
    )


def _html(summary: JsonDict, out: Path) -> str:
    flags = escape(" · ".join(summary["flags"]))
    title = f"Prism 분석 보고서{' · ' + flags if flags else ''}"
    run_rows = _html_table(summary["runs"], "runs")
    warnings = "".join(f"<li>{escape(WARNINGS[w])}</li>" for w in summary["warnings"])
    figures = []
    for name in summary["charts"]:
        file = out / f"{name}.svg"
        payload = base64.b64encode(file.read_bytes()).decode("ascii")
        alt = escape(f"{flags} {name}".strip())
        figures.append(
            f'<figure><img alt="{alt}" src="data:image/svg+xml;base64,{payload}"></figure>'
        )
    tables = "".join(
        f"<details><summary>{TABLE_TITLES[name]} ({len(rows)}행) {flags}</summary>"
        f"{_html_table(rows, name)}</details>"
        for name, rows in summary["tables"].items()
    )
    return f"""<!doctype html>
<html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
body {{font: 16px/1.65 -apple-system, system-ui, sans-serif; color: #172b3f;
       max-width: 1160px; padding: 1.4rem; margin: auto; overflow-wrap: anywhere}}
header {{border-bottom: 3px solid #0072b2}} figure {{margin: 1rem 0}}
img {{width: 100%; display: block}} dt {{font-weight: bold; margin-top: .8rem}}
dd {{margin-left: 0}} summary {{cursor: pointer; font-weight: bold}}
details {{padding: .6rem; border-top: 1px solid #d6dfe8}}
.scroll {{overflow: auto}} table {{border-collapse: collapse; font-size: .88rem}}
td, th {{padding: .35rem .55rem; border: 1px solid #d6dfe8}}
th {{background: #edf4fb; text-align: left}} .flags {{color: #a33b12; font-weight: bold}}
</style>
<body><header><h1>{title}</h1>
<p>실험 단계 {escape(summary["stage"])} · 계획 시행 n={summary["n_trials"]}
 · 난수 시드 {summary["seed"]} · 부트스트랩 {summary["bootstrap_resamples"]:,}회
 · 무작위 부호 검정 {summary["monte_carlo_flips"]:,}회</p></header>
<h2>실행 및 표본</h2>{run_rows}
<ul class="flags">{warnings}</ul>
<h2>계산 방법</h2>{METHODS}
<h2>그림</h2>{"".join(figures)}
<h2>결과표</h2>
<p>빈 값(—)은 관측이 없거나 계산할 수 없는 값입니다. 추정치의 단위는 각 계산 설명을 따릅니다.</p>
{tables}
</body></html>
"""


def write_report(summary: JsonDict, out: Path, *, force: bool = False, database: Path) -> None:
    if out.exists() and (not out.is_dir() or (not force and any(out.iterdir()))):
        raise FileExistsError(f"Output directory must be empty unless --force is used: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prism-analysis-", dir=out.parent) as temporary:
        staging = Path(temporary)
        charts = write_charts(summary, staging)
        summary["charts"] = charts
        stamps = {field: summary[field] for field in ("stage", "synthetic", "incomplete", "flags")}
        stamps["run_ids"] = [run["run_id"] for run in summary["runs"]]
        for name, data in summary["tables"].items():
            with (staging / f"{name}.csv").open("w", encoding="utf-8", newline="") as handle:
                columns = [*stamps, "row_type", *_columns(data, name)]
                writer = csv.writer(handle)
                writer.writerow(columns)
                for row in data or [{"n": 0}]:
                    combined = {**stamps, "row_type": "data" if data else "empty", **row}
                    writer.writerow([csv_cell(combined.get(key)) for key in columns])
        (staging / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        (staging / "report.html").write_text(_html(summary, staging), encoding="utf-8")

        out.mkdir(exist_ok=True)
        files = {file.name for file in staging.iterdir()}
        collisions = [out / name for name in files if (out / name).is_dir()]
        if collisions:
            raise FileExistsError(f"Output file is a directory: {collisions[0]}")
        previous = out / "summary.json"
        stale = set()
        if force and previous.is_file() and not previous.is_symlink():
            try:
                old = json.loads(previous.read_text(encoding="utf-8"))
            except ValueError:
                old = {}
            if isinstance(old, dict) and isinstance(old.get("charts"), list):
                stale = {
                    f"{name}.{extension}"
                    for name in old["charts"]
                    if isinstance(name, str)
                    for extension in ("png", "svg")
                    if CHART_FILE.fullmatch(f"{name}.{extension}")
                } - files
        protected = {
            database.resolve().with_name(database.resolve().name + suffix)
            for suffix in ("", "-wal", "-shm", "-journal")
        }
        if any((out / name).resolve() in protected for name in files | stale):
            raise FileExistsError("Analysis output overlaps the source database")
        if not force and any(out.iterdir()):
            raise FileExistsError(f"Output directory is not empty: {out}")
        for file in staging.iterdir():
            file.replace(out / file.name)
        for name in sorted(stale):
            file = out / name
            if file.is_file() or file.is_symlink():
                file.unlink()
