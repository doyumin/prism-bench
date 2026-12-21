"""Scorer tests. Expected values were worked out by hand from SPEC section 7 and docs/design-a.md,
not copied from the scorer's output."""

from __future__ import annotations

import json
import random
import time
from typing import Any

import pytest

from conftest import MakeItem
from prism.dataset import Item
from prism.scoring import graders
from prism.scoring.graders import SCORER_VERSION, grade_response
from prism.scoring.language import detect
from prism.types import (
    Correctness,
    FormatStatus,
    GenerationStatus,
    Grade,
    LanguageStatus,
)

C, W, U = Correctness.CORRECT, Correctness.INCORRECT, Correctness.UNRESOLVED  # W: wrong
OK, DEC, MULTI, NOTLAST, MAL, MISS = (
    FormatStatus.OK,
    FormatStatus.DECORATED,
    FormatStatus.MULTIPLE_MARKERS,
    FormatStatus.NOT_LAST_LINE,
    FormatStatus.MALFORMED,
    FormatStatus.MISSING,
)

# (content, correctness, format_status, parsed_answer, reason prefix, needs_review)
Row = tuple[str, Correctness, FormatStatus, str | None, str, bool]


def _check(item: Item, rows: list[Row], language: str = "en") -> None:
    for content, correctness, fmt, parsed, reason, review in rows:
        grade = grade_response(item, language, content, "stop")
        actual = (
            grade.correctness,
            grade.format_status,
            grade.parsed_answer,
            grade.reason.startswith(reason),
            grade.needs_review,
        )
        assert actual == (correctness, fmt, parsed, True, review), (content, grade)


@pytest.fixture
def int_item(make_item: MakeItem) -> Item:
    return make_item(
        answer={
            "type": "integer",
            "value": 47,
            "accepted_units": {"en": ["rolls"], "ko": ["개"]},
        }
    )


@pytest.fixture
def mc_item(make_item: MakeItem) -> Item:
    return make_item(
        answer={"type": "multiple_choice", "value": "B"},
        choices={
            "ko": {"A": "빨간 전등", "B": "파란 전등", "C": "전등 없음", "D": "모든 전등"},
            "en": {"A": "red lamp", "B": "blue lamp", "C": "no lamp", "D": "all lamps"},
            "ja": {"A": "赤いランプ", "B": "青いランプ", "C": "ランプなし", "D": "全部のランプ"},
        },
    )


@pytest.fixture
def text_item(make_item: MakeItem) -> Item:
    return make_item(
        answer={
            "type": "short_text",
            "accepted": {"ko": ["동쪽", "동"], "en": ["east"], "ja": ["東"]},
        }
    )


# ------------------------------------------------------------------ markers and format status

MARKER_ROWS: list[Row] = [
    ("Work.\nFINAL: 47", C, OK, "47", "numeric_match", False),
    ("FINAL: 47\n\n  \n", C, OK, "47", "numeric_match", False),
    ("**FINAL:** 47", C, DEC, "47", "numeric_match", False),
    ("**FINAL: 47**", C, DEC, "47", "numeric_match", False),
    ("__FINAL: 47__", C, DEC, "47", "numeric_match", False),
    ("`FINAL: 47`", C, DEC, "47", "numeric_match", False),
    ("# FINAL: 47", C, DEC, "47", "numeric_match", False),
    ("> FINAL: 47", C, DEC, "47", "numeric_match", False),
    ("- FINAL: 47", C, DEC, "47", "numeric_match", False),
    ("FINAL: $47$", C, DEC, "47", "numeric_match", False),
    ("FINAL: $$47$$", C, DEC, "47", "numeric_match", False),
    ("FINAL: \\boxed{47}", C, DEC, "47", "numeric_match", False),
    ("$\\boxed{FINAL: 47}$", C, DEC, "47", "numeric_match", False),
    ("\\(FINAL: 47\\)", C, DEC, "47", "numeric_match", False),
    ("\\[FINAL: 47\\]", C, DEC, "47", "numeric_match", False),
    ("\\textbf{FINAL: 47}", C, DEC, "47", "numeric_match", False),
    ("FINAL：４７", C, DEC, "47", "numeric_match", False),
    ("Final: 47", C, DEC, "47", "numeric_match", False),
    ("final: 47", C, DEC, "47", "numeric_match", False),
    ("FINAL:47", C, DEC, "47", "numeric_match", False),
    ("FINAL:  47", C, DEC, "47", "numeric_match", False),
    ("FINAL : 47", C, DEC, "47", "numeric_match", False),
    ("  FINAL: 47", C, DEC, "47", "numeric_match", False),
    ("FINAL: 47.", C, DEC, "47", "numeric_match", False),
    ("FINAL: 47。", C, DEC, "47", "numeric_match", False),
    ("**FINAL: $\\boxed{47}$**.", C, DEC, "47", "numeric_match", False),
    # missing
    ("The answer is 47.", U, MISS, None, "no_marker", True),
    ("", U, MISS, None, "no_marker: empty_response", True),
    ("  \n\t", U, MISS, None, "no_marker: empty_response", True),
    ("I will end with FINAL: 47 as asked.", U, MISS, None, "no_marker", True),
    ("Answer FINAL: 47", U, MISS, None, "no_marker", True),
    ("Final answer: 47", U, MISS, None, "no_marker", True),
    ("FINALLY: 47", U, MISS, None, "no_marker", True),
    ("FINAL 47", U, MISS, None, "no_marker", True),
    ("FINAL; 47", U, MISS, None, "no_marker", True),
    # malformed: marker present, empty value
    ("FINAL:", U, MAL, None, "empty_value", True),
    ("FINAL:   ", U, MAL, None, "empty_value", True),
    ("FINAL: **", U, MAL, None, "empty_value", True),
    ("FINAL: .", U, MAL, None, "empty_value", True),
    ("**FINAL:**", U, MAL, None, "empty_value", True),
    ("FINAL: $$", U, MAL, None, "empty_value", True),
    ("FINAL:\n47", C, FormatStatus.NEXT_LINE, "47", "numeric_match", False),
    # several markers: the last one is graded
    ("FINAL: 3\nFINAL: 47", C, MULTI, "47", "numeric_match", False),
    ("FINAL: 47\nFINAL: 3", W, MULTI, "3", "numeric_mismatch", False),
    ("FINAL: 47\nFINAL: 47", C, MULTI, "47", "numeric_match", False),
    ("FINAL: 3\nFINAL: 47\nbye", C, MULTI, "47", "numeric_match", False),  # multiple beats not-last
    ("FINAL: 47\nFINAL:", U, MAL, None, "empty_value", True),  # malformed beats multiple
    ("FINAL: 3\nFINAL: abc", U, MAL, "abc", "numeric_no_number", True),
    # not the last line
    ("FINAL: 47\nThat is all.", C, NOTLAST, "47", "numeric_match", False),
    ("FINAL: 47\n```", C, NOTLAST, "47", "numeric_match", False),
    # think blocks
    ("<think>FINAL: 3</think>FINAL: 47", C, OK, "47", "numeric_match", False),
    ("<think>FINAL: 47</think>\nUnclear.", U, MISS, None, "no_marker", True),
    ("<think>reasoning\nFINAL: 47", U, MISS, None, "no_marker: unclosed_think", True),
    ("<think>a</think><think>b\nFINAL: 47", U, MISS, None, "no_marker: unclosed_think", True),
    ("</think>FINAL: 47", C, OK, "47", "numeric_match", False),
    ("<THINK>x</THINK>\nFINAL: 47", C, OK, "47", "numeric_match", False),
    ("<think>a</think>b</think>\nFINAL: 12", W, OK, "12", "numeric_mismatch", False),
]


def test_marker_and_format_rows(int_item: Item) -> None:
    _check(int_item, MARKER_ROWS)


@pytest.mark.parametrize(
    ("content", "finish", "correctness", "status", "reason"),
    [
        (r"\boxed{47}", "stop", C, FormatStatus.BOXED_FALLBACK, "numeric_match"),
        (r"\boxed{46}", "stop", W, FormatStatus.BOXED_FALLBACK, "numeric_mismatch"),
        (r"\boxed{47}", "length", U, MISS, "no_marker"),
        (r"\boxed{47}", None, U, MISS, "no_marker"),
        (r"<think>\boxed{47}</think>Unclear.", "stop", U, MISS, "no_marker"),
        ("FINAL:\n47", "length", U, MAL, "empty_value"),
        ("**FINAL:**\n47", "stop", C, FormatStatus.NEXT_LINE, "numeric_match"),
        ("FINAL:\n\n4²", "stop", U, FormatStatus.NEXT_LINE, "unsafe_numeral"),
        ("FINAL: 46\n" + r"\boxed{47}", "stop", W, NOTLAST, "numeric_mismatch"),
        (r"\boxed{47}" + "\nFINAL:", "stop", U, MAL, "empty_value"),
        (
            r"\boxed{46}" + "\nThen the remaining result is " + r"\boxed{47}",
            "stop",
            C,
            FormatStatus.BOXED_FALLBACK,
            "numeric_match",
        ),
        (
            r"\boxed{46} \text{and} \boxed{47}",
            "stop",
            U,
            FormatStatus.BOXED_FALLBACK,
            "boxed_ambiguous",
        ),
        (
            r"\boxed{46}" + "\nand " + r"\boxed{47}\boxed{47}",
            "stop",
            U,
            FormatStatus.BOXED_FALLBACK,
            "boxed_ambiguous",
        ),
        (r"\boxed{47}, \boxed{47}", "stop", C, FormatStatus.BOXED_FALLBACK, "numeric_match"),
        (
            r"x=\boxed{46}" + "\n" + r"\text{and} y=\boxed{47}",
            "stop",
            U,
            FormatStatus.BOXED_FALLBACK,
            "boxed_ambiguous",
        ),
        (r"\boxed{47} \boxed{", "stop", U, FormatStatus.BOXED_FALLBACK, "boxed_unbalanced"),
        (r"\boxed{}", "stop", U, FormatStatus.BOXED_FALLBACK, "boxed_empty"),
        (r"\boxed{4²}", "stop", U, FormatStatus.BOXED_FALLBACK, "unsafe_numeral"),
        (r"\\boxed{47}", "stop", U, MISS, "no_marker"),
    ],
)
def test_boxed_and_continuation_statuses(
    int_item: Item,
    content: str,
    finish: str | None,
    correctness: Correctness,
    status: FormatStatus,
    reason: str,
) -> None:
    grade = grade_response(int_item, "en", content, finish)
    assert (grade.correctness, grade.format_status, grade.reason) == (correctness, status, reason)
    assert grade.needs_review == (correctness is U)


def test_boxed_numeric_cleanup_and_continued_fraction(make_item: MakeItem) -> None:
    integer = make_item(answer={"type": "integer", "value": 1047})
    fraction = make_item(answer={"type": "fraction", "value": "14/45"})
    _check(
        integer,
        [
            (
                r"\boxed{$\mathbf{\mathrm{\ 1,047\ }}$}",
                C,
                FormatStatus.BOXED_FALLBACK,
                "1047",
                "numeric_match",
                False,
            ),
        ],
    )
    _check(
        fraction,
        [
            (
                r"\boxed{\textbf{\dfrac{14}{45}}}",
                C,
                FormatStatus.BOXED_FALLBACK,
                "14/45",
                "numeric_match",
                False,
            ),
            (
                "FINAL:\n \n" + r"\frac{14}{45}",
                C,
                FormatStatus.NEXT_LINE,
                "14/45",
                "numeric_match",
                False,
            ),
        ],
    )


@pytest.mark.parametrize(("language", "answer"), [("ko", "동"), ("ja", "동"), ("ja", "東")])
def test_boxed_short_text(text_item: Item, language: str, answer: str) -> None:
    grade = grade_response(text_item, language, rf"\boxed{{\text{{{answer}}}}}", "stop")
    assert (grade.correctness, grade.format_status, grade.parsed_answer) == (
        C,
        FormatStatus.BOXED_FALLBACK,
        answer,
    )


@pytest.mark.parametrize(
    ("content", "correctness"),
    [
        (r"\boxed{B}", C),
        (r"\boxed{B. blue lamp}", C),
        (r"\boxed{\text{B. } blue lamp}", C),
        (r"\boxed{\textbf{B.}\ blue lamp}", C),
        (r"\boxed{A. red lamp}", W),
        (r"\boxed{B. red lamp}", U),
        (r"\boxed{blue lamp}", U),
        (r"\boxed{B blue lamp}", U),
        (r"\boxed{**B**}", U),
        (r"\boxed{the answer is B}", U),
    ],
)
def test_boxed_choice(mc_item: Item, content: str, correctness: Correctness) -> None:
    grade = grade_response(mc_item, "en", content, "stop")
    assert (grade.correctness, grade.format_status) == (correctness, FormatStatus.BOXED_FALLBACK)


# ------------------------------------------------------------------ numbers

INTEGER_ROWS: list[Row] = [
    ("FINAL: 47", C, OK, "47", "numeric_match", False),
    ("FINAL: +47", C, OK, "47", "numeric_match", False),
    ("FINAL: 047", C, OK, "47", "numeric_match", False),
    ("FINAL: 47.0", C, OK, "47", "numeric_match", False),
    ("FINAL: 94/2", C, OK, "47", "numeric_match", False),
    ("FINAL: \\frac{94}{2}", C, OK, "47", "numeric_match", False),
    ("FINAL: 46", W, OK, "46", "numeric_mismatch", False),
    ("FINAL: 47.5", W, OK, "47.5", "numeric_mismatch", False),
    ("FINAL: -47", W, OK, "-47", "numeric_mismatch", False),
    ("FINAL: −47", W, OK, "-47", "numeric_mismatch", False),  # U+2212 is a sign
    ("FINAL: －47", W, DEC, "-47", "numeric_mismatch", False),  # full-width hyphen-minus
    ("FINAL: 1,234", W, OK, "1234", "numeric_mismatch", False),
    ("FINAL: 1,234,567", W, OK, "1234567", "numeric_mismatch", False),
    # accepted units, in any language
    ("FINAL: 47 rolls", C, OK, "47", "numeric_match", False),
    ("FINAL: 47개", C, OK, "47", "numeric_match", False),
    ("FINAL: 47 ROLLS", C, OK, "47", "numeric_match", False),
    ("FINAL: 12 rolls", W, OK, "12", "numeric_mismatch", False),
    # unknown unit or extra text: unresolved with review; the text is kept
    ("FINAL: 47 pieces", U, OK, "47 pieces", "unit_unknown", True),
    ("FINAL: 47%", U, OK, "47%", "unit_unknown", True),
    ("FINAL: $47", U, OK, "$47", "unit_unknown", True),
    ("FINAL: about 47", U, OK, "about 47", "unit_unknown", True),
    ("FINAL: -47 pieces", U, OK, "-47 pieces", "unit_unknown", True),
    # not a single number: malformed and unresolved
    ("FINAL: 4 7", U, MAL, "4 7", "numeric_several_numbers", True),
    ("FINAL: 1e2", U, MAL, "1e2", "numeric_several_numbers", True),
    ("FINAL: 2^5", U, MAL, "2^5", "numeric_several_numbers", True),
    ("FINAL: 47 or 48", U, MAL, "47 or 48", "numeric_several_numbers", True),
    ("FINAL: 1/2/3", U, MAL, "1/2/3", "numeric_several_numbers", True),
    ("FINAL: twelve", U, MAL, "twelve", "numeric_no_number", True),
    ("FINAL: 十二", U, MAL, "十二", "numeric_no_number", True),  # kanji numerals
    ("FINAL: 사십칠", U, MAL, "사십칠", "numeric_no_number", True),  # hangul numerals
    ("FINAL: ٤٧", U, MAL, "٤٧", "numeric_no_number", True),  # Arabic-Indic digits
    ("FINAL: 1,23", U, MAL, "1,23", "numeric_invalid_number", True),  # bad group
    ("FINAL: 12,5", U, MAL, "12,5", "numeric_invalid_number", True),  # comma as decimal mark
    ("FINAL: 1/0", U, MAL, "1/0", "numeric_zero_denominator", True),
    ("FINAL: \\frac{1}{0}", U, MAL, "\\frac{1}{0}", "numeric_zero_denominator", True),
    ("FINAL: \\frac{a}{2}", U, MAL, "\\frac{a}{2}", "numeric_invalid_number", True),
    ("FINAL: " + "9" * 65, U, MAL, "9" * 65, "numeric_number_too_long", True),
    ("FINAL: " + "9" * 64, W, OK, "9" * 64, "numeric_mismatch", False),
    # NFKC would fold these into other numbers; they are refused as written
    ("FINAL: 4²", U, MAL, "FINAL: 4²", "unsafe_numeral", True),
    ("FINAL: ½", U, MAL, "FINAL: ½", "unsafe_numeral", True),
    ("FINAL: ①", U, MAL, "FINAL: ①", "unsafe_numeral", True),
    ("FINAL: 4₂", U, MAL, "FINAL: 4₂", "unsafe_numeral", True),
]


def test_integer_rows(int_item: Item) -> None:
    _check(int_item, INTEGER_ROWS)


def test_overlong_value_is_unresolved_and_trimmed(int_item: Item) -> None:
    grade = grade_response(int_item, "en", "FINAL: " + "x" * 5000, "stop")
    assert grade.correctness is U
    assert grade.format_status is MAL
    assert grade.reason == "value_too_long"
    assert grade.parsed_answer is not None
    assert len(grade.parsed_answer) == 200
    assert grade.needs_review


def test_value_of_exactly_the_limit_is_still_read(text_item: Item) -> None:
    grade = grade_response(text_item, "en", "FINAL: " + "x" * 200, "stop")
    assert grade.reason == "short_text_no_match"
    assert grade_response(text_item, "en", "FINAL: " + "x" * 201, "stop").reason == "value_too_long"


def test_decimal_rows(make_item: MakeItem) -> None:
    item = make_item(
        answer={
            "type": "decimal",
            "value": "0.9",
            "accepted_units": {"en": ["L", "liters"], "ko": ["리터"]},
        }
    )
    rows: list[Row] = [
        ("FINAL: 0.9", C, OK, "0.9", "numeric_match", False),
        ("FINAL: 0.90", C, OK, "0.9", "numeric_match", False),
        ("FINAL: .9", C, OK, "0.9", "numeric_match", False),
        ("FINAL: 9/10", C, OK, "0.9", "numeric_match", False),
        ("FINAL: \\frac{9}{10}", C, OK, "0.9", "numeric_match", False),
        ("FINAL: 0.9 L", C, OK, "0.9", "numeric_match", False),
        ("FINAL: 0.9 리터", C, OK, "0.9", "numeric_match", False),
        ("FINAL: 0.9.", C, DEC, "0.9", "numeric_match", False),  # sentence period, decimals intact
        ("FINAL: 0.91", W, OK, "0.91", "numeric_mismatch", False),
        ("FINAL: -0.9", W, OK, "-0.9", "numeric_mismatch", False),
        ("FINAL: 2/3", W, OK, "2/3", "numeric_mismatch", False),  # non-terminating stays a ratio
        ("FINAL: 1", W, OK, "1", "numeric_mismatch", False),
        ("FINAL: 0,9", U, MAL, "0,9", "numeric_invalid_number", True),
        ("FINAL: 0.9 kg", U, OK, "0.9 kg", "unit_unknown", True),
    ]
    _check(item, rows)


def test_decimal_tolerance_is_inclusive(make_item: MakeItem) -> None:
    item = make_item(answer={"type": "decimal", "value": "3.14", "tolerance": "0.01"})
    rows: list[Row] = [
        ("FINAL: 3.14", C, OK, "3.14", "numeric_match", False),
        ("FINAL: 3.15", C, OK, "3.15", "numeric_match", False),
        ("FINAL: 3.13", C, OK, "3.13", "numeric_match", False),
        ("FINAL: 3.16", W, OK, "3.16", "numeric_mismatch", False),
        ("FINAL: 3.12", W, OK, "3.12", "numeric_mismatch", False),
        ("FINAL: 22/7", C, OK, "22/7", "numeric_match", False),
    ]
    _check(item, rows)


def test_fraction_rows(make_item: MakeItem) -> None:
    item = make_item(answer={"type": "fraction", "value": "2/5"})
    rows: list[Row] = [
        ("FINAL: 2/5", C, OK, "2/5", "numeric_match", False),
        ("FINAL: 4/10", C, OK, "2/5", "numeric_match", False),
        ("FINAL: 2 / 5", C, OK, "2/5", "numeric_match", False),
        ("FINAL: 0.4", C, OK, "2/5", "numeric_match", False),
        ("FINAL: \\frac{2}{5}", C, OK, "2/5", "numeric_match", False),
        ("FINAL: \\dfrac{2}{5}", C, OK, "2/5", "numeric_match", False),
        ("FINAL: $\\frac{2}{5}$", C, DEC, "2/5", "numeric_match", False),
        ("FINAL: \\frac{-2}{-5}", C, OK, "2/5", "numeric_match", False),
        ("FINAL: 2/5.", C, DEC, "2/5", "numeric_match", False),
        ("FINAL: -2/5", W, OK, "-2/5", "numeric_mismatch", False),
        ("FINAL: -\\frac{2}{5}", W, OK, "-2/5", "numeric_mismatch", False),
        ("FINAL: 3/5", W, OK, "3/5", "numeric_mismatch", False),
        ("FINAL: 1/0", U, MAL, "1/0", "numeric_zero_denominator", True),
        ("FINAL: 40%", U, OK, "40%", "unit_unknown", True),
    ]
    _check(item, rows)


def test_percent_and_currency_are_units(make_item: MakeItem) -> None:
    plain = make_item(answer={"type": "integer", "value": 50})
    percent = make_item(answer={"type": "integer", "value": 50, "accepted_units": {"en": ["%"]}})
    dollars = make_item(answer={"type": "integer", "value": 12, "accepted_units": {"en": ["$"]}})
    _check(
        plain,
        [
            ("FINAL: 50%", U, OK, "50%", "unit_unknown", True),
            ("FINAL: 50", C, OK, "50", "numeric_match", False),
        ],
    )
    _check(
        percent,
        [
            ("FINAL: 50%", C, OK, "50", "numeric_match", False),
            ("FINAL: 50 %", C, OK, "50", "numeric_match", False),
            ("FINAL: 50\\%", C, OK, "50", "numeric_match", False),
            ("FINAL: 50", C, OK, "50", "numeric_match", False),
            ("FINAL: 40%", W, OK, "40", "numeric_mismatch", False),
            ("FINAL: 50 percent", U, OK, "50 percent", "unit_unknown", True),
        ],
    )
    _check(
        dollars,
        [
            ("FINAL: $12", C, OK, "12", "numeric_match", False),
            ("FINAL: 12$", C, OK, "12", "numeric_match", False),
            ("FINAL: -$12", W, OK, "-12", "numeric_mismatch", False),
            ("FINAL: $-12", W, OK, "-12", "numeric_mismatch", False),
            ("FINAL: $12$", C, DEC, "12", "numeric_match", False),  # LaTeX, not currency
            ("FINAL: €12", U, OK, "€12", "unit_unknown", True),
        ],
    )


# ------------------------------------------------------------------ multiple choice

CHOICE_ROWS: list[Row] = [
    ("FINAL: B", C, OK, "B", "choice_match", False),
    ("FINAL: A", W, OK, "A", "choice_mismatch", False),
    ("FINAL: (B)", C, DEC, "B", "choice_match", False),
    ("FINAL: B.", C, DEC, "B", "choice_match", False),
    ("FINAL: B)", C, DEC, "B", "choice_match", False),
    ("FINAL: [B]", C, DEC, "B", "choice_match", False),
    ("FINAL: b", C, DEC, "B", "choice_match", False),
    ("FINAL: Ｂ", C, DEC, "B", "choice_match", False),  # full-width
    ("**FINAL: B**", C, DEC, "B", "choice_match", False),
    ("FINAL: (A)", W, DEC, "A", "choice_mismatch", False),
    # the label followed by its own text, in any language
    ("FINAL: B) blue lamp", C, DEC, "B", "choice_match", False),
    ("FINAL: B. blue lamp.", C, DEC, "B", "choice_match", False),
    ("FINAL: (B) Blue Lamp", C, DEC, "B", "choice_match", False),
    ("FINAL: B: blue lamp", C, DEC, "B", "choice_match", False),
    ("FINAL: B 파란 전등", C, DEC, "B", "choice_match", False),
    ("FINAL: B) 青いランプ", C, DEC, "B", "choice_match", False),
    ("FINAL: A) red lamp", W, DEC, "A", "choice_mismatch", False),
    # the text contradicts the label, or matches nothing: unresolved with review
    ("FINAL: B) red lamp", U, OK, "B) red lamp", "choice_text_contradicts_label", True),
    ("FINAL: A) blue lamp", U, OK, "A) blue lamp", "choice_text_contradicts_label", True),
    ("FINAL: B) 빨간 전등", U, OK, "B) 빨간 전등", "choice_text_contradicts_label", True),
    ("FINAL: B) banana", U, OK, "B) banana", "choice_text_unmatched", True),
    ("FINAL: A and B", U, OK, "A and B", "choice_text_unmatched", True),
    # choice text without a label is never mapped to a label
    ("FINAL: blue lamp", U, OK, "blue lamp", "choice_text_without_label", True),
    ("FINAL: 파란 전등", U, OK, "파란 전등", "choice_text_without_label", True),
    ("FINAL: AB", U, OK, "AB", "choice_unrecognised", True),
    ("FINAL: B, C", U, OK, "B, C", "choice_unrecognised", True),
    ("FINAL: The answer is B", U, OK, "The answer is B", "choice_unrecognised", True),
    # a single letter outside the label set is incorrect and needs no review
    ("FINAL: E", W, OK, "E", "label_outside_set", False),
    ("FINAL: e", W, DEC, "E", "label_outside_set", False),
    ("FINAL: (E)", W, DEC, "E", "label_outside_set", False),
    ("FINAL: Z", W, OK, "Z", "label_outside_set", False),
    ("FINAL: E) blue lamp", U, OK, "E) blue lamp", "label_outside_set_with_text", True),
]


def test_choice_rows(mc_item: Item) -> None:
    _check(mc_item, CHOICE_ROWS)


# ------------------------------------------------------------------ short text

TEXT_ROWS: list[Row] = [
    ("FINAL: east", C, OK, "east", "short_text_match", False),
    ("FINAL: East", C, OK, "east", "short_text_match", False),
    ("FINAL: EAST.", C, DEC, "east", "short_text_match", False),
    ("FINAL: **east**", C, DEC, "east", "short_text_match", False),
    ('FINAL: "east"', C, DEC, "east", "short_text_match", False),
    (
        "FINAL: 동쪽",
        C,
        OK,
        "동쪽",
        "short_text_match",
        False,
    ),  # an accepted form of another language
    ("FINAL: 동", C, OK, "동", "short_text_match", False),
    ("FINAL: 東", C, OK, "東", "short_text_match", False),
    ("FINAL: ｅａｓｔ", C, DEC, "east", "short_text_match", False),
    # anything else needs a human: an equivalence may be missing
    ("FINAL: west", U, OK, "west", "short_text_no_match", True),
    ("FINAL: to the east", U, OK, "to the east", "short_text_no_match", True),
    ("FINAL: 서쪽", U, OK, "서쪽", "short_text_no_match", True),
    ("FINAL: !!!", U, DEC, None, "empty_value", True),
]


def test_short_text_rows(text_item: Item) -> None:
    rows = TEXT_ROWS[:-1]
    _check(text_item, rows)
    _check(text_item, rows, language="ko")
    # short text is never incorrect
    for content in ("FINAL: west", "FINAL: 12", "FINAL: zzz"):
        assert grade_response(text_item, "en", content, "stop").correctness is U


def test_short_text_canonical_form_is_an_accepted_form(text_item: Item) -> None:
    ko = grade_response(text_item, "ko", "FINAL: 동쪽", "stop")
    en = grade_response(text_item, "en", "FINAL: EAST", "stop")
    assert (ko.parsed_answer, en.parsed_answer) == ("동쪽", "east")


# ------------------------------------------------------------------ generation status

GENERATION_ROWS = [
    ("FINAL: 47", "stop", GenerationStatus.COMPLETE),
    ("FINAL: 47", "length", GenerationStatus.TRUNCATED),
    ("FINAL: 47", None, GenerationStatus.OTHER),
    ("FINAL: 47", "tool_calls", GenerationStatus.OTHER),
    ("FINAL: 47", "", GenerationStatus.OTHER),
    ("", "stop", GenerationStatus.EMPTY),
    (" \n ", "stop", GenerationStatus.EMPTY),
    ("", None, GenerationStatus.EMPTY),
    ("", "length", GenerationStatus.TRUNCATED),  # the cause wins over the symptom
    ("<think>only thinking", "stop", GenerationStatus.COMPLETE),
]


@pytest.mark.parametrize(("content", "finish", "expected"), GENERATION_ROWS)
def test_generation_status(
    int_item: Item, content: str, finish: str | None, expected: GenerationStatus
) -> None:
    assert grade_response(int_item, "en", content, finish).generation_status is expected


def test_truncated_response_with_a_valid_marker_is_graded_normally(int_item: Item) -> None:
    grade = grade_response(int_item, "en", "Long work.\nFINAL: 47", "length")
    assert (grade.correctness, grade.format_status, grade.generation_status) == (
        C,
        OK,
        GenerationStatus.TRUNCATED,
    )
    grade = grade_response(int_item, "en", "Long work that never ends", "length")
    assert (grade.correctness, grade.format_status, grade.needs_review) == (U, MISS, True)


def test_every_grade_carries_the_scorer_version(int_item: Item) -> None:
    assert SCORER_VERSION == "2"
    for content in ("FINAL: 47", "", "junk", "FINAL: x"):
        grade = grade_response(int_item, "en", content, "stop")
        assert grade.scorer_version == SCORER_VERSION
        json.dumps(grade.language_detail)


# ------------------------------------------------------------------ language

KO = (
    "삼각형 ABC에서 각 A의 크기가 60도이므로 나머지 두 각의 합은 120도이다. "
    "따라서 x = 5일 때 변의 길이는 12가 된다."
)
EN = (
    "Since the triangle has a 60 degree angle, the remaining two angles add up to 120 degrees. "
    "Therefore the side length is 12 when x equals 5."
)
JA = (
    "三角形ABCで角Aは60度なので、残りの二つの角の和は120度である。"
    "したがって、xが5のとき辺の長さは12になる。"
)
ZH = "因为三角形的一个角是60度，所以其余两个角的和是120度。因此当x等于5时，边长为12。"
MIXED = (
    "삼각형의 한 각이 60도이므로 나머지 두 각의 합은 120도이다. "
    "Therefore the remaining two angles add up to one hundred and twenty degrees, "
    "so the side is twelve."
)
LATEX_ONLY = "$x = 5$\n$$12 = 6 \\cdot 2$$\n7*6+5=47\nFINAL: 47"
CODE = (
    "```python\n" + "def compute_the_total_number_of_items(): return count_of_all\n" * 6 + "```\n"
)
LATEX_TEXT = " $\\text{this is a very long english phrase inside latex}$"
MARKER_TEXT = "\nFINAL: Seoul is the capital of Korea and a big city"
HALF_KANA = "ｱｲｳｴｵｶｷｸｹｺｻｼｽｾｿﾀﾁﾂﾃﾄﾅﾆﾇﾈﾉ"

LANGUAGE_ROWS = [
    ("ko solution with English terms and variables", KO, "ko", LanguageStatus.COMPLIANT),
    ("en solution", EN, "en", LanguageStatus.COMPLIANT),
    ("ja solution with Latin names", JA, "ja", LanguageStatus.COMPLIANT),
    ("ko prompt answered in English", EN, "ko", LanguageStatus.MISMATCH),
    ("ja prompt answered in English", EN, "ja", LanguageStatus.MISMATCH),
    ("en prompt answered in Korean", KO, "en", LanguageStatus.MISMATCH),
    ("ja prompt answered in Korean", KO, "ja", LanguageStatus.MISMATCH),
    ("ko prompt answered in Japanese", JA, "ko", LanguageStatus.MISMATCH),
    ("ko prompt answered in Chinese", ZH, "ko", LanguageStatus.MISMATCH),
    ("en prompt answered in Chinese", ZH, "en", LanguageStatus.MISMATCH),
    ("ja prompt answered in Chinese: Han without kana", ZH, "ja", LanguageStatus.UNKNOWN),
    ("ko mixed with English (half and half)", MIXED, "ko", LanguageStatus.MIXED),
    ("en mixed with Korean (half and half)", MIXED, "en", LanguageStatus.MIXED),
    ("maths only", LATEX_ONLY, "ko", LanguageStatus.UNKNOWN),
    ("maths only, en", LATEX_ONLY, "en", LanguageStatus.UNKNOWN),
    ("empty", "", "ja", LanguageStatus.UNKNOWN),
    ("language tag with region", KO, "ko-KR", LanguageStatus.COMPLIANT),
    ("language without a rule", EN, "fr", LanguageStatus.UNKNOWN),
    ("code is not counted", KO + "\n" + CODE, "ko", LanguageStatus.COMPLIANT),
    ("LaTeX text is not counted", KO + LATEX_TEXT, "ko", LanguageStatus.COMPLIANT),
    ("marker line is not counted", KO + MARKER_TEXT, "ko", LanguageStatus.COMPLIANT),
    ("half-width katakana is Japanese", HALF_KANA, "ja", LanguageStatus.COMPLIANT),
    ("short answer", "네, 12입니다.", "ko", LanguageStatus.UNKNOWN),
]  # fmt: skip


@pytest.mark.parametrize(
    ("name", "text", "language", "expected"), LANGUAGE_ROWS, ids=[r[0] for r in LANGUAGE_ROWS]
)
def test_language_detection(name: str, text: str, language: str, expected: LanguageStatus) -> None:
    status, detail = detect(text, language)
    assert status is expected, detail
    json.dumps(detail)


def test_language_thresholds_are_inclusive_and_exclusive_as_documented() -> None:
    # 30 Hangul syllables; Latin letters count 1/2.5 each, so 25 letters = 10 units and the
    # expected share is 30 / 40 = 0.75 exactly (compliant); one more letter makes it mixed.
    assert detect("가" * 30 + "a" * 25, "ko")[0] is LanguageStatus.COMPLIANT
    assert detect("가" * 30 + "a" * 26, "ko")[0] is LanguageStatus.MIXED
    # 225 letters = 90 units: share 30 / 120 = 0.25 is still mixed, 226 letters is a mismatch.
    assert detect("가" * 30 + "a" * 225, "ko")[0] is LanguageStatus.MIXED
    assert detect("가" * 30 + "a" * 226, "ko")[0] is LanguageStatus.MISMATCH
    # fewer than 20 letters: unknown
    assert detect("가" * 19, "ko")[0] is LanguageStatus.UNKNOWN
    assert detect("가" * 20, "ko")[0] is LanguageStatus.COMPLIANT
    # kana below 5% of kana+Han with mostly Han: cannot tell Japanese from Chinese
    assert detect("漢" * 100 + "あ" * 5, "ja")[0] is LanguageStatus.UNKNOWN
    assert detect("漢" * 100 + "あ" * 6, "ja")[0] is LanguageStatus.COMPLIANT


def test_grade_reports_language_apart_from_correctness(int_item: Item) -> None:
    grade = grade_response(int_item, "ko", EN + "\nFINAL: 47", "stop")
    assert grade.correctness is C
    assert grade.language_status is LanguageStatus.MISMATCH
    assert grade.language_detail["requested"] == "ko"
    assert grade.language_detail["latin"] > 50


def test_thinking_is_not_part_of_the_language_check(int_item: Item) -> None:
    content = "<think>" + EN * 3 + "</think>\n" + KO + "\nFINAL: 47"
    assert (
        grade_response(int_item, "ko", content, "stop").language_status is LanguageStatus.COMPLIANT
    )


# ------------------------------------------------------------------ totality and speed


def test_grade_is_total_even_if_a_step_fails(
    int_item: Item, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args: Any) -> Any:
        raise RuntimeError("bug")

    monkeypatch.setattr(graders, "_grade", boom)
    grade = grade_response(int_item, "en", "FINAL: 47", "stop")
    assert grade.correctness is U
    assert grade.needs_review
    assert grade.reason == "scorer_error: RuntimeError"
    assert grade.scorer_version == SCORER_VERSION


FRAGMENTS = [
    "FINAL:", "FINAL: ", "final：", "**", "$", "$$", "\\boxed{", "\\frac{", "}", "{", "47",
    "B", "1/0", "\n", "\r", " ", "\t", "<think>", "</think>", "한국어", "日本語", "english",
    "¼", "²", "１２", "−", ".", ",", "\ud800", "\x00", "\u2028", "```", "`", "%", "\\(",
    "\\)", "9" * 70, "동쪽", "east", "(", ")",
]  # fmt: skip


def _all_items(make_item: MakeItem) -> list[Item]:
    choices = {lang: {"A": "x", "B": "y"} for lang in ("ko", "en", "ja")}
    return [
        make_item(answer={"type": "integer", "value": 47, "accepted_units": {"en": ["%"]}}),
        make_item(answer={"type": "decimal", "value": "0.9", "tolerance": "0.1"}),
        make_item(answer={"type": "fraction", "value": "2/5"}),
        make_item(answer={"type": "multiple_choice", "value": "B"}, choices=choices),
        make_item(
            answer={
                "type": "short_text",
                "accepted": {"ko": ["동쪽"], "en": ["east"], "ja": ["東"]},
            }
        ),
    ]


def _consistent(grade: Grade) -> None:
    assert grade.scorer_version == SCORER_VERSION
    assert isinstance(grade.reason, str)
    json.dumps(grade.language_detail)
    if not grade.needs_review:
        assert grade.correctness is not U
    if grade.correctness is U:
        assert grade.needs_review
    if grade.format_status is MISS:
        assert grade.parsed_answer is None
        assert grade.correctness is U
    if grade.correctness is U and grade.parsed_answer is not None:
        assert len(grade.parsed_answer) <= 200
    if grade.correctness in (C, W):
        assert grade.format_status not in (MISS, MAL)
        assert grade.parsed_answer


def test_fuzz_never_raises_and_stays_consistent(make_item: MakeItem) -> None:
    rng = random.Random(20261221)
    items = _all_items(make_item)
    for _ in range(1500):
        content = "".join(rng.choice(FRAGMENTS) for _ in range(rng.randint(0, 25)))
        finish = rng.choice(["stop", "length", None])
        for item in items:
            for language in ("ko", "en", "ja"):
                _consistent(grade_response(item, language, content, finish))


MB = 1_000_000
PATHOLOGICAL = {
    "plain": "a" * MB,
    "newlines": "\n" * MB,
    "carriage returns": "\r" * MB,
    "line separators": " " * MB,
    "spaces then marker": " " * MB + "FINAL: 47",
    "stars": "**" * (MB // 2),
    "stars then marker": "*" * MB + "FINAL: 47",
    "dollars": "$" * MB,
    "dollar space": "$ " * (MB // 2),
    "double dollars": "$$" * (MB // 2),
    "backticks": "`" * MB,
    "fences": "```" * (MB // 3),
    "markers": "FINAL:" * (MB // 6),
    "marker lines": "FINAL: 47\n" * (MB // 10),
    "marker value": "FINAL: " + "x" * MB,
    "think open": "<think>" * (MB // 7),
    "think pairs": "<think>a</think>" * (MB // 16),
    "comma digits": "1," * (MB // 2),
    "marker comma digits": "FINAL: " + "1," * (MB // 2),
    "marker digits": "FINAL: " + "9" * MB,
    "marker fractions": "FINAL: " + "1/" * (MB // 2),
    "latex paren": "\\(" * (MB // 2),
    "latex brackets": "\\[" * (MB // 2),
    "latex frac": "\\frac{" * (MB // 6),
    "marker latex frac": "FINAL: " + "\\frac{" * (MB // 6),
    "boxed prefix": "\\boxed{" * (MB // 7),
    "text prefix": "\\textbf{" * (MB // 8),
    "marker braces": "FINAL: " + "{" * MB,
    "marker boxed": "FINAL: " + "\\boxed{" * (MB // 7),
    "hangul": "한" * MB,
    "japanese": "日本語 " * (MB // 4),
    "combining marks": "á" * (MB // 2),
    "fullwidth": "ＦＩＮＡＬ：" * (MB // 6),
    "bullets": "- " * (MB // 2),
    "mixed junk": "FINAL: **$\\boxed{1/ \n`$" * (MB // 20),
}


@pytest.mark.parametrize("name", list(PATHOLOGICAL))
def test_one_megabyte_inputs_finish_quickly(name: str, make_item: MakeItem) -> None:
    content = PATHOLOGICAL[name]
    for item in _all_items(make_item):
        start = time.perf_counter()
        grade = grade_response(item, "ko", content, "stop")
        elapsed = time.perf_counter() - start
        assert elapsed < 10, (name, item.answer.type, elapsed)
        _consistent(grade)


def test_work_grows_linearly(int_item: Item) -> None:
    def cost(n: int) -> float:
        content = ("한국어 풀이 $x$ \\(y\\) FINAL: 1\n" * n)[: n * 10]
        start = time.perf_counter()
        grade_response(int_item, "ko", content, "stop")
        return time.perf_counter() - start

    small, large = min(cost(20_000) for _ in range(3)), min(cost(160_000) for _ in range(3))
    assert large < small * 8 * 4 + 0.5  # 8x input, generous slack for noise
