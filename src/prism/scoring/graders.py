"""Deterministic grading. `grade_response` is pure and total: it never raises and never evaluates
anything from the response. Every step is linear in the size of the input.

Any change of behaviour must bump `SCORER_VERSION`.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from fractions import Fraction

from prism.dataset import (
    DecimalAnswer,
    FractionAnswer,
    IntegerAnswer,
    Item,
    MultipleChoiceAnswer,
    ShortTextAnswer,
)
from prism.scoring.language import detect
from prism.scoring.parser import extract_boxed, extract_final, split_think
from prism.types import (
    Correctness,
    FormatStatus,
    GenerationStatus,
    Grade,
    JsonDict,
    LanguageStatus,
)

SCORER_VERSION = "2"

MAX_VALUE_CHARS = 200  # longer values are not answers; parsed_answer keeps this many characters
MAX_NUMBER_CHARS = 64  # numeric literals longer than this are rejected (huge-int guard)

# Number tokens in the NFKC-folded value. Exponents, words and numerals of other scripts are not
# tokens, so `1e5` shows up as two numbers and `十二` as none.
_TOKEN = re.compile(
    r"\\[dt]?frac\{(?P<fn>[^{}]*)\}\{(?P<fd>[^{}]*)\}"
    r"|(?P<sn>[0-9]+) ?/ ?(?P<sd>[0-9]+)"
    r"|(?P<dec>[0-9][0-9,]*(?:\.[0-9]+)?|\.[0-9]+)"
)
_PLAIN_INT = re.compile(r"[+-]?[0-9]+")
_GROUPED = re.compile(r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?|\.[0-9]+")
_CHOICE = re.compile(r"[(\[]?([A-Za-z])[)\].:\-–]?(?: +(.*))?")
_BOXED_CHOICE_PREFIX = re.compile(
    r"(?P<wrapper>\\(?:textbf|text|mathbf|mathrm)\{\s*)?"
    r"([A-Za-z][.):\-–])\s*(?(wrapper)\}\s*)"
)
_UNIT_WRAP = re.compile(r"\\(?:text|textrm|mathrm)\{(.*)\}")
_MINUS_SIGNS = str.maketrans({c: "-" for c in "\u2212\u2010\u2011\u2012\u2013"})


@dataclass(frozen=True, slots=True)
class _Verdict:
    correctness: Correctness
    parsed: str | None
    reason: str
    review: bool = False
    malformed: bool = False  # the value cannot be read as this answer type at all
    tidy: bool = True  # False: the value needed more than the bare form (e.g. `(B)`, `B.`)


def _unresolved(value: str, reason: str, *, malformed: bool = False) -> _Verdict:
    return _Verdict(Correctness.UNRESOLVED, value[:MAX_VALUE_CHARS], reason, True, malformed)


def _generation(content: str, finish_reason: str | None) -> GenerationStatus:
    if finish_reason == "length":
        return GenerationStatus.TRUNCATED  # the cause matters more than an empty visible text
    if not content.strip():
        return GenerationStatus.EMPTY
    if finish_reason == "stop":
        return GenerationStatus.COMPLETE
    return GenerationStatus.OTHER


def normalise_text(text: str) -> str:
    """Comparison key: NFKC, case-folded, only letters, numbers and marks kept."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    return "".join(c for c in folded if unicodedata.category(c)[0] in "LNM")


def _canonical(value: Fraction, *, decimal: bool) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    if decimal:
        for digits in range(1, MAX_NUMBER_CHARS + 1):
            scaled, remainder = divmod(abs(value.numerator) * 10**digits, value.denominator)
            if remainder == 0:
                text = str(scaled).rjust(digits + 1, "0")
                sign = "-" if value < 0 else ""
                return f"{sign}{text[:-digits]}.{text[-digits:]}"
    return f"{value.numerator}/{value.denominator}"


def _unit_key(unit: str) -> str:
    key = unit.strip().replace("\\%", "%").replace("\\$", "$")
    if wrapped := _UNIT_WRAP.fullmatch(key):
        key = wrapped.group(1)
    return normalise_text(key) or key.casefold().replace(" ", "")


def _read_number(value: str) -> Fraction | str:
    """The single number in `value` (unit text removed), or a short reason why there is none."""
    tokens = list(_TOKEN.finditer(value))
    if not tokens:
        return "no_number"
    if len(tokens) > 1:
        return "several_numbers"
    token = tokens[0]
    if len(token.group()) > MAX_NUMBER_CHARS:
        return "number_too_long"
    if token.group("dec") is not None:
        text = token.group("dec")
        if not _GROUPED.fullmatch(text):
            return "invalid_number"
        return Fraction(text.replace(",", ""))
    if token.group("fn") is not None:
        numerator, denominator = token.group("fn").strip(), token.group("fd").strip()
        if not (_PLAIN_INT.fullmatch(numerator) and _PLAIN_INT.fullmatch(denominator)):
            return "invalid_number"
    else:
        numerator, denominator = token.group("sn"), token.group("sd")
    if int(denominator) == 0:
        return "zero_denominator"
    return Fraction(int(numerator), int(denominator))


def _split_sign_and_units(value: str, token: re.Match[str]) -> tuple[int, list[str]]:
    before = value[: token.start()].strip()
    after = value[token.end() :].strip()
    sign = 1
    if before[-1:] in ("+", "-"):
        sign = -1 if before[-1] == "-" else 1
        before = before[:-1].strip()
    elif before[:1] in ("+", "-"):
        sign = -1 if before[0] == "-" else 1
        before = before[1:].strip()
    return sign, [u for u in (before, after) if u]


def _grade_numeric(item: Item, value: str, hazard_text: str | None) -> _Verdict:
    answer = item.answer
    assert isinstance(answer, IntegerAnswer | DecimalAnswer | FractionAnswer)
    if hazard_text is not None:  # NFKC would turn `4²` into `42`; keep what was written
        return _unresolved(hazard_text, "unsafe_numeral", malformed=True)
    value = value.translate(_MINUS_SIGNS)
    number = _read_number(value)
    if isinstance(number, str):
        return _unresolved(value, f"numeric_{number}", malformed=True)
    token = next(_TOKEN.finditer(value))
    sign, units = _split_sign_and_units(value, token)
    number *= sign
    accepted = {
        _unit_key(unit) for forms in answer.accepted_units.values() for unit in forms if unit
    }
    for unit in units:
        if _unit_key(unit) not in accepted:
            return _unresolved(value, f"unit_unknown: {unit[:40]}")
    if isinstance(answer, IntegerAnswer):
        expected, tolerance = Fraction(answer.value), Fraction(0)
    elif isinstance(answer, DecimalAnswer):
        expected = Fraction(answer.value)
        tolerance = Fraction(answer.tolerance) if answer.tolerance else Fraction(0)
    else:
        expected, tolerance = Fraction(answer.value), Fraction(0)
    parsed = _canonical(number, decimal=not isinstance(answer, FractionAnswer))
    if abs(number - expected) <= tolerance:
        return _Verdict(Correctness.CORRECT, parsed, "numeric_match")
    return _Verdict(Correctness.INCORRECT, parsed, "numeric_mismatch")


def _choice_texts(item: Item) -> dict[str, set[str]]:
    texts: dict[str, set[str]] = {}
    for per_lang in (item.choices or {}).values():
        for label, text in per_lang.items():
            texts.setdefault(label, set()).add(normalise_text(text))
    return texts


def _grade_choice(item: Item, value: str) -> _Verdict:
    answer = item.answer
    assert isinstance(answer, MultipleChoiceAnswer)
    texts = _choice_texts(item)
    match = _CHOICE.fullmatch(value)
    if match is None:
        if any(normalise_text(value) in forms for forms in texts.values()):
            return _unresolved(value, "choice_text_without_label")
        return _unresolved(value, "choice_unrecognised")
    label = match.group(1).upper()
    text = (match.group(2) or "").strip()
    tidy = value == label
    if label not in texts:
        if text:
            return _unresolved(value, "label_outside_set_with_text")
        return _Verdict(Correctness.INCORRECT, label, "label_outside_set", tidy=tidy)
    if text:
        key = normalise_text(text)
        if key not in texts[label]:
            if any(key in forms for other, forms in texts.items() if other != label):
                return _unresolved(value, "choice_text_contradicts_label")
            return _unresolved(value, "choice_text_unmatched")
    if label == answer.value:
        return _Verdict(Correctness.CORRECT, label, "choice_match", tidy=tidy)
    return _Verdict(Correctness.INCORRECT, label, "choice_mismatch", tidy=tidy)


def _grade_short_text(item: Item, language: str, value: str) -> _Verdict:
    answer = item.answer
    assert isinstance(answer, ShortTextAnswer)
    key = normalise_text(value)
    ordered = sorted(answer.accepted.items(), key=lambda kv: (kv[0] != language, kv[0]))
    for _, forms in ordered:
        for form in forms:
            if key and normalise_text(form) == key:
                return _Verdict(Correctness.CORRECT, form, "short_text_match")
    return _unresolved(value, "short_text_no_match")


def _grade_value(item: Item, language: str, value: str, hazard_text: str | None) -> _Verdict:
    answer = item.answer
    numeric = isinstance(answer, IntegerAnswer | DecimalAnswer | FractionAnswer)
    if len(value) > MAX_VALUE_CHARS:
        return _unresolved(value, "value_too_long", malformed=numeric)
    if numeric:
        return _grade_numeric(item, value, hazard_text)
    if isinstance(answer, MultipleChoiceAnswer):
        return _grade_choice(item, value)
    return _grade_short_text(item, language, value)


def _grade(item: Item, language: str, content: str, finish_reason: str | None) -> Grade:
    generation = _generation(content, finish_reason)
    visible, unclosed = split_think(content)
    language_status, language_detail = detect(visible, language)

    def grade(
        correctness: Correctness,
        fmt: FormatStatus,
        parsed: str | None,
        reason: str,
        review: bool,
    ) -> Grade:
        return Grade(
            correctness=correctness,
            generation_status=generation,
            format_status=fmt,
            language_status=language_status,
            parsed_answer=parsed,
            reason=reason,
            needs_review=review,
            scorer_version=SCORER_VERSION,
            language_detail=language_detail,
        )

    extraction = extract_final(
        visible, allow_continuation=generation is not GenerationStatus.TRUNCATED
    )
    if extraction.status is FormatStatus.MISSING and generation is GenerationStatus.COMPLETE:
        boxed = extract_boxed(visible)
        if boxed is not None:
            extraction = boxed
    if extraction.status is FormatStatus.MISSING:
        reason = "no_marker"
        if not content.strip():
            reason += ": empty_response"
        elif unclosed:
            reason += ": unclosed_think"
        return grade(Correctness.UNRESOLVED, FormatStatus.MISSING, None, reason, True)
    if extraction.issue is not None:
        return grade(Correctness.UNRESOLVED, extraction.status, None, extraction.issue, True)
    value = extraction.value or ""
    if not value:
        return grade(Correctness.UNRESOLVED, FormatStatus.MALFORMED, None, "empty_value", True)
    hazard_text = extraction.raw_line if extraction.numeral_hazard else None
    fmt = extraction.status
    if fmt is FormatStatus.BOXED_FALLBACK and isinstance(item.answer, MultipleChoiceAnswer):
        if prefix := _BOXED_CHOICE_PREFIX.match(value):
            value = f"{prefix.group(2)} {value[prefix.end() :]}".rstrip()
        elif re.match(r"[A-Za-z]\s+\S", value):
            return grade(
                Correctness.UNRESOLVED,
                fmt,
                value[:MAX_VALUE_CHARS],
                "choice_label_not_delimited",
                True,
            )
    verdict = _grade_value(item, language, value, hazard_text)
    if verdict.malformed and fmt not in {FormatStatus.NEXT_LINE, FormatStatus.BOXED_FALLBACK}:
        fmt = FormatStatus.MALFORMED
    elif fmt is FormatStatus.OK and not verdict.tidy:
        fmt = FormatStatus.DECORATED
    return grade(verdict.correctness, fmt, verdict.parsed, verdict.reason, verdict.review)


def grade_response(item: Item, language: str, content: str, finish_reason: str | None) -> Grade:
    """Grade one response. Total: any failure inside becomes an unresolved grade for review."""
    try:
        return _grade(item, language, content, finish_reason)
    except Exception as exc:
        detail: JsonDict = {"error": type(exc).__name__}
        return Grade(
            correctness=Correctness.UNRESOLVED,
            generation_status=GenerationStatus.OTHER,
            format_status=FormatStatus.MISSING,
            language_status=LanguageStatus.UNKNOWN,
            parsed_answer=None,
            reason=f"scorer_error: {type(exc).__name__}",
            needs_review=True,
            scorer_version=SCORER_VERSION,
            language_detail=detail,
        )
