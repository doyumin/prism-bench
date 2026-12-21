"""Requested-language detection from script counts. No dictionaries, no models, no network.

Thresholds (all in one place, applied to "units" of text):
  * Hangul, kana and Han characters count one unit each. Latin letters count 1/LATIN_PER_UNIT,
    because a Latin word needs roughly 2.5 times as many characters as a Korean or Japanese one
    for the same content; this keeps Korean prose with English terms or variable names from
    looking mixed.
  * Fewer than MIN_LETTERS letters in total -> `unknown` (maths-only or very short output).
  * The share of the requested language's own script among all units decides:
    >= COMPLIANT_MIN -> compliant, < MISMATCH_MAX -> mismatch, otherwise mixed.
  * Han without kana cannot tell Japanese from Chinese. For `ja` that is `unknown`
    (kana below KANA_MIN of the kana+Han characters). For `ko` and `en`, Han is simply foreign
    script, so Chinese output to a Korean or English prompt is a mismatch.
  * Languages without a rule (anything but ko, en, ja) are `unknown`.
"""

from __future__ import annotations

import re

from prism.scoring.parser import drop_marker_lines
from prism.types import JsonDict, LanguageStatus

MIN_LETTERS = 20
LATIN_PER_UNIT = 2.5
COMPLIANT_MIN = 0.75
MISMATCH_MAX = 0.25
KANA_MIN = 0.05

_SCRIPTS = {
    "hangul": "ᄀ-ᇿ㄰-㆏ꥠ-꥿가-힣ힰ-퟿",
    "kana": "぀-ゟ゠-ヿㇰ-ㇿ",
    "han": "㐀-䶿一-鿿豈-﫿\U00020000-\U0003134f",
    "latin": "A-Za-zÀ-ÖØ-öø-ɏ",
}
_NOT_SCRIPT = {name: re.compile(f"[^{chars}]+") for name, chars in _SCRIPTS.items()}
_INLINE = re.compile(r"\$[^$\n]*\$|`[^`\n]*`")
_LATEX_COMMAND = re.compile(r"\\[A-Za-z]+")
_EXPECTED = {"ko": ("hangul",), "en": ("latin",), "ja": ("kana", "han")}


def _remove_spans(text: str, opener: str, closer: str) -> str:
    """Delete `opener ... closer` spans. A span that never closes is kept as text."""
    parts: list[str] = []
    position = 0
    while (start := text.find(opener, position)) >= 0:
        end = text.find(closer, start + len(opener))
        if end < 0:
            break
        parts.append(text[position:start])
        position = end + len(closer)
    parts.append(text[position:])
    return "".join(parts)


def _solution_text(text: str) -> str:
    """The prose of the solution: no marker lines, code, LaTeX or digits (digits are no letters)."""
    prose = drop_marker_lines(text)
    for opener, closer in (("```", "```"), ("$$", "$$"), ("\\(", "\\)"), ("\\[", "\\]")):
        prose = _remove_spans(prose, opener, closer)
    return _LATEX_COMMAND.sub(" ", _INLINE.sub(" ", prose))


def count_scripts(text: str) -> dict[str, int]:
    return {name: len(rx.sub("", text)) for name, rx in _NOT_SCRIPT.items()}


def detect(text: str, requested: str) -> tuple[LanguageStatus, JsonDict]:
    """Classify `text` (the visible response) against the requested language tag."""
    language = requested.split("-")[0].lower()
    counts = count_scripts(_solution_text(text))
    detail: JsonDict = {"requested": language, **counts}
    expected = _EXPECTED.get(language)
    if expected is None:
        detail["reason"] = "no_rule_for_language"
        return LanguageStatus.UNKNOWN, detail
    if sum(counts.values()) < MIN_LETTERS:
        detail["reason"] = "too_short"
        return LanguageStatus.UNKNOWN, detail
    units = {
        name: n / LATIN_PER_UNIT if name == "latin" else float(n) for name, n in counts.items()
    }
    total = sum(units.values())
    share = sum(units[name] for name in expected) / total
    detail["expected_share"] = round(share, 3)
    if (
        language == "ja"
        and counts["han"] > 0
        and counts["kana"] < KANA_MIN * (counts["kana"] + counts["han"])
    ):
        if units["han"] / total > 0.5:
            detail["reason"] = "han_without_kana"
            return LanguageStatus.UNKNOWN, detail
    if share >= COMPLIANT_MIN:
        return LanguageStatus.COMPLIANT, detail
    if share < MISMATCH_MAX:
        return LanguageStatus.MISMATCH, detail
    return LanguageStatus.MIXED, detail
