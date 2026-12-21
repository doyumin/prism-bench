"""Extract a FINAL value or, for complete responses without a marker, a LaTeX box.

Everything here runs in time linear in the input: marker detection is one anchored regex per line
with possessive repeats (no backtracking), and value cleaning works on at most `SCAN_LIMIT`
characters. Nothing is evaluated.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from prism.types import FormatStatus

SCAN_LIMIT = 1000  # a value longer than this cannot be an answer; it is cut before cleaning

_THINK_TAG = re.compile(r"<(/?)think>", re.IGNORECASE)
_LINE_BREAKS = re.compile(r"\r\n|[\r\x0b\x0c\x1c-\x1e\x85  ]")

# A marker is `FINAL` + `:` at the start of a line, after optional decoration. Possessive repeats
# keep the match linear. After NFKC only these horizontal spaces remain (U+3000, NBSP -> " ").
_MARKER_LINE = re.compile(
    r"^(?P<prefix>(?:[ \t*_`#>~|•$-]++|\\\(|\\\[|\\(?:textbf|text|mathbf|mathrm|boxed)\{)*+)"
    r"final(?:[ \t*_`~|$}])*+:",
    re.IGNORECASE | re.MULTILINE,
)
_MARKER_LINE_FULL = re.compile(_MARKER_LINE.pattern + r"[^\n]*", _MARKER_LINE.flags)
_TRAILING_PUNCT = ".。,;!"
_MARKDOWN = " \t*_`~|"
_WRAPPERS = ("\\boxed", "\\textbf", "\\text", "\\mathbf", "\\mathrm")
_BOX_TOKENS = re.compile(r"\\boxed\{|\\[\\{}]|[{}]")
_BOX_WRAPPER = re.compile(r"\\(?:textbf|text|mathbf|mathrm)\{")
_BOX_SPACING = re.compile(r"\\[ \t,;:!]|\\(?:qquad|quad)(?![A-Za-z])")
_BOX_CONNECTOR = re.compile(
    r"[\s$\\,;:、，；&+()[\]]*+"
    r"(?:(?:text\{\s*)?(?:and|or|및|또는|와|과|と|または)(?:\s*\})?"
    r"[\s$\\,;:、，；&+()[\]]*+)?"
    r"(?:[A-Za-z]\s*=\s*)?",
    re.IGNORECASE,
)
_QUOTES = {'"': '"', "'": "'", "“": "”", "‘": "’", "「": "」", "『": "』"}


@dataclass(frozen=True, slots=True)
class Extraction:
    status: FormatStatus
    value: str | None  # cleaned answer (NFKC) when available
    marker_count: int
    numeral_hazard: bool  # raw marker line has superscripts, circled digits or vulgar fractions
    raw_line: str = ""  # the marker line as written, before NFKC (for review)
    issue: str | None = None


def split_think(content: str) -> tuple[str, bool]:
    """Drop everything up to the last `</think>`. An unclosed `<think>` leaves no answer."""
    cut = 0
    unclosed = False
    for match in _THINK_TAG.finditer(content):
        if match.group(1):
            cut = match.end()
            unclosed = False
        else:
            unclosed = True
    return ("", True) if unclosed else (content[cut:], False)


def normalise(text: str) -> str:
    """NFKC on a copy, one line break convention, `⁄` as `/`."""
    folded = unicodedata.normalize("NFKC", _LINE_BREAKS.sub("\n", text))
    return folded.replace("⁄", "/")


def drop_marker_lines(text: str) -> str:
    """Remove marker lines (used before language detection). Input is normalised first."""
    return _MARKER_LINE_FULL.sub("", normalise(text))


def _balanced(text: str) -> bool:
    depth = 0
    for char in text:
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def clean_value(rest: str, prefix: str) -> str:
    """Strip markdown/LaTeX decoration and one trailing sentence period from a marker's value.

    `prefix` is the decoration that stood before the marker; its closers are removed at the end.
    A currency sign is not decoration: `$12` stays, `$12$` becomes `12`.
    """
    dollar = "$" in prefix
    parens = "\\(" in prefix
    brackets = "\\[" in prefix
    braces = min(prefix.count("{"), 8)
    text = rest.strip()[:SCAN_LIMIT]
    for _ in range(32):
        before = text
        text = text.strip(_MARKDOWN).rstrip(_TRAILING_PUNCT + _MARKDOWN)
        if dollar:
            text = text.rstrip("$ ")
        if parens and text.endswith("\\)"):
            text = text[:-2].rstrip()
        if brackets and text.endswith("\\]"):
            text = text[:-2].rstrip()
        while braces and text.endswith("}") and text.count("}") > text.count("{"):
            text = text[:-1].rstrip()
            braces -= 1
        if len(text) >= 2 and text[0] == "$" and text[-1] == "$":
            text = text[1:-1].strip()
        for opener, closer in (("\\(", "\\)"), ("\\[", "\\]")):
            if len(text) >= 4 and text.startswith(opener) and text.endswith(closer):
                text = text[2:-2].strip()
        for wrapper in _WRAPPERS:
            if text.startswith(wrapper + "{") and text.endswith("}"):
                inner = text[len(wrapper) + 1 : -1]
                if _balanced(inner):
                    text = inner.strip()
        if len(text) >= 2 and _QUOTES.get(text[0]) == text[-1]:
            text = text[1:-1].strip()
        if text == before:
            break
    return text


def extract_final(visible: str, *, allow_continuation: bool = True) -> Extraction:
    """Locate the last marker in the visible response and report the format status.

    `ok` needs the raw last nonempty line to be exactly `FINAL: value` (ASCII, upper case, one
    space, nothing stripped from the value). `FINAL:12`, `Final: 12`, full-width forms and wrapped
    values are decorated. A blank marker can take the next nonempty line as its value.
    """
    raw_lines = _LINE_BREAKS.sub("\n", visible).split("\n")
    text = normalise(visible)
    matches = list(_MARKER_LINE.finditer(text))
    if not matches:
        return Extraction(FormatStatus.MISSING, None, 0, False)
    last = matches[-1]
    end = text.find("\n", last.end())
    line_end = len(text) if end < 0 else end
    tail = text[last.end() : line_end]
    value = clean_value(tail, last.group("prefix"))
    on_last_line = not text[line_end:].strip()

    index = text.count("\n", 0, last.start())
    raw_line = raw_lines[index].rstrip() if index < len(raw_lines) else ""
    if allow_continuation and not value and (last.group("prefix") or not tail.strip()):
        for next_line in raw_lines[index + 1 :]:
            if next_line.strip():
                next_value = clean_value(normalise(next_line), "")
                if next_value:
                    hazard = any(unicodedata.category(c) == "No" for c in next_line)
                    return Extraction(
                        FormatStatus.NEXT_LINE, next_value, len(matches), hazard, next_line.strip()
                    )
                break
    hazard = any(unicodedata.category(c) == "No" for c in raw_line[: SCAN_LIMIT + 200])
    exact = (
        text.count("\n") + 1 == len(raw_lines)
        and raw_line.startswith("FINAL: ")
        and not raw_line[7:8].isspace()
        and normalise(raw_line) == raw_line
        and value == raw_line[7:]
    )
    if not value:
        status = FormatStatus.MALFORMED
    elif len(matches) > 1:
        status = FormatStatus.MULTIPLE_MARKERS
    elif not on_last_line:
        status = FormatStatus.NOT_LAST_LINE
    else:
        status = FormatStatus.OK if exact else FormatStatus.DECORATED
    return Extraction(status, value, len(matches), hazard, raw_line.strip())


def _clean_box(raw: str) -> str:
    value = _BOX_SPACING.sub(" ", normalise(raw)).strip()
    while value:
        if value.startswith("$") and value.endswith("$") and len(value) >= 2:
            value = value[1:-1].strip()
            continue
        wrapper = _BOX_WRAPPER.match(value)
        if wrapper and value.endswith("}") and _balanced(value[wrapper.end() : -1]):
            value = value[wrapper.end() : -1].strip()
            continue
        break
    return value


def extract_boxed(visible: str) -> Extraction | None:
    """Scan balanced boxes in visible text and decline a cluster of different answers."""
    status = FormatStatus.BOXED_FALLBACK
    depth = start = end = 0
    raw = value = ""
    joint = nested = False
    for token in _BOX_TOKENS.finditer(visible):
        symbol = token.group()
        if symbol == r"\boxed{":
            if depth:
                nested = True
            else:
                start = token.end()
            depth += 1
        elif depth and symbol == "{":
            depth += 1
        elif depth and symbol == "}":
            depth -= 1
            if depth:
                continue
            candidate = visible[start : token.start()]
            cleaned = _clean_box(candidate) if len(candidate) <= SCAN_LIMIT else candidate
            gap = visible[end : start - len(r"\boxed{")]
            # Boxes on one line, or across lines separated only by a connector,
            # can represent components of a single answer.
            linked = end > 0 and (
                ("\n" not in gap and not _LINE_BREAKS.search(gap))
                or _BOX_CONNECTOR.fullmatch(gap) is not None
            )
            joint = nested or (linked and (joint or cleaned != value))
            nested = False
            raw, value, end = candidate, cleaned, token.end()
    if depth:
        return Extraction(status, None, 0, False, issue="boxed_unbalanced")
    if not end:
        return None
    if joint or not value:
        issue = "boxed_ambiguous" if joint else "boxed_empty"
        return Extraction(status, None, 0, False, issue=issue)
    hazard = any(unicodedata.category(c) == "No" for c in raw)
    return Extraction(status, value, 0, hazard, raw)
