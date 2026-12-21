"""Dataset schema, strict loading and selection.

Every problem found while loading is collected and raised together as one `DatasetError`.
Nothing here executes dataset content.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Annotated, Any, Literal, NoReturn

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from prism.config import RunConfig
from prism.types import Stage

Category = Literal["math", "logic", "linguistic", "spatial", "commonsense"]
Difficulty = Literal["easy", "medium", "hard"]
ReviewStatus = Literal["draft", "reviewed", "rejected"]

MAX_NUMBER_CHARS = 64  # numeric literals longer than this are rejected (huge-int guard)

_LANG_RE = re.compile(r"[A-Za-z]{2,3}(?:-[A-Za-z0-9]{1,8})*")
_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_SHA_RE = re.compile(r"[0-9a-f]{64}")
_DECIMAL_RE = re.compile(r"-?[0-9]+(?:\.[0-9]+)?")
_TOLERANCE_RE = re.compile(r"[0-9]+(?:\.[0-9]+)?")
_FRACTION_RE = re.compile(r"(-?[0-9]+)/([0-9]+)")
_LABEL_RE = re.compile(r"[A-Z]")


class DatasetError(Exception):
    """All problems found in a dataset, each one a human-readable line."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = list(problems)
        super().__init__("\n".join(self.problems))


class Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


def is_language_tag(tag: str, *, allow_und: bool = False) -> bool:
    """Well-formed BCP 47-like tag: 2-3 letter language, then `-` subtags of 1-8 letters/digits."""
    if tag == "und":
        return allow_und
    return _LANG_RE.fullmatch(tag) is not None


def _fail(message: str) -> NoReturn:
    raise ValueError(message)


def _check_langs(keys: list[str] | set[str], what: str) -> None:
    bad = sorted(k for k in keys if not is_language_tag(k))
    if bad:
        _fail(f"{what}: invalid language tag {bad}")


def _check_units(units: dict[str, list[str]]) -> dict[str, list[str]]:
    _check_langs(set(units), "accepted_units")
    for lang, values in units.items():
        if not values or any(not v.strip() for v in values):
            _fail(f"accepted_units[{lang}] must be a non-empty list of non-blank strings")
    return units


class IntegerAnswer(Strict):
    type: Literal["integer"]
    value: int
    accepted_units: dict[str, list[str]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _units(self) -> IntegerAnswer:
        _check_units(self.accepted_units)
        if len(str(abs(self.value))) > MAX_NUMBER_CHARS:
            _fail("integer value is too long")
        return self


class DecimalAnswer(Strict):
    type: Literal["decimal"]
    value: str
    tolerance: str | None = None
    accepted_units: dict[str, list[str]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> DecimalAnswer:
        _check_units(self.accepted_units)
        if len(self.value) > MAX_NUMBER_CHARS or not _DECIMAL_RE.fullmatch(self.value):
            _fail(f"invalid decimal value {self.value!r}")
        if self.tolerance is not None:
            if self.tolerance.startswith("-"):
                _fail("negative tolerance")
            if len(self.tolerance) > MAX_NUMBER_CHARS or not _TOLERANCE_RE.fullmatch(
                self.tolerance
            ):
                _fail(f"invalid tolerance {self.tolerance!r}")
        return self


class FractionAnswer(Strict):
    type: Literal["fraction"]
    value: str
    accepted_units: dict[str, list[str]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> FractionAnswer:
        _check_units(self.accepted_units)
        match = _FRACTION_RE.fullmatch(self.value) if len(self.value) <= MAX_NUMBER_CHARS else None
        if match is None:
            _fail(f"invalid fraction value {self.value!r}")
        if int(match.group(2)) == 0:
            _fail("fraction with zero denominator")
        return self


class MultipleChoiceAnswer(Strict):
    type: Literal["multiple_choice"]
    value: str

    @model_validator(mode="after")
    def _check(self) -> MultipleChoiceAnswer:
        if not _LABEL_RE.fullmatch(self.value):
            _fail(f"invalid choice label {self.value!r}")
        return self


class ShortTextAnswer(Strict):
    type: Literal["short_text"]
    accepted: dict[str, list[str]]

    @model_validator(mode="after")
    def _check(self) -> ShortTextAnswer:
        if not self.accepted:
            _fail("short_text answer needs accepted forms")
        _check_langs(set(self.accepted), "accepted")
        for lang, forms in self.accepted.items():
            if not forms or any(not f.strip() for f in forms):
                _fail(f"accepted[{lang}] must be a non-empty list of non-blank strings")
        return self


Answer = Annotated[
    IntegerAnswer | DecimalAnswer | FractionAnswer | MultipleChoiceAnswer | ShortTextAnswer,
    Field(discriminator="type"),
]


class Source(Strict):
    kind: Literal["original", "benchmark", "synthetic"]
    reference: str | None = None
    license: str | None = None
    revision: str | None = None
    ai_assistance: str | None = None

    @model_validator(mode="after")
    def _benchmark(self) -> Source:
        if self.kind == "benchmark":
            missing = [
                name
                for name in ("reference", "license", "revision")
                if not (getattr(self, name) or "").strip()
            ]
            if missing:
                _fail(f"benchmark source requires {missing}")
        return self


class Translation(Strict):
    status: Literal["original", "translated", "independent"]
    review_status: ReviewStatus
    provenance: str | None = None
    reviewer: str | None = None


class Item(Strict):
    id: str
    item_group: str
    category: Category
    subcategory: str | None = None
    difficulty: Difficulty
    difficulty_rationale: str | None = None
    origin_language: str  # a language tag, or "und" for language-neutral items
    source: Source
    prompts: dict[str, str]
    choices: dict[str, dict[str, str]] | None = None
    answer: Answer
    translations: dict[str, Translation]
    review_status: ReviewStatus
    synthetic: bool
    tags: list[str] = Field(default_factory=list)
    exclusion_reason: str | None = None

    @model_validator(mode="after")
    def _check(self) -> Item:
        problems: list[str] = []
        self._check_basic(problems)
        self._check_languages(problems)
        self._check_choices(problems)
        self._check_answer_languages(problems)
        if problems:
            _fail("; ".join(problems))
        return self

    def _check_basic(self, problems: list[str]) -> None:
        if not _ID_RE.fullmatch(self.id):
            problems.append(f"invalid id {self.id!r}")
        if not self.item_group.strip():
            problems.append("blank item_group")
        if any(not t.strip() for t in self.tags):
            problems.append("blank tag")
        if self.source.kind == "synthetic" and not self.synthetic:
            problems.append("source.kind is synthetic but synthetic is false")
        if self.review_status == "rejected" and not (self.exclusion_reason or "").strip():
            problems.append("a rejected item needs an exclusion_reason")

    def _check_languages(self, problems: list[str]) -> None:
        if not is_language_tag(self.origin_language, allow_und=True):
            problems.append(f"invalid origin_language {self.origin_language!r}")
        if not self.prompts:
            problems.append("no prompts")
        for lang, text in self.prompts.items():
            if not is_language_tag(lang):
                problems.append(f"prompts: invalid language tag {lang!r}")
            if not text.strip():
                problems.append(f"blank prompt for {lang!r}")
        for lang in sorted(self.prompts.keys() - self.translations.keys()):
            problems.append(f"no translations metadata for prompt language {lang!r}")
        for lang in sorted(self.translations.keys() - self.prompts.keys()):
            problems.append(f"translations metadata for {lang!r} without a prompt")
        originals = [lang for lang, t in self.translations.items() if t.status == "original"]
        if len(originals) > 1:
            problems.append(f"more than one original translation {sorted(originals)}")
        elif self.origin_language == "und" and originals:
            problems.append("origin_language 'und' cannot have an original translation")
        elif originals and originals[0] != self.origin_language:
            problems.append(
                f"original translation {originals[0]!r} disagrees with "
                f"origin_language {self.origin_language!r}"
            )

    def _check_choices(self, problems: list[str]) -> None:
        answer = self.answer
        if not isinstance(answer, MultipleChoiceAnswer):
            if self.choices is not None:
                problems.append("choices are only allowed for multiple_choice answers")
            return
        if not self.choices:
            problems.append("multiple_choice answer needs choices")
            return
        if set(self.choices) != set(self.prompts):
            problems.append("choices must exist for exactly the prompt languages")
        orders = {tuple(per_lang) for per_lang in self.choices.values()}
        if len(orders) > 1:
            problems.append("choice labels differ in set or order between languages")
        for lang, per_lang in self.choices.items():
            if len(per_lang) < 2:
                problems.append(f"choices[{lang}] needs at least two choices")
            for label, text in per_lang.items():
                if not _LABEL_RE.fullmatch(label):
                    problems.append(f"choices[{lang}]: invalid label {label!r}")
                if not text.strip():
                    problems.append(f"choices[{lang}][{label}] is blank")
            if answer.value not in per_lang:
                problems.append(f"answer label {answer.value!r} not in choices[{lang}]")

    def _check_answer_languages(self, problems: list[str]) -> None:
        answer = self.answer
        if isinstance(answer, ShortTextAnswer):
            for lang in sorted(self.prompts.keys() - answer.accepted.keys()):
                problems.append(f"no accepted forms for language {lang!r}")
            for lang in sorted(answer.accepted.keys() - self.prompts.keys()):
                problems.append(f"accepted forms for {lang!r} without a prompt")
        elif not isinstance(answer, MultipleChoiceAnswer):
            for lang in sorted(answer.accepted_units.keys() - self.prompts.keys()):
                problems.append(f"accepted_units for {lang!r} without a prompt")


class DatasetManifest(Strict):
    name: str
    version: str
    items_file: str
    sha256: str
    synthetic: bool
    languages: list[str]
    item_count: int
    description: str

    @model_validator(mode="after")
    def _check(self) -> DatasetManifest:
        problems: list[str] = []
        if not self.name.strip() or not self.version.strip():
            problems.append("blank name or version")
        if not _SHA_RE.fullmatch(self.sha256):
            problems.append("sha256 must be 64 lowercase hex characters")
        if self.item_count < 0:
            problems.append("negative item_count")
        if not self.languages or len(set(self.languages)) != len(self.languages):
            problems.append("languages must be non-empty and unique")
        bad = [lang for lang in self.languages if not is_language_tag(lang)]
        if bad:
            problems.append(f"invalid language tags {bad}")
        path = self.items_file
        if (
            not path
            or "\\" in path
            or PurePosixPath(path).is_absolute()
            or PureWindowsPath(path).is_absolute()
            or path.startswith("~")
            or ".." in PurePosixPath(path).parts
        ):
            problems.append("items_file must be a relative path inside the manifest folder")
        if problems:
            _fail("; ".join(problems))
        return self


@dataclass(frozen=True, slots=True)
class Dataset:
    manifest: DatasetManifest
    items: tuple[Item, ...]
    sha256: str  # of the exact JSONL bytes


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate object key {key!r}")
        result[key] = value
    return result


def _reject_constant(name: str) -> NoReturn:
    raise ValueError(f"{name} is not valid JSON")


def strict_json_loads(text: str) -> Any:
    """`json.loads` that rejects duplicate keys and NaN/Infinity."""
    return json.loads(text, object_pairs_hook=_reject_duplicates, parse_constant=_reject_constant)


def _describe(error: ValidationError) -> list[str]:
    out = []
    for err in error.errors():
        where = ".".join(str(p) for p in err["loc"])
        message = str(err["msg"]).removeprefix("Value error, ")
        out.append(f"{where}: {message}" if where else message)
    return out


def load_dataset(manifest_path: Path) -> Dataset:
    manifest_path = Path(manifest_path)
    try:
        raw_manifest = strict_json_loads(manifest_path.read_text("utf-8"))
        manifest = DatasetManifest.model_validate(raw_manifest)
    except (OSError, ValueError) as exc:  # ValidationError and JSON errors are ValueErrors
        detail = _describe(exc) if isinstance(exc, ValidationError) else [str(exc)]
        raise DatasetError([f"manifest {manifest_path}: {d}" for d in detail]) from exc
    base = manifest_path.resolve().parent
    items_path = (base / manifest.items_file).resolve()
    if not items_path.is_relative_to(base):
        raise DatasetError([f"items_file {manifest.items_file!r} escapes the manifest folder"])
    try:
        data = items_path.read_bytes()
    except OSError as exc:
        raise DatasetError([f"cannot read items_file {manifest.items_file!r}: {exc}"]) from exc

    problems: list[str] = []
    digest = hashlib.sha256(data).hexdigest()
    if digest != manifest.sha256:
        problems.append(f"sha256 mismatch: manifest {manifest.sha256}, items file {digest}")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DatasetError([*problems, f"items file is not valid UTF-8: {exc}"]) from exc

    items: list[Item] = []
    first_line: dict[str, int] = {}
    lines = text.split("\n")  # not splitlines(): U+2028 may appear inside JSON strings
    if lines and lines[-1] == "":
        lines.pop()
    for number, line in enumerate(lines, start=1):
        item = _parse_line(line, number, problems)
        if item is None:
            continue
        if item.id in first_line:
            problems.append(
                f"line {number}: duplicate id {item.id!r} (first on line {first_line[item.id]})"
            )
            continue
        first_line[item.id] = number
        items.append(item)
        _check_against_manifest(item, manifest, number, problems)
    if len(lines) != manifest.item_count:
        problems.append(f"item_count mismatch: manifest {manifest.item_count}, file {len(lines)}")
    if problems:
        raise DatasetError(problems)
    return Dataset(manifest=manifest, items=tuple(items), sha256=digest)


def _parse_line(line: str, number: int, problems: list[str]) -> Item | None:
    if not line.strip():
        problems.append(f"line {number}: blank line")
        return None
    try:
        raw = strict_json_loads(line)
    except ValueError as exc:
        problems.append(f"line {number}: invalid JSON: {exc}")
        return None
    try:
        return Item.model_validate(raw)
    except ValidationError as exc:
        problems.extend(f"line {number}: {d}" for d in _describe(exc))
        return None


def _check_against_manifest(
    item: Item, manifest: DatasetManifest, number: int, problems: list[str]
) -> None:
    if item.synthetic != manifest.synthetic:
        problems.append(
            f"line {number}: item {item.id!r} synthetic={item.synthetic} "
            f"disagrees with manifest synthetic={manifest.synthetic}"
        )
    for lang in manifest.languages:
        if lang not in item.prompts:
            problems.append(f"line {number}: item {item.id!r} has no prompt for {lang!r}")


def select_items(dataset: Dataset, config: RunConfig) -> list[Item]:
    """Apply the config's selection and the stage rules. Raises `DatasetError`."""
    problems: list[str] = []
    selection = config.selection
    known = {item.id: item for item in dataset.items}

    for lang in config.languages:
        if lang not in dataset.manifest.languages:
            problems.append(f"language {lang!r} is not in the dataset manifest")
    for wanted, present, label in (
        (selection.item_ids, set(known), "item id"),
        (selection.categories, {i.category for i in dataset.items}, "category"),
        (selection.difficulties, {i.difficulty for i in dataset.items}, "difficulty"),
    ):
        for value in wanted or ():
            if value not in present:
                problems.append(f"unknown {label} {value!r}")
    for item_id in selection.item_ids or ():
        if item_id in known and known[item_id].review_status == "rejected":
            problems.append(f"item {item_id!r} is rejected and cannot be selected")

    if config.stage is Stage.MAIN and (
        dataset.manifest.synthetic or any(i.synthetic for i in dataset.items)
    ):
        problems.append("stage 'main' requires a non-synthetic dataset")

    chosen = [
        item
        for item in dataset.items
        if item.review_status != "rejected"
        and (selection.item_ids is None or item.id in selection.item_ids)
        and (selection.categories is None or item.category in selection.categories)
        and (selection.difficulties is None or item.difficulty in selection.difficulties)
    ]
    if not chosen and not problems:
        problems.append("the selection matches no items")

    for item in chosen:
        if config.stage is Stage.MAIN and item.review_status != "reviewed":
            problems.append(f"item {item.id!r} is {item.review_status}, 'main' needs reviewed")
        for lang in config.languages:
            translation = item.translations.get(lang)
            if lang not in item.prompts or translation is None:
                problems.append(f"item {item.id!r}: missing translation for {lang!r}")
            elif translation.review_status == "rejected":
                problems.append(f"item {item.id!r}: translation {lang!r} is rejected")
            elif config.stage is Stage.MAIN and translation.review_status != "reviewed":
                problems.append(
                    f"item {item.id!r}: translation {lang!r} is {translation.review_status}, "
                    "'main' needs reviewed"
                )
    if problems:
        raise DatasetError(problems)
    return chosen
