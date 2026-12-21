from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from conftest import MakeItemDict, WriteDataset
from prism.config import RunConfig
from prism.dataset import DatasetError, load_dataset, select_items

Mutation = Callable[[dict[str, Any]], None]

CHOICES = {
    "ko": {"A": "가", "B": "나"},
    "en": {"A": "one", "B": "two"},
    "ja": {"A": "ア", "B": "イ"},
}


def _mc(d: dict[str, Any]) -> None:
    d["answer"] = {"type": "multiple_choice", "value": "B"}
    d["choices"] = copy.deepcopy(CHOICES)


def _set(path: str, value: Any) -> Mutation:
    def apply(d: dict[str, Any]) -> None:
        target = d
        *parents, last = path.split(".")
        for key in parents:
            target = target[key]
        target[last] = value

    return apply


def _drop(path: str) -> Mutation:
    def apply(d: dict[str, Any]) -> None:
        target = d
        *parents, last = path.split(".")
        for key in parents:
            target = target[key]
        del target[last]

    return apply


def _all(*mutations: Mutation) -> Mutation:
    def apply(d: dict[str, Any]) -> None:
        for m in mutations:
            m(d)

    return apply


def _mc_with(path: str, value: Any) -> Mutation:
    return _all(_mc, _set(path, value))


INVALID_ITEMS: list[tuple[str, Mutation, str]] = [
    ("unknown field", _set("surprise", 1), "surprise: Extra inputs"),
    ("unknown nested field", _set("source.surprise", 1), "source.surprise"),
    ("absent answer", _drop("answer"), "answer: Field required"),
    ("blank prompt", _set("prompts.en", "   "), "blank prompt for 'en'"),
    ("empty prompts", _set("prompts", {}), "no prompts"),
    ("bad category", _set("category", "history"), "category"),
    ("bad difficulty", _set("difficulty", "trivial"), "difficulty"),
    ("bad item id", _set("id", "has space"), "invalid id"),
    (
        "bad language tag",
        _all(
            _set("prompts.k", "x"),
            _set("translations.k", {"status": "independent", "review_status": "draft"}),
        ),
        "invalid language tag",
    ),
    (
        "underscore tag",
        _all(
            _set("prompts.ko_KR", "x"),
            _set("translations.ko_KR", {"status": "independent", "review_status": "draft"}),
        ),
        "invalid language tag",
    ),
    ("bad origin tag", _set("origin_language", "korean!"), "invalid origin_language"),
    ("bool as integer", _set("answer", {"type": "integer", "value": True}), "answer"),
    ("string as integer", _set("answer", {"type": "integer", "value": "12"}), "answer"),
    ("float as integer", _set("answer", {"type": "integer", "value": 1.5}), "answer"),
    ("decimal exponent", _set("answer", {"type": "decimal", "value": "1e5"}), "invalid decimal"),
    ("decimal blank", _set("answer", {"type": "decimal", "value": " 1"}), "invalid decimal"),
    ("decimal comma", _set("answer", {"type": "decimal", "value": "1,5"}), "invalid decimal"),
    ("decimal number not string", _set("answer", {"type": "decimal", "value": 1.5}), "answer"),
    ("decimal too long", _set("answer", {"type": "decimal", "value": "9" * 70}), "invalid decimal"),
    (
        "negative tolerance",
        _set("answer", {"type": "decimal", "value": "1.5", "tolerance": "-0.1"}),
        "negative tolerance",
    ),
    (
        "bad tolerance",
        _set("answer", {"type": "decimal", "value": "1.5", "tolerance": "x"}),
        "invalid tolerance",
    ),
    ("zero denominator", _set("answer", {"type": "fraction", "value": "3/0"}), "zero denominator"),
    (
        "fraction without slash",
        _set("answer", {"type": "fraction", "value": "3"}),
        "invalid fraction",
    ),
    (
        "fraction decimal",
        _set("answer", {"type": "fraction", "value": "1.5/2"}),
        "invalid fraction",
    ),
    ("unknown answer type", _set("answer", {"type": "essay", "value": "x"}), "answer"),
    (
        "bad unit language",
        _set("answer", {"type": "integer", "value": 1, "accepted_units": {"k": ["m"]}}),
        "accepted_units",
    ),
    (
        "blank unit",
        _set("answer", {"type": "integer", "value": 1, "accepted_units": {"en": [" "]}}),
        "accepted_units",
    ),
    (
        "unit language without prompt",
        _set("answer", {"type": "integer", "value": 1, "accepted_units": {"fr": ["m"]}}),
        "accepted_units for 'fr'",
    ),
    (
        "short text without accepted",
        _set("answer", {"type": "short_text", "accepted": {}}),
        "needs accepted forms",
    ),
    (
        "short text missing language",
        _set("answer", {"type": "short_text", "accepted": {"en": ["a"], "ko": ["가"]}}),
        "no accepted forms for language 'ja'",
    ),
    (
        "short text blank form",
        _set(
            "answer", {"type": "short_text", "accepted": {"en": [""], "ko": ["가"], "ja": ["ア"]}}
        ),
        "non-empty list of non-blank",
    ),
    (
        "bad answer label",
        _mc_with("answer", {"type": "multiple_choice", "value": "b"}),
        "invalid choice label",
    ),
    (
        "answer label not in choices",
        _mc_with("answer", {"type": "multiple_choice", "value": "C"}),
        "not in choices",
    ),
    ("choices missing", _all(_mc, _set("choices", None)), "needs choices"),
    ("choices on a number", _set("choices", CHOICES), "only allowed for multiple_choice"),
    (
        "bad choice label",
        _all(
            _mc,
            _set(
                "choices",
                {
                    "ko": {"A": "가", "b": "나"},
                    "en": {"A": "one", "b": "two"},
                    "ja": {"A": "ア", "b": "イ"},
                },
            ),
        ),
        "invalid label",
    ),
    (
        "choice set differs",
        _all(_mc, _set("choices.ja", {"A": "ア", "B": "イ", "C": "ウ"})),
        "differ in set or order",
    ),
    (
        "choice order differs",
        _all(_mc, _set("choices.ja", {"B": "イ", "A": "ア"})),
        "differ in set or order",
    ),
    ("choice language missing", _all(_mc, _drop("choices.ja")), "exactly the prompt languages"),
    (
        "single choice",
        _all(_mc, _set("choices", {"ko": {"B": "나"}, "en": {"B": "two"}, "ja": {"B": "イ"}})),
        "at least two",
    ),
    ("blank choice", _all(_mc, _set("choices.en.B", " ")), "is blank"),
    (
        "no translations metadata for a prompt",
        _drop("translations.ja"),
        "no translations metadata for prompt language 'ja'",
    ),
    (
        "metadata without prompt",
        _set("translations.fr", {"status": "independent", "review_status": "draft"}),
        "without a prompt",
    ),
    (
        "two originals",
        _all(
            _set("origin_language", "ko"),
            _set("translations.ko.status", "original"),
            _set("translations.en.status", "original"),
        ),
        "more than one original",
    ),
    (
        "original disagrees with origin",
        _all(_set("origin_language", "ko"), _set("translations.en.status", "original")),
        "disagrees with origin_language",
    ),
    (
        "origin und with an original",
        _set("translations.en.status", "original"),
        "'und' cannot have an original",
    ),
    ("bad translation status", _set("translations.en.status", "machine"), "translations.en.status"),
    (
        "benchmark without license",
        _set("source", {"kind": "benchmark", "reference": "url", "revision": "1"}),
        "benchmark source requires",
    ),
    (
        "synthetic kind but flag false",
        _set("synthetic", False),
        "source.kind is synthetic but synthetic is false",
    ),
    ("rejected without reason", _set("review_status", "rejected"), "needs an exclusion_reason"),
    ("bad review status", _set("review_status", "approved"), "review_status"),
]


@pytest.mark.parametrize(
    ("name", "mutate", "expected"), INVALID_ITEMS, ids=[c[0] for c in INVALID_ITEMS]
)
def test_invalid_item_is_reported_with_line_number(
    name: str,
    mutate: Mutation,
    expected: str,
    item_dict: MakeItemDict,
    write_dataset: WriteDataset,
) -> None:
    good = item_dict(id="ok-1")
    bad = item_dict(id="bad-1")
    mutate(bad)
    with pytest.raises(DatasetError) as caught:
        load_dataset(write_dataset([good, bad]))
    problems = caught.value.problems
    assert any(p.startswith("line 2:") and expected in p for p in problems), problems
    assert not any(p.startswith("line 1:") for p in problems)


def test_valid_variants_load(item_dict: MakeItemDict, write_dataset: WriteDataset) -> None:
    mc = item_dict(id="mc-1")
    _mc(mc)
    decimal = item_dict(
        id="dec-1", answer={"type": "decimal", "value": "-3.14", "tolerance": "0.01"}
    )
    fraction = item_dict(id="fr-1", answer={"type": "fraction", "value": "-3/4"})
    text = item_dict(
        id="tx-1",
        answer={"type": "short_text", "accepted": {"ko": ["가"], "en": ["a", "A"], "ja": ["ア"]}},
    )
    original = item_dict(id="or-1", origin_language="ko")
    original["translations"]["ko"]["status"] = "original"
    original["translations"]["en"]["status"] = "translated"
    regional = item_dict(id="rg-1")
    regional["prompts"]["pt-BR"] = "x"
    regional["translations"]["pt-BR"] = {"status": "independent", "review_status": "draft"}
    dataset = load_dataset(write_dataset([mc, decimal, fraction, text, original, regional]))
    assert [i.id for i in dataset.items] == ["mc-1", "dec-1", "fr-1", "tx-1", "or-1", "rg-1"]


def test_duplicate_ids_are_reported(item_dict: MakeItemDict, write_dataset: WriteDataset) -> None:
    with pytest.raises(DatasetError) as caught:
        load_dataset(write_dataset([item_dict(id="x"), item_dict(id="y"), item_dict(id="x")]))
    assert any(
        "line 3" in p and "duplicate id 'x'" in p and "line 1" in p for p in caught.value.problems
    )


def test_problems_are_collected_not_first_only(
    item_dict: MakeItemDict, write_dataset: WriteDataset
) -> None:
    a = item_dict(id="a", prompts={"ko": " ", "en": "e", "ja": "j"})
    b = item_dict(id="b", answer={"type": "fraction", "value": "1/0"})
    with pytest.raises(DatasetError) as caught:
        load_dataset(write_dataset([a, b]))
    text = "\n".join(caught.value.problems)
    assert "line 1" in text
    assert "line 2" in text


RAW_LINES = [
    ("duplicate key", '{"id": "a", "id": "b"}', "duplicate object key 'id'"),
    ("NaN", '{"id": "a", "x": NaN}', "NaN is not valid JSON"),
    ("Infinity", '{"id": "a", "x": Infinity}', "Infinity is not valid JSON"),
    ("not json", "{oops", "invalid JSON"),
    ("not an object", "[1, 2]", "line 1"),
    ("blank line", "   ", "blank line"),
]


@pytest.mark.parametrize(("name", "line", "expected"), RAW_LINES, ids=[c[0] for c in RAW_LINES])
def test_strict_json_lines(
    name: str, line: str, expected: str, item_dict: MakeItemDict, write_dataset: WriteDataset
) -> None:
    with pytest.raises(DatasetError) as caught:
        load_dataset(write_dataset([line]))
    assert any(expected in p and p.startswith("line 1:") for p in caught.value.problems)


def test_nested_duplicate_key_is_rejected(
    write_dataset: WriteDataset, item_dict: MakeItemDict
) -> None:
    line = json.dumps(item_dict()).replace('"value": 47', '"value": 47, "value": 48')
    with pytest.raises(DatasetError) as caught:
        load_dataset(write_dataset([line]))
    assert any("duplicate object key 'value'" in p for p in caught.value.problems)


def test_line_separator_inside_a_string_is_not_a_line_break(
    item_dict: MakeItemDict, write_dataset: WriteDataset
) -> None:
    item = item_dict()
    item["prompts"]["en"] = "a\u2028b"
    line = json.dumps(item, ensure_ascii=False)
    assert "\u2028" in line
    assert load_dataset(write_dataset([line])).items[0].prompts["en"] == "a\u2028b"


def test_manifest_checks(item_dict: MakeItemDict, write_dataset: WriteDataset) -> None:
    item = item_dict()
    with pytest.raises(DatasetError, match="sha256 mismatch"):
        load_dataset(write_dataset([item], sha256="0" * 64))
    with pytest.raises(DatasetError, match="item_count mismatch"):
        load_dataset(write_dataset([item], item_count=2))
    with pytest.raises(
        DatasetError, match="synthetic=True disagrees with manifest synthetic=False"
    ):
        load_dataset(write_dataset([item], synthetic=False))
    with pytest.raises(DatasetError, match="no prompt for 'fr'"):
        load_dataset(write_dataset([item], languages=["ko", "en", "ja", "fr"]))
    with pytest.raises(DatasetError, match="invalid language tags"):
        load_dataset(write_dataset([item], languages=["ko", "en!", "ja"]))
    with pytest.raises(DatasetError, match="unique"):
        load_dataset(write_dataset([item], languages=["ko", "ko"]))
    with pytest.raises(DatasetError, match="Extra inputs"):
        load_dataset(write_dataset([item], surprise=1))
    with pytest.raises(DatasetError, match="sha256 must be"):
        load_dataset(write_dataset([item], sha256="abc"))


def test_prompt_missing_for_a_manifest_language(
    item_dict: MakeItemDict, write_dataset: WriteDataset
) -> None:
    item = item_dict()
    del item["prompts"]["ja"]
    del item["translations"]["ja"]
    with pytest.raises(DatasetError, match="line 1: item 't-0001' has no prompt for 'ja'"):
        load_dataset(write_dataset([item]))


@pytest.mark.parametrize(
    "items_file",
    [
        "/etc/passwd",
        "../items.jsonl",
        "sub/../../items.jsonl",
        "~/x.jsonl",
        "..\\items.jsonl",
        "C:\\x.jsonl",
        "",
    ],
)
def test_items_file_must_stay_inside_the_manifest_folder(
    items_file: str, item_dict: MakeItemDict, write_dataset: WriteDataset
) -> None:
    with pytest.raises(DatasetError, match="relative path inside the manifest folder"):
        load_dataset(write_dataset([item_dict()], items_file=items_file))


def test_symlink_escape_is_rejected(
    tmp_path: Path, item_dict: MakeItemDict, write_dataset: WriteDataset
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    inner = tmp_path / "inner"
    inner.mkdir()
    (outside / "items.jsonl").write_text(json.dumps(item_dict()) + "\n", encoding="utf-8")
    (inner / "link.jsonl").symlink_to(outside / "items.jsonl")
    data = (outside / "items.jsonl").read_bytes()
    manifest = {
        "name": "t", "version": "1", "items_file": "link.jsonl",
        "sha256": hashlib.sha256(data).hexdigest(), "synthetic": True,
        "languages": ["ko", "en", "ja"], "item_count": 1, "description": "d",
    }  # fmt: skip
    (inner / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(DatasetError, match="escapes the manifest folder"):
        load_dataset(inner / "manifest.json")


def test_missing_and_broken_files(tmp_path: Path, write_dataset: WriteDataset) -> None:
    with pytest.raises(DatasetError, match="manifest"):
        load_dataset(tmp_path / "nope.json")
    path = write_dataset([])
    path.write_text('{"name": "a", "name": "b"}', encoding="utf-8")
    with pytest.raises(DatasetError, match="duplicate object key"):
        load_dataset(path)
    path = write_dataset(["x"])
    (path.parent / "items.jsonl").write_bytes(b"\xff\xfe")
    with pytest.raises(DatasetError, match="UTF-8"):
        load_dataset(path)


def test_sample_dataset(sample_manifest_path: Path) -> None:
    dataset = load_dataset(sample_manifest_path)
    raw = (sample_manifest_path.parent / "items.jsonl").read_bytes()
    assert dataset.sha256 == hashlib.sha256(raw).hexdigest() == dataset.manifest.sha256
    items = dataset.items
    assert len(items) == dataset.manifest.item_count == 10
    for category in ("math", "logic", "linguistic", "spatial", "commonsense"):
        assert sum(i.category == category for i in items) == 2
    assert {i.answer.type for i in items} == {
        "integer", "decimal", "fraction", "multiple_choice", "short_text",
    }  # fmt: skip
    assert len({i.difficulty for i in items}) >= 2
    assert dataset.manifest.synthetic
    assert dataset.manifest.languages == ["ko", "en", "ja"]
    for item in items:
        assert item.synthetic
        assert item.source.kind == "synthetic"
        assert item.review_status == "draft"
        assert "AI" in (item.source.ai_assistance or "")
        assert set(item.prompts) == {"ko", "en", "ja"}
        assert {t.review_status for t in item.translations.values()} == {"draft"}
    assert "never" in (sample_manifest_path.parent / "README.md").read_text("utf-8").lower()


# ---------------------------------------------------------------- selection


def _config(**overrides: Any) -> RunConfig:
    data: dict[str, Any] = {
        "name": "t",
        "stage": "pilot",
        "dataset": "d.json",
        "prompts": "p.yaml",
        "provider": {"kind": "openai_compatible"},
        "models": [{"id": "m"}],
        "repeats": 1,
        "run_seed": 1,
        "scheduler_seed": 2,
        "sampling": {"temperature": 0.4, "max_tokens": 100},
    }
    data.update(overrides)
    return RunConfig.model_validate(data)


def _dataset(items: list[dict[str, Any]], write_dataset: WriteDataset, **manifest: Any) -> Any:
    return load_dataset(write_dataset(items, **manifest))


@pytest.fixture
def mixed_dataset(item_dict: MakeItemDict, write_dataset: WriteDataset) -> Any:
    rejected = item_dict(
        id="rej", category="math", review_status="rejected", exclusion_reason="ambiguous"
    )
    return _dataset(
        [
            item_dict(id="m1", category="math", difficulty="easy"),
            item_dict(id="m2", category="math", difficulty="hard"),
            item_dict(id="l1", category="logic", difficulty="easy"),
            rejected,
        ],
        write_dataset,
    )


SELECTIONS: list[tuple[str, dict[str, Any], list[str]]] = [
    ("everything but rejected", {}, ["m1", "m2", "l1"]),
    ("category", {"categories": ["math"]}, ["m1", "m2"]),
    ("difficulty", {"difficulties": ["easy"]}, ["m1", "l1"]),
    ("ids", {"item_ids": ["l1", "m2"]}, ["m2", "l1"]),  # dataset order, not request order
    ("combined", {"categories": ["math"], "difficulties": ["easy"]}, ["m1"]),
]


@pytest.mark.parametrize(
    ("name", "selection", "expected"), SELECTIONS, ids=[c[0] for c in SELECTIONS]
)
def test_selection(
    name: str, selection: dict[str, Any], expected: list[str], mixed_dataset: Any
) -> None:
    chosen = select_items(mixed_dataset, _config(selection=selection))
    assert [i.id for i in chosen] == expected


SELECTION_ERRORS: list[tuple[str, dict[str, Any], str]] = [
    ("unknown id", {"item_ids": ["zzz"]}, "unknown item id 'zzz'"),
    ("unknown category", {"categories": ["spatial"]}, "unknown category 'spatial'"),
    ("unknown difficulty", {"difficulties": ["medium"]}, "unknown difficulty 'medium'"),
    ("rejected by id", {"item_ids": ["rej"]}, "rejected and cannot be selected"),
    ("empty selection", {"categories": ["logic"], "difficulties": ["hard"]}, "matches no items"),
]


@pytest.mark.parametrize(
    ("name", "selection", "expected"), SELECTION_ERRORS, ids=[c[0] for c in SELECTION_ERRORS]
)
def test_selection_errors(
    name: str, selection: dict[str, Any], expected: str, mixed_dataset: Any
) -> None:
    with pytest.raises(DatasetError, match=expected):
        select_items(mixed_dataset, _config(selection=selection))


def test_rejected_item_is_never_selected_in_any_stage(mixed_dataset: Any) -> None:
    for stage_kwargs in ({}, {"stage": "exploratory"}):
        chosen = select_items(mixed_dataset, _config(**stage_kwargs))
        assert "rej" not in [i.id for i in chosen]


def test_language_outside_the_manifest_is_an_error(mixed_dataset: Any) -> None:
    with pytest.raises(DatasetError, match="language 'fr' is not in the dataset manifest"):
        select_items(mixed_dataset, _config(languages=["ko", "fr"]))


def test_translation_rules_in_every_stage(
    item_dict: MakeItemDict, write_dataset: WriteDataset
) -> None:
    item = item_dict()
    item["translations"]["ja"]["review_status"] = "rejected"
    dataset = _dataset([item], write_dataset)
    with pytest.raises(DatasetError, match="translation 'ja' is rejected"):
        select_items(dataset, _config())
    assert [i.id for i in select_items(dataset, _config(languages=["ko", "en"]))] == ["t-0001"]


def _reviewed(item_dict: MakeItemDict, **overrides: Any) -> dict[str, Any]:
    item = item_dict(
        source={"kind": "original"}, synthetic=False, review_status="reviewed", **overrides
    )
    for translation in item["translations"].values():
        translation["review_status"] = "reviewed"
    return item


def _main_config(**overrides: Any) -> RunConfig:
    sampling = {"temperature": 0.4, "max_tokens": 100, "top_p": 0.9, "top_k": 40}
    return _config(stage="main", sampling=sampling, **overrides)


def test_main_stage_rules(item_dict: MakeItemDict, write_dataset: WriteDataset) -> None:
    ok = _dataset([_reviewed(item_dict)], write_dataset, synthetic=False)
    assert [i.id for i in select_items(ok, _main_config())] == ["t-0001"]

    synthetic = _dataset([item_dict()], write_dataset)
    with pytest.raises(DatasetError, match="non-synthetic dataset"):
        select_items(synthetic, _main_config())

    draft_item = _reviewed(item_dict)
    draft_item["review_status"] = "draft"
    dataset = _dataset([draft_item], write_dataset, synthetic=False)
    with pytest.raises(DatasetError, match="'main' needs reviewed"):
        select_items(dataset, _main_config())

    draft_translation = _reviewed(item_dict)
    draft_translation["translations"]["en"]["review_status"] = "draft"
    dataset = _dataset([draft_translation], write_dataset, synthetic=False)
    with pytest.raises(DatasetError, match="translation 'en' is draft"):
        select_items(dataset, _main_config())
    # other stages accept the same draft translation
    assert select_items(dataset, _config())
