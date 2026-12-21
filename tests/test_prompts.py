from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest
import yaml

from conftest import REPO_ROOT, MakeItem
from prism.dataset import load_dataset
from prism.prompts import ANSWER_TYPES, PromptError, PromptSet, load_prompts, render_messages

PROMPT_FILE = REPO_ROOT / "configs" / "prompts" / "v0.1-draft.yaml"

# SPEC section 5, copied by hand.
SPEC_SYSTEM = {
    "ko": "문제를 충분히 검토하고 한국어로 풀이하세요. "
    "마지막 줄에는 FINAL: 뒤에 최종 정답만 적으세요.",
    "en": "Solve the problem carefully and explain your solution in English. "
    "On the last line, write only your final answer after FINAL:.",
    "ja": "問題を十分に検討し、日本語で解き方を説明してください。"
    "最後の行に FINAL: に続けて最終的な答えだけを書いてください。",
}


@pytest.fixture
def prompt_set() -> PromptSet:
    return load_prompts(PROMPT_FILE)


def _write(tmp_path: Path, mutate: Any = None) -> Path:
    data = yaml.safe_load(PROMPT_FILE.read_text("utf-8"))
    if mutate:
        mutate(data)
    path = tmp_path / "p.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


def test_draft_file(prompt_set: PromptSet) -> None:
    assert prompt_set.status == "draft"
    assert prompt_set.version == "0.1-draft"
    assert prompt_set.system == SPEC_SYSTEM
    assert prompt_set.sha256 == hashlib.sha256(PROMPT_FILE.read_bytes()).hexdigest()
    assert set(prompt_set.answer_format) == set(ANSWER_TYPES)
    for per_lang in prompt_set.answer_format.values():
        assert set(per_lang) == {"ko", "en", "ja"}


def test_format_lines_do_not_hint(prompt_set: PromptSet) -> None:
    for per_lang in prompt_set.answer_format.values():
        for text in per_lang.values():
            assert not any(c.isdigit() for c in text)  # no example answers
    # every format line is one short sentence
    assert all(len(t) < 80 for p in prompt_set.answer_format.values() for t in p.values())


def test_every_sample_item_renders_two_messages(prompt_set: PromptSet) -> None:
    dataset = load_dataset(REPO_ROOT / "datasets" / "sample" / "manifest.json")
    for item in dataset.items:
        for lang in ("ko", "en", "ja"):
            messages = render_messages(prompt_set, item, lang)
            assert [m["role"] for m in messages] == ["system", "user"]
            assert set(messages[0]) == set(messages[1]) == {"role", "content"}
            assert messages[0]["content"] == SPEC_SYSTEM[lang]
            user = messages[1]["content"]
            assert user.startswith(item.prompts[lang])
            assert user.endswith(prompt_set.answer_format[item.answer.type][lang])
            if item.choices:
                assert prompt_set.choices_heading[lang] in user
                for label, text in item.choices[lang].items():
                    assert f"{label}. {text}" in user
            else:
                assert prompt_set.choices_heading[lang] not in user
            # the format line shows no accepted unit or answer
            tail = user[len(item.prompts[lang]) :]
            for forms in getattr(item.answer, "accepted_units", {}).values():
                assert not any(unit in tail for unit in forms if len(unit) > 1)


def test_exact_user_message_with_choices(prompt_set: PromptSet, make_item: MakeItem) -> None:
    item = make_item(
        answer={"type": "multiple_choice", "value": "B"},
        choices={
            "ko": {"A": "가", "B": "나"},
            "en": {"A": "one", "B": "two"},
            "ja": {"A": "ア", "B": "イ"},
        },
    )
    user = render_messages(prompt_set, item, "en")[1]["content"]
    assert user == (
        "question en\n\nChoices:\nA. one\nB. two\n\n"
        "The final answer must be the letter of one choice."
    )


def test_exact_user_message_without_choices(prompt_set: PromptSet, make_item: MakeItem) -> None:
    user = render_messages(prompt_set, make_item(), "ko")[1]["content"]
    assert user == "질문 ko\n\n최종 정답은 정수로 적으세요."


def test_render_is_pure(prompt_set: PromptSet, make_item: MakeItem) -> None:
    item = make_item()
    assert render_messages(prompt_set, item, "ja") == render_messages(prompt_set, item, "ja")


def test_render_errors(prompt_set: PromptSet, make_item: MakeItem) -> None:
    with pytest.raises(PromptError, match="no language 'fr'"):
        render_messages(prompt_set, make_item(), "fr")
    item = make_item()
    prompts = dict(item.prompts)
    del prompts["ja"]
    with pytest.raises(PromptError, match="no prompt for 'ja'"):
        render_messages(
            prompt_set,
            make_item(
                prompts=prompts,
                translations={k: v.model_dump() for k, v in item.translations.items() if k != "ja"},
            ),
            "ja",
        )


def _drop_answer_type(d: dict[str, Any]) -> None:
    del d["answer_format"]["decimal"]


def _drop_language(d: dict[str, Any]) -> None:
    del d["answer_format"]["integer"]["ja"]


def _no_marker(d: dict[str, Any]) -> None:
    d["system"]["en"] = "Solve it."


def _blank(d: dict[str, Any]) -> None:
    d["choices_heading"]["ko"] = " "


INVALID_FILES = [
    ("missing answer type", _drop_answer_type, "answer_format must define exactly"),
    ("missing language", _drop_language, "languages differ"),
    ("system without marker", _no_marker, "does not mention FINAL:"),
    ("blank text", _blank, "blank prompt text"),
    ("bad status", lambda d: d.update(status="final"), "status"),
    ("unknown key", lambda d: d.update(extra=1), "extra"),
    ("sha written in file", lambda d: d.update(sha256="x"), "computed"),
]


@pytest.mark.parametrize(
    ("name", "mutate", "expected"), INVALID_FILES, ids=[c[0] for c in INVALID_FILES]
)
def test_invalid_prompt_files(tmp_path: Path, name: str, mutate: Any, expected: str) -> None:
    with pytest.raises(PromptError, match=expected):
        load_prompts(_write(tmp_path, mutate))


def test_duplicate_yaml_keys_and_non_mapping(tmp_path: Path) -> None:
    path = tmp_path / "dup.yaml"
    path.write_text(PROMPT_FILE.read_text("utf-8") + '\nversion: "again"\n', encoding="utf-8")
    with pytest.raises(PromptError, match="duplicate key 'version'"):
        load_prompts(path)
    path.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(PromptError, match="mapping"):
        load_prompts(path)
    path.write_text("a: [unclosed\n", encoding="utf-8")
    with pytest.raises(PromptError):
        load_prompts(path)
