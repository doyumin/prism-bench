"""Prompt sets: localized system prompts and answer-format lines, rendered into messages."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from prism.dataset import Item

ANSWER_TYPES = ("integer", "decimal", "fraction", "multiple_choice", "short_text")
FINAL_MARKER = "FINAL:"


class PromptError(ValueError):
    """A prompt file is invalid, or a message cannot be rendered."""


class PromptSet(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str
    status: Literal["draft", "reviewed"]
    system: dict[str, str]
    answer_format: dict[str, dict[str, str]]
    choices_heading: dict[str, str]
    sha256: str  # of the exact file bytes

    @model_validator(mode="after")
    def _check(self) -> PromptSet:
        problems: list[str] = []
        languages = set(self.system)
        if not self.version.strip():
            problems.append("blank version")
        if not languages:
            problems.append("no system prompts")
        for lang, text in self.system.items():
            if FINAL_MARKER not in text:
                problems.append(f"system[{lang}] does not mention {FINAL_MARKER}")
        if set(self.answer_format) != set(ANSWER_TYPES):
            problems.append(f"answer_format must define exactly {list(ANSWER_TYPES)}")
        for answer_type, per_lang in self.answer_format.items():
            if set(per_lang) != languages:
                problems.append(f"answer_format[{answer_type}] languages differ from system")
        if set(self.choices_heading) != languages:
            problems.append("choices_heading languages differ from system")
        texts = [
            *self.system.values(),
            *self.choices_heading.values(),
            *(t for per_lang in self.answer_format.values() for t in per_lang.values()),
        ]
        if any(not t.strip() for t in texts):
            problems.append("blank prompt text")
        if problems:
            raise ValueError("; ".join(problems))
        return self


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate mapping keys instead of silently keeping the last."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        seen: set[Any] = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=True)
            if key in seen:
                raise PromptError(f"duplicate key {key!r}")
            seen.add(key)
        return super().construct_mapping(node, deep)


def load_prompts(path: Path) -> PromptSet:
    data = Path(path).read_bytes()
    try:
        raw = yaml.load(data.decode("utf-8"), Loader=_UniqueKeyLoader)
        if not isinstance(raw, dict):
            raise PromptError("the prompt file must hold a mapping")
        if "sha256" in raw:
            raise PromptError("sha256 is computed, not written in the file")
        return PromptSet.model_validate({**raw, "sha256": hashlib.sha256(data).hexdigest()})
    except (yaml.YAMLError, UnicodeDecodeError, ValidationError) as exc:
        raise PromptError(f"{path}: {exc}") from exc
    except PromptError as exc:
        raise PromptError(f"{path}: {exc}") from exc


def render_messages(prompt_set: PromptSet, item: Item, language: str) -> list[dict[str, str]]:
    """Exactly `[system, user]`. The format line never reveals units or accepted answers."""
    system = prompt_set.system.get(language)
    question = item.prompts.get(language)
    if system is None:
        raise PromptError(f"prompt set has no language {language!r}")
    if question is None:
        raise PromptError(f"item {item.id!r} has no prompt for {language!r}")
    parts = [question]
    if item.choices is not None:
        choices = item.choices.get(language)
        if choices is None:
            raise PromptError(f"item {item.id!r} has no choices for {language!r}")
        lines = [f"{label}. {text}" for label, text in choices.items()]
        parts.append("\n".join([prompt_set.choices_heading[language], *lines]))
    parts.append(prompt_set.answer_format[item.answer.type][language])
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(parts)},
    ]
