"""Fixtures for the dataset, prompt, scoring and config tests. Nothing here is autouse."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from prism.dataset import Item

REPO_ROOT = Path(__file__).resolve().parent.parent

MakeItemDict = Callable[..., dict[str, Any]]
WriteDataset = Callable[..., Path]
MakeItem = Callable[..., Item]


def _item_dict(**overrides: Any) -> dict[str, Any]:
    """A valid synthetic integer item; keyword overrides replace top-level fields."""
    langs = ("ko", "en", "ja")
    base: dict[str, Any] = {
        "id": "t-0001",
        "item_group": "t-0001",
        "category": "math",
        "subcategory": None,
        "difficulty": "easy",
        "difficulty_rationale": None,
        "origin_language": "und",
        "source": {"kind": "synthetic", "ai_assistance": "AI-generated for tests."},
        "prompts": {"ko": "질문 ko", "en": "question en", "ja": "質問 ja"},
        "choices": None,
        "answer": {"type": "integer", "value": 47},
        "translations": {
            lang: {"status": "independent", "review_status": "draft"} for lang in langs
        },
        "review_status": "draft",
        "synthetic": True,
        "tags": [],
        "exclusion_reason": None,
    }
    base.update(copy.deepcopy(overrides))
    return base


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def sample_manifest_path() -> Path:
    return REPO_ROOT / "datasets" / "sample" / "manifest.json"


@pytest.fixture
def item_dict() -> MakeItemDict:
    return _item_dict


@pytest.fixture
def make_item() -> MakeItem:
    def make(**overrides: Any) -> Item:
        return Item.model_validate(_item_dict(**overrides))

    return make


@pytest.fixture
def write_dataset(tmp_path: Path) -> WriteDataset:
    """Write items (dicts or raw lines) and a manifest that matches them, unless overridden."""

    def write(items: Sequence[dict[str, Any] | str], **manifest: Any) -> Path:
        lines = [i if isinstance(i, str) else json.dumps(i, ensure_ascii=False) for i in items]
        data = ("\n".join(lines) + "\n").encode("utf-8") if lines else b""
        (tmp_path / "items.jsonl").write_bytes(data)
        fields: dict[str, Any] = {
            "name": "test",
            "version": "1",
            "items_file": "items.jsonl",
            "sha256": hashlib.sha256(data).hexdigest(),
            "synthetic": True,
            "languages": ["ko", "en", "ja"],
            "item_count": len(lines),
            "description": "test data",
        }
        fields.update(manifest)
        path = tmp_path / "manifest.json"
        path.write_text(json.dumps(fields, ensure_ascii=False), encoding="utf-8")
        return path

    return write
