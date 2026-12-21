from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import yaml

from prism.runner.executor import execute
from prism.runner.manifest import create_run, plan, source_tree_hash
from prism.storage import Storage
from prism.types import JsonDict, RunStatus, canonical_json, sha256_text

if TYPE_CHECKING:
    from prism.dataset import Item
    from prism.prompts import PromptSet


def _write_inputs(root: Path) -> tuple[Path, Path, Path]:
    config_dir = root / "configs"
    config_dir.mkdir()
    dataset_dir = root / "data"
    dataset_dir.mkdir()
    dataset_path = dataset_dir / "manifest.json"
    prompts_path = config_dir / "prompt.yaml"
    config_path = config_dir / "run.yaml"

    questions = (
        ("square", 12345, {"en": "Square question", "ko": "사각형 문제", "ja": "四角形の問題"}),
        ("triangle", 98765, {"en": "Triangle question", "ko": "삼각형 문제", "ja": "三角形の問題"}),
    )
    items: list[JsonDict] = []
    for item_id, answer, prompt in questions:
        items.append(
            {
                "id": item_id,
                "item_group": item_id,
                "category": "math",
                "difficulty": "easy",
                "subcategory": "geometry",
                "difficulty_rationale": "Synthetic fixture",
                "origin_language": "en",
                "prompts": prompt,
                "synthetic": True,
                "review_status": "draft",
                "answer": {"type": "integer", "value": answer},
                "source": {
                    "kind": "synthetic",
                    "reference": None,
                    "license": None,
                    "revision": None,
                },
                "translations": {
                    lang: {
                        "status": "original" if lang == "en" else "translated",
                        "review_status": "draft",
                        "provenance": "Synthetic fixture",
                        "reviewer": None,
                    }
                    for lang in prompt
                },
            }
        )
    lines = "".join(canonical_json(item) + "\n" for item in items)
    (dataset_dir / "items.jsonl").write_text(lines, encoding="utf-8")
    dataset_path.write_text(
        canonical_json(
            {
                "name": "fixture",
                "version": "1",
                "items_file": "items.jsonl",
                "sha256": sha256_text(lines),
                "synthetic": True,
                "languages": ["ko", "en", "ja"],
                "item_count": len(items),
                "description": "Manifest integration fixture",
            }
        ),
        encoding="utf-8",
    )
    prompts_path.write_text(
        yaml.safe_dump(
            {
                "version": "prompt-test",
                "status": "draft",
                "system": {"en": "Solve. FINAL:", "ko": "풀이. FINAL:", "ja": "解答。 FINAL:"},
                "answer_format": {
                    kind: {"en": "Use FINAL:", "ko": "FINAL: 사용", "ja": "FINAL: を使用"}
                    for kind in ("integer", "decimal", "fraction", "multiple_choice", "short_text")
                },
                "choices_heading": {"en": "Choices", "ko": "선택지", "ja": "選択肢"},
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    config_path.write_text(
        yaml.safe_dump(
            {
                "name": "manifest test",
                "stage": "mock",
                "dataset": str(dataset_path),
                "prompts": "prompt.yaml",
                "models": [{"id": "mock"}],
                "provider": {"kind": "mock"},
                "repeats": 2,
                "run_seed": 18,
                "scheduler_seed": 32,
                "sampling": {"temperature": 0.4, "max_tokens": 64},
                "execution": {"warmup_requests": 0},
            }
        ),
        encoding="utf-8",
    )
    return config_path, dataset_path, prompts_path


async def test_manifest_snapshots_and_runs_with_real_renderer_and_grader(tmp_path: Path) -> None:
    config_path, dataset_path, prompts_path = _write_inputs(tmp_path)
    planned = plan(config_path)
    manifest = planned.manifest
    assert planned.planned_count == manifest["planned_count"] == 12
    assert manifest["config_path"] == "run.yaml"
    assert manifest["dataset"]["path"] == "../data/manifest.json"
    assert manifest["prompts"]["path"] == "prompt.yaml"
    assert manifest["dataset"]["sha256"] == json.loads(dataset_path.read_text("utf-8"))["sha256"]
    assert manifest["prompts"]["sha256"] == sha256_text(prompts_path.read_text("utf-8"))
    assert manifest["source_tree_sha256"] == source_tree_hash()
    assert manifest["stage"] == "mock" and manifest["synthetic"]
    assert {"top_p", "top_k", "stop"} <= set(manifest["sampling_not_sent"])
    assert str(tmp_path) not in canonical_json(manifest)
    with Storage(tmp_path / "run.db") as storage:
        run_id = create_run(storage, config_path)
        assert storage.get_run(run_id)["manifest"] == manifest
        config_path.unlink()
        dataset_path.unlink()
        prompts_path.unlink()
        (dataset_path.parent / "items.jsonl").unlink()
        assert await execute(storage, run_id) is RunStatus.COMPLETED
        trials = storage.get_trials(run_id)
        assert len(trials) == len({trial["request_json"] for trial in trials}) == 12
        for trial in trials:
            assert "12345" not in trial["request_json"] and "98765" not in trial["request_json"]
            assert [message["role"] for message in trial["request"]["messages"]] == [
                "system",
                "user",
            ]
            assert trial["grade"]["correctness"] == "correct"


def test_injected_renderer_contract_and_atomic_run_creation(tmp_path: Path) -> None:
    config_path, _, _ = _write_inputs(tmp_path)

    def invalid_renderer(prompt_set: PromptSet, item: Item, language: str) -> list[dict[str, str]]:
        return [{"role": "user", "content": item.id}]

    with Storage(tmp_path / "run.db") as storage:
        with pytest.raises(ValueError, match="exactly a system and a user"):
            create_run(storage, config_path, message_renderer=invalid_renderer)
        with sqlite3.connect(storage.path) as db:
            assert db.execute("SELECT COUNT(*) FROM runs").fetchone() == (0,)


def test_main_stage_rejects_draft_prompts(tmp_path: Path) -> None:
    config_path, *_ = _write_inputs(tmp_path)
    config = yaml.safe_load(config_path.read_text("utf-8"))
    config["stage"] = "main"
    config["provider"] = {"kind": "openai_compatible"}
    config["sampling"] |= {"top_p": 0.95, "top_k": 40}
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="status: reviewed"):
        plan(config_path)
