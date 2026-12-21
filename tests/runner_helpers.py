"""Standalone storage fixtures for executor tests and the SIGKILL child."""

from __future__ import annotations

from prism.config import RunConfig
from prism.runner.manifest import source_tree_hash
from prism.runner.scheduler import build_schedule
from prism.storage import Storage
from prism.types import (
    Correctness,
    FormatStatus,
    GenerationStatus,
    Grade,
    JsonDict,
    LanguageStatus,
    trial_seed,
)

SCORER = "test-scorer"
RUN_ID = "runner-test"


def make_run(
    storage: Storage,
    *,
    scenario: str = "correct",
    repeats: int = 2,
    execution: JsonDict | None = None,
    provider: JsonDict | None = None,
    expected_environment: JsonDict | None = None,
) -> RunConfig:
    config = RunConfig.model_validate(
        {
            "name": "runner-test",
            "stage": "mock" if provider is None else "pilot",
            "dataset": "synthetic.json",
            "prompts": "synthetic.yaml",
            "provider": provider or {"kind": "mock", "scenario": scenario},
            "models": [{"id": "test-model", "expected_environment": expected_environment or {}}],
            "repeats": repeats,
            "run_seed": 17,
            "scheduler_seed": 23,
            "sampling": {"temperature": 0.4, "max_tokens": 64},
            "execution": {"warmup_requests": 0, **(execution or {})},
        }
    )
    items: list[JsonDict] = [
        {
            "id": item_id,
            "item_group": item_id,
            "category": "math",
            "difficulty": "easy",
            "origin_language": "en",
            "source": {"kind": "synthetic"},
            "answer": {"type": "integer", "value": answer},
        }
        for item_id, answer in (("triangle", 38), ("square", 99))
    ]
    trials = []
    for key in build_schedule(
        ["test-model"],
        [item["id"] for item in items],
        config.languages,
        repeats,
        config.scheduler_seed,
    ):
        seed = trial_seed(config.run_seed, key.item_id, key.repeat)
        trials.append(
            {
                "model": key.model,
                "item_id": key.item_id,
                "language": key.language,
                "repeat": key.repeat,
                "seed": seed,
                "payload": {
                    "model": key.model,
                    "seed": seed,
                    "messages": [
                        {"role": "system", "content": f"Answer in {key.language}"},
                        {"role": "user", "content": f"{key.item_id}-{key.language}"},
                    ],
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "temperature": 0.4,
                    "max_tokens": 64,
                },
            }
        )
    storage.insert_run(
        RUN_ID,
        {
            "stage": config.stage,
            "synthetic": True,
            "dataset": {"sha256": "synthetic"},
            "config": config.model_dump(mode="json"),
            "source_tree_sha256": source_tree_hash(),
            "scorer_version": SCORER,
        },
        items,
        [model.model_dump(mode="json") for model in config.models],
        trials,
    )
    return config


def fake_grade(item: JsonDict, language: str, content: str, finish: str | None) -> Grade:
    value = content.partition("FINAL:")[2].strip()
    return Grade(
        correctness=(
            Correctness.CORRECT
            if value == str(item["answer"]["value"])
            else Correctness.INCORRECT
            if value
            else Correctness.UNRESOLVED
        ),
        generation_status=(
            GenerationStatus.TRUNCATED
            if finish == "length"
            else GenerationStatus.COMPLETE
            if content
            else GenerationStatus.EMPTY
        ),
        format_status=(
            FormatStatus.OK
            if value
            else FormatStatus.MALFORMED
            if content
            else FormatStatus.MISSING
        ),
        language_status=LanguageStatus.UNKNOWN,
        parsed_answer=value or None,
        reason=language,
        needs_review=not value,
        scorer_version=SCORER,
    )
