from __future__ import annotations

from pathlib import Path

import pytest

from conftest import REPO_ROOT
from prism.config import OpenAIProvider, RunConfig, load_config
from prism.dataset import load_dataset, select_items
from prism.prompts import load_prompts, render_messages
from prism.types import Stage

MOCK = REPO_ROOT / "configs" / "mock.example.yaml"
PILOT = REPO_ROOT / "configs" / "pilot.example.yaml"


def _resolve(config_path: Path, config: RunConfig) -> tuple[Path, Path]:
    return (config_path.parent / config.dataset).resolve(), (
        config_path.parent / config.prompts
    ).resolve()


@pytest.mark.parametrize("path", [MOCK, PILOT], ids=["mock", "pilot"])
def test_example_config_resolves_against_the_sample(path: Path) -> None:
    config = load_config(path)
    dataset_path, prompts_path = _resolve(path, config)
    assert dataset_path == REPO_ROOT / "datasets" / "sample" / "manifest.json"
    assert prompts_path == REPO_ROOT / "configs" / "prompts" / "v0.1-draft.yaml"
    dataset = load_dataset(dataset_path)
    prompts = load_prompts(prompts_path)
    items = select_items(dataset, config)
    assert len(items) == 10
    for item in items:
        for language in config.languages:
            assert len(render_messages(prompts, item, language)) == 2


def test_mock_config_runs_the_whole_sample_twice() -> None:
    config = load_config(MOCK)
    assert config.stage is Stage.MOCK
    assert config.provider.kind == "mock"
    assert config.repeats == 2
    assert config.languages == ("ko", "en", "ja")
    assert config.selection.item_ids is None
    assert config.selection.categories is None
    assert config.selection.difficulties is None
    assert len(config.models) == 1
    trials = 10 * len(config.languages) * config.repeats * len(config.models)
    assert trials == 60


def test_pilot_config_values() -> None:
    config = load_config(PILOT)
    assert config.stage is Stage.PILOT
    assert isinstance(config.provider, OpenAIProvider)
    assert config.provider.base_url == "http://127.0.0.1:1234"
    assert config.provider.flavor == "lmstudio"
    assert not config.provider.allow_remote
    (model,) = config.models
    assert model.id == "google/gemma-4-e4b"
    assert model.total_parameters is None
    assert model.expected_environment["quantization"] == "4bit"
    assert config.sampling.extra_body == {"reasoning_effort": "high"}
    assert config.sampling.temperature == 0.4
    assert config.sampling.max_tokens == 4096
    assert config.sampling.extra_body == {}  # reasoning mode is an open decision
    assert config.sampling.top_p is None
    assert config.sampling.top_k is None
    assert config.repeats == 1
    assert config.execution.concurrency == 1
    assert config.execution.request_timeout_s == 600


def test_pilot_comments_flag_provisional_values_and_open_decisions() -> None:
    lines = PILOT.read_text("utf-8").splitlines()
    for key in (
        "repeats:",
        "temperature:",
        "max_tokens:",
        "concurrency:",
        "request_timeout_s:",
        "run_seed:",
        "scheduler_seed:",
    ):
        (line,) = [ln for ln in lines if ln.strip().startswith(key)]
        assert "to be frozen after the pilot" in line, line
    text = " ".join(PILOT.read_text("utf-8").replace("#", " ").split())  # undo comment wrapping
    assert "4B" in text
    assert "not a verified dense parameter count" in text
    assert "Reasoning ON (operator decision" in text
    assert "reasoning" in text.lower()


def test_sample_is_labelled_synthetic_everywhere() -> None:
    folder = REPO_ROOT / "datasets" / "sample"
    readme = (folder / "README.md").read_text("utf-8").lower()
    assert "synthetic" in readme
    assert "only for testing" in readme
    assert "never for research results" in readme
    dataset = load_dataset(folder / "manifest.json")
    assert dataset.manifest.synthetic
    assert "synthetic" in dataset.manifest.description.lower()
    assert "synthetic" in dataset.manifest.name
    for path in (MOCK, PILOT):
        assert "synthetic" in path.read_text("utf-8").lower()
