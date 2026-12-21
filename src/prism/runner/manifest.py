"""Validate and freeze run inputs before any inference takes place."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from prism import __version__
from prism.config import RunConfig, load_config
from prism.runner.scheduler import build_schedule
from prism.storage import Storage
from prism.types import JsonDict, Stage, trial_seed

if TYPE_CHECKING:
    from prism.dataset import Item
    from prism.prompts import PromptSet

MessageRenderer = Callable[["PromptSet", "Item", str], list[dict[str, str]]]


@dataclass(frozen=True, slots=True)
class Plan:
    config: RunConfig
    manifest: JsonDict
    items: list[JsonDict]
    trials: list[JsonDict]

    @property
    def planned_count(self) -> int:
        return len(self.trials)


def source_tree_hash() -> str:
    root = Path(__file__).resolve().parents[1]
    paths = sorted((*root.rglob("*.py"), *root.rglob("*.sql")))
    digest = hashlib.sha256()
    for path in paths:
        name = path.relative_to(root).as_posix().encode()
        data = path.read_bytes()
        digest.update(len(name).to_bytes(8, "big"))
        digest.update(name)
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()


def _hardware() -> JsonDict:
    def sysctl(name: str) -> str | None:
        try:
            result = subprocess.run(
                ["/usr/sbin/sysctl", "-n", name],
                capture_output=True,
                text=True,
                check=True,
                timeout=2,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return result.stdout.strip() or None

    system = platform.system()
    processor = platform.processor() or None
    memory: int | None = None
    if system == "Darwin":
        processor = sysctl("machdep.cpu.brand_string") or processor
        value = sysctl("hw.memsize")
        memory = int(value) if value is not None and value.isdecimal() else None
    elif "SC_PHYS_PAGES" in os.sysconf_names and "SC_PAGE_SIZE" in os.sysconf_names:
        try:
            pages, size = os.sysconf("SC_PHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
            memory = pages * size if pages > 0 and size > 0 else None
        except OSError:
            pass
    return {
        "machine": platform.machine(),
        "processor": processor,
        "logical_cpus": os.cpu_count(),
        "memory_bytes": memory,
    }


def plan(
    config_path: Path | str,
    *,
    message_renderer: MessageRenderer | None = None,
) -> Plan:
    from prism.dataset import load_dataset, select_items
    from prism.prompts import load_prompts
    from prism.scoring.graders import SCORER_VERSION

    config_path = Path(config_path).resolve()
    config = load_config(config_path)
    dataset_path = (config_path.parent / config.dataset).resolve()
    prompt_path = (config_path.parent / config.prompts).resolve()
    dataset = load_dataset(dataset_path)
    prompt_set = load_prompts(prompt_path)
    if config.stage is Stage.MAIN and prompt_set.status != "reviewed":
        raise ValueError("main runs need a prompt set with status: reviewed")
    items = select_items(dataset, config)
    if message_renderer is None:
        from prism.prompts import render_messages

        message_renderer = render_messages
    messages = {}
    for item in items:
        for language in config.languages:
            pair = message_renderer(prompt_set, item, language)
            if len(pair) != 2 or any(
                set(message) != {"role", "content"}
                or message["role"] != role
                or not isinstance(message["content"], str)
                for message, role in zip(pair, ("system", "user"), strict=True)
            ):
                raise ValueError("The renderer must return exactly a system and a user message")
            messages[item.id, language] = pair

    config_snapshot = config.model_dump(mode="json")
    config_snapshot["dataset"] = os.path.relpath(dataset_path, config_path.parent)
    config_snapshot["prompts"] = os.path.relpath(prompt_path, config_path.parent)
    sampling = config.sampling.model_dump(mode="json")
    extra_body = sampling.pop("extra_body")
    omitted = sorted(key for key, value in sampling.items() if value is None or value == [])
    sampling = {key: value for key, value in sampling.items() if key not in omitted}
    # Reject values the HTTP JSON encoder cannot send before freezing the run.
    json.dumps({**sampling, **extra_body}, allow_nan=False)
    ids = [item.id for item in items]
    schedule = build_schedule(
        [model.id for model in config.models],
        ids,
        config.languages,
        config.repeats,
        config.scheduler_seed,
    )
    trials = []
    for key in schedule:
        seed = trial_seed(config.run_seed, key.item_id, key.repeat)
        payload = {
            "model": key.model,
            "messages": messages[key.item_id, key.language],
            "seed": seed,
            "stream": True,
            "stream_options": {"include_usage": True},
            **sampling,
            **extra_body,
        }
        trials.append(
            {
                "model": key.model,
                "item_id": key.item_id,
                "language": key.language,
                "repeat": key.repeat,
                "seed": seed,
                "payload": payload,
            }
        )

    manifest: JsonDict = {
        "stage": config.stage,
        "synthetic": dataset.manifest.synthetic or config.provider.kind == "mock",
        "dataset_synthetic": dataset.manifest.synthetic,
        "provider_synthetic": config.provider.kind == "mock",
        "config": config_snapshot,
        "config_path": config_path.name,
        "dataset": {
            "name": dataset.manifest.name,
            "version": dataset.manifest.version,
            "sha256": dataset.sha256,
            "path": config_snapshot["dataset"],
        },
        "prompts": {
            "version": prompt_set.version,
            "status": prompt_set.status,
            "sha256": prompt_set.sha256,
            "path": config_snapshot["prompts"],
        },
        "scorer_version": SCORER_VERSION,
        "item_ids": ids,
        "planned_count": len(trials),
        "prism_version": __version__,
        "source_tree_sha256": source_tree_hash(),
        "python": platform.python_version(),
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "macos_version": platform.mac_ver()[0] or None,
        },
        "hardware": _hardware(),
        "packages": {package: version(package) for package in ("httpx", "pydantic", "PyYAML")},
        "sampling_not_sent": omitted,
        "seed_status": "requested_backend_support_unverified",
    }
    return Plan(config, manifest, [item.model_dump(mode="json") for item in items], trials)


def create_run(
    storage: Storage,
    config_path: Path | str,
    *,
    message_renderer: MessageRenderer | None = None,
) -> str:
    planned = plan(config_path, message_renderer=message_renderer)
    run_id = uuid4().hex
    storage.insert_run(
        run_id,
        planned.manifest,
        planned.items,
        [model.model_dump(mode="json") for model in planned.config.models],
        planned.trials,
    )
    return run_id
