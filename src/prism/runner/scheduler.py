"""Deterministic, model-grouped trial order."""

from collections.abc import Sequence

from prism.types import TrialKey, schedule_rank


def build_schedule(
    models: Sequence[str],
    item_ids: Sequence[str],
    languages: Sequence[str],
    repeats: int,
    scheduler_seed: int,
) -> list[TrialKey]:
    schedule: list[TrialKey] = []
    for model in models:
        for repeat in range(repeats):
            block = (
                TrialKey(model, item_id, language, repeat)
                for item_id in item_ids
                for language in languages
            )
            schedule.extend(
                sorted(block, key=lambda key: (schedule_rank(scheduler_seed, key), key))
            )
    return schedule
