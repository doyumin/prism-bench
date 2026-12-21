from itertools import product

from prism.runner.scheduler import build_schedule
from prism.types import TrialKey, schedule_rank


def test_schedule_is_reproducible_complete_and_blocked() -> None:
    models = ["second", "first"]
    item_ids = ["p3", "p1", "p2"]
    languages = ["ko", "en", "ja"]
    schedule = build_schedule(models, item_ids, languages, 3, 7823)
    assert schedule == build_schedule(models, item_ids[::-1], languages[::-1], 3, 7823)
    assert schedule != build_schedule(models, item_ids, languages, 3, 7421)
    assert len(schedule) == len(set(schedule)) == 54
    assert set(schedule) == {
        TrialKey(*parts) for parts in product(models, item_ids, languages, range(3))
    }
    blocks = [(model, repeat) for model in models for repeat in range(3) for _ in range(9)]
    assert [(key.model, key.repeat) for key in schedule] == blocks
    for offset in range(0, 54, 9):
        ranks = [schedule_rank(7823, key) for key in schedule[offset : offset + 9]]
        assert ranks == sorted(ranks)
