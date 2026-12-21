"""Run the draft and candidate answer checks on the frozen items."""

from __future__ import annotations

import argparse
import json
import re
import runpy
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
CATEGORIES = ("math", "logic", "linguistic", "spatial", "commonsense")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources", type=Path, default=HERE.parent, help="directory of the two source datasets"
    )
    args = parser.parse_args()
    draft_dir = args.sources / "main-v1-drafts"
    drafts = runpy.run_path(str(draft_dir / "verify.py"))
    candidates = runpy.run_path(str(args.sources / "main-v1-candidates" / "verify.py"))
    checkers = drafts["CHECKERS"] | candidates["CHECKERS"]
    draft_rationales = dict(
        re.findall(
            r"^\| ((?:linguistic|commonsense)-main-\d+) \| (.+) \|$",
            (draft_dir / "README.md").read_text("utf-8"),
            flags=re.MULTILINE,
        )
    )
    rationales = draft_rationales | candidates["RATIONALE"]

    items = [
        json.loads(line)
        for line in (HERE / "items.jsonl").read_text("utf-8").rstrip("\n").split("\n")
    ]
    record = json.loads((HERE / "selection-record.json").read_text("utf-8"))
    ids = [item["id"] for item in items]
    if Counter(item["category"] for item in items) != dict.fromkeys(CATEGORIES, 10) or Counter(
        ids
    ) != dict.fromkeys(record["chosen"], 1):
        print("FAIL: expected 10 items per category and exactly the selected IDs")
        return 1

    failures = 0
    for item in items:
        item_id = item["id"]
        try:
            if checker := checkers.get(item_id):
                checker(item)
                print(f"PASS {item_id}")
            elif item["category"] in {"linguistic", "commonsense"} and rationales.get(item_id):
                print(f"PASS {item_id} (existing rationale)")
            else:
                raise AssertionError("no checker or applicable rationale")
        except AssertionError as exc:
            print(f"FAIL {item_id}: {exc}")
            failures += 1

        numerals = {}
        for language in ("ko", "ja"):
            choices = (item["choices"] or {}).get(language, {})
            numerals[language] = candidates["numerals"](
                item["prompts"][language] + "".join(choices.values())
            )
        if numerals["ko"] != numerals["ja"]:
            print(f"WARN {item_id}: numerals differ between ko and ja: {numerals}")

    print(f"{len(items) - failures} of {len(items)} checked items passed")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
