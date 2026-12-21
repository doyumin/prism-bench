"""Freeze the main dataset from reviews of the current item text."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "datasets/main-v1"
SOURCE_NAMES = ("main-v1-drafts", "main-v1-candidates")
CATEGORIES = ("math", "logic", "linguistic", "spatial", "commonsense")
CLASS_PRIORITY = {"mixed": 0, "all-wrong": 0, "all-correct": 1}
PER_CATEGORY = 10
REVIEW_PROVENANCE = (
    "Reviewed by the project operator on 2026-12-21, guided by AI-marked points to check."
)


def index_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    rows = {}
    for number, line in enumerate(path.read_text("utf-8").split("\n"), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            item_id = row["id"]
            if not isinstance(item_id, str) or not item_id:
                raise ValueError("expected a non-empty string id")
            if item_id in rows:
                raise ValueError(f"duplicate id {item_id!r}")
            rows[item_id] = row
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
    return rows


def review_hash(item: dict[str, Any]) -> str:
    # Match artifacts/review/build.py, including its default JSON separators.
    core = {key: item[key] for key in ("prompts", "choices", "answer")}
    return hashlib.sha256(
        json.dumps(core, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()[:12]


def mark_reviewed(item: dict[str, Any]) -> None:
    item["review_status"] = "reviewed"
    source = item["source"]
    drafting, _, _ = source["ai_assistance"].partition(". Answer recomputed")
    source["ai_assistance"] = f"{drafting}. {REVIEW_PROVENANCE}"
    for translation in item["translations"].values():
        provenance = translation["provenance"].replace(" Not reviewed by a human.", "")
        translation.update(
            review_status="reviewed",
            reviewer="project operator",
            provenance=f"{provenance} {REVIEW_PROVENANCE}",
        )


def build(reviews_path: Path, output: Path) -> None:
    items: dict[str, dict[str, Any]] = {}
    for name in SOURCE_NAMES:
        source = index_jsonl(ROOT / "datasets" / name / "items.jsonl")
        if overlap := items.keys() & source.keys():
            raise ValueError(f"duplicate source ids: {', '.join(sorted(overlap))}")
        items.update(source)
    reviews = index_jsonl(reviews_path)
    classes = json.loads((ROOT / "artifacts/review/selection.json").read_text("utf-8"))["items"]

    approved: dict[str, list[str]] = {category: [] for category in CATEGORIES}
    records: dict[str, dict[str, Any]] = {}
    for item_id, item in sorted(items.items()):
        category = item["category"]
        item_class = classes.get(item_id, {}).get("class")
        review = reviews.get(item_id, {}).get("data", {})
        decision = review.get("decision")
        if decision == "drop":
            reason = "rejected"
        elif decision != "ok" or review.get("hash") != review_hash(item):
            reason = "not approved"
        else:
            if item_class not in CLASS_PRIORITY:
                raise ValueError(f"{item_id}: approved item has no recognized calibration class")
            approved[category].append(item_id)
            reason = "surplus"
        records[item_id] = {"category": category, "class": item_class, "reason": reason}

    shortages = [
        f"{category} has {len(ids)} approved items (requires {PER_CATEGORY})"
        for category, ids in approved.items()
        if len(ids) < PER_CATEGORY
    ]
    if shortages:
        raise ValueError("\n".join(shortages))

    chosen: list[str] = []
    for ids in approved.values():
        ids.sort(
            key=lambda item_id: (
                CLASS_PRIORITY[classes[item_id]["class"]],
                hashlib.sha256(item_id.encode()).hexdigest(),
            )
        )
        for item_id in ids[:PER_CATEGORY]:
            records[item_id]["reason"] = records[item_id]["class"]
            mark_reviewed(items[item_id])
            chosen.append(item_id)

    data = "".join(json.dumps(items[item_id], ensure_ascii=False) + "\n" for item_id in chosen)
    payload = data.encode("utf-8")
    manifest = {
        "name": "prism-main-v1",
        "version": "1.0.0",
        "items_file": "items.jsonl",
        "sha256": hashlib.sha256(payload).hexdigest(),
        "synthetic": False,
        "languages": ["ko", "en", "ja"],
        "item_count": len(chosen),
        "description": (
            "Original AI-drafted multilingual reasoning items reviewed by the project operator. "
            "Ten items per category, selected using Gemma 4 E4B calibration classes."
        ),
    }
    chosen_ids = set(chosen)
    record = {
        "chosen": {item_id: records[item_id] for item_id in chosen},
        "not_chosen": {
            item_id: entry for item_id, entry in records.items() if item_id not in chosen_ids
        },
    }

    output.mkdir(parents=True, exist_ok=True)
    if output.resolve() != MAIN.resolve():
        for name in ("README.md", "verify.py"):
            shutil.copyfile(MAIN / name, output / name)
    (output / "items.jsonl").write_bytes(payload)
    (output / "selection-record.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", "utf-8"
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", "utf-8")
    print(f"Wrote {len(chosen)} reviewed items to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviews", type=Path, required=True, help="human review JSONL export")
    parser.add_argument("--output", type=Path, default=MAIN, help="output directory")
    args = parser.parse_args()
    if args.output.resolve() in {ROOT / "datasets" / name for name in SOURCE_NAMES}:
        parser.error("--output must not point to a source dataset")
    try:
        build(args.reviews, args.output)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f"Cannot build main dataset: {exc}\n")


if __name__ == "__main__":
    main()
