"""Compact, shareable answers: one JSON line per main or exploratory trial, gzip.

Keeps what a reader needs to check a grade (prompt language, answer text, reasoning text, tokens,
grade, human review); drops raw SSE streams and request payloads.
Usage: scripts/export_compact.py DB OUT.jsonl.gz
"""

import gzip
import json
import sqlite3
import sys

QUERY = """
SELECT r.stage, json_extract(r.manifest_json, '$.config.name'), t.model, t.item_id, t.language,
       t.repeat, ar.finish_reason, ar.input_tokens, ar.output_tokens, ar.reasoning_tokens,
       ar.content, ar.reasoning, g.scorer_version, g.correctness, g.format_status,
       g.generation_status, g.language_status, g.parsed_answer, g.reason,
       (SELECT v.decision FROM reviews v WHERE v.grade_id = g.id ORDER BY v.id DESC LIMIT 1)
FROM trials t JOIN runs r ON r.id = t.run_id
JOIN grades g ON g.id = (SELECT max(id) FROM grades WHERE trial_id = t.id)
JOIN attempt_results ar ON ar.attempt_id = g.attempt_id
WHERE r.stage IN ('main', 'exploratory')
ORDER BY 2, t.model, t.item_id, t.language, t.repeat
"""
KEYS = (
    "stage run model item_id language repeat finish_reason input_tokens output_tokens"
    " reasoning_tokens content reasoning scorer_version correctness format_status"
    " generation_status language_status parsed_answer reason human_review"
).split()


def main() -> None:
    db = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
    with gzip.open(sys.argv[2], "wt", encoding="utf-8") as out:
        for row in db.execute(QUERY):
            out.write(json.dumps(dict(zip(KEYS, row, strict=True)), ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
