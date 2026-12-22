"""Exploratory 'last line' scoring, added after the main run (docs/analysis-plan.md, 2026-12-22).

For a COMPLETE answer that the scorer left unresolved because it has no FINAL line, the last
non-empty visible line is read as the answer after removing an answer phrase such as
'The final answer is' or '정답:'. A FINAL line written inside LaTeX text (`\text{FINAL: } 47`),
which scorer version 2 cannot read, is unwrapped and graded by the scorer itself. Anything else
stays unresolved (score 0). It never overrides a grade the scorer already made.
Usage: scripts/last_line_scores.py DB [DB ...]
"""

import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

from prism.dataset import load_dataset
from prism.scoring.graders import _grade_value, grade_response
from prism.scoring.parser import clean_value, normalise, split_think
from prism.types import Correctness

ROOT = Path(__file__).resolve().parents[1]
PHRASE = re.compile(
    r"^(?:(?:therefore|so|thus),?\s*)?(?:the\s+)?(?:final\s+)?(?:correct\s+)?(?:answer|choice)"
    r"(?:\s+is)?\s*[:：]?\s*|^(?:따라서\s*)?(?:최종\s*)?(?:정답|답|선택지)\s*(?:은|는)?\s*[:：]?\s*"
    r"|^(?:よって|したがって)?[、,\s]*(?:最終的な)?(?:答え|正解|解答|選択肢)\s*(?:は)?\s*[:：]?\s*",
    re.IGNORECASE,
)


def last_line(content: str) -> str | None:
    visible, unclosed = split_think(content)
    if unclosed:
        return None
    lines = [x.strip() for x in normalise(visible).splitlines() if x.strip(" *#>`-_")]
    if not lines:
        return None
    text = clean_value(lines[-1].replace("**", ""), "")
    text = PHRASE.sub("", text).strip()
    text = clean_value(text, "").rstrip("。.")
    if choice := re.match(r"([A-D])(?:[.):]\s+\S.*)?$", text):
        text = choice.group(1)
    return text or None


LATEX_FINAL = re.compile(r"\\text\{\s*FINAL\s*:\s*\}\s*")


def main() -> None:
    items = {i.id: i for i in load_dataset(ROOT / "datasets/main-v1/manifest.json").items}
    for db_path in sys.argv[1:]:
        db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        rows = db.execute(
            "SELECT t.id, t.model, t.item_id, t.language, g.correctness, g.reason,"
            " g.generation_status, ar.content,"
            " (SELECT decision FROM reviews v WHERE v.grade_id = g.id ORDER BY v.id DESC LIMIT 1)"
            " FROM trials t JOIN runs r ON r.id = t.run_id"
            " JOIN grades g ON g.id = (SELECT max(id) FROM grades WHERE trial_id = t.id)"
            " JOIN attempt_results ar ON ar.attempt_id = g.attempt_id"
            " WHERE r.stage IN ('main', 'exploratory')"
        ).fetchall()
        score: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0, 0])
        agree = [0, 0, 0]  # agree, disagree, rule unresolved; against human decisions
        for _, model, item_id, lang, corr, reason, gen, content, human in rows:
            s = score[(model, lang)]
            s[1] += 1
            new = corr
            if corr == "unresolved" and content and LATEX_FINAL.search(content):
                regraded = grade_response(
                    items[item_id],
                    lang,
                    LATEX_FINAL.sub("FINAL: ", content),
                    "stop" if gen == "complete" else "length",
                )
                new = regraded.correctness.value
            elif corr == "unresolved" and reason.startswith("no_marker") and gen == "complete":
                value = last_line(content or "")
                if value:
                    verdict = _grade_value(items[item_id], lang, value, None)
                    if verdict.correctness is not Correctness.UNRESOLVED:
                        new = verdict.correctness.value
                if human in ("correct", "incorrect"):
                    agree[2 if new == "unresolved" else 0 if new == human else 1] += 1
            s[0] += new == "correct"
            s[2] += new == "unresolved"
        print(db_path, "human check: agree, disagree, rule left unresolved =", agree)
        for (model, lang), (c, n, u) in sorted(score.items()):
            print(f"  {model:28} {lang}  correct {c:3}/{n}  still unresolved {u}")


if __name__ == "__main__":
    main()
