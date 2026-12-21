"""Write artifacts/progress.html every 20 s until all main runs finish. Read-only, no accuracy."""

import html
import json
import os
import sqlite3
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "progress.html"
STATE = {"running": "진행 중", "paused": "대기 중", "completed": "완료", "halted": "멈춤"}
CSS = """:root{color-scheme:light dark;--bg:light-dark(#fff,#17181a);--ink:light-dark(#16181d,#eee);
--mut:light-dark(#5b606b,#a6abb5);--line:light-dark(#e6e8ec,#2c2f34);--bar:light-dark(#0b6b57,#4fc3a5)}
body{margin:0 auto;max-width:640px;padding:32px 20px;background:var(--bg);color:var(--ink);
font:16px/1.6 "Apple SD Gothic Neo",system-ui,sans-serif}h1{font-size:24px;margin:0}
p{color:var(--mut);margin:4px 0}section{margin:28px 0}h2{font-size:18px;margin:0;display:flex;
justify-content:space-between}.t{height:14px;background:var(--line);border-radius:7px;margin:8px 0;
overflow:hidden}.t i{display:block;height:100%;background:var(--bar)}
b{font-variant-numeric:tabular-nums}"""


def rows() -> list[dict]:
    db = sqlite3.connect(f"file:{ROOT / 'artifacts' / 'prism.db'}?mode=ro", uri=True, timeout=10)
    try:
        out = []
        for run, manifest, state in db.execute(
            "SELECT id, manifest_json, status FROM runs WHERE stage='main' ORDER BY created_at"
        ):
            total, pending = db.execute(
                "SELECT count(*), coalesce(sum(state='pending'),0) FROM trials WHERE run_id=?",
                (run,),
            ).fetchone()
            ends = [
                datetime.fromisoformat(r[0])
                for r in db.execute(
                    "SELECT r.ended_at FROM attempt_results r JOIN attempts a ON a.id=r.attempt_id"
                    " JOIN trials t ON t.id=a.trial_id WHERE t.run_id=?"
                    " ORDER BY r.ended_at DESC LIMIT 41",
                    (run,),
                )
            ]
            pace = None
            if len(ends) >= 10:
                pace = (ends[0] - ends[-1]).total_seconds() / (len(ends) - 1)
            name = json.loads(manifest)["config"]["name"]
            out.append(
                {
                    "name": name,
                    "state": state,
                    "total": total,
                    "done": total - pending,
                    "pace": pace,
                }
            )
        return out
    finally:
        db.close()


def page(data: list[dict]) -> str:
    now = datetime.now()
    parts = []
    for r in data:
        left = r["total"] - r["done"]
        note = STATE.get(r["state"], r["state"])
        if r["state"] == "running" and r["pace"] and left:
            seconds = left * r["pace"]
            end = now + timedelta(seconds=seconds)
            note += f" · 약 {round(seconds / 60)}분 남음 · {end:%H:%M}쯤 끝날 예정"
        share = 100 * r["done"] / r["total"] if r["total"] else 0
        parts.append(
            f"<section><h2><span>{html.escape(r['name'])}</span><b>{r['done']} / {r['total']}</b>"
            f'</h2><div class="t"><i style="width:{share:.1f}%"></i></div><p>{note}</p></section>'
        )
    return (
        '<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<meta http-equiv="refresh" content="20">'
        f"<title>Prism 진행 상황</title><style>{CSS}</style>"
        f"</head><body><h1>Prism 진행 상황</h1><p>{now:%H:%M:%S} 기준 · 20초마다 갱신</p>"
        f"{''.join(parts)}</body></html>"
    )


def main() -> None:
    while True:
        data = rows()
        temporary = OUT.with_suffix(".tmp")
        temporary.write_text(page(data), "utf-8")
        os.replace(temporary, OUT)
        if data and all(r["state"] in ("completed", "cancelled") for r in data):
            return
        time.sleep(20)


if __name__ == "__main__":
    main()
