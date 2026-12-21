"""Write artifacts/progress.html every 2 s from the main and supplementary databases.

Read-only; never shows accuracy. The page fetches itself and swaps its body, so it does not flicker.
"""

import html
import json
import os
import sqlite3
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "progress.html"
STATE = {"running": "진행 중", "paused": "대기 중", "completed": "완료", "halted": "멈춤"}
SCRIPT = """<script>setInterval(async()=>{try{const r=await fetch(location.href,{cache:"no-store"});
const d=new DOMParser().parseFromString(await r.text(),"text/html");if(d.querySelector("h1"))
document.body.innerHTML=d.body.innerHTML}catch{}},2000)</script>"""
SUPPLEMENT = ("qwen3-8b", "exaone-deep-7.8b", "qwen3-swallow-8b-rl-v0.2", "olmo-3-7b-think")
CSS = """:root{color-scheme:light dark;--bg:light-dark(#fff,#17181a);--ink:light-dark(#16181d,#eee);
--mut:light-dark(#5b606b,#a6abb5);--line:light-dark(#e6e8ec,#2c2f34);--bar:light-dark(#0b6b57,#4fc3a5)}
body{margin:0 auto;max-width:640px;padding:32px 20px;background:var(--bg);color:var(--ink);
font:16px/1.6 "Apple SD Gothic Neo",system-ui,sans-serif}h1{font-size:24px;margin:0}
p{color:var(--mut);margin:4px 0}section{margin:28px 0}h2{font-size:18px;margin:0;display:flex;
justify-content:space-between}.t{height:14px;background:var(--line);border-radius:7px;margin:8px 0;
overflow:hidden}.t i{display:block;height:100%;background:var(--bar)}
.g{margin-top:36px;font-size:20px}b{font-variant-numeric:tabular-nums}"""


def rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=10)
    try:
        out = []
        for run, manifest, state in db.execute(
            "SELECT id, manifest_json, status FROM runs WHERE stage<>'pilot' ORDER BY created_at"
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


def sections(data: list[dict[str, Any]], now: datetime) -> str:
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
    return "".join(parts)


def page(main_runs: list[dict[str, Any]], supplement: list[dict[str, Any]]) -> str:
    now = datetime.now()
    started = {r["name"] for r in supplement}
    waiting = [m for m in SUPPLEMENT if not any(n.endswith(m) for n in started)]
    later = f"<p>아직 시작 전: {', '.join(waiting)}</p>" if waiting else ""
    return (
        '<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>Prism 진행 상황</title><style>{CSS}</style>"
        f"</head><body><h1>Prism 진행 상황</h1><p>{now:%H:%M:%S} 기준 · 자동 갱신</p>"
        f"<h2 class=g>부 실험</h2>{sections(supplement, now)}{later}"
        f"<h2 class=g>주 실험</h2>{sections(main_runs, now)}"
        f"{SCRIPT}</body></html>"
    )


def main() -> None:
    while True:
        data = [rows(ROOT / "artifacts" / name) for name in ("prism.db", "supp.db", "supp-mac.db")]
        temporary = OUT.with_suffix(".tmp")
        temporary.write_text(page(data[0], data[1] + data[2]), "utf-8")
        os.replace(temporary, OUT)
        time.sleep(2)


if __name__ == "__main__":
    main()
