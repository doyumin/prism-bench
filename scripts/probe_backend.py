"""Capability probe for a local OpenAI-compatible backend. NOT trials, never part of results.

Usage: python scripts/probe_backend.py MODEL OUT.json [BASE_URL]
Checks whether the seed is honoured, how reasoning can be switched, and what errors look like.
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx

from prism.config import is_loopback

PROMPT = "Invent a short riddle about a river and answer it. End with a line FINAL: answer."


def main() -> None:
    model, out = sys.argv[1], Path(sys.argv[2])
    base = sys.argv[3] if len(sys.argv) > 3 else "http://127.0.0.1:1234"
    if not is_loopback(base):
        sys.exit("Only loopback endpoints may be probed")
    client = httpx.Client(base_url=base, trust_env=False, timeout=600)
    log: list[dict[str, Any]] = []

    def ask(label: str, **changes: Any) -> dict[str, Any]:
        body = {
            "model": model,
            "messages": [{"role": "user", "content": PROMPT}],
            "temperature": 0.4,
            "seed": 11,
            "max_tokens": 2048,
        } | changes
        start = time.perf_counter()
        response = client.post("/v1/chat/completions", json=body)
        try:
            reply: Any = response.json()
        except ValueError:
            reply = response.text
        entry = {
            "label": label,
            "request": body if len(str(body)) < 5000 else "(long request omitted)",
            "status": response.status_code,
            "seconds": round(time.perf_counter() - start, 2),
            "response": reply,
        }
        log.append(entry)
        choice = (reply.get("choices") or [{}])[0] if isinstance(reply, dict) else {}
        message = choice.get("message", {})
        thinking = message.get("reasoning_content") or message.get("reasoning") or ""
        print(
            f"{label:22} {response.status_code} {entry['seconds']:6}s "
            f"finish={choice.get('finish_reason')} content={len(message.get('content') or '')} "
            f"reasoning={len(thinking)} keys={sorted(message)}"
        )
        if response.status_code != 200 or not choice:
            print("   ", str(reply)[:400])
        else:
            print("    usage", json.dumps(reply.get("usage")))
        return {"content": message.get("content"), "thinking": thinking}

    first = ask("seed 11 a")
    print("same seed identical:", first == ask("seed 11 b"))
    print("other seed identical:", first == ask("seed 12", seed=12))
    with ThreadPoolExecutor(4) as pool:
        batch = list(pool.map(lambda n: ask(f"seed 11 parallel {n}"), range(4)))
    print("parallel identical to solo:", [first == reply for reply in batch])
    ask("reasoning_effort none", reasoning_effort="none")
    ask("reasoning_effort high", reasoning_effort="high")
    ask("reasoning off", reasoning="off")
    ask("reasoning on", reasoning="on")
    ask("bad reasoning_effort", reasoning_effort="bogus")
    ask("length stop", max_tokens=20)
    ask("unknown model", model="prism-no-such-model")
    ask("context overflow", messages=[{"role": "user", "content": "river " * 12000}], max_tokens=16)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
