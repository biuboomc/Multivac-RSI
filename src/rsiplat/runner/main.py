"""Container entrypoint for the rsiplat agent runner image."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from rsiplat.runner import load_harness


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="rsi-agent-runner", description="RSI agent runner (pluggable open-source harness)")
    p.add_argument("--harness", default=os.environ.get("RSI_HARNESS", "stub"),
                   help="open-source harness adapter id (default: stub)")
    p.add_argument("--workdir", default=os.environ.get("RSI_WORKDIR", "/workspace"),
                   help="agent work directory inside the container")
    p.add_argument("--prompt", default=None, help="optional one-shot prompt for smoke tests")
    p.add_argument("--session-id", default="smoke")
    p.add_argument("--health", action="store_true", help="print harness capabilities as JSON and exit")
    args = p.parse_args(argv)

    harness = load_harness(args.harness)
    caps = harness.capabilities()
    if not caps.open_source:
        print(json.dumps({"ok": False, "error": "harness not open source", "name": caps.name}), file=sys.stderr)
        return 2

    if args.health:
        print(json.dumps({
            "ok": True,
            "harness": caps.name,
            "open_source": caps.open_source,
            "sessions": caps.sessions,
            "tools": caps.tools,
            "subagents": caps.subagents,
            "notes": list(caps.notes),
        }, ensure_ascii=False))
        return 0

    workdir = Path(args.workdir)
    harness.start(workdir=workdir, config={"harness": args.harness})
    try:
        prompt = args.prompt or os.environ.get("RSI_PROMPT") or "health-check"
        result = harness.run_turn(prompt, session_id=args.session_id)
        print(json.dumps({
            "ok": result.status == "ok",
            "status": result.status,
            "error": result.error,
            "harness": caps.name,
            "messages": [{"role": m.role, "content": m.content} for m in result.messages],
        }, ensure_ascii=False))
        return 0 if result.status == "ok" else 1
    finally:
        harness.stop()


if __name__ == "__main__":
    raise SystemExit(main())
