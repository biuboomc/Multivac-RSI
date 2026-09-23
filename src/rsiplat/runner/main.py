"""Container entrypoint for the rsiplat agent runner image."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from rsiplat.generation import PLATFORM_MOUNT_ROOT
from rsiplat.runner import ensure_all_surfaces, list_harnesses, load_harness
from rsiplat.runner.engines import KNOWN_ENGINES


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="rsi-agent-runner", description="RSI agent runner (pluggable open-source harness)")
    p.add_argument("--harness", default=os.environ.get("RSI_HARNESS", "stub"),
                   help="open-source harness adapter id (default: stub)")
    p.add_argument("--workdir", default=os.environ.get("RSI_WORKDIR", "/workspace"),
                   help="agent work directory inside the container")
    p.add_argument("--prompt", default=None, help="optional one-shot prompt for smoke tests")
    p.add_argument("--session-id", default="smoke")
    p.add_argument("--health", action="store_true", help="print harness capabilities as JSON and exit")
    p.add_argument("--list", action="store_true", help="list known open-source harness ids")
    p.add_argument("--init-surfaces", action="store_true",
                   help="create harness/{stub,dsh,codex,opencode,pi}/ trees and exit")
    p.add_argument("--own-loop", action="store_true",
                   help="DEPRECATED / non-product: multi-turn container-owned loop. "
                        "Product default is a free-exploration harness session "
                        "(single run_turn / agent_cpu); Host does not stage InnerLoop")
    p.add_argument("--max-turns", type=int, default=0,
                   help="own-loop safety cap; 0 means only the agent stops")
    args = p.parse_args(argv)

    if args.list:
        print(json.dumps({"harnesses": list_harnesses()}, ensure_ascii=False))
        return 0

    workdir = Path(args.workdir)
    if args.init_surfaces:
        surfaces = ensure_all_surfaces(workdir, KNOWN_ENGINES)
        print(json.dumps({
            "ok": True,
            "workdir": str(workdir),
            "engines": {k: s.list_files() for k, s in surfaces.items()},
        }, ensure_ascii=False))
        return 0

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
            "known": list_harnesses(),
        }, ensure_ascii=False))
        return 0

    gate = os.environ.get("RSI_AGENT_GATE")
    # Production default mount root. If absent, HarnessSurface falls back to workdir/harness.
    # Unit tests omit mount_root so they never accidentally follow a host /workspace/mount_space.
    start_cfg: dict = {"harness": args.harness, "mount_root": str(PLATFORM_MOUNT_ROOT)}
    if gate:
        start_cfg["agent_gate"] = gate
    harness.start(workdir=workdir, config=start_cfg)
    try:
        from rsiplat.initialization import prepare_turn_prompt, write_opening_brief

        # Product hard step: always materialize + inject opening brief as first
        # user content for this runner process (names .rsi/inventory.json).
        write_opening_brief(workdir, engine_id=args.harness)
        raw_prompt = args.prompt if args.prompt is not None else os.environ.get("RSI_PROMPT")
        prompt = prepare_turn_prompt(workdir, raw_prompt, engine_id=args.harness)
        if args.own_loop:
            from rsiplat.runner.own_loop import run_owned_session

            cap = args.max_turns if args.max_turns > 0 else None
            report = run_owned_session(
                harness,
                prompt=prompt,
                workdir=workdir,
                session_id=args.session_id,
                max_turns=cap,
            )
            ok = report.get("stop") != "turn_error"
            print(json.dumps({"ok": ok, "harness": caps.name, **report}, ensure_ascii=False))
            return 0 if ok else 1
        result = harness.run_turn(prompt, session_id=args.session_id)
        print(json.dumps({
            "ok": result.status == "ok",
            "status": result.status,
            "error": result.error,
            "harness": caps.name,
            "messages": [
                {"role": m.role, "content": m.content, "meta": dict(m.meta or {})}
                for m in result.messages
            ],
        }, ensure_ascii=False))
        return 0 if result.status == "ok" else 1
    finally:
        harness.stop()


if __name__ == "__main__":
    raise SystemExit(main())
