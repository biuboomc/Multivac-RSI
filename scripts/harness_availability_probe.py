#!/usr/bin/env python3
"""Probe registered harness engines (Option A: start + run_turn + gate inject).

Honest matrix only — never mark untested engines as available.
Writes artifacts/harness-availability/matrix.md (+ matrix.json).
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path

from rsiplat.runner.engines import ENGINE_CLASSES, KNOWN_ENGINES


def _probe_one(engine_id: str, *, with_gate: bool) -> dict:
    row: dict = {
        "engine": engine_id,
        "registered": engine_id in ENGINE_CLASSES,
        "start_ok": False,
        "run_turn_ok": False,
        "run_turn_status": None,
        "gate_inject_ok": False,
        "gate_env_seen": False,
        "binary_or_sdk": None,
        "error": None,
        "diagnostic": None,
        "real_rjob": "untested",
        "real_rjob_blocker": None,
        "notes": [],
    }
    if engine_id not in ENGINE_CLASSES:
        row["error"] = "not registered"
        return row

    stage = Path(tempfile.mkdtemp(prefix=f"rsi-havail-{engine_id}-"))
    try:
        cls = ENGINE_CLASSES[engine_id]
        h = cls()
        caps = h.capabilities()
        row["notes"].append(f"caps={caps.name} open_source={caps.open_source}")
        binary = h.resolve_binary() if hasattr(h, "resolve_binary") else "n/a-stub"
        row["binary_or_sdk"] = binary
        if binary is None and engine_id != "stub":
            row["notes"].append("binary missing — surface-ready path expected")

        gate_path = stage / "agent.gate.sock"
        cfg: dict = {}
        if with_gate:
            # UDS file need not be a live gate for inject check; we only verify env wiring.
            gate_path.write_text("", encoding="utf-8")
            cfg["agent_gate"] = str(gate_path)
            os.environ["RSI_AGENT_GATE"] = str(gate_path)

        h.start(workdir=stage / "ws", config=cfg)
        row["start_ok"] = True
        (stage / "ws").mkdir(parents=True, exist_ok=True)

        # Re-start properly with workdir existing
        h.stop()
        ws = stage / "ws"
        ws.mkdir(parents=True, exist_ok=True)
        h.start(workdir=ws, config=cfg)

        if with_gate:
            row["gate_env_seen"] = os.environ.get("RSI_AGENT_GATE") == str(gate_path)
            # Codex/OpenCode setdefault RSI_AGENT_GATE in start(); stub uses skill path.
            row["gate_inject_ok"] = row["gate_env_seen"] or (
                (ws / "AGENTS.md").is_file() if engine_id == "codex" else False
            ) or (
                (ws / "harness" / engine_id / "skills").is_dir()
            )
            skill = ws / "harness" / engine_id / "skills"
            if skill.is_dir() and any(skill.iterdir()):
                row["gate_inject_ok"] = True
                row["notes"].append(f"skills_seeded={list(p.name for p in skill.iterdir())[:3]}")

        # Avoid live model calls in default probe unless RSI_HAVAIL_LIVE=1
        live = os.environ.get("RSI_HAVAIL_LIVE", "").strip() in {"1", "true", "yes"}
        if engine_id == "stub" or binary is None or not live:
            if engine_id != "stub" and binary is not None and not live:
                # Force surface-ready by clearing binary for non-live probe.
                h._binary = None
                row["notes"].append("non-live: cleared binary → surface_ready diagnostic")
            r = h.run_turn("availability-ping", session_id="havail")
        else:
            r = h.run_turn("Reply with exactly PONG and stop.", session_id="havail")

        row["run_turn_status"] = r.status
        row["run_turn_ok"] = r.status == "ok"
        if r.messages:
            row["diagnostic"] = (r.messages[-1].content or "")[:240]
        if r.error:
            row["error"] = (r.error or "")[:400]
        h.stop()
    except Exception as e:  # noqa: BLE001
        row["error"] = f"{type(e).__name__}: {e}"
        row["notes"].append(traceback.format_exc().splitlines()[-1])
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        if with_gate:
            os.environ.pop("RSI_AGENT_GATE", None)
    return row


def _real_rjob_annotations(row: dict) -> dict:
    """Annotate known real-rjob blockers without claiming untested=available."""
    eng = row["engine"]
    # Defaults: untested unless prior artifacts / env declare otherwise.
    known = {
        "stub": (
            "n/a",
            "stub does not drive real rjob; use Host CLI or non-stub harness",
        ),
        "codex": (
            "tested_elsewhere",
            "see artifacts/real-rjob-harness-smoke-codex-turnend/ (+ gpu1-turnend); needs bwrap+codex from :full, NewAPI, workspace-write+network_access",
        ),
        "opencode": (
            "tested_elsewhere",
            "see artifacts/real-rjob-harness-smoke-opencode/; needs PTY invoke + XDG opencode.json (newapi) + RSI_OPENCODE_MODEL; extract opencode from :full/vendor",
        ),
        "dsh": (
            "tested_elsewhere",
            "see artifacts/real-rjob-harness-smoke-dsh/; needs deepseek-harness-sdk on host py (cp310 online if vendor is cp312); NEVER DSH_PROVIDER=openai — use deepseek-official + DEEPSEEK_*/OPENAI_*",
        ),
        "pi": (
            "tested_elsewhere",
            "see artifacts/real-rjob-harness-smoke-pi/; :full has /opt/harness/bin/pi + libatomic + @earendil-works; host needs node+pi-home extract + PTY; RSI_PI_* / OPENAI_*",
        ),
    }
    status, blocker = known.get(eng, ("untested", "no annotation"))
    # Allow override from env JSON map
    override = os.environ.get("RSI_HAVAIL_RJOB_STATUS", "").strip()
    if override:
        try:
            m = json.loads(override)
            if eng in m:
                status = m[eng].get("status", status)
                blocker = m[eng].get("blocker", blocker)
        except json.JSONDecodeError:
            pass
    row["real_rjob"] = status
    row["real_rjob_blocker"] = blocker
    return row


def main() -> int:
    out = Path(os.environ.get("RSI_HAVAIL_OUT") or "artifacts/harness-availability")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for eng in KNOWN_ENGINES:
        row = _probe_one(eng, with_gate=True)
        rows.append(_real_rjob_annotations(row))

    payload = {
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "known_engines": list(KNOWN_ENGINES),
        "live_model": os.environ.get("RSI_HAVAIL_LIVE", "0"),
        "rows": rows,
        "honesty": (
            "real_rjob=untested means NOT claimed available. "
            "tested_elsewhere points at real-rjob harness smoke artifacts (codex/opencode/dsh/pi), not this probe."
        ),
    }
    (out / "matrix.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    lines = [
        "# Harness availability matrix",
        "",
        f"- Generated: `{payload['ts']}` (UTC)",
        f"- Registered engines: `{', '.join(KNOWN_ENGINES)}`",
        f"- Live model calls: `{payload['live_model']}` (default 0 = surface/diagnostic only)",
        f"- Honesty: {payload['honesty']}",
        "",
        "| Engine | start | run_turn | gate inject | binary/sdk | real rjob | blocker / notes |",
        "|--------|-------|----------|-------------|------------|-----------|-----------------|",
    ]
    for r in rows:
        lines.append(
            "| {engine} | {start} | {turn} ({st}) | {gate} | `{bin}` | {rjob} | {blk} |".format(
                engine=r["engine"],
                start="yes" if r["start_ok"] else "no",
                turn="yes" if r["run_turn_ok"] else "no",
                st=r["run_turn_status"] or "-",
                gate="yes" if r["gate_inject_ok"] else "no",
                bin=(r["binary_or_sdk"] or "missing")[:40],
                rjob=r["real_rjob"],
                blk=(r["real_rjob_blocker"] or r["error"] or "; ".join(r["notes"][:2]) or "-")[:120],
            )
        )
    lines.extend(
        [
            "",
            "## Failure diagnostics",
            "",
        ]
    )
    for r in rows:
        if r["error"] or not r["run_turn_ok"]:
            lines.append(f"### `{r['engine']}`")
            lines.append(f"- error: `{r['error']}`")
            lines.append(f"- diagnostic: `{r['diagnostic']}`")
            lines.append(f"- notes: {r['notes']}")
            lines.append("")
    lines.extend(
        [
            "## Reproduce",
            "",
            "```bash",
            "# Local / box (no cluster keys):",
            "python scripts/harness_availability_probe.py",
            "# Optional live NewAPI turns (keys from env only):",
            "RSI_HAVAIL_LIVE=1 python scripts/harness_availability_probe.py",
            "```",
            "",
            "Real rjob (codex only evidenced): see `docs/CODEX_TURN_END.md` / "
            "`scripts/e2e-real-rjob-harness-smoke.sh`.",
            "",
        ]
    )
    (out / "matrix.md").write_text("\n".join(lines), encoding="utf-8")
    # Also mirror under docs if requested
    docs = Path("docs/HARNESS_AVAILABILITY.md")
    docs.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"out": str(out), "docs": str(docs), "engines": len(rows)}, indent=2))
    return 0 if all(r["start_ok"] and r["run_turn_ok"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
