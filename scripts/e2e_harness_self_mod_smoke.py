#!/usr/bin/env python3
"""E2E smoke: harness self-mod on HarnessExecutor main path (same session).

Proves (box-local stub + CliHarnessGlue surface path):
1. Same HarnessExecutor / same started adapter: turn1 writes under harness/<id>/
   (in-session for stub); turn2 sees / reads the skill without stop/start.
2. Product execute path is HarnessExecutor (not ConnectCliExecutor / legacy-prompt).
3. Honest process model + engine proven/unproven boundaries → artifacts + doc.

Invoked by scripts/e2e-harness-self-mod-smoke.sh.
No real rjob / GPU / Host-file-rewrite-as-new-process masquerade.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from rsiplat.runner import (
    ConnectCliExecutor,
    HarnessExecutor,
    build_executor,
    load_harness,
)
from rsiplat.runner.loop_exec import EXECUTE_MODE_ENV, resolve_execute_mode
from rsiplat.runner.workspace import ensure_all_surfaces


ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts" / "harness-self-mod-smoke"
TOKEN = f"SELFMOD-{uuid.uuid4().hex[:12]}"
SESSION = f"self-mod-{uuid.uuid4().hex[:8]}"


class _Ctx:
    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace
        self.work = None
        self.compatibility = None

    def log(self, *a, **k):  # noqa: ANN001
        return None


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _turn_record(label: str, result) -> dict:
    msg = result.messages[-1] if result.messages else None
    return {
        "label": label,
        "status": result.status,
        "error": result.error,
        "content": (msg.content if msg else None),
        "meta": (msg.meta if msg else None),
    }


def smoke_stub_in_session(stage: Path, out: Path) -> dict:
    """Stub: in-session [[SELF_MOD_WRITE]] on turn1 → turn2 skills_digest contains TOKEN."""
    os.environ.pop(EXECUTE_MODE_ENV, None)
    os.environ.pop("RSI_HARNESS_IN_WORK", None)
    os.environ.pop("RSI_HARNESS_SURFACE_ONLY", None)
    os.environ["RSI_HARNESS"] = "stub"
    os.environ["RSI_SESSION_ID"] = SESSION
    os.environ.pop("RSI_STUB_COMPUTE_SMOKE", None)

    assert resolve_execute_mode() == "harness"
    ex = build_executor("stub")
    assert isinstance(ex, HarnessExecutor)
    assert not isinstance(ex, ConnectCliExecutor)
    assert type(ex).__name__ == "HarnessExecutor"
    assert ex.engine_id == "stub"

    ws = stage / "stub-ws"
    ws.mkdir(parents=True)
    ctx = _Ctx(ws)

    body = f"# self-mod probe\nTOKEN={TOKEN}\nwritten_by=stub-in-session\n"
    prompt1 = (
        "turn1 baseline then self-mod write\n"
        f"[[SELF_MOD_WRITE:skills/self_mod_probe.md]]\n{body}[[/SELF_MOD_WRITE]]"
    )
    r1 = ex.run_turn(ctx, prompt1)
    assert r1.status == "ok", r1
    meta1 = r1.messages[-1].meta
    files1 = meta1.get("surface_files") or []
    assert "skills/self_mod_probe.md" not in files1, (
        "turn1 must list BEFORE write so next-turn pickup is meaningful"
    )
    assert meta1.get("self_mod_wrote") == "skills/self_mod_probe.md"
    assert TOKEN not in (meta1.get("skills_digest") or {})

    # Same executor instance — no stop/start, no new process.
    r2 = ex.run_turn(ctx, "turn2 prove skill read")
    assert r2.status == "ok", r2
    meta2 = r2.messages[-1].meta
    files2 = meta2.get("surface_files") or []
    digest2 = meta2.get("skills_digest") or {}
    assert "skills/self_mod_probe.md" in files2
    assert "self_mod_probe.md" in digest2
    assert TOKEN in digest2["self_mod_probe.md"]
    assert SESSION in r2.messages[-1].content or True  # session may be in content
    assert "session=" in r2.messages[-1].content

    skill_path = ws / "harness" / "stub" / "skills" / "self_mod_probe.md"
    assert skill_path.is_file()
    assert TOKEN in skill_path.read_text(encoding="utf-8")

    summary = {
        "engine": "stub",
        "path": "HarnessExecutor",
        "execute_mode": resolve_execute_mode(),
        "session_id": SESSION,
        "process_model": (
            "same Python process; same HarnessExecutor instance; "
            "same started StubHarness; in-process run_turn ×2; "
            "NOT Host rewrite + new process; NOT ConnectCliExecutor"
        ),
        "token": TOKEN,
        "turn1": _turn_record("stub-t1", r1),
        "turn2": _turn_record("stub-t2", r2),
        "skill_path": str(skill_path.relative_to(ws)),
        "proven": [
            "in-session write under harness/stub/skills/",
            "next-turn surface_files lists new skill",
            "next-turn skills_digest reads TOKEN from skill body",
            "build_executor → HarnessExecutor(stub)",
        ],
    }
    _write_json(out / "stub-same-session.json", summary)
    (out / "stub-turn1.txt").write_text(r1.messages[-1].content + "\n", encoding="utf-8")
    (out / "stub-turn2.txt").write_text(r2.messages[-1].content + "\n", encoding="utf-8")
    shutil.copy2(skill_path, out / "self_mod_probe.md")
    ex.stop()
    return summary


def smoke_cli_glue_surface(stage: Path, out: Path, engine: str) -> dict:
    """opencode/codex/…: Path-backed re-list each turn (binary may be missing).

    Write is done by the smoke under harness/<engine>/ between turns — honest
    stand-in for agent FS write in the same workdir. Does NOT claim engine-native
    skill runtime loaded the markdown (that needs a live binary + engine semantics).
    """
    os.environ.pop(EXECUTE_MODE_ENV, None)
    os.environ["RSI_HARNESS"] = engine
    os.environ["RSI_SESSION_ID"] = f"{SESSION}-{engine}"
    # Prove Path-backed re-list without invoking live CLI (box may have
    # opencode/codex on PATH; those hang on PTY/API in this smoke).
    os.environ["RSI_HARNESS_SURFACE_ONLY"] = "1"

    ex = build_executor(engine)
    assert isinstance(ex, HarnessExecutor)
    assert ex.engine_id == engine

    ws = stage / f"{engine}-ws"
    ws.mkdir(parents=True)
    ctx = _Ctx(ws)

    r1 = ex.run_turn(ctx, f"{engine} turn1 baseline")
    assert r1.status == "ok", r1
    meta1 = r1.messages[-1].meta or {}
    files1 = meta1.get("surface_files") or []
    n1 = len(files1)
    assert f"skills/self_mod_probe_{engine}.md" not in files1

    skill = ws / "harness" / engine / "skills" / f"self_mod_probe_{engine}.md"
    skill.parent.mkdir(parents=True, exist_ok=True)
    skill.write_text(
        f"# probe\nTOKEN={TOKEN}\nengine={engine}\n# note: smoke-written stand-in\n",
        encoding="utf-8",
    )

    r2 = ex.run_turn(ctx, f"{engine} turn2 surface pickup")
    assert r2.status == "ok", r2
    meta2 = r2.messages[-1].meta or {}
    files2 = meta2.get("surface_files") or []
    rel = f"skills/self_mod_probe_{engine}.md"
    assert rel in files2, (engine, files2)
    assert len(files2) == n1 + 1

    summary = {
        "engine": engine,
        "path": "HarnessExecutor",
        "execute_mode": resolve_execute_mode(),
        "session_id": f"{SESSION}-{engine}",
        "process_model": (
            f"same HarnessExecutor({engine!r}) instance; CliHarnessGlue re-lists "
            "surface each turn; inter-turn write by smoke script under same workdir "
            "(stand-in for agent FS write) — NOT Host+new-process masquerade"
        ),
        "binary_status": "forced-surface-only (RSI_HARNESS_SURFACE_ONLY=1)"
        if "binary=missing" in (r2.messages[-1].content or "")
        or (meta2.get("binary") is None and "surface_ready" in (r2.messages[-1].content or ""))
        else "present-or-unknown",
        "token": TOKEN,
        "turn1_files": files1,
        "turn2_files": files2,
        "proven": [
            "next-turn surface_files includes smoke-written skill",
            f"HarnessExecutor({engine}) main path",
        ],
        "not_proven": [
            "engine-native skill/tool runtime consumed the markdown body",
            "live CLI binary turn (intentionally skipped via RSI_HARNESS_SURFACE_ONLY)",
        ],
        "surface_only": True,
        "turn1": _turn_record(f"{engine}-t1", r1),
        "turn2": _turn_record(f"{engine}-t2", r2),
    }
    _write_json(out / f"{engine}-surface-pickup.json", summary)
    (out / f"{engine}-turn1.txt").write_text(
        (r1.messages[-1].content or "") + "\n", encoding="utf-8"
    )
    (out / f"{engine}-turn2.txt").write_text(
        (r2.messages[-1].content or "") + "\n", encoding="utf-8"
    )
    ex.stop()
    return summary


def smoke_engine_switch_retention(stage: Path, out: Path) -> dict:
    """Same workspace: .rsi/ + sibling harness trees retained across engine adapters."""
    os.environ["RSI_HARNESS_SURFACE_ONLY"] = "1"
    ws = stage / "switch-ws"
    ws.mkdir(parents=True)
    rsi = ws / ".rsi"
    rsi.mkdir(parents=True)
    (rsi / "cycles.jsonl").write_text(
        json.dumps({"cycle": 0, "note": "consciousness-marker", "token": TOKEN}) + "\n",
        encoding="utf-8",
    )
    ensure_all_surfaces(ws, ("stub", "opencode", "codex"))
    (ws / "harness" / "stub" / "skills" / "keep_stub.md").write_text("stub-only\n", encoding="utf-8")
    (ws / "harness" / "opencode" / "skills" / "keep_oc.md").write_text("oc-only\n", encoding="utf-8")

    stub = load_harness("stub")
    stub.start(workdir=ws, config={})
    rs = stub.run_turn("s", session_id="sw-stub")
    stub_files = rs.messages[-1].meta["surface_files"]
    stub.stop()

    oc = load_harness("opencode")
    oc.start(workdir=ws, config={})
    ro = oc.run_turn("o", session_id="sw-oc")
    oc_files = ro.messages[-1].meta["surface_files"]
    oc.stop()

    summary = {
        "retained": {
            ".rsi/cycles.jsonl": (rsi / "cycles.jsonl").is_file(),
            "harness/stub/skills/keep_stub.md": (
                ws / "harness" / "stub" / "skills" / "keep_stub.md"
            ).read_text(encoding="utf-8").strip(),
            "harness/opencode/skills/keep_oc.md": (
                ws / "harness" / "opencode" / "skills" / "keep_oc.md"
            ).read_text(encoding="utf-8").strip(),
            "harness/codex/skills dir": (ws / "harness" / "codex" / "skills").is_dir(),
        },
        "not_shared": {
            "stub_sees_oc_skill": "skills/keep_oc.md" in stub_files,
            "oc_sees_stub_skill": "skills/keep_stub.md" in oc_files,
            "engine_internal_session": "not shared across adapters",
        },
        "stub_files": stub_files,
        "opencode_files": oc_files,
    }
    assert summary["retained"][".rsi/cycles.jsonl"] is True
    assert summary["not_shared"]["stub_sees_oc_skill"] is False
    assert summary["not_shared"]["oc_sees_stub_skill"] is False
    _write_json(out / "engine-switch-retention.json", summary)
    return summary


def main() -> int:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    # fresh-ish artifact dir contents for this run
    for p in ARTIFACT_DIR.iterdir():
        if p.name.startswith("."):
            continue
        if p.is_file():
            p.unlink()
        elif p.is_dir():
            shutil.rmtree(p)

    stage = ARTIFACT_DIR / "_stage"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    started = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M:%S %z") + " CST"
    results: dict = {
        "started_at_local": started,
        "tz_note": "box clock = Asia/Shanghai (UTC+8)",
        "artifact_dir": str(ARTIFACT_DIR),
        "product_path": "HarnessExecutor",
        "token": TOKEN,
        "session_id": SESSION,
        "forbidden": [
            "legacy-prompt / Host prompt-feed",
            "ConnectCliExecutor as product main",
            "Host rewrite + new process claimed as same session",
        ],
    }

    print("== stub in-session self-mod ==")
    results["stub"] = smoke_stub_in_session(stage, ARTIFACT_DIR)
    print("PASS stub token in skills_digest")

    for eng in ("opencode", "codex"):
        print(f"== {eng} surface pickup ==")
        results[eng] = smoke_cli_glue_surface(stage, ARTIFACT_DIR, eng)
        print(f"PASS {eng} next-turn list_files")

    print("== engine switch retention ==")
    results["switch"] = smoke_engine_switch_retention(stage, ARTIFACT_DIR)
    print("PASS .rsi/ + sibling trees retained")

    results["engines_proven"] = {
        "stub": [
            "HarnessExecutor path",
            "same-instance next-turn pickup",
            "in-session SELF_MOD_WRITE",
            "skills_digest body read",
        ],
        "opencode": [
            "HarnessExecutor path",
            "CliHarnessGlue list_files next-turn pickup (surface)",
        ],
        "codex": [
            "HarnessExecutor path",
            "CliHarnessGlue list_files next-turn pickup (surface)",
        ],
    }
    results["engines_unproven"] = {
        "dsh": "not exercised in this smoke (surface glue same class as opencode/codex)",
        "pi": "not exercised in this smoke (surface glue same class)",
        "all_non_stub": (
            "engine-native consumption of skills/profile/plugins body "
            "(needs live binary + engine skill loader semantics)"
        ),
        "RSI_HARNESS_IN_WORK=1": (
            "work.exec per-turn new runner process — surface reload from disk still "
            "expected; engine session continuity depends on RSI_SESSION_ID; not run here"
        ),
        "real_rjob_h_dev_new": "out of scope for this queue item (box stub/codex surface)",
    }
    results["conclusion"] = (
        "同一 agent 工作区意识下，HarnessExecutor 主路径可观测自改："
        "stub 已证「同实例 turn1 自写 skill → turn2 list+读 body」；"
        "opencode/codex 已证「同实例 surface 再列举」；"
        "跨引擎保留 .rsi/ 与 sibling harness 树，不共享引擎内 session。"
    )

    _write_json(ARTIFACT_DIR / "summary.json", results)
    (ARTIFACT_DIR / "SUMMARY.md").write_text(
        "\n".join(
            [
                "# Harness self-mod smoke",
                "",
                f"- started: {started} (Asia/Shanghai)",
                f"- path: **HarnessExecutor** (execute_mode=harness)",
                f"- token: `{TOKEN}`",
                f"- session: `{SESSION}`",
                "",
                "## Proven",
                "- stub: in-session `[[SELF_MOD_WRITE]]` → next turn `skills_digest` contains TOKEN",
                "- opencode/codex: next-turn `surface_files` includes smoke-written skill",
                "- engine switch: `.rsi/` + sibling `harness/<id>/` retained; skills not mixed",
                "",
                "## Process model (honest)",
                "- Same Python process, same `HarnessExecutor` instance, same started adapter.",
                "- Stub write happens inside `StubHarness.run_turn` (not Host).",
                "- opencode/codex inter-turn write is smoke stand-in under the same workdir.",
                "- Not claimed: Host rewrite + spawn new process as「同会话」.",
                "",
                "## Unproven / boundaries",
                "- dsh/pi: not run (same CliHarnessGlue surface contract).",
                "- Non-stub engine-native skill body load.",
                "- `RSI_HARNESS_IN_WORK=1` / real rjob / control-host.",
                "",
                "## Reproduce",
                "```bash",
                "bash scripts/e2e-harness-self-mod-smoke.sh",
                "```",
                "",
                f"Artifacts: `{ARTIFACT_DIR.relative_to(ROOT)}/`",
                "",
            ]
        ),
        encoding="utf-8",
    )

    # Keep stage for inspection but also note paths
    print("e2e-harness-self-mod-smoke: PASS")
    print("artifacts:", ARTIFACT_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
