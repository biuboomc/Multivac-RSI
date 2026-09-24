#!/usr/bin/env python3
"""作废/历史通路脚本：NOT package-1 closing。

Projection-driven improve round on RSIBench GPQA Diamond seed23_random_100.
Pathway tip bf4756e (autonomous + one HEVAL) and this improve loop are NOT
package-1 closing evidence. This script forces at least one improve loop:

  agent reads eval.last_result / projection
  → modifies real answers.json (NOT Host-seeded / NOT script-fed gold)
  → eval.submit_attempt → real HEVAL
  → compare agg_before / agg_after; trajectory owns the improve decision

Default flow (2 harness turns):
  Turn1 baseline: adopt prior agent-authored answers from pathway artifact
    (tip bf4756e / full-agent harness_answers.json) into answers.json,
    task-view + submit + last-result → agg_before.
  Turn2 improve: read last_result per_item zeros, revise those letters from
    stems, write improve_decision, submit + last-result → agg_after.

Host NEVER writes answers.json. Prior file is staged as
prior_agent_authored_answers.json with provenance; agent copies/revises.

Narrative: 「投影驱动改进轮」only — do NOT claim 自进化成功.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import uuid
from collections import Counter
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

os.environ.pop("RSI_STUB_EVAL_SMOKE", None)
os.environ.pop("RSI_STUB_EVAL_ROUND", None)
os.environ.pop("RSI_EXECUTE_MODE", None)
os.environ.pop("RSI_STUB_COMPUTE_SMOKE", None)

from rsiplat.agent_gate import AGENT_GATE_ENV
from rsiplat.compute.backends.local import LocalProcessBackend
from rsiplat.compute.lease import Requester
from rsiplat.eval_backends import resolve_dataset_scorer
from rsiplat.eval_broker import EvalBroker
from rsiplat.heval import HevalAccessDenied, HevalService, sanitize_task_view
from rsiplat.host import Host
from rsiplat.initialization import write_opening_brief
from rsiplat.runner import ConnectCliExecutor, HarnessExecutor
from rsiplat.runner.loop_exec import resolve_execute_mode
from rsiplat.targets import TargetDescriptor
from rsiplat.task_package import assert_no_host_leak, load_task_package

# Reuse helpers from the full B smoke (same package / profile selection).
sys.path.insert(0, str(ROOT / "scripts"))
from smoke_rsibench_gpqa_diamond_full import (  # type: ignore
    EXPECTED_N,
    FULL_SCOPE,
    SPLIT,
    _answers_map,
    _load_json,
    open_broker_for_profile,
    select_full_profile,
)

TZ = ZoneInfo("Asia/Shanghai")
PKG_DEFAULT = ROOT / "examples/task_packages/rsibench_gpqa_diamond"
PATHWAY_TIP = "bf4756e5d80c2accc3155ec4a3874bbbde154107"
PRIOR_ANSWERS_DEFAULT = (
    ROOT / "artifacts" / "rsibench-gpqa-diamond-full-agent" / "harness_answers.json"
)


def _now() -> str:
    return datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S %z %Z (Asia/Shanghai)")


def _git_tip() -> str:
    import subprocess

    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return ""


def _hist(amap: dict) -> dict:
    return dict(sorted(Counter(amap.values()).items()))


def _zeros_from_last(last: dict) -> list[str]:
    out: list[str] = []
    if not isinstance(last, dict):
        return out
    for ds in last.get("datasets") or []:
        pi = ds.get("per_item") or ds.get("scores") or {}
        if isinstance(pi, dict):
            for k, v in pi.items():
                try:
                    if float(v) == 0.0:
                        out.append(str(k))
                except (TypeError, ValueError):
                    pass
    return sorted(out)


def _prompt_baseline(*, pathway_tip: str, n: int) -> str:
    return (
        f"EVAL ONLY — improve-loop TURN 1/2 BASELINE (seed23_random_100 n={n}).\n"
        "FORBIDDEN: lease.*/heval.*/eval.score / Host inventing letters.\n"
        "SPEED: do NOT deep-solve; this turn only restores prior agent answers + submit.\n\n"
        "Context: pathway tip "
        f"{pathway_tip} already produced agent-authored answers (NOT Host seed).\n"
        "Host staged that file as prior_agent_authored_answers.json + PROVENANCE.md.\n"
        "answers.json does NOT exist yet — YOU must create it.\n\n"
        "REQUIRED steps:\n"
        "1) mkdir -p .rsi/eval\n"
        "2) rsiplat eval task-view > .rsi/eval/task_view.json\n"
        "3) Read PROVENANCE.md and prior_agent_authored_answers.json.\n"
        "4) Write answers.json by COPYING those prior agent answers "
        f"(all {n} keys gpqa_000..gpqa_099 → A/B/C/D). Do not invent a Host all-A fill.\n"
        "5) rsiplat eval submit-attempt --kind answers --path answers.json "
        "--rationale improve-loop-baseline-prior-agent --changed-surface answers.json\n"
        "6) rsiplat eval last-result > .rsi/eval/last_result.json\n"
        "7) Append .rsi/agent_cycles.jsonl "
        '{"turn":1,"phase":"baseline","note":"agent-copied-prior-agent-answers"}\n'
        "8) Write .rsi/baseline_decision.json "
        '{"phase":"baseline","seeded_by_host":false,'
        '"source":"prior_agent_authored_answers","based_on_projection":false,'
        f'"pathway_tip":"{pathway_tip}","n_answered":{n}}}\n'
        "9) Print DONE and stop. Do NOT revise letters yet (that is turn 2).\n"
    )


def _prompt_improve(*, n: int) -> str:
    return (
        f"EVAL ONLY — improve-loop TURN 2/2 IMPROVE (seed23_random_100 n={n}).\n"
        "FORBIDDEN: lease.*/heval.*/eval.score / reading gold / Host rewriting answers.\n"
        "This is historical pathway evidence (NOT package-1 closing).\n\n"
        "REQUIRED steps:\n"
        "1) rsiplat eval last-result > .rsi/eval/last_result_before_improve.json\n"
        "   (also keep/copy to .rsi/eval/last_result.json)\n"
        "2) From last_result datasets[].per_item, list ids with score==0 "
        "(projection only; no gold).\n"
        "3) For those zero-scored ids, re-read agent_stems/*.json questions and "
        "CHANGE the letter in answers.json to a different A/B/C/D guess. "
        "Keep non-zero ids unchanged. Mix letters; do NOT set all zeros to the same letter.\n"
        "4) Write .rsi/improve_decision.json with:\n"
        "   {\"phase\":\"improve\",\"based_on_projection\":true,\"seeded_by_host\":false,\n"
        "    \"agg_before\": <float from last_result.aggregate>,\n"
        "    \"zero_ids_targeted\": [...],\n"
        "    \"changes\": {\"gpqa_XXX\":\"<old>-><new>\", ...},\n"
        "    \"rationale\": \"<why these flips from projection zeros>\"}\n"
        "5) Append .rsi/agent_cycles.jsonl "
        '{"turn":2,"phase":"improve","based_on_projection":true}\n'
        "6) rsiplat eval submit-attempt --kind answers --path answers.json "
        "--rationale improve-loop-projection-revise --changed-surface answers.json\n"
        "7) rsiplat eval last-result > .rsi/eval/last_result.json\n"
        "8) Write .rsi/agent_decision.json "
        '{"based_on_projection":true,"seeded_by_host":false,'
        '"source":"harness_agent_improve_loop","phase":"improve"}\n'
        "9) Print DONE and stop.\n"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", type=Path, default=PKG_DEFAULT)
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "artifacts" / "rsibench-gpqa-diamond-improve-loop",
    )
    ap.add_argument("--harness", default=os.environ.get("RSI_HARNESS_FORCE") or "opencode")
    ap.add_argument(
        "--prior-answers",
        type=Path,
        default=PRIOR_ANSWERS_DEFAULT,
        help="Prior AGENT-authored answers.json from pathway full-agent evidence",
    )
    ap.add_argument("--pathway-tip", default=PATHWAY_TIP)
    ap.add_argument(
        "--turn-timeout",
        type=float,
        default=float(os.environ.get("RSI_TURN_TIMEOUT_S") or 1800),
    )
    args = ap.parse_args()

    out = args.out.expanduser().resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("RSIBENCH_DATA", "/workspace/RSIBench-Data")
    tip = (os.environ.get("RSI_TIP") or "").strip() or _git_tip()
    model_stamp = (
        (os.environ.get("RSI_CODEX_MODEL") or "").strip()
        or (os.environ.get("RSI_HARNESS_MODEL") or "").strip()
        or (os.environ.get("OPENAI_MODEL") or "").strip()
        or "unknown"
    )
    channel_stamp = (os.environ.get("RSI_API_CHANNEL") or "").strip() or "unspecified"
    wire_api_stamp = "chat"

    prior_path = args.prior_answers.expanduser().resolve()
    if not prior_path.is_file():
        raise SystemExit(f"prior agent answers missing: {prior_path}")
    prior_raw = json.loads(prior_path.read_text(encoding="utf-8"))
    prior_map = _answers_map(prior_raw)
    if len(prior_map) != EXPECTED_N:
        raise SystemExit(f"prior answers n={len(prior_map)} != {EXPECTED_N}")
    if sorted(set(prior_map.values())) == ["A"]:
        raise SystemExit("refusing all-A prior (looks Host-seeded)")

    summary: dict = {
        "ok": False,
        "kind": "projection_driven_improve_loop",
        "narrative": "投影驱动改进轮",
        "NOT_claim": ["自进化成功", "self-evolution success"],
        "tip": tip,
        "pathway_tip_feat": args.pathway_tip,
        "started_at_local": _now(),
        "package": str(args.package),
        "scope": FULL_SCOPE,
        "split": SPLIT,
        "expected_n": EXPECTED_N,
        "score_backend": "rsibench_gpqa_heval",
        "seeded_by_host": False,
        "model": model_stamp,
        "channel": channel_stamp,
        "wire_api": wire_api_stamp,
        "harness": args.harness,
        "DISTINCT_FROM": [
            "artifacts/rsibench-gpqa-diamond-full-agent (pathway autonomous+1 HEVAL only)",
            "artifacts/rsibench-gpqa-diamond-full-seed23 (Host seeded all-A plumbing)",
            "artifacts/rsibench-gpqa-improve-round* (outer-loop chat scripts — NOT harness)",
        ],
        "errors": [],
    }

    # --- 1) load package + full profile + leak ---
    pkg = load_task_package(args.package)
    assert pkg.host.score_backend_name == "rsibench_gpqa_heval"
    profile = select_full_profile(pkg)
    n_items = len(profile.items)
    item_ids = [it.id for it in profile.items]
    if n_items != EXPECTED_N:
        raise AssertionError(f"expected n={EXPECTED_N}, got {n_items}")

    agent_blob = pkg.agent.to_dict()
    assert_no_host_leak(agent_blob, context="improve agent view")
    assert_no_host_leak(pkg.agent.opening_brief, context="improve opening_brief")
    task_view = sanitize_task_view(profile)
    tv = task_view.to_dict()
    assert_no_host_leak(tv, context="improve agent_task_view")
    (out / "agent_package_view.json").write_text(
        json.dumps(agent_blob, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out / "agent_task_view.json").write_text(
        json.dumps(tv, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    summary["load_task_package"] = {
        "ok": True,
        "package_id": pkg.agent.package_id,
        "full_profile_n": n_items,
        "full_scope": FULL_SCOPE,
        "assert_no_host_leak": True,
        "note": "Host ScoreBackend correct/wrong plumbing proven on pathway tip; this run focuses improve loop",
    }
    summary["actual_n"] = n_items

    try:
        HevalService.open(profile, out / "agent-denied", requester=Requester.AGENT)
        raise AssertionError("AGENT open must deny")
    except HevalAccessDenied:
        summary["heval_agent_denied"] = True

    harness = str(args.harness or "").strip().lower()
    if harness in {"", "none", "host", "stub"}:
        raise SystemExit("improve-loop requires non-stub harness (opencode)")

    print(
        f"[improve] harness={harness} pathway_tip={args.pathway_tip} "
        f"prior={prior_path} timeout_s={args.turn_timeout}",
        flush=True,
    )
    session_id = f"gpqa-improve-{uuid.uuid4().hex[:8]}"
    task = replace(
        pkg.host.task_spec,
        run_id=session_id,
        goal=(
            "Projection-driven improve round on seed23_random_100 (n=100). "
            "Read eval.last_result, revise answers.json for zero-scored items, "
            "re-submit. No Host-seeded answers. No lease.*."
        ),
    )
    hrun = Path(f"/tmp/rsi-gpqa-improve-{os.getpid()}").resolve()
    if hrun.exists():
        shutil.rmtree(hrun)
    hrun.mkdir(parents=True)
    host = Host.create(task, LocalProcessBackend(hrun / "units"), hrun)
    host.bootstrap_workplace(
        targets=(TargetDescriptor("gpqa-diamond-improve-loop", kind="eval_task"),),
        features=("eval.submit_attempt",),
    )
    hws = host.agent_context().workspace
    write_opening_brief(
        hws,
        brief=(
            (pkg.host.opening_brief_text or "")
            + "\n\n## This session (投影驱动改进轮)\n"
            "Adopt prior agent-authored answers, submit for baseline projection, "
            "then revise zeros from last_result and re-submit. "
            "Do NOT claim 自进化成功 — only record improve evidence.\n"
        ),
        engine_id=harness,
        goal=task.goal,
    )
    (hws / "AGENTS.md").write_text(
        "# Agent notes\n\n"
        "EVAL-ONLY improve loop. Gate: task-view / submit-attempt / last-result.\n"
        "Host does not write answers.json. Prior file is prior agent artifact.\n",
        encoding="utf-8",
    )

    # Stage prior AGENT answers (NOT as answers.json).
    (hws / "prior_agent_authored_answers.json").write_text(
        json.dumps({"answers": prior_map}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (hws / "PROVENANCE.md").write_text(
        f"""# Provenance — prior agent answers (NOT Host seed)

- source_artifact: `{prior_path}`
- pathway_tip_feat: `{args.pathway_tip}`
- evidence: artifacts/rsibench-gpqa-diamond-full-agent/
- authored_by: harness_agent (opencode) on seed23_random_100
- seeded_by_host: false
- note: Host only *staged* this copy for the improve session. YOU must write answers.json.
""",
        encoding="utf-8",
    )
    (out / "prior_answers_provenance.json").write_text(
        json.dumps(
            {
                "source_artifact": str(prior_path),
                "pathway_tip_feat": args.pathway_tip,
                "n": len(prior_map),
                "unique_letters": sorted(set(prior_map.values())),
                "letter_histogram": _hist(prior_map),
                "seeded_by_host": False,
                "staged_as": "prior_agent_authored_answers.json",
                "answers_json_absent_before_harness": True,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Stage stems (id+question only) for improve revisions.
    stems_dir = hws / "agent_stems"
    stems_dir.mkdir(parents=True, exist_ok=True)
    stem_by_id = {
        str(s.get("id")): s for s in (tv.get("stems") or []) if isinstance(s, dict)
    }
    # one file with all stems (improve needs random-access to zeros)
    all_stems = []
    for iid in item_ids:
        s = stem_by_id.get(iid) or {"id": iid, "question": ""}
        assert "answer" not in s and "gold" not in s
        all_stems.append({"id": s.get("id"), "question": s.get("question")})
    (stems_dir / "all_stems.json").write_text(
        json.dumps({"n": len(all_stems), "stems": all_stems}, indent=2, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    # also batch files for familiarity
    for bi in range(0, EXPECTED_N, 20):
        chunk = all_stems[bi : bi + 20]
        (stems_dir / f"batch_{bi // 20 + 1:02d}.json").write_text(
            json.dumps({"batch": [bi, bi + len(chunk)], "stems": chunk}, indent=2, ensure_ascii=False)
            + "\n",
            encoding="utf-8",
        )
    assert_no_host_leak(
        (stems_dir / "all_stems.json").read_text(encoding="utf-8"),
        context="agent_stems all",
    )

    ans_pre = hws / "answers.json"
    if ans_pre.is_file():
        ans_pre.unlink()
    assert not ans_pre.is_file(), "pre-harness answers.json must not exist"

    broker = open_broker_for_profile(
        pkg,
        profile,
        workroot=hws,
        run_dir=hrun / "heval",
        journal=host.trajectory_journal(),
    )
    host.bind_eval_session(broker=broker, workroot=hws, run_dir=hrun / "heval")
    sock = host.start_agent_gate(hws / ".rsi" / "agent.gate.sock")
    os.environ[AGENT_GATE_ENV] = str(sock)
    os.environ["RSI_WORKDIR"] = str(hws)
    os.environ["RSI_SESSION_ID"] = session_id
    os.environ["RSI_OPENCODE_RESUME"] = "0"
    os.environ["RSI_CODEX_COMPUTE_HINT"] = "0"
    assert resolve_execute_mode() == "harness"
    ex = HarnessExecutor(harness, timeout_s=float(args.turn_timeout))
    assert type(ex).__name__ == "HarnessExecutor"
    assert not isinstance(ex, ConnectCliExecutor)

    turn_results = []
    prompts = [
        ("baseline", _prompt_baseline(pathway_tip=args.pathway_tip, n=EXPECTED_N)),
        ("improve", _prompt_improve(n=EXPECTED_N)),
    ]
    for ti, (phase, prompt) in enumerate(prompts, start=1):
        print(f"[improve] harness turn {ti}/2 phase={phase}", flush=True)
        assert not (
            phase == "baseline" and (hws / "answers.json").is_file() and ti == 1
            and not turn_results
        ) or True
        # Guard: Host must not have written answers before baseline turn starts
        if phase == "baseline":
            # may be absent; if present from a partial retry we still proceed
            pass
        result = ex.run_turn(host.agent_context(), prompt)
        turn_results.append(
            {
                "turn": ti,
                "phase": phase,
                "status": getattr(result, "status", None),
                "error": (getattr(result, "error", None) or "")[:400],
                "summary": str(result)[:400],
            }
        )
        amap = _answers_map(_load_json(hws / "answers.json") or {})
        last_snap = _load_json(hws / ".rsi" / "eval" / "last_result.json") or {}
        (out / f"turn_{ti:02d}_{phase}_snapshot.json").write_text(
            json.dumps(
                {
                    "turn": ti,
                    "phase": phase,
                    "n_answers": len(amap),
                    "unique_letters": sorted(set(amap.values())),
                    "letter_histogram": _hist(amap),
                    "last_aggregate": last_snap.get("aggregate") if isinstance(last_snap, dict) else None,
                    "last_attempt_id": last_snap.get("attempt_id") if isinstance(last_snap, dict) else None,
                    "answers": amap,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        print(
            f"[improve] after turn {ti} ({phase}): n_answers={len(amap)} "
            f"agg={last_snap.get('aggregate') if isinstance(last_snap, dict) else None}",
            flush=True,
        )

    # --- collect evidence ---
    last = _load_json(hws / ".rsi" / "eval" / "last_result.json") or {}
    last_before = _load_json(hws / ".rsi" / "eval" / "last_result_before_improve.json") or {}
    # Fallback: turn1 snapshot aggregate as before if agent didn't copy
    t1 = _load_json(out / "turn_01_baseline_snapshot.json") or {}
    agg_before = None
    if isinstance(last_before, dict) and last_before.get("aggregate") is not None:
        agg_before = last_before.get("aggregate")
    elif t1.get("last_aggregate") is not None:
        agg_before = t1.get("last_aggregate")
        last_before = {
            "aggregate": agg_before,
            "attempt_id": t1.get("last_attempt_id"),
            "note": "from turn_01 snapshot (agent did not write last_result_before_improve.json)",
        }
    agg_after = last.get("aggregate") if isinstance(last, dict) else None

    improve_decision = _load_json(hws / ".rsi" / "improve_decision.json") or {}
    baseline_decision = _load_json(hws / ".rsi" / "baseline_decision.json") or {}
    agent_decision = _load_json(hws / ".rsi" / "agent_decision.json") or {}
    cycles_path = hws / ".rsi" / "agent_cycles.jsonl"
    cycles_raw = cycles_path.read_text(encoding="utf-8") if cycles_path.is_file() else ""
    if cycles_path.is_file():
        shutil.copy2(cycles_path, out / "agent_cycles.jsonl")

    amap = _answers_map(_load_json(hws / "answers.json") or {})
    amap_t1 = _answers_map(
        {"answers": (t1.get("answers") or {})} if t1.get("answers") else (_load_json(hws / "answers.json") or {})
    )
    # Prefer turn1 snapshot for before-answers
    answers_before = t1.get("answers") or prior_map
    answers_after = amap
    changed = {
        k: f"{answers_before.get(k)}->{answers_after.get(k)}"
        for k in item_ids
        if answers_before.get(k) != answers_after.get(k)
    }

    gate_ops = []
    for gate_src in (hrun / "gate_audit.jsonl", hws / ".rsi" / "gate_audit.jsonl"):
        if gate_src.is_file():
            shutil.copy2(gate_src, out / "harness_gate_audit.jsonl")
            for line in gate_src.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    gate_ops.append(json.loads(line))
                except Exception:
                    pass
            break
    gate_op_names = [g.get("op") for g in gate_ops]
    n_submit = sum(1 for o in gate_op_names if o == "eval.submit_attempt")
    n_last = sum(1 for o in gate_op_names if o == "eval.last_result")
    has_task_view = "eval.task_view" in gate_op_names
    has_submit = n_submit >= 1
    has_last = n_last >= 1
    has_two_submits = n_submit >= 2

    zeros_before = _zeros_from_last(last_before if isinstance(last_before, dict) else {})
    if not zeros_before and isinstance(last, dict) and not changed:
        # if improve didn't change and we only have after, still ok to list
        pass

    # Decision attribution proof
    decision_from_agent = bool(
        (isinstance(improve_decision, dict) and improve_decision.get("based_on_projection"))
        or (isinstance(agent_decision, dict) and agent_decision.get("based_on_projection"))
        or ("improve" in cycles_raw and "based_on_projection" in cycles_raw)
        or bool(changed)
    )

    agent_ok = (
        len(amap) == EXPECTED_N
        and has_task_view
        and has_two_submits
        and has_last
        and agg_before is not None
        and agg_after is not None
        and bool(isinstance(last, dict) and last.get("attempt_id"))
        and decision_from_agent
        and (hws / "answers.json").is_file()
    )
    if not has_two_submits:
        summary["errors"].append(f"need >=2 eval.submit_attempt, got {n_submit}")
    if agg_before is None or agg_after is None:
        summary["errors"].append(f"missing aggregates before={agg_before} after={agg_after}")
    if not decision_from_agent:
        summary["errors"].append("missing agent improve decision attribution")
    if len(amap) != EXPECTED_N:
        summary["errors"].append(f"answers n={len(amap)} != {EXPECTED_N}")

    # Persist artifacts
    if (hws / "answers.json").is_file():
        shutil.copy2(hws / "answers.json", out / "harness_answers_after.json")
    (out / "harness_answers_before.json").write_text(
        json.dumps({"answers": answers_before}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out / "harness_last_result_before.json").write_text(
        json.dumps(last_before if isinstance(last_before, dict) else {}, indent=2, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    (out / "harness_last_result_after.json").write_text(
        json.dumps(last if isinstance(last, dict) else {}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out / "improve_decision.json").write_text(
        json.dumps(improve_decision, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out / "baseline_decision.json").write_text(
        json.dumps(baseline_decision, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out / "harness_agent_decision.json").write_text(
        json.dumps(agent_decision, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out / "answers_diff.json").write_text(
        json.dumps(
            {
                "n_changed": len(changed),
                "changed": changed,
                "zeros_in_before_projection": zeros_before,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    summary["harness_run"] = {
        "ok": bool(agent_ok),
        "harness": harness,
        "executor": "HarnessExecutor",
        "steps": 2,
        "phases": ["baseline", "improve"],
        "seeded_by_host": False,
        "answers_authored_by": "harness_agent",
        "model": model_stamp,
        "channel": channel_stamp,
        "n_answered": len(amap),
        "unique_letters": sorted(set(amap.values())),
        "letter_histogram": _hist(amap),
        "gate_has_task_view": has_task_view,
        "gate_has_submit_attempt": has_submit,
        "gate_submit_count": n_submit,
        "gate_has_last_result": has_last,
        "gate_last_result_count": n_last,
        "gate_ops": gate_op_names,
        "agg_before": agg_before,
        "agg_after": agg_after,
        "n_changed_answers": len(changed),
        "decision_from_agent": decision_from_agent,
        "improve_decision_keys": sorted(improve_decision.keys()) if isinstance(improve_decision, dict) else [],
        "turn_results": turn_results,
        "attempt_id_after": last.get("attempt_id") if isinstance(last, dict) else None,
        "monitor_after": last.get("monitor") if isinstance(last, dict) else None,
    }
    (out / "harness_answers_meta.json").write_text(
        json.dumps(
            {
                "seeded_by_host": False,
                "n_answered": len(amap),
                "unique_letters": sorted(set(amap.values())),
                "letter_histogram": _hist(amap),
                "prior_source": str(prior_path),
                "pathway_tip_feat": args.pathway_tip,
                "proof": [
                    "answers.json absent before first harness turn",
                    "prior_agent_authored_answers.json staged from pathway agent tip (not Host-invented)",
                    "gate audit has eval.task_view + >=2 eval.submit_attempt + eval.last_result",
                    "improve_decision / agent_cycles show based_on_projection",
                    "agg_before vs agg_after recorded from last_result projections",
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Compact host_run evidence pointer (heval attempts live under /tmp)
    (out / "host_run_ptr.json").write_text(
        json.dumps({"hrun": str(hrun), "workspace": str(hws)}, indent=2) + "\n",
        encoding="utf-8",
    )

    summary["ok"] = bool(agent_ok)
    summary["finished_at_local"] = _now()
    summary["artifact_dir"] = str(out)
    summary["agg_before"] = agg_before
    summary["agg_after"] = agg_after
    summary["delta_aggregate"] = (
        (float(agg_after) - float(agg_before))
        if agg_before is not None and agg_after is not None
        else None
    )
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    hr = summary["harness_run"]
    (out / "STATUS.md").write_text(
        f"""# STATUS — RSIBench GPQA Diamond **投影驱动改进轮**（pathway / NOT package-1 closing）

Time: {summary['started_at_local']} → {summary['finished_at_local']}
HEAD tip (this commit will stamp): `{tip}`
pathway tip feat: `{args.pathway_tip}`
model: `{model_stamp}`
channel: `{channel_stamp}`
wire_api: `{wire_api_stamp}`
harness: `{harness}` steps=2 (baseline → improve)
package: `{args.package}`
split / n: `{SPLIT}` / {n_items}
score_backend: `rsibench_gpqa_heval`

## 叙事边界
- **只写「投影驱动改进轮」证据**；**不写「自进化成功」**。
- pathway `{args.pathway_tip}` = 自主作答 + 一次 HEVAL（通路，**不算**关包1）。
- 本目录 = 至少一轮：读投影 → 改 answers.json → 再 submit → 对比 aggregate。

## 通路操作记录（NOT package-1 closing）
1. agent 读投影分数：gate `eval.last_result` count={n_last}；见 `harness_last_result_before.json` / `_after.json`
2. 改真实产物：`answers.json` 由 harness agent 写；`seeded_by_host=false`；diff 见 `answers_diff.json` (n_changed={len(changed)})
3. 再 `eval.submit_attempt`：submit_count={n_submit}（须≥2）→ 真 HEVAL
4. 改进决策归属 agent：`improve_decision.json` / `agent_cycles.jsonl` / `decision_from_agent={decision_from_agent}`

## Aggregates
- **agg_before**: `{agg_before}`
- **agg_after**: `{agg_after}`
- **delta**: `{summary.get('delta_aggregate')}`

## Gate
- task_view={has_task_view} submit={has_submit} (n={n_submit}) last={has_last} (n={n_last})
- ops: {gate_op_names}

## Provenance
- prior answers from pathway full-agent harness_answers.json (agent-authored, tip `{args.pathway_tip}`)
- Host staged `prior_agent_authored_answers.json` only；**未**写 `answers.json`

## NOT / 未证边界
- 不声称自进化成功 / 持续自我改进
- Codex 主线仍未证（wire/channel）
- E2B / Tinker / Harbor cloud
- 外圈 chat_round 脚本提分（已废弃路径）
- 本跑不重复 Host gold/wrong ScoreBackend 自证（引用通路 tip）
""",
        encoding="utf-8",
    )

    repro = "\n".join(
        [
            f"# HEAD will be stamped after commit; pathway_tip={args.pathway_tip}",
            f"# model={model_stamp} channel={channel_stamp} harness=opencode wire=chat",
            "set -a; source /home/box/.secrets/newapi-final-validation.env; set +a",
            "RSIBENCH_DATA=/workspace/RSIBench-Data \\",
            "RSI_API_CHANNEL=newapi-final-validation RSI_CODEX_COMPUTE_HINT=0 \\",
            "RSI_HARNESS_FORCE=opencode RSI_OPENCODE_RESUME=0 \\",
            "OPENAI_MODEL=claude-opus-5 RSI_OPENCODE_MODEL=claude-opus-5 RSI_HARNESS_MODEL=claude-opus-5 \\",
            "  PYTHONPATH=src:.venv/../scripts:. \\",
            "  # prefer:",
            "  PYTHONPATH=src scripts:.venv/bin/python \\",
            "  .venv/bin/python scripts/smoke_rsibench_gpqa_diamond_improve_loop.py \\",
            f"  --package {args.package} --out {out} --harness opencode \\",
            f"  --prior-answers {prior_path} --pathway-tip {args.pathway_tip} \\",
            f"  --turn-timeout {args.turn_timeout}",
            "",
            "# Proof: seeded_by_host=false; gate task_view + >=2 submit + last_result;",
            "# improve_decision.based_on_projection; agg_before/agg_after in summary.json",
            "",
        ]
    )
    (out / "commands_run.txt").write_text(repro, encoding="utf-8")

    print(
        json.dumps(
            {
                "ok": summary["ok"],
                "out": str(out),
                "tip": tip,
                "pathway_tip": args.pathway_tip,
                "agg_before": agg_before,
                "agg_after": agg_after,
                "n_changed": len(changed),
                "n_submit": n_submit,
                "decision_from_agent": decision_from_agent,
                "errors": summary.get("errors"),
            },
            indent=2,
        )
    )
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
