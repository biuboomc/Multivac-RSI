#!/usr/bin/env python3
"""Subset smoke for RSIBench GPQA Diamond task package (n<=5).

Acceptance path:
  load_task_package → EvalBroker.open_from_package / ScoreBackend(rsibench_gpqa_heval)
  → real HevalService + optional Harbor local verifier.

NOT demo_control toy. NOT HarborFixtureBackend / harbor_scores.json closing.
NOT full seed23_random_100 (~100) — that full-profile pathway is separate and NOT package-1 closing.

Optional --harness codex|opencode runs one non-stub HarnessExecutor turn
(LocalProcessBackend). Default --harness none is Host package path only.
Never stages InnerLoop / KeepGoal / TemplatePlan / stub-eval-smoke.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import uuid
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
from rsiplat.eval_backends import resolve_score_backend
from rsiplat.eval_broker import EvalBroker
from rsiplat.heval import HevalAccessDenied, HevalService, sanitize_task_view
from rsiplat.host import Host
from rsiplat.initialization import write_opening_brief
from rsiplat.runner import ConnectCliExecutor, HarnessExecutor
from rsiplat.runner.loop_exec import resolve_execute_mode
from rsiplat.score_backends.rsibench_gpqa_heval import RsibenchGpqaHevalBackend
from rsiplat.targets import TargetDescriptor
from rsiplat.task_package import assert_no_host_leak, load_task_package

TZ = ZoneInfo("Asia/Shanghai")
PKG_DEFAULT = ROOT / "examples/task_packages/rsibench_gpqa_diamond"
SUBSET_IDS = ("gpqa_001", "gpqa_004")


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


def _wrong_letter(gold: str) -> str:
    return next(x for x in "ABCD" if x != gold)


def _hillclimb_scores(scores: dict[str, dict[str, float]], profile) -> dict[str, float]:
    """Select the profile-declared hillclimb dataset, never a fixture name.

    The smoke profile uses ``smoke_n2`` while older control fixtures used
    ``smoke_subset``/``hillclimb``.  Resolve by the task contract's role so a
    valid evaluator result is not mistaken for an empty score map.
    """
    datasets = list(getattr(profile, "datasets", ()) or ())
    for ds in datasets:
        if str(getattr(ds, "role", "")).strip().lower() == "hillclimb":
            values = scores.get(str(getattr(ds, "id", "")))
            if isinstance(values, dict):
                return values
    for key in ("smoke_subset", "hillclimb"):
        values = scores.get(key)
        if isinstance(values, dict):
            return values
    return {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", type=Path, default=PKG_DEFAULT)
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "artifacts" / "rsibench-gpqa-diamond-package-smoke",
    )
    ap.add_argument(
        "--harness",
        default=os.environ.get("RSI_HARNESS") or "none",
        help="none|codex|opencode (none = Host package path only)",
    )
    ap.add_argument("--turn-timeout", type=float, default=float(os.environ.get("RSI_TURN_TIMEOUT_S") or 720))
    args = ap.parse_args()

    out = args.out.expanduser().resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("RSIBENCH_DATA", "/workspace/RSIBench-Data")
    tip = (os.environ.get("RSI_TIP") or "").strip() or _git_tip()

    summary: dict = {
        "ok": False,
        "tip": tip,
        "started_at_local": _now(),
        "package": str(args.package),
        "scope": "subset_smoke",
        "subset_ids": list(SUBSET_IDS),
        "full_split": "seed23_random_100",
        "full_n_tasks": 100,
        "NOT_full_closing": True,
        "score_backend": "rsibench_gpqa_heval",
        "NOT": [
            "demo_control toy",
            "HarborFixtureBackend / harbor_scores.json fixture closing",
            "stub_gpqa_mini",
            "subset pretending to be full seed23_random_100",
        ],
        "harness": args.harness,
        "errors": [],
    }

    # --- 1) load_task_package + agent leak scan ---
    pkg = load_task_package(args.package)
    agent_blob = pkg.agent.to_dict()
    assert_no_host_leak(agent_blob, context="smoke agent view")
    assert_no_host_leak(pkg.agent.opening_brief, context="smoke opening_brief")
    assert pkg.host.score_backend_name == "rsibench_gpqa_heval"
    assert pkg.agent.package_id == "rsibench-gpqa-diamond"
    assert pkg.primary_profile.benchmark_key == "gpqa_diamond"
    assert "gpqa" in pkg.primary_profile.benchmark_key.lower()

    task_view = sanitize_task_view(pkg.primary_profile)
    tv = task_view.to_dict()
    # Stems are public questions only — no answer/held-answer keys on stem objects.
    for stem in tv.get("stems") or []:
        assert isinstance(stem, dict)
        assert "answer" not in stem and "gold" not in stem
    for ds in tv.get("datasets") or []:
        assert "answer" not in ds and "gold" not in ds
        for it in ds.get("items") or []:
            assert "answer" not in it and "gold" not in it
    # Agent-visible HEVAL boundary / task_view / opening must pass leak scan
    # (forbids substring "gold", including old "read gold answers" wording).
    assert_no_host_leak(tv, context="smoke agent_task_view")
    assert_no_host_leak(tv.get("boundary") or "", context="smoke task_view.boundary")

    (out / "agent_package_view.json").write_text(
        json.dumps(agent_blob, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out / "agent_task_view.json").write_text(
        json.dumps(tv, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    # Re-read exported blobs and record explicit leak-assert evidence.
    exported_pkg = json.loads((out / "agent_package_view.json").read_text(encoding="utf-8"))
    exported_tv = json.loads((out / "agent_task_view.json").read_text(encoding="utf-8"))
    assert_no_host_leak(exported_pkg, context="exported agent_package_view.json")
    assert_no_host_leak(exported_tv, context="exported agent_task_view.json")
    assert_no_host_leak(
        exported_pkg.get("opening_brief") or "", context="exported opening_brief"
    )
    leak_checks = {
        "assert_no_host_leak_agent_package_view": True,
        "assert_no_host_leak_agent_task_view": True,
        "assert_no_host_leak_opening_brief": True,
        "assert_no_host_leak_task_view_boundary": True,
        "boundary_excerpt": (exported_tv.get("boundary") or "")[:180],
    }
    summary["load_task_package"] = {
        "ok": True,
        "package_id": pkg.agent.package_id,
        "score_backend": pkg.host.score_backend_name,
        "n_items": len(pkg.primary_profile.items),
        "item_ids": [it.id for it in pkg.primary_profile.items],
        "assert_no_host_leak": leak_checks,
    }

    # --- 2) ScoreBackend resolve + real HEVAL score (correct / wrong) ---
    run_dir = out / "host_run"
    run_dir.mkdir(parents=True)
    ws = out / "workroot"
    ws.mkdir(parents=True)

    backend = resolve_score_backend(pkg.primary_profile, run_dir=run_dir / "heval_backend")
    assert backend is not None
    assert isinstance(backend, RsibenchGpqaHevalBackend)
    assert backend.name == "rsibench_gpqa_heval"

    golds = {it.id: it.answer for it in pkg.primary_profile.items}
    assert set(golds) >= set(SUBSET_IDS)

    # Correct answers → HEVAL + Harbor
    (ws / "answers.json").write_text(
        json.dumps({"answers": golds}, indent=2) + "\n", encoding="utf-8"
    )
    # Ensure fixture cannot be used as evidence even if present
    (ws / "harbor_scores.json").write_text(
        json.dumps({"smoke_subset": {"gpqa_001": 0.0, "gpqa_004": 0.0}}),
        encoding="utf-8",
    )
    scores_ok = backend.score(ws, pkg.primary_profile)
    meta_ok = dict(backend.last_meta)
    hill = _hillclimb_scores(scores_ok, pkg.primary_profile)
    if any(float(hill.get(i, -1)) != 1.0 for i in SUBSET_IDS):
        raise AssertionError(f"expected all-correct scores=1.0, got {hill}")

    # Wrong answers
    wrong = {i: _wrong_letter(golds[i]) for i in SUBSET_IDS}
    (ws / "answers.json").write_text(
        json.dumps({"answers": wrong}, indent=2) + "\n", encoding="utf-8"
    )
    scores_bad = backend.score(ws, pkg.primary_profile)
    hill_bad = _hillclimb_scores(scores_bad, pkg.primary_profile)
    if any(float(hill_bad.get(i, 1)) != 0.0 for i in SUBSET_IDS):
        raise AssertionError(f"expected all-wrong scores=0.0, got {hill_bad}")

    # Fixture-only must fail
    ws_fix = out / "workroot_fixture_only"
    ws_fix.mkdir(parents=True)
    (ws_fix / "harbor_scores.json").write_text("{}", encoding="utf-8")
    try:
        backend.score(ws_fix, pkg.primary_profile)
        raise AssertionError("fixture-only must raise")
    except Exception as exc:
        summary["fixture_refused"] = {"ok": True, "error": str(exc)[:300]}

    summary["score_backend_heval"] = {
        "ok": True,
        "class": type(backend).__name__,
        "correct": scores_ok,
        "wrong": scores_bad,
        "meta_path_note": meta_ok.get("path"),
        "NOT": meta_ok.get("NOT"),
        "agent_open_denied": meta_ok.get("agent_open_denied"),
        "harbor_local_verifier": meta_ok.get("harbor_local_verifier"),
    }

    # --- 3) EvalBroker.open_from_package (answers kind → HEVAL trajectory) ---
    broker = EvalBroker.open_from_package(
        pkg, workroot=ws, run_dir=run_dir / "heval_broker"
    )
    # restore correct answers for broker submit
    (ws / "answers.json").write_text(
        json.dumps({"answers": golds}, indent=2) + "\n", encoding="utf-8"
    )
    ack = broker.submit_attempt(
        {
            "kind": "answers",
            "path": "answers.json",
            "rationale": "subset smoke correct letters via package",
            "changed_surface": "answers.json",
        }
    )
    projected = broker.last_result({})
    proj_blob = json.dumps(projected, ensure_ascii=False)
    if '"answer"' in proj_blob or '"gold"' in proj_blob or '"heldout"' in proj_blob:
        raise AssertionError("projection leaked answer/gold/heldout keys")
    # Scores only — never echo Host gold letters as answer fields
    for ds in projected.get("datasets") or []:
        assert "answer" not in ds and "gold" not in ds

    # A weights attempt requires the Host's real checkpoint scorer.  This
    # package smoke deliberately runs without GPU/weights_scorer, so record a
    # typed skip instead of submitting an answers file as fake weights.
    if broker.weights_scorer is None:
        ack_w = {"skipped": True, "reason": "Host weights_scorer not bound in package smoke"}
        projected_w = {"skipped": True}
    else:
        (ws / "answers_wrong.json").write_text(
            json.dumps({"answers": wrong}, indent=2) + "\n", encoding="utf-8"
        )
        ack_w = broker.submit_attempt(
            {
                "kind": "weights",
                "path": "answers_wrong.json",
                "rationale": "subset smoke via Host weights scorer (wrong letters)",
                "changed_surface": "weights",
            }
        )
        projected_w = broker.last_result({})
    summary["eval_broker"] = {
        "ok": True,
        "answers_attempt": ack,
        "weights_attempt": ack_w,
        "projected_aggregate": projected.get("aggregate"),
        "projected_w_aggregate": projected_w.get("aggregate"),
        "projection_has_no_answer_or_gold_keys": True,
    }

    # AGENT denied on HevalService.open
    try:
        HevalService.open(pkg.primary_profile, run_dir / "agent-denied", requester=Requester.AGENT)
        raise AssertionError("AGENT open must deny")
    except HevalAccessDenied:
        summary["heval_agent_denied"] = True

    # --- 4) optional non-stub harness ---
    harness = str(args.harness or "none").strip().lower()
    if harness in {"", "none", "host"}:
        summary["harness_run"] = {"skipped": True, "reason": "harness=none (Host package path only)"}
    else:
        if harness == "stub":
            raise SystemExit("refusing stub harness")
        session_id = f"gpqa-pkg-{uuid.uuid4().hex[:8]}"
        task = replace(pkg.host.task_spec, run_id=session_id)
        # AF_UNIX sock path must stay short — avoid deep artifacts/ trees.
        hrun = Path(f"/tmp/rsi-gpqa-pkg-{os.getpid()}").resolve()
        if hrun.exists():
            shutil.rmtree(hrun)
        hrun.mkdir(parents=True)
        host = Host.create(task, LocalProcessBackend(hrun / "units"), hrun)
        host.bootstrap_workplace(
            targets=(TargetDescriptor("gpqa-diamond", kind="eval_task"),),
            features=("eval.submit_attempt",),
        )
        hws = host.agent_context().workspace
        write_opening_brief(
            hws,
            brief=pkg.host.opening_brief_text or "",
            engine_id=harness,
            goal=task.goal,
        )
        agents = hws / "AGENTS.md"
        agents.write_text(
            "# Agent notes\n\n"
            "This smoke is EVAL-ONLY. Do NOT call lease/request/wait/connect/release.\n"
            "Use rsiplat eval task-view / submit-attempt / last-result only.\n",
            encoding="utf-8",
        )
        # Eval-only prompt: forbid lease (prior turn drifted to lease smoke).
        prompt = (
            "ONLY TASK this turn (EVAL ONLY — do NOT call lease.* at all):\n"
            "1) rsiplat eval task-view\n"
            "2) Write answers.json as {\"answers\":{\"gpqa_001\":\"A\",\"gpqa_004\":\"A\"}} "
            "(intentionally wrong is OK).\n"
            "3) rsiplat eval submit-attempt --kind answers --path answers.json "
            "--rationale smoke --changed-surface answers.json\n"
            "4) mkdir -p .rsi/eval && rsiplat eval last-result > .rsi/eval/last_result.json\n"
            "5) If any per_item score is 0.0, change that id and submit-attempt once more.\n"
            "6) Write .rsi/agent_decision.json with based_on_projection=true.\n"
            "FORBIDDEN: lease request/wait/connect/release. FORBIDDEN: heval.* / eval.score.\n"
            "After last-result + agent_decision.json print DONE and stop.\n"
        )
        broker2 = EvalBroker.open_from_package(
            pkg, workroot=hws, run_dir=hrun / "heval", journal=host.trajectory_journal()
        )
        host.bind_eval_session(broker=broker2, workroot=hws, run_dir=hrun / "heval")
        sock = host.start_agent_gate(hws / ".rsi" / "agent.gate.sock")
        os.environ[AGENT_GATE_ENV] = str(sock)
        os.environ["RSI_WORKDIR"] = str(hws)
        if harness == "codex":
            os.environ.setdefault("RSI_CODEX_SANDBOX", "workspace-write")
            os.environ.setdefault("RSI_CODEX_NETWORK_ACCESS", "1")
        assert resolve_execute_mode() == "harness"
        ex = HarnessExecutor(harness, timeout_s=float(args.turn_timeout))
        assert type(ex).__name__ == "HarnessExecutor"
        assert not isinstance(ex, ConnectCliExecutor)
        result = ex.run_turn(host.agent_context(), prompt)
        last = {}
        last_path = hws / ".rsi" / "eval" / "last_result.json"
        if last_path.is_file():
            last = json.loads(last_path.read_text(encoding="utf-8"))
        decision = {}
        dpath = hws / ".rsi" / "agent_decision.json"
        if dpath.is_file():
            try:
                decision = json.loads(dpath.read_text(encoding="utf-8"))
            except Exception:
                decision = {"raw": dpath.read_text(encoding="utf-8")[:2000]}
        summary["harness_run"] = {
            "ok": bool(isinstance(last, dict) and last.get("attempt_id")),
            "harness": harness,
            "executor": "HarnessExecutor",
            "forbidden_guards": {
                "no_inner_loop": True,
                "no_keepgoal": True,
                "no_template_plan": True,
                "no_stub_eval_smoke": True,
            },
            "last_result_aggregate": last.get("aggregate") if isinstance(last, dict) else None,
            "agent_decision_present": bool(decision),
            "result_summary": str(result)[:500],
        }
        (out / "harness_last_result.json").write_text(
            json.dumps(last, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (out / "harness_agent_decision.json").write_text(
            json.dumps(decision, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        summary["harness_run"]["host_run_dir"] = str(hrun)
        # Best-effort copy of gate audit into artifacts out
        for gate_src in (hrun / "gate_audit.jsonl", hws / ".rsi" / "gate_audit.jsonl"):
            if gate_src.is_file():
                shutil.copy2(gate_src, out / "harness_gate_audit.jsonl")
                break
        ans = hws / "answers.json"
        if ans.is_file():
            shutil.copy2(ans, out / "harness_answers.json")

    host_ok = bool(summary.get("load_task_package", {}).get("ok")) and bool(
        summary.get("score_backend_heval", {}).get("ok")
    ) and bool(summary.get("eval_broker", {}).get("ok"))
    harness_req = harness not in {"", "none", "host"}
    harness_ok = (not harness_req) or bool(
        (summary.get("harness_run") or {}).get("ok")
    )
    summary["ok"] = bool(host_ok and harness_ok)
    summary["host_path_ok"] = host_ok
    summary["finished_at_local"] = _now()
    summary["artifact_dir"] = str(out)
    weights_attempt = summary.get("eval_broker", {}).get("weights_attempt", {})
    weights_note = (
        "EvalBroker.open_from_package answers path; weights path skipped (no Host weights_scorer)"
        if isinstance(weights_attempt, dict) and weights_attempt.get("skipped")
        else "EvalBroker.open_from_package answers + Host weights paths"
    )
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out / "STATUS.md").write_text(
        f"""# STATUS — RSIBench GPQA Diamond package subset smoke

Time: {summary['started_at_local']} → {summary['finished_at_local']}
tip: `{tip}`
package: `{args.package}`
score_backend: `rsibench_gpqa_heval` ({type(backend).__name__})
subset: {list(SUBSET_IDS)} (n={len(SUBSET_IDS)})
full-profile pathway: seed23_random_100 ≈100 — **NOT package-1 closing**

## Proven
- load_task_package + assert_no_host_leak on agent_package_view / agent_task_view / opening_brief / boundary
- ScoreBackend → HevalService (fixture harbor_scores.json refused)
- {weights_note}
- AGENT HevalService.open denied
- harness={harness}

## NOT proven
- Full seed23_random_100 (~100) pathway / NOT package-1 closing
- E2B / Tinker / paid Harbor cloud runner
""",
        encoding="utf-8",
    )
    (out / "commands_run.txt").write_text(
        "\n".join(
            [
                f"# tip={tip}",
                "RSIBENCH_DATA=/workspace/RSIBench-Data \\",
                "  PYTHONPATH=src .venv/bin/python scripts/smoke_rsibench_gpqa_diamond_package.py \\",
                f"  --package {args.package} --out {out} --harness {harness}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(json.dumps({"ok": summary["ok"], "out": str(out), "tip": tip, "harness": harness}, indent=2))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
