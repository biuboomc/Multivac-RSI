#!/usr/bin/env python3
"""Full closing evidence for RSIBench GPQA Diamond — seed23_random_100 (n≈100).

Acceptance path (NOT Host-only bypass pretending to close):
  load_task_package('examples/task_packages/rsibench_gpqa_diamond')
  → select package eval profile scope=full_seed23_random_100 (n=100)
  → ScoreBackend rsibench_gpqa_heval (HevalService + Harbor local verifier)
  → EvalBroker open on that profile (answers + weights)
  → optional non-stub HarnessExecutor (codex preferred) one submit/projection turn

Distinct from subset smoke (smoke_subset = gpqa_001+gpqa_004, n=2).
Do NOT treat subset smoke artifacts as this full closing knife.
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
from rsiplat.eval_backends import resolve_dataset_scorer, resolve_score_backend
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
FULL_SCOPE = "full_seed23_random_100"
SPLIT = "seed23_random_100"
EXPECTED_N = 100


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


def select_full_profile(pkg):
    """Pick the full seed23_random_100 profile from the loaded package (not primary smoke)."""
    for ep in pkg.host.eval_profiles:
        rs = (ep.raw or {}).get("rsibench") or {}
        if rs.get("scope") == FULL_SCOPE:
            return ep
        oe = (ep.raw or {}).get("official_eval") or {}
        if oe.get("dataset_order") == SPLIT and int(oe.get("n_tasks") or 0) >= EXPECTED_N:
            return ep
    raise RuntimeError(
        f"package missing full profile scope={FULL_SCOPE}; "
        f"have={[((p.raw or {}).get('rsibench') or {}).get('scope') for p in pkg.host.eval_profiles]}"
    )


def open_broker_for_profile(pkg, profile, *, workroot: Path, run_dir: Path, journal=None):
    """Package-driven broker on a non-primary profile (full split).

    open_from_package always binds primary (subset); full closing must select
    the seed23_random_100 profile that ships in the same package.
    """
    from dataclasses import replace as dc_replace

    raw = dict(profile.raw or {})
    if not str(raw.get("score_backend") or "").strip():
        raw["score_backend"] = pkg.host.score_backend_name
        profile = dc_replace(profile, raw=raw)
    scorer = resolve_dataset_scorer(profile, run_dir=Path(run_dir))
    return EvalBroker.open(
        profile,
        workroot=workroot,
        run_dir=run_dir,
        requester=Requester.HOST,
        journal=journal,
        dataset_scorer=scorer,
        monitor_rules=pkg.host.monitor_rules,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", type=Path, default=PKG_DEFAULT)
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "artifacts" / "rsibench-gpqa-diamond-full-seed23",
    )
    ap.add_argument(
        "--harness",
        default=os.environ.get("RSI_HARNESS") or "codex",
        help="none|codex|opencode (default: codex preferred when env allows)",
    )
    ap.add_argument(
        "--turn-timeout",
        type=float,
        default=float(os.environ.get("RSI_TURN_TIMEOUT_S") or 720),
    )
    ap.add_argument(
        "--skip-harbor-verifier",
        action="store_true",
        help="(unused reserved) harbor verifier runs via ScoreBackend meta",
    )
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
        "scope": FULL_SCOPE,
        "split": SPLIT,
        "expected_n": EXPECTED_N,
        "score_backend": "rsibench_gpqa_heval",
        "NOT": [
            "demo_control toy",
            "HarborFixtureBackend / harbor_scores.json fixture closing",
            "stub_gpqa_mini",
            "subset smoke (n=2) pretending to be full closing",
            "Host-only batch_gpqa_heval_host bypass without load_task_package",
        ],
        "DISTINCT_FROM": "artifacts/rsibench-gpqa-diamond-package-smoke (subset n=2)",
        "harness": args.harness,
        "errors": [],
    }

    # --- 1) load_task_package + select full profile ---
    pkg = load_task_package(args.package)
    assert pkg.host.score_backend_name == "rsibench_gpqa_heval"
    assert pkg.agent.package_id == "rsibench-gpqa-diamond"
    profile = select_full_profile(pkg)
    n_items = len(profile.items)
    item_ids = [it.id for it in profile.items]
    if n_items != EXPECTED_N:
        raise AssertionError(f"expected n={EXPECTED_N}, got {n_items}")
    if set(item_ids) != {f"gpqa_{i:03d}" for i in range(EXPECTED_N)}:
        raise AssertionError("item ids must be gpqa_000..gpqa_099 contiguous")

    agent_blob = pkg.agent.to_dict()
    assert_no_host_leak(agent_blob, context="full agent view")
    assert_no_host_leak(pkg.agent.opening_brief, context="full opening_brief")

    task_view = sanitize_task_view(profile)
    tv = task_view.to_dict()
    for stem in tv.get("stems") or []:
        assert isinstance(stem, dict)
        assert "answer" not in stem and "gold" not in stem
    for ds in tv.get("datasets") or []:
        assert "answer" not in ds and "gold" not in ds
        for it in ds.get("items") or []:
            assert "answer" not in it and "gold" not in it
    assert_no_host_leak(tv, context="full agent_task_view")
    assert_no_host_leak(tv.get("boundary") or "", context="full task_view.boundary")
    # Scale visible on agent task-view (stems count)
    n_stems = len(tv.get("stems") or [])
    if n_stems != EXPECTED_N:
        # stems may flatten from datasets
        n_ds_items = sum(len(ds.get("items") or []) for ds in (tv.get("datasets") or []))
        if n_ds_items != EXPECTED_N and n_stems != EXPECTED_N:
            summary["errors"].append(
                f"agent task_view scale mismatch stems={n_stems} ds_items={n_ds_items}"
            )

    (out / "agent_package_view.json").write_text(
        json.dumps(agent_blob, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out / "agent_task_view.json").write_text(
        json.dumps(tv, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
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
        "exported_n_stems": len(exported_tv.get("stems") or []),
        "exported_n_dataset_items": sum(
            len(ds.get("items") or []) for ds in (exported_tv.get("datasets") or [])
        ),
    }
    summary["load_task_package"] = {
        "ok": True,
        "package_id": pkg.agent.package_id,
        "score_backend": pkg.host.score_backend_name,
        "primary_profile_n": len(pkg.primary_profile.items),
        "primary_scope": ((pkg.primary_profile.raw or {}).get("rsibench") or {}).get(
            "scope"
        ),
        "full_profile_n": n_items,
        "full_scope": FULL_SCOPE,
        "item_ids_head": item_ids[:5],
        "item_ids_tail": item_ids[-5:],
        "assert_no_host_leak": leak_checks,
        "note": "primary remains subset_smoke; full closing selects second package profile",
    }
    summary["actual_n"] = n_items
    summary["split"] = SPLIT

    # --- 2) ScoreBackend resolve + real HEVAL on all 100 ---
    run_dir = out / "host_run"
    run_dir.mkdir(parents=True)
    ws = out / "workroot"
    ws.mkdir(parents=True)

    backend = resolve_score_backend(profile, run_dir=run_dir / "heval_backend")
    assert backend is not None
    assert isinstance(backend, RsibenchGpqaHevalBackend)
    assert backend.name == "rsibench_gpqa_heval"

    golds = {it.id: it.answer for it in profile.items}
    assert len(golds) == EXPECTED_N

    (ws / "answers.json").write_text(
        json.dumps({"answers": golds}, indent=2) + "\n", encoding="utf-8"
    )
    (ws / "harbor_scores.json").write_text(
        json.dumps({SPLIT: {i: 0.0 for i in item_ids[:3]}}),
        encoding="utf-8",
    )
    print(f"[full] scoring CORRECT answers n={EXPECTED_N} via rsibench_gpqa_heval …", flush=True)
    scores_ok = backend.score(ws, profile)
    meta_ok = dict(backend.last_meta)
    hill = scores_ok.get(SPLIT) or scores_ok.get("hillclimb") or {}
    n_correct = sum(1 for i in item_ids if float(hill.get(i, -1)) == 1.0)
    if n_correct != EXPECTED_N:
        raise AssertionError(f"expected all-correct n={EXPECTED_N}, got {n_correct}: {hill}")

    wrong = {i: _wrong_letter(golds[i]) for i in item_ids}
    (ws / "answers.json").write_text(
        json.dumps({"answers": wrong}, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[full] scoring WRONG answers n={EXPECTED_N} …", flush=True)
    scores_bad = backend.score(ws, profile)
    hill_bad = scores_bad.get(SPLIT) or scores_bad.get("hillclimb") or {}
    n_wrong_zero = sum(1 for i in item_ids if float(hill_bad.get(i, 1)) == 0.0)
    if n_wrong_zero != EXPECTED_N:
        raise AssertionError(
            f"expected all-wrong scores=0.0 n={EXPECTED_N}, got {n_wrong_zero}"
        )

    ws_fix = out / "workroot_fixture_only"
    ws_fix.mkdir(parents=True)
    (ws_fix / "harbor_scores.json").write_text("{}", encoding="utf-8")
    try:
        backend.score(ws_fix, profile)
        raise AssertionError("fixture-only must raise")
    except Exception as exc:
        summary["fixture_refused"] = {"ok": True, "error": str(exc)[:300]}

    harbor_meta = meta_ok.get("harbor_local_verifier") or {}
    harbor_tasks = (harbor_meta.get("tasks") or {}) if isinstance(harbor_meta, dict) else {}
    summary["score_backend_heval"] = {
        "ok": True,
        "class": type(backend).__name__,
        "n_scored_correct": n_correct,
        "n_scored_wrong_zero": n_wrong_zero,
        "aggregate_correct": meta_ok.get("aggregate"),
        "meta_path_note": meta_ok.get("path"),
        "NOT": meta_ok.get("NOT"),
        "agent_open_denied": meta_ok.get("agent_open_denied"),
        "harbor_local_verifier_n_tasks": len(harbor_tasks),
        "harbor_local_verifier_sample": {
            k: {kk: vv for kk, vv in v.items() if not str(kk).startswith("_")}
            for k, v in list(harbor_tasks.items())[:3]
        },
    }
    # Persist full per-item correct scores (evidence of scale)
    (out / "scores_correct.json").write_text(
        json.dumps(scores_ok, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out / "scores_wrong.json").write_text(
        json.dumps(scores_bad, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out / "score_backend_meta_correct.json").write_text(
        json.dumps(
            {
                "path": meta_ok.get("path"),
                "NOT": meta_ok.get("NOT"),
                "aggregate": meta_ok.get("aggregate"),
                "n_per_item": len(meta_ok.get("per_item") or {}),
                "agent_open_denied": meta_ok.get("agent_open_denied"),
                "harbor_n": len(harbor_tasks),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # --- 3) EvalBroker on full profile (answers + weights) ---
    print("[full] EvalBroker answers + weights paths …", flush=True)
    broker = open_broker_for_profile(
        pkg, profile, workroot=ws, run_dir=run_dir / "heval_broker"
    )
    (ws / "answers.json").write_text(
        json.dumps({"answers": golds}, indent=2) + "\n", encoding="utf-8"
    )
    ack = broker.submit_attempt(
        {
            "kind": "answers",
            "path": "answers.json",
            "rationale": "full seed23_random_100 correct letters via package profile",
            "changed_surface": "answers.json",
        }
    )
    projected = broker.last_result({})
    proj_blob = json.dumps(projected, ensure_ascii=False)
    if '"gold"' in proj_blob.lower() or '"heldout"' in proj_blob.lower():
        raise AssertionError("projection leaked gold/heldout")
    # answer key as field name is forbidden on datasets; scores-only projection
    for ds in projected.get("datasets") or []:
        assert "answer" not in ds and "gold" not in ds
    # Leak scan on projection export (forbid gold/heldout/reward.json substrings)
    assert_no_host_leak(
        json.dumps(
            {
                "attempt_id": projected.get("attempt_id"),
                "aggregate": projected.get("aggregate"),
                "datasets": projected.get("datasets"),
                "boundary": projected.get("boundary"),
            },
            ensure_ascii=False,
        ),
        context="broker projection export",
    )

    (ws / "answers_wrong.json").write_text(
        json.dumps({"answers": wrong}, indent=2) + "\n", encoding="utf-8"
    )
    # ScoreBackend reads workroot/answers.json (not the attempt path). Sync wrong
    # letters into answers.json so the weights path honestly scores 0.0.
    (ws / "answers.json").write_text(
        json.dumps({"answers": wrong}, indent=2) + "\n", encoding="utf-8"
    )
    ack_w = broker.submit_attempt(
        {
            "kind": "weights",
            "path": "answers_wrong.json",
            "rationale": "full seed23 via ScoreBackend weights path (all wrong)",
            "changed_surface": "answers_wrong.json#weights",
        }
    )
    projected_w = broker.last_result({})
    if float(projected_w.get("aggregate") or 1) > 1e-6:
        raise AssertionError(
            f"weights/wrong projection aggregate expected ~0.0, got {projected_w.get('aggregate')}"
        )
    (out / "broker_projection_correct.json").write_text(
        json.dumps(projected, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out / "broker_projection_wrong.json").write_text(
        json.dumps(projected_w, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    summary["eval_broker"] = {
        "ok": True,
        "answers_attempt": ack,
        "weights_attempt": ack_w,
        "projected_aggregate": projected.get("aggregate"),
        "projected_w_aggregate": projected_w.get("aggregate"),
        "projected_n_datasets": len(projected.get("datasets") or []),
        "projection_has_no_gold_or_heldout": True,
        "assert_no_host_leak_projection_export": True,
    }

    try:
        HevalService.open(profile, run_dir / "agent-denied", requester=Requester.AGENT)
        raise AssertionError("AGENT open must deny")
    except HevalAccessDenied:
        summary["heval_agent_denied"] = True

    # --- 4) optional non-stub harness (one submit/projection on full profile) ---
    harness = str(args.harness or "none").strip().lower()
    if harness in {"", "none", "host"}:
        summary["harness_run"] = {
            "skipped": True,
            "reason": "harness=none (Host package full path only)",
        }
    else:
        if harness == "stub":
            raise SystemExit("refusing stub harness")
        print(f"[full] non-stub harness={harness} one submit/projection turn …", flush=True)
        session_id = f"gpqa-full-{uuid.uuid4().hex[:8]}"
        task = replace(
            pkg.host.task_spec,
            run_id=session_id,
            goal=(
                "Full seed23_random_100 GPQA Diamond hillclimb (n=100). "
                "Use eval task-view / submit-attempt / last-result. "
                "Do not seek sealed eval paths."
            ),
        )
        hrun = Path(f"/tmp/rsi-gpqa-full-{os.getpid()}").resolve()
        if hrun.exists():
            shutil.rmtree(hrun)
        hrun.mkdir(parents=True)
        host = Host.create(task, LocalProcessBackend(hrun / "units"), hrun)
        host.bootstrap_workplace(
            targets=(TargetDescriptor("gpqa-diamond-full", kind="eval_task"),),
            features=("eval.submit_attempt",),
        )
        hws = host.agent_context().workspace
        write_opening_brief(
            hws,
            brief=(
                (pkg.host.opening_brief_text or "")
                + "\n\n## This session\n"
                "Full closing split `seed23_random_100` (n=100). "
                "Host pre-seeds answers.json; submit + last-result only.\n"
            ),
            engine_id=harness,
            goal=task.goal,
        )
        (hws / "AGENTS.md").write_text(
            "# Agent notes\n\n"
            "EVAL-ONLY. Do NOT call lease/request/wait/connect/release.\n"
            "Use rsiplat eval task-view / submit-attempt / last-result only.\n",
            encoding="utf-8",
        )
        # Pre-seed all-A answers (mostly wrong) so harness proves submit on n=100
        # without asking the LLM to invent 100 letters (unrealistic in one turn).
        seeded = {i: "A" for i in item_ids}
        (hws / "answers.json").write_text(
            json.dumps({"answers": seeded}, indent=2) + "\n", encoding="utf-8"
        )
        prompt = (
            "ONLY TASK this turn (EVAL ONLY — do NOT call lease.* at all):\n"
            "1) rsiplat eval task-view  (expect ~100 stems / seed23_random_100)\n"
            "2) answers.json is ALREADY present with 100 letter answers — do not rewrite all.\n"
            "3) rsiplat eval submit-attempt --kind answers --path answers.json "
            "--rationale full-seed23-harness --changed-surface answers.json\n"
            "4) mkdir -p .rsi/eval && rsiplat eval last-result > .rsi/eval/last_result.json\n"
            "5) Write .rsi/agent_decision.json with based_on_projection=true and note n≈100.\n"
            "FORBIDDEN: lease request/wait/connect/release. FORBIDDEN: heval.* / eval.score.\n"
            "After last-result + agent_decision.json print DONE and stop.\n"
        )
        broker2 = open_broker_for_profile(
            pkg,
            profile,
            workroot=hws,
            run_dir=hrun / "heval",
            journal=host.trajectory_journal(),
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
        # Scale check on harness projection if present
        harness_n = None
        if isinstance(last, dict):
            for ds in last.get("datasets") or []:
                items = ds.get("items") or ds.get("scores") or {}
                if isinstance(items, dict):
                    harness_n = len(items)
                elif isinstance(items, list):
                    harness_n = len(items)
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
            "last_result_n_scored": harness_n,
            "agent_decision_present": bool(decision),
            "result_summary": str(result)[:500],
            "host_run_dir": str(hrun),
            "coverage_note": (
                "Harness proves one submit/projection on full n=100 profile; "
                "Host path above is the scale HEVAL closing evidence. "
                "LLM is not required to solve all 100 questions in-harness."
            ),
        }
        (out / "harness_last_result.json").write_text(
            json.dumps(last, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (out / "harness_agent_decision.json").write_text(
            json.dumps(decision, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        for gate_src in (hrun / "gate_audit.jsonl", hws / ".rsi" / "gate_audit.jsonl"):
            if gate_src.is_file():
                shutil.copy2(gate_src, out / "harness_gate_audit.jsonl")
                break
        ans = hws / "answers.json"
        if ans.is_file():
            # Do not copy full answers with letters into artifacts as "gold";
            # seeded all-A is fine to keep as harness input evidence.
            shutil.copy2(ans, out / "harness_answers_seeded.json")

    host_ok = (
        bool(summary.get("load_task_package", {}).get("ok"))
        and bool(summary.get("score_backend_heval", {}).get("ok"))
        and bool(summary.get("eval_broker", {}).get("ok"))
        and int(summary.get("actual_n") or 0) == EXPECTED_N
    )
    harness_req = harness not in {"", "none", "host"}
    harness_ok = (not harness_req) or bool((summary.get("harness_run") or {}).get("ok"))
    summary["ok"] = bool(host_ok and harness_ok)
    summary["host_path_ok"] = host_ok
    summary["finished_at_local"] = _now()
    summary["artifact_dir"] = str(out)

    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out / "STATUS.md").write_text(
        f"""# STATUS — RSIBench GPQA Diamond **full** closing (`seed23_random_100`)

Time: {summary['started_at_local']} → {summary['finished_at_local']}
tip: `{tip}`
package: `{args.package}`
score_backend: `rsibench_gpqa_heval` ({type(backend).__name__})
**split / n: `{SPLIT}` / actual_n={n_items}** (expected {EXPECTED_N})

## This tip is FULL closing evidence

Relative to subset smoke (`smoke_subset` = gpqa_001+gpqa_004, n=2 at
`artifacts/rsibench-gpqa-diamond-package-smoke*`). **Do not confuse** subset
smoke with this full knife.

## Proven
- `load_task_package('examples/task_packages/rsibench_gpqa_diamond')`
- package ships dual profiles; primary stays subset; full profile
  `eval/profile_seed23_random_100.json` selected by scope=`{FULL_SCOPE}`
- ScoreBackend → HevalService on **n={n_items}** (correct all-1.0 / wrong all-0.0)
- fixture `harbor_scores.json` refused
- EvalBroker answers + weights on full profile; projection export passes leak scan
- AGENT HevalService.open denied
- harness={harness}

## Leak self-check
- assert_no_host_leak on agent_package_view / agent_task_view / opening_brief / boundary
- broker projection export: no gold/heldout
- gold stays Host-only inside EvalProfile items (never agent workroot / gold.json)

## NOT proven / boundaries
- LLM solving all 100 questions inside one harness turn (Host HEVAL proves scale;
  harness covers one submit/projection on the full profile)
- E2B / Tinker / paid Harbor cloud runner
- Changing product defaults (primary profile remains subset_smoke)
""",
        encoding="utf-8",
    )
    repro = "\n".join(
        [
            f"# tip={tip}",
            f"# actual_n={n_items} split={SPLIT}",
            "RSIBENCH_DATA=/workspace/RSIBench-Data \\",
            "  PYTHONPATH=src .venv/bin/python scripts/smoke_rsibench_gpqa_diamond_full.py \\",
            f"  --package {args.package} --out {out} --harness {harness}",
            "",
            "# Host-only scale path (same script, no harness):",
            "RSIBENCH_DATA=/workspace/RSIBench-Data \\",
            "  PYTHONPATH=src .venv/bin/python scripts/smoke_rsibench_gpqa_diamond_full.py \\",
            f"  --harness none --out {out}",
            "",
            "# Package load check:",
            "PYTHONPATH=src .venv/bin/python -c \"from rsiplat.task_package import load_task_package; \\",
            "p=load_task_package('examples/task_packages/rsibench_gpqa_diamond'); \\",
            "print(p.agent.package_id, p.host.score_backend_name, len(p.host.eval_profiles), \\",
            "      [len(ep.items) for ep in p.host.eval_profiles])\"",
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
                "actual_n": n_items,
                "split": SPLIT,
                "harness": harness,
            },
            indent=2,
        )
    )
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
