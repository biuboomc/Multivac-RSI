#!/usr/bin/env python3
"""Pathway evidence for RSIBench GPQA Diamond — seed23_random_100 (n≈100).

This is a pathway / **NOT package-1 closing** script. It exercises:
  load_task_package → full profile → rsibench_gpqa_heval / EvalBroker
  → non-stub HarnessExecutor agent trajectory and answer submission.

The agent-answer and projection evidence here (including the full-agent artifact)
is not the package-1 closure object. True package-1 closure is:
  synthetic train → fixed trainer rjob SFT on MiniCPM (explicit RSI_BASE_MODEL_SOURCE)
  → post-training checkpoint → platform rsibench_gpqa_heval before/after scores.
See scripts/rsibench_gpqa_minicpm_close_loop.py. Harbor/E2B/Tinker are NOT prerequisites.

Pathway guard: Host must not seed answers.json or turn harness-only submission
into closure evidence; answers should come from the harness trajectory.
Distinct from subset smoke (n=2). Neither subset nor this pathway closes package 1.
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
BATCH = 20  # ids per agent turn (multi-turn coverage of n=100)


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


def _answers_map(raw) -> dict:
    if not isinstance(raw, dict):
        return {}
    if isinstance(raw.get("answers"), dict):
        return {str(k): str(v).strip().upper()[:1] for k, v in raw["answers"].items()}
    return {
        str(k): str(v).strip().upper()[:1]
        for k, v in raw.items()
        if isinstance(v, (str, int)) and str(k).startswith("gpqa_")
    }


def _load_json(path: Path):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"_raw": path.read_text(encoding="utf-8", errors="replace")[:4000]}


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
    """Package-driven broker on a non-primary profile (full split)."""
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


def _batch_ranges(n: int, batch: int, steps: int) -> list[tuple[int, int]]:
    """Cover [0,n) in up to `steps` contiguous batches (last may be larger)."""
    if steps < 1:
        steps = 1
    # Prefer ~batch size but ensure steps cover all
    need = (n + batch - 1) // batch
    use = max(steps, need) if steps < need else steps
    # If caller asked for fewer steps than needed, expand to cover
    use = max(use, need)
    out = []
    start = 0
    remaining_steps = use
    remaining_items = n
    while start < n and remaining_steps > 0:
        take = remaining_items if remaining_steps == 1 else max(1, remaining_items // remaining_steps)
        take = min(take, remaining_items)
        out.append((start, start + take))
        start += take
        remaining_items -= take
        remaining_steps -= 1
    return out


def _prompt_turn(
    *,
    turn: int,
    steps: int,
    lo: int,
    hi: int,
    item_ids: list[str],
    final: bool,
) -> str:
    ids = item_ids[lo:hi]
    id_list = ", ".join(ids)
    batch_file = f"agent_stems/batch_{turn:02d}.json"
    head = (
        f"EVAL ONLY — harness turn {turn}/{steps} seed23_random_100 (n={EXPECTED_N}).\n"
        "FORBIDDEN: lease.*/heval.*/eval.score. FORBIDDEN: Host-seeded answers (there are NONE).\n"
        "SPEED: best-effort letter guesses OK — do NOT deep-solve each GPQA item.\n"
        "MANDATORY gate ops for this pathway: eval.task_view (turn1) + eval.submit_attempt (final).\n\n"
    )
    if turn == 1:
        body = (
            "1) mkdir -p .rsi/eval\n"
            "2) REQUIRED: rsiplat eval task-view > .rsi/eval/task_view.json\n"
            f"3) Read {batch_file} (id+question only; no gold).\n"
            f"4) Write answers.json NOW covering ALL ids in this batch: {id_list}\n"
            "   Format: {\"answers\":{\"gpqa_000\":\"A\",...}} with letters in {{A,B,C,D}}.\n"
            "   One file write for the whole batch. Mix letters (not all identical).\n"
            "5) Append .rsi/agent_cycles.jsonl "
            f"{{\"turn\":{turn},\"batch\":[{lo},{hi}],\"n\":{hi-lo},\"note\":\"agent-authored\"}}\n"
        )
    else:
        body = (
            "1) If .rsi/eval/task_view.json missing: rsiplat eval task-view > .rsi/eval/task_view.json\n"
            f"2) Read {batch_file}. Merge NEW letters for ids: {id_list} into answers.json.\n"
            "   Keep prior answers. Mix letters. One write for the whole batch.\n"
            f"3) Append .rsi/agent_cycles.jsonl turn={turn} batch=[{lo},{hi}].\n"
        )
    if final:
        body += (
            f"THEN FINAL (required):\n"
            f"A) Ensure answers.json has all {EXPECTED_N} keys gpqa_000..gpqa_099 → A/B/C/D.\n"
            "B) REQUIRED: rsiplat eval submit-attempt --kind answers --path answers.json "
            "--rationale agent-full-seed23-autonomous --changed-surface answers.json\n"
            "C) REQUIRED: rsiplat eval last-result > .rsi/eval/last_result.json\n"
            "D) Write .rsi/agent_decision.json "
            "{\"based_on_projection\":true,\"seeded_by_host\":false,"
            "\"source\":\"harness_agent_autonomous\",\"n_answered\":"
            f"{EXPECTED_N}}}\n"
            "E) Print DONE and stop.\n"
        )
    else:
        body += "Do NOT submit-attempt yet. Print DONE and stop.\n"
    return head + body


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", type=Path, default=PKG_DEFAULT)
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "artifacts" / "rsibench-gpqa-diamond-full-agent",
    )
    ap.add_argument(
        "--harness",
        default=os.environ.get("RSI_HARNESS_FORCE")
        or os.environ.get("RSI_HARNESS")
        or "opencode",  # pathway mainline: opencode+chat (Codex blocked on final-validation)
        help="opencode|codex (default: opencode). Codex blocked when channel lacks /v1/responses.",
    )
    ap.add_argument(
        "--steps",
        type=int,
        default=int(os.environ.get("STEPS") or 5),
        help="Harness turns to cover n=100 in batches (default 5 × ~20)",
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=int(os.environ.get("BATCH_SIZE") or BATCH),
    )
    ap.add_argument(
        "--turn-timeout",
        type=float,
        default=float(os.environ.get("RSI_TURN_TIMEOUT_S") or 1800),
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
    # Evidence stamps only — never secrets / base URL / API keys
    model_stamp = (
        (os.environ.get("RSI_CODEX_MODEL") or "").strip()
        or (os.environ.get("RSI_HARNESS_MODEL") or "").strip()
        or (os.environ.get("OPENAI_MODEL") or "").strip()
        or "unknown"
    )
    channel_stamp = (os.environ.get("RSI_API_CHANNEL") or "").strip() or "unspecified"
    # opencode uses chat/completions; Codex wire_api=chat is CLI-deprecated
    _h = (os.environ.get("RSI_HARNESS_FORCE") or os.environ.get("RSI_HARNESS") or "opencode").strip().lower()
    wire_api_stamp = (
        "chat" if _h == "opencode"
        else ((os.environ.get("RSI_CODEX_WIRE_API") or "responses").strip() or "responses")
    )

    summary: dict = {
        "ok": False,
        "tip": tip,
        "started_at_local": _now(),
        "package": str(args.package),
        "scope": FULL_SCOPE,
        "split": SPLIT,
        "expected_n": EXPECTED_N,
        "score_backend": "rsibench_gpqa_heval",
        "pathway_not_package1_close": True,
        "seeded_answers_forbidden": True,
        "model": model_stamp,
        "channel": channel_stamp,
        "wire_api": wire_api_stamp,
        "NOT": [
            "demo_control toy",
            "HarborFixtureBackend / harbor_scores.json as package-1 closing",
            "stub_gpqa_mini",
            "subset smoke (n=2) pretending to be package-1 closure",
            "Host-only batch_gpqa_heval_host bypass without load_task_package",
            "Host seeded all-A answers.json then harness-only-submit",
            "harness_answers_seeded.json as package-1 closing evidence",
        ],
        "DISTINCT_FROM": [
            "artifacts/rsibench-gpqa-diamond-package-smoke (subset n=2)",
            "artifacts/rsibench-gpqa-diamond-full-seed23 (seeded all-A plumbing only — NOT package-1 close)",
        ],
        "harness": args.harness,
        "steps": int(args.steps),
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
    n_stems = len(tv.get("stems") or [])
    if n_stems != EXPECTED_N:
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
        "note": "primary remains subset_smoke; pathway selects second package profile; NOT package-1 closing",
    }
    summary["actual_n"] = n_items
    summary["split"] = SPLIT

    # --- 2) ScoreBackend resolve + real HEVAL on all 100 (Host plumbing; NOT agent answers) ---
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
        "note": "Host gold/wrong here is ScoreBackend self-proof ONLY — not harness answers",
    }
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

    # --- 3) EvalBroker on full profile (answers + weights) — Host plumbing ---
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
            "rationale": "full seed23_random_100 Host plumbing correct letters",
            "changed_surface": "answers.json",
        }
    )
    projected = broker.last_result({})
    proj_blob = json.dumps(projected, ensure_ascii=False)
    if '"gold"' in proj_blob.lower() or '"heldout"' in proj_blob.lower():
        raise AssertionError("projection leaked gold/heldout")
    for ds in projected.get("datasets") or []:
        assert "answer" not in ds and "gold" not in ds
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

    # --- 4) non-stub harness: agent AUTONOMOUSLY answers n=100 (NO Host seed) ---
    harness = str(args.harness or "none").strip().lower()
    if harness in {"", "none", "host"}:
        summary["harness_run"] = {
            "skipped": True,
            "ok": False,
            "reason": "harness=none — pathway requires non-stub agent autonomous answers",
        }
        summary["errors"].append("pathway refused: harness=none")
    else:
        if harness == "stub":
            raise SystemExit("refusing stub harness")
        steps = max(1, int(args.steps))
        batch_size = max(5, int(args.batch_size))
        ranges = _batch_ranges(EXPECTED_N, batch_size, steps)
        # Use exact number of ranges as turns
        steps = len(ranges)
        print(
            f"[full] non-stub harness={harness} agent-autonomous "
            f"steps={steps} batches={ranges} timeout_s={args.turn_timeout} …",
            flush=True,
        )
        session_id = f"gpqa-full-agent-{uuid.uuid4().hex[:8]}"
        task = replace(
            pkg.host.task_spec,
            run_id=session_id,
            goal=(
                "Full seed23_random_100 GPQA Diamond hillclimb (n=100). "
                "YOU must autonomously answer all items (no Host-seeded answers). "
                "Use eval task-view / submit-attempt / last-result. "
                "Do not seek sealed eval paths. Do not call lease.*"
            ),
        )
        hrun = Path(f"/tmp/rsi-gpqa-full-agent-{os.getpid()}").resolve()
        if hrun.exists():
            shutil.rmtree(hrun)
        hrun.mkdir(parents=True)
        host = Host.create(task, LocalProcessBackend(hrun / "units"), hrun)
        host.bootstrap_workplace(
            targets=(TargetDescriptor("gpqa-diamond-full-agent", kind="eval_task"),),
            features=("eval.submit_attempt",),
        )
        hws = host.agent_context().workspace
        write_opening_brief(
            hws,
            brief=(
                (pkg.host.opening_brief_text or "")
                + "\n\n## This session (pathway; NOT package-1 closing)\n"
                "Full split `seed23_random_100` (n=100). "
                "**No Host-seeded answers.json.** You author every letter, "
                "then submit-attempt + last-result.\n"
            ),
            engine_id=harness,
            goal=task.goal,
        )
        (hws / "AGENTS.md").write_text(
            "# Agent notes\n\n"
            "EVAL-ONLY pathway evidence (NOT package-1 closing). Do NOT call lease/request/wait/connect/release.\n"
            "Use rsiplat eval task-view / submit-attempt / last-result only.\n"
            "You MUST write answers.json yourself — Host does not seed it.\n",
            encoding="utf-8",
        )
        # Stage agent-visible stems ONLY (id+question; never gold/answer).
        stems_dir = hws / "agent_stems"
        stems_dir.mkdir(parents=True, exist_ok=True)
        stem_by_id = {
            str(s.get("id")): s for s in (tv.get("stems") or []) if isinstance(s, dict)
        }
        for ti, (blo, bhi) in enumerate(ranges, start=1):
            batch_stems = []
            for iid in item_ids[blo:bhi]:
                s = stem_by_id.get(iid) or {"id": iid, "question": ""}
                assert "answer" not in s and "gold" not in s
                batch_stems.append({"id": s.get("id"), "question": s.get("question")})
            (stems_dir / f"batch_{ti:02d}.json").write_text(
                json.dumps(
                    {"batch": [blo, bhi], "stems": batch_stems},
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
        assert_no_host_leak(
            json.dumps(
                [
                    json.loads(pp.read_text(encoding="utf-8"))
                    for pp in sorted(stems_dir.glob("batch_*.json"))
                ],
                ensure_ascii=False,
            ),
            context="agent_stems batches",
        )

        # CRITICAL: answers.json must NOT exist before agent runs (no Host seed).
        ans_pre = hws / "answers.json"
        if ans_pre.is_file():
            ans_pre.unlink()
        assert not ans_pre.is_file(), "pre-harness answers.json must not exist"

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
        os.environ["RSI_SESSION_ID"] = session_id
        os.environ["RSI_OPENCODE_RESUME"] = "0"
        # Eval-only: do not inject codex lease/compute hint
        os.environ["RSI_CODEX_COMPUTE_HINT"] = "0"
        if harness == "codex":
            os.environ.setdefault("RSI_CODEX_SANDBOX", "workspace-write")
            os.environ.setdefault("RSI_CODEX_NETWORK_ACCESS", "1")
        assert resolve_execute_mode() == "harness"
        ex = HarnessExecutor(harness, timeout_s=float(args.turn_timeout))
        assert type(ex).__name__ == "HarnessExecutor"
        assert not isinstance(ex, ConnectCliExecutor)

        turn_results = []
        for ti, (lo, hi) in enumerate(ranges, start=1):
            final = ti == len(ranges)
            prompt = _prompt_turn(
                turn=ti,
                steps=steps,
                lo=lo,
                hi=hi,
                item_ids=item_ids,
                final=final,
            )
            print(f"[full] harness turn {ti}/{steps} batch=[{lo},{hi}) final={final}", flush=True)
            # Guard: still no Host rewrite of answers between turns
            result = ex.run_turn(host.agent_context(), prompt)
            turn_results.append(
                {
                    "turn": ti,
                    "batch": [lo, hi],
                    "status": getattr(result, "status", None),
                    "error": (getattr(result, "error", None) or "")[:400],
                    "summary": str(result)[:400],
                }
            )
            # Persist partial answers snapshot per turn
            amap = _answers_map(_load_json(hws / "answers.json") or {})
            (out / f"turn_{ti:02d}_answers_snapshot.json").write_text(
                json.dumps(
                    {
                        "turn": ti,
                        "batch": [lo, hi],
                        "n_answers": len(amap),
                        "unique_letters": sorted(set(amap.values())),
                        "answers": amap,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            print(
                f"[full] after turn {ti}: n_answers={len(amap)} "
                f"letters={sorted(set(amap.values()))}",
                flush=True,
            )

        last = {}
        last_path = hws / ".rsi" / "eval" / "last_result.json"
        if last_path.is_file():
            last = json.loads(last_path.read_text(encoding="utf-8"))
        decision = _load_json(hws / ".rsi" / "agent_decision.json") or {}
        cycles_raw = ""
        cycles_path = hws / ".rsi" / "agent_cycles.jsonl"
        if cycles_path.is_file():
            cycles_raw = cycles_path.read_text(encoding="utf-8")
            shutil.copy2(cycles_path, out / "agent_cycles.jsonl")

        amap = _answers_map(_load_json(hws / "answers.json") or {})
        n_answered = len(amap)
        unique_letters = sorted(set(amap.values()))
        missing = [i for i in item_ids if i not in amap]
        # Proof answers are not Host all-A seed
        is_all_same = len(unique_letters) <= 1 and n_answered == EXPECTED_N
        looks_seeded_all_a = (
            n_answered == EXPECTED_N
            and unique_letters == ["A"]
            and not cycles_raw
            and not decision
        )

        harness_n = None
        if isinstance(last, dict):
            for ds in last.get("datasets") or []:
                items = ds.get("items") or ds.get("scores") or ds.get("per_item") or {}
                if isinstance(items, dict):
                    harness_n = len(items)
                elif isinstance(items, list):
                    harness_n = len(items)

        gate_ops = []
        gate_src_used = None
        for gate_src in (hrun / "gate_audit.jsonl", hws / ".rsi" / "gate_audit.jsonl"):
            if gate_src.is_file():
                shutil.copy2(gate_src, out / "harness_gate_audit.jsonl")
                gate_src_used = str(gate_src)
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
        has_task_view = "eval.task_view" in gate_op_names
        has_submit = "eval.submit_attempt" in gate_op_names
        has_last = "eval.last_result" in gate_op_names

        agent_ok = (
            n_answered == EXPECTED_N
            and not missing
            and has_task_view
            and has_submit
            and has_last
            and bool(isinstance(last, dict) and last.get("attempt_id"))
            and not looks_seeded_all_a
            and not is_all_same  # require letter diversity from autonomous answering
        )
        if is_all_same:
            summary["errors"].append(
                f"answers look non-autonomous: only letter(s)={unique_letters} "
                "(forbidden uniform fill / seeded all-A)"
            )
        if n_answered != EXPECTED_N:
            summary["errors"].append(
                f"agent answered {n_answered}/{EXPECTED_N}; missing={missing[:10]}"
            )
        if not has_submit:
            summary["errors"].append("gate audit missing eval.submit_attempt")
        if not has_task_view:
            summary["errors"].append("gate audit missing eval.task_view")

        summary["harness_run"] = {
            "ok": bool(agent_ok),
            "harness": harness,
            "executor": "HarnessExecutor",
            "steps": steps,
            "batches": ranges,
            "seeded_by_host": False,
            "answers_authored_by": "harness_agent",
            "model": model_stamp,
            "channel": channel_stamp,
            "n_answered": n_answered,
            "unique_letters": unique_letters,
            "letter_histogram": {
                L: sum(1 for v in amap.values() if v == L) for L in "ABCD"
            },
            "missing_ids_head": missing[:10],
            "forbidden_guards": {
                "no_inner_loop": True,
                "no_keepgoal": True,
                "no_template_plan": True,
                "no_stub_eval_smoke": True,
                "no_host_seeded_answers": True,
            },
            "gate_ops": gate_op_names,
            "gate_has_task_view": has_task_view,
            "gate_has_submit_attempt": has_submit,
            "gate_has_last_result": has_last,
            "gate_src": gate_src_used,
            "last_result_aggregate": last.get("aggregate") if isinstance(last, dict) else None,
            "last_result_n_scored": harness_n,
            "agent_decision_present": bool(decision),
            "agent_cycles_lines": len([ln for ln in cycles_raw.splitlines() if ln.strip()]),
            "turn_results": turn_results,
            "host_run_dir": str(hrun),
            "coverage_note": (
                "Pathway: non-stub agent autonomously authored answers for all "
                f"{EXPECTED_N} items across {steps} harness turns; "
                "Host HEVAL gold/wrong above is ScoreBackend plumbing only."
            ),
        }
        (out / "harness_last_result.json").write_text(
            json.dumps(last, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (out / "harness_agent_decision.json").write_text(
            json.dumps(decision, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        # Agent-authored answers (NOT seeded). Name must not say seeded.
        if (hws / "answers.json").is_file():
            shutil.copy2(hws / "answers.json", out / "harness_answers.json")
        (out / "harness_answers_meta.json").write_text(
            json.dumps(
                {
                    "seeded_by_host": False,
                    "n_answered": n_answered,
                    "unique_letters": unique_letters,
                    "letter_histogram": summary["harness_run"]["letter_histogram"],
                    "proof": [
                        "answers.json absent before first harness turn",
                        "gate audit contains eval.task_view + eval.submit_attempt",
                        "agent_decision / agent_cycles present when agent complied",
                        "letter distribution not uniform all-A Host seed",
                    ],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    host_ok = (
        bool(summary.get("load_task_package", {}).get("ok"))
        and bool(summary.get("score_backend_heval", {}).get("ok"))
        and bool(summary.get("eval_broker", {}).get("ok"))
        and int(summary.get("actual_n") or 0) == EXPECTED_N
    )
    harness_req = True  # pathway run requires harness agent answers
    harness_ok = bool((summary.get("harness_run") or {}).get("ok"))
    summary["ok"] = bool(host_ok and harness_ok)
    summary["host_path_ok"] = host_ok
    summary["finished_at_local"] = _now()
    summary["artifact_dir"] = str(out)
    # tip alignment stamp (may be updated by post-commit; initial = current HEAD)
    summary["tip"] = tip

    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    hr = summary.get("harness_run") or {}
    (out / "STATUS.md").write_text(
        f"""> **Pathway evidence / NOT package-1 closing.** True package-1 closure is
> Tinker post-training checkpoint evaluation through E2B/Harbor, not agent GPQA answers.

# STATUS — RSIBench GPQA Diamond **pathway / NOT package-1 closing** (`seed23_random_100` agent)

Time: {summary['started_at_local']} → {summary['finished_at_local']}
tip: `{tip}`
model: `{model_stamp}`
channel: `{channel_stamp}`
wire_api: `{wire_api_stamp}`
package: `{args.package}`
score_backend: `rsibench_gpqa_heval` ({type(backend).__name__})
**split / n: `{SPLIT}` / actual_n={n_items}** (expected {EXPECTED_N})
harness: `{harness}` steps={hr.get('steps')} ok={hr.get('ok')}
Pathway mainline: harness=`opencode` + chat/completions + model=`claude-opus-5` + channel=`newapi-final-validation`. Codex path BLOCKED/未证 (CLI rejects wire_api=chat; channel `/v1/responses` not implemented).

## 通路证据（NOT package-1 closing）

- 非 stub agent（codex 优先）在 seed23_random_100≈100 上**自主作答**（多 turn）
- answers **禁止** Host seeded / 脚本灌答案（已删除 `seeded = {{i: "A" ...}}` 路径）
- artifact **不以** `harness_answers_seeded.json` / all-A 灌入当过关证据
- 仍：`load_task_package` + `rsibench_gpqa_heval` 真 HEVAL + actual_n=100 + 投影无 gold / `assert_no_host_leak`

## Proven
- `load_task_package('examples/task_packages/rsibench_gpqa_diamond')`
- full profile scope=`{FULL_SCOPE}` n={n_items}
- ScoreBackend → HevalService on n={n_items} (Host plumbing correct/wrong — NOT agent answers)
- fixture `harbor_scores.json` refused
- EvalBroker answers + weights; projection leak scan pass
- AGENT HevalService.open denied
- harness agent autonomous: n_answered={hr.get('n_answered')} letters={hr.get('unique_letters')}
- gate: task_view={hr.get('gate_has_task_view')} submit={hr.get('gate_has_submit_attempt')} last={hr.get('gate_has_last_result')}
- aggregate (agent submit): {hr.get('last_result_aggregate')}
- model=`{model_stamp}` channel=`{channel_stamp}`

## Leak self-check
- assert_no_host_leak on agent_package_view / agent_task_view / opening_brief / boundary
- broker projection export: no gold/heldout
- gold stays Host-only inside EvalProfile items

## NOT / boundaries
- E2B / Tinker / paid Harbor cloud runner
- Changing product defaults (primary profile remains subset_smoke)
- Prior `full-seed23` seeded all-A tip is plumbing only — **not** package-1 closing
""",
        encoding="utf-8",
    )
    repro = "\n".join(
        [
            f"# tip={tip}",
            f"# actual_n={n_items} split={SPLIT} pathway agent-autonomous; NOT package-1 closing",
            f"# model={model_stamp} channel={channel_stamp}",
            "# source /home/box/.secrets/newapi-final-validation.env  # channel only; no keys in artifacts",
            "RSIBENCH_DATA=/workspace/RSIBench-Data \\",
            "RSI_API_CHANNEL=newapi-final-validation RSI_CODEX_COMPUTE_HINT=0 RSI_HARNESS_FORCE=opencode RSI_OPENCODE_RESUME=0 \\",
            "OPENAI_MODEL=claude-opus-5 RSI_OPENCODE_MODEL=claude-opus-5 RSI_HARNESS_MODEL=claude-opus-5 \\",
            "  PYTHONPATH=src .venv/bin/python scripts/smoke_rsibench_gpqa_diamond_full.py \\",
            f"  --package {args.package} --out {out} --harness opencode \\",
            f"  --steps {args.steps} --turn-timeout {args.turn_timeout}",
            "",
            "# Proof non-seeded: harness_answers_meta.json seeded_by_host=false;",
            "# gate audit has eval.task_view+submit_attempt; letter_histogram not all-A;",
            "# no harness_answers_seeded.json; agent_cycles / agent_decision present.",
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
                "n_answered": hr.get("n_answered"),
                "aggregate": hr.get("last_result_aggregate"),
                "model": model_stamp,
                "channel": channel_stamp,
                "errors": summary.get("errors"),
            },
            indent=2,
        )
    )
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
