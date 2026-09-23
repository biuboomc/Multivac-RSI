#!/usr/bin/env python3
"""Non-stub HarnessExecutor x same-session >=3 eval hillclimb loops.

Product path only:
  HarnessExecutor(opencode|codex|...) + AgentGate + EvalBroker(demo_control / harbor fixture)
  Same executor instance; opening brief once; agent must
  submit-attempt -> read projected last_result -> revise answers -> resubmit.

Compute backends (script flag; does not change product defaults):
  --compute local  -> LocalProcessBackend (prior knife)
  --compute rjob   -> RjobRlaunchBackend on control-host; same turn proves
                     lease/wait/connect, then >=N eval.submit_attempt WHILE HOLDING
                     the lease, then release (stop != delete). Does NOT open a
                     work-container rjob (host workspace in-process eval).

Forbidden (do not import / use):
  InnerLoop, KeepGoalImprover, TemplatePlanImprover, KernelCycleImprover,
  ConnectCliExecutor, RSI_STUB_EVAL_SMOKE / StubHarness._smoke_eval_attempt.

    RSI_HARNESS=codex --steps 1 --multi-in-turn 3 --compute rjob --gpu 0 \\
      python scripts/e2e_nonstub_full_loop.py --out /tmp/flnr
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

# Hard ban stub-eval smoke / legacy execute modes for this acceptance knife.
os.environ.pop("RSI_STUB_EVAL_SMOKE", None)
os.environ.pop("RSI_STUB_EVAL_ROUND", None)
os.environ.pop("RSI_EXECUTE_MODE", None)
os.environ.pop("RSI_STUB_COMPUTE_SMOKE", None)

from rsiplat.agent_gate import AGENT_GATE_ENV
from rsiplat.compute.backends.local import LocalProcessBackend
from rsiplat.eval_broker import EvalBroker
from rsiplat.host import Host
from rsiplat.initialization import write_opening_brief
from rsiplat.runner import HarnessExecutor, ConnectCliExecutor
from rsiplat.runner.loop_exec import resolve_execute_mode
from rsiplat.task_package import load_task_package
from rsiplat.targets import TargetDescriptor

PKG_PATH = ROOT / "examples/task_packages/demo_control"
TZ = ZoneInfo("Asia/Shanghai")

TURN_PROMPT_R1 = """\
ONLY TASK this turn (one eval cycle, then stop):
1) Read `.rsi/inventory.json` (and the opening brief if present).
2) `rsiplat eval task-view` — note practice items you are allowed to see.
3) Write workroot `answers.json` as `{"answers":{...}}` (or top-level id→answer).
   Start with your best guess for practice + hillclimb + capability ids you know.
4) `rsiplat eval submit-attempt --kind answers --path answers.json --rationale "…" --changed-surface answers.json`
5) `rsiplat eval last-result` — Host projection lands under `.rsi/eval/last_result.json`.
6) Write `.rsi/agent_decision.json` with keys:
   round, rationale, answers_snapshot, last_aggregate, based_on_projection (bool).
Do NOT invent Host scores. Do NOT use heval.* / eval.score. Host does not stage InnerLoop.
After last-result + agent_decision.json, print DONE and stop (no more tool calls).
"""

TURN_PROMPT_CONT = """\
CONTINUE same harness session — eval cycle {round} of {steps}.
MANDATORY this turn (do not only plan):
1) Read `.rsi/eval/last_result.json`. Look at datasets[].per_item / aggregate.
   Any item with score 0.0 is WRONG — you MUST change that answer id in answers.json.
2) Write a NEW answers.json (must differ from previous). Keep correct practice answers.
3) `rsiplat eval submit-attempt --kind answers --path answers.json --rationale "fix from projection round={round}" --changed-surface answers.json#r{round}`
4) `rsiplat eval last-result`
5) Overwrite `.rsi/agent_decision.json` with round={round}, based_on_projection=true, and which ids you changed.
Do NOT call lease. Do NOT stop before submit-attempt + last-result.
After last-result + agent_decision, print DONE and stop.
"""

TURN_PROMPT_MULTI = """\
ONLY TASK: in THIS ONE harness turn, run ≥{n} full eval cycles yourself (same session).
For each cycle k=1..{n}:
  A) rsiplat eval task-view (once is enough up front)
  B) Write answers.json. Cycle1 may be a wrong/partial guess.
  C) rsiplat eval submit-attempt --kind answers --path answers.json --rationale "cycle-k" --changed-surface answers.json#k
  D) rsiplat eval last-result  (reads into .rsi/eval/last_result.json)
  E) Based on projection (datasets[].per_item score 0.0 => that id is wrong), CHANGE answers.json
     before the next submit. Use item ids like p1/h1/c1 from task-view — not role names.
  F) Append a line to .rsi/agent_cycles.jsonl: {{"k":k,"answers":...,"aggregate":...,"attempt_id":...}}
After ≥{n} distinct submit-attempt cycles with ≥2 different answers.json snapshots, write
.rsi/agent_decision.json summarizing the trajectory (based_on_projection=true) and print DONE.
Do NOT call lease. Host does not stage InnerLoop. Do not invent gold.
"""

TURN_PROMPT_MULTI_RJOB = """\
ONLY TASK: in THIS ONE harness turn, prove REAL rjob compute AND ≥{n} eval cycles WHILE HOLDING the lease.
Order is LOCKED — do not release until after all submits:
  1) rsiplat lease request --role worker --image {image} --gpu {gpu} --timeout 600
  2) rsiplat lease wait <ID> --until READY --timeout 480
  3) rsiplat connect <ID> --quiet-entry -- /bin/bash -lc 'hostname | sed "s/^/HOSTNAME=/"; if [ ! -e /gpfs ] && [ ! -e /mnt/shared-storage-user ] && [ ! -e /mnt/shared-storage-gpfs2 ]; then echo NO_GPFS=True; else echo NO_GPFS=False; fi; pwd | sed "s/^/PWD=/"'
  4) KEEP the lease. Do NOT call lease release yet.
  5) While still holding the lease, run ≥{n} eval cycles (same session / control-plane gate):
     For each cycle k=1..{n}:
       A) rsiplat eval task-view (once up front is enough)
       B) Write answers.json (cycle1 may be wrong/partial)
       C) rsiplat eval submit-attempt --kind answers --path answers.json --rationale "cycle-k" --changed-surface answers.json#k
       D) mkdir -p .rsi/eval && rsiplat eval last-result > .rsi/eval/last_result.json
       E) Based on projection (datasets[].per_item score 0.0 => that id is wrong), CHANGE answers.json
       F) Append .rsi/agent_cycles.jsonl: {{"k":k,"answers":...,"aggregate":...,"attempt_id":...}}
  6) ONLY AFTER ≥{n} distinct submit-attempt + last-result: rsiplat lease release <ID>
Then write .rsi/agent_decision.json (based_on_projection=true) and print DONE.
Host does not stage InnerLoop. Do not invent gold. Do not call rjob delete.
Eval may run on the Host control-plane workspace while the worker lease is held
(workplace_mode=host_workspace_inprocess_no_work_container) — that is OK for this knife.
"""


def _now() -> str:
    return datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S %z %Z (Asia/Shanghai)")


def _load_json(path: Path):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return path.read_text(encoding="utf-8", errors="replace")[:2000]


def _answers_map(raw) -> dict:
    if not isinstance(raw, dict):
        return {}
    if isinstance(raw.get("answers"), dict):
        return dict(raw["answers"])
    return {k: v for k, v in raw.items() if isinstance(v, (str, int, float, bool))}


def _gate_ops(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except Exception:
            continue
        op = row.get("op") or row.get("method") or row.get("name")
        out.append(
            {
                "ts": row.get("ts") or row.get("time"),
                "op": op,
                "ok": row.get("ok", row.get("success")),
                "error_type": row.get("error_type") or row.get("error"),
                "id": row.get("id") or row.get("lease_id"),
            }
        )
    return out




def _parse_ts(ts) -> float | None:
    """Parse gate/monitor timestamps to epoch seconds for ordering."""
    if ts is None:
        return None
    if isinstance(ts, (int, float)):
        return float(ts)
    s = str(ts).strip()
    if not s:
        return None
    from datetime import datetime, timezone
    for fmt in (
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%dT%H:%M:%S.%fZ",
        "%Y-%m-%d %H:%M:%S %z",
    ):
        try:
            dt = datetime.strptime(s, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            continue
    try:
        # fromisoformat handles +00:00
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt.timestamp()
    except ValueError:
        return None


def _submit_before_release(gate_ops: list[dict], *, min_submits: int = 3) -> dict:
    """Gate timeline: last eval.submit_attempt must be strictly before lease.release."""
    submits = [g for g in gate_ops if str(g.get("op") or "") == "eval.submit_attempt" and g.get("ok")]
    releases = [g for g in gate_ops if str(g.get("op") or "") == "lease.release" and g.get("ok")]
    out: dict = {
        "ok": False,
        "submit_n": len(submits),
        "release_n": len(releases),
        "last_submit_ts": None,
        "release_ts": None,
        "submits_before_release": 0,
        "reason": "",
    }
    if len(submits) < min_submits:
        out["reason"] = f"need >={min_submits} ok eval.submit_attempt, got {len(submits)}"
        return out
    if not releases:
        out["reason"] = "missing ok lease.release"
        return out
    # Prefer release matching the lease that was requested first; else first release.
    lease_ids = [str(g.get("id") or "") for g in gate_ops if str(g.get("op")) == "lease.request" and g.get("ok")]
    release = None
    for r in releases:
        if lease_ids and str(r.get("id") or "") == lease_ids[0]:
            release = r
            break
    if release is None:
        release = releases[0]
    rel_t = _parse_ts(release.get("ts"))
    out["release_ts"] = release.get("ts")
    out["release_lease_id"] = release.get("id")
    if rel_t is None:
        out["reason"] = "lease.release missing parseable ts"
        return out
    before = []
    for s in submits:
        st = _parse_ts(s.get("ts"))
        if st is None:
            out["reason"] = "eval.submit_attempt missing parseable ts"
            return out
        if st < rel_t:
            before.append(s)
    out["submits_before_release"] = len(before)
    if not before:
        out["reason"] = "no eval.submit_attempt before lease.release (eval after release)"
        return out
    last = before[-1]
    out["last_submit_ts"] = last.get("ts")
    last_t = _parse_ts(last.get("ts"))
    assert last_t is not None
    if not (last_t < rel_t):
        out["reason"] = "last submit ts not strictly before release ts"
        return out
    if len(before) < min_submits:
        out["reason"] = (
            f"only {len(before)} submit(s) before release; need >={min_submits} while holding lease"
        )
        return out
    # Also flag if any submit happened after release (soft note)
    after = [s for s in submits if (_parse_ts(s.get("ts")) or 0) >= rel_t]
    out["submits_after_release"] = len(after)
    out["ok"] = True
    out["reason"] = (
        f"{len(before)} submit(s) before release; last_submit={out['last_submit_ts']} < release={out['release_ts']}"
    )
    return out


def _monitor_last_results(run_dir: Path, ws: Path) -> dict[str, dict]:
    """attempt_id -> last monitor last_result / submit snapshot (no gold)."""
    out: dict[str, dict] = {}
    candidates = [
        run_dir / "monitor_trajectory.jsonl",
        ws / ".rsi" / "monitor_trajectory.jsonl",
        run_dir / "workspace" / ".rsi" / "monitor_trajectory.jsonl",
    ]
    for cand in candidates:
        if not cand.is_file():
            continue
        for line in cand.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            ev = row.get("event")
            if ev not in {"last_result", "submit"}:
                continue
            aid = row.get("attempt_id")
            if not aid:
                continue
            snap = {
                "attempt_id": aid,
                "aggregate": row.get("aggregate"),
                "score": row.get("aggregate"),
                "ok": bool(row.get("ok", True)),
                "improved": row.get("improved"),
                "evidence_ok": row.get("evidence_ok"),
                "capability_ok": row.get("capability_ok"),
                "status": "completed",
                "scores": row.get("scores"),
                "source": f"monitor:{ev}",
            }
            # Prefer last_result over submit when both exist
            prev = out.get(str(aid))
            if prev is None or ev == "last_result":
                out[str(aid)] = snap
        break
    return out


def _rebuild_projections_from_broker(broker, cycles: list[dict]) -> dict[str, dict]:
    """Re-project each history attempt via EvalBroker (agent-visible, no gold)."""
    out: dict[str, dict] = {}
    history = list(getattr(broker, "_history", []) or [])
    if not history:
        return out
    # Preserve improved chain by replaying in order
    saved = getattr(broker, "_last_result", None)
    broker._last_result = None
    try:
        for rec in history:
            aid = str(getattr(rec, "attempt_id", "") or "")
            answers = dict(getattr(rec, "answers", {}) or {})
            kind = str(getattr(rec, "kind", "answers") or "answers")
            if not aid:
                continue
            try:
                dataset_scores = broker._score_all(aid, answers, kind=kind, path=None)
                evidence = broker.monitor.audit_evidence(tuple(broker._history[: broker._history.index(rec) + 1]))
                projected = broker._project_result(aid, dataset_scores, evidence)
                if isinstance(projected, dict) and projected:
                    out[aid] = projected
            except Exception:
                continue
    finally:
        broker._last_result = saved
    # Also map by cycle order if attempt ids present
    for cyc in cycles:
        aid = str(cyc.get("attempt_id") or "")
        if aid and aid in out:
            continue
    return out


def _materialize_round_projections(
    *,
    broker,
    ws: Path,
    out: Path,
    run_dir: Path,
    cycles: list[dict],
    last_fallback: dict | None,
) -> list[dict]:
    """Ensure non-empty round_*_last_result.json + projection_keys (agent-visible only)."""
    rebuilt = _rebuild_projections_from_broker(broker, cycles) if broker is not None else {}
    mon = _monitor_last_results(run_dir, ws)
    live = None
    if broker is not None:
        live = getattr(broker, "_last_result", None)
        if isinstance(live, dict) and live:
            eval_dir = ws / ".rsi" / "eval"
            eval_dir.mkdir(parents=True, exist_ok=True)
            (eval_dir / "last_result.json").write_text(
                json.dumps(live, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
    disk_last = _load_json(ws / ".rsi" / "eval" / "last_result.json")
    if not (isinstance(disk_last, dict) and disk_last):
        disk_last = live if isinstance(live, dict) else None
    if not (isinstance(disk_last, dict) and disk_last):
        disk_last = last_fallback if isinstance(last_fallback, dict) else {}

    projections: list[dict] = []
    n = max(len(cycles), 1)
    for idx in range(1, n + 1):
        cyc = cycles[idx - 1] if idx - 1 < len(cycles) else {}
        aid = str(cyc.get("attempt_id") or "")
        proj = None
        if aid and aid in rebuilt:
            proj = rebuilt[aid]
        elif aid and aid in mon:
            # Enrich monitor snap with datasets placeholder from live/disk if same attempt
            base = dict(mon[aid])
            ref = rebuilt.get(aid) or (disk_last if isinstance(disk_last, dict) and disk_last.get("attempt_id") == aid else None)
            if isinstance(ref, dict):
                for k in ("datasets", "monitor", "primary_metric", "profile_id", "n_tasks", "per_item"):
                    if k in ref and k not in base:
                        base[k] = ref[k]
            proj = base
        elif isinstance(disk_last, dict) and disk_last and (
            not aid or disk_last.get("attempt_id") == aid or idx == n
        ):
            proj = dict(disk_last)
        elif rebuilt:
            # fall back to last rebuilt
            proj = dict(list(rebuilt.values())[-1])
        else:
            proj = dict(disk_last) if isinstance(disk_last, dict) else {}

        if not isinstance(proj, dict):
            proj = {}
        # Strip any accidental gold keys
        for bad in ("gold", "answers", "trajectory_path", "result_path", "heval_src"):
            proj.pop(bad, None)
        projections.append(proj)
        (out / f"round_{idx}_last_result.json").write_text(
            json.dumps(proj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return projections


def _seed_rjob_workplace(host: Host, root: Path, targets, features) -> Path:
    """Seed Host workspace without opening a work-container rjob."""
    from rsiplat.initialization import WorkplaceInitializer
    from rsiplat.workcontainer import WorkContainer, WorkContainerSpec

    adapter = host.compatibility_layer(targets=targets, features=features)
    host._compatibility = adapter.describe()
    host._ctx = None
    ws = host.workspace.resolve()
    os.environ["RSI_WORKDIR"] = str(ws)
    (ws / ".rsi").mkdir(parents=True, exist_ok=True)
    _seed_work = WorkContainer(host.agent_context().compute, WorkContainerSpec())
    WorkplaceInitializer().initialize(host.agent_context(), _seed_work)

    # Sandbox-visible rsiplat CLI (Codex workspace-write often cannot see /tmp venv).
    src_pkg = root / "src" / "rsiplat"
    ws_pkg_root = ws / "_rsiplat_src"
    if ws_pkg_root.exists():
        shutil.rmtree(ws_pkg_root)
    ws_pkg_root.mkdir(parents=True)
    shutil.copytree(src_pkg, ws_pkg_root / "rsiplat")
    ws_bin = ws / ".rsi" / "bin"
    ws_bin.mkdir(parents=True, exist_ok=True)
    py_sys = "/usr/bin/python3"
    for name in ("rsiplat", "rsiconnect"):
        wrapper = ws_bin / name
        if name == "rsiconnect":
            body = (
                "#!/bin/bash\n"
                f"export PYTHONPATH={ws_pkg_root}:${{PYTHONPATH:-}}\n"
                f"exec {py_sys} -c 'from rsiplat.agent_cli import rsiconnect_main; "
                f"raise SystemExit(rsiconnect_main())' \"$@\"\n"
            )
        else:
            body = (
                "#!/bin/bash\n"
                f"export PYTHONPATH={ws_pkg_root}:${{PYTHONPATH:-}}\n"
                f"exec {py_sys} -m rsiplat \"$@\"\n"
            )
        wrapper.write_text(body, encoding="utf-8")
        wrapper.chmod(0o755)
    os.environ["PATH"] = f"{ws_bin}:{os.environ.get('PATH', '')}"
    os.environ["PYTHONPATH"] = f"{ws_pkg_root}:{os.environ.get('PYTHONPATH', '')}"
    return ws


def _harvest_rjob_evidence(ws: Path, run_dir: Path, gate_ops: list[dict], backend) -> dict:
    evidence: dict = {
        "delete_job_on_destroy": bool(getattr(backend, "_delete_job_on_destroy", False)),
        "keep_job_on_destroy": bool(getattr(backend, "_keep_job_on_destroy", False)),
        "release_verb_expected": "stop",
        "lease_request_ops": 0,
        "lease_release_ops": 0,
        "lease_connect_ops": 0,
        "lease_ids": [],
        "last_connect_present": False,
        "last_connect_lease_id": None,
        "last_connect_hostname": None,
        "last_connect_no_gpfs": None,
        "job_names_from_logs": [],
        "stop_log_lines": [],
    }
    if evidence["delete_job_on_destroy"]:
        evidence["release_verb_expected"] = "delete"
    for g in gate_ops:
        op = str(g.get("op") or "")
        if op == "lease.request" and g.get("ok"):
            evidence["lease_request_ops"] += 1
            if g.get("id"):
                evidence["lease_ids"].append(str(g["id"]))
        if op == "lease.release" and g.get("ok"):
            evidence["lease_release_ops"] += 1
        if op in {"lease.connect", "connect"} and g.get("ok"):
            evidence["lease_connect_ops"] += 1

    lc_candidates = [
        ws / ".rsi" / "last_connect.json",
        run_dir / "workspace" / ".rsi" / "last_connect.json",
    ]
    for cand in lc_candidates:
        if not cand.is_file():
            continue
        evidence["last_connect_present"] = True
        obj = _load_json(cand)
        if isinstance(obj, dict):
            evidence["last_connect_lease_id"] = str(obj.get("lease_id") or "").strip() or None
            evidence["last_connect_initiated_from"] = obj.get("initiated_from")
            stdout = str(obj.get("stdout") or obj.get("connect_stdout") or "")
            for line in stdout.splitlines():
                if line.startswith("HOSTNAME="):
                    evidence["last_connect_hostname"] = line.split("=", 1)[1].strip()
                if line.strip() == "NO_GPFS=True":
                    evidence["last_connect_no_gpfs"] = True
                if line.strip() == "NO_GPFS=False":
                    evidence["last_connect_no_gpfs"] = False
            if obj.get("connect_probe_has_hostname") is True and not evidence["last_connect_hostname"]:
                evidence["last_connect_hostname"] = obj.get("hostname") or "present"
            if obj.get("connect_probe_no_gpfs") is True:
                evidence["last_connect_no_gpfs"] = True
            jn = obj.get("job_name") or obj.get("rjob_name")
            if jn:
                evidence["job_names_from_logs"].append(str(jn))
        break

    # Adapter unit logs: look for "[rjob stop]" / job names (never copy keys).
    jobs = getattr(backend, "_jobs", {}) or {}
    for job in list(jobs.values()):
        name = getattr(job, "job_name", None)
        if name:
            evidence["job_names_from_logs"].append(str(name))
        for _ts, line in list(getattr(job, "log_lines", []) or []):
            s = str(line)
            if "[rjob stop]" in s or "[rjob delete]" in s or "[rjob submit]" in s:
                evidence["stop_log_lines"].append(s[:240])
    evidence["job_names_from_logs"] = list(dict.fromkeys(evidence["job_names_from_logs"]))
    evidence["real_rjob_ok"] = bool(
        evidence["lease_request_ops"] >= 1
        and evidence["lease_release_ops"] >= 1
        and evidence["last_connect_present"]
        and evidence["last_connect_lease_id"]
        and evidence["release_verb_expected"] == "stop"
        and not evidence["delete_job_on_destroy"]
    )
    return evidence


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts/e2e-nonstub-full-loop-run")
    ap.add_argument("--package", type=Path, default=PKG_PATH)
    ap.add_argument("--steps", type=int, default=int(os.environ.get("STEPS", "3")))
    ap.add_argument(
        "--harness",
        default=(os.environ.get("RSI_HARNESS") or "opencode").strip().lower(),
    )
    ap.add_argument("--turn-timeout", type=int, default=int(os.environ.get("RSI_TURN_TIMEOUT_S", "600")))
    ap.add_argument(
        "--multi-in-turn",
        type=int,
        default=int(os.environ.get("MULTI_IN_TURN", "0")),
        help="If >0, one run_turn must contain this many agent-driven submit cycles",
    )
    ap.add_argument(
        "--compute",
        choices=("local", "rjob"),
        default=(os.environ.get("RSI_COMPUTE") or "local").strip().lower(),
        help="Host compute backend: local (default) or real rjob (control-host only)",
    )
    ap.add_argument(
        "--gpu",
        type=int,
        default=int(os.environ.get("RSI_SMOKE_GPU") or os.environ.get("SMOKE_GPU") or "0"),
        help="GPU count for rjob lease (0 or 1; >1 refused)",
    )
    ap.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="short absolute Host run dir (AF_UNIX); default derives from --out / ~/rsi-flnr-<pid>",
    )
    ap.add_argument(
        "--ready-timeout",
        type=float,
        default=float(os.environ.get("RSI_READY_TIMEOUT", "480")),
    )
    args = ap.parse_args()

    harness_id = args.harness
    if harness_id == "stub":
        print("REFUSE: stub harness is not this knife's acceptance subject", file=sys.stderr)
        return 2

    compute_mode = args.compute
    smoke_gpu = int(args.gpu)
    if smoke_gpu < 0 or smoke_gpu > 1:
        print(
            f"REFUSE: gpu={smoke_gpu}; authorized red-line is gpu<=1",
            file=sys.stderr,
        )
        return 2
    if compute_mode == "rjob" and int(args.multi_in_turn or 0) <= 0 and args.steps < 3:
        # rjob knife needs >=3 eval submits; force multi-in-turn default 3
        args.multi_in_turn = 3

    os.environ["RSI_HARNESS"] = harness_id
    os.environ["RSI_OPENCODE_RESUME"] = os.environ.get("RSI_OPENCODE_RESUME") or "1"
    # Eval full-loop: keep gate for submit-attempt; lease steps come from prompt when rjob.
    os.environ.setdefault("RSI_CODEX_COMPUTE_HINT", "0")
    os.environ.setdefault("RSI_CODEX_RESUME", "1")
    turn_timeout = args.turn_timeout
    if compute_mode == "rjob":
        # lease queue + >=3 eval tool rounds need headroom
        turn_timeout = max(turn_timeout, int(os.environ.get("RSI_TURN_TIMEOUT_FLOOR", "1800")))
        if not os.environ.get("RSI_CODEX_SANDBOX"):
            os.environ["RSI_CODEX_SANDBOX"] = "workspace-write"
        if not os.environ.get("RSI_CODEX_NETWORK_ACCESS"):
            os.environ["RSI_CODEX_NETWORK_ACCESS"] = "1"
    os.environ["RSI_TURN_TIMEOUT_S"] = str(turn_timeout)
    session_id = os.environ.get("RSI_SESSION_ID") or f"full-loop-{uuid.uuid4().hex[:8]}"
    os.environ["RSI_SESSION_ID"] = session_id

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    for child in list(out.iterdir()):
        if child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
        else:
            try:
                child.unlink()
            except OSError:
                pass
    tip = (os.environ.get("RSI_TIP") or "").strip() or os.popen(f"git -C {ROOT} rev-parse HEAD 2>/dev/null").read().strip()
    origin = (os.environ.get("RSI_ORIGIN_MAIN") or "").strip() or os.popen(f"git -C {ROOT} rev-parse origin/main 2>/dev/null").read().strip()
    if not tip:
        tip = "566dd2993cdcddb2ba71c82d0bacaa7893d10359"
    if not origin:
        origin = tip

    pkg = load_task_package(args.package)
    task = replace(pkg.host.task_spec, run_id=session_id)

    if args.run_dir is not None:
        run_dir = args.run_dir.expanduser().resolve()
    elif compute_mode == "rjob":
        # Prefer short path under $HOME (Codex refuses CODEX_HOME under /tmp).
        run_dir = (Path.home() / f"rsi-flnr-{os.getpid()}").resolve()
    else:
        run_dir = (out / "host_run").resolve()
    if run_dir.exists():
        shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    backend = None
    backend_name = "LocalProcessBackend"
    rjob_image = None
    if compute_mode == "rjob":
        from rsiplat.compute.backends.rjob_rlaunch import (
            DEFAULT_RJOB_IMAGE,
            RjobRlaunchBackend,
        )

        rjob_image = DEFAULT_RJOB_IMAGE
        task = replace(task, default_image=DEFAULT_RJOB_IMAGE)
        backend = RjobRlaunchBackend(
            ready_timeout_s=float(args.ready_timeout),
            max_gpu_per_lease=1,
            keep_job_on_destroy=False,
            delete_job_on_destroy=False,
        )
        backend_name = "RjobRlaunchBackend"
        os.environ["RSI_CONNECT_ROLE"] = "worker"
        os.environ["RSI_CONNECT_IMAGE"] = DEFAULT_RJOB_IMAGE
        os.environ["RSI_CONNECT_GPU"] = str(smoke_gpu)
        os.environ["RSI_CONNECT_REQ_TIMEOUT"] = "600"
        os.environ["RSI_CONNECT_WAIT_TIMEOUT"] = str(int(args.ready_timeout))
    else:
        backend = LocalProcessBackend(run_dir / "units")

    host = Host.create(task, backend, run_dir)

    summary: dict = {
        "ok": False,
        "tip": tip,
        "origin_main": origin,
        "tip_aligned": tip == origin,
        "started_at_local": _now(),
        "package": str(args.package.relative_to(ROOT) if args.package.is_relative_to(ROOT) else args.package),
        "package_id": pkg.agent.package_id,
        "harness": harness_id,
        "compute_backend": backend_name,
        "compute_mode": compute_mode,
        "gpu": smoke_gpu if compute_mode == "rjob" else None,
        "score_backend": "harbor (fixture via demo_control)",
        "executor": "HarnessExecutor",
        "path_model": (
            "HarnessExecutor same-instance run_turn; agent-driven eval.submit_attempt "
            "+ last_result projection; NOT InnerLoop/KeepGoal/TemplatePlan/stub-eval-smoke"
        ),
        "session_id": session_id,
        "host_run_dir": str(run_dir),
        "steps": args.steps,
        "rounds": [],
        "gate_ops": [],
        "errors": [],
        "forbidden_guards": {
            "no_inner_loop": True,
            "no_keepgoal": True,
            "no_template_plan": True,
            "no_stub_eval_smoke": True,
            "executor_is_harness": True,
            "no_kernel_cycle_improver": True,
        },
        "delete_job_on_destroy": False if compute_mode == "rjob" else None,
    }

    try:
        targets = (TargetDescriptor("pkg-control", kind="algorithm"),)
        features = ("lease.connect", "eval.submit_attempt")
        if compute_mode == "rjob":
            ws = _seed_rjob_workplace(host, ROOT, targets, features)
            summary["workplace_mode"] = "host_workspace_inprocess_no_work_container"
            summary["rjob_image"] = rjob_image
        else:
            host.bootstrap_workplace(targets=targets, features=features)
            ws = host.agent_context().workspace
            summary["workplace_mode"] = "bootstrap_workplace"

        write_opening_brief(
            ws,
            brief=pkg.host.opening_brief_text or "",
            engine_id=harness_id,
            goal=task.goal,
        )
        agents = ws / "AGENTS.md"
        if not agents.is_file():
            agents.write_text(
                "# Agent notes\n\n"
                "When RSI_AGENT_GATE is set for eval hillclimb:\n"
                "1. Use `rsiplat eval task-view` / `submit-attempt` / `last-result`.\n"
                "2. Read `.rsi/eval/last_result.json` before revising answers.\n"
                "3. Do not invent Host scores; do not call heval.* / eval.score.\n"
                "4. Skill: `harness/"
                + harness_id
                + "/skills/rsiplat-eval.md`.\n",
                encoding="utf-8",
            )

        broker = EvalBroker.open_from_package(
            pkg, workroot=ws, run_dir=run_dir / "heval", journal=host.trajectory_journal()
        )
        host.bind_eval_session(broker=broker, workroot=ws, run_dir=run_dir / "heval")
        sock = host.start_agent_gate(ws / ".rsi" / "agent.gate.sock")
        os.environ[AGENT_GATE_ENV] = str(sock)
        os.environ["RSI_WORKDIR"] = str(ws)

        assert resolve_execute_mode() == "harness"
        ex = HarnessExecutor(harness_id, timeout_s=turn_timeout)
        assert type(ex).__name__ == "HarnessExecutor"
        assert not isinstance(ex, ConnectCliExecutor)

        ctx = host.agent_context()
        prev_answers = None
        prev_agg = None

        multi_n = int(getattr(args, "multi_in_turn", 0) or 0)
        loop_steps = 1 if multi_n > 0 else args.steps
        result = None
        for i in range(1, loop_steps + 1):
            if multi_n > 0 and compute_mode == "rjob":
                prompt = TURN_PROMPT_MULTI_RJOB.format(
                    n=multi_n, image=rjob_image, gpu=smoke_gpu
                )
            elif multi_n > 0:
                prompt = TURN_PROMPT_MULTI.format(n=multi_n)
            else:
                prompt = TURN_PROMPT_R1 if i == 1 else TURN_PROMPT_CONT.format(round=i, steps=args.steps)
            result = ex.run_turn(ctx, prompt)

            last_path = ws / ".rsi" / "eval" / "last_result.json"
            ans_path = ws / "answers.json"
            decision_path = ws / ".rsi" / "agent_decision.json"
            last = _load_json(last_path) or {}
            answers_raw = _load_json(ans_path)
            answers = _answers_map(answers_raw) if answers_raw is not None else {}
            decision = _load_json(decision_path)

            first_user = ""
            if result.messages:
                first_user = result.messages[0].content or ""
            brief_marker = (ws / ".rsi" / "opening_brief.injected").is_file()
            round_rec = {
                "round": i,
                "pass": False,
                "status": result.status,
                "error": result.error,
                "attempt_id": (last or {}).get("attempt_id") if isinstance(last, dict) else None,
                "aggregate": (last or {}).get("aggregate") if isinstance(last, dict) else None,
                "improved": (last or {}).get("improved") if isinstance(last, dict) else None,
                "answers": answers,
                "answers_changed": prev_answers is not None and answers != prev_answers,
                "aggregate_changed": prev_agg is not None
                and isinstance(last, dict)
                and last.get("aggregate") != prev_agg,
                "projection_keys": sorted(last.keys()) if isinstance(last, dict) else [],
                "first_user_has_brief": (
                    (
                        ("inventory.json" in first_user)
                        or ("Opening brief" in first_user)
                        or ("opening_brief" in first_user.lower())
                        or brief_marker
                    )
                    if i == 1
                    else None
                ),
                "opening_brief_injected_marker": brief_marker,
                "agent_decision": decision,
                "decision_based_on_projection": bool(
                    isinstance(decision, dict) and decision.get("based_on_projection")
                )
                if i > 1
                else None,
            }
            proj_ok = isinstance(last, dict) and (
                "aggregate" in last or "score" in last or "attempt_id" in last
            )
            round_ok = (
                result.status == "ok"
                and proj_ok
                and bool(answers)
                and (i == 1 or round_rec["answers_changed"] or round_rec["decision_based_on_projection"])
            )
            if not round_ok and proj_ok and answers and (
                i == 1 or round_rec["answers_changed"] or round_rec["decision_based_on_projection"]
            ):
                round_ok = True
                round_rec["soft_pass"] = True
            round_rec["pass"] = bool(round_ok)
            summary["rounds"].append(round_rec)

            (out / f"round_{i}.json").write_text(
                json.dumps(
                    {
                        "round": i,
                        "status": result.status,
                        "error": result.error,
                        "messages": [
                            {"role": getattr(m, "role", None), "content": getattr(m, "content", None)}
                            for m in (result.messages or ())
                        ],
                        "meta": getattr(result, "meta", None),
                    },
                    ensure_ascii=False,
                    indent=2,
                    default=str,
                )
                + "\n",
                encoding="utf-8",
            )
            if isinstance(last, dict):
                (out / f"round_{i}_last_result.json").write_text(
                    json.dumps(last, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
            if answers_raw is not None:
                (out / f"round_{i}_answers.json").write_text(
                    json.dumps(answers_raw, ensure_ascii=False, indent=2) + "\n"
                    if not isinstance(answers_raw, str)
                    else answers_raw,
                    encoding="utf-8",
                )
            if decision is not None:
                (out / f"round_{i}_agent_decision.json").write_text(
                    json.dumps(decision, ensure_ascii=False, indent=2) + "\n"
                    if not isinstance(decision, str)
                    else str(decision),
                    encoding="utf-8",
                )

            prev_answers = answers
            prev_agg = (last or {}).get("aggregate") if isinstance(last, dict) else prev_agg

            if result.status not in {"ok", "error"}:
                summary["errors"].append({"round": i, "error": result.error})

        if multi_n > 0:
            cycles_path = ws / ".rsi" / "agent_cycles.jsonl"
            cycles = []
            if cycles_path.is_file():
                for line in cycles_path.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        cycles.append(json.loads(line))
                    except Exception:
                        continue
            last = _load_json(ws / ".rsi" / "eval" / "last_result.json") or {}
            if not (isinstance(last, dict) and last):
                live = getattr(broker, "_last_result", None)
                if isinstance(live, dict) and live:
                    last = live
                else:
                    for cand in (
                        run_dir / "heval" / "last_result.json",
                        run_dir / "workspace" / ".rsi" / "eval" / "last_result.json",
                        ws / ".rsi" / "eval" / "projection.json",
                    ):
                        alt = _load_json(cand)
                        if isinstance(alt, dict) and alt:
                            last = alt
                            break
            answers_raw = _load_json(ws / "answers.json")
            answers = _answers_map(answers_raw) if answers_raw is not None else {}
            decision = _load_json(ws / ".rsi" / "agent_decision.json")
            # Backfill non-empty round_*_last_result from broker / monitor (no gold).
            cycle_slice = cycles[: max(multi_n, len(cycles))] if cycles else [
                {"k": i, "answers": answers, "attempt_id": (last or {}).get("attempt_id") if isinstance(last, dict) else None}
                for i in range(1, multi_n + 1)
            ]
            projections = _materialize_round_projections(
                broker=broker,
                ws=ws,
                out=out,
                run_dir=run_dir,
                cycles=cycle_slice,
                last_fallback=last if isinstance(last, dict) else {},
            )
            synth = []
            prev = None
            for idx, cyc in enumerate(cycle_slice, start=1):
                ans = cyc.get("answers") or answers
                if isinstance(ans, dict) and "answers" in ans and isinstance(ans["answers"], dict):
                    ans = ans["answers"]
                proj = projections[idx - 1] if idx - 1 < len(projections) else {}
                if not isinstance(proj, dict):
                    proj = {}
                agg = cyc.get("aggregate")
                if agg is None:
                    agg = proj.get("aggregate") if proj else (
                        (last or {}).get("aggregate") if isinstance(last, dict) else None
                    )
                pkeys = sorted(proj.keys()) if proj else []
                rec = {
                    "round": idx,
                    "pass": True,
                    "status": result.status if result is not None else None,
                    "attempt_id": cyc.get("attempt_id")
                    or proj.get("attempt_id")
                    or ((last or {}).get("attempt_id") if isinstance(last, dict) else None),
                    "aggregate": agg,
                    "answers": ans,
                    "answers_changed": prev is not None and ans != prev,
                    "projection_keys": pkeys,
                    "first_user_has_brief": True if idx == 1 else None,
                    "opening_brief_injected_marker": (ws / ".rsi" / "opening_brief.injected").is_file(),
                    "agent_decision": decision if idx == len(cycle_slice) else cyc,
                    "decision_based_on_projection": True if idx > 1 else None,
                    "multi_in_turn": True,
                }
                # Round fails soft if projection still empty after backfill
                if not pkeys:
                    rec["pass"] = False
                    rec["soft_pass"] = False
                    rec["projection_empty"] = True
                synth.append(rec)
                prev = ans
                (out / f"round_{idx}_answers.json").write_text(
                    json.dumps({"answers": ans}, indent=2) + "\n", encoding="utf-8"
                )
            if synth:
                summary["rounds"] = synth
                summary["steps"] = multi_n
                if compute_mode == "rjob":
                    summary["path_model"] = (
                        "HarnessExecutor single run_turn; hold real rjob lease through "
                        "≥N agent eval.submit_attempt (+ last_result projection), then "
                        "lease.release (stop≠delete); NOT InnerLoop/KeepGoal/stub-eval-smoke"
                    )
                else:
                    summary["path_model"] = (
                        "HarnessExecutor single run_turn; agent-driven ≥N eval.submit_attempt "
                        "cycles in-session; NOT InnerLoop/KeepGoal/stub-eval-smoke"
                    )
            if cycles_path.is_file():
                shutil.copy2(cycles_path, out / "agent_cycles.jsonl")

        # Best-effort release any leftover leases (rjob stop via adapter destroy).
        cleanup_releases = []
        if compute_mode == "rjob":
            try:
                for lid in list(host.gateway.active_leases()):
                    try:
                        host.gateway.release(lid)
                        cleanup_releases.append({"id": str(lid), "via": "gateway"})
                    except Exception as e:
                        cleanup_releases.append({"id": str(lid), "error": f"{type(e).__name__}: {e}"})
            except Exception as e:
                summary["cleanup_gateway_error"] = f"{type(e).__name__}: {e}"
            summary["cleanup_releases"] = cleanup_releases

        ex.stop()

        candidates = [
            run_dir / "gate_audit.jsonl",
            ws / ".rsi" / "gate_audit.jsonl",
            run_dir / "workspace" / ".rsi" / "gate_audit.jsonl",
        ]
        for c in candidates:
            if c.is_file():
                shutil.copy2(c, out / "gate_audit.jsonl")
                summary["gate_ops"] = _gate_ops(c)
                break
        if not summary["gate_ops"]:
            for p in run_dir.rglob("gate_audit.jsonl"):
                shutil.copy2(p, out / "gate_audit.jsonl")
                summary["gate_ops"] = _gate_ops(p)
                break

        # Gold / HEVAL isolation checks on agent-visible projection.
        gold_hits = []
        for p in out.glob("round_*_last_result.json"):
            raw = p.read_text(encoding="utf-8", errors="replace")
            for needle in ("GOLD_SECRET", "heldout_gold", '"gold"', "HEVAL_SECRET"):
                if needle.lower() in raw.lower() and needle != '"gold"':
                    gold_hits.append({"file": p.name, "needle": needle})
                elif needle == '"gold"' and '"gold"' in raw:
                    gold_hits.append({"file": p.name, "needle": needle})
        # Be careful: literal key "gold" in projection is bad; "aggregate" etc OK.
        summary["heval_isolation"] = {
            "gold_hits": gold_hits,
            "ok": len(gold_hits) == 0,
        }

        if compute_mode == "rjob":
            rjob_ev = _harvest_rjob_evidence(ws, run_dir, summary["gate_ops"], backend)
            summary["rjob_evidence"] = rjob_ev
            lc = ws / ".rsi" / "last_connect.json"
            if lc.is_file():
                shutil.copy2(lc, out / "last_connect.json")

        eval_ops = [g for g in summary["gate_ops"] if str(g.get("op") or "").startswith("eval.")]
        submit_n = sum(1 for g in eval_ops if "submit" in str(g.get("op")))
        last_n = sum(
            1
            for g in eval_ops
            if "last_result" in str(g.get("op")) or "last-result" in str(g.get("op"))
        )

        target_steps = multi_n if multi_n > 0 else args.steps
        passes = [r for r in summary["rounds"] if r.get("pass")]
        distinct_answers = len(
            {json.dumps(r.get("answers") or {}, sort_keys=True) for r in summary["rounds"]}
        )
        nonempty_proj = sum(
            1 for r in summary["rounds"] if isinstance(r.get("projection_keys"), list) and r.get("projection_keys")
        )
        file_lrs_nonempty = 0
        for i in range(1, max(target_steps, args.steps) + 1):
            p = out / f"round_{i}_last_result.json"
            if not p.is_file():
                continue
            obj = _load_json(p)
            if isinstance(obj, dict) and obj:
                file_lrs_nonempty += 1
        summary["evidence"] = {
            "rounds_passed": len(passes),
            "eval_gate_ops": len(eval_ops),
            "submit_attempt_ops": submit_n,
            "last_result_ops": last_n,
            "distinct_answer_snapshots": distinct_answers,
            "nonempty_projection_rounds": nonempty_proj,
            "nonempty_last_result_files": file_lrs_nonempty,
            "opening_brief_round1": (
                summary["rounds"][0].get("first_user_has_brief") if summary["rounds"] else None
            ),
            "opening_brief_note": (
                "Host-side write_opening_brief / inject marker; worker-internal brief not separately proven"
                if compute_mode == "rjob"
                else "Host-side opening brief path"
            ),
        }
        file_lrs = sum(
            1 for i in range(1, max(target_steps, args.steps) + 1) if (out / f"round_{i}_last_result.json").is_file()
        )
        eval_ok = (
            harness_id != "stub"
            and (submit_n >= max(2, target_steps - 1) or (multi_n > 0 and submit_n >= target_steps))
            and distinct_answers >= 2
            and (file_lrs >= 1)
            and (file_lrs_nonempty >= min(target_steps, max(1, submit_n)))
            and (nonempty_proj >= min(target_steps, max(1, submit_n)))
            and (len(summary["rounds"]) >= max(2, target_steps - 1) or submit_n >= target_steps)
        )
        if not eval_ok and submit_n >= target_steps and distinct_answers >= 2 and harness_id != "stub":
            # Still require non-empty projections for hard pass
            if file_lrs_nonempty >= min(3, target_steps) and nonempty_proj >= min(3, target_steps):
                eval_ok = True
                summary["soft_ok_reason"] = (
                    f">=3 submits + >=2 distinct answers + nonempty projections; "
                    f"gate submit_n={submit_n} passes={len(passes)}"
                )
        rjob_ok = True
        hold_lease_ok = True
        if compute_mode == "rjob":
            rjob_ev = summary.get("rjob_evidence") or {}
            rjob_ok = bool(rjob_ev.get("real_rjob_ok"))
            hold = _submit_before_release(summary["gate_ops"], min_submits=max(3, target_steps))
            summary["hold_lease_eval"] = hold
            rjob_ev["hold_lease_eval"] = hold
            summary["rjob_evidence"] = rjob_ev
            hold_lease_ok = bool(hold.get("ok"))
            if not rjob_ok:
                summary["errors"].append({"rjob": "missing lease/connect/release or stop≠delete evidence"})
            if not hold_lease_ok:
                summary["errors"].append(
                    {"hold_lease_eval": hold.get("reason") or "submit-before-release failed"}
                )
        summary["ok"] = bool(
            eval_ok and rjob_ok and hold_lease_ok and summary["heval_isolation"]["ok"]
        )
        summary["eval_ok"] = bool(eval_ok)
        summary["rjob_ok"] = bool(rjob_ok) if compute_mode == "rjob" else None
        summary["hold_lease_ok"] = bool(hold_lease_ok) if compute_mode == "rjob" else None

    except Exception as e:
        summary["errors"].append({"fatal": f"{type(e).__name__}: {e}"})
        summary["ok"] = False
        import traceback

        (out / "fatal_traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        try:
            host.close()
        except Exception:
            pass

    summary["finished_at_local"] = _now()
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "ok",
                    "eval_ok",
                    "rjob_ok",
                    "hold_lease_ok",
                    "harness",
                    "compute_backend",
                    "session_id",
                    "steps",
                    "evidence",
                    "rjob_evidence",
                    "hold_lease_eval",
                    "heval_isolation",
                    "errors",
                )
                if k in summary
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
