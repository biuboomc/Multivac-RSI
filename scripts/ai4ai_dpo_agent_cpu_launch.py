#!/usr/bin/env python3
"""Launch the AI4AI DPO main Agent on a CPU worker with sealed Host scoring.

The Agent edits source and submits patches through AgentGate. A second Host
owns fixed inputs and replay leases; its Formal RSI mount is never attached
to the Agent. Supply model API credentials through process environment only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rsiplat.agent_cpu import run_agent_cpu_worker
from rsiplat.compute.backends.rjob_rlaunch import RjobRlaunchBackend
from rsiplat.eval_broker import EvalBroker
from rsiplat.host import Host
from rsiplat.score_backends.ai4ai_dpo import Ai4aiDpoSourceScorer, validate_receipt, validate_source_patch
from rsiplat.score_backends.ai4ai_dpo_lease import Ai4aiDpoLeaseRunner, create_formal_host
from rsiplat.task_package import load_task_package

PACKAGE = ROOT / "examples/task_packages/ai4ai_dpo_preference_alignment"
PROXY_DEFAULT = Path("/mnt/shared-storage-user/account/rsi/ai4ai-assets/ifeval_proxy/proxy.jsonl")
FINAL_DEFAULT = Path("/home/account/ai4ai-dpo-private/ifeval_final/ifeval_input_data.jsonl")
MODEL_SHA256 = "14fb8e7f0a18d53d1f239773758bf581cee7e456a4523a54622c3a245b64402c"
_HTTP_PROXY = "http://198.51.100.11:17890"


def prepare_agent_stage(run_dir: Path, upstream: Path, image: str) -> Path:
    """Stage public instructions and pristine editable source, never eval assets."""
    stage = run_dir / "agent_stage"
    (stage / ".rsi").mkdir(parents=True, exist_ok=True)
    (stage / "source").mkdir(exist_ok=True)
    solution = upstream / "tasks/dpo_preference_alignment/solution"
    for name in ("run.sh", "train.py", "runtime_guard.py"):
        shutil.copy2(solution / name, stage / "source" / name)
    (stage / ".rsi/inventory.json").write_text(json.dumps({
        "task": "AI4AI DPO preference alignment, adapted MiniCPM5-2B",
        "train_image": image,
        "public_assets": "/workspace/mount_space/assets",
        "shared_source": "/workspace/mount_space/source",
        "patch_dir": "/workspace/mount_space/patches",
        "submission": "rsiplat eval submit-attempt --kind code --path patches/candidate.patch --timeout 21600",
        "feedback": "rsiplat eval last-result",
        "max_proxy_attempts": 3,
        "iteration_stop": {"mode": "attempts", "min_attempts": 2, "max_attempts": 3},
        "submission_kind": "code",
        "require_final_selection": True,
        "revision_instructions": "Revise the DPO training source using the previous public proxy aggregate. Create a new source patch, submit it through AgentGate and read feedback. Each Host replay restarts from the fixed policy; do not chain exploratory weights into Formal.",
    }, indent=2) + "\n", encoding="utf-8")
    (stage / "AGENTS.md").write_text(
        "You are the DPO research Agent. Read .rsi/inventory.json and the task view. "
        "The source under source/ is the pristine baseline. Edit a copy, create a UTF-8 "
        "Git source patch, place it under /workspace/mount_space/patches, and submit it "
        "through AgentGate using the inventory submission command and its timeout. "
        "When generating patches containing shell variables, use a Python script "
        "or a quoted heredoc (python3 - <<'PY') so bash does not expand dollar signs "
        "inside the patch. Avoid Python -c inside shell double quotes for source text. "
        "Host training and scoring are synchronous; wait for the result instead of "
        "resubmitting an in-flight patch. Read aggregate feedback and revise the patch; you have up "
        "to three proxy submissions. You may request a one-GPU TRAIN lease for public "
        "experiments using the listed train image and /workspace/mount_space assets. "
        "Only source crosses into fresh Formal replay. Call eval request-final when "
        "you select the final patch. Never try to read Formal IFEval or Host assets.\n",
        encoding="utf-8",
    )
    return stage


def worker_env(image: str) -> dict[str, str]:
    model = (os.environ.get("RSI_CODEX_MODEL") or "").strip()
    base = (os.environ.get("RSI_CODEX_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or "").strip()
    key = (os.environ.get("RSI_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or "").strip()
    if not model or not base or not key:
        raise ValueError("RSI_CODEX_MODEL, RSI_CODEX_BASE_URL, and RSI_LLM_API_KEY are required")
    result = {
        "RSI_CODEX_MODEL": model, "OPENAI_MODEL": model,
        "RSI_CODEX_BASE_URL": base, "OPENAI_BASE_URL": base,
        "RSI_LLM_API_KEY": key, "OPENAI_API_KEY": key,
        "RSI_TRAIN_IMAGE": image,
        "RSI_TURN_TIMEOUT_S": "0", "RSI_CODEX_COMPUTE_HINT": "0",
        "RSI_CODEX_RESUME": "1", "RSI_CODEX_SANDBOX": "workspace-write",
        "RSI_CODEX_NETWORK_ACCESS": "1",
    }
    result.update({name: _HTTP_PROXY for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")})
    return result


def seed_agent_mount(agent_host: Host, upstream: Path, formal_assets: Path,
                     proxy_file: Path, run_dir: Path, formal_runner: Ai4aiDpoLeaseRunner,
                     package: object) -> EvalBroker:
    backend = agent_host.backend
    name = getattr(backend, "_platform_rsi_name", None)
    root = getattr(backend, "_rsi_host_root", None)
    if not name or root is None:
        raise RuntimeError("Agent worker has no platform RSI mount")
    mount = Path(root) / name
    if mount.resolve() == formal_assets.parent.resolve():
        raise RuntimeError("Agent and Formal RSI mounts must be different")
    assets = mount / "assets"
    assets.mkdir(exist_ok=True)
    for item in ("policy_start", "ultrafeedback"):
        shutil.copytree(formal_assets / item, assets / item)
    proxy_target = assets / "ifeval_proxy"
    proxy_target.mkdir()
    shutil.copy2(proxy_file, proxy_target / "proxy.jsonl")
    source_target = mount / "source"
    source_target.mkdir(mode=0o777)
    solution = upstream / "tasks/dpo_preference_alignment/solution"
    for item in ("run.sh", "train.py", "runtime_guard.py"):
        dst = source_target / item
        shutil.copy2(solution / item, dst)
        dst.chmod(0o666)
    for name in ("patches", "outputs"):
        dest = mount / name
        dest.mkdir(mode=0o777, exist_ok=True)
        dest.chmod(0o777)
    scorer = Ai4aiDpoSourceScorer(formal_runner, run_dir=formal_runner.host.run_dir)
    broker = EvalBroker.open_from_package(
        package, workroot=mount, run_dir=run_dir / "heval", code_scorer=scorer
    )
    agent_host.bind_eval_session(broker=broker)
    (run_dir / "agent_rsi_mount.json").write_text(json.dumps({"rsi_name": backend._platform_rsi_name}) + "\n")
    return broker


def restore_prior_attempts(prior: Path, broker: EvalBroker, runner: Ai4aiDpoLeaseRunner,
                           run_dir: Path) -> None:
    """Validate prior Host receipts and expose only public feedback to the Agent."""
    results = [path for path in (prior / "heval/attempts").glob("*/result.json")
               if json.loads(path.read_text()).get("status") == "completed"]
    results.sort(key=lambda path: json.loads((path.parent / "trajectory.json").read_text()).get("created_at", 0))
    restored = []
    public = []
    for result_path in results:
        result = json.loads(result_path.read_text())
        if result.get("status") != "completed":
            continue
        attempt = result["attempt_id"]
        if attempt != result_path.parent.name:
            raise ValueError("prior attempt identity mismatch")
        patches = list((prior / "heval/source_submissions" / attempt).glob("*.patch"))
        if len(patches) != 1:
            raise ValueError("prior attempt needs one immutable source patch")
        patch = patches[0]
        digest = validate_source_patch(patch)
        receipt_path = prior / "formal_host/ai4ai_dpo" / digest / "proxy/receipt.json"
        receipt = json.loads(receipt_path.read_text())
        score = validate_receipt(receipt, expected_metric=broker.profile.primary_metric, expected_rows=128)
        if not math.isclose(score, result["scores"]["aggregate"], abs_tol=1e-12):
            raise ValueError("prior receipt and observation disagree")
        broker.restore_completed_code_attempt(attempt, patch, {"ifeval": {"_aggregate": score}},
                                             provenance=str(result_path))
        destination = runner.host.run_dir / "ai4ai_dpo" / digest / "proxy/receipt.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(receipt, indent=2) + "\n")
        shared = broker.workroot / "prior_candidates"
        shared.mkdir(exist_ok=True)
        target = shared / f"{attempt}.patch"
        shutil.copy2(patch, target)
        public.append({"attempt_id": attempt, "patch": f"prior_candidates/{target.name}",
                       "source_sha256": digest, "proxy_aggregate": score})
        restored.append(attempt)
    if not restored:
        raise ValueError("resume source has no validated completed proxy attempt")
    (broker.workroot / "recovery.json").write_text(json.dumps({
        "prior_attempts": public,
        "instruction": "Read eval last-result, then revise the next source method. Do not resubmit or retrain an already completed candidate.",
    }, indent=2) + "\n")
    (run_dir / "recovery.json").write_text(json.dumps({
        "source_run": str(prior.resolve()), "restored_attempt_ids": restored,
    }, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--resume-from", type=Path, help="prior run with validated completed proxy receipts")
    parser.add_argument("--formal-rsi-name")
    parser.add_argument("--upstream", type=Path, default=Path("/home/account/AI4AI-Bench"))
    parser.add_argument("--proxy-file", type=Path, default=PROXY_DEFAULT)
    parser.add_argument("--final-file", type=Path, default=FINAL_DEFAULT)
    parser.add_argument("--image")
    parser.add_argument("--gate-endpoint")
    parser.add_argument("--advertise-host")
    parser.add_argument("--timeout", type=int, default=None,
                        help="main-Agent lease wall seconds; defaults to task budget.wall_s")
    parser.add_argument("--harness", choices=("codex", "stub"), default="codex")
    parser.add_argument("--skip-formal", action="store_true", help="infrastructure pilot only")
    args = parser.parse_args()
    package = load_task_package(PACKAGE)
    if args.check:
        print(json.dumps({"package": package.agent.package_id,
                          "proxy_metric": package.primary_profile.primary_metric,
                          "formal_metric": package.host.eval_profiles[1].primary_metric}, sort_keys=True))
        return
    if not args.run_dir or not args.formal_rsi_name or not args.gate_endpoint or not args.advertise_host:
        parser.error("real launch needs --run-dir, --formal-rsi-name, --gate-endpoint and --advertise-host")
    image = args.image or str(package.task_spec.extra["train_image"])
    token = (os.environ.get("RSI_AGENT_GATE_TOKEN") or "").strip()
    if not token:
        parser.error("set RSI_AGENT_GATE_TOKEN in the Host environment")
    env = worker_env(image)
    os.environ["RSI_AGENT_GATE_LISTEN"] = args.gate_endpoint
    os.environ["RSI_AGENT_GATE_TOKEN"] = token
    agent_backend = RjobRlaunchBackend(ready_timeout_s=7200, job_prefix="ai4ai-agent")
    agent_host = Host.create(package.task_spec, agent_backend, args.run_dir / "agent_host")
    formal_host, formal_assets = create_formal_host(
        package, args.run_dir / "formal_host", rsi_name=args.formal_rsi_name,
        proxy_attempts=int(package.task_spec.extra["iteration_stop"]["max_attempts"]),
    )
    runner = Ai4aiDpoLeaseRunner(
        formal_host, upstream=args.upstream, asset_dir=formal_assets,
        proxy_file=args.proxy_file, final_file=args.final_file, image=image,
        expected_model_sha256=MODEL_SHA256,
    )
    stage = prepare_agent_stage(args.run_dir, args.upstream, image)
    if args.resume_from:
        with (stage / "AGENTS.md").open("a", encoding="utf-8") as instructions:
            instructions.write("This continues an interrupted task. Read /workspace/mount_space/recovery.json and eval last-result before revising. Prior completed candidates already count against the iteration budget; never repeat their training.\n")
    agent_host.start_agent_gate()
    holder: dict[str, EvalBroker] = {}

    def on_ready(_compute, _lease) -> None:
        holder["broker"] = seed_agent_mount(
            agent_host, args.upstream, formal_assets, args.proxy_file,
            args.run_dir, runner, package,
        )
        if args.resume_from:
            restore_prior_attempts(args.resume_from, holder["broker"], runner, args.run_dir)

    try:
        result = run_agent_cpu_worker(
            agent_host.host_compute(),
            prompt=package.agent.opening_brief,
            timeout_s=args.timeout if args.timeout is not None else int(package.task_spec.budget.wall_s),
            harness=args.harness,
            image=str(package.task_spec.extra["agent_runner_image"]),
            env=env, gate_endpoint=args.gate_endpoint,
            gate_token=token, advertise_host=args.advertise_host,
            stage_dir=stage, evidence_dir=args.run_dir / "agent_evidence",
            on_ready=on_ready,
        )
        (args.run_dir / "agent_exit.json").write_text(json.dumps({
            "exit_code": result.exit_code, "timed_out": result.timed_out,
        }, indent=2) + "\n")
        broker = holder.get("broker")
        if broker is not None and broker.heval.session.selection is not None and not args.skip_formal:
            patch = broker.selected_payload_path()
            score = Ai4aiDpoSourceScorer(runner, run_dir=formal_host.run_dir)(
                patch, package.host.eval_profiles[1]
            )["ifeval"]["_aggregate"]
            print(json.dumps({"formal_score": score, "status": "adapted_local_replay"}))
        else:
            print(json.dumps({"agent_exit_code": result.exit_code,
                              "selected": bool(broker and broker.heval.session.selection),
                              "formal_run": False}))
    finally:
        agent_host.close()
        formal_host.close()


if __name__ == "__main__":
    main()
