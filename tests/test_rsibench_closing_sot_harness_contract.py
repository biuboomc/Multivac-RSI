"""Contract: package-1 closing SoT requires harness trajectory (close_loop ≠ closing).

Also nails worker-resident harness, voided Host-answers session, and
AgentGate lease+--role train as the usable train path.

Pure verification-side tests — no GPU, no live HEVAL, no package-2–4 changes.
Does **not** claim package-1 is closed.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from rsiplat.closing_sot import (
    CLOSE_LOOP_SUMMARY_SCHEMA,
    VOIDED_HOST_ANSWERS_SESSIONS,
    assert_closing_sot_has_harness_trajectory,
    assess_closing_sot,
    close_loop_script_forbidden_as_closing_sot,
    detect_close_loop_artifacts,
    detect_host_answers_proxy,
    has_harness_trajectory,
    is_voided_host_answers_session,
    package_docs_closing_contract_phrases,
)

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "examples" / "task_packages" / "rsibench_gpqa_diamond"
LIVE_CLOSE_LOOP = ROOT / "artifacts" / "rsibench-gpqa-minicpm-close-loop"
LAUNCH = ROOT / "scripts" / "rsibench_gpqa_agent_cpu_launch.py"
CLOSE_LOOP_SCRIPT = ROOT / "scripts" / "rsibench_gpqa_minicpm_close_loop.py"
VOID_SESSION = "t2-fe-rjob-f6f8011b"


def _write_close_loop_only(tmp: Path) -> Path:
    """Minimal pathway-only close_loop artifact tree (no harness trajectory)."""
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "summary.json").write_text(
        json.dumps(
            {
                "schema": CLOSE_LOOP_SUMMARY_SCHEMA,
                "mode": "serve_heval",
                "before_agg": 0.5,
                "after_agg": 0.43,
                "NOTE": "pathway-only — NOT package-1 closing",
            }
        ),
        encoding="utf-8",
    )
    (tmp / "serve_heval_summary.json").write_text(
        json.dumps({"before_agg": 0.5, "after_agg": 0.43, "n": 100}),
        encoding="utf-8",
    )
    return tmp


def _write_harness_trajectory(tmp: Path) -> Path:
    """Minimal harness SoT markers: session attach + gate trail with last-result."""
    tmp.mkdir(parents=True, exist_ok=True)
    rsi = tmp / ".rsi"
    rsi.mkdir(parents=True, exist_ok=True)
    (rsi / "harness_attached").write_text("true\n", encoding="utf-8")
    (rsi / "harness_generation").write_text("gen-test\n", encoding="utf-8")
    (tmp / ".rsi-harness").write_text("stub\n", encoding="utf-8")
    (tmp / "harness").mkdir(exist_ok=True)
    (tmp / "harness" / "stub").mkdir(exist_ok=True)
    (tmp / "gate_audit.jsonl").write_text(
        json.dumps({"op": "eval.task_view", "ok": True})
        + "\n"
        + json.dumps({"op": "eval.last_result", "ok": True, "aggregate": 0.1})
        + "\n",
        encoding="utf-8",
    )
    return tmp


def test_close_loop_only_dir_is_not_closing(tmp_path: Path):
    art = _write_close_loop_only(tmp_path / "rsibench-gpqa-minicpm-close-loop")
    assert detect_close_loop_artifacts(art) is True
    assert has_harness_trajectory(art) is False
    assert assert_closing_sot_has_harness_trajectory(art) is False

    verdict = assess_closing_sot(art)
    assert verdict.closing_eligible is False
    assert verdict.ok is False
    assert verdict.has_close_loop_artifacts is True
    assert verdict.has_harness_trajectory is False
    assert "FAIL" in verdict.reason
    assert "pathway-only" in verdict.reason or "close_loop" in verdict.reason


def test_harness_trajectory_dir_passes_trajectory_gate(tmp_path: Path):
    art = _write_harness_trajectory(tmp_path / "harness-closing-sot")
    assert assert_closing_sot_has_harness_trajectory(art) is True
    verdict = assess_closing_sot(art)
    assert verdict.closing_eligible is True
    assert verdict.has_harness_trajectory is True
    assert "not a package-1 closing claim" in verdict.reason


def test_close_loop_plus_harness_still_needs_trajectory_present(tmp_path: Path):
    """Scores in summary do not close; harness markers still required."""
    art = _write_close_loop_only(tmp_path / "mixed")
    # Without harness → FAIL even with pretty scores.
    assert assess_closing_sot(art).closing_eligible is False
    _write_harness_trajectory(art)
    v = assess_closing_sot(art)
    assert v.has_close_loop_artifacts is True
    assert v.has_harness_trajectory is True
    assert v.closing_eligible is True  # trajectory gate only


def test_empty_dir_fails(tmp_path: Path):
    d = tmp_path / "empty"
    d.mkdir()
    v = assess_closing_sot(d)
    assert v.closing_eligible is False
    assert assert_closing_sot_has_harness_trajectory(d) is False


def test_missing_path_fails(tmp_path: Path):
    v = assess_closing_sot(tmp_path / "nope")
    assert v.closing_eligible is False


@pytest.mark.skipif(not LIVE_CLOSE_LOOP.is_dir(), reason="live close_loop artifact absent")
def test_live_close_loop_artifact_is_pathway_only_not_closing():
    """Real tip pathway dump must not pass as closing SoT."""
    assert detect_close_loop_artifacts(LIVE_CLOSE_LOOP) is True
    # May or may not have incidental files; closing requires harness markers.
    # Known tip layout is serve_heval + summary without harness session.
    if not has_harness_trajectory(LIVE_CLOSE_LOOP):
        v = assess_closing_sot(LIVE_CLOSE_LOOP)
        assert v.closing_eligible is False
        assert assert_closing_sot_has_harness_trajectory(LIVE_CLOSE_LOOP) is False


@pytest.mark.parametrize("doc_name", sorted(package_docs_closing_contract_phrases()))
def test_package_docs_nail_script_ne_closing(doc_name: str):
    path = PKG / doc_name
    assert path.is_file(), f"missing {path}"
    text = path.read_text(encoding="utf-8")
    for phrase in package_docs_closing_contract_phrases()[doc_name]:
        assert phrase in text, f"{doc_name} missing required phrase: {phrase!r}"


def test_docs_forbid_keepgoal_own_loop_as_closing_narrative():
    status = (PKG / "STATUS.md").read_text(encoding="utf-8")
    brief = (PKG / "opening_brief.md").read_text(encoding="utf-8")
    checklist = (PKG / "RSIBENCH_GPQA_REAL_RUN_CHECKLIST.md").read_text(encoding="utf-8")
    blob = status + "\n" + brief + "\n" + checklist
    assert "KeepGoal" in blob
    assert "own-loop" in blob
    # Explicit: script / close_loop ≠ 关单
    assert "不算包1关单" in status or "不算关单" in brief
    assert "pathway-only" in blob
    assert "harness" in blob.lower()


def test_pack1_agentgate_gpu_self_declare_surface():
    """Pack1: CPU-session main agent may lease train GPU<=1 via AgentGate; docs nail it."""
    from rsiplat.spec import Role
    from rsiplat.task_package import load_task_package

    pkg = load_task_package(PKG)
    ts = pkg.host.task_spec
    assert Role.TRAIN in ts.agent_requestable
    assert ts.roles[Role.TRAIN].max_gpu == 1
    assert ts.roles[Role.AGENT].max_gpu == 0
    assert ts.budget.max_gpu_per_lease == 1
    note = str(ts.extra.get("NOTE_agentgate_gpu") or "")
    assert "AgentGate" in note
    assert "forbidden" in note.lower() or "禁止" in note

    brief = (PKG / "opening_brief.md").read_text(encoding="utf-8")
    assert "AgentGate" in brief
    assert "lease request" in brief
    assert "禁止外环" in brief or "外环" in brief

    skill = (
        ROOT / "src" / "rsiplat" / "runner" / "skills_data" / "rsiplat-compute.md"
    ).read_text(encoding="utf-8")
    assert "rsiplat lease" in skill
    assert "AgentGate" in skill or "RSI_AGENT_GATE" in skill
    assert "proxy-submit" in skill or "outer" in skill.lower()


def test_close_loop_script_forbidden_as_closing_package_sot():
    assert CLOSE_LOOP_SCRIPT.is_file()
    assert close_loop_script_forbidden_as_closing_sot(CLOSE_LOOP_SCRIPT) is True
    assert close_loop_script_forbidden_as_closing_sot("foo_close_loop.py") is True
    assert close_loop_script_forbidden_as_closing_sot("harmless.py") is False
    v = assess_closing_sot(CLOSE_LOOP_SCRIPT)
    assert v.closing_eligible is False
    assert "close_loop" in v.reason


def test_voided_host_answers_session_contract():
    assert VOID_SESSION in VOIDED_HOST_ANSWERS_SESSIONS
    assert is_voided_host_answers_session(VOID_SESSION) is True
    assert is_voided_host_answers_session("other-session") is False

    for doc in ("STATUS.md", "opening_brief.md", "RSIBENCH_GPQA_REAL_RUN_CHECKLIST.md"):
        text = (PKG / doc).read_text(encoding="utf-8")
        assert VOID_SESSION in text
        assert "作废" in text


def test_host_answers_proxy_dir_not_closing(tmp_path: Path):
    art = tmp_path / "t2-fe-rjob-f6f8011b-host"
    art.mkdir()
    (art / "answers.json").write_text("{}", encoding="utf-8")
    (art / "PROGRESS_SUMMARY.json").write_text(
        json.dumps(
            {
                "session_id": VOID_SESSION,
                "NOT_package1_closed": True,
                "note": "Host answers proxy",
            }
        ),
        encoding="utf-8",
    )
    (art / "driver_free_explore_agentcpu.py").write_text("# host driver\n", encoding="utf-8")
    assert detect_host_answers_proxy(art) is True
    v = assess_closing_sot(art)
    assert v.closing_eligible is False
    assert "Host answers" in v.reason or "voided" in v.reason.lower()


def test_worker_resident_and_train_role_surface_in_spec_skill_cli():
    """lease+--role train must be agent-usable (not mere wording)."""
    from rsiplat.agent_cpu import agent_cpu_argv, resolve_agent_runner_image
    from rsiplat.spec import Role
    from rsiplat.task_package import load_task_package

    pkg = load_task_package(PKG)
    ts = pkg.host.task_spec
    assert Role.TRAIN in ts.agent_requestable
    assert "@sha256:" in str(ts.extra.get("agent_runner_image") or "")
    assert resolve_agent_runner_image(ts.extra["agent_runner_image"]) == ts.extra["agent_runner_image"]
    assert "run_agent_cpu_worker" in str(ts.extra.get("NOTE_agent_cpu_residence") or "")
    orch = str(ts.extra.get("NOTE_train_orchestration") or "")
    assert "lease" in orch and "train" in orch
    assert "tools_missing" in orch

    skill = (
        ROOT / "src" / "rsiplat" / "runner" / "skills_data" / "rsiplat-compute.md"
    ).read_text(encoding="utf-8")
    assert "--role <allowed-role>" in skill
    assert "connect" in skill
    assert "MiniCPM" not in skill and "Pack-1" not in skill

    cli = (ROOT / "src" / "rsiplat" / "agent_cli.py").read_text(encoding="utf-8")
    assert "AgentGate GPU self-declare" in cli

    argv = agent_cpu_argv(prompt="x", harness="stub")
    assert "rsiplat.runner.main" in argv

    # CLI --help surface for lease request --role
    proc = subprocess.run(
        [sys.executable, "-m", "rsiplat.agent_cli", "lease", "request", "--help"],
        cwd=str(ROOT),
        env={**dict(**{k: v for k, v in __import__("os").environ.items()}), "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        check=False,
    )
    help_text = (proc.stdout or "") + (proc.stderr or "")
    assert proc.returncode == 0
    assert "AgentGate GPU self-declare" in help_text
    assert "train" in help_text


def test_launch_check_asserts_train_role_and_refuses_host_answers():
    assert LAUNCH.is_file()
    env = {**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")}
    ok = subprocess.run(
        [sys.executable, str(LAUNCH), "--check"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0, ok.stderr
    payload = json.loads(ok.stdout.strip().splitlines()[-1])
    assert payload["ok"] is True
    assert payload["worker_resident"] is True
    assert payload["train_role_available"] is True
    assert payload["void_session"] == VOID_SESSION
    assert payload["launch"] == "run_agent_cpu_worker"
    assert payload["close_loop_as_closing"] is False
    assert payload["host_answers_as_closing"] is False

    bad = subprocess.run(
        [sys.executable, str(LAUNCH), "--mode", "answers", "--check"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode != 0
    assert "refusing" in (bad.stderr + bad.stdout).lower() or "FAIL" in bad.stderr

    bad2 = subprocess.run(
        [sys.executable, str(LAUNCH), "--mode", "harness_executor", "--check"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad2.returncode != 0




def test_collect_worker_env_and_redact_no_secret_leak():
    """Unit: collect_worker_env + redact_env_for_plan never expose key material."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "rsibench_gpqa_agent_cpu_launch", LAUNCH
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    secret = "super-secret-do-not-leak"
    env = mod.collect_worker_env(
        {
            "RSI_CODEX_MODEL": "test-model-id",
            "RSI_LLM_API_KEY": secret,
            "OPENAI_BASE_URL": "https://example.invalid/v1",
        }
    )
    assert env["RSI_CODEX_MODEL"] == "test-model-id"
    assert env["RSI_LLM_API_KEY"] == secret
    assert env["OPENAI_API_KEY"] == secret  # engines.py Codex path
    assert env["RSI_CODEX_SANDBOX"] == "workspace-write"
    assert env["RSI_CODEX_NETWORK_ACCESS"] == "1"

    public = mod.redact_env_for_plan(env)
    blob = json.dumps(public)
    assert secret not in blob
    assert public["model_id"] == "test-model-id"
    assert public["api_key_set"] is True
    assert public["base_url_set"] is True
    # Empty Host HTTP(S)_PROXY → nail mihomo 167 defaults.
    assert env["HTTP_PROXY"] == "http://198.51.100.11:17890"
    assert env["HTTPS_PROXY"] == "http://198.51.100.11:17890"
    assert env["ALL_PROXY"] == "socks5h://198.51.100.11:17891"
    assert public["proxy_http_host"] == "198.51.100.11"
    assert public["proxy_all_host"] == "198.51.100.11"
    assert public["rsi_disable_proxy_set"] is False
    assert "RSI_DISABLE_PROXY" not in env
    # Pack1 tip: unset Host → nail turn timeout 0 + compute hint 0.
    assert env["RSI_TURN_TIMEOUT_S"] == "0"
    assert env["RSI_CODEX_COMPUTE_HINT"] == "0"
    assert public["rsi_turn_timeout_s"] == "0"
    assert public["rsi_codex_compute_hint"] == "0"


def test_collect_worker_env_host_http_proxy_wins():
    """Host HTTP_PROXY wins; do not overwrite with 167 defaults."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "rsibench_gpqa_agent_cpu_launch", LAUNCH
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    env = mod.collect_worker_env(
        {
            "RSI_CODEX_MODEL": "m",
            "RSI_LLM_API_KEY": "k",
            "HTTP_PROXY": "http://10.9.9.9:1111",
            "HTTPS_PROXY": "http://10.9.9.9:1111",
        }
    )
    assert env["HTTP_PROXY"] == "http://10.9.9.9:1111"
    assert env["HTTPS_PROXY"] == "http://10.9.9.9:1111"
    # ALL_PROXY not on Host and HTTP family present → do not force-fill defaults.
    assert "ALL_PROXY" not in env
    public = mod.redact_env_for_plan(env)
    assert public["proxy_http_host"] == "10.9.9.9"
    assert public["rsi_disable_proxy_set"] is False


def test_collect_worker_env_replaces_cluster_pip_proxy_with_mihomo():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "rsibench_gpqa_agent_cpu_launch", LAUNCH
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    env = mod.collect_worker_env(
        {
            "HTTP_PROXY": "http://httpproxy-headless.kubebrain.svc.example:3128",
            "HTTPS_PROXY": "http://httpproxy-headless.kubebrain.svc.example:3128",
            "http_proxy": "http://httpproxy-headless.kubebrain.svc.example:3128",
            "https_proxy": "http://httpproxy-headless.kubebrain.svc.example:3128",
        }
    )
    assert env["HTTP_PROXY"] == "http://198.51.100.11:17890"
    assert env["https_proxy"] == "http://198.51.100.11:17890"
    assert env["ALL_PROXY"] == "socks5h://198.51.100.11:17891"


def test_collect_worker_env_rejects_rsi_disable_proxy():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "rsibench_gpqa_agent_cpu_launch", LAUNCH
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    with pytest.raises(mod.ProxyPolicyError):
        mod.collect_worker_env({"RSI_DISABLE_PROXY": "1"})
    with pytest.raises(mod.ProxyPolicyError):
        mod.assert_proxy_policy({"RSI_DISABLE_PROXY": "true"})


def _load_launch_mod():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "rsibench_gpqa_agent_cpu_launch", LAUNCH
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_collect_worker_env_nails_timeout_and_compute_hint_defaults():
    """No Host RSI_TURN_TIMEOUT_S / RSI_CODEX_COMPUTE_HINT → nail 0 / 0."""
    mod = _load_launch_mod()
    env = mod.collect_worker_env(
        {
            "RSI_CODEX_MODEL": "m",
            "RSI_LLM_API_KEY": "k",
        }
    )
    assert env["RSI_TURN_TIMEOUT_S"] == "0"
    assert env["RSI_CODEX_COMPUTE_HINT"] == "0"
    public = mod.redact_env_for_plan(env)
    assert public["rsi_turn_timeout_s"] == "0"
    assert public["rsi_codex_compute_hint"] == "0"


def test_collect_worker_env_passthrough_turn_timeout_and_compute_hint():
    """Host non-empty values pass through into worker env + redact public view."""
    mod = _load_launch_mod()
    env = mod.collect_worker_env(
        {
            "RSI_CODEX_MODEL": "m",
            "RSI_LLM_API_KEY": "k",
            "RSI_TURN_TIMEOUT_S": "7200",
            "RSI_CODEX_COMPUTE_HINT": "1",
        }
    )
    assert env["RSI_TURN_TIMEOUT_S"] == "7200"
    assert env["RSI_CODEX_COMPUTE_HINT"] == "1"
    public = mod.redact_env_for_plan(env)
    assert public["rsi_turn_timeout_s"] == "7200"
    assert public["rsi_codex_compute_hint"] == "1"

    # Blank / whitespace Host values still nail defaults.
    env2 = mod.collect_worker_env(
        {
            "RSI_CODEX_MODEL": "m",
            "RSI_LLM_API_KEY": "k",
            "RSI_TURN_TIMEOUT_S": "  ",
            "RSI_CODEX_COMPUTE_HINT": "",
        }
    )
    assert env2["RSI_TURN_TIMEOUT_S"] == "0"
    assert env2["RSI_CODEX_COMPUTE_HINT"] == "0"


def test_cli_glue_turn_timeout_zero_means_none(monkeypatch):
    """RSI_TURN_TIMEOUT_S=0 → CliHarnessGlue.turn_timeout_s() is None (no wall kill)."""
    from rsiplat.runner.cli_glue import CliHarnessGlue

    glue = CliHarnessGlue()
    monkeypatch.setenv("RSI_TURN_TIMEOUT_S", "0")
    assert glue.turn_timeout_s() is None
    monkeypatch.setenv("RSI_TURN_TIMEOUT_S", "7200")
    assert glue.turn_timeout_s() == 7200


def test_codex_augment_prompt_skips_env_probe_when_hint_zero(monkeypatch, tmp_path):
    """RSI_CODEX_COMPUTE_HINT=0 → _augment_prompt does not append env four-step."""
    from rsiplat.runner.engines import CodexHarness

    monkeypatch.setenv("RSI_AGENT_GATE", "1")
    monkeypatch.setenv("RSI_CODEX_COMPUTE_HINT", "0")
    h = CodexHarness()
    h.start(workdir=tmp_path, config={})
    out = h._augment_prompt("base prompt only")
    assert out == "base prompt only"
    assert "FIRST tool actions" not in out
    assert "rsiplat lease request" not in out

    monkeypatch.setenv("RSI_CODEX_COMPUTE_HINT", "1")
    out2 = h._augment_prompt("base prompt only")
    assert "FIRST tool actions" in out2
    assert "rsiplat lease request" in out2


def test_dry_run_launch_fails_when_rsi_disable_proxy():
    import os

    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "src"),
        "RSI_CODEX_MODEL": "test-model-id",
        "RSI_LLM_API_KEY": "k",
        "RSI_DISABLE_PROXY": "1",
    }
    proc = subprocess.run(
        [
            sys.executable,
            str(LAUNCH),
            "--dry-run-launch",
            "--gate-endpoint",
            "tcp://10.1.2.3:9400",
            "--advertise-host",
            "10.1.2.3",
            "--gate-token",
            "tok",
        ],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    out = (proc.stdout or "") + (proc.stderr or "")
    assert proc.returncode != 0, out
    assert "RSI_DISABLE_PROXY" in out or "forbid" in out.lower()


def test_dry_run_launch_plan_wires_run_agent_cpu_worker_without_secrets():
    """--dry-run-launch reaches call-site plan; secrets never printed."""
    import os

    secret = "super-secret-do-not-leak"
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "src"),
        "RSI_CODEX_MODEL": "test-model-id",
        "RSI_LLM_API_KEY": secret,
    }
    # Drop any inherited keys that could confuse assertions.
    env.pop("OPENAI_API_KEY", None)
    env.pop("RSI_DISABLE_PROXY", None)
    for _pk in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "http_proxy",
        "https_proxy",
        "ALL_PROXY",
        "all_proxy",
    ):
        env.pop(_pk, None)

    proc = subprocess.run(
        [
            sys.executable,
            str(LAUNCH),
            "--dry-run-launch",
            "--gate-endpoint",
            "tcp://10.1.2.3:9400",
            "--advertise-host",
            "10.1.2.3",
            "--gate-token",
            "tok",
        ],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    out = (proc.stdout or "") + (proc.stderr or "")
    assert proc.returncode == 0, out
    assert secret not in out
    plan = json.loads(proc.stdout)
    assert plan["fn"] == "run_agent_cpu_worker"
    assert "@sha256:" in plan["image"]
    assert "rsiplat-agent-runner" in plan["image"]
    from rsiplat.task_package import load_task_package

    pkg = load_task_package(ROOT / "examples/task_packages/rsibench_gpqa_diamond")
    assert plan["image"] == pkg.host.task_spec.extra["agent_runner_image"]
    assert plan["gate_endpoint"] == "tcp://10.1.2.3:9400"
    assert plan["advertise_host"] == "10.1.2.3"
    assert plan["gate_token_set"] is True
    assert plan["env_public"]["model_id"] == "test-model-id"
    assert plan["env_public"]["api_key_set"] is True
    assert plan["env_public"]["proxy_http_host"] == "198.51.100.11"
    assert plan["env_public"]["proxy_all_host"] == "198.51.100.11"
    assert plan["env_public"]["rsi_disable_proxy_set"] is False
    assert secret not in json.dumps(plan["env_public"])
    assert "rsiplat.runner.main" in plan["argv"]
    # Forbidden modes still refused even with dry-run.
    bad = subprocess.run(
        [sys.executable, str(LAUNCH), "--mode", "answers", "--dry-run-launch"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode != 0
    assert "refusing" in (bad.stderr + bad.stdout).lower() or "FAIL" in bad.stderr


def test_readme_and_task_spec_nail_worker_resident_weights():
    readme = (PKG / "README.md").read_text(encoding="utf-8")
    assert "agent_cpu" in readme or "root_v2" in readme
    assert "kind weights" in readme or "--kind weights" in readme
    assert VOID_SESSION in readme or "close_loop" in readme

    from rsiplat.task_package import load_task_package

    ts = load_task_package(PKG).host.task_spec
    assert "NOTE_agent_cpu_residence" in ts.extra
    assert "NOTE_train_orchestration" in ts.extra
    assert "weights" in str(ts.extra.get("NOTE_what_to_eval") or "").lower()
