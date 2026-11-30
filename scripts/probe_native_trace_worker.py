"""Real SDK/Compute lifecycle check with a scripted loopback driver, no research."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import time

from multivac_rsi.agent_cpu import container_gate_endpoint, run_agent_cpu_worker
from multivac_rsi.agent_driver import AgentDriverSpec
from multivac_rsi.agent_process import AgentProcessSpec, DRIVER_CREDENTIAL_ENV, configured_agent_env
from multivac_rsi_runtime_rjob.rjob_rlaunch import RjobRlaunchBackend
from multivac_rsi.compute.backend import BackendState
from multivac_rsi.host import Host
from multivac_rsi.runner.trace_evidence import AgentEvidenceSpec, validate_native_trace
from multivac_rsi.site_profile import backend_site_options, load_site
from multivac_rsi.spec import BudgetSpec, ComputeMode, FeedbackGranularity, TaskSpec, dev_open_role_table

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path)
parser.add_argument("--source-root", type=Path, required=True)
parser.add_argument("--image", required=True)
parser.add_argument("--site", type=Path, required=True, help="site profile supplying rjob deployment values")
parser.add_argument("--advertise-host", required=True)
args = parser.parse_args()
directory = args.directory.resolve()
directory.mkdir(parents=True, exist_ok=False)
task = TaskSpec(task_id="native-trace-diagnostic", run_id="diagnostic", goal="Infrastructure ping and native trace retention only",
    domain="infrastructure", feedback=FeedbackGranularity.AGGREGATE, compute_mode=ComputeMode.INTERACTIVE_WORKER,
    budget=BudgetSpec(wall_s=1200, gpu_s=0, llm_tokens=0, lease_count=1),
    roles=dev_open_role_table(train_gpu=0), isolation_label="dev-open")
site = load_site(args.site)
backend = RjobRlaunchBackend(**{**backend_site_options("rjob", site), "image": args.image}, rsi_host_root=site["runs_root"],
    automount_service_account_token=False, control_python="/usr/bin/python3",
    workspace_mode=0o777, ready_timeout_s=7200, job_prefix="native-trace-diag",
    transfer_temp_root="/mnt/shared-storage-user/account/rsi/platform-transfer-20261008")
host = Host.create(task, backend, directory / "run")
token = "scoped-diagnostic-token-placeholder"
host.start_agent_gate(Path(tempfile.gettempdir()) / ("rsi-native-" + str(time.time_ns()) + ".sock"),
    listen_tcp="tcp://0.0.0.0:0", token=token, unix_socket=False)
endpoint = container_gate_endpoint(host._agent_gate.tcp_endpoint, advertise_host=args.advertise_host)
port = 19871
compute = host.host_compute()
observed = {"real_research_acceptance": False, "external_model_calls": 0, "job_submissions": 1}
observed["authenticated_pings"] = 0
original_handle = host._agent_gate._handler.handle
def record_ping(request):
    reply = original_handle(request)
    if request.get("op") == "ping" and reply.get("ok") is True and reply.get("result", {}).get("pong") is True:
        observed["authenticated_pings"] += 1
    return reply
host._agent_gate._handler.handle = record_ping
active_lease = None

def prepare(client, lease):
    global active_lease
    active_lease = lease
    client.put(lease, args.source_root / "scripts/native_trace_scripted_driver.py", "/job/native_driver.py")
    start = (
        "import pathlib,subprocess,sys,time,json; "
        "root=pathlib.Path('/workspace'); (root/'clean-home').mkdir(exist_ok=True); "
        "p=subprocess.Popen([sys.executable,'/job/native_driver.py','--port','19871','--receipt','/job/driver_receipt.json'],"
        "stdout=subprocess.DEVNULL,stderr=open('/job/native_driver.log','w'),start_new_session=True); "
        "path=pathlib.Path('/job/driver_receipt.json'); "
        "[(time.sleep(.2)) for _ in range(50) if not path.exists()]; "
        "assert path.exists() and json.loads(path.read_text()).get('ready')"
    )
    result = client.exec(lease, ["python3", "-c", start], timeout_s=60)
    assert result.exit_code == 0, "scripted driver did not initialize"

try:
    environment = {"HOME": "/workspace/clean-home", "BASH_ENV": "/dev/null", "ENV": "/dev/null",
        "HTTP_PROXY": "", "HTTPS_PROXY": "", "http_proxy": "", "https_proxy": "", "ALL_PROXY": "", "all_proxy": "",
        "NO_PROXY": "localhost,127.0.0.1," + args.advertise_host, "no_proxy": "localhost,127.0.0.1," + args.advertise_host,
        "RSI_AGENT_TOOL_GATE_TRANSPORT": "unix_relay", "RSI_TURN_TIMEOUT_S": "0", "RSI_CODEX_COMPUTE_HINT": "0",
        "DSH_PERMISSION_MODE": "danger-full-access", "RSI_MAX_TOKENS": "8192"}
    spec = AgentEvidenceSpec(native_trace="required")
    os.environ["DIAGNOSTIC_DRIVER_KEY"] = "diagnostic-driver-credential-placeholder"
    process_spec = AgentProcessSpec(harness="dsh", evidence=spec, env=environment, timeout_s=600,
        driver=AgentDriverSpec(kind="local_serve", base_url=f"http://127.0.0.1:{port}/v1", model="diagnostic-driver",
                              api_key_env="DIAGNOSTIC_DRIVER_KEY", timeout_s=90))
    environment = configured_agent_env(process_spec)
    result = run_agent_cpu_worker(compute, prompt="Execute the infrastructure ping returned by the scripted test driver.",
        harness="dsh", timeout_s=600, session_id="native-evidence-diagnostic", env=environment,
        image=args.image, gate_endpoint=endpoint, gate_token=token, runtime_source_root=args.source_root,
        evidence_dir=directory / "evidence", require_live_env=True, on_ready=prepare,
        native_evidence=spec, artifacts_resolve=host.artifacts.resolve)
    observed["runner_exit_code"] = result.exit_code
    safe_stdout, safe_stderr = result.stdout, result.stderr
    for secret in (token, environment[DRIVER_CREDENTIAL_ENV]):
        safe_stdout = safe_stdout.replace(secret, "[REDACTED]")
        safe_stderr = safe_stderr.replace(secret, "[REDACTED]")
    (directory / "runner_stdout.log").write_text(safe_stdout)
    (directory / "runner_stderr.log").write_text(safe_stderr)
    # Context exit has already stopped the ephemeral worker. Verify retained
    # evidence without reconnecting to that worker or restarting its session.
    archive = directory / "evidence/native_trace/session_evidence.tar.gz"
    verified = validate_native_trace(archive, engine="dsh", session_id="native-evidence-diagnostic", max_bytes=spec.max_bytes,
        secrets=(token, environment[DRIVER_CREDENTIAL_ENV]))
    observed["retained_after_release"] = verified
    states = [backend._refresh(job).value for job in backend._jobs.values()]
    observed["physical_states"] = states
    observed["ok"] = result.exit_code == 0 and verified["native_records"] > 0 and observed["authenticated_pings"] == 1 and bool(states) and all(state in {"gone", "exited"} for state in states)
finally:
    host.close()
(directory / "probe_receipt.json").write_text(json.dumps(observed, indent=2) + "\n")
print(json.dumps(observed))
raise SystemExit(0 if observed.get("ok") else 1)
