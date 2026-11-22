"""Host-only GPQA scoring of a submitted Agent harness.

The candidate is a harness directory (``AGENTS.md`` plus ``skills/*.md``). A
Host-owned evaluation lease from the Agent runner image runs one real DSH
session per question with that harness, driven by the generation's Driver:
the run's managed Driver service or an external endpoint, either way behind
a metered Host proxy opened for the evaluation, so the sessions' tokens count
toward the run budget. Gold answers stay on the Host; the Agent
receives EvalBroker's projection.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import tempfile
import time
import uuid

from multivac_rsi.eval_contract import EvalProfile
from multivac_rsi.evaluation_backend import EvaluationCapabilities, ThreadedEvaluationBackend
from multivac_rsi_evals_rsibench.rsibench_gpqa_evaluation import SESSION_STATUS, GpqaEvaluationAdapter
from multivac_rsi_evals_rsibench.rsibench_gpqa_weights import extract_letter

ADAPTER = "rsibench_gpqa_harness"
CANDIDATE_KIND = "agent_harness"
PROMPT_SUFFIX = "\n\nChoose A, B, C, or D. End your response with a separate line FINAL: X."
#: Written beside the evaluation receipt: per-session token totals, which the
#: adapter records in the receipt's metadata.
SESSION_TOKENS = "session_tokens.json"
_SOURCES = ("multivac_rsi_evals_rsibench/rsibench_gpqa_harness.py", "multivac_rsi_evals_harness_support/dsh_harness_worker.py",
            "multivac_rsi_evals_rsibench/rsibench_gpqa_evaluation.py", "multivac_rsi/self_iteration.py",
            "multivac_rsi/runner/engines.py")
#: The packages the session worker imports beside multivac_rsi, staged and pinned with it.
WORKER_PACKAGES = ("multivac_rsi_evals_harness_support",)


def harness_fingerprint(profile: EvalProfile, image: str, protocol: dict) -> str:
    from multivac_rsi.plugin_trees import package_file
    manifest = {"sources": {name: hashlib.sha256(package_file(name).read_bytes()).hexdigest() for name in _SOURCES},
                "items": [asdict(item) for item in profile.items], "image": image, "protocol": protocol,
                "prompt_suffix": PROMPT_SUFFIX}
    return "rsibench-gpqa-harness@sha256:" + hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


class GpqaHarnessScorer:
    """Callable for the GPQA adapter: candidate harness -> answer letters."""

    def __init__(self, host, *, image, runtime_source_root, service, protocol, forbidden_agent_root=None,
                 session_trace_max_bytes=None):
        from multivac_rsi_evals_harness_support.harness_session_evidence import (DEFAULT_SESSION_TRACE_MAX_BYTES,
                                                                     parse_trace_cap)
        self.host, self.image, self.service = host, image, service
        # Not part of the protocol, so not of the fingerprint: it changes what
        # is kept, not what is measured.
        self.session_trace_max_bytes = parse_trace_cap(
            DEFAULT_SESSION_TRACE_MAX_BYTES if session_trace_max_bytes is None else session_trace_max_bytes)
        self.runtime_source_root = Path(runtime_source_root)
        self.protocol = dict(protocol)
        self.forbidden_agent_root = Path(forbidden_agent_root).resolve() if forbidden_agent_root else None
        self.baseline_reference: Path | None = None
        self.runtime_fingerprint_options = self.protocol

    def _endpoint(self):
        from multivac_rsi.compute.lease import LeaseState
        binding = getattr(self.host, "_driver_service_bindings", {}).get(self.service)
        if binding is None:
            raise ValueError("harness evaluation requires the bound managed Driver service")
        live = self.host.gateway._live.get(binding.lease_id)
        if live is None or live.rec.state not in {LeaseState.READY, LeaseState.RUNNING}:
            raise RuntimeError("managed Driver service is not running")
        return binding.base_url, binding.model

    def _managed_transport(self):
        """The run's managed Driver as the Agent reaches it: bound spec and metered transport."""
        self._endpoint()
        managed = getattr(self.host, "_managed_driver_spec", None)
        transport = dict(getattr(managed, "driver_transport", None) or {})
        if managed is None or transport.get("service_binding") != self.service:
            raise ValueError("harness evaluation on the managed Driver needs the run's metered Driver transport; "
                             "evaluated sessions are never sent to the service unmetered")
        if not transport.get("advertise_host"):
            raise ValueError("the managed Driver transport has no advertise_host for evaluation workers")
        return managed.driver, transport

    @contextmanager
    def _session_driver(self):
        """Yield (worker driver config, extra environment, credential).

        Both modes put a Host-side metered proxy in front of the model, so every
        evaluated session's tokens are charged to the run budget: the managed
        service through the run's own bound transport (the one the Agent's
        traffic uses), an external Driver through its configured transport.
        """
        from multivac_rsi.agent_driver import AgentDriverSpec
        from multivac_rsi.agent_process import DRIVER_CREDENTIAL_ENV
        from multivac_rsi.driver_proxy import DriverStreamProxy, failure_event
        from multivac_rsi.driver_transport import SCOPE_ENV, configured_model_client
        protocol = self.protocol
        if "driver" not in protocol:
            spec, transport = self._managed_transport()
        else:
            spec, transport = AgentDriverSpec(**protocol["driver"]), protocol["driver_transport"]
        journal = self.host.trajectory_journal()
        with configured_model_client(self.host, spec, transport, purpose="harness_evaluation") as client:
            proxy = DriverStreamProxy(client, host=transport.get("listen_host", "0.0.0.0"), port=transport.get("port", 0),
                                      on_failure=lambda **fields: journal.append(
                                          failure_event(fields), purpose="harness_evaluation", **fields))
            proxy.start()
            try:
                host = transport["advertise_host"]
                host = "[" + host + "]" if ":" in host else host
                yield ({"kind": "openai_compatible", "base_url": f"http://{host}:{proxy.server.server_port}/v1",
                        "model": spec.model, "api_key_env": DRIVER_CREDENTIAL_ENV, "timeout_s": spec.timeout_s,
                        "api_protocol": spec.api_protocol, "output_limit_parameter": spec.output_limit_parameter},
                       {SCOPE_ENV: proxy.scope_id}, proxy.api_key)
            finally:
                proxy.close()

    def __call__(self, path: Path, profile: EvalProfile, *, baseline: bool = False, provenance=None,
                 run_dir: Path | None = None) -> dict[str, str]:
        from multivac_rsi.self_iteration import validate_harness
        candidate = Path(path).resolve()
        if baseline and (self.baseline_reference is None or candidate != self.baseline_reference.resolve()):
            raise ValueError("baseline must be the Host-bound reference harness")
        if not baseline and self.forbidden_agent_root is not None and candidate.is_relative_to(self.forbidden_agent_root):
            raise ValueError("score the Host-frozen candidate, never the live Agent tree")
        validate_harness(candidate)
        with self._session_driver() as (driver, driver_environment, credential):
            return self._evaluate(candidate, profile, baseline, driver, driver_environment, credential, run_dir)

    def _evaluate(self, candidate, profile, baseline, driver, driver_environment, credential, run_dir=None):
        from multivac_rsi.agent_cpu import stage_platform_runtime
        from multivac_rsi.compute.lease import LeaseSpec, Role
        from multivac_rsi.compute.readiness import wait_compute_ready
        base_url, model = driver["base_url"], driver["model"]
        evaluation = "gpqa-harness-" + uuid.uuid4().hex[:10]
        evidence = self.host.run_dir / "heval" / evaluation
        evidence.mkdir(parents=True)
        protocol = self.protocol
        compute = self.host.host_compute()
        lease = compute.request(LeaseSpec(Role.ENV, self.image, int(protocol["execution_timeout_s"]), gpu=0,
                                          cpu=protocol["cpu"], mem_gb=protocol["mem_gb"], label="harness-evaluation"))
        try:
            wait_compute_ready(compute, lease, protocol["queue_timeout_s"])
            runtime = stage_platform_runtime(compute, lease, self.runtime_source_root, WORKER_PACKAGES)
            compute.put(lease, candidate, "/job/harness")
            config = {"harness": "/job/harness", "questions": "/job/questions.json", "output": "/job/out/answers.jsonl",
                      "workroot": "/job/sessions", "concurrency": protocol["concurrency"],
                      "session_timeout_s": protocol["session_timeout_s"], "driver": driver}
            with tempfile.TemporaryDirectory(prefix="rsi-harness-eval-") as temporary:
                # Questions only: answers never leave the Host.
                questions = Path(temporary) / "questions.json"
                questions.write_text(json.dumps([{"id": item.id, "prompt": item.question + PROMPT_SUFFIX}
                                                 for item in profile.items]), encoding="utf-8")
                if credential is not None:
                    # A file, not argv: the worker exports it to its sessions.
                    config["credential_file"] = "/job/driver_credential"
                    secret = Path(temporary) / "driver_credential"
                    secret.touch(mode=0o600)
                    secret.write_text(credential, encoding="utf-8")
                    compute.put(lease, secret, "/job/driver_credential")
                settings = Path(temporary) / "config.json"
                settings.write_text(json.dumps(config), encoding="utf-8")
                compute.put(lease, questions, "/job/questions.json")
                compute.put(lease, settings, "/job/config.json")
            environment = {**protocol["environment"], **driver_environment, "PYTHONPATH": runtime["PYTHONPATH"],
                           "NO_PROXY": "localhost,127.0.0.1," + base_url.split("//", 1)[1].split(":", 1)[0].split("/", 1)[0]}
            environment["no_proxy"] = environment["NO_PROXY"]
            started = time.monotonic()
            result = compute.connect_exec(lease, ["env", *[f"{k}={v}" for k, v in sorted(environment.items())],
                protocol["python"], "-m", "multivac_rsi_evals_harness_support.dsh_harness_worker", "/job/config.json"],
                timeout_s=int(protocol["execution_timeout_s"]))
            (evidence / "worker.json").write_text(json.dumps({"exit_code": result.exit_code,
                "timed_out": result.timed_out, "stdout_tail": result.stdout[-4000:], "stderr_tail": result.stderr[-8000:],
                "elapsed_s": round(time.monotonic() - started, 3), "lease_id": str(lease)}, indent=2) + "\n",
                encoding="utf-8")
            if result.exit_code != 0 or result.timed_out:
                raise RuntimeError("harness evaluation worker failed; see Host worker.json")
            artifact = compute.get(lease, "/job/out/answers.jsonl")
            rows = [json.loads(line) for line in self.host.artifacts.resolve(artifact).read_text(encoding="utf-8").splitlines() if line]
            # Before the release: the traces exist only in the lease. They go
            # beside the evaluation's receipt (heval/evaluation_runs/<attempt>)
            # when the adapter says where that is, else beside this evidence.
            from multivac_rsi_evals_harness_support.harness_session_evidence import retain_session_traces
            retain_session_traces(compute, lease, rows, Path(run_dir or evidence) / "sessions",
                                  max_bytes=self.session_trace_max_bytes, resolve=self.host.artifacts.resolve)
        finally:
            compute.release(lease)
        if [row.get("id") for row in rows] != [item.id for item in profile.items]:
            raise RuntimeError("harness evaluation returned a different question set")
        answers = {row["id"]: extract_letter(row.get("final") or "") for row in rows}
        (evidence / "sessions.jsonl").write_text("".join(json.dumps({**row, "letter": answers[row["id"]]},
            ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        sessions_ok = sum(row.get("status") == "ok" for row in rows)
        from multivac_rsi_evals_harness_support.harness_session_evidence import token_receipt
        tokens = token_receipt(rows)
        (evidence / "session_tokens.json").write_text(json.dumps(tokens, indent=2) + "\n", encoding="utf-8")
        if run_dir is not None:
            # Read back by the adapter into the evaluation receipt.
            Path(run_dir).mkdir(parents=True, exist_ok=True)
            (Path(run_dir) / SESSION_TOKENS).write_text(json.dumps(tokens, indent=2) + "\n", encoding="utf-8")
            # Each question's session status, for the receipt's outcome classes only.
            (Path(run_dir) / SESSION_STATUS).write_text(json.dumps(
                {row["id"]: str(row.get("status") or "") for row in rows}, indent=2) + "\n", encoding="utf-8")
        (evidence / "candidate.json").write_text(json.dumps({"harness": str(candidate),
            "purpose": "reference" if baseline else "candidate", "n_items": len(rows),
            "sessions_ok": sessions_ok, "driver_model": model,
            "evaluated_at": time.time()}, indent=2) + "\n", encoding="utf-8")
        if rows and not sessions_ok:
            # No session reached the model: that measures the setup, not the harness.
            raise RuntimeError("no harness evaluation session completed; see Host sessions.jsonl")
        return answers


class GpqaHarnessAdapter(GpqaEvaluationAdapter):
    name = ADAPTER


def register_gpqa_harness_evaluation(registry, *, scorer, profile: EvalProfile, fingerprint: str,
                                     baseline_receipt_path: Path) -> str:
    def adapter(target):
        if target.get("evaluator_runtime", {}).get("fingerprint") != fingerprint:
            raise ValueError("GPQA harness evaluator fingerprint differs from the bound protocol")
        if target.get("split") != profile.official_eval.dataset_order:
            raise ValueError("configured GPQA split differs from the private profile")
        if any(metric.get("id") not in {"accuracy", "invalid_answer_rate", "accuracy_gain"}
               for metric in target.get("metrics", ())):
            raise ValueError("unsupported GPQA harness metric")
        return GpqaHarnessAdapter(scorer, profile, fingerprint, None, baseline_receipt_path)

    def backend(target):
        adapter(target)
        return ThreadedEvaluationBackend(adapter, EvaluationCapabilities(name=ADAPTER,
            modalities=frozenset({"llm"}), candidate_kinds=frozenset({CANDIDATE_KIND})))
    registry.register("evaluation", ADAPTER, adapter)
    registry.register("evaluation_backend", ADAPTER, backend)
    return fingerprint
