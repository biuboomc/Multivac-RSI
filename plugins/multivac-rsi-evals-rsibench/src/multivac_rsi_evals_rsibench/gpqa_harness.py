"""RSIBench GPQA scored on an Agent harness driven by the run's own model."""
from __future__ import annotations

from pathlib import Path


class GpqaHarnessEvaluation:
    """Private GPQA profile answered by DSH sessions under a candidate harness.

    The candidate kind is ``agent_harness``. Sessions use the generation's
    Driver so a harness is measured with the model it will drive: the managed
    Driver service named by ``service``, or, with ``driver`` and
    ``driver_transport``, an external endpoint reached through a Host-owned
    metered proxy (the upstream credential stays on the Host; sessions get a
    proxy credential that dies with the evaluation).
    """

    def __init__(self, *, worker_image, runtime_source_root, reference_id, service="configured-driver",
                 driver=None, driver_transport=None,
                 python="python3", concurrency=4, session_timeout_s=1800, request_timeout_s=1800,
                 execution_timeout_s=21600, queue_timeout_s=7200, cpu=8, mem_gb=32, environment=None,
                 session_trace_max_bytes=None):
        # Bytes of evaluated sessions' native traces each evaluation keeps
        # (multivac_rsi_evals_harness_support.harness_session_evidence; default 256 MiB, 0 none).
        # Kept out of the protocol, so it does not change the fingerprint.
        from multivac_rsi_evals_harness_support.harness_session_evidence import (DEFAULT_SESSION_TRACE_MAX_BYTES,
                                                                     parse_trace_cap)
        self.session_trace_max_bytes = parse_trace_cap(
            DEFAULT_SESSION_TRACE_MAX_BYTES if session_trace_max_bytes is None else session_trace_max_bytes)
        self.image, self.runtime_source_root, self.service = worker_image, Path(runtime_source_root), service
        if (driver is None) != (driver_transport is None):
            raise ValueError("an external session driver requires driver and driver_transport together")
        if driver is not None:
            from multivac_rsi.agent_driver import AgentDriverSpec
            from multivac_rsi.driver_transport import validate_transport
            if not isinstance(driver, dict):
                raise ValueError("harness evaluation driver must be an object")
            spec = AgentDriverSpec(**driver)
            if spec.kind != "openai_compatible":
                raise ValueError("an external session driver is openai_compatible")
            transport = validate_transport(driver_transport)
            if not transport or not transport.get("advertise_host") or transport.get("service_binding"):
                raise ValueError("an external session driver needs a metered transport with advertise_host")
            driver, driver_transport = spec.to_dict(), dict(transport)
            service = self.service = None
        self.reference_id = reference_id
        if not isinstance(reference_id, str) or not reference_id:
            raise ValueError("GPQA harness evaluation requires a baseline reference_id")
        for value in (concurrency, session_timeout_s, request_timeout_s, execution_timeout_s, queue_timeout_s, cpu, mem_gb):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                raise ValueError("harness evaluation limits must be positive numbers")
        environment = dict(environment or {})
        if any(not isinstance(k, str) or not isinstance(v, str) for k, v in environment.items()):
            raise ValueError("harness evaluation environment must be strings")
        if {"PYTHONPATH", "NO_PROXY", "no_proxy"} & set(environment):
            raise ValueError("harness evaluation environment cannot replace runtime selection")
        self.protocol = {"python": python, "concurrency": int(concurrency), "session_timeout_s": session_timeout_s,
                         "request_timeout_s": request_timeout_s, "execution_timeout_s": execution_timeout_s,
                         "queue_timeout_s": queue_timeout_s, "cpu": cpu, "mem_gb": int(mem_gb),
                         "environment": environment, "service": service}
        if driver is not None:
            self.protocol.update({"driver": driver, "driver_transport": driver_transport})
        self.scorer = None

    def prepare(self, context):
        from multivac_rsi.agent_cpu import assert_image_digest_pinned
        from multivac_rsi_evals_rsibench.rsibench_gpqa_harness import ADAPTER, CANDIDATE_KIND, harness_fingerprint
        self.image = assert_image_digest_pinned(self.image)
        if not (self.runtime_source_root / "src/multivac_rsi").is_dir():
            raise ValueError("harness evaluation runtime_source_root must contain src/multivac_rsi")
        self.profile = context.package.primary_profile
        self.fingerprint = harness_fingerprint(self.profile, self.image, self.protocol)
        return {"adapter": ADAPTER, "candidate_kind": CANDIDATE_KIND,
                "backend_api_version": "multivac_rsi.evaluation_backend.v1", "execution_mode": "async",
                "required_capabilities": ["asynchronous"],
                "metrics": [{"id": "accuracy", "direction": "maximize", "minimum_delta": 0.0},
                            {"id": "accuracy_gain", "direction": "maximize", "public": True}],
                "evaluator_runtime": {"image": self.image, "fingerprint": self.fingerprint},
                "baseline": {"required": True, "reference_id": self.reference_id,
                             "comparison": "generation_harness", "metric": "accuracy"}}

    def bind(self, context, registry, workspace):
        from multivac_rsi_evals_rsibench.rsibench_gpqa_harness import GpqaHarnessScorer, register_gpqa_harness_evaluation
        host = context.host
        self.scorer = GpqaHarnessScorer(host, image=self.image, runtime_source_root=self.runtime_source_root,
                                        service=self.service, protocol=self.protocol, forbidden_agent_root=workspace,
                                        session_trace_max_bytes=self.session_trace_max_bytes)
        register_gpqa_harness_evaluation(registry, scorer=self.scorer, profile=self.profile,
                                         fingerprint=self.fingerprint,
                                         baseline_receipt_path=host.run_dir / "heval/baseline_receipt.json")

    def reference_bound(self, reference_id, path):
        self.scorer.baseline_reference = path

    def candidate_digest(self, path):
        from multivac_rsi.artifacts import path_identity
        from multivac_rsi.self_iteration import validate_harness
        validate_harness(path)
        return path_identity(path)["sha256"]
