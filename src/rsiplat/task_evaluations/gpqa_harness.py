"""RSIBench GPQA scored on an Agent harness driven by the run's own model."""
from __future__ import annotations

from pathlib import Path


class GpqaHarnessEvaluation:
    """Private GPQA profile answered by DSH sessions under a candidate harness.

    The candidate kind is ``agent_harness``. Sessions use the managed Driver
    service named by ``service`` so a harness is always measured with the
    generation model it will drive.
    """

    def __init__(self, *, worker_image, runtime_source_root, reference_id, service="configured-driver",
                 python="python3", concurrency=4, session_timeout_s=1800, request_timeout_s=1800,
                 execution_timeout_s=21600, queue_timeout_s=7200, cpu=8, mem_gb=32, environment=None):
        self.image, self.runtime_source_root, self.service = worker_image, Path(runtime_source_root), service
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
        self.scorer = None

    def prepare(self, context):
        from rsiplat.agent_cpu import assert_image_digest_pinned
        from rsiplat.score_backends.rsibench_gpqa_harness import ADAPTER, CANDIDATE_KIND, harness_fingerprint
        self.image = assert_image_digest_pinned(self.image)
        if not (self.runtime_source_root / "src/rsiplat").is_dir():
            raise ValueError("harness evaluation runtime_source_root must contain src/rsiplat")
        self.profile = context.package.primary_profile
        self.fingerprint = harness_fingerprint(self.profile, self.image, self.protocol)
        return {"adapter": ADAPTER, "candidate_kind": CANDIDATE_KIND,
                "backend_api_version": "rsiplat.evaluation_backend.v1", "execution_mode": "async",
                "required_capabilities": ["asynchronous"],
                "metrics": [{"id": "accuracy", "direction": "maximize", "minimum_delta": 0.0},
                            {"id": "accuracy_gain", "direction": "maximize", "public": True}],
                "evaluator_runtime": {"image": self.image, "fingerprint": self.fingerprint},
                "baseline": {"required": True, "reference_id": self.reference_id,
                             "comparison": "generation_harness", "metric": "accuracy"}}

    def bind(self, context, registry, workspace):
        from rsiplat.score_backends.rsibench_gpqa_harness import GpqaHarnessScorer, register_gpqa_harness_evaluation
        host = context.host
        self.scorer = GpqaHarnessScorer(host, image=self.image, runtime_source_root=self.runtime_source_root,
                                        service=self.service, protocol=self.protocol, forbidden_agent_root=workspace)
        register_gpqa_harness_evaluation(registry, scorer=self.scorer, profile=self.profile,
                                         fingerprint=self.fingerprint,
                                         baseline_receipt_path=host.run_dir / "heval/baseline_receipt.json")

    def reference_bound(self, reference_id, path):
        self.scorer.baseline_reference = path

    def candidate_digest(self, path):
        from rsiplat.artifacts import path_identity
        from rsiplat.self_iteration import validate_harness
        validate_harness(path)
        return path_identity(path)["sha256"]
