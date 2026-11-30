"""RSIBench GPQA weights evaluation as a registered task evaluation plugin."""
from __future__ import annotations


class GpqaWeightsEvaluation:
    """Private GPQA profile scored on served candidate weights.

    ``candidate_source`` selects which checkpoints may be scored:
    ``training_service`` (default) accepts only completed, owned jobs of the
    configured training service, so the task is "data only, fixed recipe";
    ``agent`` also accepts a full checkpoint the Agent produced itself in its
    workspace (a setting where the Agent may train directly).
    """

    @classmethod
    def evaluation_shape(cls):
        return ('rsibench_gpqa_heval', ('llm',), ('weights',))

    @classmethod
    def catalog_entry(cls):
        from multivac_rsi.library_catalog import LibraryEntry
        return LibraryEntry(
            'eval', 'rsibench_gpqa_heval', 'multivac_rsi', 'score a weights candidate on a fixed GPQA Diamond split',
            status='implemented', entrypoint='registered:multivac_rsi.task_evaluations:rsibench-gpqa-weights',
            notes='the catalog pointed at score_backends.rsibench_gpqa_heval, which does not exist',
        )


    def __init__(self, *, eval_image=None, require_training_service=None, candidate_source="training_service",
                 adapter_base=None):
        if candidate_source not in ("training_service", "agent"):
            raise ValueError("candidate_source must be training_service or agent")
        self.image = eval_image
        # A self-iteration run whose generations are LoRA adapters names the
        # base here (``{self_base}``), and a candidate that is an adapter is
        # scored served over it. Absent, only checkpoints are scoreable.
        self.adapter_base = adapter_base
        self.candidate_source = candidate_source
        self.require_training_service = (candidate_source == "training_service" if require_training_service is None
                                         else require_training_service)
        self.scorer = None

    def required_gpu_leases(self):
        """The one-GPU deploy lease ``GpqaWeightsScorer`` serves each candidate on."""
        return ({"gpu": 1, "role": "deploy", "label": "the lease serving each candidate"},)

    def required_candidate_producer(self):
        """``training_service`` unless the Agent may train the checkpoint itself."""
        return "training_service" if self.require_training_service else self.candidate_source

    def prepare(self, context):
        from multivac_rsi.agent_cpu import assert_image_digest_pinned
        from multivac_rsi_evals_rsibench.rsibench_gpqa_evaluation import evaluator_fingerprint
        package = context.package
        extra = package.task_spec.extra
        image = self.image or (extra.get("eval_image") or "")
        if not image:
            # It used to be a task spec field, which put one deployment's registry
            # inside a package that is otherwise portable.
            raise ValueError("rsibench-gpqa-weights needs eval_image in the run config's "
                             "evaluation options (digest-pinned)")
        self.image = assert_image_digest_pinned(str(image))
        if self.require_training_service and "train" not in extra.get("service_only_roles", []):
            raise ValueError("GPQA training requires the configured service-only TRAIN route")
        self.profile = package.primary_profile
        self.runtime = dict(extra.get("evaluation_runtime_options", {}))
        evaluation = package.host.run_intent.to_dict()["evaluation"]
        if not evaluation.get("baseline", {}).get("reference_id"):
            raise ValueError("GPQA evaluation configuration must declare a baseline reference_id")
        metrics = list(evaluation["metrics"])
        if not any(metric["id"] == "accuracy_gain" for metric in metrics):
            metrics.append({"id": "accuracy_gain", "direction": "maximize", "public": True})
        return {"backend_api_version": "multivac_rsi.evaluation_backend.v1", "execution_mode": "async",
                "required_capabilities": ["asynchronous"], "metrics": metrics,
                "evaluator_runtime": {"image": self.image, "timeout_s": 7200, **self.runtime,
                                      "fingerprint": evaluator_fingerprint(self.profile, self.image, self.runtime)}}

    def bind(self, context, registry, workspace):
        from multivac_rsi_evals_rsibench.rsibench_gpqa_evaluation import register_gpqa_evaluation
        from multivac_rsi_evals_rsibench.rsibench_gpqa_weights import GpqaWeightsScorer
        host = context.host

        def authorize(provenance, path):
            if provenance is None and self.candidate_source == "agent":
                return None  # a full checkpoint from the Agent's own workspace
            action = host.training_action()
            if action is None:
                raise ValueError("GPQA training service is not bound")
            return action.authorize_artifact(provenance, path, require_gpu=True)

        runtime = self.runtime
        self.scorer = GpqaWeightsScorer(host, workspace, image=self.image,
            serve_timeout_s=float(runtime.get("serve_timeout_s", 7200)),
            triton_cache_manager=str(runtime.get("triton_cache_manager", "native")),
            candidate_authorizer=authorize,
            queue_timeout_s=float(runtime.get("queue_timeout_s", 172800)),
            execution_timeout_s=float(runtime.get("execution_timeout_s", 7200)),
            adapter_base=self.adapter_base)
        register_gpqa_evaluation(registry, scorer=self.scorer, profile=self.profile, image=self.image,
                                 baseline_receipt_path=host.run_dir / "heval/baseline_receipt.json")

    def reference_bound(self, reference_id, path):
        self.scorer.baseline_reference = path
