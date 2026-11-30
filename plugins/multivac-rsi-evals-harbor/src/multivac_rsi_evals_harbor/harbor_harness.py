"""A Harbor benchmark scored on an Agent harness, the served weights held fixed, as a registered plugin.

The serving, proxy, job, retry and placement options are ``harbor-weights``'s
(:class:`multivac_rsi_evals_harbor.harbor.HarborWeightsEvaluation`); only the
candidate differs. What a harness may change and within which limits is the
``harness`` policy (see :mod:`multivac_rsi_evals_harbor.harbor_harness_backend`), so a
task's specifics -- which descriptor fields are fixed, which sampling ranges and
agent options a candidate may choose -- live in its configuration.
"""
from __future__ import annotations

import re
from pathlib import Path

from multivac_rsi_evals_harbor.harbor import HarborWeightsEvaluation


class HarborHarnessEvaluation(HarborWeightsEvaluation):
    """Options: every ``harbor-weights`` option except ``candidate_source``, plus

    ``model``: ``{"path", "sha256"}`` -- the fixed checkpoint every candidate is
    served with; ``sha256`` is its ArtifactStore digest, checked when the Host
    freezes it at bind;
    ``harness``: ``{"fixed"?, "sampling_bounds"?, "tool_options"?}``;
    ``delivery``: how a candidate harness reaches the model -- one of
    ``multivac_rsi_evals_harbor.harbor_harness_backend.DELIVERIES``. There is no
    default: the mechanism decides what is measured, so a run states it, and it
    is part of the evaluation protocol and of every receipt. ``"system_prompt"``
    and ``"custom_agent"`` leave the task statement exactly as the configured
    dataset ships it; ``"instruction"`` rewrites it (see
    ``docs/AGENT_HARNESS_DELIVERY.md`` for what that measured);
    ``reference_id``: the bound reference harness that candidates are compared
    with. Further references a run declares -- a no-harness control arm, for
    one -- are measured as themselves and never become the gain baseline.
    """

    EXTRA_SOURCES = ("harbor_harness.py",)

    def __init__(self, *, model, harness, reference_id, delivery, **options):
        from multivac_rsi_evals_harbor.harbor_harness_backend import validate_delivery
        self.delivery = validate_delivery(delivery)
        if "candidate_source" in options:
            raise ValueError("a harness evaluation has no training candidate source")
        if (not isinstance(model, dict) or set(model) != {"path", "sha256"} or not isinstance(model["path"], str)
                or not Path(model["path"]).is_absolute()
                or not isinstance(model["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", model["sha256"])):
            raise ValueError("harness evaluation model needs an absolute path and its sha256")
        if not isinstance(reference_id, str) or not reference_id:
            raise ValueError("harness evaluation requires a baseline reference_id")
        super().__init__(candidate_source="agent", **options)
        self.model, self.reference_id = dict(model), reference_id
        from multivac_rsi_evals_harbor.harbor_harness_backend import validate_policy
        self.harness_policy = validate_policy(harness, base_fixed=self.proxy.get("fixed", {}),
                                              max_context=self.proxy.get("max_context"))

    def _check_baseline(self, evaluation):
        """The reference is this plugin's own ``reference_id``, not the package's weights baseline."""

    def _protocol_extra(self, context):
        model = Path(self.model["path"])
        if not model.is_dir() or not (model / "config.json").is_file():
            raise ValueError("harness evaluation model must be a checkpoint directory with config.json")
        # In the protocol, so the delivery is part of the evaluator fingerprint:
        # a score measured under one mechanism can never adopt a baseline
        # measured under another.
        return {"model_sha256": self.model["sha256"], "harness_policy": self.harness_policy,
                "harness_delivery": self.delivery}

    def prepare(self, context):
        from multivac_rsi_evals_harbor.harbor_harness_backend import CANDIDATE_KIND, NAME
        fields = super().prepare(context)
        return {**fields, "adapter": NAME, "candidate_kind": CANDIDATE_KIND,
                "baseline": {"required": True, "reference_id": self.reference_id,
                             "comparison": "reference_harness", "metric": "accuracy"}}

    def bind(self, context, registry, workspace):
        from multivac_rsi_evals_harbor.harbor_evaluation import register_harbor_evaluation
        from multivac_rsi_evals_harbor.harbor_harness_backend import CANDIDATE_KIND, NAME, HarborHarnessScorer
        from multivac_rsi_evals_harbor.harbor import tree_sha256
        host = context.host
        for split, spec in (self.datasets or {self.split: self.dataset}).items():
            if tree_sha256(spec["path"]) != spec["sha256"]:
                raise ValueError("Harbor dataset for split %s changed after prepare" % split)
        # Host-owned and digest-checked: what is served is the configured checkpoint,
        # never a tree the Agent can write.
        ref = host.artifacts.add_path(self.model["path"])
        if ref.sha256 != self.model["sha256"]:
            raise ValueError("harness evaluation model differs from its configured sha256")
        self.scorer = HarborHarnessScorer(host, workspace, model=host.artifacts.resolve(ref),
                                          harness_policy=self.harness_policy, delivery=self.delivery,
                                          forbidden_agent_root=workspace,
                                          protocol=self.protocol, harbor_python=self.harbor_python,
                                          serve=self.serve, credential_files=self.credential_files,
                                          max_parallel=self.max_parallel_evaluations,
                                          runtime_threads=self.runtime_threads,
                                          proxy_placement=self.proxy_placement, proxy_lease=self.proxy_lease,
                                          **self.timeouts)
        self.baseline_receipt_path = host.run_dir / "heval/baseline_receipt.json"
        register_harbor_evaluation(registry, scorer=self.scorer, protocol=self.protocol, split=self.split,
                                   splits=self.splits, max_parallel=self.max_parallel_evaluations,
                                   baseline_receipt_path=self.baseline_receipt_path, name=NAME,
                                   candidate_kind=CANDIDATE_KIND, extra_sources=self.EXTRA_SOURCES,
                                   baseline_reference_id=self.reference_id)

    def candidate_digest(self, path):
        """Validated under the configured policy; the broker's own payload digest."""
        from multivac_rsi.monitor import payload_digest
        from multivac_rsi_evals_harbor.harbor_harness_backend import CANDIDATE_KIND, load_harness
        load_harness(path, self.harness_policy, base_fixed=self.proxy["fixed"], delivery=self.delivery)
        return payload_digest(kind=CANDIDATE_KIND, answers={}, path=Path(path))

    @classmethod
    def enforced_output_cap(cls, options):
        """Return the enforced completion cap from ``proxy.fixed.max_tokens``."""
        from multivac_rsi.training import read_positive_int_path

        found = read_positive_int_path(options, ("proxy", "fixed", "max_tokens"))
        return (found[0], f"{found[1]} (enforced by harbor's token sampling proxy)") if found else None
