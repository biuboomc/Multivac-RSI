"""Shared config-driven base for served-model agentic weights evaluations."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Callable, Mapping

from .served_weights import BASE_NAME_SUFFIX, ServeSettings, served_target, weights_form


def adapter_form_check(
    candidate: str | Path,
    *,
    baseline: bool,
    pair_base: bool,
    subject: str = "evaluation",
    full_refusal_message: str | None = None,
) -> tuple[str, int | None]:
    """Validate candidate weights form before acquiring any GPU or container lease."""
    form, rank = weights_form(Path(candidate), subject=subject)
    if baseline and form != "full":
        raise ValueError(f"the {subject} weights reference is a full base checkpoint")
    if not baseline and pair_base and form != "adapter":
        raise ValueError(
            full_refusal_message
            or (
                f"a {subject} weights candidate is paired against the base it was trained from in its "
                "own round, which needs a PEFT adapter candidate served over that base; this candidate "
                "is a full checkpoint."
            )
        )
    return form, rank


@contextmanager
def served_session_driver(
    host,
    driver: Mapping[str, object],
    driver_transport: Mapping[str, object],
    *,
    base_url: str,
    model: str,
    api_key_env: str,
    purpose: str,
    compute=None,
    lease=None,
    judge_driver_transport: Mapping[str, object] | None = None,
    judge_driver: Mapping[str, object] | None = None,
    endpoint_factory: Callable[[object], object] | None = None,
):
    """Open metered agent (and optional judge) endpoints pointing at a served model URL."""
    from multivac_rsi.agent_driver import AgentDriverSpec
    from multivac_rsi.driver_transport import budgeted_endpoint

    transport = dict(driver_transport)
    shared = {}
    if transport.get("delivery") == "shared_file":
        shared = {
            "shared_root": compute.host_mount_path(lease),
            "consumer_shared_root": compute.agent_mount_path(lease),
        }

    spec = AgentDriverSpec(**{**dict(driver), "base_url": base_url, "model": model, "api_key_env": api_key_env})
    wrap = endpoint_factory if endpoint_factory is not None else (lambda ep: ep)
    with ExitStack() as stack:
        agent = stack.enter_context(budgeted_endpoint(host, spec, transport, purpose=purpose, **shared))
        judge = None
        if judge_driver_transport is not None:
            judge_spec = AgentDriverSpec(**dict(judge_driver)) if judge_driver is not None else spec
            judge_ep = stack.enter_context(
                budgeted_endpoint(host, judge_spec, dict(judge_driver_transport), purpose=purpose + "_judge", **shared)
            )
            judge = wrap(judge_ep)
        yield wrap(agent), judge


def run_paired_served_passes(
    host,
    serve: ServeSettings,
    *,
    weights: str | Path,
    adapter: str | Path | None,
    run_pass: Callable[[str, str, Mapping[str, object], bool], object],
    pair_base: bool = False,
    label: str | None = None,
    journal_fields: Mapping[str, object] | None = None,
) -> tuple[object, object | None, dict[str, object]]:
    """Serve ``weights`` (and optional ``adapter``) once and run candidate plus optional ``-base`` pass."""
    with served_target(
        host,
        serve,
        weights,
        adapter=adapter,
        label=label,
        journal_fields=journal_fields,
    ) as (base_url, facts):
        results = run_pass(base_url, serve.served_model, facts, False)
        paired = None
        if adapter is not None and pair_base:
            paired = run_pass(base_url, serve.served_model + BASE_NAME_SUFFIX, facts, True)
        return results, paired, dict(facts)


class ServedAgenticWeightsBase:
    """Shared base for config-driven served-model weights evaluations."""

    OUTPUT_CAP_PATH: tuple[str, ...] = ("model_max_tokens",)
    OUTPUT_CAP_LABEL: str = ""
    CANDIDATE_KIND: str = "weights"
    REFERENCE_ID: str = "pristine_model"
    SUBJECT: str = "evaluation"

    def __init__(
        self,
        *,
        serve: ServeSettings | Mapping[str, object] | None = None,
        unit_lease_count: int = 0,
    ) -> None:
        self.serve = serve
        self.unit_lease_count = int(unit_lease_count)
        self.resolver = None
        self.container_host = None
        self.scorer = None

    def configure_compute(self, resolver) -> None:
        self.resolver = resolver

    @staticmethod
    def required_candidate_producer() -> str:
        """Weights, and the only thing here that may produce them is the run's training service."""
        return "training_service"

    def required_gpu_leases(self) -> list[dict[str, object]]:
        """Declare one serving deploy lease plus any 0-GPU concurrent unit leases."""
        leases: list[dict[str, object]] = []
        if self.serve is not None:
            gpu = self.serve["gpu"] if isinstance(self.serve, Mapping) else self.serve.gpu
            leases.append(
                {
                    "gpu": gpu,
                    "role": "deploy",
                    "label": "the candidate's weights served for one round",
                }
            )
        for index in range(1, max(0, int(getattr(self, "unit_lease_count", 0))) + 1):
            leases.append({"gpu": 0, "role": "heval", "label": f"container task unit {index}"})
        return leases

    @classmethod
    def enforced_output_cap(cls, options):
        """Return the enforced completion cap from ``OUTPUT_CAP_PATH``."""
        from multivac_rsi.training import read_positive_int_path

        found = read_positive_int_path(options, cls.OUTPUT_CAP_PATH)
        if not found:
            return None
        label = cls.OUTPUT_CAP_LABEL or f"enforced by {cls.__name__}"
        return (found[0], f"{found[1]} ({label})")

    def reference_bound(self, reference_id: str, path: str | Path) -> None:
        if reference_id != self.REFERENCE_ID or self.scorer is None:
            raise ValueError(f"unexpected {self.SUBJECT} weights reference binding")
        form, _ = weights_form(Path(path), subject=self.SUBJECT)
        if form != "full":
            raise ValueError(f"the {self.SUBJECT} weights reference is a full base checkpoint")
        self.scorer.baseline_reference = Path(path)

    def candidate_digest(self, path: str | Path) -> str:
        if self.scorer is not None:
            return self.scorer.candidate_digest(path)
        from multivac_rsi.monitor import payload_digest

        weights_form(Path(path), subject=self.SUBJECT)
        return payload_digest(kind=self.CANDIDATE_KIND, answers={}, path=Path(path))

    def close(self, context) -> None:
        if self.container_host is not None:
            self.container_host.close()


__all__ = [
    "ServedAgenticWeightsBase",
    "adapter_form_check",
    "run_paired_served_passes",
    "served_session_driver",
]
