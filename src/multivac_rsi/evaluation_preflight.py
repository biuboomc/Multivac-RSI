"""The evaluation capability check, run before any lease instead of at bind.

A session's backend is negotiated against its target when the session opens
(``multivac_rsi.evaluation_backend.negotiate_evaluation_backend``). The gate session
opens after the Agent's worker lease is up, and the final and report sessions
open at the end of the run, so a target the backend cannot accept -- a
``modality`` the backend does not declare, say -- was found only after the
run had taken its leases, or after it had spent its whole budget.

The check itself is ``EvaluationCapabilities.unsupported``, the same call
negotiation makes. What this module adds is getting at its two inputs early:

* **the targets.** The run evaluates up to four forms of one target: the gate
  target (the package's, as the evaluation plugin prepared it), the probe set
  (``probe.target`` over it), the final form (``final.target`` over it, with
  ``feedback: none``) and each report target. The configured task setup builds
  them with :func:`final_target` and :func:`probe_target`, at bind time and
  here, so the checked form is the evaluated form.
* **the capabilities.** A backend's capabilities are known once its plugin has
  registered it, which needs the worker workspace. A task evaluation plugin
  therefore *declares* them: ``evaluation_capabilities()`` returns the
  :class:`~multivac_rsi.evaluation_backend.EvaluationCapabilities` of the backend it
  registers (one object, or a mapping from adapter name to one), built by the
  same function its registration uses. ``evaluation_fields()`` returns the
  capability fields its ``prepare`` sets on the target (``adapter``,
  ``modality``, ...), so the check before ``prepare`` sees what ``prepare``
  will produce.

A plugin that declares no capabilities is reported as unchecked, never
refused: its targets are still negotiated when its sessions open.
"""
from __future__ import annotations

from typing import Any, Callable, Iterable, Mapping

#: The target fields ``EvaluationCapabilities.unsupported`` reads.
CAPABILITY_FIELDS = ("adapter", "modality", "candidate_kind", "feedback", "execution_mode",
                     "required_capabilities", "backend_api_version")


def final_target(evaluation: Mapping, final_config: Mapping | None, overlay: Mapping | None = None) -> dict:
    """The final (or, with ``overlay``, a report) form of a run's evaluation target."""
    from multivac_rsi.config_snapshot import thaw_json
    return {**thaw_json(evaluation), **thaw_json((final_config or {}).get("target", {})),
            **thaw_json(overlay or {}), "feedback": "none"}


def probe_target(evaluation: Mapping, probe_config: Mapping) -> dict:
    """The probe set's form of a run's evaluation target."""
    from multivac_rsi.config_snapshot import thaw_json
    return {**thaw_json(evaluation), **thaw_json(probe_config.get("target", {}))}


def run_targets(evaluation: Mapping, *, final_config: Mapping | None = None,
                probe_config: Mapping | None = None) -> list[tuple[str, dict]]:
    """``(role, target)`` for every session the run will open on ``evaluation``."""
    from multivac_rsi.config_snapshot import thaw_json
    targets = [("gate", thaw_json(evaluation))]
    if probe_config is not None:
        targets.append(("probe:" + str(probe_config.get("set") or "").strip(),
                        probe_target(evaluation, probe_config)))
    if final_config is not None:
        targets.append(("final", final_target(evaluation, final_config)))
        for name, overlay in dict(final_config.get("report_targets") or {}).items():
            targets.append(("report:" + str(name), final_target(evaluation, final_config, overlay)))
    return targets


def declared_capabilities(plugin: Any) -> Callable[[str], Any] | None:
    """A lookup ``adapter -> EvaluationCapabilities | None`` from the plugin's declaration, or None."""
    from multivac_rsi.evaluation_backend import EvaluationCapabilities
    hook = getattr(plugin, "evaluation_capabilities", None)
    if not callable(hook):
        return None
    declared = hook()
    if isinstance(declared, EvaluationCapabilities):
        return lambda adapter: declared if adapter in ("", declared.name) else None
    if isinstance(declared, Mapping) and all(isinstance(v, EvaluationCapabilities) for v in declared.values()):
        table = dict(declared)
        return lambda adapter: table.get(adapter)
    raise TypeError("evaluation_capabilities() must return EvaluationCapabilities or a mapping of them")


def declared_fields(plugin: Any) -> dict:
    """The capability fields the plugin's ``prepare`` sets on the target (none when it declares none)."""
    hook = getattr(plugin, "evaluation_fields", None)
    if not callable(hook):
        return {}
    fields = dict(hook())
    unknown = sorted(set(fields) - set(CAPABILITY_FIELDS))
    if unknown:
        raise ValueError("evaluation_fields() returns only capability fields; not " + ", ".join(unknown))
    return fields


def check_targets(targets: Iterable[tuple[str, Mapping]], plugin: Any, *, label: str = "") -> dict:
    """Refuse a target the declared backend would refuse; report what was and was not checked.

    Raises ``EvaluationCapabilityError`` naming every refused target with the
    same reasons negotiation gives (``unsupported modality=embodied``).
    """
    from multivac_rsi.evaluation_backend import EvaluationCapabilityError, evaluation_requirement_errors
    lookup = declared_capabilities(plugin)
    checked, unchecked, refusals = [], [], []
    for role, target in targets:
        adapter = str(target.get("adapter") or "")
        capabilities = lookup(adapter) if lookup is not None else None
        if capabilities is None:
            reasons = evaluation_requirement_errors(target)
            unchecked.append({"role": role, "adapter": adapter,
                              "why": ("plugin declares no evaluation_capabilities" if lookup is None
                                      else "plugin declares no capabilities for this adapter")})
        else:
            reasons = capabilities.unsupported(target)
            checked.append({"role": role, "adapter": adapter,
                            **{key: target.get(key) for key in ("modality", "candidate_kind", "feedback")
                               if target.get(key) is not None}})
        if reasons:
            refusals.append("%s target (adapter %r): %s" % (role, adapter, "; ".join(reasons)))
    if refusals:
        raise EvaluationCapabilityError(
            (label + ": " if label else "") + "the evaluation backend would refuse " + " | ".join(refusals)
            + " -- found before any lease; it would otherwise fail when that session opens")
    return {"checked": checked, "unchecked": unchecked}


__all__ = ["CAPABILITY_FIELDS", "check_targets", "declared_capabilities", "declared_fields", "final_target",
           "probe_target", "run_targets"]


def check_algorithm_granularity_compatibility(
    *,
    algorithm_name: str,
    required_granularity: str | None,
    target: Mapping[str, Any] | None,
) -> str | None:
    """Preflight check ensuring target feedback granularity satisfies the algorithm's requirement."""
    from multivac_rsi.eval_levels import check_algorithm_granularity

    feedback = (target or {}).get("feedback") if isinstance(target, Mapping) else None
    return check_algorithm_granularity(required_granularity, feedback, algorithm_name=algorithm_name)
