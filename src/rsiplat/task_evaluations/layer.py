"""An upper layer of a layer stack (``rsiplat.layers``) as a configured task.

The run's Agent improves the harness of the layer below it. It has no
evaluation of its own: the base task's rounds are the stack's only
evaluation, so the evaluation target registered here refuses every request.

``layers`` lists the upper layers from L1 up; this run is the last one,
``L{len(layers)}``. Its lower layer is the same configuration with one layer
fewer, down to ``base_config``, the base task run (L0). ``base_patch`` lists
merge patches for the base config, each an object or an absolute path
(``{config_dir}/...``) to a JSON patch file such as an access preset; files
are read once here, so the stack records the patches it ran with. The base
config with its patches must name ``agent.harness_profile``, the harness L1
improves, so a patch can add it to a task config that has none.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from rsiplat.evaluation_backend import EvaluationCapabilities, ThreadedEvaluationBackend

ADAPTER = "layer"
CANDIDATE_KIND = "layer_harness"
_SOURCES = ("task_evaluations/layer.py", "layers.py", "child_runs.py")
_LAYER_KEYS = {"activation", "max_turns_per_activation", "activation_timeout_s"}
_PLATFORM_KEYS = ("run_dir", "child_control")


def _patch_file(item):
    if not isinstance(item, str):
        return item
    path = Path(item)
    if not path.is_absolute() or not path.is_file():
        raise ValueError("a base_patch file must be an absolute path to a JSON patch (use {config_dir})")
    return json.loads(path.read_text(encoding="utf-8"))


class _NoEvaluation:
    name = ADAPTER

    def prepare(self, target, *, run_dir: Path) -> Path:
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def score(self, candidate, target, *, run_dir: Path):
        raise ValueError("an upper layer has no evaluation of its own; the base task's rounds are the stack's "
                         "evaluation")

    def receipt(self):
        return None

    def project_feedback(self, receipt, *, policy):
        return {"metrics": {}}


class LayerEvaluation:
    is_layer = True
    #: Finalization reports the stack's outcome; this layer selects no candidate.
    selection_free = True

    def __init__(self, *, base_config, layers, base_patch=None, layer_harness=None, propagate_up=True,
                 lower_ssh=True, final_review=True, budget=None, limits=None, poll_s=10.0, python=None):
        from rsiplat.child_runs import overlay_list
        from rsiplat.layers import load_activation
        if isinstance(base_config, str):
            if not Path(base_config).is_absolute() or not Path(base_config).is_file():
                raise ValueError("base_config must be an absolute path to a run config (use {config_dir}) "
                                 "or a bound config")
        elif not isinstance(base_config, dict):
            raise ValueError("base_config must be a path or a run config object")
        self.base_config = base_config
        self.base_patch = overlay_list([_patch_file(item) for item in (
            base_patch if isinstance(base_patch, list) else [base_patch] if base_patch else [])], "base_patch")
        if not isinstance(layers, list) or not layers or not all(isinstance(item, dict) for item in layers):
            raise ValueError("layers lists the upper layers from L1 up, one object each")
        for number, item in enumerate(layers, 1):
            unknown = set(item) - _LAYER_KEYS
            if unknown:
                raise ValueError(f"layers[{number - 1}] (L{number}) has unknown fields: " + ", ".join(sorted(unknown)))
            load_activation(item.get("activation"))
            turns = item.get("max_turns_per_activation", 40)
            if type(turns) is not int or turns < 1:
                raise ValueError("max_turns_per_activation must be a positive integer")
            timeout = item.get("activation_timeout_s", 21600)
            if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
                raise ValueError("activation_timeout_s must be positive")
        self.layers = [dict(item) for item in layers]
        self.index = len(layers)
        if self.index > 1:
            if not isinstance(layer_harness, str) or not Path(layer_harness).is_absolute():
                raise ValueError("a stack of more than one upper layer needs layer_harness, the initial harness of "
                                 "the upper layers (use {config_dir})")
            from rsiplat.self_iteration import validate_harness
            validate_harness(layer_harness)
        self.layer_harness = layer_harness
        for name, value in (("propagate_up", propagate_up), ("lower_ssh", lower_ssh), ("final_review", final_review)):
            if type(value) is not bool:
                raise ValueError(name + " must be a boolean")
        self.propagate_up, self.lower_ssh, self.final_review = propagate_up, lower_ssh, final_review
        self.budget = dict(budget or {})
        if self.budget:
            from dataclasses import fields
            from rsiplat.spec import BudgetSpec
            unknown = set(self.budget) - {f.name for f in fields(BudgetSpec)}
            if unknown:
                raise ValueError("unknown lower layer budget fields: " + ", ".join(sorted(unknown)))
        limits = dict(limits or {})
        if set(limits) - {"timeout_s", "stop_grace_s"}:
            raise ValueError("limits sets timeout_s and stop_grace_s of the lower layer run")
        self.limits = limits
        if isinstance(poll_s, bool) or not isinstance(poll_s, (int, float)) or poll_s <= 0:
            raise ValueError("poll_s must be positive")
        self.poll_s, self.python = float(poll_s), python
        self.coordinator = None

    # ---- configured task protocol
    def prepare(self, context):
        root = Path(__file__).parents[1]
        manifest = {"base_config": self.base_config, "base_patch": self.base_patch, "layers": self.layers,
                    "propagate_up": self.propagate_up, "lower_ssh": self.lower_ssh, "budget": self.budget,
                    "sources": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in _SOURCES}}
        self.fingerprint = "layer@sha256:" + hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        return {"adapter": ADAPTER, "candidate_kind": CANDIDATE_KIND,
                "backend_api_version": "rsiplat.evaluation_backend.v1", "execution_mode": "async",
                "required_capabilities": ["asynchronous"],
                "metrics": [{"id": "base_score", "direction": "maximize", "minimum_delta": 0.0}],
                "evaluator_runtime": {"fingerprint": self.fingerprint, "timeout_s": 60}}

    def freeze(self, context):
        return {"layer": {"role": "layer", "index": self.index, "lower": f"L{self.index - 1}"}}

    def _lower(self, host):
        """(source, patches, initial harness, lower is a layer) of this run's lower layer."""
        from rsiplat.run_config import RunConfig
        if self.index == 1:
            if isinstance(self.base_config, dict):
                from rsiplat.child_runs import apply_overlays
                harness = (apply_overlays(self.base_config, self.base_patch).get("agent") or {}).get("harness_profile")
                harness = Path(harness) if isinstance(harness, str) and Path(harness).is_absolute() else None
            else:
                harness = RunConfig.load(self.base_config, overlay=self.base_patch).harness_profile
            if harness is None:
                raise ValueError("the base task config or base_patch must name agent.harness_profile, "
                                 "the harness L1 improves")
            return self.base_config, self.base_patch, harness, False
        from rsiplat.config_snapshot import thaw_json
        config = host.run_config
        if config is None or config.source_path is None:
            raise ValueError("an upper layer reloads its own configuration for the layer below it")
        shrink = {"task_setup": {"options": {"evaluation": {"options": {"layers": self.layers[:-1]}}}}}
        # This run's own platform binding (its run directory and control socket)
        # is not the lower layer's; the lower run gets its own.
        inherited = [{key: value for key, value in item.items() if key not in _PLATFORM_KEYS}
                     for item in thaw_json(config.source_overlay or ())]
        return config.source_path, [*(item for item in inherited if item), shrink], Path(self.layer_harness), True

    def bind(self, context, registry, workspace):
        from rsiplat.child_runs import ChildLimits, ChildRunService
        from rsiplat.layers import AgentProfile, LayerAction, LayerCoordinator, load_activation
        from rsiplat.config_snapshot import thaw_json
        host = context.host

        def adapter(target):
            if target.get("evaluator_runtime", {}).get("fingerprint") != self.fingerprint:
                raise ValueError("layer evaluator fingerprint differs from the bound protocol")
            return _NoEvaluation()

        def backend(target):
            adapter(target)
            return ThreadedEvaluationBackend(adapter, EvaluationCapabilities(name=ADAPTER,
                modalities=frozenset({"*"}), candidate_kinds=frozenset({CANDIDATE_KIND})), max_workers=1)
        registry.register("evaluation", ADAPTER, adapter)
        registry.register("evaluation_backend", ADAPTER, backend)

        source, patches, harness, lower_is_layer = self._lower(host)
        service = ChildRunService(host, source=source, patch=patches, budget=self.budget,
                                  limits=ChildLimits(ssh=self.lower_ssh, **self.limits), python=self.python)
        link = host.layer_link
        config = host.run_config
        profile = link.profile if link is not None else AgentProfile(
            host, thaw_json(config.agent).get("harness", "dsh") if config is not None else "dsh",
            config.harness_profile if config is not None else None)
        settings = self.layers[-1]
        self.coordinator = LayerCoordinator(
            host, index=self.index, service=service, lower_harness=harness, lower_is_layer=lower_is_layer,
            workspace=Path(workspace), profile=profile, link=link, policy=load_activation(settings.get("activation")),
            propagate_up=self.propagate_up, lower_ssh=self.lower_ssh,
            max_turns=settings.get("max_turns_per_activation", 40),
            activation_timeout_s=float(settings.get("activation_timeout_s", 21600)),
            final_review=self.final_review, poll_s=self.poll_s)
        host.bind_layer_action(LayerAction(self.coordinator))
        self.coordinator.start()

    def final(self, context, broker):
        c = self.coordinator
        if c is None:
            return {"ok": False, "reason": "the layer did not start its lower layer"}
        lower = c.lower_result or {}
        result = lower.get("result") or {}
        finalization = result.get("task_finalization") or {}
        base = finalization.get("base") if c.lower_is_layer else finalization
        return {"ok": bool(result.get("ok")), "layer": c.index, "rounds": c.rounds,
                "activations": [{key: a.get(key) for key in ("id", "round", "kind", "decision")}
                                for a in c.activations],
                "versions": [record["version"] for record in c.versions.records()],
                "lower": {"state": lower.get("state"), "ok": result.get("ok"), "stop": result.get("stop")},
                "base": base}

    def close(self, context):
        if self.coordinator is not None:
            self.coordinator.close()
