"""The capability matrix and the launch preflight built on it.

Which modality a role can receive is a fact about two things together: the
**engine** (does it have a tool that shows the model an image?) and the
**model** behind the driver (does it take images on this protocol?). Each side
is declared where it is known, never guessed from a name:

* an engine declares ``observation_modalities`` (by default ``text``, plus
  ``image`` when it has an ``image_file_tool``) and the request features it
  sends (``driver_request_features``: a system message, tool-role messages);
  the role's own environment may remove the image tool (``RSI_DSH_FILE_TOOLS=shell``
  for DSH; ``image_tool_removed_by`` on the engine class), so a binding is
  built from the engine *as configured* -- the Agent's ``agent.env``, an
  evaluated session's environment as its plugin declares it;
* a driver declares ``image_input`` (``agent.driver.image_input``);
* the request bound its metered transport selects (``driver_transport.bounds_plugin``)
  declares which input modalities it admits for that driver
  (``create.input_modalities(driver, options)``); a bound that declares
  nothing admits text only, and a driver without a transport is not bounded;
* what a particular gateway does to a particular model is a site fact, not a
  platform one: it is declared as ``driver_models`` -- glob over model names to
  ``{"rejects": ["<protocol>.<feature>", ...]}`` -- in the site profile, which
  ``launch_example`` copies into the run's ``observation.driver_models``, or
  in the run configuration itself.

:func:`preflight` refuses a launch when a role's required channel needs a
modality its engine/model pair does not accept, or when the engine would send
the model a request feature a declaration says the model rejects. A channel
of a modality the role's own configuration removed from its engine is refused
whether or not it is required: that is a contradiction in the run, not a gap
the package said it can do without.
"""
from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass
from typing import Mapping

from multivac_rsi.observation.errors import CapabilityRefusal, ObservationError, safe_name
from multivac_rsi.observation.roles import INNER_MODEL, OUTER_AGENT

PROTOCOLS = ("chat_completions", "messages", "responses")
#: What a request can carry that a model or gateway may refuse.
REQUEST_FEATURES = ("system_message", "tool_role", "image_input")
_REJECT = re.compile(r"(%s)\.(%s)" % ("|".join(PROTOCOLS), "|".join(REQUEST_FEATURES)))
_PATTERN = re.compile(r"[A-Za-z0-9*?\[\]._:/@+-]{1,128}")


def parse_driver_models(raw, label="observation.driver_models") -> dict:
    """Validate ``{model glob: {"rejects": [...], "note"?: text}}``."""
    if not isinstance(raw, Mapping):
        raise ObservationError(label + " maps model-name globs to {rejects}")
    out = {}
    for pattern, facts in raw.items():
        if not isinstance(pattern, str) or not _PATTERN.fullmatch(pattern):
            raise ObservationError(label + " keys are model-name globs")
        if not isinstance(facts, Mapping) or set(facts) - {"rejects", "note"} or "rejects" not in facts:
            raise ObservationError("%s.%s is {rejects, note?}" % (label, pattern))
        rejects = facts["rejects"]
        if (not isinstance(rejects, list) or not rejects
                or any(not isinstance(item, str) or not _REJECT.fullmatch(item) for item in rejects)):
            raise ObservationError("%s.%s.rejects lists <protocol>.<feature> with protocol in %s and feature in %s"
                                   % (label, pattern, ", ".join(PROTOCOLS), ", ".join(REQUEST_FEATURES)))
        if "note" in facts and not isinstance(facts["note"], str):
            raise ObservationError("%s.%s.note must be text" % (label, pattern))
        out[pattern] = {"rejects": sorted(set(rejects)), **({"note": facts["note"]} if "note" in facts else {})}
    return out


def merge_driver_models(declared, site) -> dict:
    """The run's own declarations win over the site's for the same glob."""
    return {**dict(site or {}), **dict(declared or {})}


@dataclass(frozen=True)
class EngineCapability:
    name: str
    modalities: tuple
    request_features: tuple
    #: Why the configured engine has no image tool it would otherwise have ("" when it has).
    image_removed_by: str = ""

    @classmethod
    def of(cls, engine, env=None) -> "EngineCapability":
        """From a :class:`multivac_rsi.harness_engine.HarnessEngine` declaration, as ``env`` configures it."""
        modalities, removed = engine.configured_modalities(env)
        return cls(engine.name, modalities, tuple(engine.driver_request_features), removed)


@dataclass(frozen=True)
class ModelCapability:
    model: str
    protocol: str
    modalities: tuple
    rejects: tuple
    image_declared: bool
    bound: str = ""
    bound_modalities: tuple | None = None

    @classmethod
    def of(cls, driver, driver_models, transport=None) -> "ModelCapability":
        """From an :class:`multivac_rsi.agent_driver.AgentDriverSpec`, the ``driver_models`` facts and its transport."""
        model, protocol = str(driver.model or ""), str(driver.api_protocol)
        rejects = sorted({item for pattern, facts in (driver_models or {}).items()
                          if fnmatch.fnmatchcase(model, pattern) for item in facts["rejects"]})
        bound, admitted = bound_modalities(driver, transport)
        modalities = ["text"]
        if (driver.image_input and protocol + ".image_input" not in rejects
                and (admitted is None or "image" in admitted)):
            modalities.append("image")
        return cls(model, protocol, tuple(modalities), tuple(rejects), bool(driver.image_input), bound, admitted)


def bound_modalities(driver, transport):
    """``(bounds plugin, modalities it admits for driver)``; ``("", None)`` without a metered transport."""
    if not transport or not transport.get("bounds_plugin"):
        return "", None
    from multivac_rsi.driver_transport import selected_bound_entry
    name = str(transport["bounds_plugin"])
    declared = getattr(selected_bound_entry(name).load(), "input_modalities", None)
    if not callable(declared):
        return name, ("text",)
    return name, tuple(declared(driver, dict(transport.get("options") or {})))


@dataclass(frozen=True)
class RoleBinding:
    """The engine and model a role's channels must reach."""

    role: str
    engine: EngineCapability
    model: ModelCapability

    @property
    def accepts(self) -> tuple:
        return tuple(item for item in self.engine.modalities if item in self.model.modalities)


def outer_agent_binding(spec, driver_models) -> RoleBinding:
    """``agent.harness`` with ``agent.driver``: the binding of the RSI Agent."""
    from multivac_rsi.harness_engine import harness_engines
    engines = harness_engines()
    engine = engines.get(str(spec.harness).strip().lower())
    if engine is None:
        raise ObservationError("unknown harness " + safe_name(spec.harness))
    return RoleBinding(OUTER_AGENT, EngineCapability.of(engine, getattr(spec, "env", None)),
                       ModelCapability.of(spec.driver, driver_models, getattr(spec, "driver_transport", None)))


def evaluated_session_binding(engine_name, driver, driver_models, transport=None, environment=None) -> RoleBinding:
    """The engine and model of an evaluated session: the ``inner_model`` of a harness evaluation.

    An evaluation plugin whose sessions are run by the platform (delivery
    ``session_inline``) names them: the engine its worker runs, the driver
    its sessions call, and the environment the engine is configured by.
    Declared by the plugin, never guessed from a name.
    """
    from multivac_rsi.harness_engine import harness_engines
    engine = harness_engines().get(str(engine_name).strip().lower())
    if engine is None:
        raise ObservationError("unknown evaluated-session engine " + safe_name(engine_name))
    return RoleBinding(INNER_MODEL, EngineCapability.of(engine, environment),
                       ModelCapability.of(driver, driver_models, transport))


def _why_not(binding, modality) -> str:
    """Both halves, named, and which one is missing ``modality``."""
    engine, model = binding.engine, binding.model
    text = "engine %s accepts %s" % (safe_name(engine.name), ", ".join(engine.modalities))
    if modality not in engine.modalities:
        text += (" (as configured: %s)" % engine.image_removed_by if modality == "image" and engine.image_removed_by
                 else " (it has no tool that shows the model %s)" % modality)
    text += "; model %s over %s accepts %s" % (safe_name(model.model), model.protocol, ", ".join(model.modalities))
    if modality not in model.modalities:
        if modality == "image" and not model.image_declared:
            text += (" (its driver does not declare image_input: agent.driver.image_input)"
                     if binding.role == OUTER_AGENT else
                     " (the evaluated session's driver does not declare image_input)")
        elif modality == "image" and model.protocol + ".image_input" in model.rejects:
            text += " (observation.driver_models: it rejects %s.image_input)" % model.protocol
        elif model.bound_modalities is not None:
            text += (" (its request bound %s admits only %s for this driver)"
                     % (safe_name(model.bound), ", ".join(model.bound_modalities)))
        elif modality != "image":
            text += " (the platform driver interface does not currently declare %s input)" % modality
    return text


def check_binding(binding: RoleBinding, channels) -> dict:
    """Refuse what ``binding`` cannot receive; return what was checked.

    A required channel whose modality the pair does not accept is refused, as
    is any request feature the engine sends that a declaration says the model
    rejects on this protocol. An optional channel the pair cannot receive is
    reported, not refused: the package said it can do without.
    """
    engine, model = binding.engine, binding.model
    for feature in engine.request_features:
        rejected = model.protocol + "." + feature
        if rejected in model.rejects:
            raise CapabilityRefusal(
                "observation preflight: role %s cannot reach its model: engine %s sends %s over %s, "
                "and model %s rejects %s (observation.driver_models). Choose an engine that speaks "
                "another protocol to this model, or another model."
                % (binding.role, safe_name(engine.name), feature.replace("_", " "), model.protocol,
                   safe_name(model.model), rejected),
                role=binding.role, engine=engine.name, model=model.model, feature=rejected)
    unreceivable = []
    for channel in channels:
        if channel["modality"] in binding.accepts:
            continue
        if channel["modality"] == "image" and engine.image_removed_by:
            raise CapabilityRefusal(
                "observation preflight: role %s cannot receive channel %s (image): engine %s as configured has "
                "no image tool: %s. Select a configuration that keeps the image tool, or leave the channel out."
                % (binding.role, channel["id"], safe_name(engine.name), engine.image_removed_by),
                role=binding.role, engine=engine.name, model=model.model, channel=channel["id"],
                modality=channel["modality"])
        if channel["required"]:
            hint = (" -- for an image, a vision model whose driver declares image_input, with the bound's "
                    "image_tokens_per_image" if channel["modality"] == "image" else "")
            raise CapabilityRefusal(
                "observation preflight: role %s cannot receive required channel %s (%s): %s. "
                "Run it with an engine and model that both accept %s%s."
                % (binding.role, channel["id"], channel["modality"], _why_not(binding, channel["modality"]),
                   channel["modality"], hint),
                role=binding.role, engine=engine.name, model=model.model, channel=channel["id"],
                modality=channel["modality"])
        unreceivable.append(channel["id"])
    report = {"checked": True, "engine": engine.name, "model": model.model, "protocol": model.protocol,
              "accepts": list(binding.accepts), "unreceivable_optional": unreceivable,
              "rejects": list(model.rejects)}
    if engine.image_removed_by:
        report["image_tool_removed_by"] = engine.image_removed_by
    return report


def preflight(plan, bindings: Mapping) -> dict:
    """Check every role of ``plan`` against its binding; a role with none is recorded unchecked.

    The ``inner_model`` role is bound by whoever calls the model under test.
    A benchmark adapter plugin (``step_request``) declares no binding, so its
    channels are recorded and not checked. A ``session_inline`` channel is
    delivered by the platform to the sessions an evaluation plugin declares
    (:func:`evaluated_session_binding`). Every such channel in the plan is
    given to those sessions, so each one is checked as required, whatever the
    package marks: an optional channel is one a run may drop, not one a session
    may silently fail to see. A required ``session_inline`` channel with no
    declared session is refused, because nothing could say whether the model
    that solves the instance sees it.
    """
    from multivac_rsi.observation.delivery import SESSION_INLINE
    report = {}
    for role in plan.roles():
        channels = plan.channels(role)
        binding = bindings.get(role)
        if binding is not None:
            if role == INNER_MODEL:
                channels = [dict(c, required=True) if c.get("delivery") == SESSION_INLINE else c for c in channels]
            report[role] = check_binding(binding, channels)
        elif any(c.get("delivery") == SESSION_INLINE and c["required"] for c in channels):
            first = next(c["id"] for c in channels if c.get("delivery") == SESSION_INLINE and c["required"])
            raise CapabilityRefusal(
                "observation preflight: role %s receives channel %s by session_inline, and the evaluation "
                "plugin declares no evaluated session (engine and driver) to check it against. Select an "
                "evaluation plugin that runs the sessions itself and declares them." % (role, first),
                role=role, engine="", model="", channel=first)
        elif channels:
            report[role] = {"checked": False, "reason": (
                "no evaluation plugin declares the sessions these optional channels would reach"
                if any(c.get("delivery") == SESSION_INLINE for c in channels) else
                "delivered by the benchmark adapter plugin, which declares no model binding"
                if role == INNER_MODEL else "no binding for this role")}
    return report
