"""A run's ``observation:`` section and the plan it resolves to.

The task package gives the defaults: every channel it declares goes to that
channel's role, and every source a role may read (its ``visible_to``) is in
that role's visible set. A run configuration may narrow both and choose a
stepped channel's history inside the package's ceiling::

    "observation": {
      "roles": {
        "outer_agent": {"channels": {"dev_images": {}}, "visible": ["dev_images"]},
        "inner_model": {"channels": {"screen": {"keep_last": 1}}}
      },
      "driver_models": {"<model glob>": {"rejects": ["chat_completions.system_message"]}}
    }

What a run may not do, and is refused for:

* name a channel or source the package does not declare, or give a role a
  channel of another role;
* drop a channel the package marks ``required``;
* put a source in a role's visible set that the package does not let that role
  read (the package's ``visible_to`` is the ceiling), or leave out a source
  one of the role's channels reads;
* set a channel's history both here and in the task setup's
  ``agent.observations.history``.

Sealed material (``agent.observations.sealed``) is outside every visible set
whatever the plan says; it is checked by content when the stage is indexed.

The resolved plan has a digest over everything that decides what a role
perceives -- channels with their sources, transform, delivery and budget, the
visible sets, the sealed references -- and nothing about who receives it, so
two runs whose observation differs never share a digest and two runs whose
observation is the same always do.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Mapping

from multivac_rsi.observation.capabilities import parse_driver_models
from multivac_rsi.observation.channels import SCHEMA, choose_keep_last
from multivac_rsi.observation.delivery import WORKSPACE_FILE
from multivac_rsi.observation.errors import ObservationError
from multivac_rsi.observation.roles import INNER_MODEL, OUTER_AGENT, ROLES
from multivac_rsi.observation.sources import ID, WORKSPACE_FILES
from multivac_rsi.observation.transforms import AGENT_SCRIPT

PLAN_SCHEMA = "multivac_rsi.observation_plan.v1"
RECORD_SCHEMA = "multivac_rsi.observation_record.v1"
RECEIPT_SCHEMA = "multivac_rsi.observation_receipt.v1"
#: Where a run records its resolved plan, beside ``run_config.json``.
RECORD_PATH = "control/observation.json"
#: The file beside an evaluation receipt that carries the digest.
RECEIPT_FILE = "observation.json"

_SECTION_FIELDS = {"roles", "driver_models"}
_ROLE_FIELDS = {"channels", "visible", "declines"}
_CHANNEL_CHOICES = {"keep_last"}


def _ids(raw, label):
    if not isinstance(raw, list) or len(set(map(str, raw))) != len(raw) or any(
            not isinstance(item, str) or not ID.fullmatch(item) for item in raw):
        raise ObservationError(label + " lists distinct channel or source ids")
    return list(raw)


def parse_run_section(raw) -> dict:
    """Validate a run configuration's ``observation`` section; returns it normalised."""
    if not isinstance(raw, Mapping):
        raise ObservationError("observation must be an object")
    unknown = set(raw) - _SECTION_FIELDS
    if unknown:
        raise ObservationError("observation has unknown fields: " + ", ".join(sorted(unknown))
                               + " (it holds roles and driver_models)")
    roles = raw.get("roles", {})
    if not isinstance(roles, Mapping):
        raise ObservationError("observation.roles maps a role to {channels, visible}")
    out = {"roles": {}}
    for role, section in roles.items():
        label = "observation.roles." + str(role)
        if role not in ROLES:
            raise ObservationError("observation.roles names %r; the roles are %s" % (role, ", ".join(ROLES)))
        if not isinstance(section, Mapping) or set(section) - _ROLE_FIELDS:
            raise ObservationError(label + " is {channels?, visible?}")
        parsed = {}
        if "channels" in section:
            channels = section["channels"]
            if isinstance(channels, list):
                channels = {name: {} for name in _ids(channels, label + ".channels")}
            if not isinstance(channels, Mapping):
                raise ObservationError(label + ".channels lists channel ids or maps them to {keep_last}")
            parsed["channels"] = {}
            for name, choice in channels.items():
                if not isinstance(name, str) or not ID.fullmatch(name):
                    raise ObservationError(label + ".channels keys are channel ids")
                if not isinstance(choice, Mapping) or set(choice) - _CHANNEL_CHOICES:
                    raise ObservationError("%s.channels.%s is {keep_last?}" % (label, name))
                parsed["channels"][name] = dict(choice)
        if "declines" in section:
            parsed["declines"] = _ids(section["declines"], label + ".declines")
        if "visible" in section:
            parsed["visible"] = _ids(section["visible"], label + ".visible")
        out["roles"][role] = parsed
    if "driver_models" in raw:
        out["driver_models"] = parse_driver_models(raw["driver_models"])
    return out


def digest_of(resolved: Mapping) -> str:
    text = json.dumps(resolved, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ObservationPlan:
    """What each role perceives in one run, resolved and digested."""

    resolved: Mapping
    sources: Mapping = field(default_factory=dict)

    @property
    def declared(self) -> bool:
        return bool(self.resolved)

    @property
    def digest(self) -> str | None:
        return digest_of(self.resolved) if self.resolved else None

    def roles(self) -> tuple:
        return ROLES

    def channels(self, role) -> list:
        return list(((self.resolved.get("roles") or {}).get(role) or {}).get("channels") or [])

    def visible(self, role) -> list:
        return list(((self.resolved.get("roles") or {}).get(role) or {}).get("visible") or [])

    def declines(self, role) -> list:
        """The channels this role was declared not to receive, required ones included."""
        return list(((self.resolved.get("roles") or {}).get(role) or {}).get("declines") or [])

    def derived_channels(self, role=OUTER_AGENT) -> list:
        """The channels the Agent defined at run time (transform ``agent_script``)."""
        return [c for c in self.channels(role) if (c.get("transform") or {}).get("plugin") == AGENT_SCRIPT]

    def with_derived(self, channels) -> "ObservationPlan":
        """This plan with ``channels`` as the outer Agent's derived channels, replacing earlier ones.

        The package's channels, the visible sets and the sealed references are
        unchanged; the digest changes because the channel list does.
        """
        if not self.resolved:
            raise ObservationError("a run with no observation plan has no channels to derive from")
        resolved = json.loads(json.dumps(self.resolved))
        role = resolved["roles"][OUTER_AGENT]
        kept = [c for c in role["channels"] if (c.get("transform") or {}).get("plugin") != AGENT_SCRIPT]
        role["channels"] = kept + [json.loads(json.dumps(c)) for c in channels]
        return ObservationPlan(resolved, self.sources)

    def role_declaration(self, role=OUTER_AGENT) -> dict:
        """The role's channels in the declaration shape :func:`index_observations` reads."""
        return {"schema_version": SCHEMA, "channels": self.channels(role)}

    def hidden_workspace_sources(self, role=OUTER_AGENT) -> list:
        """``(source, globs)`` for each declared workspace source outside ``role``'s visible set."""
        visible = set(self.visible(role))
        return [(source["id"], list(source["paths"])) for source in self.sources.values()
                if source["origin"] == WORKSPACE_FILES and source["id"] not in visible]

    def feeds_evaluation(self) -> bool:
        """True when a channel feeds the thing an evaluation scores: the model under test."""
        return bool(self.channels(INNER_MODEL))

    def receipt_stamp(self) -> dict:
        """What an evaluation receipt records when a channel feeds the evaluated thing."""
        return {"schema_version": RECEIPT_SCHEMA, "digest": self.digest,
                "channels": {role: [c["id"] for c in self.channels(role)] for role in ROLES}}

    def summary(self) -> dict:
        out = {"digest": self.digest,
               "channels": {role: [c["id"] for c in self.channels(role)] for role in ROLES},
               "visible": {role: self.visible(role) for role in ROLES}}
        declined = {role: self.declines(role) for role in ROLES if self.declines(role)}
        if declined:
            # Only when a run declined something: a run that declined nothing
            # keeps the journal row it had before this field existed. A
            # declined required channel is a run saying a role does not get
            # what its package calls essential, which an audit must see.
            out["declines"] = declined
        return out


def resolve_plan(declaration, section=None, *, legacy=None, sealed=()) -> ObservationPlan:
    """The package's declaration with a run's choices applied.

    ``section`` is a parsed ``observation`` section; ``legacy`` the task
    setup's ``agent.observations`` (``history``); ``sealed`` its sealed
    references, recorded as given. Returns an empty plan when the package
    declares nothing and the run chooses nothing.
    """
    section = dict(section or {})
    roles_section = dict(section.get("roles") or {})
    history = dict((legacy or {}).get("history") or {})
    if declaration is None:
        chosen = [role for role, item in roles_section.items()
                  if item.get("channels") or item.get("visible") or item.get("declines")]
        if chosen:
            raise ObservationError("observation.roles.%s names channels or sources but the task package "
                                   "declares no observations" % chosen[0])
        return ObservationPlan({})
    sources = {item["id"]: item for item in declaration.get("sources") or ()}
    by_id = {item["id"]: item for item in declaration["channels"]}
    unknown = set(history) - set(by_id)
    if unknown:
        raise ObservationError("agent.observations.history names undeclared channels: "
                               + ", ".join(sorted(unknown)))
    resolved_roles = {}
    for role in ROLES:
        label = "observation.roles." + role
        chosen = roles_section.get(role, {})
        defaults = [item for item in declaration["channels"] if item.get("role", OUTER_AGENT) == role]
        # A run may decline a channel by name, a required one included. Leaving
        # a required channel out of ``channels`` silently stays refused: the
        # package marked it essential, so dropping it is a decision the run has
        # to state, and the resolved plan records which channels were declined.
        declines = sorted(set(chosen.get("declines") or ()))
        for name in declines:
            if name not in by_id:
                raise ObservationError("%s.declines names %s, which the task package does not declare"
                                       % (label, name))
            if by_id[name].get("role", OUTER_AGENT) != role:
                raise ObservationError("%s.declines names %s, a channel of %s"
                                       % (label, name, by_id[name].get("role", OUTER_AGENT)))
            if role == INNER_MODEL and by_id[name]["required"]:
                # The Agent's own channels are the Agent's to refuse. The model
                # under test does not configure itself: its channel is
                # delivered by the benchmark's adapter, which this field cannot
                # reach, so declining it would hide the capability check and
                # drop the receipt stamp while the images still arrive.
                raise ObservationError("%s.declines names %s, a required channel of the evaluated model: its "
                                       "adapter delivers it whatever this says, so declining it would only "
                                       "hide the check" % (label, name))
        picks = chosen.get("channels")
        if picks is None:
            picked = {item["id"]: {} for item in defaults if item["id"] not in declines}
        else:
            both = [name for name in picks if name in declines]
            if both:
                raise ObservationError("%s names %s in both channels and declines" % (label, both[0]))
            for name in picks:
                if name not in by_id:
                    raise ObservationError("%s.channels names %s, which the task package does not declare"
                                           % (label, name))
                if by_id[name].get("role", OUTER_AGENT) != role:
                    raise ObservationError("%s.channels names %s, a channel of %s"
                                           % (label, name, by_id[name].get("role", OUTER_AGENT)))
            dropped = [item["id"] for item in defaults
                       if item["id"] not in picks and item["required"] and item["id"] not in declines]
            if dropped:
                raise ObservationError("%s.channels leaves out %s, which the task package marks required"
                                       % (label, dropped[0]))
            picked = dict(picks)
        channels = []
        for item in defaults:  # declaration order, whatever order the run named them in
            if item["id"] not in picked:
                continue
            channel = dict(item, history=dict(item["history"]))
            keep = picked[item["id"]].get("keep_last")
            if item["id"] in history:
                if keep is not None:
                    raise ObservationError("channel %s has its history set twice: in %s.channels and in "
                                           "agent.observations.history" % (item["id"], label))
                keep, where = history[item["id"]], "agent.observations.history." + item["id"]
            else:
                where = "%s.channels.%s.keep_last" % (label, item["id"])
            if keep is not None:
                channel = choose_keep_last(channel, keep, where)
            channels.append(channel)
        ceiling = [name for name, source in sources.items() if role in source["visible_to"]]
        visible = chosen.get("visible")
        if visible is None:
            visible = ceiling
        else:
            beyond = [name for name in visible if name not in ceiling]
            if beyond:
                raise ObservationError("%s.visible names %s, which the task package does not let %s read"
                                       % (label, beyond[0], role))
            visible = [name for name in ceiling if name in visible]
        if declines:
            # A declined channel takes its sources out of the role's visible
            # set, unless a channel the role still receives reads them. Leaving
            # them visible said the role may read the files of a channel it was
            # just refused, and index_observations' hidden-source check reads
            # exactly this set.
            kept = {name for channel in channels for name in (channel.get("sources") or (channel["id"],))}
            gone = {name for cid in declines
                    for name in (by_id[cid].get("sources") or (cid,))} - kept
            visible = [name for name in visible if name not in gone]
        for channel in channels:
            for name in channel.get("sources") or (channel["id"],):
                if name not in visible:
                    raise ObservationError("channel %s reads source %s, which is outside %s's visible set"
                                           % (channel["id"], name, role))
        resolved_roles[role] = {"channels": channels, "visible": visible}
        if declines:
            # Only when a run declined something, so a plan that declines
            # nothing keeps the digest it had before this field existed.
            resolved_roles[role]["declines"] = declines
    resolved = {"schema_version": PLAN_SCHEMA, "roles": resolved_roles,
                "sources": [sources[name] for name in sorted(sources)], "sealed": list(sealed)}
    return ObservationPlan(resolved, sources)


def receipt_record(plan: ObservationPlan, attempt_id: str) -> dict:
    return {**plan.receipt_stamp(), "attempt_id": attempt_id}


def run_record(plan: ObservationPlan, capabilities: Mapping) -> dict:
    """``control/observation.json``: the resolved plan, its digest and what the preflight checked."""
    return {"schema_version": RECORD_SCHEMA, "digest": plan.digest, "plan": plan.resolved,
            "capabilities": dict(capabilities)}


__all__ = ["ObservationPlan", "parse_run_section", "resolve_plan", "digest_of", "run_record", "receipt_record",
           "PLAN_SCHEMA", "RECORD_PATH", "RECEIPT_FILE", "WORKSPACE_FILE"]
