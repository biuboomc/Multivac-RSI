"""The Agent may request every role the run's research services lease for it.

pkasmoke07-20261129a's training was refused with "agent may not request role
train": the pKa weights config configures a training service, and its package
lets the Agent request ``worker`` only. The gateway refuses an Agent lease for
a role outside ``agent_requestable``, and a research service leases for the
Agent, so a run whose services name a role the Agent may not request cannot use
them. This widens what the Agent may lease in the two weights configs that had
it wrong, as the OSWorld and WildClaw weights configs already declare.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _example_configs():
    for path in sorted((ROOT / "examples" / "run_configs").glob("*.json")):
        yield path, json.loads(path.read_text(encoding="utf-8"))


# -- the Agent may request what the run's research services lease ----------------------

#: ``multivac_rsi.compute.service_scope.configured_service_roles``: the role each
#: research service leases for the Agent, which the gateway refuses unless the
#: Agent may request it ("agent may not request role train" ended
#: pkasmoke07-20261129a's training).
SERVICE_ROLES = {"training": "train", "inference": "infer"}


def _requestable(path, raw):
    options = raw["task_setup"]["options"]
    override = (options.get("overrides") or {}).get("agent_requestable")
    if override is not None:
        return set(override)
    spec = json.loads((path.parent / raw["package"] / "task_spec.json").read_text(encoding="utf-8"))
    return set(spec.get("agent_requestable", ["worker", "train", "infer", "env"]))


def test_every_research_service_leases_a_role_the_agent_may_request():
    from multivac_rsi.compute.lease import Role
    from multivac_rsi.compute.service_scope import configured_service_roles
    from types import SimpleNamespace
    platform = configured_service_roles(SimpleNamespace(extra={}, agent_requestable=frozenset()))
    assert {name: platform[role][0].value for name, role in SERVICE_ROLES.items()} == SERVICE_ROLES
    assert Role.TRAIN.value == "train"
    checked, missing = [], {}
    for path, raw in _example_configs():
        options = (raw.get("task_setup") or {}).get("options") or {}
        services = options.get("research_services") or ()
        if not services:
            continue
        checked.append(path.name)
        needed = {SERVICE_ROLES[name] for name in services}
        lacking = needed - _requestable(path, raw)
        if lacking:
            missing[path.name] = sorted(lacking)
    assert {"aisle_pka_estimation_self_weights.json", "self_osworld_weights_27b.json",
            "wildclawbench_openclaw_weights_27b.json"} <= set(checked)
    assert missing == {}


def test_the_pka_weights_agent_may_request_training():
    path = ROOT / "examples" / "run_configs" / "aisle_pka_estimation_self_weights.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["task_setup"]["options"]["overrides"]["agent_requestable"] == ["worker", "train"]
