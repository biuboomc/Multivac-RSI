"""A run whose services are the Agent's only way in has to permit that role.

``configured_service_only_roles`` refuses a run whose ``service_only_roles``
are not Agent-requestable, or have no configured service. It runs inside
``Host.create``, which no ``--check-only`` path builds, so a configuration that
fails it passes every check and is refused at startup -- after the controller is
up and the launch is recorded, which is where the WildClaw acceptance run met
it on 2026-11-23.

The rule is a pair, and that is why half of it is easy to miss: the package
says which roles the Agent may request, the run says which of those it may
reach only through a Host-issued service. A weights run adds ``train`` to the
second; if the package it borrows declares ``agent_requestable ["worker"]``,
because its other variants need nothing else, the first half is missing and
nothing says so until the run starts.

This sweep says it for every shipped configured run. The two inclusions are
checked by the platform's own functions, and the thing they read is a real
``TaskSpec`` with the run's overrides applied to it -- not the two files
compared side by side.
"""
import dataclasses
import json
from pathlib import Path

import pytest

from multivac_rsi.compute.service_scope import (configured_service_only_roles,
                                                configured_service_roles)
from multivac_rsi.spec import TaskSpec
from multivac_rsi.task_setups import configured

ROOT = Path(__file__).parents[1]
CONFIGS = ROOT / "examples/run_configs"


def _configured_runs():
    """Every example whose task setup is ``configured`` and declares service-only roles.

    Either file may declare them, so the package is read too: a package with
    ``extra.service_only_roles`` and a run that overrides neither key is in
    scope exactly like a run that names them itself.
    """
    out = []
    for path in sorted(CONFIGS.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        setup = raw.get("task_setup") or {}
        if setup.get("plugin") != "configured" or not isinstance(raw.get("package"), str):
            continue
        spec_path = (CONFIGS / raw["package"] / "task_spec.json").resolve()
        if not spec_path.is_file():
            continue
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        overrides = (setup.get("options") or {}).get("overrides") or {}
        declared = overrides.get("service_only_roles",
                                 (spec.get("extra") or {}).get("service_only_roles") or [])
        if declared:
            out.append((path.name, spec_path, overrides))
    return out


SHIPPED = _configured_runs()


def test_the_sweep_reaches_the_runs_that_have_service_only_roles():
    """A filter that stops matching must fail here rather than pass by reading nothing."""
    names = [name for name, _, _ in SHIPPED]
    # Fourteen on the trunk this branch sits on, seventeen here: the mu-Bench
    # package's own lower run, the acceptance lane's copy of it and the timing
    # pilot each reach a training service through a service-only role, so
    # dropping this branch takes the count back to 14.
    assert len(names) == 17, names
    # The shapes the rule exists for: a weights run, a harness run that trains,
    # an inference-library comparison, and the three runs whose own
    # configurations were found wanting by this sweep.
    for name in ("rsibench_aime26_weights_27b_self.json", "self_weights_gpqa.json",
                 "val_aime26_two_inference_libraries.json", "self_osworld_weights_27b.json",
                 "wildclawbench_openclaw_weights_27b.json",
                 "mu_bench_minicpmo45_base.json",
                 "mu_bench_minicpmo45_weights_accept.json"):
        assert name in names, (name, names)


def test_the_two_keys_this_sweep_resolves_are_the_ones_the_access_path_applies():
    """Why reading the two files is reading what the run will use.

    ``access_overrides`` applies ``_ACCESS[:3]`` for either caller, and those
    three are ``roles``, ``agent_requestable`` and ``service_only_roles``. So a
    run that names either key replaces the package's value, which is what
    ``_effective`` below does -- and if that ever stops being true, this fails
    rather than the sweep passing on a resolution nobody applies.
    """
    assert configured._ACCESS[:3] == ("roles", "agent_requestable", "service_only_roles")


def _effective(spec_path, overrides):
    """The spec a Host would read: the package's, with the run's two keys applied."""
    spec = TaskSpec.load(spec_path)
    extra = dict(spec.extra)
    if "service_only_roles" in overrides:
        extra["service_only_roles"] = list(overrides["service_only_roles"])
    requestable = (tuple(overrides["agent_requestable"]) if "agent_requestable" in overrides
                   else tuple(spec.agent_requestable))
    return dataclasses.replace(spec, agent_requestable=requestable, extra=extra)


@pytest.mark.parametrize("name, spec_path, overrides", SHIPPED,
                         ids=[name for name, _, _ in SHIPPED])
def test_every_service_only_role_is_agent_requestable(name, spec_path, overrides):
    prepared = _effective(spec_path, overrides)
    services = configured_service_roles(prepared)
    # Raises "service_only_roles must be distinct Agent-requestable roles with
    # configured services" -- the refusal this sweep exists to move earlier.
    roles = configured_service_only_roles(prepared, services)
    assert roles, name
    assert set(roles) <= set(prepared.agent_requestable), (
        name, sorted(str(role) for role in roles), list(prepared.agent_requestable))
