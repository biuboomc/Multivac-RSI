"""One run-level placement every rjob-backed unit inherits: unit > run > site default."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.child_runs import merge_overlay
from multivac_rsi.compute.backend import BackendError
from multivac_rsi.placement import apply_placement, lower_patch
from multivac_rsi_runtime_rjob.deployment import (CARDED_FALLBACK, ZERO_CARD_ONLY, carded_fallback,
                                                  device_defaults, parse_placement)
from multivac_rsi.run_config import RunConfig
from test_launch_example import ROOT, launcher, site
from test_run_config import setup_config

FRAGMENTS = ROOT / "examples/config_fragments"


def unit(backend="rjob", **options):
    return {"backend": backend, "options": options}


def config_with_units(**placement):
    raw = {
        "schema_version": "multivac_rsi.run_config.v1",
        "compute": unit(job_prefix="agent"),
        "task_setup": {"plugin": "configured", "options": {"evaluation": {"plugin": "x", "options": {
            "evaluator_compute": unit(job_prefix="eval", charged_group="unit-pool"),
            "container_compute": unit("rjob-container", privileged=True),
            "local_compute": unit("local", root="/tmp/u"),
        }}}},
    }
    if placement:
        raw["placement"] = placement
    return raw


def evaluation(raw):
    return raw["task_setup"]["options"]["evaluation"]["options"]


def test_every_rjob_backed_unit_inherits_what_it_leaves_unsaid():
    placed = apply_placement(config_with_units(charged_group="run-pool", namespace="ns",
                                               avoid_nodes="node-a,node-b"))
    options = evaluation(placed)
    assert placed["compute"]["options"]["charged_group"] == "run-pool"
    assert placed["compute"]["options"]["namespace"] == "ns"
    assert placed["compute"]["options"]["extra_submit_args"] == ["--negative-tags=node-a,node-b"]
    # A unit's own value beats the run's, and a pool is one choice: a unit that
    # names its own group does not pick up the run's namespace.
    assert options["evaluator_compute"]["options"]["charged_group"] == "unit-pool"
    assert "namespace" not in options["evaluator_compute"]["options"]
    assert options["evaluator_compute"]["options"]["extra_submit_args"] == ["--negative-tags=node-a,node-b"]
    # An rjob device is an rjob unit; a local unit takes no placement.
    assert options["container_compute"]["options"]["namespace"] == "ns"
    assert options["local_compute"]["options"] == {"root": "/tmp/u"}


def test_a_unit_that_names_its_own_negative_tags_keeps_them():
    raw = config_with_units(avoid_nodes="node-a")
    raw["compute"]["options"]["extra_submit_args"] = ["--negative-tags=node-z", "--foo"]
    evaluation(raw)["evaluator_compute"]["options"]["extra_submit_args"] = ["--foo"]
    placed = apply_placement(raw)
    assert placed["compute"]["options"]["extra_submit_args"] == ["--negative-tags=node-z", "--foo"]
    assert evaluation(placed)["evaluator_compute"]["options"]["extra_submit_args"] == [
        "--foo", "--negative-tags=node-a"]


def test_applying_twice_changes_nothing_and_no_placement_changes_nothing():
    raw = config_with_units(charged_group="run-pool", avoid_nodes=["node-a", "node-b"])
    once = apply_placement(raw)
    assert apply_placement(once) == once
    assert once["placement"]["avoid_nodes"] == "node-a,node-b"
    bare = config_with_units()
    assert apply_placement(bare) == bare


def test_an_inline_lower_run_inherits_under_its_own_placement():
    lower = {"schema_version": "multivac_rsi.run_config.v1", "placement": {"namespace": "lower-ns"},
             "compute": unit(), "task_setup": {"options": {"evaluation": {"options": {
                 "evaluator_compute": unit()}}}}}
    raw = config_with_units(charged_group="run-pool", namespace="top-ns")
    evaluation(raw)["base_config"] = lower
    evaluation(raw)["base_patch"] = [{"compute": unit(job_prefix="patched")}]
    placed = apply_placement(raw)
    child = evaluation(placed)["base_config"]
    assert child["placement"] == {"charged_group": "run-pool", "namespace": "lower-ns"}
    for options in (child["compute"]["options"],
                    child["task_setup"]["options"]["evaluation"]["options"]["evaluator_compute"]["options"]):
        assert options == {"charged_group": "run-pool", "namespace": "lower-ns",
                           ZERO_CARD_ONLY: {"charged_group": "run-pool", "namespace": "lower-ns"}}
    # A merge patch is not a unit; it inherits when the run it patches loads.
    assert evaluation(placed)["base_patch"] == [{"compute": unit(job_prefix="patched")}]


def test_a_lower_run_named_by_path_gets_the_placement_as_a_patch():
    assert lower_patch({"charged_group": "run-pool", "namespace": "top"}, {"placement": {"namespace": "own"}}) == [
        {"placement": {"charged_group": "run-pool", "namespace": "own"}}]
    assert lower_patch({}, {}) == []


def test_the_layer_hands_its_placement_to_a_base_run_named_by_path(tmp_path):
    from multivac_rsi.task_evaluations.layer import LayerEvaluation
    base = tmp_path / "base.json"
    base.write_text(json.dumps({"placement": {"namespace": "own"}}), encoding="utf-8")
    layer = LayerEvaluation.__new__(LayerEvaluation)
    layer.base_config, layer.base_patch = str(base), {"agent": {"timeout_s": 5}}
    host = SimpleNamespace(run_config=SimpleNamespace(placement={"charged_group": "run-pool"}))
    assert layer._with_placement(host) == [{"placement": {"charged_group": "run-pool", "namespace": "own"}},
                                           {"agent": {"timeout_s": 5}}]
    layer.base_config = {"placement": {}}
    assert layer._with_placement(host) == {"agent": {"timeout_s": 5}}
    assert layer._with_placement(SimpleNamespace(run_config=None)) == {"agent": {"timeout_s": 5}}


@pytest.mark.parametrize("bad", [{"pool": "x"}, {"namespace": ""}, {"namespace": 3},
                                 {"avoid_node_tag": "node"}, {"avoid_nodes": []}, "pool"])
def test_a_placement_it_cannot_apply_is_refused(bad):
    with pytest.raises(ValueError):
        parse_placement(bad)


def test_run_config_applies_and_records_the_placement(tmp_path):
    path, raw = setup_config(tmp_path)
    raw["compute"] = unit(job_prefix="agent", namespace="unit-ns")
    raw["placement"] = {"namespace": "run-ns", "charged_group": "run-pool"}
    path.write_text(json.dumps(raw), encoding="utf-8")
    config = RunConfig.load(path)
    assert dict(config.backend_options) == {"job_prefix": "agent", "namespace": "unit-ns"}
    assert config.to_dict()["placement"] == raw["placement"]
    raw["placement"] = {"pool": "x"}
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="placement has unknown fields"):
        RunConfig.load(path)


def test_launch_binds_unit_then_run_placement_then_site_default(tmp_path):
    """The site's rjob values fill only what the unit and the run's placement leave unsaid."""
    module = launcher()
    profile = site(tmp_path)
    plain = module.derive_launch(profile, ROOT, "val_epfl6_single_pi", "run-a")
    pooled = module.derive_launch(profile, ROOT, "val_epfl6_single_pi", "run-b",
                                  patches=["rjob_avoid_nodes", "rjob_avoid_failed_nodes"])
    for config in (plain, pooled):
        evaluator = evaluation(config)["evaluator_compute"]["options"]
        for options in (config["compute"]["options"], evaluator):
            # run placement over the site's own rjob_charged_group and rjob_ssh_namespace
            assert options["charged_group"] == profile["values"]["cpu_charged_group"]
            assert options["ssh_namespace"] == profile["values"]["cpu_namespace"]
            # the site default where neither said anything
            assert options["ssh_gateway"] == profile["rjob_ssh_gateway"]
    for options in (pooled["compute"]["options"], evaluation(pooled)["evaluator_compute"]["options"]):
        assert options["extra_submit_args"] == ["--negative-tags=" + profile["values"]["rjob_avoid_nodes"]]
        assert options["avoid_node_tag"] == "node/{node}"


def test_a_placement_fragment_reaches_a_layer_stacks_lower_run(tmp_path):
    """rjob_avoid_nodes_layer existed because the base run did not inherit; now it does."""
    module = launcher()
    profile = site(tmp_path)
    config = module.derive_launch(profile, ROOT, "layered_epfl_lut6_synthesis", "run-l", patches=["rjob_avoid_nodes"])
    lower = evaluation(config)["base_config"]
    flag = ["--negative-tags=" + profile["values"]["rjob_avoid_nodes"]]
    assert config["compute"]["options"]["extra_submit_args"] == flag
    assert lower["compute"]["options"]["extra_submit_args"] == flag
    assert evaluation(lower)["evaluator_compute"]["options"]["extra_submit_args"] == flag


#: A committed configuration with a compute section of its own for the evaluation:
#: a CPU solver task, whose solver and checker leases hold no card either.
TWO_UNIT_EXAMPLE = ROOT / "examples/run_configs/iea37_wind_layout_configured.json"


def _charged_groups(raw: dict) -> dict:
    """What each rjob-backed unit of this configuration would be billed to."""
    placed = apply_placement(json.loads(json.dumps(raw)))
    return {"run": placed["compute"]["options"].get("charged_group"),
            "evaluator": evaluation(placed)["evaluator_compute"]["options"].get("charged_group")}


def test_the_zero_card_quota_fragment_reaches_the_evaluation_leases_too():
    """The level a quota target is written at, with the old level as the control arm.

    ``compute_zero_card_cpu_quota`` used to write its six fields as options of the
    run's own ``compute``. That reaches one compute section, so on this example --
    which has an ``evaluator_compute`` of its own -- the solver and the checker
    leases kept the site default and queued, while the fragment's name said 0-card
    leases had been routed. Measured on a real launch: 25 minutes queued.

    So the fragment is a run-level ``placement`` now, and this test is two arms,
    because an assertion only about the first arm would pass just as well on the
    old shape for the run's own lease. The control arm is the old shape, built
    here from the same six fields, and it has to **disagree** about the evaluator:
    if it ever agrees, this test has stopped telling the two levels apart.
    """
    fragment = json.loads((FRAGMENTS / "compute_zero_card_cpu_quota.json").read_text(encoding="utf-8"))
    assert list(fragment) == ["placement"], "this test is about the level this fragment writes at"
    cpu_pool = fragment["placement"]["charged_group"]
    base = json.loads(TWO_UNIT_EXAMPLE.read_text(encoding="utf-8"))
    before = _charged_groups(base)
    assert before == {"run": None, "evaluator": None}, (
        "the example is supposed to name no quota target of its own, so that what this"
        " test sees comes from the fragment: %r" % (before,))

    reached = _charged_groups(merge_overlay(base, fragment))
    assert reached == {"run": cpu_pool, "evaluator": cpu_pool}, (
        "a run-level placement is supposed to reach every rjob-backed unit: %r" % (reached,))

    # The control arm: the same fields one level down, which is what this was.
    old_shape = {"compute": {"options": dict(fragment["placement"])}}
    unreached = _charged_groups(merge_overlay(base, old_shape))
    assert unreached["run"] == cpu_pool, "the old shape did reach the run's own lease"
    assert unreached["evaluator"] is None, (
        "the control arm reached the evaluator too, so this test cannot tell a run-level"
        " placement from a compute option and proves nothing: %r" % (unreached,))


def test_the_placement_fragments_say_placement_only():
    for name in ("rjob_avoid_nodes", "rjob_avoid_failed_nodes", "rjob_cpu_shared_pool",
                 "compute_zero_card_cpu_quota"):
        fragment = json.loads((FRAGMENTS / f"{name}.json").read_text(encoding="utf-8"))
        assert list(fragment) == ["placement"], name
        parse_placement(fragment["placement"])


# -- a run's pool is split by card count: a GPU unit is never moved into a CPU pool --

def find_unit(value, name):
    if isinstance(value, dict):
        if isinstance(value.get(name), dict) and "backend" in value[name]:
            return value[name]
        for item in value.values():
            found = find_unit(item, name)
            if found is not None:
                return found
    elif isinstance(value, list):
        for item in value:
            found = find_unit(item, name)
            if found is not None:
                return found
    return None


def quota_target(options, gpu, tmp_path):
    """Where the rjob device itself would bill a lease of ``gpu`` cards for this unit."""
    from multivac_rsi_runtime_rjob.rjob_rlaunch import RjobRlaunchBackend
    from rjob_site import rjob_site
    keep = {key: value for key, value in options.items()
            if key in ("charged_group", "namespace", "ssh_namespace", "private_machine", "gpu_charged_group",
                       "gpu_namespace", "gpu_ssh_namespace", "gpu_private_machine", ZERO_CARD_ONLY,
                       CARDED_FALLBACK)}
    backend = RjobRlaunchBackend(**rjob_site(rsi_host_root=tmp_path, **keep))
    return backend._quota_target(gpu)


def test_a_run_level_cpu_pool_keeps_ai4ais_gpu_unit_on_its_gpu_pool(tmp_path):
    """AI4AI's formal_compute leases one card per training and scoring job and names no pool.

    Under rjob_cpu_shared_pool its 0-card side takes the run's CPU pool, and its
    carded side stays exactly where it was without the fragment.
    """
    module = launcher()
    profile = site(tmp_path)
    plain = module.derive_launch(profile, ROOT, "ai4ai_dpo_configured", "run-g")
    pooled = module.derive_launch(profile, ROOT, "ai4ai_dpo_configured", "run-h", patches=["rjob_cpu_shared_pool"])
    before = find_unit(plain, "formal_compute")["options"]
    after = find_unit(pooled, "formal_compute")["options"]
    cpu_pool = profile["values"]["cpu_charged_group"]
    assert after["charged_group"] == cpu_pool and before["charged_group"] == profile["rjob_charged_group"]
    assert after[ZERO_CARD_ONLY]["charged_group"] == cpu_pool
    assert after[CARDED_FALLBACK]["charged_group"] == profile["rjob_charged_group"]
    for gpu in (1, 2):
        assert quota_target(after, gpu, tmp_path) == quota_target(before, gpu, tmp_path)
        assert quota_target(after, gpu, tmp_path)[0] != cpu_pool
    assert quota_target(after, 0, tmp_path)[0] == cpu_pool


def device(tmp_path, options, transport=None):
    from multivac_rsi_runtime_rjob.rjob_rlaunch import RjobRlaunchBackend
    from rjob_site import rjob_site
    keep = {key: value for key, value in options.items()
            if key in ("charged_group", "namespace", "ssh_namespace", "private_machine", "gpu_charged_group",
                       "gpu_namespace", "gpu_ssh_namespace", "gpu_private_machine", ZERO_CARD_ONLY,
                       CARDED_FALLBACK)}
    return RjobRlaunchBackend(**rjob_site(transport=transport, rsi_host_root=tmp_path, **keep))


def test_a_gpu_lease_the_run_pool_would_reach_is_refused_without_site_binding(tmp_path):
    """Loaded without a site profile there is no previous pool to keep: refuse, never move."""
    from test_rjob_rlaunch import FakeTransport, _req
    options = apply_placement(config_with_units(charged_group="cpu-pool", namespace="cpu-ns"))["compute"]["options"]
    assert options[ZERO_CARD_ONLY] == {"charged_group": "cpu-pool", "namespace": "cpu-ns"}
    transport = FakeTransport()
    backend = device(tmp_path, options, transport)
    with pytest.raises(BackendError, match="no silent pool move") as refused:
        backend.provision(_req(gpu=1))
    assert "placement.gpu_charged_group" in str(refused.value)
    assert not any(call[1] == "submit" for call in transport.calls)
    assert backend._quota_target(0)[:2] == ("cpu-pool", "cpu-ns")


def test_a_carded_lease_takes_the_units_pool_without_the_run_placement(tmp_path):
    options = apply_placement(config_with_units(charged_group="cpu-pool", namespace="cpu-ns",
                                                ssh_namespace="cpu-ns"))["compute"]["options"]
    options = carded_fallback(options, {**device_defaults(), "charged_group": "site-pool", "ssh_namespace": "site-ssh"})
    assert options[CARDED_FALLBACK] == {"charged_group": "site-pool", "namespace": "", "ssh_namespace": "site-ssh"}
    backend = device(tmp_path, options)
    assert backend._quota_target(0) == ("cpu-pool", "cpu-ns", "group")
    assert backend._quota_target(1) == ("site-pool", "", "group")
    assert backend._gpu_ssh_namespace == "site-ssh" and backend._ssh_namespace == "cpu-ns"


def test_a_named_carded_side_takes_the_carded_leases(tmp_path):
    options = apply_placement(config_with_units(charged_group="cpu-pool", namespace="cpu-ns",
                                                gpu_charged_group="gpu-pool", gpu_namespace="gpu-ns"))["compute"]["options"]
    assert device(tmp_path, options)._quota_target(1)[:2] == ("gpu-pool", "gpu-ns")
    # A gpu group alone still falls back to the run's 0-card namespace: refused without a fallback.
    options = apply_placement(config_with_units(charged_group="cpu-pool", namespace="cpu-ns",
                                                gpu_charged_group="gpu-pool"))["compute"]["options"]
    with pytest.raises(BackendError, match="namespace"):
        device(tmp_path, options)._quota_target(1)


def test_a_unit_that_names_its_own_pool_again_owns_it(tmp_path):
    """A lower run's base_patch can name the unit's pool after the run's was recorded."""
    options = apply_placement(config_with_units(charged_group="cpu-pool"))["compute"]["options"]
    options = carded_fallback({**options, "charged_group": "gpu-pool"},
                              {**device_defaults(), "charged_group": "site", "ssh_namespace": "s"})
    assert device(tmp_path, options)._quota_target(1)[0] == "gpu-pool"


def test_each_side_of_a_pool_is_inherited_as_a_block():
    raw = config_with_units(charged_group="cpu-pool", namespace="cpu-ns", gpu_charged_group="gpu-pool",
                            gpu_namespace="gpu-ns")
    raw["compute"]["options"]["gpu_charged_group"] = "unit-gpu"
    options = apply_placement(raw)["compute"]["options"]
    assert options["charged_group"] == "cpu-pool" and options["namespace"] == "cpu-ns"
    assert options["gpu_charged_group"] == "unit-gpu" and "gpu_namespace" not in options


def test_a_unit_takes_the_runs_ssh_namespace_only_in_the_runs_namespace():
    raw = config_with_units(charged_group="cpu-pool", namespace="cpu-ns", ssh_namespace="cpu-ns")
    evaluation(raw)["evaluator_compute"]["options"] = {"charged_group": "cpu-pool", "namespace": "cpu-ns"}
    raw["compute"]["options"] = {"charged_group": "gpu-pool"}
    placed = apply_placement(raw)
    assert evaluation(placed)["evaluator_compute"]["options"]["ssh_namespace"] == "cpu-ns"
    assert "ssh_namespace" not in placed["compute"]["options"]
    assert "namespace" not in placed["compute"]["options"]
