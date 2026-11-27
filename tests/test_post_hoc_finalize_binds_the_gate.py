"""The real task setup binding the real gate again, with no session.

The seam is tested end to end elsewhere; what is tested here is the one method
the narrow path calls on the task setup the acceptance runs actually use.
`ConfiguredTaskSetup.bind_worker_for_finalize` has to do two things and no
others: resolve the submission workspace on a lease (that is where the gate's
workroot is) and open the gate with `resume=True`, so the attempts the run
billed are there to select among. Neither of the other binders can: `bind_worker`
opens the gate with `resume=False` and would refuse the state file that exists,
and `restore_worker` wants a retained agent stage this path has none of.

So this drives a configured run far enough to score an attempt, closes it
without a selection -- the state the acceptance runs are in -- and then binds
the gate again the way a post-hoc finalize does, on a fresh Host and a fresh
setup, and finalizes from there.
"""
import json
from types import SimpleNamespace

import pytest

from multivac_rsi import post_hoc_finalize as post_hoc
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.compute.lease import Requester
from multivac_rsi.host import Host
from multivac_rsi.task_setups.configured import ConfiguredTaskSetup
from test_configured_task_setup import _options, _package, plugin  # noqa: F401  (fixture)


def compute_for(mount):
    return SimpleNamespace(host_mount_path=lambda lease: mount,
                           agent_mount_path=lambda lease: "/research/work")


def options_for(tmp_path):
    options = _options(tmp_path)
    # What the runs this is for are configured with: the Agent selects, and if
    # it never does, the gate's best scored attempt is designated instead.
    options["overrides"] = {"unselected_fallback": "best_scored"}
    options["final"] = {"candidates": ["selected"], "report": {"scope": "fixture"}}
    return options


def scored_without_a_selection(tmp_path):
    """One run with attempts in the gate and no selection -- then let go of it."""
    config, package = _package(tmp_path)
    setup = ConfiguredTaskSetup(**options_for(tmp_path))
    package = setup.prepare_package(package)
    host = Host.from_task_package(package, LocalProcessBackend(tmp_path / "units"),
                                  config.run_dir, defer_evaluation=True)
    mount = host.run_dir / "agent-child"
    try:
        setup.prepare_agent(host, package)
        mount.mkdir()
        setup.bind_worker(host, package, compute_for(mount), "lease")
        (mount / "solver.txt").write_text("improved solver")
        ack = host._eval_broker.submit_attempt({"kind": "code", "path": "solver.txt"},
                                               requester=Requester.AGENT)
        assert host._eval_broker.wait_attempt(
            {"attempt_id": ack["attempt_id"], "timeout_s": 5})["status"] == "completed"
        # And no request_final: this is the run that ended without one.
    finally:
        host.close()
        setup.close(host)
    return config, package, mount, ack["attempt_id"]


def a_host_on_a_post_hoc_overlay(tmp_path, package, config, name="overlay"):
    """The Host the narrow path builds, in the order it builds it.

    The order is the whole constraint. The overlay has to be **empty** when the
    Host is built -- `Host.from_task_package` refuses a directory whose
    `control/` holds anything but an ownership claim ("authority requires a new
    run directory"), which is the same reason the launch check refuses one --
    and the gate's state and the references it verifies may only be staged
    afterwards. That is exactly when the narrow path calls
    `PostHocFinalize.before_binding`, and this reproduces it rather than
    describing it.
    """
    import shutil
    overlay = tmp_path / name
    overlay.mkdir()
    host = Host.from_task_package(package, LocalProcessBackend(tmp_path / (name + "-units")),
                                  overlay, defer_evaluation=True)
    for relative in post_hoc.STAGED_INPUTS + post_hoc.STAGED_IF_PRESENT:
        source = config.run_dir.joinpath(*relative)
        if not source.exists():
            continue
        destination = overlay.joinpath(*relative)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, destination)
        else:
            destination.write_bytes(source.read_bytes())
    # What `stage` does, by the same code: the restored state is checked
    # against its own tree, so the paths move with the bytes.
    post_hoc._move_staged_paths(config.run_dir, overlay)
    mount = overlay / "agent-child"
    mount.mkdir()
    return host, overlay, mount


def test_the_gate_the_finalize_binds_carries_the_attempts_that_were_scored(tmp_path, plugin):
    config, package, mount, attempt = scored_without_a_selection(tmp_path)
    state = json.loads((config.run_dir / "heval/broker_state.json").read_text(encoding="utf-8"))
    assert [row["attempt_id"] for row in state["history"]] == [attempt]
    assert state["selected_attempt_id"] is None

    setup = ConfiguredTaskSetup(**options_for(tmp_path))
    package = setup.prepare_package(package)
    host, _overlay, mount2 = a_host_on_a_post_hoc_overlay(tmp_path, package, config)
    try:
        setup.bind_worker_for_finalize(host, package, compute_for(mount2), "lease")
        # The gate is bound, and it is the one the attempts were scored in.
        assert host._eval_broker is not None
        assert setup.broker.completed_attempt_count() == 1
        assert setup.broker.selected_attempt_id is None
    finally:
        host.close()
        setup.close(host)


def test_binding_it_that_way_finalizes_the_attempt_the_agent_never_selected(tmp_path, plugin):
    config, package, _mount, attempt = scored_without_a_selection(tmp_path)
    setup = ConfiguredTaskSetup(**options_for(tmp_path))
    package = setup.prepare_package(package)
    host, _overlay, mount2 = a_host_on_a_post_hoc_overlay(tmp_path, package, config)
    try:
        setup.bind_worker_for_finalize(host, package, compute_for(mount2), "lease")
        # The report a post-hoc finalize reconstructs for a run that ended this
        # way: not ok, staged nothing, and a loop that ran its attempts out.
        final = setup.finalize(host, package, {
            "ok": False, "stop": "staging_error", "agent_stop": "not_started",
            "session_stop": "not_started", "loop": {"stopped": None, "rounds_run": 1}})
        assert final["ok"] is True
        assert final["selected_attempt_id"] == attempt
        # The fallback designated it: the Agent never did, and the result says
        # so in the field a reader would otherwise take for a finished run.
        assert final["selected_by"] == "host_fallback"
        assert final["fallback"]
        assert (host.run_dir / "final_evaluation/selected").is_dir()
    finally:
        host.close()
        setup.close(host)


def test_the_binder_refuses_a_workspace_that_is_not_this_run_s(tmp_path, plugin):
    """The same refusal `bind_worker` gets: a mount outside the run directory."""
    config, package, _mount, _attempt = scored_without_a_selection(tmp_path)
    setup = ConfiguredTaskSetup(**options_for(tmp_path))
    package = setup.prepare_package(package)
    host, _overlay, _mount2 = a_host_on_a_post_hoc_overlay(tmp_path, package, config)
    stranger = tmp_path / "somewhere-else"
    stranger.mkdir()
    try:
        with pytest.raises(ValueError, match="separate direct run child"):
            setup.bind_worker_for_finalize(host, package, compute_for(stranger), "lease")
    finally:
        host.close()
        setup.close(host)


def test_the_real_task_setup_applies_the_ceiling_to_the_package_the_gateway_reads(tmp_path, plugin):
    """`prepare` writes ``overrides.budget.max_gpu_per_lease = 0``; the real setup must take it.

    It is a tightening, so `_tighten_only_budget` accepts it, and it lands in
    the package budget the gateway reads its ceilings from.
    """
    config, package = _package(tmp_path)
    options = options_for(tmp_path)
    options["overrides"] = {**options.get("overrides", {}), "budget": dict(post_hoc.CARD_CEILING)}
    setup = ConfiguredTaskSetup(**options)
    assert setup.prepare_package(package).task_spec.budget.max_gpu_per_lease == 0


def test_a_gateway_held_to_0_cards_per_lease_refuses_one_by_name(tmp_path):
    """The other half, at 0 specifically (the gateway's own test pins 1).

    The role table here allows cards, so what refuses is the budget ceiling
    and not a role's own limit -- for a weights run's evaluation that is the
    path that would be taken, before anything is placed.
    """
    from multivac_rsi.compute.lease import LeaseRejected, Role
    from test_resource_limits import _host, _spec
    host = _host(tmp_path, max_gpu_per_lease=0, max_concurrent_gpus=8)
    try:
        with pytest.raises(LeaseRejected) as caught:
            host.agent_context().compute.request(_spec(Role.TRAIN, gpu=1))
        assert caught.value.code == "resource_limit"
        assert "max_gpu_per_lease=0" in caught.value.reason
        released = host.agent_context().compute.request(_spec(Role.ENV, gpu=0))
        host.agent_context().compute.release(released)
    finally:
        host.close()
