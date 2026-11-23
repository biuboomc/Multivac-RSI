"""The package permits a weights run without changing what a harness run gets.

``overrides.budget`` may only tighten a ceiling the task package declared, so a
package that declares ``gpu_s`` a ceiling of 0 cannot host a run that serves a
model -- measured 2026-11-23, ``--check-only`` refused exactly that: "the task
package allows 0 and this run asks for 86400". The three GPU fields are now
what the OSWorld package's are.

A ceiling raised is a permission, not a requirement: the harness variants ask
for no card and must be unaffected, which is the other half of what these
tests hold.
"""
import json
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "examples/task_packages/wildclawbench_openclaw"


def _spec():
    return json.loads((PACKAGE / "task_spec.json").read_text(encoding="utf-8"))


def test_the_package_permits_one_card_per_lease_and_two_at_once():
    """A weights round serves on one card while a training job holds another."""
    budget = _spec()["budget"]
    assert budget["max_gpu_per_lease"] == 1
    assert budget["max_concurrent_gpus"] == 2
    assert budget["gpu_s"] > 0


def test_card_time_is_a_template_a_run_may_state_and_the_others_stay_ceilings():
    """``gpu_s`` out of ``budget_ceilings`` is what lets a run ask for its own."""
    ceilings = _spec()["extra"]["budget_ceilings"]
    assert "gpu_s" not in ceilings
    assert sorted(ceilings) == ["llm_tokens", "max_concurrent_gpus", "max_concurrent_leases",
                                "max_gpu_per_lease"]


def test_what_a_harness_run_gets_is_unchanged():
    spec = _spec()
    assert spec["budget"]["wall_s"] == 172800
    assert spec["budget"]["lease_count"] == 48
    assert spec["budget"]["max_concurrent_leases"] == 6
    assert spec["extra"]["candidate_kind"] == "agent_harness"
    assert spec["extra"]["iteration_stop"] == {"mode": "attempts", "min_attempts": 1,
                                                "max_attempts": 1}
    assert spec["extra"]["selected_task_set"] == "domains_n2_v1"


def test_no_role_is_handed_a_card_the_run_did_not_ask_for():
    """Raising a ceiling permits; the roles a run uses are still the run's to declare."""
    roles = _spec()["roles"]
    assert all(role["max_gpu"] == 0 for role in roles.values()), roles
    assert roles["train"]["network"] == "none" and roles["infer"]["network"] == "none"


def test_the_weights_brief_does_not_promise_a_trajectory_export_this_task_has_none():
    """The OSWorld weights brief publishes trajectories; this evaluation cannot.

    The WildClaw target runs in a container of the Host's and exports no
    per-step record, so a brief carried over from OSWorld would tell the Agent
    to mine a directory that is never written -- and the Agent would spend
    attempts looking for it.
    """
    # Read with its wrapping flattened: a sentence this test looks for may be
    # broken across two lines, and a check that a reflow can turn green or red
    # is not a check on what the brief says.
    brief = " ".join((PACKAGE / "agent_protocol_weights.md").read_text(encoding="utf-8").split())
    assert "data/trajectories" not in brief
    assert "You will not be shown the tasks" in brief
    assert "no published record of the evaluated rounds" in brief
    # What it must say instead: the candidate is an adapter, and the comparison
    # is against the base measured in the same round.
    assert "the candidate is an adapter" in brief
    assert "in that same round" in brief
    assert "paired_scored_gain" in brief


def test_a_run_configuration_can_select_this_evaluation_by_the_reference_it_writes():
    """Importing the module is not selecting the plugin, and only the second one runs.

    ``package:adapters:WildClawBenchWeightsEvaluation`` is resolved by
    ``plugin_reference``, which imports the ``adapters`` package and reads the
    attribute off it -- so an evaluation the package does not export cannot be
    selected by any configuration, however complete the module is. Measured
    2026-11-23: every one of the four acceptance configurations and the lower
    run they share failed ``--check-only`` with "multivac_rsi.task_evaluations:
    wildclawbench_openclaw_weights loads but has no
    WildClawBenchWeightsEvaluation", and the whole test file above was green,
    because every test here imports the module by path.
    """
    from multivac_rsi.plugin_reference import resolve

    entry, = resolve("multivac_rsi.task_evaluations",
                     ("wildclawbench_openclaw_weights=package:adapters:WildClawBenchWeightsEvaluation",),
                     package_root=PACKAGE)
    loaded = entry.load()
    assert loaded.__name__ == "WildClawBenchWeightsEvaluation"
    # The harness variant resolves the same way, so the reference this package
    # documents is the one its own tests exercise.
    harness, = resolve("multivac_rsi.task_evaluations",
                       ("wildclawbench_openclaw=package:adapters:WildClawBenchEvaluation",),
                       package_root=PACKAGE)
    assert harness.load().__name__ == "WildClawBenchEvaluation"
