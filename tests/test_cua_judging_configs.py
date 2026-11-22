"""How the shipped CUA run configs decide a generation.

Two numbers in one run used to disagree about the same comparison. The
candidate round records ``overall_score_gain`` against whatever reference
receipt is on disk when it is scored, and promotion compares the two final
rounds' metrics; with the candidate measured first, the receipt on disk was
still the gate's reference round, so runs/v02cua-osworld-smoke-20261118a
reported a gain of 0.0333 in monitor_result.json and 0.0667 in
promotion.json. Measuring the reference arm first makes both read the same
pair, and that ordering is what these tests hold in place.
"""
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.plugin_reference import resolve


def _wildclaw_module():
    """The WildClaw evaluation plugin's own module, which owns these bounds."""
    entry, = resolve("multivac_rsi.task_evaluations", ("wild=package:adapters:WildClawBenchEvaluation",),
                     package_root=(Path(__file__).resolve().parents[1]
                                   / "examples/task_packages/wildclawbench_openclaw"))
    return importlib.import_module(entry.load().__module__)

ROOT = Path(__file__).resolve().parents[1]
#: Every shipped CUA run configuration that judges a generation on a final
#: measurement, inner (the target harness) and outer (the harness that writes
#: it), with the paired-gain threshold each one is configured with. The outer
#: variants were left behind twice -- the ordering fix and the metric fix both
#: landed on the inner pair only -- so they are in the same table now.
CUA_CONFIGS = {
    "self_osworld_harness_smoke": ("osworld_harness", 0.0834),
    "self_openclaw_wildclawbench_smoke": ("wildclawbench_openclaw", 0.17),
    "self_openclaw_wildclawbench_full": ("wildclawbench_openclaw", 0.031),
    "self_outer_osworld_harness_smoke": ("osworld_harness", 0.0834),
    "self_outer_openclaw_wildclawbench_full": ("wildclawbench_openclaw", 0.053),
}
#: The WildClaw target bounds every WildClaw configuration carries, inner and
#: outer: the largest deadline upstream declares, the same bound on one model
#: call, and the output budget a 1200 s task needs.
WILDCLAW_BOUNDS = {"task_timeout_s": 1200, "model_timeout_s": 1200, "model_max_tokens": 32768}
WILDCLAW_CONFIGS = ("self_openclaw_wildclawbench_smoke", "self_openclaw_wildclawbench_full",
                    "self_outer_openclaw_wildclawbench_smoke", "self_outer_openclaw_wildclawbench_full")


def _config(name):
    return json.loads((ROOT / "examples/run_configs" / (name + ".json")).read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", sorted(CUA_CONFIGS))
def test_the_reference_arm_is_measured_before_the_candidate(name):
    """One pair, one comparison: the reference round writes the receipt the candidate reads."""
    config = _config(name)
    promotion = config["self_iteration"]["promotion"]
    candidates = config["task_setup"]["options"]["final"]["candidates"]
    assert candidates == [promotion["reference"], "selected"], name


@pytest.mark.parametrize("name", sorted(CUA_CONFIGS))
def test_promotion_judges_the_paired_gain_above_the_measured_noise(name):
    """The headline is for the report; the judgement is on what both arms scored."""
    package, min_delta = CUA_CONFIGS[name]
    promotion = _config(name)["self_iteration"]["promotion"]
    assert promotion["metric"] == "paired_scored_gain", name
    # Measured from two repeats of one arm on the paired intersection:
    # OSWorld 0 and 0.0333 over 30 tasks (0.0834 is above 2/30 and off the
    # k/30 grid), WildClaw 0.0608 and 0.1636 over 6-8 tasks -- a 12-task
    # WildClaw split can show that a run completes, not that a harness is
    # better, and 0.17 says so by refusing anything smaller.
    #
    # The 60-task WildClaw profiles do not reuse that 12-task floor. Their
    # threshold is 2 * sd / sqrt(tasks * repeats), where sd = 0.206 is the
    # per-task paired standard deviation measured in
    # runs/v02cua-wildclaw-smoke-20261119a over the six tasks both arms
    # scored: 0.031 for 60 tasks and three repeats, 0.053 for 60 tasks and
    # one. Both are estimates from six paired tasks, to be replaced by the
    # first full run's own reference repeats.
    assert promotion["min_delta"] == pytest.approx(min_delta), name
    # A round that did not measure enough is refused, not read as a loss.
    assert promotion["require"] == [{"metric": "scored_task_rate", "min": 0.75}], name
    declared = json.loads((ROOT / "examples/task_packages" / package / "evaluation.json")
                          .read_text(encoding="utf-8"))
    for target in declared["targets"]:
        ids = {metric["id"] for metric in target["metrics"]}
        assert {"paired_scored_gain", "overall_score", "scored_task_rate"} <= ids, name


def test_only_the_full_wildclaw_run_repeats_its_final_measurement():
    """Three repeats are for the reported measurement; a smoke and a gate stay at one."""
    full = _config("self_openclaw_wildclawbench_full")["task_setup"]["options"]["final"]
    assert full["repeats"] == 3
    for name in ("self_openclaw_wildclawbench_smoke", "self_osworld_harness_smoke"):
        assert "repeats" not in _config(name)["task_setup"]["options"]["final"], name


@pytest.mark.parametrize("name", WILDCLAW_CONFIGS)
def test_every_wildclaw_config_carries_the_same_target_bounds(name):
    """A bound below a task's own deadline turns its result into an error, inner or outer."""
    options = _config(name)["task_setup"]["options"]["evaluation"]["options"]
    # 1200 is the largest timeout_seconds upstream WildClawBench declares, and
    # model_timeout_s is counted into the deadline the run actually has, so a
    # 120 s bound would cut every task that declares more.
    for key, value in WILDCLAW_BOUNDS.items():
        assert options[key] == value, (name, key)
    assert options["driver_transport"]["options"]["max_output_tokens"] == 32768, name
    # The checker's own endpoint is a different model with a different job, and
    # these are the bounds it was measured with; raising the target's budget
    # does not raise the judge's.
    judge = options["judge_driver_transport"]["options"]
    assert judge["max_output_tokens"] == 8192, name
    assert judge["fill_output_tokens"] == 4096, name
    assert judge["min_output_tokens"] == 2048 and judge["image_tokens_per_image"] == 2048, name


#: An hour of slack over the worst case this configuration can produce. A wall
#: that equals the worst case exactly leaves the round's last task nothing: the
#: lease ends while it runs, and the round loses it.
WALL_MARGIN_S = 3600


@pytest.mark.parametrize("name", WILDCLAW_CONFIGS)
def test_every_wildclaw_lease_can_hold_its_profile(name):
    """The lease has to outlast the worst case, or it takes the round's tasks with it.

    The requirement is computed from the shipped configuration by the plugin's
    own ``lease_wall_requirement``, over a task set of the profile's size whose
    tasks each declare this configuration's ``task_timeout_s`` -- the most any
    task's own deadline can cost, since the runner caps every declared deadline
    at that bound. A number written into this test instead went stale the first
    time a bound moved, and let a wall with no slack at all pass.

    What this cannot see is each task's warmup: the task files are upstream,
    not in this repository, and every warmup line and every pip install among
    them adds its own bound to the cost (``task_wall_cost``). So this is the
    deadline part of the requirement, and the whole of it -- warmups included,
    plus ``LEASE_WALL_MARGIN_S`` -- is what ``assert_lease_wall_fits`` checks
    in ``prepare()``, where the parsed tasks are. A configuration that passes
    here can still be refused there, and that refusal is the one that counts.
    """
    module = _wildclaw_module()
    options = _config(name)["task_setup"]["options"]["evaluation"]["options"]
    unit = options["container_unit"]
    concurrency = options["concurrency"]
    # The lane's own ceilings, enforced by the plugin: at most four units of at
    # most 8 CPU and 16 GiB, and at most 32 CPU in a round.
    assert concurrency <= module.MAX_CONCURRENT_UNITS, name
    assert unit["cpu"] <= module.MAX_UNIT_CPU and unit["mem_gb"] <= module.MAX_UNIT_MEM_GB, name
    module.assert_round_fits_its_units(unit, concurrency)
    profile = module._load_task_profile(options["task_profile"])
    settings = module.RunnerSettings(
        image="unit@sha256:" + "0" * 64, proxy_advertise_host="h",
        task_timeout_s=options["task_timeout_s"], warmup_timeout_s=options.get("warmup_timeout_s", 300),
        grader_timeout_s=options.get("grader_timeout_s", 180))
    tasks = [SimpleNamespace(id=path, timeout_seconds=options["task_timeout_s"])
             for path in profile["task_paths"]]
    required, share = module.lease_wall_requirement(tasks, settings=settings, concurrency=concurrency)
    assert unit["wall_s"] >= required + WALL_MARGIN_S, (name, required, share)
    # The margin this asks for is the check's own constant, so the two cannot
    # drift apart.
    assert WALL_MARGIN_S == module.LEASE_WALL_MARGIN_S
    # And the plugin accepts this lease for the deadline part, with the same
    # call the launch makes over the real tasks.
    module.assert_lease_wall_fits(tasks, settings=settings, concurrency=concurrency, unit=unit)


def _wildclaw_source_root():
    """The pinned upstream checkout, resolved the way a launch resolves it.

    Site values never live in this repository, so this reads the three places
    a launch reads: ``RSI_TASK_SOURCES``, ``RSI_ROOT``, or a local
    (git-ignored) site profile's ``rsi_root``. The resolver is the one
    ``test_task_package_source_consistency`` already uses, so there is one
    answer to "where is the prepared source" and not two.
    """
    from test_task_package_source_consistency import _sources_root

    root = _sources_root()
    return None if root is None else root / "wildclawbench"


@pytest.mark.parametrize("name", WILDCLAW_CONFIGS)
def test_every_wildclaw_lease_holds_its_profiles_real_tasks(name):
    """The same check as the launch makes, over the tasks the launch will parse.

    The test above models every task at ``task_timeout_s`` and no warmup,
    because the task files are upstream. That estimate is far below the real
    cost -- the 60-task profile declares 77 warmup lines with 28 checker
    installs among them -- and four shipped configurations passed it while
    ``prepare()`` would have refused every one of them at launch: 27,760 s
    needed against a 27,000 s wall on the smokes, 33,440 s against 32,400 s on
    the full profiles. A guard that says it checked the wall while modelling
    tasks that do not exist is the failure it was written to prevent, so this
    runs the real thing wherever the pinned source is on the host.
    """
    module = _wildclaw_module()
    root = _wildclaw_source_root()
    if root is None or not root.is_dir():
        pytest.skip("the pinned WildClawBench source is not on this host, so the real warmup lines "
                    "cannot be read: point RSI_TASK_SOURCES at the prepared sources directory (or "
                    "RSI_ROOT at the site root, or write a local site profile with rsi_root) and run "
                    "this again. Without it only the deadline part of the wall is checked, by "
                    "test_every_wildclaw_lease_can_hold_its_profile.")
    runner = importlib.import_module(module.__package__ + ".runner")
    options = _config(name)["task_setup"]["options"]["evaluation"]["options"]
    profile = module._load_task_profile(options["task_profile"])
    missing = [path for path in profile["task_paths"] if not (root / path).is_file()]
    if missing:
        pytest.skip("the WildClawBench source on this host is not the revision this profile pins "
                    "(upstream " + str(profile["upstream_git_commit"])[:12] + "): " + str(len(missing))
                    + " of its " + str(len(profile["task_paths"])) + " task files are missing")
    settings = module.RunnerSettings(
        image="unit@sha256:" + "0" * 64, proxy_advertise_host="h",
        task_timeout_s=options["task_timeout_s"], warmup_timeout_s=options.get("warmup_timeout_s", 300),
        grader_timeout_s=options.get("grader_timeout_s", 180))
    tasks = [runner.parse_task(root / path, source_root=root) for path in profile["task_paths"]]
    concurrency = options["concurrency"]
    unit = options["container_unit"]
    # The launch's own check, over the real tasks.
    module.assert_lease_wall_fits(tasks, settings=settings, concurrency=concurrency, unit=unit)
    # And the real cost is above the deadline-only estimate, so that test
    # cannot stand in for this one: these tasks do declare warmup.
    real, _ = module.lease_wall_requirement(tasks, settings=settings, concurrency=concurrency)
    estimate, _ = module.lease_wall_requirement(
        [SimpleNamespace(id=path, timeout_seconds=options["task_timeout_s"])
         for path in profile["task_paths"]], settings=settings, concurrency=concurrency)
    assert real > estimate, (name, real, estimate)
    assert any(task.warmup for task in tasks), name


@pytest.mark.parametrize("name", WILDCLAW_CONFIGS)
def test_every_wildclaw_run_budget_allows_the_units_its_rounds_hold(name):
    """A profile asking for four units needs a run budget that can hold four at once.

    The evaluation declares them (``required_gpu_leases``) and
    ``launch_readiness.check_lease_demand`` counts them against the run's own
    ``max_concurrent_leases`` beside the Agent's session lease. Four units with
    a budget of 2 passed every launch check before this and then lost the
    round's third unit to the container Host's own gateway.
    """
    config = _config(name)
    options = config["task_setup"]["options"]
    budget = options["overrides"]["budget"]
    concurrency = options["evaluation"]["options"]["concurrency"]
    # The units of one round, and the Agent's own worker lease beside them.
    assert budget["max_concurrent_leases"] >= concurrency + 1, name
    # Every round of the run takes its units: one baseline round before the
    # Agent, the Agent's own gate attempts, and one final round per label per
    # repeat.
    final = options.get("final") or {}
    labels = len(final.get("candidates", [])) or 1
    repeats = int(final.get("repeats", 1))
    attempts = int(options["overrides"]["stop"]["max_attempts"])
    rounds = (1 if options.get("baseline_before_agent") else 0) + attempts + labels * repeats
    assert budget["lease_count"] >= rounds * concurrency + 1, (name, rounds)


def test_the_outer_rounds_judge_the_same_pair_as_the_inner_ones():
    """An outer round measures a reference arm too, and judges the paired gain."""
    for name in ("self_outer_osworld_harness_smoke", "self_outer_openclaw_wildclawbench_full"):
        options = _config(name)["task_setup"]["options"]
        promotion = _config(name)["self_iteration"]["promotion"]
        assert options["final"]["candidates"] == ["generation_harness", "selected"], name
        assert promotion["metric"] == "paired_scored_gain", name
        assert promotion["require"] == [{"metric": "scored_task_rate", "min": 0.75}], name
    # The outer smoke promotes whatever it finalizes (mode "always"), so it
    # declares no comparison at all and no final protocol to pair.
    smoke = _config("self_outer_openclaw_wildclawbench_smoke")
    assert smoke["self_iteration"]["promotion"] == {"mode": "always"}
    assert "final" not in smoke["task_setup"]["options"]
