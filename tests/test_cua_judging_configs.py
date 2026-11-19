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
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CUA_CONFIGS = {
    "self_osworld_harness_smoke": ("osworld_harness", 0.0834),
    "self_openclaw_wildclawbench_smoke": ("wildclawbench_openclaw", 0.17),
    "self_openclaw_wildclawbench_full": ("wildclawbench_openclaw", 0.17),
}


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


def test_the_wildclaw_bound_covers_every_declared_task_deadline():
    """task_timeout_s below a task's own timeout_seconds turns its result into an error."""
    for name in ("self_openclaw_wildclawbench_smoke", "self_openclaw_wildclawbench_full"):
        options = _config(name)["task_setup"]["options"]["evaluation"]["options"]
        # 1200 is the largest timeout_seconds upstream WildClawBench declares.
        assert options["task_timeout_s"] >= 1200, name
