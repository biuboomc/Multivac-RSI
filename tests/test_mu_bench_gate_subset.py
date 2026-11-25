"""The gate subset the mu-Bench evaluation may score, and what it costs a fingerprint.

The option exists because one attempt of that package scores every case of its
split, serially, on one card: the whole validation split is 160 voice cases, so
a two-submission smoke of the acceptance shape would evaluate 640 of them
before anyone has measured a single one. These tests pin the two properties
that make the option safe to add to a package somebody else wrote: asking for
nothing leaves the protocol -- and so the evaluator fingerprint -- exactly as
it was, and asking for something is deterministic and visible in the protocol.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "examples/task_packages/mu_bench_minicpmo45"


def module(name):
    key = "mu_gate_subset_test_" + name
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, PACKAGE / "adapters" / (name + ".py"))
        obj = importlib.util.module_from_spec(spec)
        sys.modules[key] = obj
        spec.loader.exec_module(obj)
    return sys.modules[key]


def catalog_cases(split):
    cases = json.loads((PACKAGE / "eval/catalog.json").read_text(encoding="utf-8"))["cases"]
    return [case for case in cases if case["split"] == split]


# ------------------------------------------------------- the default costs nothing
def test_no_limit_returns_the_same_list_object():
    runner = module("runner")
    cases = catalog_cases("validation")
    assert runner.gate_subset(cases, None) is cases


def test_the_protocol_gains_nothing_when_no_limit_is_declared():
    """What keeps the unlimited fingerprint byte-identical to the original."""
    evaluation = module("evaluation")
    assert evaluation.protocol_extras({}) == {}
    assert evaluation.protocol_extras({"validation": 4}) == {"max_cases_per_subset": {"validation": 4}}


def test_limits_are_read_per_split_and_sorted():
    evaluation = module("evaluation")
    assert evaluation.case_limits(None) == {}
    assert evaluation.case_limits({"test": 4, "validation": 40}) == {"test": 4, "validation": 40}
    for bad in ({"gate": 4}, {"validation": 0}, {"validation": 1.5}, {"validation": True}, [("validation", 4)]):
        with pytest.raises(ValueError):
            evaluation.case_limits(bad)


# ------------------------------------------------------------- what a limit selects
def test_a_limit_takes_that_many_from_each_subset_spread_over_domains():
    runner = module("runner")
    cases = catalog_cases("validation")
    subsets = {case["subset"] for case in cases}
    assert subsets == {"tool_free", "tool_augmented"}
    chosen = runner.gate_subset(cases, 4)
    for subset in sorted(subsets):
        picked = [case for case in chosen if case["subset"] == subset]
        assert len(picked) == 4, subset
        # Four cases, four different domains: a limit must not spend itself on
        # one domain, because the gate score is read as a task success rate
        # over the benchmark and not over whatever came first in the catalog.
        assert len({case["domain"] for case in picked}) == min(
            4, len({case["domain"] for case in cases if case["subset"] == subset})), subset
    order = [case["id"] for case in cases]
    assert [case["id"] for case in chosen] == sorted(
        (case["id"] for case in chosen), key=order.index)
    assert runner.gate_subset(cases, 4) == chosen


def test_a_limit_larger_than_the_split_takes_everything_there_is():
    runner = module("runner")
    cases = catalog_cases("test")
    chosen = runner.gate_subset(cases, 10_000)
    assert [case["id"] for case in chosen] == [case["id"] for case in cases]


def test_a_nonsense_limit_is_refused_rather_than_rounded():
    runner = module("runner")
    cases = catalog_cases("validation")
    for bad in (0, -1, 1.5, True, "4"):
        with pytest.raises(ValueError):
            runner.gate_subset(cases, bad)
