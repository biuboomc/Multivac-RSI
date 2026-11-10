"""A budget ceiling is the task package's to declare.

``overrides.budget`` is replace semantics, so without a declaration a run
configuration can hand itself more wall time, more GPU seconds or more leases
than the task package set -- the constrained party lifting its own ceiling.
The fix is not to forbid that everywhere: a package whose budget is a generic
template has no ceiling to defend, and refusing its runs would be the
framework asserting an authority nobody gave it. So the package names the
fields it means, in ``extra.budget_ceilings``, and only those are enforced.
"""
import json
import re
from pathlib import Path

import pytest

from rsiplat.spec import BudgetSpec
from rsiplat.task_setups.configured import (
    _budget_ceiling,
    _tighten_only_budget,
    declared_budget_ceilings,
)

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = sorted((ROOT / "examples/task_packages").glob("*/task_spec.json"))


class Spec:
    """Only what the two helpers read."""
    def __init__(self, budget, extra=None):
        self.budget, self.extra = budget, extra or {}


def budget(**fields):
    base = dict(wall_s=1000, gpu_s=100, llm_tokens=None, lease_count=10,
                max_concurrent_leases=2, max_gpu_per_lease=1, max_concurrent_gpus=2)
    base.update(fields)
    return BudgetSpec(**base)


def test_a_package_that_declares_nothing_has_no_ceiling():
    """Replace semantics, exactly as before: an undeclared budget is not a limit."""
    assert declared_budget_ceilings(Spec(budget())) == frozenset()
    _tighten_only_budget(budget(), {"gpu_s": 999999, "lease_count": 4000}, frozenset())


def test_a_declared_field_may_be_tightened():
    _tighten_only_budget(budget(), {"gpu_s": 50}, frozenset({"gpu_s"}))


def test_a_declared_field_may_not_be_raised():
    with pytest.raises(ValueError, match=r"gpu_s: the task package allows 100 and this run asks for 600000"):
        _tighten_only_budget(budget(), {"gpu_s": 600000}, frozenset({"gpu_s"}))


def test_an_undeclared_field_is_still_free_beside_a_declared_one():
    """Declaring wall_s says nothing about lease_count."""
    _tighten_only_budget(budget(), {"wall_s": 500, "lease_count": 4000}, frozenset({"wall_s"}))


def test_every_raised_field_is_named_at_once():
    with pytest.raises(ValueError) as caught:
        _tighten_only_budget(budget(), {"gpu_s": 200, "wall_s": 2000},
                             frozenset({"gpu_s", "wall_s"}))
    assert "gpu_s" in str(caught.value) and "wall_s" in str(caught.value)


def test_none_is_the_loosest_value_for_an_uncapped_field():
    """llm_tokens None is no cap, so a number tightens and None raises."""
    _tighten_only_budget(budget(llm_tokens=None), {"llm_tokens": 1000}, frozenset({"llm_tokens"}))
    with pytest.raises(ValueError, match="llm_tokens"):
        _tighten_only_budget(budget(llm_tokens=1000), {"llm_tokens": None}, frozenset({"llm_tokens"}))


def test_none_is_the_tightest_value_for_a_separate_allowance():
    """max_concurrent_eval_gpus None gives host evaluation no allowance of its own,

    so turning it into a number raises the run's total rather than lowering it."""
    assert _budget_ceiling("max_concurrent_eval_gpus", None) == 0.0
    with pytest.raises(ValueError, match="max_concurrent_eval_gpus"):
        _tighten_only_budget(budget(), {"max_concurrent_eval_gpus": 2},
                             frozenset({"max_concurrent_eval_gpus"}))


def test_a_declaration_must_name_budget_fields():
    with pytest.raises(ValueError, match="names no budget field: wall_seconds"):
        declared_budget_ceilings(Spec(budget(), {"budget_ceilings": ["wall_s", "wall_seconds"]}))


def test_a_declaration_must_be_a_list():
    with pytest.raises(ValueError, match="must be a list"):
        declared_budget_ceilings(Spec(budget(), {"budget_ceilings": "wall_s"}))


def test_a_declaration_is_read_back():
    assert declared_budget_ceilings(Spec(budget(), {"budget_ceilings": ["wall_s", "gpu_s"]})) == \
        frozenset({"wall_s", "gpu_s"})


@pytest.mark.parametrize("path", PACKAGES, ids=lambda p: p.parent.name)
def test_every_tracked_packages_declaration_is_readable(path):
    """Whatever a tracked package declares, the loader accepts it.

    Today none declares anything, so no tracked run configuration changes
    behaviour; this is the test that notices when one starts.
    """
    spec = json.loads(path.read_text(encoding="utf-8"))
    declared_budget_ceilings(Spec(budget(), spec.get("extra") or {}))
