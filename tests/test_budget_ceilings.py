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

from multivac_rsi.spec import BudgetSpec
from multivac_rsi.task_setups.configured import (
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


def test_a_package_that_declares_nothing_binds_every_field():
    """v02acc-b4-20261111a: --check-only accepted wall_s 999999 for
    epfl_lut6_synthesis (wall_s 172800), because no package declared a ceiling."""
    from dataclasses import fields
    declared = declared_budget_ceilings(Spec(budget()))
    assert declared == frozenset(f.name for f in fields(BudgetSpec))
    with pytest.raises(ValueError, match=r"wall_s: the task package allows 172800 and this run asks for 999999"):
        _tighten_only_budget(budget(wall_s=172800), {"wall_s": 999999}, declared)
    _tighten_only_budget(budget(wall_s=172800), {"wall_s": 7200}, declared)


def test_an_empty_declaration_is_a_template_budget():
    """A package whose budget is only a template says so, and keeps replace semantics."""
    declared = declared_budget_ceilings(Spec(budget(), {"budget_ceilings": []}))
    assert declared == frozenset()
    _tighten_only_budget(budget(), {"gpu_s": 999999, "lease_count": 4000}, declared)


def _overrides(value, path=""):
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "overrides" and isinstance(item, dict) and "budget" in item:
                yield path, item["budget"]
            yield from _overrides(item, path + "/" + key)
    elif isinstance(value, list):
        for item in value:
            yield from _overrides(item, path)


@pytest.mark.parametrize("path", sorted((ROOT / "examples/run_configs").glob("*.json")), ids=lambda p: p.stem)
def test_every_shipped_run_configs_budget_fits_its_package(path):
    """Tight by default must not refuse a configuration the repository ships.

    What this does *not* cover, named because the sweep reads like it does: every
    ``overrides.budget`` in a file is judged against the package that file names
    at the top, so in a layered configuration the lower run's override is judged
    against the *layer* package rather than against the task package the lower run
    will actually load. For ``accept_19_tasr26_layer3_deepseek_dsh`` the top
    package is ``rsi_layer``, whose ``budget_ceilings`` is ``[]`` -- a pure
    template, nothing declared -- so the lower override passes here without being
    judged at all, and its real package (``roadef2026_segment_routing_worst``,
    whose ceilings are absent and therefore every field) is never consulted.

    That is not a hole in the platform: a layered child run is exempt from this
    check by design (``configured.py``: ``if not budget_carved_by_parent``, which
    ``run_config`` sets whenever ``child_control`` is present), and the exemption
    has a reason recorded where it was added. It is a hole in what this sweep
    appears to reach: an assembled lower run has to be checked by assembling it,
    not by reading the file it came from.
    """
    config = json.loads(path.read_text(encoding="utf-8"))
    package = config.get("package") if isinstance(config, dict) else None
    if not package:
        return
    spec_path = ROOT / "examples/task_packages" / Path(str(package)).name / "task_spec.json"
    if not spec_path.is_file():
        return
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    packaged = BudgetSpec(**spec["budget"])
    declared = declared_budget_ceilings(Spec(packaged, spec.get("extra") or {}))
    for _where, asked in _overrides(config.get("task_setup") or {}):
        _tighten_only_budget(packaged, {k: v for k, v in asked.items() if k in declared}, declared)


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

    A package that declares nothing binds every field; the ones that declare
    a list name the fields shipped configurations are allowed to raise.
    """
    spec = json.loads(path.read_text(encoding="utf-8"))
    declared_budget_ceilings(Spec(budget(), spec.get("extra") or {}))
