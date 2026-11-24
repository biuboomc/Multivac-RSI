"""A layer's own GPU budget must contain the budget it carves for its child.

``ChildRunService._admit`` (``child_runs.py:699``) refuses a child whose GPU
budget the parent's remaining budget cannot cover::

    if remaining.gpu_s - need_gpu * (len(running) + 1) < 0:
        raise ChildRunError("the run's GPU budget cannot carve another child budget", "budget")

Nothing checks that before the run starts. Measured: ``smoke05-osworld-1124a``
(2026-11-24 20:44Z) passed ``--check-only`` on every item it checks, leased its
upper 27B service, and died at 20:56Z in ``task_setup`` with exactly that
error -- the configuration gave the parent ``gpu_s`` 21600 and asked the layer
to carve a child with ``gpu_s`` 25200. The formal configuration of the same row
had the same pair (432000 against 540000), so it would have died the same way
after its own provisioning. That is the fifth defect of this shape on this
line: accepted by every check, fatal a minute in.

The inequality is ``>=``, not ``>``: ``remaining - need < 0`` refuses, so a
parent whose GPU budget exactly equals its child's is admitted -- and several
shipped configurations are written that way (``layered_aime26`` and the
``val_*`` pairs), which is why they are green here. Equality only works while
the parent has spent nothing when it admits the child; a parent that leases its
own service first, as both OSWorld rows do, needs real headroom, and that is a
sizing judgement this file does not make.

This is the admission-time inequality and nothing more. It does not say a
configuration will *finish* inside its budget: the child's spend rolls up into
the parent's ledger (measured on ``smoke06-osworld-1123h``: 7.97 card-hours at
the parent, the child's 5.95 inside it), so a run also needs
``parent_gpu_s >= own_spend + child_spend`` over its whole life, and what each
of those will be is a sizing judgement rather than a rule. Here only the
refusal is pinned, because only the refusal is certain.
"""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((ROOT / "examples/run_configs").glob("*.json"))
#: Layered configurations this sweep reaches. Exact, because the universe is the
#: point: a reader that stops matching must fail here rather than pass by
#: finding nothing. Change it when a layered configuration is added or removed.
LAYERED_CONFIGURATIONS = 35


def _budgets(path: Path):
    """``(parent_budget, child_budget)`` for a layered configuration, else ``None``.

    The parent's budget is the run's own override where it has one, and the task
    package's otherwise -- which is where ``Host.budget`` reads it from. The
    child's is the layer plugin's ``budget`` option, the dict ``_admit`` reads as
    ``self.budget``; a layer that names none carves nothing and is not a case.
    """
    config = json.loads(path.read_text(encoding="utf-8"))
    options = (config.get("task_setup") or {}).get("options") or {}
    evaluation = options.get("evaluation") or {}
    if evaluation.get("plugin") != "layer":
        return None
    child = (evaluation.get("options") or {}).get("budget")
    if not isinstance(child, dict) or child.get("gpu_s") is None:
        return None
    parent = (options.get("overrides") or {}).get("budget")
    if not isinstance(parent, dict) or parent.get("gpu_s") is None:
        package = config.get("package")
        if not isinstance(package, str):
            return None
        spec = (path.parent / package / "task_spec.json").resolve()
        if not spec.is_file():
            return None
        parent = json.loads(spec.read_text(encoding="utf-8")).get("budget") or {}
        if parent.get("gpu_s") is None:
            return None
    return parent, child


CASES = [(path.name, *found) for path in CONFIGS if (found := _budgets(path)) is not None]


def test_the_sweep_reaches_the_layered_configurations():
    assert len(CASES) == LAYERED_CONFIGURATIONS, sorted(name for name, _, _ in CASES)


@pytest.mark.parametrize("name,parent,child", CASES, ids=[case[0] for case in CASES])
def test_a_layer_can_carve_the_child_budget_it_declares(name, parent, child):
    assert float(parent["gpu_s"]) >= float(child["gpu_s"]), (
        "%s gives the parent gpu_s %s and asks the layer to carve a child with gpu_s %s; "
        "ChildRunService._admit refuses that in task_setup, a minute into the run"
        % (name, parent["gpu_s"], child["gpu_s"])
    )


@pytest.mark.parametrize("name,parent,child", CASES, ids=[case[0] for case in CASES])
def test_the_same_holds_for_the_token_budget(name, parent, child):
    """The next clause of the same refusal, for the configurations that set it."""
    if parent.get("llm_tokens") is None or child.get("llm_tokens") is None:
        pytest.skip("neither side bounds tokens")
    assert float(parent["llm_tokens"]) >= float(child["llm_tokens"]), (
        "%s cannot carve the child token budget it declares" % name)
