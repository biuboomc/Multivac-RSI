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

Two clauses, and they are not the same rule. The first is the refusal above,
which every layered configuration must satisfy. The second is the sizing rule
this project settled on -- a run's budget is its own plus its child's -- and it
is asserted only where "its own" is a number the configuration states rather
than one a reader guesses: a parent that serves its own model (``driver_service``
with a GPU-backed plugin) holds ``max_concurrent_gpus`` cards for its whole
``wall_s``, which is what the OSWorld rows do and what ``smoke06-osworld-1123h``
measured (the upper 27B deploy lease lived the length of the run).

The other shipped layered runs declare no such service, and for them
``wall_s x max_concurrent_gpus`` is not a spend at all: ``layered_aime26`` caps
concurrency at eight cards over a fifteen-day wall, which multiplies out to 2880
card-hours against a 96-card-hour budget. Reading that product as "its own"
would call four correct configurations broken, so the clause asks only the
configurations whose parent is on a card by construction.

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
#:
#: 49 = the trunk's 41 plus the WildClawBench branch's eight: acceptance rows
#: #15-#18 and the four ``smoke_accept_*`` reductions of them. All eight meet
#: this sweep's own test -- ``evaluation.plugin == "layer"`` with ``gpu_s`` in
#: both the child and the parent budget -- so dropping the two smoke commits at
#: merge leaves 45 there, not 49.
#:
#: 53 = those 49 plus the pKa branch's four: acceptance rows #7 and #8 and the
#: smoke reduction of each. All four meet the same test, counted by asking
#: ``_budgets`` rather than by reading them here.
#:
#: 55 = those 53 plus the worst-instance TASR26 line's two,
#: ``accept_19_tasr26_layer3_deepseek_dsh`` and its smoke, which meet the same
#: test. Measured as ``len(CASES)`` in the merged tree, not added up: the sweep's
#: own enumeration is the only thing that settles it, and the arithmetic has been
#: wrong here before -- see ``EXAMPLE_FILES_READ`` in
#: tests/test_portable_agent_runner_image.py, where the sum said 849 and the walk
#: said 845. Re-measure the same way after any rebase; a count of what the tree
#: holds is a property of the merged tree and of no single branch.
#:
#: 65 = those 55 plus the mu-Bench line's ten: the package author's four
#: two-layer configurations, one per Agent, and acceptance rows #19, #21 and
#: #22 with a smoke reduction each. All ten meet the same test. Measured as
#: ``len(CASES)`` on the rebased tree, not added up.
LAYERED_CONFIGURATIONS = 67


#: Layered configurations whose parent serves its own model, so its own GPU
#: spend is ``wall_s x max_concurrent_gpus`` by construction. Exact, so that a
#: new row of this shape joins the completion clause rather than slipping past
#: it, and so the clause cannot pass by reaching nothing.
#:
#: 8 = the four OSWorld rows (acceptance #5 and #6 with a smoke reduction each)
#: plus this branch's four pKa rows (#7 and #8 with a smoke reduction each),
#: whose parents also bring up their own ``managed-vllm`` service. Joining this
#: count is what put the completion clause on them, and it found the parent's
#: ``max_concurrent_gpus`` written as the whole stack's card count rather than
#: the parent's own one card.
PARENTS_ON_A_CARD = 10
#: Driver-service plugins that put the parent's own model on a card.
SERVED_PLUGINS = ("managed-vllm",)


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
    served = str((config.get("driver_service") or {}).get("plugin") or "") in SERVED_PLUGINS
    return parent, child, served


CASES = [(path.name, *found) for path in CONFIGS if (found := _budgets(path)) is not None]
SERVED = [case for case in CASES if case[3]]


def test_the_sweep_reaches_the_layered_configurations():
    assert len(CASES) == LAYERED_CONFIGURATIONS, sorted(case[0] for case in CASES)


def test_the_completion_clause_reaches_the_parents_that_are_on_a_card():
    """Otherwise the clause below is green because it asks nothing."""
    assert len(SERVED) == PARENTS_ON_A_CARD, sorted(case[0] for case in SERVED)


@pytest.mark.parametrize("name,parent,child,served", CASES, ids=[case[0] for case in CASES])
def test_a_layer_can_carve_the_child_budget_it_declares(name, parent, child, served):
    assert float(parent["gpu_s"]) >= float(child["gpu_s"]), (
        "%s gives the parent gpu_s %s and asks the layer to carve a child with gpu_s %s; "
        "ChildRunService._admit refuses that in task_setup, a minute into the run"
        % (name, parent["gpu_s"], child["gpu_s"])
    )


@pytest.mark.parametrize("name,parent,child,served", SERVED, ids=[case[0] for case in SERVED])
def test_a_served_parent_budgets_its_own_cards_and_its_child_s(name, parent, child, served):
    """The project's sizing rule: a run's GPU budget is its own plus its child's.

    Admission only needs the parent to cover the child once. Finishing needs it
    to cover both, because the child's spend rolls up into the parent's ledger
    (smoke06-osworld-1123h: 7.97 card-hours at the parent, the child's 5.95
    inside it). A parent that serves its own model spends
    ``wall_s x max_concurrent_gpus`` of its own.
    """
    own = float(parent["wall_s"]) * float(parent["max_concurrent_gpus"])
    assert float(parent["gpu_s"]) >= own + float(child["gpu_s"]), (
        "%s budgets gpu_s %s, while its own served card is %s x %s = %s and the child it "
        "carves is %s: the run starts and can exhaust its GPU budget before it finishes"
        % (name, parent["gpu_s"], parent["wall_s"], parent["max_concurrent_gpus"], own,
           child["gpu_s"])
    )


@pytest.mark.parametrize("name,parent,child,served", CASES, ids=[case[0] for case in CASES])
def test_the_same_holds_for_the_token_budget(name, parent, child, served):
    """The next clause of the same refusal, for the configurations that set it."""
    if parent.get("llm_tokens") is None or child.get("llm_tokens") is None:
        pytest.skip("neither side bounds tokens")
    assert float(parent["llm_tokens"]) >= float(child["llm_tokens"]), (
        "%s cannot carve the child token budget it declares" % name)
