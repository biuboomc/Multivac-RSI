"""Step 7 compatibility: every shipped loop block still parses to the structure it did before.

The digests below were computed from base commit 4f945375 (before step 1 of
loop-defined layers), each by that commit's own parser
(``loop_structure.parse_declared_loop``, which ``RunConfig`` uses at load).
Layered configurations are held to their declaration digests in
tests/test_layer_stack.py; this covers every ``loop`` block of every
``examples/run_configs/*.json``, wherever in the file it sits. A ``base_patch``
entry is an overlay, not a declaration, and is not parsed on its own.

``session_positions`` (mixed mode, v02/d4-mixed-mode) is a run-level key that
``RunConfig`` pops before parsing, like ``driver``. Its one example,
val_epfl6_rsihub_mixed.json, came from that lane; its digest is from this
parser, and the d4 lane's own parser gives the same structure for it.
"""
from __future__ import annotations

import json
from pathlib import Path

from multivac_rsi.loop_patch import digest
from multivac_rsi.loop_structure import parse_declared_loop

ROOT = Path(__file__).resolve().parents[1]
#: Run-level keys ``RunConfig`` pops before it parses the structure, so a shipped
#: block that carries one still has to parse here. ``gate_timeout_s`` (the gate
#: evaluation's own wait, split from ``reference_timeout_s``) joined them and this
#: list did not: it stayed green only until a shipped configuration used the key,
#: and then said "loop structure declares what nothing reads: gate_timeout_s" about
#: a configuration the loader accepts.
DROP = ("rounds", "driver", "reference_timeout_s", "gate_timeout_s", "deadline",
        "selection", "session_positions")

LOOP_DIGESTS = {
    # Acceptance #9-#14 (AISLE colour-matching-safety). Each two-layer stack's lower
    # run is the single-layer run of the same algorithm, so the pairs share a digest:
    # 09 with 12, 10 with 13, 11 with 14. That is the claim their commit makes.
    "accept_09_color_safety_l1_gepa.json#.loop": "988e81055c21",
    "accept_10_color_safety_l1_hill_climb.json#.loop": "bb01b7be08ff",
    "accept_11_color_safety_l1_opro.json#.loop": "e091a222ad36",
    "accept_12_color_safety_l2_l0_gepa_lower.json#.loop": "988e81055c21",
    "accept_13_color_safety_l2_l0_hill_climb_lower.json#.loop": "bb01b7be08ff",
    "accept_14_color_safety_l2_l0_opro_lower.json#.loop": "e091a222ad36",
    # The smoke variants of those six: two submissions instead of thirty, shorter
    # wall and ending reserves, nothing else. Each one's digest is its formal
    # original's, which is what "the smoke run has the same shape" means here --
    # the attempts and the deadline are not in the structure (``DROP``), so a
    # variant that moved an operation would show up as a digest that differs.
    "smoke_accept_09_color_safety_l1_gepa.json#.loop": "988e81055c21",
    "smoke_accept_10_color_safety_l1_hill_climb.json#.loop": "bb01b7be08ff",
    "smoke_accept_11_color_safety_l1_opro.json#.loop": "e091a222ad36",
    "smoke_accept_12_color_safety_l2_l0_gepa_lower.json#.loop": "988e81055c21",
    "smoke_accept_13_color_safety_l2_l0_hill_climb_lower.json#.loop": "bb01b7be08ff",
    "smoke_accept_14_color_safety_l2_l0_opro_lower.json#.loop": "e091a222ad36",
    "epfl_lut6_synthesis_loop_l0_configured.json#.loop": "6dd90512a128",
    "val_epfl6_flashrsi.json#.loop": "4e8f069d61d4",
    "val_epfl6_gepa.json#.loop": "568544c1225c",
    "val_epfl6_panel.json#.loop": "4a46bdee5df3",
    "val_epfl6_rsihub.json#.loop": "38770792d5d7",
    "val_epfl6_rsihub_mixed.json#.loop": "7b7b4c7f3961",
    "val_epfl6_rsihub_probe.json#.loop": "2de8f7db3cdf",
    "val_tasr26_flashrsi.json#.loop": "384e664072bf",
    "val_tasr26_rsihub.json#.loop": "81633cc51f48",
}


def shipped_loops() -> dict:
    out = {}

    def walk(value, path, name):
        if isinstance(value, dict):
            for key, item in value.items():
                here = path + "." + key
                if key == "base_patch":
                    continue
                if key == "loop" and isinstance(item, dict) and item:
                    declared = {k: v for k, v in item.items() if k not in DROP}
                    out[name + "#" + here] = digest(parse_declared_loop(declared)).split(":")[1][:12]
                walk(item, here, name)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, f"{path}[{index}]", name)

    for path in sorted((ROOT / "examples/run_configs").glob("*.json")):
        walk(json.loads(path.read_text(encoding="utf-8")), "", path.name)
    return out


def test_every_shipped_loop_block_parses_to_the_structure_it_did_before():
    assert shipped_loops() == LOOP_DIGESTS


def test_the_check_only_sweep_names_every_example_config():
    import importlib.util
    spec = importlib.util.spec_from_file_location("check_examples", ROOT / "scripts/check_examples.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    names = module.example_names(ROOT)
    assert names == sorted(path.stem for path in (ROOT / "examples/run_configs").glob("*.json"))
    assert module.command("val_epfl6_gepa", "sweep-x")[-3:] == ["val_epfl6_gepa", "sweep-x", "--check-only"]


#: Evaluation leases are **not** drawn from the run's own ``budget.lease_count``.
#: The solver-checker plugin opens an evaluator scope with a budget of its own
#: (``solver_checker.py``: ``lease_count=self.limits["max_evaluator_leases"]``),
#: and that option defaults to ``SOLVER_CHECKER_DEFAULT_EVALUATOR_LEASES`` below.
#: One evaluation costs two ``heval`` leases (one solver lease per shard, then one
#: checker lease), so a run that evaluates more than ~200 times silently runs the
#: evaluator scope out of leases hours in -- which is what this guard is for.
SOLVER_CHECKER_DEFAULT_EVALUATOR_LEASES = 400
#: Evaluation leases **per attempt** as the 11-23 smokes of the six colour-safety
#: acceptance runs actually spent them (two attempts each, steady-state lap; the
#: reference evaluation and the finals are added separately below). These are
#: measurements, not a property of the algorithm: an algorithm that evaluates more
#: candidates per lap moves its own number, and then this guard has to be re-measured.
COLOR_SAFETY_EVAL_LEASES_PER_ATTEMPT = {
    "accept_09_color_safety_l1_gepa": 6,
    "accept_10_color_safety_l1_hill_climb": 5,
    "accept_11_color_safety_l1_opro": 11,
    "accept_12_color_safety_l2_l0_gepa_lower": 6,
    "accept_13_color_safety_l2_l0_hill_climb_lower": 6,
    "accept_14_color_safety_l2_l0_opro_lower": 11,
}
#: The reference evaluation (2) plus the two finals passes (4), in leases.
COLOR_SAFETY_EVAL_LEASES_FIXED = 6
#: ``accept-smoke-rules.md``: a ceiling with less than 1.3x headroom over the
#: measured projection is raised to at least 1.5x before the formal run.
COLOR_SAFETY_MIN_HEADROOM = 1.5


def test_every_colour_safety_config_can_pay_for_the_evaluations_its_attempts_need():
    seen = {}
    for path in sorted((ROOT / "examples/run_configs").glob("*color_safety*.json")):
        config = json.loads(path.read_text(encoding="utf-8"))
        options = config.get("task_setup", {}).get("options", {})
        evaluation = options.get("evaluation", {})
        if evaluation.get("plugin") != "solver-checker":
            continue
        stem = path.stem
        if stem.startswith("smoke_"):
            stem = stem.split("smoke_", 1)[1]
        per_attempt = COLOR_SAFETY_EVAL_LEASES_PER_ATTEMPT.get(stem)
        if per_attempt is None:
            continue
        attempts = options["overrides"]["iteration_stop"]["max_attempts"]
        ceiling = evaluation.get("options", {}).get(
            "max_evaluator_leases", SOLVER_CHECKER_DEFAULT_EVALUATOR_LEASES)
        need = attempts * per_attempt + COLOR_SAFETY_EVAL_LEASES_FIXED
        seen[path.name] = (need, ceiling)
        assert ceiling >= need * COLOR_SAFETY_MIN_HEADROOM, (
            path.name + ": " + str(attempts) + " attempts need " + str(need)
            + " evaluator leases and the evaluator scope is capped at " + str(ceiling))
    assert len(seen) == 12, seen


def test_no_colour_safety_session_lease_expires_before_the_loop_can_end_gracefully():
    """A loop deadline is read off the run's wall, so the lease has to outlast it.

    ``loop.deadline.remaining_wall_s`` is the reserve the loop keeps back, and
    the loop decides at each round boundary by reading the **run's** remaining
    wall budget (``loop_host.py``: ``left = float(budget.remaining().wall_s)``;
    it arms only once ``left <= reserve``). The Agent session, meanwhile, sits in
    a lease whose timeout is ``agent.timeout_s`` plus its grace
    (``run_config.py``: ``agent_cpu_lease_spec(timeout_s=session_timeout + grace)``).
    So a configuration whose ``agent.timeout_s`` is below its ``budget.wall_s``
    has its session killed on the lease timeout while the loop still believes it
    has wall left: no deadline, no fixed final evaluation, no ``result.json`` --
    the loop just stops existing. Above it, the session's own limit becomes
    ``wall - reserve`` (``_session_spent_with_reserve``) and an over-long run ends
    the way it is designed to: fewer submissions, finals paid out of the reserve.
    """
    seen = {}
    for path in sorted((ROOT / "examples/run_configs").glob("*color_safety*.json")):
        config = json.loads(path.read_text(encoding="utf-8"))
        reserve = config.get("loop", {}).get("deadline", {}).get("remaining_wall_s")
        if reserve is None:
            continue
        session = config["agent"]["timeout_s"]
        wall = config["task_setup"]["options"]["overrides"]["budget"]["wall_s"]
        seen[path.name] = (session, wall)
        assert session >= wall, (
            path.name + ": the Agent session lease expires at " + str(session)
            + " s + grace, before the run's wall of " + str(wall)
            + " s that the loop's deadline is measured against")
    assert len(seen) == 12, seen
