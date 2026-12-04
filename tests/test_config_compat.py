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

from multivac_rsi.iteration_stop import NO_TARGET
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
        "selection", "session_positions", "library", "algorithm", "algorithm_options",
        "defaults", "inherit_task_defaults")
#: A shipped loop block that parses, used below to ask the loader what it drops.
#: One of the trunk's own, not one of the acceptance configurations, so the probe
#: outlives them.
PROBE_LOOP_CONFIG = "val_epfl6_gepa.json"
#: A value of the right shape for each key in :data:`DROP`, so that the probe
#: fails only on the key being dropped or not, never on the value.
DROP_PROBE_VALUES = {"rounds": 1, "driver": {"harness": "dsh"}, "reference_timeout_s": 60,
                     "gate_timeout_s": 60, "deadline": {"remaining_wall_s": 60},
                     "selection": {"unselected_fallback": "none"},
                     "session_positions": {"timeout_s": 60},
                     "library": "rsihub:hill_climb", "algorithm": "hill_climb",
                     "algorithm_options": {}, "defaults": {}, "inherit_task_defaults": False}


def loader_drops(key, value) -> bool:
    """Does ``RunConfig.loop_structure()`` drop this run-level key before parsing?

    ``DROP`` used to be a hand-written mirror of what the loader pops, and the
    loader pops its keys one literal line at a time
    (``RunConfig.loop_structure``), so there is no constant to import. This asks
    it instead, which closes the direction that rots toward false green: a key
    removed from the loader while ``DROP`` keeps stripping it would hide a
    configuration that declares a key nothing reads.

    The answer is readable because a key the loader does not pop reaches
    ``LoopStructure.from_dict``, which refuses it by name ("loop structure
    declares what nothing reads").
    """
    from multivac_rsi.run_config import RunConfig
    base = json.loads((ROOT / "examples/run_configs" / PROBE_LOOP_CONFIG).read_text(
        encoding="utf-8"))["loop"]
    block = {name: item for name, item in base.items() if name not in DROP}
    block[key] = value
    config = RunConfig.__new__(RunConfig)
    object.__setattr__(config, "loop", block)
    try:
        config.loop_structure()
    except Exception:                           # noqa: BLE001 - any refusal means "not dropped"
        return False
    return True


def test_the_run_level_keys_this_sweep_strips_are_the_ones_the_loader_drops():
    """``DROP`` is checked against the producer, not kept in step with it by hand."""
    dropped = {key for key, value in DROP_PROBE_VALUES.items() if loader_drops(key, value)}
    assert dropped == set(DROP), (
        "the loader no longer drops %s, so stripping it here would hide a configuration "
        "that declares a key nothing reads" % sorted(set(DROP) - dropped))
    # The probe has to be able to say no, or the assertion above passes on anything.
    assert not loader_drops("no_such_run_level_key", 1), (
        "the probe cannot tell a dropped key from an undropped one: "
        "LoopStructure.from_dict accepted a key nothing reads")

LOOP_DIGESTS = {
    # Acceptance #9-#14 (AISLE colour-matching-safety). Each two-layer stack's lower
    # run is the single-layer run of the same algorithm, so the pairs share a digest:
    # 09 with 12, 10 with 13, 11 with 14. That is the claim their commit makes.
    "accept_09_color_safety_l1_gepa.json#.loop": "7ef54c0091df",
    "accept_10_color_safety_l1_hill_climb.json#.loop": "e478b4e86444",
    "accept_11_color_safety_l1_opro.json#.loop": "9b17775cb1a8",
    "accept_12_color_safety_l2_l0_gepa_lower.json#.loop": "7ef54c0091df",
    "accept_13_color_safety_l2_l0_hill_climb_lower.json#.loop": "e478b4e86444",
    "accept_14_color_safety_l2_l0_opro_lower.json#.loop": "9b17775cb1a8",
    # The smoke variants of those six: two submissions instead of thirty, shorter
    # wall and ending reserves, nothing else. Each one's digest is its formal
    # original's, which is what "the smoke run has the same shape" means here --
    # the attempts and the deadline are not in the structure (``DROP``), so a
    # variant that moved an operation would show up as a digest that differs.
    "smoke_accept_09_color_safety_l1_gepa.json#.loop": "7ef54c0091df",
    "smoke_accept_10_color_safety_l1_hill_climb.json#.loop": "e478b4e86444",
    "smoke_accept_11_color_safety_l1_opro.json#.loop": "9b17775cb1a8",
    "smoke_accept_12_color_safety_l2_l0_gepa_lower.json#.loop": "7ef54c0091df",
    "smoke_accept_13_color_safety_l2_l0_hill_climb_lower.json#.loop": "e478b4e86444",
    "smoke_accept_14_color_safety_l2_l0_opro_lower.json#.loop": "9b17775cb1a8",
    "epfl_lut6_synthesis_loop_l0_configured.json#.loop": "7b8f3a180fb2",
    "val_epfl6_flashrsi.json#.loop": "a479554ffd02",
    "val_epfl6_gepa.json#.loop": "9a1e2301b4aa",
    "val_epfl6_panel.json#.loop": "4a46bdee5df3",
    "val_epfl6_rsihub.json#.loop": "d35196086db3",
    "val_epfl6_rsihub_mixed.json#.loop": "f216dafe1b09",
    "val_epfl6_rsihub_probe.json#.loop": "acc8922150c1",
    "val_tasr26_flashrsi.json#.loop": "5757c3bbafea",
    "val_tasr26_rsihub.json#.loop": "feefa7cc5eb6",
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
#: and that option's default is read from the plugin itself by
#: :func:`solver_checker_default_evaluator_leases` below -- it was a hand-written
#: 400 here, which a change to the plugin's own default would have drifted past in
#: silence. One evaluation costs two ``heval`` leases (one solver lease per shard,
#: then one checker lease), so a run that evaluates more than ~200 times silently
#: runs the evaluator scope out of leases hours in -- which is what this guard is for.


def solver_checker_default_evaluator_leases() -> int:
    """The plugin's own default for ``max_evaluator_leases``, from its signature."""
    import inspect

    from multivac_rsi_evals_solvers.solver_checker import SolverCheckerEvaluation
    default = inspect.signature(SolverCheckerEvaluation.__init__).parameters[
        "max_evaluator_leases"].default
    assert isinstance(default, int) and not isinstance(default, bool), default
    return default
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
    # The universe is the acceptance configurations of this task, formal and smoke:
    # ``aisle_color_safety_openloop_configured.json`` is the task's own shipped run
    # and has no measured per-attempt cost of ours. Narrowing the glob rather than
    # skipping what the table does not name is what lets the loop below fail on a
    # configuration nobody measured, instead of passing by reading nothing: a
    # thirteenth acceptance configuration used to be skipped in silence, and the
    # count below could not see it, because the count only ever went up.
    configs = sorted(set((ROOT / "examples/run_configs").glob("accept_*color_safety*.json"))
                     | set((ROOT / "examples/run_configs").glob("smoke_accept_*color_safety*.json")))
    for path in configs:
        config = json.loads(path.read_text(encoding="utf-8"))
        options = config.get("task_setup", {}).get("options", {})
        evaluation = options.get("evaluation", {})
        if evaluation.get("plugin") != "solver-checker":
            continue                      # the stacks' upper runs: the layer plugin, no evaluations of their own
        stem = path.stem
        if stem.startswith("smoke_"):
            stem = stem.split("smoke_", 1)[1]
        per_attempt = COLOR_SAFETY_EVAL_LEASES_PER_ATTEMPT.get(stem)
        assert per_attempt is not None, (
            path.name + " is an acceptance configuration of this task whose per-attempt "
            "evaluation cost was never measured; measure it and add it to "
            "COLOR_SAFETY_EVAL_LEASES_PER_ATTEMPT rather than letting this guard skip it")
        attempts = options["overrides"]["iteration_stop"]["max_attempts"]
        ceiling = evaluation.get("options", {}).get(
            "max_evaluator_leases", solver_checker_default_evaluator_leases())
        need = attempts * per_attempt + COLOR_SAFETY_EVAL_LEASES_FIXED
        seen[path.name] = (need, ceiling)
        assert ceiling >= need * COLOR_SAFETY_MIN_HEADROOM, (
            path.name + ": " + str(attempts) + " attempts need " + str(need)
            + " evaluator leases and the evaluator scope is capped at " + str(ceiling))
    assert len(seen) == 12, seen


#: What the 11-23 smoke runs measured, per formal colour-safety configuration: the
#: wall of the first lap and of the second, in seconds. Each pair is the span
#: between ``loop_started`` and the first ``loop_framework_evaluation`` event, then
#: between that one and the next, read from the loop's own journal -- for the three
#: stacks, the lower run's journal, because the lower run is what walks laps.
#:
#: These are MEASUREMENTS OF SIX PARTICULAR RUNS, not properties of the algorithms.
#: Two laps cannot separate growth from variance: three of the six had a second lap
#: SHORTER than the first, and #13's longer second lap is the one in which the layer
#: above it swapped the algorithm. Nothing here may be edited to make an assertion
#: pass. The only honest way to move a pair is to run the smoke again and read the
#: new journal, and a wall raised or lowered without re-measuring is exactly the
#: mistake this guard exists to catch.
COLOR_SAFETY_MEASURED_LAPS = {
    "accept_09_color_safety_l1_gepa.json": (1463, 569),
    "accept_10_color_safety_l1_hill_climb.json": (836, 751),
    "accept_11_color_safety_l1_opro.json": (2546, 3310),
    "accept_12_color_safety_l2_l0_gepa_lower.json": (1040, 1564),
    "accept_13_color_safety_l2_l0_hill_climb_lower.json": (708, 1626),
    "accept_14_color_safety_l2_l0_opro_lower.json": (2079, 1026),
}
#: How much worse than measured the per-lap growth may turn out while thirty
#: submissions still fit. A judgement, not a measurement: with two points the slope
#: is an upper bound on nothing, so the wall buys the right to be wrong about it by
#: this much. Raising this number is a decision to buy more wall, and lowering it is
#: a decision to accept a run that stops a lap short.
COLOR_SAFETY_SLOPE_MARGIN = 0.20


def test_every_colour_safety_wall_carries_thirty_submissions_at_a_worse_slope():
    """The acceptance bar is thirty submissions, so the wall is sized from the slope.

    If the laps grow linearly -- first lap ``a``, each lap ``s`` longer than the
    one before -- then ``n`` submissions cost ``n*a + s*n*(n-1)/2``. The loop may
    only spend ``wall - reserve`` on laps: ``loop.deadline.remaining_wall_s`` is
    held back so the deadline hand-over can pay for the final evaluation, and
    ``_session_spent_with_reserve`` holds the session to the same figure. So the
    wall carries thirty submissions at a slope ``(1 + MARGIN)`` times the measured
    one exactly when

        n*a + s*n*(n-1)/2*(1 + MARGIN)  <=  wall - reserve

    with ``n`` read from the configuration's own stop bounds rather than written in
    here. The one-off costs -- the reference evaluation, the Agent's own session
    after the laps -- are not in the sum; they are seconds and minutes against a
    margin of hours, and the finals are what the reserve is for.

    This is the check that was missing when the wall was 518,400: #13 needed
    500,436 s and had 500,400 s, and nothing in the tree could tell. A mutation
    that puts any of these walls back where it was fails here.
    """
    configs = sorted((ROOT / "examples/run_configs").glob("accept_*color_safety*.json"))
    assert configs, "the acceptance configurations this guard sizes were not found"
    seen = {}
    for path in configs:
        config = json.loads(path.read_text(encoding="utf-8"))
        options = config["task_setup"]["options"]
        stop = options["overrides"].get("iteration_stop")
        if stop is None:
            # An upper run of a stack: it walks no laps of its own, and the lower
            # configuration it names is in this sweep under its own name.
            assert "_l2_l0_" in path.name and not path.name.endswith("_lower.json"), (
                path.name + " declares no iteration_stop and is not a stack's upper run, so "
                "this guard does not know whether it walks laps")
            continue
        attempts = stop["max_attempts"]
        assert stop["min_attempts"] == attempts, (
            path.name + ": the floor and the cap differ, so the number of laps the wall has "
            "to pay for is not " + str(attempts))
        wall = options["overrides"]["budget"]["wall_s"]
        reserve = options["overrides"]["final_reserve_s"]
        armed = config["loop"]["deadline"]["remaining_wall_s"]
        assert armed == reserve, (
            path.name + ": the loop arms its deadline at " + str(armed) + " s left but the run "
            "keeps back " + str(reserve) + " s, so the wall available for laps is not one number")
        measured = COLOR_SAFETY_MEASURED_LAPS.get(path.name)
        assert measured is not None, (
            path.name + " is a formal colour-safety configuration that walks laps, so its two "
            "measured lap walls belong in COLOR_SAFETY_MEASURED_LAPS rather than letting this "
            "guard skip it")
        first, second = measured
        slope = max(0, second - first)
        pairs = attempts * (attempts - 1) // 2
        need = attempts * first + pairs * slope * (1 + COLOR_SAFETY_SLOPE_MARGIN)
        usable = wall - reserve
        seen[path.name] = (need, usable)
        assert need <= usable, (
            path.name + ": " + str(attempts) + " submissions at a slope "
            + str(int(COLOR_SAFETY_SLOPE_MARGIN * 100)) + "% worse than the measured "
            + str(slope) + " s/lap need " + str(int(need)) + " s of laps, and the wall of "
            + str(wall) + " s less the " + str(reserve) + " s reserve leaves "
            + str(usable) + " s")
    assert set(seen) == set(COLOR_SAFETY_MEASURED_LAPS), (
        sorted(set(seen) ^ set(COLOR_SAFETY_MEASURED_LAPS)))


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


#: Evaluation leases **per attempt** as the three finished TASR26 formal runs
#: spent them: 260, 264 and 264 lease rows in each run's
#: ``evaluator_host/ledger.jsonl`` over 33 evaluations (30 attempts, one
#: reference, two final candidates). Four shards, one solver lease and one
#: checker lease each. A measurement of those runs, not a property of the task:
#: a different ``shards`` moves it, and then this has to be measured again.
#: What the worst-instance TASR26 line's stop threshold must stay under. The ask
#: was "the worst instance's maximum link utilisation below 0.3", and this number
#: is that 0.3: the bound itself, never a value a configuration may equal.
WORST_INSTANCE_INTENDED_BELOW = 0.3
TASR26_EVAL_LEASES_PER_ATTEMPT = 8
#: The reference evaluation and the two final passes, in leases.
TASR26_EVAL_LEASES_FIXED = 24
#: What an attempt leaves on disk, measured on ``tasr26acc01-20261124a``
#: (two layers, 30 attempts, 1.5 GiB and 13 492 files in its run directory):
#: 50 MiB and 450 files per attempt, plus about 19 MiB for the third level's own
#: journals and ledgers, whose per-attempt growth is the 0.49 MiB an attempt adds
#: to each level's ``compute_device.jsonl``. Measurements of one run of this task
#: on this platform, not a property of the algorithm: an attempt that writes more
#: moves them, and then so does everything derived from them below.
TASR26_MIB_PER_ATTEMPT = 69
TASR26_FILES_PER_ATTEMPT = 630
#: What one run of this line may take of the shared volume. Not a quota the
#: platform enforces -- a declared share, so that raising the attempts a run may
#: make is also a decision about disk. The volume held 941 GiB free when this was
#: written, and other lanes run on it.
TASR26_RUN_DISK_SHARE_GIB = 200
#: Where a file count stops being a number and becomes an operational fact: a
#: tree of this many files is slow to walk, slow to copy and slow to delete, and
#: a tool that reads it has to stream rather than glob. Named here because the
#: attempts a run may make is what decides it.
TASR26_FILES_WORTH_SAYING = 1_000_000
#: Seconds per attempt, measured on ``tasr26acc01-20261124a``: the median gap
#: between its 30 ``eval_started`` events (its last twenty gaps were 19-23
#: minutes, of which about 14 are the evaluation itself).
TASR26_SECONDS_PER_ATTEMPT = 1284
#: How many attempts each worst-instance configuration's evaluator scope has to
#: pay for. **Neither number is a stop.** That line ends at its score threshold
#: or when an operator closes its research; the one ending that arrives on its
#: own is the session clock, so the formal run's figure is derived from that
#: clock below rather than chosen, and the leases are sized past it -- the
#: evaluator scope must never be the first bound the run meets. The smoke's is
#: its ``min_attempts``, because its threshold is met by its first attempt.
TASR26_ATTEMPTS_PAID_FOR = {
    "accept_19_tasr26_layer3_deepseek_dsh.json": 2968,
    "smoke_accept_19_tasr26_layer3_deepseek_dsh.json": 6,
}


def _lower_evaluation(config: dict) -> dict:
    """The base run's evaluation options, wherever this configuration keeps them.

    A stack states them in the layer plugin's ``base_patch``; a base run states
    them itself. Both are read, because the ceiling that matters is the one the
    run that evaluates will have.
    """
    options = config.get("task_setup", {}).get("options", {})
    evaluation = options.get("evaluation", {})
    if evaluation.get("plugin") != "layer":
        return dict(evaluation.get("options") or {})
    for item in evaluation.get("options", {}).get("base_patch", ()):
        if isinstance(item, dict):
            lower = item.get("task_setup", {}).get("options", {}).get("evaluation", {})
            if lower.get("options"):
                return dict(lower["options"])
    return {}


def _lower_metric(stack: dict) -> dict:
    """The decision metric of the base configuration a stack drives."""
    name = stack["base_config"].replace("{config_dir}/", "")
    base = json.loads((ROOT / "examples/run_configs" / name).read_text(encoding="utf-8"))
    return dict(base["task_setup"]["options"]["evaluation"]["options"]["metric"])


def test_the_worst_instance_tasr26_line_can_pay_for_the_evaluations_it_may_make():
    """A run with no attempt limit still has to be able to pay for its attempts.

    Every other bound on that line was raised deliberately and written down;
    this is the one that would otherwise run out in silence hours in, which is
    what the sibling colour-safety guard exists for. The attempt count is not a
    configured limit here, so it is derived from the session clock -- and the
    derivation is asserted too, so the figure in the table above cannot drift
    away from the configuration it describes.
    """
    configs = sorted(set((ROOT / "examples/run_configs").glob("accept_*tasr26_layer3*.json"))
                     | set((ROOT / "examples/run_configs").glob("smoke_accept_*tasr26_layer3*.json"))
                     | set((ROOT / "examples/run_configs").glob("roadef2026_segment_routing_worst*.json")))
    seen = {}
    for path in configs:
        config = json.loads(path.read_text(encoding="utf-8"))
        evaluation = _lower_evaluation(config)
        assert evaluation, path.name + " declares no evaluation options to read a ceiling from"
        attempts = TASR26_ATTEMPTS_PAID_FOR.get(path.name)
        if attempts is None:
            assert path.name == "roadef2026_segment_routing_worst_configured.json", (
                path.name + " is a configuration of the worst-instance TASR26 line whose attempt "
                "count nobody wrote down; work out what it may make and add it to "
                "TASR26_ATTEMPTS_PAID_FOR rather than letting this guard skip it")
            # The base run as shipped: a stack drives it and the stack carries the
            # stop, so it has no attempt count of its own to pay for. It can still be
            # launched on its own, and then it is a different run altogether -- its
            # own package's two-day wall and 200 leases, about 25 attempts -- so that
            # shape is pinned here rather than left for a reader to infer from the
            # absence of a row above. An evaluator ceiling raised for the uncapped
            # line's 2968 attempts belongs only to the stack: this configuration
            # takes the plugin's own default, which covers what its own lease count
            # can pay for.
            own = json.loads((ROOT / "examples/task_packages"
                              / "roadef2026_segment_routing_worst/task_spec.json")
                             .read_text(encoding="utf-8"))["budget"]
            standalone = own["lease_count"] // TASR26_EVAL_LEASES_PER_ATTEMPT
            assert "max_evaluator_leases" not in evaluation, (
                path.name + " sets max_evaluator_leases, and a configuration a stack drives has "
                "no attempt count of its own to derive one from: the plugin default of "
                + str(solver_checker_default_evaluator_leases()) + " covers the "
                + str(standalone) + " attempts its own lease count can pay for")
            assert (standalone * TASR26_EVAL_LEASES_PER_ATTEMPT + TASR26_EVAL_LEASES_FIXED
                    <= solver_checker_default_evaluator_leases()), (
                "launched on its own this configuration would run the evaluator scope out of "
                "leases, so it needs a ceiling of its own after all")
            assert own["wall_s"] < 2592000, (
                "this configuration now carries the uncapped line's wall, so it is no longer the "
                "package's own shape and the sentences above are stale")
            continue
        ceiling = evaluation.get("max_evaluator_leases", solver_checker_default_evaluator_leases())
        need = attempts * TASR26_EVAL_LEASES_PER_ATTEMPT + TASR26_EVAL_LEASES_FIXED
        seen[path.name] = (attempts, need, ceiling)
        assert ceiling >= need, (
            path.name + ": the evaluator scope is capped at " + str(ceiling) + " leases and "
            + str(attempts) + " attempts need " + str(need) + ", so the leases would end the run")
        stack = config["task_setup"]["options"]["evaluation"]["options"]
        lower, = [item for item in stack["base_patch"] if isinstance(item, dict)
                  and "task_setup" in item]
        stop = lower["task_setup"]["options"]["overrides"]["stop"]
        assert stop["mode"] == "score" and "max_attempts" not in stop, (
            path.name + ": this guard is for a run with no attempt limit")
        if path.name.startswith("smoke_"):
            assert attempts == stop["min_attempts"]
        else:
            assert attempts == stack["budget"]["wall_s"] // TASR26_SECONDS_PER_ATTEMPT, (
                "the attempts this run may make is its wall divided by the measured seconds per "
                "attempt; one of the three moved and the table did not")
            metric = _lower_metric(stack)
            if metric["id"] == "official_points":
                # On 2026-11-28 the formal run moved to the official package and
                # metric, with no ending of its own before the operator's finish or
                # the wall. The stop stays ``score`` because only ``score`` holds
                # research open (``EvalBroker._stop_holds_research_open``): under
                # ``agent_decides`` or ``wall_time`` the lower Agent may select at any
                # time, and its selection ends the whole stack. Its threshold is
                # "none" -- no target at all -- rather than a number above the
                # metric's reach. (Not null: this stop sits in a ``base_patch``, a
                # JSON merge patch, whose null deletes the key, and the bound lower
                # run then refused itself at --check-only; test_bound_lower_runs reads
                # every layered example as bound.) The number tried first, 201,
                # "above the 200-point cap", was below the 2400 a 12-instance split
                # sums to, and was only kept from
                # ending the run by a second bug (the target pointed official_points
                # down), under which any infeasible candidate's 0 would have reached it.
                # With no target and no max_attempts or wall_s beside it, research on
                # this line ends only at the operator's finish or at the session's
                # wall clock -- so the line depends on both: the finish path that
                # ends a selected session cleanly (``operator_finish_answered``) and
                # the wall the configuration sets (3,812,195 s).
                assert metric["objective"] == "maximize", metric
                assert stop.get("threshold") == NO_TARGET, (
                    path.name + ": the stop threshold is " + repr(stop.get("threshold")) + "; on "
                    "official_points the formal run has no score target, written \"none\", so that "
                    "no candidate can end it before the operator does")
                # As bound (patches applied, the shape that starts), the same stop is
                # read in test_bound_lower_runs::test_the_formal_run_binds_*.
                continue
            # The threshold carries an intent the number alone cannot: the ask was
            # *strictly* below 0.3, and IterationStop.reached is ``score <= threshold``
            # for a minimised metric, so the configured value has to sit under 0.3 for
            # a split that scores exactly 0.3 to keep the run going. Reverting it to a
            # plain 0.3 passed every other clause in this repository when it was tried
            # on 2026-11-25, which is the reason this assertion exists.
            assert stop["threshold"] < WORST_INSTANCE_INTENDED_BELOW, (
                path.name + ": the stop threshold is " + repr(stop["threshold"]) + ", and a "
                "minimised metric stops at ``score <= threshold``, so this run would also stop at "
                "exactly " + repr(WORST_INSTANCE_INTENDED_BELOW) + " -- which is the value the ask "
                "was strictly below")
    assert len(seen) == 2, seen


def test_the_worst_instance_tasr26_line_fits_the_disk_its_attempts_would_fill():
    """The attempts a run may make is a decision about disk, so the sum is written down.

    The evaluator ceiling on that line was raised from the 8000 the plan proposed
    (about 997 attempts) to 20000 (2018), because an evaluation scope must never
    be the first bound a run meets. What was not recomputed then is what 2018
    attempts leave behind, and the measured per-attempt figures above make that
    about 136 GiB and 1.27 million files in one run directory, with each level's
    ``compute_device.jsonl`` reaching roughly a gigabyte on its own.

    On 2026-11-28 the user asked for no wall limit at all ("时长不限"). Every
    guard here needs a finite number, so the wall became the largest one the
    declared share allows, and the share itself was not raised: 2968 attempts
    (``204800 MiB // 69``), a wall of 3,812,195 s (the largest whose
    ``// 1284`` is 2968, about 44.1 days), 23,768 evaluator leases
    (``2968 * 8 + 24``), 199.99 GiB and about 1.87 million files. Raising the
    wall past that is raising the share, which is a decision about the volume.

    None of that refuses the run -- the volume had 941 GiB free -- but two of them
    are worth knowing before the run rather than during it: the share of a shared
    volume one run takes, and a file count at which walking the tree is itself an
    operation. So the sum is asserted against a declared share, and the file count
    is pinned, which makes the next raise of the ceiling a decision about disk too.
    """
    attempts = TASR26_ATTEMPTS_PAID_FOR["accept_19_tasr26_layer3_deepseek_dsh.json"]
    gib = attempts * TASR26_MIB_PER_ATTEMPT / 1024.0
    files = attempts * TASR26_FILES_PER_ATTEMPT
    assert gib <= TASR26_RUN_DISK_SHARE_GIB, (
        "%d attempts would leave about %.0f GiB in one run directory, past the %d GiB this line "
        "declares for itself: lower max_evaluator_leases, raise the share having looked at the "
        "volume, or say where the rest comes from" % (attempts, gib, TASR26_RUN_DISK_SHARE_GIB))
    assert files >= TASR26_FILES_WORTH_SAYING, (
        "the file count this guard exists to flag has fallen below %d, so either a measurement "
        "moved or the attempts did: re-read the comment above before relaxing this"
        % TASR26_FILES_WORTH_SAYING)
    # The watcher is where this becomes visible while the run is going: it reports
    # an estimate built from these same two figures, so a tree heading for a
    # million files is said out loud rather than found by a full volume.
    assert (TASR26_FILES_PER_ATTEMPT, TASR26_MIB_PER_ATTEMPT) == (630, 69), (
        "watch_l3.py carries these same two figures in its status line; move both together")
