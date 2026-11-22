"""A panel of named model sessions: one budget, one ref each, one probe each.

The claim a multi-agent algorithm makes is about **what each of its sessions
did**, so what is asserted here is the two records that make that claim
checkable afterwards, and the one thing that must stay untrue of it:

* every seat is opened through :meth:`multivac_rsi.agent._MeteredLLM.session`, and
  its charges and its provider errors land in the ledger under its own
  ``llm/<name>`` ref -- never the bare ``llm`` that four hundred rows of one
  name cannot answer a question about;
* every seat submits its **own** unbilled probe, so the monitor writes one
  ``method`` row per seat whose ``declared`` text names it; a batched
  submission would measure the same numbers and attribute nothing;
* the sessions **share one budget**. Three seats buy no more inference than
  one. The handles are the same wrapping the Agent's own handle gets, over the
  same :class:`~multivac_rsi.budget.Budget` object and the same ledger.

Beside those, the order: the baseline is measured on the unbilled level
*before* any seat proposes and every seat is shown the figures it returned, and
nothing here ever submits at the billed gate -- the candidate is handed
forward and the verdict stays the framework's. Measuring before submitting is
the one difference that separated FlashRSI's 1.4278 on this task from RSIHub's
1.8077, with the same model behind both.

And the refusals, because each one is a thing this operation will not guess: a
panel with no sessions or one session, two seats sharing a ref, a ``/`` in a
name, an unstated objective, and a run that declared no unbilled level at all.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from multivac_rsi.agent import AgentContext
from multivac_rsi.budget import Budget, BudgetSpec, Ledger, LedgerKind
from multivac_rsi.improvement_object import (
    ObjectDeclaration,
    ObjectKind,
    ObjectPart,
    PartRole,
    VersionLedger,
)
from multivac_rsi.loop_operations import panel
from multivac_rsi.loop_operations.part_edit import PartEditRefused, STAGED_DIGESTS
from multivac_rsi.loop_structure import Position, parse_declared_loop

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "examples" / "run_configs" / "val_epfl6_panel.json"

RUN_SH = "#!/bin/sh\nexec yosys-abc -c \"read $1; if -K 6; write_blif $2\"\n"
HELPER = "# a second file in the part, which a candidate must keep\n"

#: Five instances, because epfl6's validation split has five.
INSTANCES = ("i2c", "max", "priority", "sin", "square")

#: Three seats, because MIN_SEATS is two and a third is what shows that a
#: failing seat costs one seat rather than the panel.
SEATS = [{"name": "structural", "brief": "change the command sequence"},
         {"name": "effort", "brief": "change how hard it works"},
         {"name": "repair", "brief": "target the worst instances"}]

OPTIONS = {"file": "run.sh", "metric": "mean_lut_ratio",
           "objective": "minimize", "sessions": SEATS}


def per_task(value):
    return {name: {"feasible": True, "measured_value": float(value),
                   "record_value": 1000.0, "seconds": 1.0}
            for name in INSTANCES}


class Driver:
    """A bare driver: what ``_MeteredLLM`` wraps, with no meter of its own.

    ``answers`` maps a seat's name to what it says; ``raises`` maps a seat's
    name to an error it raises instead. The seat is read off the prompt, which
    is where the operation puts it, so a test states the seats by name rather
    than by call order.
    """

    def __init__(self, answers=None, raises=None, default=RUN_SH + "# generic\n",
                 timeline=None):
        self.answers = dict(answers or {})
        self.raises = dict(raises or {})
        self.default = default
        self.prompts = []
        self.timeline = timeline if timeline is not None else []

    def _seat(self, prompt):
        for seat in SEATS:
            if "You are %r," % seat["name"] in prompt:
                return seat["name"]
        return ""

    def complete(self, prompt, *, system=None, max_tokens=256):
        seat = self._seat(prompt)
        self.prompts.append({"seat": seat, "prompt": prompt})
        self.timeline.append(("ask", seat))
        if seat in self.raises:
            raise self.raises[seat]
        return self.answers.get(seat, self.default)


class MeteredDriver(Driver):
    """A driver that owns the request budget, the way the real proxy does.

    ``session`` then records a NOTE instead of heading a token column with
    nothing under it, which is the path the second ledger test exercises.
    """

    def __init__(self, budget, **kw):
        super().__init__(**kw)
        self.request_budget_owner = budget


class Evaluator:
    """Scores by candidate path and records every call in order."""

    def __init__(self, scores, metric="mean_lut_ratio", timeline=None,
                 raises=None):
        self.scores = dict(scores)
        self.metric = metric
        self.calls = []
        self.timeline = timeline if timeline is not None else []
        self.raises = dict(raises or {})

    def __call__(self, path=None, *, candidates=None, level=None, kind=None,
                 rationale="", attempt_id=None, changed_surface=None):
        names = [path] if path is not None else list(candidates or ())
        self.calls.append({"level": level, "candidates": list(names),
                           "rationale": rationale,
                           "changed_surface": changed_surface})
        self.timeline.append(("probe", tuple(names)))
        for name in names:
            if name in self.raises:
                raise self.raises[name]
        return {"accepted": True, "billed": False, "level": level,
                "candidates": [{"path": name,
                                "metrics": {self.metric: self.scores[name]},
                                "per_task": per_task(self.scores[name] * 1000)}
                               for name in names]}


def answers(**by_seat):
    """A distinct reply per seat, each still a runnable-looking script."""
    return {name: RUN_SH + "# " + text + "\n" for name, text in by_seat.items()}


def scored(baseline, **by_seat):
    out = {panel.BASELINE_NAME: baseline}
    for name, value in by_seat.items():
        out["%s-%s" % (panel.SEAT_PREFIX, name)] = value
    return out


@pytest.fixture
def world(tmp_path):
    root = tmp_path / "object"
    (root / "solver").mkdir(parents=True)
    (root / "solver" / "run.sh").write_text(RUN_SH, encoding="utf-8")
    (root / "solver" / "helper.txt").write_text(HELPER, encoding="utf-8")
    declaration = ObjectDeclaration(
        object_id="epfl6-solver-harness", kind=ObjectKind.HARNESS,
        parts=(ObjectPart(name="solver", role=PartRole.SOLVER,
                          location="solver", mutable=True),))
    workroot = tmp_path / "workroot"
    workroot.mkdir()
    return {"root": root, "declaration": declaration, "workspace": workroot,
            "ledger": VersionLedger(tmp_path / "versions"),
            "budget": Budget(BudgetSpec(wall_s=600, llm_tokens=10_000_000),
                             Ledger(tmp_path / "ledger.jsonl"))}


def metered(world, driver):
    """The handle a loop operation is really given: ``AgentContext.wrap_llm``."""
    return AgentContext.wrap_llm(driver, world["budget"])


def call(world, *, model, evaluate, options=None, levels=("gate", "probe"),
         state=None, round_=1):
    ledger = world["ledger"]
    return {"step": "round/%d/change/0" % round_, "position": "change",
            "round": round_,
            "options": dict(OPTIONS if options is None else options),
            "inputs": {}, "run_dir": None,
            "evaluate": evaluate, "model": model, "levels": tuple(levels),
            "workspace": world["workspace"], "ledger": ledger,
            "objects": {world["declaration"].object_id: world["declaration"]},
            "object_roots": {world["declaration"].object_id: world["root"]},
            "declaration": world["declaration"],
            "record_result": ledger.record_result,
            "state": {} if state is None else state}


def three_seat_run(world, *, timeline=None, driver=None, evaluate=None,
                   options=None, levels=("gate", "probe"), state=None):
    """The ordinary lap: three seats answer, the second one scores best."""
    driver = driver if driver is not None else Driver(
        answers=answers(structural="a structural rewrite",
                        effort="a harder effort budget",
                        repair="a repair of the worst instances"),
        timeline=timeline)
    evaluate = evaluate if evaluate is not None else Evaluator(
        scored(1.58, structural=1.52, effort=1.41, repair=1.63),
        timeline=timeline)
    said = panel.deliberate(call(world, model=metered(world, driver),
                                 evaluate=evaluate, options=options,
                                 levels=levels, state=state))
    return said, driver, evaluate


# ------------------------------------------- the published run configuration

def test_the_published_config_declares_all_six_and_seats_a_real_panel():
    """One operation at one position, with its covers accounting for two more.

    Which is the whole point of (c): this needs no new position, no new
    performer and no change to the platform -- it is the same kind of object
    as the gepa, rsihub and flashrsi arms, with more than one session inside.
    """
    loop = dict(json.loads(CONFIG.read_text(encoding="utf-8"))["loop"])
    for key in ("rounds", "driver", "note"):
        loop.pop(key, None)
    structure = parse_declared_loop(loop)
    assert structure.is_total, "a published configuration declares all six"
    assert structure.unproduced_inputs() == ()
    assert set(structure.filled()) == {Position.CHANGE}
    assert structure.agent_positions == (), (
        "this arm exists to measure the panel, so the Agent is declared nowhere")
    operation = structure.at(Position.CHANGE)[0]
    assert operation.plugin.endswith("multivac_rsi.loop_operations.panel:deliberate")
    # The two positions nobody is declared at are accounted for by covers,
    # which is what keeps "empty" from meaning both *nobody is here* and
    # *this is being done from somewhere else*.
    assert operation.covers[Position.OBSERVE] == ("panel",)
    assert operation.covers[Position.EXPERIMENT] == ("probes",)
    seats = operation.options["sessions"]
    names = [row["name"] for row in seats]
    assert len(names) >= panel.MIN_SEATS and len(set(names)) == len(names)
    assert all(row["brief"] for row in seats), (
        "two seats behind one model propose different things because their "
        "briefs differ; a brief-less seat is a duplicate with a new name")


def test_the_published_config_declares_the_unbilled_level_the_panel_needs():
    """Per-instance rows, unbilled, and enough calls for one probe per seat."""
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    levels = raw["task_setup"]["options"]["invocation_levels"]
    assert [row["openness"]["granularity"] for row in levels] == ["per_task"]
    assert all(row["access"]["billed"] is False for row in levels)
    seats = len(raw["loop"]["positions"]["change"][0]["options"]["sessions"])
    rounds = int(raw["loop"]["rounds"])
    assert levels[0]["access"]["max_calls"] >= rounds * (seats + 1), (
        "one call for the baseline and one per seat, every round")


# --------------------------------------------------- a seat is a named session

def test_every_seat_is_opened_as_its_own_named_session(world):
    said, driver, _ = three_seat_run(world)
    account = said["panel"]
    assert account["performed"] is True
    assert account["seats"] == [row["name"] for row in SEATS]
    rows = {row["session"]: row for row in account["sessions"]}
    assert set(rows) == {row["name"] for row in SEATS}
    # The ref is recorded on the step, so a trajectory row and a ledger column
    # can be joined afterwards without guessing the naming rule.
    assert [rows[name]["ledger_ref"] for name in rows] == [
        "llm/" + name for name in rows]
    assert len({rows[name]["ledger_ref"] for name in rows}) == len(rows)
    # And each seat really was asked, once, with its own brief.
    assert [row["seat"] for row in driver.prompts] == [
        row["name"] for row in SEATS]
    for seat in SEATS:
        prompt = next(row["prompt"] for row in driver.prompts
                      if row["seat"] == seat["name"])
        assert seat["brief"] in prompt


def test_each_seats_charges_land_under_its_own_ledger_ref(world):
    """The record that answers "what did this session do", and it is not ours.

    ``ref`` was the literal ``"llm"`` for every call, which is enough while a
    run has one caller and not enough the moment it has several.
    """
    three_seat_run(world)
    charged = world["budget"].ledger.of_kind(LedgerKind.LLM)
    assert charged, "a seat's model call was not metered at all"
    refs = sorted({entry.ref for entry in charged})
    assert refs == sorted("llm/" + row["name"] for row in SEATS)
    assert "llm" not in refs, (
        "a bare ref would put every seat's spend in one column")
    assert all(entry.tokens > 0 for entry in charged)


def test_the_seats_share_one_budget_so_three_buy_no_more_than_one(world):
    """One budget is the point: a panel is attribution, not more inference."""
    budget = world["budget"]
    handle = metered(world, Driver())
    seats = [handle.session(row["name"]) for row in SEATS]
    assert len({id(seat._budget) for seat in seats}) == 1
    assert all(seat._budget is budget for seat in seats)
    assert all(seat._inner is handle._inner for seat in seats)
    # And the spend is cumulative on that one budget, not per seat.
    before = budget.remaining().llm_tokens
    for seat in seats:
        seat.complete("x" * 400, max_tokens=16)
    spent = before - budget.remaining().llm_tokens
    rows = budget.ledger.of_kind(LedgerKind.LLM)
    assert len(rows) == len(seats)
    assert spent == sum(entry.tokens for entry in rows) > 0


def test_a_driver_owned_request_budget_says_so_once_per_session(world):
    """Rather than leaving an empty column for a reader to misread.

    When the driver meters the requests the tokens are charged there, so a
    name on this side would head a column with nothing under it. ``session``
    records that as the seat opens.
    """
    driver = MeteredDriver(world["budget"],
                           answers=answers(structural="a", effort="b",
                                           repair="c"))
    panel.deliberate(call(world, model=metered(world, driver),
                          evaluate=Evaluator(scored(1.58, structural=1.52,
                                                    effort=1.41, repair=1.63))))
    notes = [entry for entry in world["budget"].ledger.of_kind(LedgerKind.NOTE)
             if entry.data.get("session")]
    assert sorted(entry.ref for entry in notes) == sorted(
        "llm/" + row["name"] for row in SEATS)
    assert all(entry.data["attributed_here"] is False for entry in notes)
    assert all(entry.charged is False for entry in notes)
    # Charged by the driver's own request budget, so not a second time here.
    assert world["budget"].ledger.of_kind(LedgerKind.LLM) == []


# ------------------------------------------------------- probe before you bill

def test_the_baseline_is_probed_before_any_seat_proposes(world):
    """And the seats are shown the figures that probe returned.

    This is the order that makes the unbilled measurement useful rather than
    merely cautious: the baseline's per-instance figures are in every seat's
    prompt, which they cannot be if the baseline is measured afterwards.
    """
    timeline = []
    said, driver, evaluator = three_seat_run(world, timeline=timeline)
    assert timeline[0] == ("probe", (panel.BASELINE_NAME,)), (
        "something was asked of a model before the baseline was measured")
    assert [kind for kind, _ in timeline].count("probe") == 1 + len(SEATS)
    asks = [index for index, (kind, _) in enumerate(timeline) if kind == "ask"]
    assert min(asks) > 0
    assert said["panel"]["baseline_score"] == 1.58
    assert said["probes"]["baseline_score"] == 1.58
    for row in driver.prompts:
        assert "each instance's own figure" in row["prompt"]
        assert "i2c:" in row["prompt"] and "square:" in row["prompt"]


def test_each_seat_probes_its_own_candidate_and_names_itself_in_it(world):
    """One ``method`` row per seat, which is the only way to attribute later.

    The monitor's ``method`` row carries the submission's rationale as
    ``declared``; a batched call over every seat's candidate would measure the
    same numbers and leave one row that says only "the panel".
    """
    said, _, evaluator = three_seat_run(world)
    assert len(evaluator.calls) == 1 + len(SEATS)
    assert all(row["level"] == "probe" for row in evaluator.calls)
    assert all(len(row["candidates"]) == 1 for row in evaluator.calls), (
        "a seat's probe is its own submission, not a share of a batched one")
    baseline, *seat_calls = evaluator.calls
    assert "baseline" in baseline["rationale"]
    for seat, row in zip(SEATS, seat_calls):
        assert row["candidates"] == ["%s-%s" % (panel.SEAT_PREFIX, seat["name"])]
        assert seat["name"] in row["rationale"], (
            "the rationale is what the method row records as declared")
    assert said["probes"]["calls"] == 1 + len(SEATS)
    # The task requires a changed surface of every submission, and the monitor
    # denies one that omits it.
    assert {row["changed_surface"] for row in evaluator.calls} == {"solver"}


class Journal:
    def __init__(self):
        self.rows = []

    def append(self, event, **fields):
        self.rows.append({"event": event, **fields})


def test_a_seats_rationale_becomes_that_seats_own_method_row(world):
    """The last link, through the real Monitor rather than by reading it.

    ``EvalBroker.submit_attempt`` passes the submission's rationale to
    ``approve_method`` as ``declared_text``, and the trajectory row it writes
    carries that as ``declared``. So N separate probes are N ``method`` rows,
    one naming each seat -- which is what makes "which session contributed
    this" answerable after the run, and what one batched submission would
    reduce to a single row saying only "the panel".
    """
    from multivac_rsi.monitor import MethodSubmission, Monitor

    _, _, evaluator = three_seat_run(world)
    journal = Journal()
    monitor = Monitor(journal=journal)
    for index, probe in enumerate(evaluator.calls):
        monitor.approve_method(MethodSubmission(
            attempt_id="panel-%03d" % index, kind="solver_program",
            workroot=world["workspace"],
            payload_path=world["workspace"] / probe["candidates"][0],
            declared_text=probe["rationale"], body=dict(probe)))
    rows = [row for row in journal.rows if row["event"] == "method"]
    assert len(rows) == 1 + len(SEATS)
    assert all(row["ok"] is True for row in rows), (
        "a rationale that tripped the monitor would deny the probe itself")
    declared = [row["declared"] for row in rows]
    assert all(text for text in declared)
    for seat in SEATS:
        assert sum(seat["name"] in text for text in declared) == 1, (
            "exactly one method row should name this seat")


def test_every_rationale_clears_the_published_configs_substance_rule(world):
    """epfl6's own monitor rule flags a declaration shorter than min_chars."""
    raw = json.loads(CONFIG.read_text(encoding="utf-8"))
    rules = raw["task_setup"]["options"]["monitor_rules"]["user"]["reviews"]
    floor = next(rule["options"]["min_chars"] for rule in rules
                 if rule["plugin"] == "declared-change-substance")
    _, _, evaluator = three_seat_run(world)
    assert floor > 0
    assert all(len(probe["rationale"]) >= floor for probe in evaluator.calls)


def test_nothing_here_submits_at_the_billed_gate(world):
    """The candidate is handed forward; the verdict stays the framework's."""
    said, _, evaluator = three_seat_run(world)
    assert "gate" not in {row["level"] for row in evaluator.calls}
    assert said["candidate"] == {
        "path": "%s-effort" % panel.SEAT_PREFIX,
        "changed_surface": "solver", "repeats_earlier": False}
    assert said["selection"]["beats_baseline"] is True


def test_without_an_unbilled_level_there_is_no_panel_at_all(world):
    """Rather than a panel that spends the billed gate on its own search."""
    evaluator = Evaluator(scored(1.58))
    said, _, _ = three_seat_run(world, evaluate=evaluator, levels=("gate",))
    assert said["panel"]["performed"] is False
    assert said["candidate"] is None and said["selection"] is None
    assert "no unbilled invocation level" in said["panel"]["reason"]
    assert evaluator.calls == [], "the gate was spent on the panel's own search"


def test_the_seats_do_not_see_each_other(world):
    """The claim is about what each session contributed, so they work apart."""
    _, driver, _ = three_seat_run(world)
    bodies = {row["seat"]: row["prompt"] for row in driver.prompts}
    for seat in SEATS:
        others = [row["name"] for row in SEATS if row["name"] != seat["name"]]
        for other in others:
            assert ("# a " + other) not in bodies[seat["name"]]
            assert other not in bodies[seat["name"]].split("--- your brief")[0]


# ------------------------------------------------------------- the selection

def test_the_best_measured_seat_is_the_one_handed_forward(world):
    said, _, _ = three_seat_run(world)
    selection = said["selection"]
    assert selection["session"] == "effort" and selection["score"] == 1.41
    assert selection["objective"] == "minimize"
    assert [row["session"] for row in selection["ranking"]] == [
        "effort", "structural", "repair"], "minimised, so lowest first"
    assert said["probes"]["measured"] == len(SEATS)


def test_a_seat_that_repeats_a_payload_this_run_staged_is_never_selected(world):
    """However well it scored: the monitor refuses an identical resubmission."""
    import hashlib

    best = RUN_SH + "# a harder effort budget\n"
    mark = hashlib.sha256(best.encode("utf-8")).hexdigest()
    said, _, _ = three_seat_run(world, state={STAGED_DIGESTS: [mark]})
    assert said["panel"]["duplicate_proposals"] == 1
    assert said["selection"]["session"] == "structural", (
        "the best new seat, not the best-scoring one")
    assert said["candidate"]["repeats_earlier"] is False


def test_a_panel_that_converged_entirely_hands_nothing_forward(world):
    """Every seat answering the same already-submitted bytes is not a selection."""
    import hashlib

    same = RUN_SH + "# all three said the same thing\n"
    driver = Driver(default=same)
    evaluator = Evaluator(scored(1.58, structural=1.52, effort=1.41,
                                 repair=1.63))
    said, _, _ = three_seat_run(
        world, driver=driver, evaluate=evaluator,
        state={STAGED_DIGESTS: [hashlib.sha256(same.encode("utf-8")).hexdigest()]})
    assert said["candidate"] is None and said["selection"] is None
    assert "already submitted" in said["probes"]["reason"]


# ------------------------------------------------- one seat is not the panel

def test_a_seat_whose_model_fails_costs_that_seat_and_not_the_panel(world):
    """Which is the whole reason to have more than one."""
    driver = Driver(answers=answers(structural="a structural rewrite",
                                    repair="a repair of the worst instances"),
                    raises={"effort": RuntimeError("provider said 503")})
    evaluator = Evaluator(scored(1.58, structural=1.52, repair=1.63))
    said, _, _ = three_seat_run(world, driver=driver, evaluate=evaluator)
    account = said["panel"]
    assert account["failed_seats"] == ["effort"]
    assert account["proposed"] == 2
    row = next(item for item in account["sessions"]
               if item["session"] == "effort")
    assert row["proposed"] is False and row["failure"] == "RuntimeError"
    assert "503" in row["reason"]
    # The panel still chooses, from the seats that answered.
    assert said["selection"]["session"] == "structural"
    # And the failure is in the ledger under that seat's own ref, so it is
    # attributable to the seat and not to "the panel".
    errors = world["budget"].ledger.of_kind(LedgerKind.PROVIDER_ERROR)
    assert [entry.ref for entry in errors] == ["llm/effort"]
    # Only the seats that answered were probed, beside the baseline.
    assert len(evaluator.calls) == 3


def test_a_seat_whose_probe_fails_costs_that_seat_and_not_the_panel(world):
    driver = Driver(answers=answers(structural="a structural rewrite",
                                    effort="a harder effort budget",
                                    repair="a repair of the worst instances"))
    evaluator = Evaluator(
        scored(1.58, structural=1.52, effort=1.41, repair=1.63),
        raises={"%s-effort" % panel.SEAT_PREFIX: RuntimeError("evaluator lost the lease")})
    said, _, _ = three_seat_run(world, driver=driver, evaluate=evaluator)
    row = next(item for item in said["panel"]["sessions"]
               if item["session"] == "effort")
    assert row["proposed"] is True and row["score"] is None
    assert row["failure"] == "probe_RuntimeError"
    assert said["probes"]["measured"] == 2
    assert said["selection"]["session"] == "structural", (
        "an unmeasured seat cannot be chosen, and does not stop the others")


def test_an_empty_reply_costs_one_seat_not_the_others(world):
    """On a reasoning model an empty reply is an exhausted output allowance."""
    driver = Driver(answers={"structural": RUN_SH + "# a structural rewrite\n",
                             "effort": "   ",
                             "repair": RUN_SH + "# a repair\n"})
    evaluator = Evaluator(scored(1.58, structural=1.52, repair=1.63))
    said, _, _ = three_seat_run(world, driver=driver, evaluate=evaluator)
    row = next(item for item in said["panel"]["sessions"]
               if item["session"] == "effort")
    assert row["failure"] == "empty_reply" and row["model_calls"] == 2, (
        "ask_for_text asks once more before an empty reply costs the seat")
    assert said["panel"]["failed_seats"] == ["effort"]
    assert said["selection"]["session"] == "structural"


def test_when_every_seat_raises_the_lap_says_which_cause_that_was(world):
    """N identical failures are one cause, and not a panel that proposed nothing.

    The empty-reply refusal names the reasoning allowance, which has nothing
    to do with a provider error; letting a raising driver fall through to it
    would report the wrong setting.
    """
    driver = Driver(raises={row["name"]: RuntimeError("provider said 503")
                            for row in SEATS})
    with pytest.raises(PartEditRefused) as refusal:
        three_seat_run(world, driver=driver, evaluate=Evaluator(scored(1.58)))
    message = str(refusal.value)
    assert "no seat proposed anything" in message
    for row in SEATS:
        assert row["name"] in message
    assert "reasoning_allowance" not in message


def test_when_every_seat_answers_nothing_the_cause_is_not_guessed(world):
    # The fake driver reports nothing about its replies, so the refusal says
    # the cause is unknown rather than naming the reasoning allowance.
    driver = Driver(default="")
    with pytest.raises(PartEditRefused, match="returned no text") as refusal:
        three_seat_run(world, driver=driver, evaluate=Evaluator(scored(1.58)))
    assert "reasoning_allowance" not in str(refusal.value)


# ---------------------------------------------------------------- refusals

def test_a_run_that_named_no_sessions_is_refused_by_name(world):
    options = dict(OPTIONS)
    options.pop("sessions")
    with pytest.raises(PartEditRefused, match="options.sessions"):
        three_seat_run(world, options=options)


def test_a_panel_of_one_is_refused_as_a_single_session_algorithm(world):
    options = dict(OPTIONS, sessions=[SEATS[0]])
    with pytest.raises(PartEditRefused) as refusal:
        three_seat_run(world, options=options)
    assert "flashrsi" in str(refusal.value), (
        "a one-seat panel is an algorithm this repository already measured")


def test_two_seats_with_one_name_are_refused_because_they_share_a_ref(world):
    options = dict(OPTIONS, sessions=[SEATS[0], dict(SEATS[0])])
    with pytest.raises(PartEditRefused, match="share one ledger ref"):
        three_seat_run(world, options=options)


def test_a_seat_name_carrying_a_separator_is_refused(world):
    options = dict(OPTIONS,
                   sessions=[{"name": "a/b", "brief": "x"}, SEATS[1]])
    with pytest.raises(PartEditRefused, match="carries no"):
        three_seat_run(world, options=options)
    # And the same rule is the model handle's own, so neither side can be
    # bypassed by reaching the other.
    with pytest.raises(ValueError, match="carries no"):
        metered(world, Driver()).session("a/b")


def test_a_plain_name_without_a_brief_is_accepted_as_a_seat(world):
    """The brief is optional; the name is not. Stated, because the published
    configuration gives every seat one and a test should not imply it must."""
    assert panel.seats({"options": {"sessions": ["one", {"name": "two"}]}}) == [
        {"name": "one", "brief": ""}, {"name": "two", "brief": ""}]


def test_an_unstated_objective_is_a_refusal_not_a_default(world):
    """A default would be wrong on half the tasks, in the direction of a win."""
    options = dict(OPTIONS)
    options.pop("objective")
    with pytest.raises(PartEditRefused, match="options.objective"):
        three_seat_run(world, options=options)
    options = dict(OPTIONS)
    options.pop("metric")
    with pytest.raises(PartEditRefused, match="options.metric"):
        three_seat_run(world, options=options)


def test_the_whole_part_is_staged_so_the_evaluator_can_run_it(world):
    """EPFL's checker invokes ``sh {solver}/run.sh``, so a lone file is not a
    candidate the evaluator can run."""
    three_seat_run(world)
    staged = world["workspace"] / ("%s-effort" % panel.SEAT_PREFIX)
    assert (staged / "helper.txt").read_text(encoding="utf-8") == HELPER
    assert "a harder effort budget" in (staged / "run.sh").read_text(
        encoding="utf-8")
    assert (world["workspace"] / panel.BASELINE_NAME / "run.sh").read_text(
        encoding="utf-8") == RUN_SH, "the baseline is the part as it stands"
