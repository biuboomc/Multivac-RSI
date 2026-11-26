"""The rule that picks the candidate a finished run designates.

The platform has always designated the attempt with the best **recorded**
primary score. That is correct for every score a run has configured so far,
because each attempt's number is a property of that attempt alone, so the
number written down when it was submitted is still true at the end.

An official score need not work that way. ROADEF 2026 ranks a solution against
the pool of every other submitted solution, so an attempt's score is a property
of the *pool*, and the number recorded when it was submitted is stale the
moment another attempt completes. Reducing the history to one recorded maximum
cannot express that rule, and reducing it with the old rule picks the wrong
candidate: measured on run #1, the old primary took a single value across 31
evaluations while the pool rank separated 26 of them.

So an evaluation may declare its own rule and choose over the final pool. The
facts verified here:

* **Default off.** A plugin that declares nothing gets the behaviour it has
  today, byte for byte, and every configured task today declares nothing.
* **One insertion point, every ending.** The declaration is read in
  ``_designate_best_scored``, the single designation path all six triggers
  funnel into, so a declared rule reaches the deadline ending and the
  unselected fallback alike -- no per-trigger and no per-layer special case.
* **A broken rule cannot pass for a finished run.** A comparator that raises,
  declines, or names an attempt this run never scored falls back to the
  recorded best *and leaves a line saying so*. Silently designating the
  recorded maximum would let a run whose selection rule never ran look
  normally finished.
* **The reported number and the designated candidate cannot disagree**, because
  the ending that reports without selecting reads the same rule.
"""
from pathlib import Path
from types import SimpleNamespace

import pytest


#: Two completed attempts of one TASR26 run, with their recorded primary
#: (``worst_instance_mlu``, minimized). The recorded best is ``att-7c1``; under
#: the official pool rank it is the *other* one that wins, which is the whole
#: reason a rule of its own exists. Both numbers are real readings from the
#: 11-26 replay.
#: Each entry also says where that attempt's own receipts are, which a rule
#: that has to read them needs and nothing else may carry.
RECEIPTS = '/srv/runs/r-9f2c/heval/evaluation_runs/'
POOL = ({'attempt_id': 'att-7c1d4e', 'score': 0.737021,
         'evaluation_run_dir': RECEIPTS + 'att-7c1d4e'},
        {'attempt_id': 'att-9b4a02', 'score': 0.741388,
         'evaluation_run_dir': RECEIPTS + 'att-9b4a02'})

BEST = {'attempt_id': 'att-7c1d4e', 'score': 0.737021, 'scored_attempts': 2,
        'completed_attempts': 2, 'direction': 'minimize',
        'metric': 'worst_instance_mlu', 'split': 'setB',
        'measured_on': 'final_protocol'}


#: ``final_config=None`` is itself a case under test (a task declaring no final
#: protocol), so the fixture's default cannot be ``None``.
_DECLARED = object()


def _setup(*, comparator=None, pool=POOL, best=BEST, overrides=None, final_config=_DECLARED):
    """A ConfiguredTaskSetup carrying only what designation reads."""
    from multivac_rsi.task_setups.configured import ConfiguredTaskSetup

    def designate_unselected(attempt_id):
        broker.selected_attempt_id = attempt_id
        return {'attempt_id': attempt_id, 'selected': True, 'selected_by': 'host_fallback'}

    broker = SimpleNamespace(selected_attempt_id=None,
                             best_scored_attempt=lambda: best,
                             scored_attempts=lambda: pool,
                             designate_unselected=designate_unselected,
                             selected_reference_id=None)
    plugin = SimpleNamespace(selection_free=False,
                             final=lambda context, broker: {'ok': True, 'metrics': {'score': 0.84}})
    if comparator is not None:
        plugin.designate_final_attempt = comparator
    setup = ConfiguredTaskSetup.__new__(ConfiguredTaskSetup)
    setup.plugin = plugin
    setup.context = None
    setup.final_config = {'candidates': ['selected']} if final_config is _DECLARED else final_config
    setup.overrides = dict(overrides or {})
    setup.broker = broker
    return setup


def _host(noted):
    return SimpleNamespace(trajectory_journal=lambda: SimpleNamespace(
        append=lambda event, **fields: noted.append((event, fields))))


def _designate(setup, noted):
    return setup._designate_best_scored(
        _host(noted), events='operator_handover', trigger='operator_finish', agent_stop='session_end')


def _events(noted, suffix):
    return [fields for event, fields in noted if event.endswith(suffix)]


# ------------------------------------------------------------------ default off

def test_an_evaluation_that_declares_no_rule_designates_the_recorded_best():
    """Today's behaviour, and what every configured task still gets."""
    noted = []
    designated = _designate(_setup(), noted)

    assert designated['attempt_id'] == 'att-7c1d4e'
    assert designated['select'] == 'best_scored'
    assert _events(noted, '_designated')[0]['select'] == 'best_scored'


def test_a_broker_that_cannot_report_the_pool_designates_the_recorded_best():
    """A declared rule still cannot break a broker that has no pool to give.

    Not a hypothetical shape: the pool accessor is new in this commit, so any
    broker older than it -- a resumed run's, a layer's stand-in -- has none.
    """
    noted = []
    setup = _setup(comparator=lambda pool: 'att-9b4a02')
    del setup.broker.scored_attempts
    designated = _designate(setup, noted)

    assert designated['attempt_id'] == 'att-7c1d4e'
    assert designated['select'] == 'best_scored'
    assert _events(noted, '_rule_unused')


# -------------------------------------------------------- a rule that does run

def test_a_declared_rule_chooses_over_the_pool_and_not_by_the_recorded_number():
    """The designated candidate is the rule's, and so is the score reported for it.

    The chosen attempt's own recorded primary travels with it. Carrying the
    *best* attempt's number onto the *chosen* attempt would label one
    attempt's measurement with another's.
    """
    noted = []
    designated = _designate(_setup(comparator=lambda pool: 'att-9b4a02'), noted)

    assert designated['attempt_id'] == 'att-9b4a02'
    assert designated['select'] == 'plugin_comparator'
    assert designated['gate_score'] == 0.741388


def test_a_rule_may_report_its_own_numbers_onto_the_receipt():
    """Including both of its scores for one attempt, and why they differ.

    A pool rank recorded at submit time and recomputed at the end are
    different numbers for the same attempt. A receipt that carried only one of
    them would make the run's own selection unreproducible by a reader.
    """
    noted = []
    setup = _setup(comparator=lambda pool: {
        'attempt_id': 'att-9b4a02', 'official_points_at_submit': 7.43, 'pool_at_submit': 12,
        'official_points_final': 5.81, 'pool_at_final': 31,
        'why_different': 'the pool grew from 12 to 31 completed attempts'})
    designated = _designate(setup, noted)

    assert designated['rule_report']['official_points_at_submit'] == 7.43
    assert designated['rule_report']['official_points_final'] == 5.81
    assert designated['rule_report']['pool_at_final'] == 31
    assert 'why_different' in _events(noted, '_designated')[0]['rule_report']


def test_the_rule_sees_every_scored_attempt_of_the_run():
    """The pool it is handed is the final one, not what was known at submit time."""
    seen = []

    def comparator(pool):
        seen.append(tuple(item['attempt_id'] for item in pool))
        return 'att-9b4a02'

    _designate(_setup(comparator=comparator), [])
    assert seen == [('att-7c1d4e', 'att-9b4a02')]


# ----------------------------------------------- a rule that does not deliver

@pytest.mark.parametrize('comparator, refusal', [
    (lambda pool: (_ for _ in ()).throw(ZeroDivisionError('pool size 0')), 'rule_failed'),
    (lambda pool: None, 'rule_declined'),
    (lambda pool: 'att-never-scored', 'rule_refused'),
])
def test_a_rule_that_does_not_deliver_falls_back_and_leaves_a_line(comparator, refusal):
    """Fall back to the recorded best, and say in the journal that it happened.

    The silent version of this is the defect: a run whose selection rule never
    ran would report a normally designated candidate, and nothing in the record
    would show that the rule the evaluation declared had no part in it.
    """
    noted = []
    designated = _designate(_setup(comparator=comparator), noted)

    assert designated['attempt_id'] == 'att-7c1d4e'
    assert designated['select'] == 'best_scored'
    unused = _events(noted, '_rule_unused')
    assert len(unused) == 1 and refusal in unused[0]


def test_a_run_with_nothing_scored_designates_nothing_whatever_the_rule_says():
    """A rule cannot conjure a candidate out of a run that measured none."""
    noted = []
    setup = _setup(comparator=lambda pool: 'att-9b4a02', best=None, pool=())
    assert _designate(setup, noted) is None
    assert _events(noted, '_skipped')


def test_a_task_with_no_final_protocol_does_not_consult_the_rule():
    """Designation needs a measurement on the designated candidate.

    Checked before the rule runs, so a task that would report nothing anyway
    does not get to run a comparator whose answer it cannot use.
    """
    asked = []
    setup = _setup(comparator=lambda pool: asked.append(pool) or 'att-9b4a02', final_config=None)
    assert _designate(setup, []) is None
    assert asked == []


# ------------------------------------------- the same rule on the other paths

def test_the_rule_reaches_an_ending_that_designates_through_another_trigger():
    """One insertion point, so the unselected fallback gets it too.

    This is what makes the mechanism general rather than one ending's special
    case -- and it is the same for a run at any depth, because every layer
    finalizes through this one path.
    """
    noted = []
    setup = _setup(comparator=lambda pool: 'att-9b4a02',
                   overrides={'unselected_fallback': 'best_scored'})
    report = setup.finalize(_host(noted), None, {'ok': False, 'stop': 'transport_error'})

    assert report['fallback']['attempt_id'] == 'att-9b4a02'
    assert report['fallback']['select'] == 'plugin_comparator'


def test_an_ending_that_reports_without_selecting_reads_the_same_rule():
    """On the finalization path. Otherwise the number in the report and the
    candidate a selection would have picked are chosen by two different rules,
    and a reader comparing one run against another is comparing two things."""
    setup = _setup(comparator=lambda pool: 'att-9b4a02')
    summary = setup.scored_so_far()

    assert summary['best_scored_attempt']['attempt_id'] == 'att-9b4a02'
    assert summary['select_rule'] == 'plugin_comparator'


def test_an_ending_that_reports_without_selecting_names_the_default_rule_too():
    """A report that names its rule only when the rule is unusual leaves the
    reader to infer the usual one."""
    assert _setup().scored_so_far()['select_rule'] == 'best_scored'


# ------------------------------------------- what a rule may and may not fill

def test_a_rule_cannot_fill_a_field_that_says_the_gate_measured_it():
    """A ``gate_`` prefix is an assertion about who measured the number.

    The rule here returns a whole forged record. Every field of the note that
    is the platform's own statement has to be the platform's: a receipt whose
    ``gate_score`` holds a pool rank, under a ``gate_metric`` still naming the
    gate's own metric, reads as reproducible and is not -- and a reader
    comparing that number across runs would be comparing a pool rank against a
    worst-instance load, with nothing in the name to warn them.
    """
    noted = []
    designated = _designate(_setup(comparator=lambda pool: {
        'attempt_id': 'att-9b4a02', 'score': 0.0, 'metric': 'FORGED-metric',
        'split': 'FORGED-split', 'direction': 'FORGED-direction',
        'measured_on': 'FORGED-protocol', 'scored_attempts': 999,
        'completed_attempts': 888, 'gate_score': -1.0, 'select': 'FORGED-rule'}), noted)
    note = _events(noted, '_designated')[0]

    # The chosen attempt's own recorded primary, not the rule's 0.0.
    assert designated['gate_score'] == 0.741388 and note['gate_score'] == 0.741388
    assert note['gate_metric'] == 'worst_instance_mlu' and note['gate_split'] == 'setB'
    assert (note['scored_attempts'], note['completed_attempts']) == (2, 2)
    assert note['select'] == 'plugin_comparator'
    # Everything it sent is still on the receipt -- under its own key.
    assert note['rule_report']['metric'] == 'FORGED-metric'


def test_a_rule_cannot_forge_the_record_a_stopless_report_carries():
    """The no-selection summary carries the whole record, and the review found
    a forged ``measured_on`` leaving on exactly this path -- the designation
    note never carried it, so asserting there would prove nothing about it.
    """
    summary = _setup(comparator=lambda pool: {
        'attempt_id': 'att-9b4a02', 'measured_on': 'FORGED-protocol',
        'direction': 'FORGED-direction', 'split': 'FORGED-split',
    }).scored_so_far()['best_scored_attempt']

    assert summary['direction'] == 'minimize'
    assert summary['measured_on'] == 'final_protocol'
    assert summary['split'] == 'setB'
    assert summary['attempt_id'] == 'att-9b4a02' and summary['score'] == 0.741388
    assert summary['rule_report']['measured_on'] == 'FORGED-protocol'


def test_the_rule_report_is_absent_when_the_rule_reports_nothing():
    """An empty key would say the rule had an account and it was empty."""
    noted = []
    designated = _designate(_setup(comparator=lambda pool: 'att-9b4a02'), noted)

    assert 'rule_report' not in designated
    assert 'rule_report' not in _events(noted, '_designated')[0]


# ------------------------------------------------ the stop path asks no rule

def test_a_stop_does_not_run_the_rule_at_all():
    """The controller's stop handler is the one path that must not depend on
    plugin code returning. Its ``try/except`` turns an exception into a
    recorded field, but a loop or an unbounded read there simply never writes
    the stop report -- and a wall clock would turn a hang into a wait.
    """
    asked = []
    setup = _setup(comparator=lambda pool: asked.append(pool) or 'att-9b4a02')
    summary = setup.scored_so_far(consult_rule=False)

    assert asked == []
    assert summary['best_scored_attempt']['attempt_id'] == 'att-7c1d4e'


def test_a_stop_report_keeps_the_shape_its_schema_declares():
    """It is written to ``control/stopped_scored_attempts.json`` under a
    declared schema version, with readers under its pre-rename name. A stop
    applied no selection rule, so naming one would also be a statement about
    something that did not happen.
    """
    assert _setup().scored_so_far(consult_rule=False) == {'best_scored_attempt': BEST}
    assert set(_setup(comparator=lambda pool: 'att-9b4a02').scored_so_far(
        consult_rule=False)) == {'best_scored_attempt'}


def test_a_broker_that_cannot_report_its_pool_is_not_blamed_on_the_rule():
    """Two statements, two causes: the broker failing to produce a pool is not
    the rule failing. Recording it as ``rule_failed`` would send the next
    reader to the plugin."""
    noted = []

    def exploding_pool():
        raise RuntimeError('the broker lost its scores')

    setup = _setup(comparator=lambda pool: 'att-9b4a02')
    setup.broker.scored_attempts = exploding_pool
    designated = _designate(setup, noted)

    assert designated['attempt_id'] == 'att-7c1d4e'
    unused = _events(noted, '_rule_unused')[0]
    assert 'rule_unusable' in unused and unused['pool_error_type'] == 'RuntimeError'
    assert 'rule_failed' not in unused


# ----------------------------------------- where the attempts' receipts are

def _mentions_a_path(value) -> bool:
    if isinstance(value, str):
        return 'evaluation_runs' in value
    if isinstance(value, dict):
        return any(_mentions_a_path(item) for item in value.values()) or any(
            _mentions_a_path(key) for key in value)
    if isinstance(value, (list, tuple)):
        return any(_mentions_a_path(item) for item in value)
    return False


def test_the_pool_tells_the_rule_where_each_attempt_kept_its_receipts():
    """A pool rank has to read the other attempts' own measurements, and only
    the Host knows where it put them. A rule left to work the location out for
    itself would depend on a layout the platform is free to change."""
    seen = []
    _designate(_setup(comparator=lambda pool: seen.append(pool) or 'att-9b4a02'), [])

    assert [item['evaluation_run_dir'] for item in seen[0]] == [
        RECEIPTS + 'att-7c1d4e', RECEIPTS + 'att-9b4a02']


def test_that_location_reaches_the_rule_and_nothing_else():
    """It is a path on the Host's disk. The designated candidate, the journal
    note and the summary a stopped run reports all travel onto a run report,
    and none of them has any use for it."""
    noted = []
    setup = _setup(comparator=lambda pool: 'att-9b4a02')
    designated = _designate(setup, noted)

    assert designated['attempt_id'] == 'att-9b4a02'
    assert not _mentions_a_path(designated), designated
    assert not _mentions_a_path(_events(noted, '_designated')[0])
    assert not _mentions_a_path(setup.scored_so_far())
    assert not _mentions_a_path(setup.scored_so_far(consult_rule=False))


def test_a_rule_that_hands_the_location_back_does_not_get_it_reported():
    """Dropped on the way out rather than trusted not to be sent: the rule is
    plugin code, and a receipt is not the place to find out it echoed a path."""
    noted = []
    designated = _designate(_setup(comparator=lambda pool: {
        'attempt_id': 'att-9b4a02', 'official_points_final': 5.81,
        'evaluation_run_dir': RECEIPTS + 'att-9b4a02'}), noted)

    assert designated['rule_report']['official_points_final'] == 5.81
    assert not _mentions_a_path(designated)
    assert not _mentions_a_path(_events(noted, '_designated')[0])


def test_on_a_real_broker_the_pool_points_at_the_directory_it_wrote(tmp_path):
    """Not a stand-in for this one: the field has to be the directory the
    broker actually wrote that attempt's receipts to, and the two surfaces
    derived from a scored attempt -- the recorded best, and the projection the
    Agent is shown -- must carry no path at all.
    """
    from multivac_rsi.adapters import EvaluationReceipt
    from multivac_rsi.eval_broker import EvalBroker
    from multivac_rsi.eval_contract import load_eval_profile

    class Adapter:
        name = "pool-evaluator"

        def prepare(self, target, *, run_dir):
            return run_dir / "prepared.json"

        def score(self, value, target, *, run_dir):
            return EvaluationReceipt(adapter=self.name, evaluator_fingerprint="eval@sha256:test",
                                     model_fingerprint=target["execution_context"]["candidate_sha256"],
                                     metrics={"score": 0.75})

        def receipt(self):
            return None

        def project_feedback(self, receipt, *, policy):
            return {"metrics": {"score": receipt.metrics["score"]}}

    (tmp_path / "candidate.bin").write_bytes(b"candidate")
    broker = EvalBroker.open(
        load_eval_profile(Path(__file__).parents[1]
                          / "src/multivac_rsi/eval_profiles/stub_multi_control.json"),
        workroot=tmp_path, run_dir=tmp_path / "heval", evaluation_adapter=Adapter(),
        evaluation_target={"suite": "pool-suite"})
    assert broker.submit_attempt({"kind": "custom_candidate", "path": "candidate.bin",
                                  "rationale": "a pool member", "changed_surface": "weights"})["accepted"]

    pool = broker.scored_attempts()
    assert len(pool) == 1
    directory = Path(pool[0]["evaluation_run_dir"])
    assert directory.is_dir(), directory
    assert directory.name == pool[0]["attempt_id"]

    assert not _mentions_a_path(broker.best_scored_attempt())
    assert not _mentions_a_path(broker.last_result())


def test_the_agent_visible_result_fields_do_not_name_it():
    """The whitelist the Agent's view of a result is filtered by. Naming the
    field there would hand the Agent a Host path, so this is the line that has
    to go red if anyone adds it."""
    from multivac_rsi import heval

    assert "evaluation_run_dir" not in heval.AGENT_VISIBLE_RESULT_FIELDS
