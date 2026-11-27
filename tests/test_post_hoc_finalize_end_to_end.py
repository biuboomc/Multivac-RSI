"""A run that ended without its final, finalized afterwards, end to end.

The fixture is not written by hand. `loop_run(..., rebindable=False)` is the
run `tests/test_configured_loop_survives_a_lost_worker.py` built to reproduce
`acc11o-1124a`: a configured loop runs inside the task setup, the worker is
gone by the time the session is staged, and the task cannot rebind -- so the
real orchestration ends the run with `failure_stage: finalize_staging`,
`agent_stop: not_started`, a closed loop on disk, and no selection and no
final measurement. That is the state all three of #11, #12's lower run and
#14's lower run are in.

So what these tests finalize is a run the platform itself produced and
abandoned, with a real gate state, real attempts and real receipts -- not a
directory this file invented. What they then assert is the pair of properties
the whole design rests on: the run gets the measurement it configured, and the
evidence it already had is untouched.
"""
import hashlib
import json
from pathlib import Path

import pytest

from multivac_rsi import post_hoc_finalize as post_hoc
from multivac_rsi.eval_broker import EvalBroker
from multivac_rsi.run_config import RunConfig, run_from_config
from test_configured_loop_survives_a_lost_worker import _NotRebindable, loop_run


class PostHocLoopSetup(_NotRebindable):
    """That run's task, with the one method a post-hoc finalize needs.

    `_NotRebindable` is the task of the run this starts from: a configured loop
    whose evaluation lives on the worker's own workspace and which cannot
    rebind a replacement, so the run is lost at staging. The method added here
    is what `ConfiguredTaskSetup.bind_worker_for_finalize` does for the real
    task -- resolve the workspace on a lease and open the gate with
    `resume=True` -- and nothing else, because that is all the narrow path
    calls.
    """

    def __init__(self, **options):
        # The run's configuration has to declare the final protocol -- the gate
        # computes the receipt paths from it before anything runs -- and a task
        # setup is handed its own options. This stand-in keeps none of them: its
        # `finalize` is the fixture's, as that file says.
        super().__init__()

    def bind_worker_for_finalize(self, host, package, compute, lease):
        self.workspace = Path(compute.host_mount_path(lease))
        host.bind_eval_session(broker=EvalBroker.open_from_package(
            package, workroot=self.workspace, run_dir=host.run_dir / "heval",
            journal=host.trajectory_journal(), resume=True))

EVIDENCE = ("control/result.json", "heval/broker_state.json", "loop/summary.json",
            "control/monitor_result.json", "monitor_trajectory.jsonl", "ledger.jsonl")


def budget():
    """What an operator authorizes for a 0-card finalize of one run."""
    return post_hoc.PostHocBudget.authorized(evaluations=2, wall_s=600.0, card_hours=0.0)


def abandoned(tmp_path, monkeypatch):
    """One finished run with no final: the platform's own ending, not a fixture."""
    config, made = loop_run(tmp_path, monkeypatch, rebindable=False)

    class Entry:
        name = "loop-worker"

        def load(self):
            return PostHocLoopSetup

    monkeypatch.setattr("multivac_rsi.plugin_reference.metadata.entry_points",
                        lambda: {"multivac_rsi.task_setups": [Entry()]})
    # The runs this is for declare no selection in the loop: the Agent performs
    # it, and the Agent never ran (acc11o-1124a's summary: declared false,
    # performer agent, selected false). A loop that selected for itself has a
    # candidate already and is refused by the gate, which is right.
    launch = Path(config.source_path)
    raw = json.loads(launch.read_text(encoding="utf-8"))
    raw["loop"].pop("selection", None)
    # The protocol the finalize performs is declared in the configuration, which
    # is where the gate reads the receipt labels from before it writes any.
    raw["task_setup"]["options"] = {"final": {"candidates": ["selected"],
                                              "target": {"split": "test"}}}
    launch.write_text(json.dumps(raw), encoding="utf-8")
    config = RunConfig.load(launch)
    with pytest.raises(Exception):
        run_from_config(config)
    result = json.loads((config.run_dir / "control/result.json").read_text(encoding="utf-8"))
    assert result["verdict"]["agent_stop"] == "not_started"
    assert result["candidate"] is None and result["held_out"] is None
    assert result["acceptance"]["selection"] is None
    return config, made


def sha256_of(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evidence_of(run_dir):
    return {name: sha256_of(run_dir / name) for name in EVIDENCE
            if (run_dir / name).is_file()}


def test_a_run_that_lost_its_final_can_be_given_one_afterwards(tmp_path, monkeypatch):
    config, _made = abandoned(tmp_path, monkeypatch)
    before = evidence_of(config.run_dir)
    assert before, "the abandoned run has evidence to protect"

    report = post_hoc.finalize_after_the_fact(config.run_dir, budget=budget(), stamp="s1")

    # The run got what it was configured for: a designated candidate measured
    # by the final protocol, through the same finalization the online path runs.
    assert report["task_finalization"]["ok"] is True

    # And the evidence it already had is byte for byte what it was.
    assert evidence_of(config.run_dir) == before

    # The one file the run gains, and where it points.
    pointer = json.loads(config.run_dir.joinpath(*post_hoc.POINTER_PATH)
                         .read_text(encoding="utf-8"))
    overlay = config.run_dir.joinpath(*post_hoc.OVERLAY_ROOT) / "s1"
    assert pointer["overlay"] == str(overlay)
    # The finalize succeeded; the run's own verdict is still what it was.
    assert pointer["ok"] is True and pointer["run_ok"] is False

    # The receipts are in the overlay, not in the run's own final_evaluation.
    assert (overlay / post_hoc.FINAL_RECEIPT_ROOT).is_dir()
    assert not (config.run_dir / post_hoc.FINAL_RECEIPT_ROOT).exists()
    # Its own result and trajectory too, so the run's remain the run's.
    assert (overlay / "control/result.json").is_file()
    assert (overlay / "monitor_trajectory.jsonl").is_file()


def test_the_finalize_holds_one_lease_and_it_carries_no_card(tmp_path, monkeypatch):
    """Not an argument about the command line: the spec cannot name a card."""
    config, made = abandoned(tmp_path, monkeypatch)
    post_hoc.finalize_after_the_fact(config.run_dir, budget=budget(), stamp="s1")
    # The finalize is its own launch, so it resolves its own backend: this is
    # that one, and the abandoned run's is the first.
    assert len(made) == 2
    backend = made[-1]
    runtime = [unit for unit in backend.units.values()
               if unit.req.spec.role.value in {"agent", "worker"}]
    assert backend.runtime_leases == 1 and len(runtime) == 1
    # Not an argument about the command line: `agent_cpu_lease_spec` takes no
    # gpu argument and refuses a spec that names one.
    assert runtime[0].req.spec.gpu == 0
    # And its time to live is the wall the operator authorized, not the
    # original run's and not a default.
    assert runtime[0].req.spec.timeout_s == 600


def test_no_session_is_started_and_the_journal_says_what_was_bound(tmp_path, monkeypatch):
    config, _made = abandoned(tmp_path, monkeypatch)
    overlay = config.run_dir.joinpath(*post_hoc.OVERLAY_ROOT) / "s1"
    post_hoc.finalize_after_the_fact(config.run_dir, budget=budget(), stamp="s1")
    rows = [json.loads(line) for line
            in (overlay / "monitor_trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    events = [row["event"] for row in rows]
    assert "post_hoc_finalize_binding" in events
    # The span that was skipped: no session of any kind was opened on this path.
    assert not [name for name in events if name.startswith("agent_session")]
    assert "loop_started" not in events
    [bound] = [row for row in rows if row["event"] == "post_hoc_finalize_binding"]
    assert bound["gpu"] == 0 and bound["wall_s"] == 600
    # The finalization itself ran: this fixture's `finalize` is the stand-in
    # that file describes, so what is pinned here is that it was reached and
    # wrote into the overlay -- the real final protocol's own receipt rows are
    # a ConfiguredTaskSetup matter, not this seam's.
    assert (overlay / post_hoc.FINAL_RECEIPT_ROOT).is_dir()


def test_a_second_finalize_is_refused_by_name(tmp_path, monkeypatch):
    config, _made = abandoned(tmp_path, monkeypatch)
    post_hoc.finalize_after_the_fact(config.run_dir, budget=budget(), stamp="s1")
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.finalize_after_the_fact(config.run_dir, budget=budget(), stamp="s2")
    assert caught.value.reason == "finalize_already_recorded"


def test_a_dry_run_spends_nothing_and_writes_nothing(tmp_path, monkeypatch):
    config, made = abandoned(tmp_path, monkeypatch)
    [backend] = made
    before = evidence_of(config.run_dir)
    leases = backend.runtime_leases
    answer = post_hoc.finalize_after_the_fact(config.run_dir, budget=budget(), dry_run=True)
    assert answer["dry_run"] is True and answer["ok"] is None
    assert answer["labels"] and answer["report"]["agent_stop"] == "not_started"
    assert backend.runtime_leases == leases
    assert evidence_of(config.run_dir) == before
    assert not config.run_dir.joinpath(*post_hoc.OVERLAY_ROOT).exists()
    assert not config.run_dir.joinpath(*post_hoc.POINTER_PATH).exists()
