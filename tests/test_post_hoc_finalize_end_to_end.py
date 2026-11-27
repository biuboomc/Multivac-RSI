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
        # The real binder's first step, not a stand-in for it: the workspace
        # must be a direct child of the run directory that binds it. Without
        # this the stand-in bound the gate in the *original* run's workspace,
        # and #12's real finalize found out what that means
        # (`ConfiguredTaskSetup.bind_worker_for_finalize`).
        from multivac_rsi.task_setups.submission_workspace import resolve_submission_workspace
        self.workspace, _public = resolve_submission_workspace(host, compute, lease)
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


# ---------------------------------------------------------------------------
# A lower run whose parent is gone: #12's and #14's shape.
#
# Both are lower runs of a layer stack. Their recorded configuration carries the
# `child_control` their parent wrote into them: a Unix socket in a 0700 folder
# the parent made in its own host scratch, and the parent's pid. The parent has
# ended and the folder is gone, and #12's finalize failed three seconds in on
# exactly that (`FileNotFoundError` on the folder, from `ChildControlServer.start`).
# The run here is launched *as* such a child -- its control server really starts
# on a real private folder -- and the folder is then removed, as the parent's
# cleanup removes it.


def abandoned_as_a_lower_run(tmp_path, monkeypatch):
    import os
    import shutil
    import tempfile
    config, made = loop_run(tmp_path, monkeypatch, rebindable=False)

    class Entry:
        name = "loop-worker"

        def load(self):
            return PostHocLoopSetup

    monkeypatch.setattr("multivac_rsi.plugin_reference.metadata.entry_points",
                        lambda: {"multivac_rsi.task_setups": [Entry()]})
    launch = Path(config.source_path)
    raw = json.loads(launch.read_text(encoding="utf-8"))
    raw["loop"].pop("selection", None)
    raw["task_setup"]["options"] = {"final": {"candidates": ["selected"],
                                              "target": {"split": "test"}}}
    # What `ChildRunService` makes: a private folder (mkdtemp is 0700), a socket
    # path in it short enough for AF_UNIX, and the parent's pid. The pid is this
    # process's parent so the watch, if it polled, would find it alive.
    folder = Path(tempfile.mkdtemp(prefix="rsic-"))
    raw["child_control"] = {"child_id": "l001-43f9d4", "purpose": "layer",
                            "socket": str(folder / "control.sock"),
                            "parent_pid": os.getppid(), "ssh": False}
    launch.write_text(json.dumps(raw), encoding="utf-8")
    config = RunConfig.load(launch)
    try:
        with pytest.raises(Exception):
            run_from_config(config)
    finally:
        # The parent ends and its scratch goes with it.
        shutil.rmtree(folder, ignore_errors=True)
    assert not folder.exists()
    result = json.loads((config.run_dir / "control/result.json").read_text(encoding="utf-8"))
    assert result["verdict"]["agent_stop"] == "not_started"
    assert result["candidate"] is None and result["held_out"] is None
    return config, made, folder


def journal_events(run_dir):
    return [json.loads(line)["event"] for line
            in (run_dir / "monitor_trajectory.jsonl").read_text(encoding="utf-8").splitlines()]


def test_the_lower_run_fixture_is_the_real_shape(tmp_path, monkeypatch):
    """The original run really was a child: its control server started."""
    config, _made, folder = abandoned_as_a_lower_run(tmp_path, monkeypatch)
    assert "child_control_started" in journal_events(config.run_dir)
    recorded = json.loads((config.run_dir / "control/run_config.json").read_text(encoding="utf-8"))
    assert recorded["child_control"]["socket"] == str(folder / "control.sock")


def test_a_lower_run_whose_parent_is_gone_is_finalized(tmp_path, monkeypatch):
    config, _made, _folder = abandoned_as_a_lower_run(tmp_path, monkeypatch)
    before = evidence_of(config.run_dir)
    report = post_hoc.finalize_after_the_fact(config.run_dir, budget=budget(), stamp="s1")
    assert report["task_finalization"]["ok"] is True
    assert evidence_of(config.run_dir) == before
    overlay = config.run_dir.joinpath(*post_hoc.OVERLAY_ROOT) / "s1"
    # No link to a parent was opened: there is none.
    assert "child_control_started" not in journal_events(overlay)
    # And the recorded carve is still the run's: the overlay keeps child_control,
    # so its budget stays the parent's carve rather than the package's standalone one.
    launched = json.loads((overlay / post_hoc.LAUNCH_FILE).read_text(encoding="utf-8"))
    assert launched["child_control"]["child_id"] == "l001-43f9d4"


def test_the_dry_run_performs_the_launch_check(tmp_path, monkeypatch):
    config, made, _folder = abandoned_as_a_lower_run(tmp_path, monkeypatch)
    before = evidence_of(config.run_dir)
    answer = post_hoc.finalize_after_the_fact(config.run_dir, budget=budget(), dry_run=True)
    check = answer["launch_check"]
    assert check["config_checked"] is True
    # The question the real launch asks, answered by the same function.
    assert check["parent_link"] is None
    assert check["recorded_child_control"] == "l001-43f9d4"
    # What a dry run cannot exercise without writing is named, not implied.
    assert check["not_exercised"]
    # Still nothing spent and nothing written in the run.
    assert len(made) == 1
    assert evidence_of(config.run_dir) == before
    assert not config.run_dir.joinpath(*post_hoc.OVERLAY_ROOT).exists()
    assert not config.run_dir.joinpath(*post_hoc.POINTER_PATH).exists()


def test_the_dry_run_refuses_a_launch_that_would_open_a_gone_link(tmp_path, monkeypatch):
    """Should the launch ever open the link again, the dry run says so by name.

    The dry run asks `run_config.parent_link_to_start`, the function the launch
    asks. Make it answer the way the code that failed #12 did, and the dry run
    -- not the real finalize -- is where that is found.
    """
    config, _made, folder = abandoned_as_a_lower_run(tmp_path, monkeypatch)
    monkeypatch.setattr("multivac_rsi.run_config.parent_link_to_start",
                        lambda config, *, finalizing: config.child_control)
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.finalize_after_the_fact(config.run_dir, budget=budget(), dry_run=True)
    assert caught.value.reason == "launch_would_not_start"
    assert str(folder) in str(caught.value)
    assert not config.run_dir.joinpath(*post_hoc.POINTER_PATH).exists()


# ---------------------------------------------------------------------------
# The overlay names the overlay. #12's third real finalize bound its lease's
# workspace in the original run: the recorded configuration's mount roots were
# written as `{run_dir}/...`, expanded to the original run when it launched, and
# copied into the overlay unchanged. The run's whole tree is compared here, not
# six evidence files, because a lease folder appearing next to them is exactly
# what the evidence list could not see.


def tree_of(run_dir):
    """Every path in the run, with a digest for files -- except what a finalize may add."""
    allowed = (run_dir.joinpath(*post_hoc.POINTER_PATH), run_dir.joinpath(*post_hoc.OVERLAY_ROOT))
    tree = {}
    for path in sorted(run_dir.rglob("*")):
        if path == allowed[0] or path == allowed[1] or allowed[1] in path.parents:
            continue
        tree[str(path.relative_to(run_dir))] = sha256_of(path) if path.is_file() else "dir"
    return tree


def test_the_finalize_adds_nothing_to_the_run_but_its_pointer_and_overlay(tmp_path, monkeypatch):
    config, _made = abandoned(tmp_path, monkeypatch)
    before = tree_of(config.run_dir)
    post_hoc.finalize_after_the_fact(config.run_dir, budget=budget(), stamp="s1")
    assert tree_of(config.run_dir) == before


def test_the_recorded_mount_root_names_the_original_run_and_the_overlay_s_does_not(tmp_path, monkeypatch):
    config, _made = abandoned(tmp_path, monkeypatch)
    recorded = json.loads((config.run_dir / "control/run_config.json").read_text(encoding="utf-8"))
    # The real shape: `{run_dir}/units` was expanded to the original run at launch.
    assert recorded["compute"]["options"]["root"] == str(config.run_dir / "units")
    found = post_hoc.original_run_references(recorded, config.run_dir)
    assert "/compute/options/root" in [pointer for pointer, _kind in found]

    admission = post_hoc.admit(config.run_dir, budget=budget())
    overlay = config.run_dir.joinpath(*post_hoc.OVERLAY_ROOT) / "s1"
    rewritten = []
    document = post_hoc.launch_document(admission, overlay, rewritten=rewritten)
    assert document["compute"]["options"]["root"] == str(overlay / "units")
    assert "/compute/options/root" in rewritten
    left = [pointer for pointer, _kind in post_hoc.original_run_references(document, config.run_dir)
            if not post_hoc.kept_reference(pointer)]
    assert left == []


def test_the_launch_check_refuses_a_document_that_still_names_the_original_run(tmp_path, monkeypatch):
    """Should a value naming the run ever be left behind, it is refused by its pointer."""
    config, _made = abandoned(tmp_path, monkeypatch)
    monkeypatch.setattr(post_hoc, "_rewrite_to_overlay", lambda document, run, overlay: [])
    with pytest.raises(post_hoc.PostHocRefused) as caught:
        post_hoc.finalize_after_the_fact(config.run_dir, budget=budget(), dry_run=True)
    assert caught.value.reason == "launch_would_not_start"
    assert "/compute/options/root" in caught.value.detail["references"]
    assert not config.run_dir.joinpath(*post_hoc.POINTER_PATH).exists()


def test_the_dry_run_names_what_it_kept_and_why(tmp_path, monkeypatch):
    config, _made, _folder = abandoned_as_a_lower_run(tmp_path, monkeypatch)
    answer = post_hoc.finalize_after_the_fact(config.run_dir, budget=budget(), dry_run=True)
    kept = answer["launch_check"]["kept_references"]
    # The socket is in the gone parent's scratch and is kept only because the
    # link is never opened; it is named, with the reason.
    assert any(pointer.startswith("/child_control") for pointer in kept)
    assert all(post_hoc.KEPT_REFERENCES[post_hoc.kept_reference(pointer)] for pointer in kept)



def test_a_run_named_through_a_symlink_is_rewritten_all_the_same(tmp_path, monkeypatch):
    """The operator's `--run` is not always the spelling the run recorded.

    `RunConfig.load` resolves `run_dir`, so every `{run_dir}` value in the
    record is the resolved path; an operator may name the run through a link.
    Matched against the operator's spelling alone, nothing moved, the launch
    check saw nothing, and the lease folder went into the original run again --
    #12's third failure, after the claim.
    """
    config, _made = abandoned(tmp_path, monkeypatch)
    alias = tmp_path / "runs-alias"
    alias.symlink_to(config.run_dir.parent, target_is_directory=True)
    named = alias / config.run_dir.name
    before = tree_of(config.run_dir)
    report = post_hoc.finalize_after_the_fact(named, budget=budget(), stamp="s1")
    assert report["task_finalization"]["ok"] is True
    assert tree_of(config.run_dir) == before
    launched = json.loads((config.run_dir.joinpath(*post_hoc.OVERLAY_ROOT) / "s1" / post_hoc.LAUNCH_FILE)
                          .read_text(encoding="utf-8"))
    assert launched["compute"]["options"]["root"] == str(named.joinpath(*post_hoc.OVERLAY_ROOT) / "s1" / "units")
