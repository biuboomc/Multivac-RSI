"""How many weight sets a run has on disk, and which of them may be given up.

The shapes here are the measured ones. ``accept05-osworld-1125h`` (2026-11-25)
left, in its lower run:

* one adapter, 95.06 MiB, reachable through three directories -- one inode, so
  **one** set, and removing any one path frees nothing;
* **two** 51.77 GiB copies of the same 27B base, equal names and sizes but
  different inodes -- **two** sets, 103.54 GiB, which is the whole reason this
  budget counts by inode rather than by digest.
"""
import json
import os
from pathlib import Path

import pytest

from multivac_rsi import weight_sets
from multivac_rsi.storage import StorageGuard
from multivac_rsi.task_actions import TaskActionError
from multivac_rsi.spec import BudgetSpec
from multivac_rsi.task_package import _budget_summary
from test_python_method_training import METHOD, method_task  # noqa: F401  (a real training round)


def _adapter(directory: Path, *, size: int = 4096) -> Path:
    directory.mkdir(parents=True)
    (directory / "adapter_model.safetensors").write_bytes(b"a" * size)
    (directory / "adapter_config.json").write_text('{"r": 8}', encoding="utf-8")
    return directory


def _base(directory: Path, *, size: int = 8192) -> Path:
    directory.mkdir(parents=True)
    (directory / "model-00001-of-00002.safetensors").write_bytes(b"b" * size)
    (directory / "model-00002-of-00002.safetensors").write_bytes(b"c" * size)
    (directory / "config.json").write_text('{"architectures": ["Fixture"]}', encoding="utf-8")
    return directory


def _link_into(source: Path, destination: Path) -> Path:
    destination.mkdir(parents=True)
    for item in sorted(source.iterdir()):
        os.link(item, destination / item.name)
    return destination


def _broker(run: Path, **state) -> None:
    (run / "heval").mkdir(parents=True, exist_ok=True)
    body = {"schema": "multivac_rsi.eval_broker_state.v2", "scores": {}, "references": {},
            "reference_evaluations": {}, "candidate_evaluations": {},
            "selected_attempt_id": None, "target_attempt_id": None}
    body.update(state)
    (run / "heval/broker_state.json").write_text(json.dumps(body), encoding="utf-8")


def _lineage(run: Path, *, adapter_sha: str) -> None:
    path = run / "control/self_iteration"
    path.mkdir(parents=True, exist_ok=True)
    (path / "lineage.json").write_text(json.dumps(
        {"schema_version": "multivac_rsi.self_iteration.lineage.v1",
         "generation": {"index": 1, "weights": {"form": "adapter", "adapter": adapter_sha}}}),
        encoding="utf-8")


def _open_deploy_lease(run: Path, lease_id: str = "lease-aaaabbbbcccc") -> None:
    path = run / "control/compute_leases/open"
    path.mkdir(parents=True, exist_ok=True)
    (path / (lease_id + ".json")).write_text(json.dumps(
        {"schema_version": "multivac_rsi.held_lease.v1", "lease_id": lease_id,
         "role": "deploy", "gpu": 1, "state": "READY"}), encoding="utf-8")


def test_one_adapter_directory_is_one_set(tmp_path):
    _adapter(tmp_path / "artifacts/art-000000000001/output")
    census = weight_sets.census(tmp_path)
    assert census.count == 1
    assert census.sets[0].kind == weight_sets.ADAPTER


def test_three_hard_linked_paths_are_one_set(tmp_path):
    """The measured adapter: artifacts, candidate_artifacts, frozen_candidates."""
    first = _adapter(tmp_path / "artifacts/art-000000000001/output")
    _link_into(first, tmp_path / "heval/candidate_artifacts/art-000000000002/output")
    _link_into(first, tmp_path / "heval/frozen_candidates/eval-1/output")
    census = weight_sets.census(tmp_path)
    assert census.count == 1
    one = census.sets[0]
    assert len(one.paths) == 3
    assert one.attempts == ("eval-1",)
    # 4096 bytes once, not three times -- and ``bytes`` is everything the
    # directory holds, because that is what removing it gives back, while
    # ``weight_bytes`` is only what made it a weight product.
    assert one.weight_bytes == 4096
    assert one.bytes > one.weight_bytes == 4096
    assert one.frees_bytes == one.bytes


def test_two_base_copies_with_different_inodes_are_two_sets(tmp_path):
    """103.54 GiB in production: equal bytes, two inodes, two sets."""
    _base(tmp_path / "artifacts/art-000000000003/models--Fixture--Tiny")
    _base(tmp_path / "heval/candidate_artifacts/art-000000000004/models--Fixture--Tiny")
    census = weight_sets.census(tmp_path)
    assert census.count == 2
    assert {one.kind for one in census.sets} == {weight_sets.BASE}


def test_a_directory_with_no_weight_files_is_not_a_set(tmp_path):
    directory = tmp_path / "artifacts/art-000000000005/output"
    directory.mkdir(parents=True)
    (directory / "report.json").write_text("{}", encoding="utf-8")
    assert weight_sets.census(tmp_path).count == 0


def test_a_set_no_record_names_counts_but_cannot_be_evicted(tmp_path):
    """The duplicate base is exactly this: it must press on the budget anyway."""
    _adapter(tmp_path / "artifacts/art-000000000006/output")
    census = weight_sets.census(tmp_path)
    assert census.count == 1
    assert census.evictable == []
    assert census.sets[0].protected == ("unclaimed",)


def test_the_selected_the_best_and_a_reference_are_each_protected(tmp_path):
    for attempt in ("eval-1", "eval-2", "eval-3"):
        _adapter(tmp_path / ("heval/frozen_candidates/%s/output" % attempt))
    _base(tmp_path / "heval/frozen_candidates/reference-pristine_model/models--Fixture--Tiny")
    _broker(tmp_path, selected_attempt_id="eval-1", scores={"eval-2": 0.5, "eval-3": 0.1})
    census = weight_sets.census(tmp_path)
    protection = {one.attempts[0]: one.protected for one in census.sets if one.attempts}
    assert "selected" in protection["eval-1"]
    assert "best" in protection["eval-2"]
    # Scored, neither selected nor best: claimed by the records, protected by
    # nothing -- the only kind of set the platform may give up.
    assert protection["eval-3"] == ()
    assert "reference" in protection["reference-pristine_model"]
    assert census.evictable and [one.attempts[0] for one in census.evictable] == ["eval-3"]


def test_an_unsettled_evaluation_protects_its_candidate(tmp_path):
    """accept06-osworld-1125a sat in this state for 2 h 46 m."""
    _adapter(tmp_path / "heval/frozen_candidates/eval-9/output")
    _broker(tmp_path, candidate_evaluations={"eval-9": {"handle": {"id": "eval-x"}}})
    census = weight_sets.census(tmp_path)
    assert census.count == 1
    assert "unsettled_evaluation" in census.sets[0].protected
    assert census.evictable == []


def test_a_served_generation_is_protected_while_a_deployment_lease_is_open(tmp_path):
    _adapter(tmp_path / "heval/frozen_candidates/eval-4/output")
    _broker(tmp_path, scores={"eval-4": 0.1, "eval-5": 0.9},
            candidate_evaluations={"eval-4": {"candidate_sha256": "f" * 64}})
    _lineage(tmp_path, adapter_sha="f" * 64)
    _open_deploy_lease(tmp_path)
    served = weight_sets.census(tmp_path).sets[0]
    assert "loaded_by_lease" in served.protected
    assert "lineage.served" in served.claimed_by


def test_a_served_generation_is_not_protected_once_no_lease_holds_it(tmp_path):
    _adapter(tmp_path / "heval/frozen_candidates/eval-4/output")
    _broker(tmp_path, scores={"eval-4": 0.1, "eval-5": 0.9},
            candidate_evaluations={"eval-4": {"candidate_sha256": "f" * 64}})
    _lineage(tmp_path, adapter_sha="f" * 64)
    one = weight_sets.census(tmp_path).sets[0]
    assert "loaded_by_lease" not in one.protected
    assert one.protected == ()


def test_a_base_snapshot_is_never_evictable_even_when_a_record_claims_it(tmp_path):
    """Deduplicating bases is the object store's job, never the eviction path's."""
    _base(tmp_path / "heval/frozen_candidates/eval-6/models--Fixture--Tiny")
    _broker(tmp_path, scores={"eval-6": 0.2, "eval-7": 0.9})
    census = weight_sets.census(tmp_path)
    assert census.sets[0].kind == weight_sets.BASE
    assert "base_snapshot" in census.sets[0].protected
    assert census.evictable == []


def test_a_set_linked_from_outside_the_run_frees_nothing(tmp_path):
    outside = tmp_path / "object_store/objects/abc/payload"
    _adapter(outside)
    inside = _link_into(outside, tmp_path / "run/artifacts/art-000000000007/output")
    census = weight_sets.census(tmp_path / "run")
    assert census.count == 1
    assert census.sets[0].links_outside is True
    assert census.sets[0].record(tmp_path / "run")["frees_bytes"] == 0
    assert inside.is_dir()


def test_a_child_runs_products_count_in_the_parents_census(tmp_path):
    """Every weight product of accept05-osworld-1125h lived in its child run."""
    _adapter(tmp_path / "children/l001-abc123/run/artifacts/art-000000000008/output")
    _adapter(tmp_path / "artifacts/art-000000000009/output")
    parent = weight_sets.census(tmp_path)
    child = weight_sets.census(tmp_path / "children/l001-abc123/run")
    assert parent.count == 2
    assert child.count == 1


def _training_job(run: Path, job: str, *, state: str, inputs=(), outputs=()) -> None:
    """One ``control/training/<job>`` the way the action seals it."""
    folder = run / "control/training" / job
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "manifest.json").write_text(json.dumps(
        {"manifest": {"kind": "training_execution", "inputs": {
            ("plan.model" if index == 0 else "data.%d" % index): {
                "id": identifier, "is_dir": True, "name": "output"}
            for index, identifier in enumerate(inputs)}}}), encoding="utf-8")
    (folder / "state.json").write_text(json.dumps(
        {"job_id": job, "state": state,
         "candidate": {"id": "cand-" + job, "kind": "weights",
                       "artifacts": [{"id": identifier, "name": "output", "is_dir": True}
                                     for identifier in outputs]} if outputs else None}),
        encoding="utf-8")


def test_a_finished_training_jobs_candidate_is_claimed_and_never_given_up(tmp_path):
    """Research recovery re-resolves every retained job's candidate by path."""
    _adapter(tmp_path / "artifacts/art-000000000011/output")
    _training_job(tmp_path, "round-1", state="completed", inputs=("art-0000000000ba",),
                  outputs=("art-000000000011",))
    one = weight_sets.census(tmp_path).sets[0]
    assert one.claimed_by == ("training.manifest",)
    assert one.protected == ("training_candidate",)
    assert weight_sets.census(tmp_path).evictable == []


def test_the_base_a_training_job_read_is_claimed_and_kept(tmp_path):
    """The first cut let this one go, and measured below that ends the run.

    An adopted base is resolved again by every later round and by every resume,
    and nothing re-materialises it: ``resolve`` reads the index or the path, so
    a base the budget gave up is a run that cannot train again. The first cut
    made it evictable on purpose -- to reclaim a duplicated 51.77 GiB base --
    but that is the object store's job (one base, one object, many links) and
    not a delete this budget can make safely. A duplicate still *counts*, which
    is what turns it into pressure and into a refusal that names it.
    """
    _base(tmp_path / "artifacts/art-0000000000ba/initial")
    _training_job(tmp_path, "round-1", state="completed", inputs=("art-0000000000ba",),
                  outputs=("art-000000000011",))
    census = weight_sets.census(tmp_path)
    one = census.sets[0]
    assert one.claimed_by == ("training.manifest",)
    assert one.protected == ("training_input",)
    assert census.evictable == []


def test_nothing_a_running_training_job_touches_is_given_up(tmp_path):
    """Its input is being read and its output written, so both say so."""
    _base(tmp_path / "artifacts/art-0000000000ba/initial")
    _adapter(tmp_path / "artifacts/art-000000000011/output")
    _training_job(tmp_path, "round-1", state="running", inputs=("art-0000000000ba",),
                  outputs=("art-000000000011",))
    census = weight_sets.census(tmp_path)
    # The output sorts first; its input, the base, says both things.
    assert [one.protected for one in census.sets] == [
        ("unfinished_training",), ("unfinished_training", "training_input")]
    assert census.evictable == []


def test_the_brokers_adopted_copy_is_claimed_by_the_attempt_it_carries(tmp_path):
    """Its object-store id is its own and the attempt is nowhere in its path."""
    _adapter(tmp_path / "heval/candidate_artifacts/art-0000000000c0/output")
    _broker(tmp_path, scores={"eval-1": 0.75}, history=[
        {"attempt_id": "eval-1", "kind": "final_model",
         "candidate_ref": {"artifact": {"id": "art-0000000000c0", "name": "output"}}}])
    one = weight_sets.census(tmp_path).sets[0]
    assert one.claimed_by == ("broker.candidate", "broker.scored", "broker.best")
    assert one.protected == ("best",)


def test_eviction_order_is_oldest_attempt_first_then_largest(tmp_path):
    _adapter(tmp_path / "heval/frozen_candidates/eval-2/output", size=1024)
    _adapter(tmp_path / "heval/frozen_candidates/eval-3/output", size=8192)
    _adapter(tmp_path / "heval/frozen_candidates/eval-4/output", size=2048)
    _broker(tmp_path, scores={"eval-2": 0.1, "eval-3": 0.1, "eval-4": 0.9},
            selected_attempt_id=None)
    census = weight_sets.census(tmp_path)
    order = [one.attempts[0] for one in census.evictable]
    # eval-4 is the best score, so it is not evictable at all; the other two go
    # oldest first.
    assert order == ["eval-2", "eval-3"]


def test_the_census_survives_a_directory_that_vanishes_mid_scan(tmp_path, monkeypatch):
    """A live run's tree loses scratch directories while it is being read."""
    _adapter(tmp_path / "artifacts/art-00000000000a/output")
    real = Path.iterdir
    seen = {"n": 0}

    def flaky(self):
        seen["n"] += 1
        if seen["n"] == 2:
            raise OSError(2, "No such file or directory")
        return real(self)

    monkeypatch.setattr(Path, "iterdir", flaky)
    assert weight_sets.census(tmp_path).count >= 0


def test_a_tie_on_the_best_score_keeps_the_earlier_attempt_protected(tmp_path):
    """A later equal score must not make the incumbent evictable."""
    _adapter(tmp_path / "heval/frozen_candidates/eval-2/output")
    _adapter(tmp_path / "heval/frozen_candidates/eval-5/output")
    _broker(tmp_path, scores={"eval-2": 0.4, "eval-5": 0.4})
    protection = {one.attempts[0]: one.protected for one in weight_sets.census(tmp_path).sets}
    assert "best" in protection["eval-2"]
    assert protection["eval-5"] == ()


# ---------------------------------------------------------------- the ceiling

def test_the_default_ceiling_is_three(tmp_path):
    """The user's number (2026-11-25): at most three weight sets at once."""
    assert BudgetSpec(wall_s=60.0).max_concurrent_weight_sets == 3


@pytest.mark.parametrize("value", [0, -1, 2.0, True, None])
def test_a_ceiling_that_is_not_a_positive_integer_is_refused(value):
    with pytest.raises(ValueError, match="max_concurrent_weight_sets"):
        BudgetSpec(wall_s=60.0, max_concurrent_weight_sets=value)


def test_the_ceiling_travels_with_the_task_package(tmp_path):
    """A package form that drops it would silently restore the old behaviour."""
    from types import SimpleNamespace
    summary = _budget_summary(SimpleNamespace(budget=BudgetSpec(wall_s=60.0,
                                                               max_concurrent_weight_sets=5)))
    assert summary["max_concurrent_weight_sets"] == 5


# ------------------------------------------------- admission at train.submit

class Journal:
    """Enough of a trajectory journal to read back what the guard recorded."""

    def __init__(self):
        self.rows = []

    def append(self, event, **fields):
        self.rows.append({"event": event, **fields})

    def events(self):
        return [row["event"] for row in self.rows]


def _guard(run, journal, *, limit=3, object_store=None):
    return StorageGuard(run, {}, journal, weight_sets=limit, object_store=object_store)


def test_a_run_under_its_ceiling_submits_and_records_nothing(tmp_path):
    _adapter(tmp_path / "heval/frozen_candidates/eval-1/output")
    _broker(tmp_path, scores={"eval-1": 0.3})
    journal = Journal()
    _guard(tmp_path, journal).check("train.submit")
    assert journal.rows == []


def test_a_run_under_its_ceiling_says_nothing_about_a_set_it_could_not_give_up(tmp_path):
    """Measured: one row per submission, for a budget that was never reached.

    The pre-check that names a set it cannot give up ran before the question
    "is this run even at its ceiling", so a parent with a child's product on
    disk journalled a ``weight_eviction_refused`` at every ``train.submit``
    while sitting comfortably under its limit -- unbounded growth, and a row
    recording that nothing happened.
    """
    child = tmp_path / "children/l001-abcdef/run"
    _adapter(tmp_path / "heval/frozen_candidates/eval-1/output")
    _adapter(child / "heval/frozen_candidates/eval-c1/output")
    _adapter(child / "heval/frozen_candidates/eval-c2/output")
    _broker(tmp_path, scores={"eval-1": 0.5})
    _broker(child, scores={"eval-c1": 0.1, "eval-c2": 0.9})
    journal = Journal()
    guard = _guard(tmp_path, journal, limit=4)
    # Three sets, one of them a child's and evictable from here, room for three.
    assert weight_sets.census(tmp_path).count == 3
    for _ in range(5):
        guard.check("train.submit")
    assert journal.rows == []


def test_no_ceiling_leaves_the_weight_count_alone(tmp_path):
    """``None`` is what every run did before this dimension existed."""
    for attempt in ("eval-1", "eval-2", "eval-3", "eval-4"):
        _adapter(tmp_path / ("heval/frozen_candidates/%s/output" % attempt))
    _broker(tmp_path, scores={"eval-1": 0.1, "eval-2": 0.2, "eval-3": 0.3, "eval-4": 0.9})
    journal = Journal()
    _guard(tmp_path, journal, limit=None).check("train.submit")
    assert journal.rows == []
    assert weight_sets.census(tmp_path).count == 4


def test_an_unprotected_set_is_given_up_to_make_room(tmp_path):
    for attempt in ("eval-1", "eval-2", "eval-3"):
        _adapter(tmp_path / ("heval/frozen_candidates/%s/output" % attempt), size=2048)
    _broker(tmp_path, scores={"eval-1": 0.1, "eval-2": 0.2, "eval-3": 0.9})
    journal = Journal()
    _guard(tmp_path, journal, limit=3).check("train.submit")
    # Three on disk, ceiling three: one has to go before a fourth is trained,
    # and the one that goes is the oldest unprotected attempt.
    assert not (tmp_path / "heval/frozen_candidates/eval-1/output").exists()
    assert (tmp_path / "heval/frozen_candidates/eval-3/output").is_dir()
    assert weight_sets.census(tmp_path).count == 2
    row = next(r for r in journal.rows if r["event"] == "weight_set_evicted")
    assert row["weight_sets_before"] == 3 and row["weight_sets_after"] == 2
    # The whole directory went, so the row says the whole directory's bytes.
    assert row["freed_bytes"] == row["weight_set"]["bytes"] > 2048
    assert row["weight_set"]["weight_bytes"] == 2048
    assert row["weight_set"]["attempts"] == ["eval-1"]
    assert row["took_s"] >= 0


def test_a_run_whose_sets_are_all_protected_is_refused_and_told_who_holds_them(tmp_path):
    """The measured shape: two base copies plus the best adapter fill three."""
    _base(tmp_path / "artifacts/art-000000000001/models--Fixture--Tiny")
    _base(tmp_path / "heval/candidate_artifacts/art-000000000002/models--Fixture--Tiny")
    _adapter(tmp_path / "heval/frozen_candidates/eval-1/output")
    _broker(tmp_path, scores={"eval-1": 0.9})
    journal = Journal()
    with pytest.raises(TaskActionError) as caught:
        _guard(tmp_path, journal, limit=3).check("train.submit")
    message = str(caught.value)
    assert "weight retention budget reached" in message
    assert "base_snapshot" in message and "best" in message
    assert weight_sets.census(tmp_path).count == 3
    refused = next(r for r in journal.rows if r["event"] == "weight_budget_refused")
    assert refused["weight_sets"] == 3 and refused["limit"] == 3
    assert len(refused["kept"]) == 3


def test_a_product_directory_reached_through_a_link_is_refused(tmp_path):
    """A linked product directory can be found; removing it must not be tried.

    ``heval`` itself being a link is the reachable case: ``is_dir()`` follows
    links, so the census walks into it, and only the resolved path shows that
    the bytes are not this run's.
    """
    elsewhere = tmp_path / "elsewhere"
    _adapter(elsewhere / "frozen_candidates/eval-1/output")
    run = tmp_path / "run"
    run.mkdir()
    (run / "heval").symlink_to(elsewhere)
    _broker(run, scores={"eval-1": 0.1, "eval-9": 0.9})
    journal = Journal()
    with pytest.raises(TaskActionError):
        _guard(run, journal, limit=1).check("train.submit")
    assert (elsewhere / "frozen_candidates/eval-1/output").is_dir()
    refused = [r for r in journal.rows if r["event"] == "weight_eviction_refused"]
    assert refused and refused[0]["reason"] == "the path resolves outside this run directory"


def test_a_link_inside_the_run_is_refused_by_the_component_check(tmp_path):
    """Resolving inside the run is not enough: a component link is still a link."""
    run = tmp_path / "run"
    real = _adapter(run / "real/output")
    (run / "heval/frozen_candidates").mkdir(parents=True)
    (run / "heval/frozen_candidates/eval-1").symlink_to(real.parent)
    guard = _guard(run, Journal(), limit=1)
    reason = guard._refuse_eviction(run / "heval/frozen_candidates/eval-1/output")
    assert reason == "a path component is a symbolic link"


def test_the_shared_object_store_is_out_of_reach_by_containment(tmp_path):
    """Store payloads are reclaimed by gc, which counts links across runs.

    The store is required to live outside any single run directory
    (``run_config`` refuses a configuration that puts it inside one), so what
    keeps eviction out of it is containment, and this test names the rule that
    actually fires. A separate object-store clause read like the protection
    while never being the one that answered.
    """
    run = tmp_path / "run"
    store = tmp_path / "artifact_objects"
    payload = _adapter(store / "objects/abc/payload")
    guard = _guard(run, Journal(), limit=1, object_store=store)
    assert guard._refuse_eviction(payload) == "the path resolves outside this run directory"
    # And a product of the run itself is not refused by any of these rules.
    product = _adapter(run / "heval/frozen_candidates/eval-1/output")
    assert guard._refuse_eviction(product) is None
    # The boundary says no to the run directory itself, although no census path
    # is ever that shallow: it is the boundary, so it answers for the root too.
    outside = "the path resolves outside this run directory"
    assert guard._refuse_eviction(run) == outside



def test_a_removal_that_fails_is_recorded_and_does_not_fail_the_run(tmp_path, monkeypatch):
    """Ceiling two, so giving up the one evictable set would have been enough.

    At a ceiling of one the guard refuses without removing anything -- see
    ``test_nothing_is_removed_when_removing_everything_would_not_be_enough``.
    """
    _adapter(tmp_path / "heval/frozen_candidates/eval-1/output")
    _adapter(tmp_path / "heval/frozen_candidates/eval-2/output")
    _broker(tmp_path, scores={"eval-1": 0.1, "eval-2": 0.9})
    from multivac_rsi import storage as storage_module

    def refuse(path):
        raise OSError(13, "Permission denied")

    monkeypatch.setattr("multivac_rsi.artifacts.remove_tree", refuse)
    journal = Journal()
    with pytest.raises(TaskActionError):
        _guard(tmp_path, journal, limit=2).check("train.submit")
    failed = next(r for r in journal.rows if r["event"] == "weight_eviction_failed")
    # OSError(13) is a PermissionError; the row names what was raised.
    assert failed["error"] == "PermissionError"
    assert (tmp_path / "heval/frozen_candidates/eval-1/output").is_dir()
    assert storage_module.WEIGHT_PRODUCING_OP == "train.submit"


def test_the_recorded_rows_replay_the_count(tmp_path):
    for attempt in ("eval-1", "eval-2", "eval-3", "eval-4"):
        _adapter(tmp_path / ("heval/frozen_candidates/%s/output" % attempt))
    _broker(tmp_path, scores={"eval-1": 0.1, "eval-2": 0.2, "eval-3": 0.3, "eval-4": 0.9})
    journal = Journal()
    _guard(tmp_path, journal, limit=2).check("train.submit")
    evictions = [r for r in journal.rows if r["event"] == "weight_set_evicted"]
    assert [r["weight_sets_before"] for r in evictions] == [4, 3, 2]
    assert [r["weight_sets_after"] for r in evictions] == [3, 2, 1]
    # The last recorded "after" is what the disk holds.
    assert weight_sets.census(tmp_path).count == evictions[-1]["weight_sets_after"] == 1


def test_another_submission_is_not_held_to_the_weight_ceiling(tmp_path):
    """Only the operation that adds a weight set has to make room for one."""
    for attempt in ("eval-1", "eval-2", "eval-3"):
        _adapter(tmp_path / ("heval/frozen_candidates/%s/output" % attempt))
    _broker(tmp_path, scores={"eval-1": 0.1, "eval-2": 0.2, "eval-3": 0.9})
    journal = Journal()
    _guard(tmp_path, journal, limit=1).check("infer.submit")
    assert journal.rows == []
    assert weight_sets.census(tmp_path).count == 3


def test_an_eviction_that_frees_nothing_says_so(tmp_path):
    """A set the object store also holds costs nothing to give up, and no row
    may suggest the volume got the bytes back."""
    run = tmp_path / "run"
    shared = _adapter(tmp_path / "store/objects/abc/payload", size=4096)
    _link_into(shared, run / "heval/frozen_candidates/eval-1/output")
    _adapter(run / "heval/frozen_candidates/eval-2/output", size=4096)
    _broker(run, scores={"eval-1": 0.1, "eval-2": 0.9})
    journal = Journal()
    # Two on disk, ceiling two: one has to go, and it is the unprotected one.
    _guard(run, journal, limit=2).check("train.submit")
    row = next(r for r in journal.rows if r["event"] == "weight_set_evicted")
    assert row["weight_set"]["attempts"] == ["eval-1"]
    assert row["freed_bytes"] == 0
    assert row["weight_set"]["weight_bytes"] == 4096
    assert row["weight_set"]["bytes"] > 4096
    # The run's link is gone; the payload the store holds is untouched.
    assert not (run / "heval/frozen_candidates/eval-1/output").exists()
    assert (shared / "adapter_model.safetensors").is_file()


# -------------------------------------------- what a finished run reports

def test_a_finished_run_reports_the_weights_it_still_holds(tmp_path):
    """The cleanup list, produced by the platform instead of measured by hand."""
    from multivac_rsi.run_result import _weights_on_disk
    _base(tmp_path / "artifacts/art-000000000001/models--Fixture--Tiny", size=8192)
    first = _adapter(tmp_path / "heval/frozen_candidates/eval-1/output", size=2048)
    _link_into(first, tmp_path / "heval/candidate_artifacts/art-000000000002/output")
    _broker(tmp_path, selected_attempt_id="eval-1", scores={"eval-1": 0.4})
    report = _weights_on_disk(tmp_path)
    assert report["weight_sets"] == 2
    # 8192*2 bytes of base shards plus one 2048-byte adapter, counted once --
    # as ``weight_bytes``, while ``bytes`` is every file in those directories,
    # which is what removing them would give back.
    assert sum(one["weight_bytes"] for one in report["sets"]) == 8192 * 2 + 2048
    assert report["bytes"] > 8192 * 2 + 2048
    assert report["frees_bytes"] == report["bytes"]
    assert report["stopped_at_depth"] == 0
    kept = {tuple(one["attempts"]): one["protected"] for one in report["sets"]}
    # ``record()`` is the json form, so the protections come back as a list.
    assert kept[("eval-1",)] == ["selected", "best"]
    assert kept[()] == ["unclaimed", "base_snapshot"]


def test_a_run_that_produced_no_weights_reports_no_such_field(tmp_path):
    """Every other result keeps exactly the shape it had."""
    from multivac_rsi.run_result import _weights_on_disk
    (tmp_path / "artifacts/art-000000000003").mkdir(parents=True)
    (tmp_path / "artifacts/art-000000000003/report.json").write_text("{}", encoding="utf-8")
    assert _weights_on_disk(tmp_path) is None


def test_the_storage_status_counts_a_runs_weight_sets(tmp_path):
    from multivac_rsi.storage import status
    runs = tmp_path / "runs"
    store = tmp_path / "objects"
    (store / "objects").mkdir(parents=True)
    (store / "trash").mkdir()
    _adapter(runs / "run-a/heval/frozen_candidates/eval-1/output", size=4096)
    _base(runs / "run-a/artifacts/art-000000000004/models--Fixture--Tiny", size=4096)
    (runs / "run-b/control").mkdir(parents=True)
    report = status(runs, store)
    rows = {row["run"]: row for row in report["runs"]}
    assert rows["run-a"]["weight_sets"] == 2
    # The directories, not only their weight files: the column answers "how
    # much would this run give back".
    assert rows["run-a"]["weight_set_bytes"] > 4096 + 4096 * 2
    assert rows["run-b"]["weight_sets"] == 0


def test_the_report_separates_the_bytes_held_from_the_bytes_a_delete_frees(tmp_path):
    """A cleanup list that counted shared payloads as reclaimable would lie."""
    from multivac_rsi.run_result import _weights_on_disk
    shared = _adapter(tmp_path / "store/objects/abc/payload", size=4096)
    run = tmp_path / "run"
    _link_into(shared, run / "heval/frozen_candidates/eval-1/output")
    _adapter(run / "heval/frozen_candidates/eval-2/output", size=1024)
    _broker(run, scores={"eval-1": 0.1, "eval-2": 0.9})
    report = _weights_on_disk(run)
    assert report["weight_sets"] == 2
    assert report["bytes"] > 4096 + 1024
    # Only the set nothing else links frees anything -- and only the files that
    # are not linked elsewhere, which is why this is not the whole directory.
    assert 1024 <= report["frees_bytes"] < report["bytes"]

# ------------------------------------------- round after round, at the default


def _round(run: Path, index: int, *, score: float, created: float, state: str = "completed",
           model: str = "art-basebasebase", model_name: str = "models--Fixture--Tiny"):
    """One finished training round: the job record and the adapter it wrote."""
    artifact = "art-out%010d" % index
    _adapter(run / ("artifacts/%s/output" % artifact), size=2048)
    folder = run / "control/training" / ("round-%d" % index)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "manifest.json").write_text(json.dumps(
        {"manifest": {"inputs": {"plan.model": {"id": model, "name": model_name}}}}),
        encoding="utf-8")
    (folder / "state.json").write_text(json.dumps(
        {"job_id": "round-%d" % index, "state": state,
         "candidate": {"id": "cand-%d" % index, "kind": "weights", "created_at": created,
                       "artifacts": [{"id": artifact, "name": "output", "is_dir": True}]}}),
        encoding="utf-8")
    return artifact


def _rounds(tmp_path, limit=3, count=6, improving=True):
    """Submit ``count`` rounds in a row through the real guard; report each.

    The shape is the measured one: a base snapshot the run adopted (which the
    census counts and never deletes), one adapter per round, and a Broker whose
    scores move. Each row is what the guard saw *before* that round's submit.
    """
    run = tmp_path / "run"
    run.mkdir()
    _base(run / "artifacts/art-basebasebase/models--Fixture--Tiny", size=8192)
    journal = Journal()
    guard = _guard(run, journal, limit=limit)
    scores: dict = {}
    rows = []
    for index in range(1, count + 1):
        census = weight_sets.census(run)
        before, evictable = census.count, len(census.evictable)
        try:
            guard.check("train.submit")
            outcome = "admitted"
        except TaskActionError as refused:
            rows.append({"round": index, "before": before, "evictable": evictable,
                         "outcome": "refused", "message": str(refused)})
            break
        artifact = _round(run, index, score=0.0, created=1000.0 + index)
        attempt = "eval-%d" % index
        scores[attempt] = (0.1 * index) if improving else (1.0 - 0.1 * index)
        # The Broker's own copy of the candidate it scored, which is how a real
        # run reaches a frozen attempt: hard-linked, so it is the same set.
        _link_into(run / ("artifacts/%s/output" % artifact),
                   run / ("heval/frozen_candidates/%s/output" % attempt))
        _broker(run, scores=dict(scores))
        rows.append({"round": index, "before": before, "evictable": evictable,
                     "outcome": outcome, "after": weight_sets.census(run).count})
    return run, journal, rows


def test_a_run_trains_round_after_round_at_the_default_ceiling(tmp_path):
    """Six rounds at the default of three, which is what a formal run needs.

    Measured before the superseded-candidate rule, with every candidate
    protected for ever: the evictable set was empty from the first round and
    the run was refused at round 3 -- a ceiling of N gave N-1 rounds, every
    time, and nothing was ever deleted. The ceiling was a wall.

    The base snapshot keeps counting. It is real pressure on the volume, it is
    what "how many weight sets are on disk at once" means, and with superseded
    candidates evictable it costs no rounds: what the run holds at a submit is
    the base, the current best and the newest candidate, and the newest
    candidate is the one about to be replaced.
    """
    _run, journal, rows = _rounds(tmp_path, limit=3, count=6)
    assert [row["outcome"] for row in rows] == ["admitted"] * 6, rows
    # Never above the ceiling, and from round three on the guard is really
    # giving something up rather than finding room for free.
    assert max(row["after"] for row in rows) <= 3
    evicted = [r for r in journal.rows if r["event"] == "weight_set_evicted"]
    assert len(evicted) >= 3
    assert all(row["weight_sets_after"] <= 2 for row in evicted)
    # And what it gave up is always a candidate an attempt superseded, never
    # the base and never the best.
    for row in evicted:
        assert row["weight_set"]["kind"] == weight_sets.ADAPTER
        assert row["weight_set"]["protected"] == []


def test_the_base_a_run_trains_from_is_never_given_up_whatever_it_is_called(tmp_path):
    """Measured on a real training round: a base of one ``model.safetensors``.

    ``base_snapshot`` recognises a Hugging Face cache directory name
    (``models--Vendor--Name``). This is the other real shape: a configured
    ``model_source`` that is an ordinary directory, adopted by
    ``ArtifactStore.add_path`` under that directory's own name. It was claimed
    as a training input and protected by nothing, so the budget would have
    given up the model every retained job trains from, and which every resume
    resolves -- while the user's rule is that the base is never deleted.
    """
    run = tmp_path / "run"
    plain = run / "artifacts/art-plainbase001/model"
    plain.mkdir(parents=True)
    (plain / "model.safetensors").write_bytes(b"w" * 4096)
    (plain / "config.json").write_text('{"architectures": ["Fixture"]}', encoding="utf-8")
    first = _round(run, 1, score=0.1, created=1000.0, model="art-plainbase001", model_name="model")
    _round(run, 2, score=0.2, created=2000.0, model="art-plainbase001", model_name="model")
    by_artifact = {tuple(one.paths)[0].parent.name: one for one in weight_sets.census(run).sets}
    base = by_artifact["art-plainbase001"]
    assert base.kind == weight_sets.UNCLEAR and base.claimed_by == ("training.manifest",)
    assert base.protected == ("training_input",)
    # And it is not a wall: the round a later one superseded is still evictable.
    assert by_artifact[first].protected == ()
    assert [tuple(one.paths)[0].parent.name for one in weight_sets.census(run).evictable] == [first]
    # Six more rounds through the real guard at the default ceiling, with the
    # base still there at the end. Measured before this: the guard gave up the
    # base at round three -- it was the first evictable set it reached -- and
    # the next round could not resolve its own model.
    journal = Journal()
    guard = _guard(run, journal, limit=3)
    for index in range(3, 9):
        guard.check("train.submit")
        _round(run, index, score=0.1 * index, created=1000.0 * index,
               model="art-plainbase001", model_name="model")
    assert (plain / "model.safetensors").is_file()
    assert all(row["weight_set"]["kind"] == weight_sets.ADAPTER
               for row in journal.rows if row["event"] == "weight_set_evicted")


def test_a_chained_generation_is_an_input_without_becoming_unevictable(tmp_path):
    """Model evolution makes every round the next round's input.

    Protecting a job's inputs as such would make every candidate somebody's
    input and the ceiling a wall again, which is the defect this whole pass is
    about; only a set the run never produced is its foundation.
    """
    run = tmp_path / "run"
    first = _round(run, 1, score=0.1, created=1000.0)
    second = _round(run, 2, score=0.2, created=2000.0, model=first, model_name="output")
    _round(run, 3, score=0.3, created=3000.0, model=second, model_name="output")
    by_artifact = {tuple(one.paths)[0].parent.name: one for one in weight_sets.census(run).sets}
    assert by_artifact[first].protected == () and by_artifact[second].protected == ()
    assert set(tuple(one.paths)[0].parent.name
               for one in weight_sets.census(run).evictable) == {first, second}


def test_the_best_round_is_kept_however_late_the_run_stops_improving(tmp_path):
    """Scores falling: round one stays best and the newer candidates go."""
    run, journal, rows = _rounds(tmp_path, limit=3, count=6, improving=False)
    assert [row["outcome"] for row in rows] == ["admitted"] * 6, rows
    assert (run / "heval/frozen_candidates/eval-1/output").is_dir()
    kept = {tuple(one.attempts) for one in weight_sets.census(run).sets}
    assert ("eval-1",) in kept


def test_a_candidate_a_later_round_superseded_may_be_given_up(tmp_path):
    """Only the newest job's output is the frontier."""
    run = tmp_path / "run"
    run.mkdir()
    first = _round(run, 1, score=0.1, created=1000.0)
    second = _round(run, 2, score=0.2, created=2000.0)
    by_artifact = {tuple(one.paths)[0].parent.name: one for one in weight_sets.census(run).sets}
    assert by_artifact[first].protected == ()
    assert by_artifact[first].claimed_by == ("training.manifest",)
    assert by_artifact[second].protected == ("training_candidate",)


def test_job_order_is_the_recorded_time_not_the_job_name(tmp_path):
    """``round-10`` precedes ``round-2`` in every lexical order."""
    run = tmp_path / "run"
    run.mkdir()
    _round(run, 2, score=0.1, created=1000.0)
    tenth = _round(run, 10, score=0.2, created=2000.0)
    frontier = [one for one in weight_sets.census(run).sets if one.protected]
    assert [tuple(one.paths)[0].parent.name for one in frontier] == [tenth]


def test_an_evaluation_with_no_score_yet_keeps_a_superseded_candidate(tmp_path):
    """Its handoff names the attempt; the attempt is nowhere in its path."""
    run = tmp_path / "run"
    run.mkdir()
    first = _round(run, 1, score=0.1, created=1000.0)
    _round(run, 2, score=0.2, created=2000.0)
    handoff = run / "control/training_handoffs/eval-1"
    handoff.mkdir(parents=True)
    (handoff / "manifest.json").write_text(json.dumps(
        {"manifest": {"inputs": {"candidate": {"id": first, "name": "output"}}}}), encoding="utf-8")
    _broker(run, candidate_evaluations={"eval-1": {"candidate_sha256": "a" * 64}})
    by_artifact = {tuple(one.paths)[0].parent.name: one for one in weight_sets.census(run).sets}
    assert by_artifact[first].protected == ("unsettled_evaluation",)
    assert "broker.candidate" in by_artifact[first].claimed_by


def test_the_eviction_record_is_read_back_by_artifact_id(tmp_path):
    """The row a refusal is built from; the refusals themselves are below."""
    from multivac_rsi.storage import EVICTION_RECORD, evicted_artifacts
    run = tmp_path / "run"
    (run / "control").mkdir(parents=True)
    (run / EVICTION_RECORD).write_text(json.dumps(
        {"schema_version": "multivac_rsi.weight_eviction.v1",
         "paths": ["artifacts/art-000000000001/output"], "artifacts": ["art-000000000001"],
         "frees_bytes": 4096, "took_s": 0.1}) + "\n", encoding="utf-8")
    found = evicted_artifacts(run)
    assert found["art-000000000001"]["frees_bytes"] == 4096
    assert evicted_artifacts(tmp_path / "nothing-here") == {}


def _two_rounds(host, model, cfg):
    """Two real training rounds, through the platform's own submission path.

    Real plans, real leases, real outputs, real candidates: the first round's
    output is the generation a later round supersedes, which is the only kind
    the budget may give up. The refusals below are then measured on the records
    a real run leaves, not on records written by this test.
    """
    from multivac_rsi.training import TrainingRecipePolicy
    from multivac_rsi.training_action import TrainingAction
    from multivac_rsi.training_runtime import training_adapter_from_config
    action = TrainingAction(
        adapter=training_adapter_from_config(cfg), service=host.agent_context().train,
        artifacts=host.artifacts, model=model,
        policy=TrainingRecipePolicy({"steps": 1}, ("/steps",)), workroot=host.workspace,
        data_roots=("methods",), run_dir=host.run_dir / "control/training",
        journal=host.trajectory_journal(), startup_authority={"fixture": "method"})
    host.bind_training_action(action)
    request = host.workspace / "request.json"
    for job, changes in (("one", {}), ("two", {"/steps": 2})):
        request.write_text(json.dumps({"data_path": "methods/one", "changes": changes}),
                           encoding="utf-8")
        action.submit({"path": "request.json", "request_id": job})
        assert action.call("wait", {"job_id": job, "timeout_s": 120})["state"] == "completed"
    return action


def _the_budget_gives_up_the_first_round(host, action):
    """The real guard, on the real run: three sets, a ceiling of three."""
    journal = Journal()
    first = action.candidate_for_job("one").artifacts[0]
    before = weight_sets.census(host.run_dir)
    assert before.count == 3 and len(before.evictable) == 1
    _guard(host.run_dir, journal, limit=3).check("train.submit")
    assert [row["event"] for row in journal.rows] == ["weight_set_evicted"]
    assert weight_sets.census(host.run_dir).count == 2
    return first


def test_a_candidate_the_budget_gave_up_is_named_by_the_resolver(method_task):
    """In the process that removed it, where the path is already in the index."""
    host, model, _bundle, cfg = method_task
    action = _two_rounds(host, model, cfg)
    first = _the_budget_gives_up_the_first_round(host, action)
    with pytest.raises(TaskActionError) as refused:
        action.candidate_for_job("one")
    message = str(refused.value)
    assert "weight retention budget" in message and first.id in message
    assert "max_concurrent_weight_sets" in message
    assert action.candidate_for_job("two").artifacts[0].id != first.id


def test_a_resumed_run_asking_for_a_given_up_candidate_is_told_which_budget(method_task):
    """A restored run's artifact store has resolved nothing, so it raises KeyError.

    Measured on the first cut, which caught only OSError and ValueError: the
    refusal by name worked in the process that had already resolved the path
    and a resume -- the only reason it exists -- got a bare
    ``KeyError: unknown artifact art-...``, which says less than the
    FileNotFoundError it replaced. Resume is this path's whole case: recovery
    re-resolves every retained job's candidate, and at the default ceiling a
    thirty-round run has given up twenty-eight of them.
    """
    from multivac_rsi.artifacts import ArtifactStore
    host, model, _bundle, cfg = method_task
    action = _two_rounds(host, model, cfg)
    first = _the_budget_gives_up_the_first_round(host, action)
    # What a resume builds: a new store over the same root, index empty.
    cold = ArtifactStore(host.artifacts.root)
    assert cold._index == {}
    action.artifacts = cold
    with pytest.raises(TaskActionError) as refused:
        action.candidate_for_job("one")
    message = str(refused.value)
    assert "weight retention budget" in message and first.id in message
    # And the candidate the run still has resolves through the cold store.
    assert cold.resolve(action.candidate_for_job("two").artifacts[0]).is_dir()


# ------------------------------------------- each run gives up only its own


def test_a_parent_run_does_not_give_up_a_childs_weight_products(tmp_path):
    """Counted in the parent's census, removed only by the child's own guard.

    Measured before this: a parent's train.submit removed a child's scored
    candidate and journalled the eviction in the parent's ledger, so replaying
    the child's own ledger could not account for the child's own disk. The
    user's rule is that a run deletes only what it produced, and a child run is
    another run -- its own records, its own budget, its own result page.
    """
    run = tmp_path / "run"
    child = run / "children/l001-abcdef/run"
    _adapter(run / "heval/frozen_candidates/eval-1/output")
    _adapter(child / "heval/frozen_candidates/eval-2/output")
    _adapter(child / "heval/frozen_candidates/eval-3/output")
    _broker(run, scores={"eval-1": 0.5})
    _broker(child, scores={"eval-2": 0.1, "eval-3": 0.9})
    journal = Journal()
    assert weight_sets.census(run).count == 3
    with pytest.raises(TaskActionError) as refused:
        _guard(run, journal, limit=2).check("train.submit")
    # Every one of the child's files is still there.
    assert (child / "heval/frozen_candidates/eval-2/output").is_dir()
    assert (child / "heval/frozen_candidates/eval-3/output").is_dir()
    message = str(refused.value)
    assert "belong to child runs" in message
    row = next(r for r in journal.rows if r["event"] == "weight_budget_refused")
    assert row["child_run_sets"] == 2
    reasons = {r["reason"] for r in journal.rows if r["event"] == "weight_eviction_refused"}
    assert reasons == {"the path belongs to a child run, which gives up its own products"}


def test_nothing_is_removed_when_removing_everything_would_not_be_enough(tmp_path):
    """An irreversible delete for no gain is worse than an early refusal."""
    for attempt in ("eval-1", "eval-2", "eval-3", "eval-4"):
        _adapter(tmp_path / ("heval/frozen_candidates/%s/output" % attempt))
    _broker(tmp_path, scores={"eval-1": 0.1, "eval-2": 0.9}, selected_attempt_id="eval-2")
    journal = Journal()
    with pytest.raises(TaskActionError):
        _guard(tmp_path, journal, limit=2).check("train.submit")
    assert weight_sets.census(tmp_path).count == 4
    assert [r["event"] for r in journal.rows] == ["weight_budget_refused"]


def test_a_removal_that_raises_something_other_than_oserror_is_recorded(tmp_path, monkeypatch):
    """The cleanup path's own escape guard raises ValueError, not OSError."""
    _adapter(tmp_path / "heval/frozen_candidates/eval-1/output")
    _adapter(tmp_path / "heval/frozen_candidates/eval-2/output")
    _broker(tmp_path, scores={"eval-1": 0.1, "eval-2": 0.9})

    def escaped(path):
        raise ValueError("artifact cleanup path escaped its temporary directory")

    monkeypatch.setattr("multivac_rsi.artifacts.remove_tree", escaped)
    journal = Journal()
    with pytest.raises(TaskActionError):
        _guard(tmp_path, journal, limit=2).check("train.submit")
    failed = next(r for r in journal.rows if r["event"] == "weight_eviction_failed")
    assert failed["error"] == "ValueError" and failed["took_s"] >= 0


def test_the_census_says_where_its_depth_bound_stopped(tmp_path):
    """A bound that says nothing hides the shape this budget exists for."""
    deep = tmp_path / "artifacts/art-000000000001/models--V--N/snapshots/rev1"
    _adapter(deep)
    census = weight_sets.census(tmp_path)
    assert census.count == 0 and census.stopped_at_depth >= 1
    assert census.summary()["stopped_at_depth"] >= 1
    _adapter(tmp_path / "artifacts/art-000000000002/output")
    assert weight_sets.census(tmp_path).count == 1


def test_a_run_may_not_be_configured_to_keep_an_unbounded_number(tmp_path):
    from multivac_rsi.spec import PLATFORM_MAX_CONCURRENT_WEIGHT_SETS
    assert PLATFORM_MAX_CONCURRENT_WEIGHT_SETS == 16
    BudgetSpec(wall_s=60, max_concurrent_weight_sets=PLATFORM_MAX_CONCURRENT_WEIGHT_SETS)
    with pytest.raises(ValueError, match="must be at most 16"):
        BudgetSpec(wall_s=60, max_concurrent_weight_sets=1000000)

# ------------------------------- a resume of a run that used the budget

#: ``method_task``'s own entrypoint asserts the base is the fixture's first
#: model, which a chained round's input is not. This one trains from whatever
#: model it is given, which is what model evolution does.
ANY_MODEL = METHOD.replace(
    "assert (model/'model.safetensors').read_bytes()==b'initial'\n", "")


def _action(host, model, cfg, *, evolution=False):
    from multivac_rsi.training import TrainingRecipePolicy
    from multivac_rsi.training_action import TrainingAction
    from multivac_rsi.training_runtime import training_adapter_from_config
    action = TrainingAction(
        adapter=training_adapter_from_config(cfg), service=host.agent_context().train,
        artifacts=host.artifacts, model=model,
        policy=TrainingRecipePolicy({"steps": 1}, ("/steps",)), workroot=host.workspace,
        data_roots=("methods",), run_dir=host.run_dir / "control/training",
        journal=host.trajectory_journal(), startup_authority={"fixture": "method"},
        allow_model_evolution=evolution)
    host.bind_training_action(action)
    return action


def _restored(host, model, cfg, **extra):
    """What a resume builds: the same action over the same run, restoring."""
    from multivac_rsi.training import TrainingRecipePolicy
    from multivac_rsi.training_action import TrainingAction
    from multivac_rsi.training_runtime import training_adapter_from_config
    action = TrainingAction(
        adapter=training_adapter_from_config(cfg), service=host.agent_context().train,
        artifacts=host.artifacts, model=model,
        policy=TrainingRecipePolicy({"steps": 1}, ("/steps",)), workroot=host.workspace,
        data_roots=("methods",), run_dir=host.run_dir / "control/training",
        journal=host.trajectory_journal(), startup_authority={"fixture": "method"},
        restore_terminal=True, ledger=host.ledger, **extra)
    host.bind_training_action(action)
    return action


def _real_rounds(host, action, count, *, limit=3, chain=False):
    """``count`` real training rounds with the real guard at the gate.

    The guard is checked before each submission because that is where the
    platform checks it (``StorageGuard.check('train.submit')``, bound in
    run_config), so what the budget releases here is what it releases in a run.
    """
    journal = Journal()
    guard = _guard(host.run_dir, journal, limit=limit)
    request = host.workspace / "request.json"
    previous = None
    for index in range(1, count + 1):
        guard.check("train.submit")
        body = {"data_path": "methods/one", "changes": {"/steps": index}}
        if chain and previous is not None:
            body["base_job_id"] = previous
        request.write_text(json.dumps(body), encoding="utf-8")
        job = "r%d" % index
        action.submit({"path": "request.json", "request_id": job})
        assert action.call("wait", {"job_id": job, "timeout_s": 120})["state"] == "completed", job
        previous = job
    return journal, guard


def test_a_run_that_used_the_weight_budget_can_be_resumed_and_trains_again(method_task):
    """The end to end of it: five real rounds at the default, then a real resume.

    Measured before this, with the one-word fix to ``candidate_for_job`` in
    place: the resume did not reach that refusal at all. ``restore_terminal``
    re-resolves every retained terminal job's declared outputs
    (``operation_evidence._terminal_snapshot``), so the first candidate the
    budget had released raised ``KeyError: unknown artifact art-...`` and the
    run could not rebuild its training action. Any run that used this budget --
    at the default ceiling a thirty-round run releases twenty-eight
    candidates -- failed its first resume.
    """
    from multivac_rsi.host import Host
    from multivac_rsi.storage import evicted_artifacts
    host, model, _bundle, cfg = method_task
    action = _action(host, model, cfg)
    journal, _guard_used = _real_rounds(host, action, 5)
    released = sorted(evicted_artifacts(host.run_dir))
    assert len(released) == 3, released
    assert [row["event"] for row in journal.rows] == ["weight_set_evicted"] * 3
    assert weight_sets.census(host.run_dir).count == 3

    task, backend, run_dir = host.task, host.backend, host.run_dir
    host.close()
    resumed = Host.create(task, backend, run_dir, resume=True)
    try:
        back = _restored(resumed, model, cfg)
        resumed.bind_training_action(back)
        # Every round is back, with the released ones named as released.
        assert sorted(back._jobs) == ["r1", "r2", "r3", "r4", "r5"]
        gone = {job: list(entry["outputs_given_up"]) for job, entry in back._jobs.items()}
        assert sorted(one for ids in gone.values() for one in ids) == released
        rows = [json.loads(line) for line in (run_dir / "monitor_trajectory.jsonl").read_text().splitlines()]
        restored_rows = [row for row in rows if row["event"] == "training_restored"]
        assert len(restored_rows) == 5
        # The journal drops an empty field, so the two rounds whose outputs it
        # still holds say nothing rather than saying "nothing".
        assert sorted(one for row in restored_rows
                      for one in row.get("outputs_given_up", ())) == released
        assert sum("outputs_given_up" in row for row in restored_rows) == 3
        # The released generations are refused by name; the ones it kept resolve.
        for job in ("r1", "r2", "r3"):
            with pytest.raises(TaskActionError, match="weight retention budget"):
                back.candidate_for_job(job)
        assert resumed.artifacts.resolve(back.candidate_for_job("r5").artifacts[0]).is_dir()
        # And the run goes on training, which is the point of resuming it.
        _real_rounds(resumed, back, 1)
        assert back.call("status", {"job_id": "r1"})["state"] == "completed"
    finally:
        resumed.close()


def test_a_chained_submission_naming_a_released_generation_is_refused_by_name(method_task):
    """``base_job_id`` through the resolver, not around it.

    Measured before this: ``submit`` read ``previous['candidate']`` directly, so
    the Agent chaining from a generation the budget had released got a bare
    FileNotFoundError carrying a Host absolute path and no mention of the
    budget -- the very thing the named refusal replaced one call away. Four of
    the five weights configurations set ``allow_model_evolution``.
    """
    host, model, bundle, cfg = method_task
    (bundle / "run.py").write_text(ANY_MODEL, encoding="utf-8")
    action = _action(host, model, cfg, evolution=True)
    _real_rounds(host, action, 3, chain=True)
    released = sorted(__import__("multivac_rsi.storage", fromlist=["x"]).evicted_artifacts(host.run_dir))
    assert released, "the budget released nothing, so this measures nothing"
    (host.workspace / "request.json").write_text(json.dumps(
        {"data_path": "methods/one", "changes": {"/steps": 9}, "base_job_id": "r1"}), encoding="utf-8")
    with pytest.raises(TaskActionError) as refused:
        action.submit({"path": "request.json", "request_id": "chained"})
    message = str(refused.value)
    assert "weight retention budget" in message and "max_concurrent_weight_sets" in message
    assert str(host.run_dir) not in message and "/tmp" not in message


def test_a_retained_output_that_nobody_released_still_refuses_the_restore(method_task):
    """The budget's ledger is the proof; without it a missing output is damage."""
    from multivac_rsi.host import Host
    host, model, _bundle, cfg = method_task
    action = _action(host, model, cfg)
    _real_rounds(host, action, 2)
    kept = action.candidate_for_job("r2").artifacts[0]
    from multivac_rsi.artifacts import remove_tree
    remove_tree(host.artifacts.resolve(kept))
    task, backend, run_dir = host.task, host.backend, host.run_dir
    host.close()
    resumed = Host.create(task, backend, run_dir, resume=True)
    try:
        with pytest.raises(KeyError, match=kept.id):
            type(action)(adapter=action.adapter, service=resumed.agent_context().train,
                         artifacts=resumed.artifacts, model=model, policy=action.policy,
                         workroot=resumed.workspace, data_roots=("methods",),
                         run_dir=resumed.run_dir / "control/training",
                         journal=resumed.trajectory_journal(),
                         startup_authority={"fixture": "method"}, restore_terminal=True,
                         ledger=resumed.ledger)
    finally:
        resumed.close()


def test_a_terminal_snapshot_survives_the_round_trip_it_is_compared_through(method_task):
    """``repair_terminal_state`` compares the snapshot with a freeze/thaw of itself.

    So every field of it has to be JSON-native. Measured: the released-output
    field as a tuple came back a list, and nine tests across four files failed
    with "retained sealed operation changed before repair" -- a sealed repair
    refusing every interrupted terminal state. Nothing in the snapshot's own
    tests looked at the round trip, which is why a targeted set missed it.
    """
    from multivac_rsi.config_snapshot import freeze_json, thaw_json
    host, model, _bundle, cfg = method_task
    action = _action(host, model, cfg)
    _real_rounds(host, action, 3)
    snapshots = action.evidence.terminal_snapshots(
        artifacts=host.artifacts, ledger=host.ledger,
        given_up=type(action).released_outputs(action.evidence.root))
    assert len(snapshots) == 3
    for snapshot in snapshots:
        assert thaw_json(freeze_json(snapshot)) == snapshot
    assert any(snapshot["outputs_given_up"] for snapshot in snapshots)


def test_a_tampered_candidate_named_in_the_ledger_is_not_reported_as_given_up(method_task):
    """The refusal the Agent reads takes the same reading of ValueError.

    ``candidate_for_job`` catches OSError, ValueError and KeyError and asks the
    eviction ledger what happened. Only "not on disk" is the budget's doing: a
    candidate whose bytes no longer match the seal is a mismatch even when its
    id is in the ledger, or an operator reads a tampering as a recovery.
    """
    from multivac_rsi.storage import EVICTION_RECORD
    from multivac_rsi.task_actions import TaskActionError
    host, model, _bundle, cfg = method_task
    action = _action(host, model, cfg)
    _real_rounds(host, action, 1)
    kept = action.candidate_for_job("r1").artifacts[0]
    os.chmod(host.artifacts.resolve(kept) / "model.safetensors", 0o644)
    (host.artifacts.resolve(kept) / "model.safetensors").write_text("tampered", encoding="utf-8")
    with (host.run_dir / EVICTION_RECORD).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"schema_version": "multivac_rsi.weight_eviction.v1",
                                 "paths": ["artifacts/%s/output" % kept.id],
                                 "artifacts": [kept.id], "frees_bytes": 1, "took_s": 0.0}) + "\n")
    with pytest.raises(TaskActionError) as refusal:
        action.candidate_for_job("r1")
    message = str(refusal.value)
    assert "does not match what was sealed" in message and kept.id in message
    assert "budget" not in message and "no longer on disk" not in message


def test_a_released_id_does_not_excuse_an_output_whose_bytes_differ(method_task):
    """The ledger excuses "gone", never "different".

    A run could otherwise license tampering by naming the id in its own record:
    the digest check is what this snapshot exists for, so only KeyError and
    FileNotFoundError -- the two ways "not on disk" arrives, from a store that
    never resolved the id and from one that had -- are answered by the ledger.
    """
    from multivac_rsi.host import Host
    from multivac_rsi.storage import EVICTION_RECORD
    host, model, _bundle, cfg = method_task
    action = _action(host, model, cfg)
    _real_rounds(host, action, 2)
    kept = action.candidate_for_job("r2").artifacts[0]
    inside = host.artifacts.resolve(kept)
    # On disk, named in the ledger, and not what the seal says it is.
    os.chmod(inside / "model.safetensors", 0o644)
    (inside / "model.safetensors").write_text("tampered", encoding="utf-8")
    with (host.run_dir / EVICTION_RECORD).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"schema_version": "multivac_rsi.weight_eviction.v1",
                                 "paths": ["artifacts/%s/output" % kept.id],
                                 "artifacts": [kept.id], "frees_bytes": 1, "took_s": 0.0}) + "\n")
    task, backend, run_dir = host.task, host.backend, host.run_dir
    host.close()
    resumed = Host.create(task, backend, run_dir, resume=True)
    try:
        with pytest.raises(ValueError, match="hash mismatch"):
            _restored(resumed, model, cfg)
    finally:
        resumed.close()


def test_the_tracked_restore_reads_the_same_ledger(method_task):
    """``prepare_running_restore`` is the second door into the same check.

    A tracked resume (``restore_running``) validates its retained terminal jobs
    through the same ``terminal_snapshots``, so it meets the released candidate
    on the same line; this calls it directly on a run whose budget released
    three of five rounds.
    """
    from multivac_rsi.host import Host
    from multivac_rsi.storage import evicted_artifacts
    from multivac_rsi.training_action import TrainingAction
    host, model, cfg = method_task[0], method_task[1], method_task[3]
    action = _action(host, model, cfg)
    _real_rounds(host, action, 5)
    assert len(evicted_artifacts(host.run_dir)) == 3
    task, backend, run_dir = host.task, host.backend, host.run_dir
    host.close()
    resumed = Host.create(task, backend, run_dir, resume=True)
    try:
        jobs, active = TrainingAction.prepare_running_restore(
            evidence=action.evidence, adapter=action.adapter, policy=action.policy,
            model=model, artifacts=resumed.artifacts, fixed_inputs={}, data_roots=action.data_roots,
            allow_model_evolution=False, ledger=resumed.ledger,
            retention_journal=resumed.gateway.retention_journal)
        assert sorted(jobs) == ["r1", "r2", "r3", "r4", "r5"] and active == []
        assert sorted(one for entry in jobs.values() for one in entry["outputs_given_up"]) == \
            sorted(evicted_artifacts(run_dir))
    finally:
        resumed.close()


def test_a_running_jobs_collected_output_is_claimed_by_nothing_and_kept(tmp_path):
    """Why the collection snapshot cannot meet the same wall.

    ``active_snapshot`` resolves a running job's collected outputs too. The
    budget cannot have released one: a job that has not reached a terminal
    state publishes no candidate into ``state.json``, so nothing claims its
    output and an unclaimed set is never given up -- and once the job is
    running with a candidate recorded, ``unfinished_training`` holds every
    artifact it names.
    """
    _adapter(tmp_path / "artifacts/art-collected001/output")
    _training_job(tmp_path, "round-1", state="running", inputs=("art-0000000000ba",), outputs=())
    one = weight_sets.census(tmp_path).sets[0]
    assert one.claimed_by == ("none",) and one.protected == ("unclaimed",)
    assert weight_sets.census(tmp_path).evictable == []


# ------------------------------- the reference arm shares the base it came from


def test_the_reference_arm_and_the_training_base_are_one_set_through_the_store(tmp_path):
    """Every weights configuration declares one, and it is the base's own bytes.

    ``references: {"pristine_model": {"from": "source:model"}}`` is frozen into
    ``heval/frozen_candidates/reference-pristine_model/``, which this census
    scans. Measured on the real shape: with an ``artifact_object_store`` both
    snapshots are hard links to one payload -- one inode, one set -- and a run
    trains thirty rounds of thirty at the default ceiling. Without a store they
    are two sets and the second submission is refused, which is what every
    weights run on disk before a read-only tree could be adopted into the store
    actually held: two 51.77 GiB copies of one 27B base.
    """
    from multivac_rsi import artifacts as store_module
    from multivac_rsi.adapters import ArtifactStoreAdapter
    from multivac_rsi.artifacts import ArtifactStore, CANDIDATE_SNAPSHOT_EXCLUDES, ObjectStore, link_or_copy_tree

    def arm(label, *, with_store, limit, rounds):
        run = tmp_path / label / "run"
        run.mkdir(parents=True)
        source = tmp_path / label / "asset/models--Fixture--27B"
        _base(source, size=4096)
        store = ObjectStore(tmp_path / label / "objects") if with_store else None
        previous = store_module._OBJECT_STORE
        store_module._OBJECT_STORE = store
        try:
            shop = ArtifactStore(run / "artifacts", object_store=store)
            # The training side: operation_startup's own call.
            base = shop.add_path(source)
            # The reference arm: eval_broker.bind_reference's own call, then the
            # frozen copy the Broker links beside it.
            frozen = ArtifactStoreAdapter(shop).freeze(source, metadata={
                "reference_id": "pristine_model", "source_root": str(source.parent),
                "snapshot_excludes": CANDIDATE_SNAPSHOT_EXCLUDES})
            reference = run / "artifacts" / frozen["artifact"]["id"] / frozen["artifact"]["name"]
            link_or_copy_tree(reference, run / "heval/frozen_candidates/reference-pristine_model"
                              / frozen["artifact"]["name"])
            assert base.sha256 == frozen["artifact"]["sha256"]
        finally:
            store_module._OBJECT_STORE = previous
        sets = weight_sets.census(run).count
        journal = Journal()
        guard = _guard(run, journal, limit=limit)
        admitted = 0
        for index in range(1, rounds + 1):
            try:
                guard.check("train.submit")
            except TaskActionError:
                break
            admitted += 1
            artifact = _round(run, index, score=0.1 * index, created=1000.0 + index,
                              model=base.id, model_name=source.name)
            attempt = "eval-%d" % index
            _link_into(run / ("artifacts/%s/output" % artifact),
                       run / ("heval/frozen_candidates/%s/output" % attempt))
            _broker(run, scores={"eval-%d" % k: 0.1 * k for k in range(1, index + 1)})
        return sets, admitted, weight_sets.census(run).count

    # One set for the two snapshots, and the run trains to the end at three.
    assert arm("shared", with_store=True, limit=3, rounds=30) == (1, 30, 3)
    # Without a store they are two, and three is a wall at the second round.
    two, admitted, _held = arm("private", with_store=False, limit=3, rounds=30)
    assert (two, admitted) == (2, 1)
    # Such a run needs four, which is the shape to declare when there is no store.
    assert arm("private-four", with_store=False, limit=4, rounds=30)[1] == 30

# ------------------------------- the top run's own start gate


def test_a_training_configuration_below_the_working_set_is_refused_when_checked(monkeypatch):
    """A real weights configuration, with only its ceiling tightened.

    Measured before this: ``max_concurrent_weight_sets`` of 1 and of 2 both
    loaded and checked clean, and the run then refused its *second*
    ``train.submit`` hours in, with no number in the refusal -- the same wall
    this budget refuses a child at its start for. ``spec.py`` only bounded the
    field above (sixteen) and below (positive).
    """
    import os
    from multivac_rsi.child_runs import merge_overlay
    from multivac_rsi.run_config import RunConfig
    from site_examples import site_patch
    source = Path(__file__).resolve().parent.parent / "examples/run_configs/aisle_color_001_self_weights.json"
    raw = json.loads(source.read_text(encoding="utf-8"))
    key = (raw["agent"].get("driver") or {}).get("api_key_env")
    if key:
        monkeypatch.setenv(key, "driver-key-for-the-check")
    patch = site_patch(source) or {}

    def checked(sets):
        extra = {"task_setup": {"options": {"overrides": {"budget": {"max_concurrent_weight_sets": sets}}}}}
        overlay = merge_overlay(patch, extra) if patch else extra
        config = RunConfig.load(source, overlay=[overlay])
        assert config.training, "this example must declare training for the gate to apply"
        return config.check()

    for sets in (1, 2):
        with pytest.raises(ValueError, match="no working set") as refused:
            checked(sets)
        assert "declares at least %d" % weight_sets.WEIGHT_WORKING_SET in str(refused.value)
    # The working set itself, and more, are fine.
    checked(weight_sets.WEIGHT_WORKING_SET)
    checked(weight_sets.WEIGHT_WORKING_SET + 1)


def test_the_refusal_at_the_gate_names_the_number_to_declare(tmp_path):
    """The run that is already past its configuration gets the number too."""
    _adapter(tmp_path / "heval/frozen_candidates/eval-1/output")
    _adapter(tmp_path / "heval/frozen_candidates/eval-2/output")
    _broker(tmp_path, scores={"eval-1": 0.1, "eval-2": 0.9}, selected_attempt_id="eval-2")
    journal = Journal()
    with pytest.raises(TaskActionError) as refused:
        _guard(tmp_path, journal, limit=1).check("train.submit")
    message = str(refused.value)
    assert "max_concurrent_weight_sets %d" % weight_sets.WEIGHT_WORKING_SET in message
    # At or above the working set there is nothing to advise: the same refusal,
    # from a run holding three sets every one of which the Broker keeps.
    _adapter(tmp_path / "heval/frozen_candidates/reference-pristine/output")
    _broker(tmp_path, scores={"eval-1": 0.1, "eval-2": 0.9}, selected_attempt_id="eval-1",
            references={"eval-2": {}})
    assert weight_sets.census(tmp_path).count == 3 and weight_sets.census(tmp_path).evictable == []
    with pytest.raises(TaskActionError) as high:
        _guard(tmp_path, journal, limit=3).check("train.submit")
    assert "declares max_concurrent_weight_sets" not in str(high.value)
