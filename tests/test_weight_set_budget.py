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
    # 4096 bytes once, not three times.
    assert one.bytes == 4096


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


def test_a_training_input_is_claimed_and_may_be_given_up(tmp_path):
    """The generation before: a 51.77 GiB adopted base is exactly this case."""
    _base(tmp_path / "artifacts/art-0000000000ba/initial")
    _training_job(tmp_path, "round-1", state="completed", inputs=("art-0000000000ba",),
                  outputs=("art-000000000011",))
    census = weight_sets.census(tmp_path)
    one = census.sets[0]
    assert one.claimed_by == ("training.manifest",)
    assert one.protected == ()
    assert [one.paths[0].name for one in census.evictable] == ["initial"]


def test_nothing_a_running_training_job_touches_is_given_up(tmp_path):
    """Its input is being read and its output written, so both say so."""
    _base(tmp_path / "artifacts/art-0000000000ba/initial")
    _adapter(tmp_path / "artifacts/art-000000000011/output")
    _training_job(tmp_path, "round-1", state="running", inputs=("art-0000000000ba",),
                  outputs=("art-000000000011",))
    census = weight_sets.census(tmp_path)
    assert [one.protected for one in census.sets] == [("unfinished_training",)] * 2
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
    assert row["freed_bytes"] == 2048
    assert row["weight_set"]["attempts"] == ["eval-1"]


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


def test_a_path_inside_the_shared_object_store_is_refused(tmp_path):
    """Store payloads are reclaimed by gc, which counts links across runs."""
    run = tmp_path / "run"
    store = run / "artifact_objects"
    payload = _adapter(store / "objects/abc/payload")
    guard = _guard(run, Journal(), limit=1, object_store=store)
    assert guard._refuse_eviction(payload) == "the path is inside the shared object store"
    # And a product of the run itself is not refused by any of these rules.
    product = _adapter(run / "heval/frozen_candidates/eval-1/output")
    assert guard._refuse_eviction(product) is None


def test_a_removal_that_fails_is_recorded_and_does_not_fail_the_run(tmp_path, monkeypatch):
    _adapter(tmp_path / "heval/frozen_candidates/eval-1/output")
    _adapter(tmp_path / "heval/frozen_candidates/eval-2/output")
    _broker(tmp_path, scores={"eval-1": 0.1, "eval-2": 0.9})
    from multivac_rsi import storage as storage_module

    def refuse(path):
        raise OSError(13, "Permission denied")

    monkeypatch.setattr("multivac_rsi.artifacts.remove_tree", refuse)
    journal = Journal()
    with pytest.raises(TaskActionError):
        _guard(tmp_path, journal, limit=1).check("train.submit")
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
    assert row["weight_set"]["bytes"] == 4096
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
    # 8192*2 bytes of base shards plus one 2048-byte adapter, counted once.
    assert report["bytes"] == 8192 * 2 + 2048
    assert report["frees_bytes"] == report["bytes"]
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
    assert rows["run-a"]["weight_set_bytes"] == 4096 + 4096 * 2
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
    assert report["bytes"] == 4096 + 1024
    # Only the set nothing else links frees anything.
    assert report["frees_bytes"] == 1024
