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
