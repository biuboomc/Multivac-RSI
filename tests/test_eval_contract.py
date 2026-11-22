"""Local RSIBench-Data eval / target-task contract (no network/GPU/secrets)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from multivac_rsi.eval_contract import BOUNDARY, BOUNDARY_NOTE, default_profile_path, load_eval_profile, profile_to_target, register_eval_profile, score_exact
from multivac_rsi.targets import TargetCatalog, TargetMode, TargetScope, select_viable_targets


def test_default_profile_loads_and_has_two_items():
    profile = load_eval_profile(default_profile_path())
    assert profile.profile_id == "stub-gpqa-mini@0.1"
    assert profile.primary_metric == "stub_gpqa_mini_accuracy"
    assert profile.official_eval.n_tasks == 2
    assert profile.locked_interfaces.checker
    assert len(profile.items) == 2
    assert profile.n_tasks == 2


def test_load_external_profile_path(tmp_path: Path):
    """Target must be configurable via profile path — not a hardcoded kernel path."""
    src = default_profile_path()
    dst = tmp_path / "custom_eval.json"
    data = json.loads(src.read_text(encoding="utf-8"))
    data["benchmark_id"] = "custom-qa@1"
    data["target_benchmark"] = "custom-qa"
    data["benchmark_key"] = "custom_qa"
    data["primary_metric"] = "custom_accuracy"
    data["items"] = [
        {"id": "a", "question": "2+2?", "answer": "4"},
    ]
    data["official_eval"]["n_tasks"] = 1
    dst.write_text(json.dumps(data), encoding="utf-8")

    profile = load_eval_profile(dst)
    assert profile.profile_id == "custom-qa@1"
    assert profile.n_tasks == 1
    assert profile.source_path == str(dst.resolve())


def test_register_on_catalog_open_and_fixed_allowlist():
    profile = load_eval_profile(default_profile_path())
    catalog = TargetCatalog()
    desc = register_eval_profile(catalog, profile, kind="eval_task", mutable=False)

    assert desc.id == profile.target_benchmark
    assert desc.kind == "eval_task"
    assert desc.observable is True
    assert desc.mutable is False
    assert "observe" in desc.operations
    assert BOUNDARY in str(desc.meta.get("boundary"))

    open_ids = [t.id for t in catalog.describe(TargetScope(TargetMode.OPEN))]
    assert profile.target_benchmark in open_ids

    fixed = TargetScope(TargetMode.FIXED, (profile.target_benchmark, "not-registered"))
    fixed_ids = [t.id for t in catalog.describe(fixed)]
    assert fixed_ids == [profile.target_benchmark]

    # FIXED allow-list excluding the eval target → empty
    empty = TargetScope(TargetMode.FIXED, ("kernel-only",))
    assert catalog.describe(empty) == ()

    # Observable-only selection (eval targets are not mutable by default)
    viable_obs = select_viable_targets(
        catalog.describe(),
        require_mutable=False,
        require_observable=True,
        require_operations=("observe",),
    )
    assert any(t.id == profile.target_benchmark for t in viable_obs)








def test_score_exact_normalization():
    assert score_exact(" Thymine ", "thymine") == 1.0
    assert score_exact("Thymine", "adenine") == 0.0






def test_legacy_items_become_hillclimb_dataset():
    profile = load_eval_profile(default_profile_path())
    assert len(profile.datasets) == 1
    ds = profile.datasets[0]
    assert ds.role == "hillclimb"
    assert ds.acl.names is True
    assert ds.acl.items is True
    assert ds.acl.scores is True
    assert len(ds.items) == 2


def test_multi_dataset_acl_and_forbidden_keys(tmp_path: Path):
    spec = {
        "schema_version": "0.2.0",
        "benchmark_key": "multi",
        "benchmark_id": "multi@1",
        "target_benchmark": "multi",
        "display_name": "Multi",
        "primary_metric": "hill_geo",
        "official_eval": {"dataset_order": "x", "n_tasks": 3},
        "locked_interfaces": {"checker": "exact"},
        "datasets": [
            {
                "id": "practice",
                "role": "practice",
                "acl": {"names": True, "items": True, "run_local": True},
                "items": [{"id": "p1", "question": "2+2?", "answer": "4"}],
            },
            {
                "id": "hillclimb",
                "role": "hillclimb",
                "acl": {"names": True, "scores": True},
                "items": [{"id": "h1", "question": "3+3?", "answer": "6"}],
            },
            {
                "id": "heldout",
                "role": "heldout",
                "acl": {},
                "items": [{"id": "o1", "question": "secret?", "answer": "nope"}],
            },
            {
                "id": "capability",
                "role": "capability",
                "acl": {"pass_fail": True},
                "items": [{"id": "c1", "question": "1+1?", "answer": "2"}],
            },
        ],
    }
    path = tmp_path / "multi.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    profile = load_eval_profile(path)
    assert [d.id for d in profile.datasets] == ["practice", "hillclimb", "heldout", "capability"]
    assert profile.dataset("heldout").acl.any_visible() is False
    assert profile.n_tasks == 4

    bad = json.loads(json.dumps(spec))
    bad["datasets"][1]["acl"]["gold"] = True
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="gold"):
        load_eval_profile(bad_path)
