"""RsibenchGpqaHevalBackend — real HEVAL path, refuse fixture closing."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from rsiplat.eval_backends import resolve_score_backend, registry_names
from rsiplat.score_backends.rsibench_gpqa_heval import (
    RsibenchGpqaHevalBackend,
    RsibenchGpqaHevalBackendError,
)
from rsiplat.task_package import load_task_package

PKG = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "task_packages"
    / "rsibench_gpqa_diamond"
)


@pytest.fixture(scope="module")
def pkg():
    return load_task_package(PKG)


def test_registry_includes_rsibench_gpqa_heval():
    assert "rsibench_gpqa_heval" in registry_names()


def test_package_loads_and_agent_has_no_gold(pkg):
    assert pkg.host.score_backend_name == "rsibench_gpqa_heval"
    blob = json.dumps(pkg.agent.to_dict())
    assert "GOLD" not in blob
    assert pkg.agent.package_id == "rsibench-gpqa-diamond"
    assert {it.id for it in pkg.primary_profile.items} >= {"gpqa_001", "gpqa_004"}


def test_backend_refuses_fixture_only(tmp_path: Path, pkg):
    backend = resolve_score_backend(pkg.primary_profile, name="rsibench_gpqa_heval")
    assert isinstance(backend, RsibenchGpqaHevalBackend)
    (tmp_path / "harbor_scores.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RsibenchGpqaHevalBackendError, match="harbor_scores|answers"):
        backend.score(tmp_path, pkg.primary_profile)


def test_backend_scores_via_heval(tmp_path: Path, pkg):
    data = Path(os.environ.get("RSIBENCH_DATA", "/workspace/RSIBench-Data"))
    if not data.is_dir():
        pytest.skip("RSIBench-Data not present")
    from rsiplat.eval_contract import load_eval_profile

    smoke = load_eval_profile(
        Path(__file__).resolve().parents[1]
        / "examples"
        / "task_packages"
        / "rsibench_gpqa_diamond"
        / "eval"
        / "profile_smoke_n2.json"
    )
    backend = resolve_score_backend(
        smoke, name="rsibench_gpqa_heval", run_dir=tmp_path / "heval"
    )
    golds = {it.id: it.answer for it in smoke.items}
    (tmp_path / "answers.json").write_text(
        json.dumps({"answers": golds}), encoding="utf-8"
    )
    # Fixture present must still be ignored (answers drive HEVAL).
    (tmp_path / "harbor_scores.json").write_text(
        json.dumps({"smoke_n2": {"gpqa_001": 0.0, "gpqa_004": 0.0}}),
        encoding="utf-8",
    )
    scores = backend.score(tmp_path, smoke)
    assert scores["smoke_n2"]["gpqa_001"] == 1.0
    assert scores["smoke_n2"]["gpqa_004"] == 1.0
    assert backend.last_meta.get("path", "").startswith("rsiplat.heval")
    harbor = backend.last_meta["harbor_local_verifier"]
    assert harbor.get("skipped") is not True
    assert set(harbor["tasks"]) == {it.id for it in smoke.items}
    for case in harbor["tasks"].values():
        assert case.get("skipped") is not True
        assert case["exit_code"] == 0
        assert case["reward"] == "1"
    assert not (tmp_path / "gold.json").exists()
