"""T1: rsibench_gpqa_heval agent last-result / submit-attempt projection whitelist.

Agent may see attempt-level aggregate/score (+ §1.D diagnostics). Gold / stems /
options / HEVAL internals (_host_gold_letter, attempt_dir, harbor verifier meta)
stay Host-only. Does **not** claim package-1 closed.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from rsiplat.eval_backends import resolve_score_backend
from rsiplat.eval_broker import EvalBroker
from rsiplat.eval_contract import load_eval_profile
from rsiplat.heval import _contains_gold_leak
from rsiplat.score_backends.rsibench_gpqa_projection import (
    RSIBENCH_AGENT_VISIBLE_RESULT_FIELDS,
    RSIBENCH_FORBIDDEN_SUBSTRINGS,
    is_rsibench_gpqa_profile,
)
from rsiplat.task_package import assert_no_host_leak, load_task_package

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "examples" / "task_packages" / "rsibench_gpqa_diamond"
SMOKE_PROFILE = PKG / "eval" / "profile_smoke_n2.json"


@pytest.fixture(scope="module")
def smoke_profile():
    return load_eval_profile(SMOKE_PROFILE)


@pytest.fixture(scope="module")
def pkg():
    return load_task_package(PKG)


def _submit_and_last_result(
    broker: EvalBroker, ws: Path, answers: dict[str, str]
) -> tuple[dict, dict]:
    (ws / "answers.json").write_text(
        json.dumps({"answers": answers}, ensure_ascii=False), encoding="utf-8"
    )
    ack = broker.submit_attempt(
        {
            "kind": "answers",
            "path": "answers.json",
            "rationale": "t1 projection probe",
            "changed_surface": "answers",
        }
    )
    result = broker.last_result({})
    return ack, result


def test_package_score_backend_is_rsibench_gpqa_heval(pkg):
    assert pkg.host.score_backend_name == "rsibench_gpqa_heval"
    assert is_rsibench_gpqa_profile(pkg.primary_profile)


def test_submit_attempt_ack_has_no_scores_or_gold(tmp_path: Path, smoke_profile):
    """submit-attempt ack is acceptance only; scores come from last-result."""
    ws = tmp_path / "ws"
    ws.mkdir()
    broker = EvalBroker.open(smoke_profile, workroot=ws, run_dir=tmp_path / "heval")
    answers = {it.id: it.answer for it in smoke_profile.items}
    ack, _ = _submit_and_last_result(broker, ws, answers)
    assert set(ack.keys()) <= {"attempt_id", "accepted"}
    assert ack["accepted"] is True
    assert "aggregate" not in ack
    assert "score" not in ack
    assert "gold" not in json.dumps(ack).lower()


def test_last_result_matches_rsibench_whitelist_no_heval_internals(
    tmp_path: Path, smoke_profile
):
    ws = tmp_path / "ws"
    ws.mkdir()
    broker = EvalBroker.open(smoke_profile, workroot=ws, run_dir=tmp_path / "heval")
    answers = {it.id: it.answer for it in smoke_profile.items}
    _, result = _submit_and_last_result(broker, ws, answers)

    assert set(result.keys()) <= RSIBENCH_AGENT_VISIBLE_RESULT_FIELDS
    assert result.get("aggregate") is not None
    assert result.get("score") == result.get("aggregate")
    assert result.get("ok") is True
    for key in (
        "invalid_answer",
        "timeout",
        "token_cost",
        "trajectory_structure",
        "harbor_error_types",
        "baseline_diagnostics",
    ):
        assert key in result
    assert _contains_gold_leak(result) is False

    blob = json.dumps(result, ensure_ascii=False)
    for needle in RSIBENCH_FORBIDDEN_SUBSTRINGS:
        assert needle not in blob, f"agent last_result leaked {needle}"
    assert_no_host_leak(result, context="rsibench last_result answers")


def test_answer_feedback_does_not_expose_host_verifier_metadata(
    tmp_path: Path, smoke_profile
):
    """ScoreBackend last_meta may hold Host gold; last_result must not."""
    if not Path(os.environ.get("RSIBENCH_DATA", "/workspace/RSIBench-Data")).is_dir():
        pytest.skip("RSIBench-Data not present")

    ws = tmp_path / "ws"
    ws.mkdir()
    run = tmp_path / "heval"
    backend = resolve_score_backend(
        smoke_profile, name="rsibench_gpqa_heval", run_dir=run / "backend"
    )
    assert backend is not None
    broker = EvalBroker.open(
        smoke_profile,
        workroot=ws,
        run_dir=run,
        dataset_scorer=backend.score,
    )
    answers = {it.id: "A" for it in smoke_profile.items}
    (ws / "answers.json").write_text(
        json.dumps({"answers": answers}, ensure_ascii=False), encoding="utf-8"
    )
    # This CPU check scores answer files and their feedback projection. Actual
    # checkpoint evaluation is covered by the separate weights submission path.
    host_scores = backend.score(ws, smoke_profile)
    ack = broker.submit_attempt(
        {
            "kind": "answers",
            "path": "answers.json",
            "rationale": "answer feedback projection probe",
            "changed_surface": "answers",
        }
    )
    assert ack["accepted"] is True
    harbor = backend.last_meta["harbor_local_verifier"]
    assert harbor.get("skipped") is not True
    for case in harbor["tasks"].values():
        assert case.get("skipped") is not True
        assert case["reward"] == case["expected_reward_if_gold"]
    result = broker.last_result({})
    values = [value for scores in host_scores.values() for value in scores.values()]
    public_dataset, = result["datasets"]
    assert public_dataset["aggregate"] == pytest.approx(sum(values) / len(values))
    assert set(result.keys()) <= RSIBENCH_AGENT_VISIBLE_RESULT_FIELDS
    assert _contains_gold_leak(result) is False
    blob = json.dumps(result, ensure_ascii=False)
    for needle in RSIBENCH_FORBIDDEN_SUBSTRINGS:
        assert needle not in blob, f"agent last_result leaked {needle}"
    assert_no_host_leak(result, context="rsibench last_result answers and Host verifier metadata")

    assert "_host_gold_letter" not in blob
    assert "attempt_dir" not in blob
    assert not (ws / "gold.json").exists()
    workroot_blob = "\n".join(
        p.read_text(encoding="utf-8", errors="ignore")
        for p in ws.rglob("*")
        if p.is_file()
    )
    assert "_host_gold_letter" not in workroot_blob


def test_task_view_agent_surface_no_gold_stem_options(tmp_path: Path, smoke_profile):
    broker = EvalBroker.open(
        smoke_profile, workroot=tmp_path / "ws", run_dir=tmp_path / "heval"
    )
    view = broker.task_view({})
    assert _contains_gold_leak(view) is False
    assert_no_host_leak(view, context="rsibench task_view")
    blob = json.dumps(view, ensure_ascii=False)
    assert "stems" not in view
    assert '"gold"' not in blob.lower()
    for it in smoke_profile.items:
        frag = it.question.strip().split("\n", 1)[0][:40]
        if frag:
            assert frag not in blob
        # Single letters A-D appear in checker labels; assert no gold *field*.
        assert f'"answer": "{it.answer}"' not in blob
        assert f'"gold": "{it.answer}"' not in blob
