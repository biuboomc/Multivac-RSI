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

from multivac_rsi.eval_broker import EvalBroker
from multivac_rsi.eval_contract import load_eval_profile
from multivac_rsi.heval import _contains_gold_leak
from multivac_rsi_evals_rsibench.rsibench_gpqa_projection import (
    RSIBENCH_AGENT_VISIBLE_RESULT_FIELDS,
    RSIBENCH_FORBIDDEN_SUBSTRINGS,
    is_rsibench_gpqa_profile,
)
from multivac_rsi.task_package import assert_no_host_leak, load_task_package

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
