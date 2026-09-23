"""ScoreBackend thin protocol + fake/harbor fixtures."""

from __future__ import annotations

import json
from pathlib import Path

from rsiplat.eval_backends import ScoreBackend, resolve_score_backend
from rsiplat.eval_contract import load_eval_profile
from rsiplat.score_backends.fake import FakeScoreBackend

FIXTURE_PROFILE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "task_packages"
    / "explicit_control"
    / "eval"
    / "profile.json"
)


def test_resolve_harbor_is_score_backend(tmp_path: Path):
    profile = load_eval_profile(FIXTURE_PROFILE)
    backend = resolve_score_backend(profile, name="harbor")
    assert isinstance(backend, ScoreBackend)
    (tmp_path / "answers.json").write_text(
        json.dumps({"p1": "4", "h1": "6", "c1": "2"}), encoding="utf-8"
    )
    scores = backend.score(tmp_path, profile)
    assert scores["hillclimb"]["h1"] == 1.0


def test_fake_backend_protocol_and_no_gold_in_workroot(tmp_path: Path):
    profile = load_eval_profile(FIXTURE_PROFILE)
    backend: ScoreBackend = FakeScoreBackend()
    assert backend.name == "fake"
    (tmp_path / "answers.json").write_text(json.dumps({"h1": "6"}), encoding="utf-8")
    scores = backend.score(tmp_path, profile)
    assert "hillclimb" in scores
    # Ensure we did not materialize gold beside answers
    assert list(tmp_path.iterdir()) == [tmp_path / "answers.json"]
