"""Fake ScoreBackend for contract tests.

Rejects agent-supplied ``profile_path``. Gold never enters trajectories —
this backend only returns scalar maps; callers must not journal gold.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from rsiplat.eval_contract import EvalProfile, score_exact


class FakeScoreBackendError(PermissionError):
    """Policy failure on the fake backend contract hooks."""


class FakeScoreBackend:
    """Contract-test hook: name ``fake``; refuse agent profile_path; no gold leak."""

    name = "fake"

    def score(
        self,
        workroot: Path,
        profile: EvalProfile,
        *,
        agent_req: Mapping[str, Any] | None = None,
    ) -> dict[str, dict[str, float]]:
        self.reject_agent_profile_path(agent_req)
        # Score answers.json if present; never write gold into workroot.
        import json

        answers_path = Path(workroot) / "answers.json"
        answers: dict[str, str] = {}
        if answers_path.is_file():
            raw = json.loads(answers_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("answers"), dict):
                answers = {str(k): str(v) for k, v in raw["answers"].items()}
            elif isinstance(raw, dict):
                answers = {str(k): str(v) for k, v in raw.items() if k != "gold"}
        out: dict[str, dict[str, float]] = {}
        datasets = list(profile.datasets or ())
        if not datasets and profile.items:
            out["hillclimb"] = {
                it.id: score_exact(answers.get(it.id, ""), it.answer) for it in profile.items
            }
            return out
        for ds in datasets:
            out[ds.id] = {
                it.id: score_exact(answers.get(it.id, ""), it.answer) for it in ds.items
            }
        return out

    @staticmethod
    def reject_agent_profile_path(req: Mapping[str, Any] | None) -> None:
        if req and "profile_path" in req:
            raise FakeScoreBackendError(
                "fake backend refuses agent profile_path (Host binds profile)"
            )


__all__ = ["FakeScoreBackend", "FakeScoreBackendError"]
