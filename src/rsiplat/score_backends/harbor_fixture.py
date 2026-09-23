"""Harbor plugin slot — fixture/smoke path (no real Harbor cluster).

Reads ``harbor_scores.json`` under workroot when present; otherwise scores
``answers.json`` via exact match. Never claims a live Harbor connection.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rsiplat.eval_contract import EvalProfile, score_exact


class HarborFixtureBackend:
    """Smoke ScoreBackend for the ``harbor`` plugin name (fixture only)."""

    name = "harbor"

    def __init__(self, profile: EvalProfile | None = None, **_kw: Any) -> None:
        self.profile = profile

    def score(self, workroot: Path, profile: EvalProfile) -> dict[str, dict[str, float]]:
        root = Path(workroot)
        fixture = root / "harbor_scores.json"
        if fixture.is_file():
            raw = json.loads(fixture.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("harbor_scores.json must be an object of dataset->item scores")
            out: dict[str, dict[str, float]] = {}
            for ds_id, items in raw.items():
                if isinstance(items, dict):
                    out[str(ds_id)] = {str(k): float(v) for k, v in items.items()}
            if out:
                return out
        answers_path = root / "answers.json"
        answers: dict[str, str] = {}
        if answers_path.is_file():
            raw_a = json.loads(answers_path.read_text(encoding="utf-8"))
            if isinstance(raw_a, dict) and isinstance(raw_a.get("answers"), dict):
                answers = {str(k): str(v) for k, v in raw_a["answers"].items()}
            elif isinstance(raw_a, dict):
                answers = {str(k): str(v) for k, v in raw_a.items()}
        out2: dict[str, dict[str, float]] = {}
        datasets = list(profile.datasets or ())
        if not datasets and profile.items:
            out2["hillclimb"] = {
                it.id: score_exact(answers.get(it.id, ""), it.answer) for it in profile.items
            }
            return out2
        for ds in datasets:
            out2[ds.id] = {
                it.id: score_exact(answers.get(it.id, ""), it.answer) for it in ds.items
            }
        return out2


__all__ = ["HarborFixtureBackend"]
