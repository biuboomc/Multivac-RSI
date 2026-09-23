"""lm_eval plugin slot — fixture/smoke path (no real lm-eval harness required)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rsiplat.eval_contract import EvalProfile, score_exact


class LmEvalFixtureBackend:
    """Smoke ScoreBackend for the ``lm_eval`` plugin name (fixture only)."""

    name = "lm_eval"

    def __init__(self, profile: EvalProfile | None = None, **_kw: Any) -> None:
        self.profile = profile

    def score(self, workroot: Path, profile: EvalProfile) -> dict[str, dict[str, float]]:
        root = Path(workroot)
        fixture = root / "lm_eval_results.json"
        if fixture.is_file():
            raw = json.loads(fixture.read_text(encoding="utf-8"))
            # Accept {"results": {task: {metric: v}}} or flat dataset->item map.
            if isinstance(raw, dict) and isinstance(raw.get("results"), dict):
                out: dict[str, dict[str, float]] = {}
                for task, metrics in raw["results"].items():
                    if isinstance(metrics, dict):
                        # project one scalar per task under item "agg"
                        vals = [
                            float(v)
                            for v in metrics.values()
                            if isinstance(v, (int, float)) and not isinstance(v, bool)
                        ]
                        if vals:
                            out[str(task)] = {"agg": sum(vals) / len(vals)}
                if out:
                    return out
            if isinstance(raw, dict):
                out2: dict[str, dict[str, float]] = {}
                for ds_id, items in raw.items():
                    if ds_id == "results":
                        continue
                    if isinstance(items, dict):
                        out2[str(ds_id)] = {
                            str(k): float(v)
                            for k, v in items.items()
                            if isinstance(v, (int, float)) and not isinstance(v, bool)
                        }
                if out2:
                    return out2
        answers_path = root / "answers.json"
        answers: dict[str, str] = {}
        if answers_path.is_file():
            raw_a = json.loads(answers_path.read_text(encoding="utf-8"))
            if isinstance(raw_a, dict) and isinstance(raw_a.get("answers"), dict):
                answers = {str(k): str(v) for k, v in raw_a["answers"].items()}
            elif isinstance(raw_a, dict):
                answers = {str(k): str(v) for k, v in raw_a.items()}
        out3: dict[str, dict[str, float]] = {}
        for ds in profile.datasets or ():
            out3[ds.id] = {
                it.id: score_exact(answers.get(it.id, ""), it.answer) for it in ds.items
            }
        if not out3 and profile.items:
            out3["hillclimb"] = {
                it.id: score_exact(answers.get(it.id, ""), it.answer) for it in profile.items
            }
        return out3


__all__ = ["LmEvalFixtureBackend"]
