"""Generic Host-only ScoreBackend over ``CommandEvaluationAdapter``."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from rsiplat.eval_contract import EvalProfile
from rsiplat.evaluation_runtime import CommandEvaluationAdapter


class CommandScoreBackend:
    """Bind a unified profile's ``evaluator_runtime`` to EvalBroker.

    The command remains Host-owned.  A submitted final model/weights path is
    passed to the runtime only through ``score_final_model``; no answer-file
    fallback is introduced.
    """

    name = "command"

    def __init__(self, profile: EvalProfile | None = None, run_dir: Path | None = None, **_kw: Any) -> None:
        self.profile = profile
        self.run_dir = Path(run_dir) if run_dir is not None else None
        self.last_meta: dict[str, object] = {}

    def _adapter(self, profile: EvalProfile) -> CommandEvaluationAdapter:
        raw = dict(profile.raw or {})
        runtime = raw.get("evaluator_runtime")
        target = {
            "adapter": str(raw.get("score_backend") or self.name),
            "evaluator_runtime": runtime,
        }
        return CommandEvaluationAdapter.from_target(target)

    @staticmethod
    def _result(metrics: Mapping[str, float], profile: EvalProfile) -> dict[str, dict[str, float]]:
        values = {str(k): float(v) for k, v in metrics.items()}
        datasets = list(profile.datasets or ())
        if datasets:
            chosen = next((d for d in datasets if d.role == "hillclimb"), datasets[0])
            return {chosen.id: values}
        return {"_default": values}

    def _score_candidate(self, candidate: object, profile: EvalProfile, run_dir: Path) -> dict[str, dict[str, float]]:
        adapter = self._adapter(profile)
        receipt = adapter.score(candidate, dict(profile.raw or {}), run_dir=run_dir)
        self.last_meta = {
            "adapter": receipt.adapter,
            "evaluator_fingerprint": receipt.evaluator_fingerprint,
            "model_fingerprint": receipt.model_fingerprint,
            "receipt": receipt.artifact,
            "metrics": dict(receipt.metrics),
        }
        return self._result(receipt.metrics, profile)

    def score(self, workroot: Path, profile: EvalProfile) -> dict[str, dict[str, float]]:
        return self._score_candidate(Path(workroot), profile, Path(workroot) / ".rsi" / "command-eval")

    def score_final_model(self, final_model: Path, profile: EvalProfile) -> dict[str, dict[str, float]]:
        run_dir = (self.run_dir / "command-eval" if self.run_dir is not None
                   else Path(final_model).parent / ".command-eval")
        return self._score_candidate(Path(final_model), profile, run_dir)


__all__ = ["CommandScoreBackend"]
