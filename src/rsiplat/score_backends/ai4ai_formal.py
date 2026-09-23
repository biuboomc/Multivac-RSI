"""AI4AI Formal thin shell: package evaluate.sh + ckpt layout; not OpenCompass.

Looks for ``evaluate.sh`` under workroot (or ``formal/evaluate.sh``). When
absent, scores ``answers.json`` locally — never pretends OpenCompass ran.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from rsiplat.eval_contract import EvalProfile, score_exact


class Ai4aiFormalBackend:
    """Thin shell for AI4AI Formal evaluate.sh / ckpt packaging."""

    name = "ai4ai_formal"

    def __init__(self, profile: EvalProfile | None = None, **_kw: Any) -> None:
        self.profile = profile

    def score(self, workroot: Path, profile: EvalProfile) -> dict[str, dict[str, float]]:
        root = Path(workroot)
        script = root / "evaluate.sh"
        if not script.is_file():
            script = root / "formal" / "evaluate.sh"
        if script.is_file():
            # Host-side only. Capture JSON on stdout; do not invent scores on failure.
            proc = subprocess.run(
                ["bash", str(script)],
                cwd=str(script.parent),
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"ai4ai_formal evaluate.sh failed (exit {proc.returncode}); "
                    "not fake-green"
                )
            raw = json.loads(proc.stdout or "{}")
            if isinstance(raw, dict):
                out: dict[str, dict[str, float]] = {}
                for ds_id, items in raw.items():
                    if isinstance(items, dict):
                        out[str(ds_id)] = {
                            str(k): float(v)
                            for k, v in items.items()
                            if isinstance(v, (int, float)) and not isinstance(v, bool)
                        }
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
        for ds in profile.datasets or ():
            out2[ds.id] = {
                it.id: score_exact(answers.get(it.id, ""), it.answer) for it in ds.items
            }
        if not out2 and profile.items:
            out2["hillclimb"] = {
                it.id: score_exact(answers.get(it.id, ""), it.answer) for it in profile.items
            }
        return out2


__all__ = ["Ai4aiFormalBackend"]
