"""RSIBench-Data GPQA Diamond ScoreBackend — real HEVAL + local Harbor verifier.

Thin Host-side adapter. Scoring evidence is ``rsiplat.heval.HevalService``
(observe / exact-match) plus optional path-adapted Harbor ``tests/test.sh``.
This is **not** ``HarborFixtureBackend``: ``harbor_scores.json`` fixture files
are ignored and must never be treated as closing evidence.

Gold stays on the Host (EvalProfile items / Harbor solve.sh+test.sh). The
backend never writes gold into the agent workroot.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any, Mapping

from rsiplat.compute.lease import Requester
from rsiplat.eval_contract import EvalProfile

DATASET_REL_DEFAULT = "benchmarks/gpqa_diamond/datasets/seed23_random_100"


class RsibenchGpqaHevalBackendError(RuntimeError):
    """Policy / contract failure for the RSIBench GPQA HEVAL backend."""


class RsibenchGpqaHevalBackend:
    """ScoreBackend name ``rsibench_gpqa_heval`` — real HEVAL/Harbor Host path."""

    name = "rsibench_gpqa_heval"

    def __init__(
        self,
        profile: EvalProfile | None = None,
        *,
        run_dir: Path | None = None,
        **_kw: Any,
    ) -> None:
        self.profile = profile
        self.run_dir = Path(run_dir) if run_dir is not None else None
        self.last_meta: dict[str, Any] = {}

    def score(self, workroot: Path, profile: EvalProfile) -> dict[str, dict[str, float]]:
        root = Path(workroot)
        # Explicitly refuse fixture-string closing evidence.
        fixture = root / "harbor_scores.json"
        answers = _load_answers(root)
        if not answers:
            if fixture.is_file():
                raise RsibenchGpqaHevalBackendError(
                    "rsibench_gpqa_heval refuses harbor_scores.json fixture as "
                    "closing evidence; provide answers.json and score via HEVAL"
                )
            raise RsibenchGpqaHevalBackendError(
                "rsibench_gpqa_heval needs answers.json under workroot "
                "(real HEVAL path; not fixture scores)"
            )

        from rsiplat.heval import HevalService

        heval_run = self.run_dir or (root / ".rsi" / "heval_score")
        heval_run = Path(heval_run)
        attempt_dir = heval_run / f"backend-{uuid.uuid4().hex[:10]}"
        attempt_dir.mkdir(parents=True, exist_ok=True)

        svc = HevalService.open(profile, attempt_dir, requester=Requester.HOST)
        # AGENT open must still be denied (isolation check).
        agent_denied = False
        try:
            HevalService.open(profile, attempt_dir / "agent-denied", requester=Requester.AGENT)
        except Exception:
            agent_denied = True
        if not agent_denied:
            raise RsibenchGpqaHevalBackendError(
                "BUG: AGENT must be denied at HevalService.open"
            )

        obs = svc.run_observe("score-backend", answers=answers, requester=Requester.HOST)
        per_item = {str(k): float(v) for k, v in dict(obs.per_item).items()}

        out: dict[str, dict[str, float]] = {}
        datasets = list(profile.datasets or ())
        if datasets:
            for ds in datasets:
                out[ds.id] = {
                    it.id: float(per_item.get(it.id, 0.0)) for it in ds.items
                }
        else:
            out["hillclimb"] = per_item

        harbor_meta = _optional_harbor_verifier(profile, answers, attempt_dir)
        self.last_meta = {
            "backend": self.name,
            "path": "rsiplat.heval.HevalService.run_observe",
            "NOT": "HarborFixtureBackend / harbor_scores.json",
            "agent_open_denied": agent_denied,
            "attempt_dir": str(attempt_dir),
            "aggregate": float(obs.aggregate),
            "per_item": per_item,
            "harbor_local_verifier": harbor_meta,
        }
        (attempt_dir / "score_backend_meta.json").write_text(
            json.dumps(self.last_meta, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        # Never materialize gold beside answers.
        if (root / "gold.json").exists():
            raise RsibenchGpqaHevalBackendError("gold.json must not appear in workroot")
        return out


def _load_answers(root: Path) -> dict[str, str]:
    path = root / "answers.json"
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("answers"), dict):
        return {str(k): str(v) for k, v in raw["answers"].items()}
    if isinstance(raw, dict):
        return {
            str(k): str(v)
            for k, v in raw.items()
            if k not in {"gold", "answers"} and isinstance(v, (str, int, float))
        }
    return {}


def _rsibench_cfg(profile: EvalProfile) -> Mapping[str, Any]:
    raw = dict(profile.raw or {})
    cfg = raw.get("rsibench")
    return cfg if isinstance(cfg, dict) else {}


def _data_root(profile: EvalProfile) -> Path | None:
    cfg = _rsibench_cfg(profile)
    env_key = str(cfg.get("data_root_env") or "RSIBENCH_DATA")
    env_val = (os.environ.get(env_key) or "").strip()
    if env_val:
        p = Path(env_val)
        return p if p.is_dir() else None
    default = str(cfg.get("default_data_root") or "/workspace/RSIBench-Data")
    p = Path(default)
    return p if p.is_dir() else None


def _harbor_dataset_rel(profile: EvalProfile) -> str:
    cfg = _rsibench_cfg(profile)
    rel = cfg.get("harbor_dataset_rel")
    if isinstance(rel, str) and rel.strip():
        return rel.strip()
    raw = dict(profile.raw or {})
    hd = raw.get("harbor_dataset")
    if isinstance(hd, str) and hd.strip():
        return hd.strip()
    return DATASET_REL_DEFAULT


def parse_gold_from_task_dir(task_dir: Path) -> str:
    """Host-only: letter gold from Harbor solve.sh + test.sh (must agree)."""
    solve = (task_dir / "solution" / "solve.sh").read_text(encoding="utf-8")
    test_sh = (task_dir / "tests" / "test.sh").read_text(encoding="utf-8")
    m_solve = re.search(r'echo\s+"([ABCD])"\s*>\s*/app/answer\.txt', solve)
    m_test = re.search(r'expected="([ABCD])"', test_sh)
    if not m_solve or not m_test:
        raise RsibenchGpqaHevalBackendError(f"could not parse gold from {task_dir}")
    if m_solve.group(1) != m_test.group(1):
        raise RsibenchGpqaHevalBackendError(
            f"gold mismatch in {task_dir}: solve={m_solve.group(1)} test={m_test.group(1)}"
        )
    return m_solve.group(1)


def _optional_harbor_verifier(
    profile: EvalProfile,
    answers: Mapping[str, str],
    attempt_dir: Path,
) -> dict[str, Any] | None:
    """Path-adapted local Harbor test.sh contrast (Host filesystem; no E2B)."""
    data_root = _data_root(profile)
    if data_root is None:
        return {"skipped": True, "reason": "RSIBench-Data root not found"}
    rel = _harbor_dataset_rel(profile)
    base = data_root / rel
    if not base.is_dir():
        return {"skipped": True, "reason": f"missing harbor dataset {base}"}

    cfg = _rsibench_cfg(profile)
    ids = cfg.get("subset_ids")
    if not isinstance(ids, (list, tuple)) or not ids:
        ids = [it.id for it in profile.items]
    out: dict[str, Any] = {"data_root": str(data_root), "dataset_rel": rel, "tasks": {}}
    for tid in ids:
        tid_s = str(tid)
        task_dir = base / tid_s
        if not (task_dir / "tests" / "test.sh").is_file():
            out["tasks"][tid_s] = {"skipped": True, "reason": "missing test.sh"}
            continue
        letter = str(answers.get(tid_s) or "").strip().upper()[:1] or None
        gold = parse_gold_from_task_dir(task_dir)
        # Profile gold must match Harbor tree (Host contract).
        profile_gold = None
        for it in profile.items:
            if it.id == tid_s:
                profile_gold = it.answer
                break
        if profile_gold is not None and str(profile_gold).strip().upper()[:1] != gold:
            raise RsibenchGpqaHevalBackendError(
                f"profile gold for {tid_s} != Harbor tree gold {gold!r}"
            )
        test_sh = (task_dir / "tests" / "test.sh").read_text(encoding="utf-8")
        case = attempt_dir / "harbor_local_verifier" / tid_s
        if case.exists():
            shutil.rmtree(case)
        app = case / "app"
        logs = case / "logs" / "verifier"
        app.mkdir(parents=True)
        logs.mkdir(parents=True)
        if letter is not None:
            (app / "answer.txt").write_text(letter + "\n", encoding="utf-8")
        adapted = test_sh.replace("/app", str(app)).replace("/logs", str(case / "logs"))
        script = case / "test_adapted.sh"
        script.write_text(adapted, encoding="utf-8")
        script.chmod(0o755)
        proc = subprocess.run(
            ["bash", str(script)], capture_output=True, text=True, check=False
        )
        reward_path = logs / "reward.txt"
        reward = reward_path.read_text(encoding="utf-8").strip() if reward_path.exists() else ""
        out["tasks"][tid_s] = {
            "answer_letter": letter,
            "reward": reward,
            "exit_code": proc.returncode,
            "expected_reward_if_gold": "1" if letter == gold else "0",
            # Host-only field in meta under attempt_dir — not agent workroot.
            "_host_gold_letter": gold,
        }
    return out


__all__ = [
    "RsibenchGpqaHevalBackend",
    "RsibenchGpqaHevalBackendError",
    "parse_gold_from_task_dir",
]
