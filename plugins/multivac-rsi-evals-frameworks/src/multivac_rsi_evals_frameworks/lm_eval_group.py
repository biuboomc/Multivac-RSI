"""EleutherAI lm-evaluation-harness, adapted once, as the ``lm-eval`` evaluation plugin group.

Every task the library's own registry knows is selectable from a run config::

    "evaluation": {"plugin": "lm-eval", "options": {"tasks": [...], "image": "...@sha256:...", ...}}
    "evaluation": {"plugin": "lm-eval:<task>", "options": {...}}

Scoring is the existing ``lm_eval_harness`` adapter
(``multivac_rsi_evals_frameworks.lm_eval_harness``): the official CLI with the frozen
candidate as ``pretrained``, its results JSON read back into a platform
receipt. ``lm_eval`` options are that adapter's native runtime fields
(``model``, ``model_args``, ``limit``, ``num_fewshot``, ``batch_size``, ...).

Which tasks exist is the library's answer. ``list_tasks`` asks it -- the
library's own ``TaskManager``, run by the image's interpreter -- and a run
config may pin that listing as ``task_index`` so an unknown task is refused
before any lease. Without one, the library refuses it inside the lease.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Mapping

from multivac_rsi_evals_frameworks.framework_group import FrameworkTaskGroup

#: Run by the image's interpreter; imports only the library, never multivac_rsi.
LIST_TASKS = (
    "import json\n"
    "from importlib import metadata\n"
    "from lm_eval.tasks import TaskManager\n"
    "try:\n    version = metadata.version('lm_eval')\n"
    "except metadata.PackageNotFoundError:\n    version = None\n"
    "print(json.dumps({'library': 'lm_eval', 'version': version,"
    " 'tasks': sorted(TaskManager().all_tasks)}))\n"
)

#: The runtime fields this group sets itself; ``lm_eval`` options may not.
_GROUP_FIELDS = {"fingerprint", "image", "python", "timeout_s", "env", "command", "version"}


def list_tasks(python: str, *, env: Mapping[str, str] | None = None, timeout_s: int = 600) -> dict:
    """The library's own task listing, from the interpreter that will run it."""
    environment = {**os.environ, **dict(env or {})}
    result = subprocess.run([python, "-c", LIST_TASKS], env=environment, capture_output=True, text=True,
                            timeout=timeout_s, check=False)
    if result.returncode != 0:
        raise RuntimeError("lm-eval task listing failed: " + (result.stderr or result.stdout)[-1000:])
    lines = [line for line in result.stdout.splitlines() if line.startswith("{")]
    if not lines:
        raise RuntimeError("lm-eval task listing printed no index")
    return json.loads(lines[-1])


class LmEvalTaskGroup(FrameworkTaskGroup):
    """Every lm-evaluation-harness task, scored on submitted weights."""

    adapter = "lm_eval_harness"
    group = "lm-eval"

    def __init__(self, *, tasks=None, image=None, metrics=None, python="/usr/bin/python3", lm_eval=None,
                 version=None, env=None, lease=None, ready_timeout_s=3600, execution="compute",
                 task_index=None, score_only=False, baseline_reference=None, candidate_kind="final_model",
                 timeout_s=7200, split=None, assets=None):
        native = dict(lm_eval or {})
        clash = sorted(set(native) & _GROUP_FIELDS)
        if clash:
            raise ValueError("lm-eval options set " + ", ".join(clash) + " at the group level, not under lm_eval")
        if version is not None and (not isinstance(version, str) or not version.strip()):
            raise ValueError("lm-eval version must be an explicit version string")
        self.version = version
        self._configure(tasks=tasks, image=image, metrics=metrics, python=python, env=env or {}, lease=lease,
                        ready_timeout_s=ready_timeout_s, execution=execution, task_index=task_index,
                        score_only=score_only, candidate_kind=candidate_kind, timeout_s=timeout_s,
                        split=split, native=native, baseline_reference=baseline_reference,
                        assets=assets)

    def capabilities(self):
        from multivac_rsi_evals_frameworks.lm_eval_harness import capabilities
        return capabilities()

    def runtime(self, *, fingerprint):
        runtime = {**json.loads(json.dumps(self.native)), "fingerprint": fingerprint, "image": self.image,
                   "python": self.python, "timeout_s": self.timeout_s}
        if self.env:
            runtime["env"] = dict(self.env)
        if self.version is not None:
            runtime["version"] = self.version
        return runtime

    def check_runtime(self, runtime):
        from multivac_rsi_evals_frameworks.lm_eval_harness import LmEvalHarnessAdapter
        LmEvalHarnessAdapter.from_target({"evaluator_runtime": dict(runtime)})


def main(argv=None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Print lm-evaluation-harness's own task index as JSON.")
    parser.add_argument("--list-tasks", action="store_true", required=True)
    parser.add_argument("--python", default=sys.executable, help="the interpreter that has lm_eval")
    args = parser.parse_args(argv)
    print(json.dumps(list_tasks(args.python), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
