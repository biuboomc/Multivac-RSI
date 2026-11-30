"""The ``lm-eval`` evaluation plugin group (docs/EVALUATION_PLUGIN_GROUPS.md).

Every task EleutherAI's ``lm-evaluation-harness`` knows is one member of this
group: ``evaluation.plugin = "lm-eval"`` with ``options.tasks = ["<task>"]``,
or the shorthand ``evaluation.plugin = "lm-eval:<task>"``. The platform never
lists task names in code; the framework's own ``TaskManager`` supplies the
index and ``lm-eval`` accepts or refuses the tasks inside the lease.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Mapping

from multivac_rsi_evals_frameworks.framework_group import FrameworkGroupSpec, FrameworkTaskGroup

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
    """Every lm-evaluation-harness task, scored on submitted weights or endpoint."""

    spec = FrameworkGroupSpec(
        group="lm-eval",
        adapter="lm_eval_harness",
        default_modality="llm",
        allowed_modalities=frozenset({"llm"}),
        default_candidate_kind="final_model",
        allowed_candidate_kinds=frozenset({"final_model", "weights", "endpoint"}),
        default_execution="compute",
        allow_local_execution=False,
        local_candidate_kinds=frozenset({"endpoint"}),
        native_key="lm_eval",
        single_member=False,
        member_binding="suite",
        include_image=True,
        include_python=True,
    )

    def _default_execution(self, *, candidate_kind: str, native: Mapping[str, object]) -> str:
        if candidate_kind == "endpoint" and native.get("api_key_env") is not None:
            return "local"
        return "compute"

    def _prepare_native(self, *, candidate_kind: str, execution: str, native: dict[str, object],
                        lease: dict[str, object]) -> None:
        if candidate_kind == "endpoint":
            native.setdefault("model", "local-completions")
            if int(lease.get("gpu") or 0) > 0:
                raise ValueError("lm-eval endpoint evaluation does not take a GPU lease (set lease.gpu=0)")

    def capabilities(self):
        from multivac_rsi_evals_frameworks.lm_eval_harness import capabilities
        return capabilities()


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
