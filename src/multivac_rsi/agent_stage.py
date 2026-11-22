"""Copy multivac_rsi into an agent workspace without eval items.

The agent may import the package to reach the gate CLI. Questions, answers,
and gold stay on the Host. Eval facts reach the agent only through
``eval.task_view`` and ``eval.last_result``.
"""

from __future__ import annotations

import shutil
from pathlib import Path

_SKIP_DIRS = frozenset({"eval_profiles", "__pycache__", ".git"})


def _ignore(dirpath: str, names: list[str]) -> set[str]:
    del dirpath
    return {name for name in names if name in _SKIP_DIRS or name.endswith(".pyc")}


def stage_multivac_rsi_for_agent(src: Path, dest_pkg: Path) -> Path:
    """Copy ``src`` to ``dest_pkg``, omitting ``eval_profiles``."""
    src = Path(src)
    dest_pkg = Path(dest_pkg)
    if dest_pkg.exists():
        shutil.rmtree(dest_pkg)
    dest_pkg.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dest_pkg, ignore=_ignore)
    return dest_pkg
