"""Environment export formatting for rjob-style exec commands."""
from __future__ import annotations

import shlex


def rjob_style_exec_export(env: dict[str, str]) -> str:
    """Mirror ``RjobRlaunchBackend.exec`` export prefix (testable without SSH)."""
    return " ".join(
        f"{shlex.quote(str(k))}={shlex.quote(str(v))}" for k, v in env.items()
    )


__all__ = ["rjob_style_exec_export"]
