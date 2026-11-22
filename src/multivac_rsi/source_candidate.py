"""Generic immutable source-candidate boundary for solver/code RSI tasks.

This module intentionally knows only source-file policy: entrypoint name,
syntax, size, imports and required symbols. Task evaluators decide the meaning
of the source and remain Host-only.
"""

from __future__ import annotations

import ast
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from multivac_rsi.artifacts import ArtifactStore


@dataclass(frozen=True)
class SourceCandidatePolicy:
    entrypoint: str = "solver.py"
    max_bytes: int = 1 << 20
    required_symbols: tuple[str, ...] = ()
    forbidden_imports: tuple[str, ...] = ()


@dataclass(frozen=True)
class SourceCandidateReceipt:
    entrypoint: str
    sha256: str
    size_bytes: int
    artifact: Mapping[str, object]
    metadata: Mapping[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "entrypoint": self.entrypoint,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "artifact": dict(self.artifact),
            "metadata": dict(self.metadata),
        }


class SourceCandidateAdapter:
    kind = "source"

    def __init__(self, policy: SourceCandidatePolicy | None = None):
        self.policy = policy or SourceCandidatePolicy()

    def validate(self, candidate: str | Path) -> str:
        path = Path(candidate)
        if not path.is_file():
            raise ValueError(f"source candidate is not a file: {path}")
        if path.name != self.policy.entrypoint:
            raise ValueError(
                f"source candidate must be named {self.policy.entrypoint!r}, got {path.name!r}"
            )
        data = path.read_bytes()
        if len(data) > self.policy.max_bytes:
            raise ValueError(f"source candidate exceeds max_bytes={self.policy.max_bytes}")
        try:
            text = data.decode("utf-8")
            tree = ast.parse(text, filename=str(path))
        except (UnicodeDecodeError, SyntaxError) as exc:
            raise ValueError("source candidate must be valid UTF-8 Python") from exc
        forbidden = {str(item).split(".", 1)[0] for item in self.policy.forbidden_imports}
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".", 1)[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".", 1)[0])
        blocked = sorted(imported & forbidden)
        if blocked:
            raise ValueError("forbidden import: " + ", ".join(blocked))
        defined = {
            node.name for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        missing = [name for name in self.policy.required_symbols if name not in defined]
        if missing:
            raise ValueError("required symbol missing: " + ", ".join(missing))
        return hashlib.sha256(data).hexdigest()

    def fingerprint(self, candidate: str | Path) -> str:
        return self.validate(candidate)

    def freeze_source(self, candidate: str | Path, *, store_root: str | Path,
                      metadata: Mapping[str, object] | None = None) -> dict[str, object]:
        path = Path(candidate)
        digest = self.validate(path)
        ref = ArtifactStore(store_root).add_path(path, name=self.policy.entrypoint)
        return SourceCandidateReceipt(
            entrypoint=self.policy.entrypoint,
            sha256=digest,
            size_bytes=ref.size_bytes,
            artifact=dict(ref.__dict__),
            metadata=dict(metadata or {}),
        ).to_dict()


__all__ = ["SourceCandidateAdapter", "SourceCandidatePolicy", "SourceCandidateReceipt"]
