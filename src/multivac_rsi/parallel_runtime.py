"""Recursive concurrency primitives & 5 workspace safeguards (#8, Pure-Core).

Primitives:
1. GlobalConcurrencyPool: root-level recursive concurrency cap preventing multiplicative
   blowup when parallel Ops and newloops are nested arbitrarily.
2. BranchCancellationTree: hierarchical cancellation & orphan cleanup cascading across
   child/grandchild processes and in-flight remote jobs.
3. IsolatedBranchWorkspace: 5 workspace safeguards (physical directory isolation, zero-copy
   RO shared assets vs lightweight RW code copy / Archive checkout, no auto git-merge,
   relative {run_dir} template rendering + temp reclamation, per-branch TMPDIR isolation).
4. BranchBudgetSlice: shared-pool or equal-split budget allocation with branch_path attribution.
"""
from __future__ import annotations

import contextlib
import os
import re
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

_SAFE_SEGMENT = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_branch_id(branch_path: str) -> str:
    """Turn a hierarchical branch_path (e.g. 'L2/r3/b1') into a safe single directory segment."""
    cleaned = _SAFE_SEGMENT.sub("-", str(branch_path or "b0").strip()).strip("-.")
    if not cleaned or cleaned in {".", ".."}:
        cleaned = "branch"
    return cleaned[:80]


class BranchCancelledError(RuntimeError):
    """Raised when a branch is cancelled by an ancestor early-stop or shutdown."""


class GlobalConcurrencyPool:
    """Thread-safe root semaphore capping total concurrent branches across arbitrary nesting."""

    def __init__(self, max_concurrency: int = 8) -> None:
        if type(max_concurrency) is not int or max_concurrency < 1:
            raise ValueError("max_concurrency must be a positive integer")
        self.max_concurrency = max_concurrency
        self._cond = threading.Condition()
        self._in_use = 0
        self._peak_in_use = 0
        self._total_acquired = 0

    def acquire(
        self,
        *,
        cancel_event: threading.Event | None = None,
        timeout_s: float | None = None,
    ) -> bool:
        deadline = None if timeout_s is None else (time.monotonic() + max(0.0, float(timeout_s)))
        with self._cond:
            while self._in_use >= self.max_concurrency:
                if cancel_event is not None and cancel_event.is_set():
                    raise BranchCancelledError("branch cancelled while waiting for concurrency slot")
                wait = 0.05
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        return False
                    wait = min(wait, rem)
                self._cond.wait(timeout=wait)
            if cancel_event is not None and cancel_event.is_set():
                raise BranchCancelledError("branch cancelled before acquiring concurrency slot")
            self._in_use += 1
            self._total_acquired += 1
            if self._in_use > self._peak_in_use:
                self._peak_in_use = self._in_use
            return True

    def release(self) -> None:
        with self._cond:
            self._in_use = max(0, self._in_use - 1)
            self._cond.notify_all()

    @contextlib.contextmanager
    def slot(
        self,
        *,
        cancel_event: threading.Event | None = None,
        timeout_s: float | None = None,
    ) -> Iterator[None]:
        ok = self.acquire(cancel_event=cancel_event, timeout_s=timeout_s)
        if not ok:
            raise TimeoutError("timed out waiting for global concurrency slot")
        try:
            yield
        finally:
            self.release()

    def stats(self) -> dict[str, int]:
        with self._cond:
            return {
                "max_concurrency": self.max_concurrency,
                "in_use": self._in_use,
                "peak_in_use": self._peak_in_use,
                "total_acquired": self._total_acquired,
            }


class BranchCancellationTree:
    """Hierarchical cancel token + cleanup callback tree for orphan-free cascade shutdown."""

    def __init__(self, *, parent: "BranchCancellationTree | None" = None, label: str = "root") -> None:
        self.label = label
        self.event = threading.Event()
        self.reason: str | None = None
        self._lock = threading.Lock()
        self._children: list[BranchCancellationTree] = []
        self._cleanups: list[Callable[[], None]] = []
        if parent is not None:
            parent._attach_child(self)

    def _attach_child(self, child: "BranchCancellationTree") -> None:
        already_cancelled = False
        reason = None
        with self._lock:
            self._children.append(child)
            already_cancelled = self.event.is_set()
            reason = self.reason
        if already_cancelled:
            child.cancel(reason or "parent already cancelled")

    def spawn_child(self, label: str) -> "BranchCancellationTree":
        return BranchCancellationTree(parent=self, label=label)

    def register_cleanup(self, fn: Callable[[], None]) -> None:
        already = False
        with self._lock:
            if self.event.is_set():
                already = True
            else:
                self._cleanups.append(fn)
        if already:
            try:
                fn()
            except Exception:
                pass

    @property
    def cancelled(self) -> bool:
        return self.event.is_set()

    def cancel(self, reason: str = "cancelled") -> None:
        with self._lock:
            if self.event.is_set():
                return
            self.reason = reason
            self.event.set()
            children = list(self._children)
            cleanups = list(reversed(self._cleanups))
            self._cleanups.clear()
        for child in children:
            child.cancel(reason)
        for fn in cleanups:
            try:
                fn()
            except Exception:
                pass


@dataclass(frozen=True)
class BranchBudgetSlice:
    """Budget policy for one concurrent branch, attributed to branch_path."""

    branch_path: str
    mode: str = "shared"  # "shared" or "split"
    max_tokens: int | None = None
    max_wall_s: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch_path": self.branch_path,
            "mode": self.mode,
            "max_tokens": self.max_tokens,
            "max_wall_s": self.max_wall_s,
        }


def partition_branch_budgets(
    branch_paths: Sequence[str],
    *,
    mode: str = "shared",
    parent_max_tokens: int | None = None,
    parent_max_wall_s: float | None = None,
) -> dict[str, BranchBudgetSlice]:
    if mode not in {"shared", "split"}:
        raise ValueError("budget mode must be 'shared' or 'split'")
    n = max(1, len(branch_paths))
    out: dict[str, BranchBudgetSlice] = {}
    for bp in branch_paths:
        if mode == "split":
            tok = (max(1, int(parent_max_tokens) // n) if parent_max_tokens is not None else None)
            wall = (float(parent_max_wall_s) / n if parent_max_wall_s is not None else None)
        else:
            tok = parent_max_tokens
            wall = parent_max_wall_s
        out[bp] = BranchBudgetSlice(branch_path=bp, mode=mode, max_tokens=tok, max_wall_s=wall)
    return out


@dataclass
class IsolatedBranchWorkspace:
    """Isolated branch directory implementing the 5 concurrent workspace safeguards."""

    branch_path: str
    run_dir: Path
    workspace: Path
    scratch: Path
    transfer_temp: Path
    tmpdir: Path
    control: Path
    reclaimed: bool = False
    seeded_from: str | None = None

    @classmethod
    def create(
        cls,
        parent_run_dir: Path,
        branch_path: str,
        *,
        seed_source_dir: Path | None = None,
        seed_attempt_id: str | None = None,
        eval_broker: Any = None,
        ro_shared_assets: Mapping[str, Path] | None = None,
        unique_suffix: str = "",
    ) -> "IsolatedBranchWorkspace":
        """Provision an isolated <parent_run_dir>/children/<branch_id>/run tree.

        1. Hard physical directory isolation (never shares parent mutable workspace/scratch).
        2. Zero-copy read-only links for large assets; lightweight code copy or Archive checkout.
        3. Never writes back or auto-merges into parent workspace.
        4. Uses relative {run_dir} template rendering for mounts; reclaimable on completion.
        5. Dedicated per-branch TMPDIR under scratch/tmp.
        """
        parent_root = Path(parent_run_dir).resolve()
        seg = sanitize_branch_id(branch_path) + (f"-{unique_suffix}" if unique_suffix else "")
        branch_run = parent_root / "children" / seg / "run"
        ws = branch_run / "workspace"
        scratch = branch_run / "scratch"
        transfer = branch_run / "transfer_temp"
        tmpdir = scratch / "tmp"
        control = branch_run / "control"
        for d in (ws, scratch, transfer, tmpdir, control):
            d.mkdir(parents=True, exist_ok=True)

        seeded_from: str | None = None
        if seed_attempt_id and eval_broker is not None:
            from multivac_rsi.candidate_archive import safe_checkout_frozen_candidate
            rec = next((r for r in getattr(eval_broker, "_history", ()) if r.attempt_id == seed_attempt_id), None)
            if rec is None:
                raise ValueError(f"seed_attempt_id not found in Candidate Archive: {seed_attempt_id!r}")
            safe_checkout_frozen_candidate(
                attempt_id=seed_attempt_id,
                dest_rel="candidate",
                workspace_root=ws,
                frozen_root=eval_broker._run_root() / "frozen_candidates",
                record=rec,
                artifact_adapter=getattr(eval_broker, "artifact_adapter", None),
                overwrite=True,
            )
            seeded_from = f"attempt:{seed_attempt_id}"
        elif seed_source_dir is not None:
            src = Path(seed_source_dir).resolve()
            if src.is_dir():
                for child in sorted(src.iterdir()):
                    if child.is_symlink():
                        continue
                    dst = ws / child.name
                    if child.is_dir():
                        shutil.copytree(child, dst, symlinks=False, dirs_exist_ok=True)
                    elif child.is_file():
                        shutil.copy2(child, dst)
                seeded_from = f"dir:{src.name}"

        # Zero-copy read-only shared assets (datasets / base checkpoints)
        if ro_shared_assets:
            ro_root = branch_run / "shared_ro"
            ro_root.mkdir(parents=True, exist_ok=True)
            for name, target_path in ro_shared_assets.items():
                safe_name = sanitize_branch_id(name)
                link_path = ro_root / safe_name
                if not link_path.exists() and not link_path.is_symlink():
                    os.symlink(Path(target_path).resolve(), link_path)

        return cls(
            branch_path=branch_path,
            run_dir=branch_run,
            workspace=ws,
            scratch=scratch,
            transfer_temp=transfer,
            tmpdir=tmpdir,
            control=control,
            seeded_from=seeded_from,
        )

    def render_mount_options(self, template_options: Mapping[str, Any]) -> dict[str, Any]:
        """Resolve {run_dir} mount templates strictly to THIS branch's run_dir (never parent literal paths)."""
        out: dict[str, Any] = {}
        rd = str(self.run_dir)
        for k, v in template_options.items():
            out[k] = v.replace("{run_dir}", rd) if isinstance(v, str) else v
        return out

    def isolated_env(self, base_env: Mapping[str, str] | None = None) -> dict[str, str]:
        env = dict(base_env or {})
        env["TMPDIR"] = str(self.tmpdir)
        env["RSI_BRANCH_PATH"] = self.branch_path
        env["RSI_WORKDIR"] = str(self.workspace)
        return env

    def reclaim(self) -> None:
        """Reclaim mutable temp dirs (workspace, scratch, transfer_temp) while preserving control/evidence."""
        for d in (self.workspace, self.scratch, self.transfer_temp):
            if d.exists() and not d.is_symlink():
                shutil.rmtree(d, ignore_errors=True)
        self.reclaimed = True


__all__ = [
    "BranchBudgetSlice",
    "BranchCancellationTree",
    "BranchCancelledError",
    "GlobalConcurrencyPool",
    "IsolatedBranchWorkspace",
    "partition_branch_budgets",
    "sanitize_branch_id",
]
