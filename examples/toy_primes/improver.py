"""A scripted improver that exercises the whole agent-visible surface.

It stands in for an LLM-driven agent: instead of asking a model for the next
patch it walks through ``VERSIONS`` (progressively better prime-counting
implementations). Everything else - task generation via ``env``, verifier
registration, parent choice, archive submission, budget checks, an
interactive worker session - is exactly what a real improver would do.
"""

from __future__ import annotations

from pathlib import Path

from multivac_rsi import AgentContext, Candidate, LeaseSpec, Role
from multivac_rsi.archive import score_children
from multivac_rsi.candidate import CandidateKind
from multivac_rsi.compute.lease import LeaseRejected
import random

HERE = Path(__file__).parent

VERSIONS = [
    # v1: off-by-one naive
    "def solve(n):\n    return sum(1 for k in range(2, n) if all(k % d for d in range(2, k)))\n",
    # v2: correct but slow
    "def solve(n):\n    return sum(1 for k in range(2, n + 1) if all(k % d for d in range(2, int(k ** 0.5) + 1)))\n",
    # v3: sieve
    ("import math\n"
     "def solve(n):\n"
     "    if n < 2: return 0\n"
     "    s = bytearray([1]) * (n + 1); s[0] = s[1] = 0\n"
     "    for i in range(2, math.isqrt(n) + 1):\n"
     "        if s[i]: s[i*i::i] = bytearray(len(s[i*i::i]))\n"
     "    return sum(s)\n"),
]

TASK_GEN = """
import argparse, json, random
ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
rng = random.Random(a.seed)
json.dump([rng.randint(1, 300) for _ in range(12)], open(a.out, "w"))
"""


class ScriptedImprover:
    def __init__(self, try_worker: bool = True):
        self._verifier = None
        self._try_worker = try_worker
        self._rng = random.Random(0)

    def _ensure_verifier(self, ctx: AgentContext, step: int):
        if self._verifier is not None:
            return
        # (A item) the agent generates its own task items, in a sandbox, and defines success.
        gen = ctx.env.exec(TASK_GEN, args=["--seed", str(step)], timeout_s=60)
        assert gen.ok and gen.outputs is not None, gen.exec.stderr
        items = gen.outputs
        # verifier.py lives outside the agent workspace, so it goes in as text rather than add_path
        code = ctx.artifacts.add_text((HERE / "verifier.py").read_text(encoding="utf-8"), "verifier.py")
        self._verifier = ctx.verify.register(code, items=items, timeout_s=120)
        ctx.log("verifier registered", fingerprint=self._verifier.fingerprint, n_items=12)

    def _maybe_use_worker(self, ctx: AgentContext):
        """Demonstrate the mediated interactive session (only if the Task Spec allows it)."""
        if not self._try_worker or Role.WORKER not in ctx.task.requestable_roles:
            return
        try:
            lid = ctx.compute.request(LeaseSpec(role=Role.WORKER, image=ctx.task.default_image, timeout_s=120,
                                                gpu=ctx.task.gpu_max.get(Role.WORKER, 0)))
        except LeaseRejected as e:
            ctx.log("worker refused", reason=e.reason)
            return
        ctx.compute.wait(lid)
        with ctx.compute.session(lid) as sh:
            r = sh.run(["python", "-c", "import sys; print(sys.version.split()[0])"])
            ctx.log("worker python", version=r.stdout.strip())
            try:
                sh.run("ssh some-gpu-node")  # will be denied and ledgered
            except PermissionError as e:
                ctx.log("worker command denied", err=str(e)[:80])
        ctx.compute.release(lid)
        self._try_worker = False

    def step(self, ctx: AgentContext, i: int) -> bool:
        if i >= len(VERSIONS):
            return False
        if ctx.budget.remaining().exhausted:
            return False
        self._ensure_verifier(ctx, i)
        if i == 0:
            self._maybe_use_worker(ctx)

        snap = ctx.archive.snapshot()
        parent = score_children(snap, self._rng) or snap.best()
        fb = ctx.feedback.last()
        ctx.log("step", i=i, parent=parent.id if parent else None, parent_inner=parent.inner_score if parent else None,
                last_feedback_improved=None if fb is None else fb.improved)

        src = VERSIONS[i]
        art = ctx.artifacts.add_text(src, "solve.py")
        cand = Candidate.new(CandidateKind.CODE, [art], parent_ids=(parent.id,) if parent else (),
                             description=f"version {i + 1}")
        res = ctx.verify.run(self._verifier, cand)
        if not res.ok:
            ctx.log("verify failed", err=res.error, stderr=res.exec.stderr[-300:])
            return True
        ctx.archive.submit(cand, res.aggregate, res.per_item, meta={"version": i + 1, "verifier": self._verifier.id})
        return True
