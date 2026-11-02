"""RSIHub ``select`` operators: choose an eligible parent from the archive.

ABC signature in RSIHub's protocol is ``pick(archive, ctx) -> SelectResult``
with field ``parents``; the subprocess writes ``parents.json``. Here the result
is returned in-process, because the platform has no subprocess contract for a
loop operation at all (see PROTOCOL.md, gap F2-5).
"""
from __future__ import annotations

OBJECTIVE_IS_MINIMISED = True


def _eligible(archive, options):
    rows = [row for row in archive if row.get("gate_score") is not None]
    if options.get("require_valid_parent", True):
        rows = [row for row in rows if row.get("valid_parent", True)]
    return rows


def greedy(ctx):
    """``library/select/greedy.py``: the best eligible parent."""
    rows = _eligible(ctx["state"]["archive"], ctx["options"])
    if not rows:
        return {"parents": [ctx["state"]["archive"][0]["genid"]]}
    best = min(rows, key=lambda r: float(r["gate_score"]))
    return {"parents": [best["genid"]]}


def newest(ctx):
    """``library/select/newest.py``: the most recent eligible parent."""
    rows = _eligible(ctx["state"]["archive"], ctx["options"])
    if not rows:
        return {"parents": [ctx["state"]["archive"][0]["genid"]]}
    return {"parents": [rows[-1]["genid"]]}


def ahe_latest(ctx):
    """``library/select/ahe_latest.py``: the latest accepted node, else the best.

    AHE engineers the harness against evaluator feedback and so follows the
    accepted frontier rather than the global best; it falls back to the best
    when nothing has been accepted yet.
    """
    rows = _eligible(ctx["state"]["archive"], ctx["options"])
    accepted = [r for r in rows if r.get("verdict") == "keep"]
    if accepted:
        return {"parents": [accepted[-1]["genid"]]}
    return greedy(ctx)
