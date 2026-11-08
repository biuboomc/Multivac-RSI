"""RSIHub's ``guardrail`` phase: ``validate`` and ``novelty``, on the
uncommitted mutation diff, before anything is evaluated.

Two things to note against the platform's model.

* The *framework-owned* part of this phase -- "check the actual tree diff
  against the mutable surface" -- is not one of the nine stages and has no
  position: ``stage_position('guardrail')`` raises, and no ``Performer`` value
  names the platform (gap F2-2, F2-3). The tree-diff check is done here, by the
  harness, with ``surface_violations`` computed on paths, because
  ``improvement_object.undeclared_changes`` compares declared parts and
  therefore cannot see a file written where no part was declared (gap F1-2).
* ``novelty`` is mapped correctly by the platform (change->experiment).
  ``validate`` is mapped to the experiment fill although it is in the same
  phase and runs at the same moment (gap F2-1).
"""
from __future__ import annotations

import difflib
import fnmatch

#: RSIHub's implicit excludes, which no recipe may re-include.
IMPLICIT_EXCLUDES = ("evaluator/**", "archive.jsonl", ".evolve/**", "evolve")


def surface_violations(paths, include, exclude):
    """RSIHub ``src/evolve/surface.py:check_paths``, on the platform's side."""
    includes = list(include or ["target/**"])
    excludes = [*(exclude or []), *IMPLICIT_EXCLUDES]
    bad = []
    for path in paths:
        if any(_matches(path, p) for p in excludes):
            bad.append(path)
        elif not any(_matches(path, p) for p in includes):
            bad.append(path)
    return bad


def _matches(path, pattern):
    if fnmatch.fnmatch(path, pattern):
        return True
    if pattern.endswith("/**"):
        return path == pattern[:-3].rstrip("/")
    return False


def minibatch_improvement(ctx):
    """``library/validate/minibatch_improvement.py``.

    A method-specific pre-evaluation check: score the candidate on the train
    split at the probe level and reject it if it is worse than the parent by
    more than a tolerance. This is the operator that most needs the probe
    level: it is an extra evaluation per generation that must not count as an
    attempt.

    It used to ask for a *minibatch* -- the first ``minibatch`` instances of
    the split. The platform does not serve part of a split and never did: an
    invocation level names a split (``eval_levels.Openness``), and the frozen
    solver-checker protocol verifies that a split's instances are exactly the
    frozen set. The old harness answered a subset by running the checker
    itself, which is the bypass that is gone. So the request is now the whole
    declared probe split, the ``minibatch`` option is still read and reported
    as the size that was asked for, and the comparison is like for like
    because the parent's ``probe_score`` is a whole-split number too.
    """
    state, options = ctx["state"], ctx["options"]
    level = ctx["levels"][options.get("level", "probe")]
    candidate = ctx["inputs"]["candidate"]
    parent = state["rows"][candidate["parent"]]
    train = ctx["splits"]["train"]
    names = ctx["bench"].split_names(train)
    asked = max(1, min(len(names), int(options.get("minibatch", 3))))
    result = ctx["bench"].evaluate(state["staged"]["solver_dir"], train,
                                   level=level.name, billed=level.billed)
    reference = parent.get("probe_score")
    tolerance = float(options.get("tolerance", 0.25))
    accept = reference is None or result.mean_lut_ratio <= float(reference) + tolerance
    return {"validation": {"accept": bool(accept),
                           "minibatch_mean_lut_ratio": result.mean_lut_ratio,
                           "parent_probe_score": reference,
                           "instances": names, "minibatch_requested": asked,
                           "level": level.name,
                           "served": "the platform evaluates a declared split in full",
                           "reason": ("probe split %.4f vs parent %s, tolerance %.2f"
                                      % (result.mean_lut_ratio, reference, tolerance))}}


def diff_similarity(ctx):
    """``library/novelty/diff_similarity.py``: drop a near-duplicate before eval."""
    candidate = ctx["inputs"]["candidate"]
    threshold = float(ctx["options"].get("threshold", 0.97))
    new = "\n".join(candidate["pipeline"])
    best = 0.0
    twin = ""
    for row in ctx["state"]["archive"]:
        old = "\n".join(row["pipeline"])
        ratio = difflib.SequenceMatcher(None, old, new).ratio()
        if ratio > best:
            best, twin = ratio, row["genid"]
    return {"novelty": {"novelty": round(1.0 - best, 4),
                        "accept": bool(best < threshold),
                        "nearest": twin,
                        "reason": "similarity %.4f to %s, threshold %.2f"
                                  % (best, twin, threshold)}}


def accept_all(ctx):
    """``library/novelty/accept_all.py``."""
    return {"novelty": {"novelty": 1.0, "accept": True, "nearest": "",
                        "reason": "accept_all"}}
