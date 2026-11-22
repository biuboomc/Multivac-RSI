"""RSIHub ``mutate``: propose edits inside the declared mutable surface.

RSIHub's shipped mutate operators drive an editing agent (``runner: local`` or
``runner: harbor``). These two are ``runner: local`` with a programmatic
proposer rather than a model, because what is under acceptance here is the
platform's registration surface, not an LLM's edit quality: the control
structure -- which position proposes, what it may touch, what it hands on -- is
the faithful part.

``operator_policy`` is the one that matters for the four features: it mutates
the *loop's own operator configuration*, which is RSIHub's ``hyperagents``
recipe co-evolving "the target and selected evolution policy". Its improvement
object is of kind ``operator``, and the loop that contains it is of kind
``loop``.
"""
from __future__ import annotations

import random

from . import abc_recipe as rep


def _rng(ctx):
    seed = int(ctx["options"].get("seed", 0)) * 1000003 + int(ctx["round"]) * 7919
    return random.Random(seed + int(ctx["options"].get("salt", 0)))


def abc_pipeline(ctx):
    """``library/mutate/<local>.py``: one neighbourhood move on the ABC pipeline.

    The move set is the mutable surface this operator claims, and it is narrowed
    by whatever ``object.mutable_parts`` resolved to: a part the declaration does
    not mark mutable is not written.
    """
    rng = _rng(ctx)
    state, options = ctx["state"], ctx["options"]
    parent = state["rows"][state["parents"][0]]
    pipeline = list(parent["pipeline"])
    observation = ctx["inputs"].get("observation") or {}
    moves = []
    # Evidence-conditioned bias, which is the whole reason analyze precedes
    # mutate: a slow rollout makes lengthening the pipeline a bad move.
    weights = dict(options.get("move_weights") or
                   {"insert_synth": 3, "insert_polish": 2, "replace": 3,
                    "delete": 2, "swap_map": 2, "extend_dch_if": 2})
    if observation.get("any_slow"):
        weights["insert_synth"] = max(1, weights.get("insert_synth", 3) // 3)
        weights["insert_polish"] = max(1, weights.get("insert_polish", 2) // 2)
        weights["delete"] = weights.get("delete", 2) + 2
    if observation.get("infeasible"):
        weights["delete"] = weights.get("delete", 2) + 3
    pool = [name for name, weight in weights.items() for _ in range(int(weight))]
    move = rng.choice(pool) if pool else "replace"
    moves.append(move)
    if move == "insert_synth" and len(pipeline) < 20:
        at = rng.randrange(0, max(1, _last_map(pipeline)))
        pipeline.insert(at, rng.choice(rep.SYNTH))
    elif move == "insert_polish":
        pipeline.append(rng.choice(rep.POLISH))
    elif move == "replace" and pipeline:
        at = rng.randrange(len(pipeline))
        current = pipeline[at]
        family = (rep.MAP if current.startswith("if ")
                  else rep.POLISH if current.startswith(("mfs", "lutpack"))
                  else rep.SYNTH)
        pipeline[at] = rng.choice([c for c in family if c != current] or list(family))
    elif move == "delete" and len(pipeline) > 2:
        candidates = [i for i, c in enumerate(pipeline) if not c.startswith("if ")]
        if candidates:
            pipeline.pop(rng.choice(candidates))
    elif move == "swap_map":
        pipeline = [rng.choice(rep.MAP) if c.startswith("if ") else c for c in pipeline]
    elif move == "extend_dch_if" and len(pipeline) < 18:
        pipeline.extend(["strash", rng.choice(("dch -f", "dch -fm")),
                         rng.choice(rep.MAP)])
    pipeline = rep.normalise(pipeline)
    if tuple(pipeline) == tuple(parent["pipeline"]):
        pipeline = rep.normalise(list(pipeline) + [rng.choice(rep.POLISH)])
        moves.append("forced_polish")
    return {"candidate": {"pipeline": list(pipeline), "parent": parent["genid"],
                          "moves": moves,
                          "rationale": "move=%s from %s; evidence: %s"
                                       % ("+".join(moves), parent["genid"],
                                          (observation.get("feedback") or "none")[:400])}}


def operator_policy(ctx):
    """hyperagents: also mutate the loop's own operator configuration.

    The improvement object here is of kind ``operator`` -- the selection and
    mutation policy, not the solver. ``multivac_rsi.improvement_object`` has the kind;
    what it has no kind for is the *decision* this policy produces (gap F1-1).
    """
    rng = _rng(ctx)
    policy = dict(ctx["state"]["policy"])
    knobs = list(ctx["options"].get("knobs") or ["select", "move_weights"])
    changed = []
    knob = rng.choice(knobs)
    if knob == "select":
        choices = [c for c in ctx["options"].get("select_choices",
                                                 ["greedy", "newest", "ahe_latest"])
                   if c != policy.get("select")]
        if choices:
            policy["select"] = rng.choice(choices)
            changed.append("select=" + policy["select"])
    elif knob == "move_weights":
        weights = dict(policy.get("move_weights") or {})
        if weights:
            key = rng.choice(sorted(weights))
            delta = rng.choice((-1, 1, 2))
            weights[key] = max(0, int(weights[key]) + delta)
            policy["move_weights"] = weights
            changed.append("move_weights.%s=%d" % (key, weights[key]))
    return {"policy": policy, "policy_change": changed}


def _last_map(pipeline):
    for index in range(len(pipeline) - 1, -1, -1):
        if pipeline[index].startswith("if "):
            return index
    return len(pipeline)
