"""FlashRSI's OPRO, as one operation.

Upstream (``flashrsi/algorithms/opro/__init__.py``): ``evolve_scope =
{"prompt"}``, ``observation_scope = {"prompt"}``, defaults ``max_steps: 200``,
``num_candidates: 8``, ``history_size: 20``. ``evolve()`` scores the baseline on
``benchmark.train``, keeps every scored instruction in a history that is
re-ranked each step, *never moves the incumbent during the search*, and
promotes once at the end. The comment in the upstream source is explicit: "OPRO
scores on the training split itself, not a held-out set."

Two properties make this the right second algorithm to register.

* It is **monolithic**: selection (``_best``), proposal (``_propose``) and
  memory (``_history``) are all inside one method. In the platform's six
  positions that is one operation that occupies the observe fill, the change
  fill and the experiment fill at once. ``Operation.covers`` is how it says so
  and still runs once, and it is only allowed to say so because it is
  answerable for each of the three through a declared output: ``selection`` is
  the re-ranked history it chose from, ``probe_scores`` is the unbilled
  measurement it took, and ``candidate`` is what it promoted. Returning only
  ``candidate`` -- which is what this operator used to do -- would have made
  covering three positions indistinguishable from one opaque call.
* Its evaluation volume is ``max_steps * num_candidates`` on the train split.
  At the published defaults that is 1600 unbilled evaluations against a task
  that declares ``max_attempts: 15``. That is exactly what
  ``eval_levels.PROBE_LEVEL`` is for, and exactly what ``eval_broker`` refuses
  (gap F3-1). ``PROBE_LEVEL.access.max_candidates`` is 64, so 1600 also needs a
  configured level rather than the built-in one (which ``load_invocation_level``
  does support).

The proposer here is a local scored-history search rather than an LLM: it ranks
the history, takes the best ``few_shot_size`` instructions as parents and emits
``num_candidates`` neighbours. The accumulation, the re-ranking, the
never-moving incumbent and the single promotion are upstream's.
"""
from __future__ import annotations

import random

from . import abc_recipe as rep
from . import mutate as mut


def evolve(ctx):
    """One OPRO run, returning the promoted candidate."""
    options = ctx["options"]
    max_steps = int(options.get("max_steps", 200))
    num_candidates = int(options.get("num_candidates", 8))
    few_shot = int(options.get("few_shot_size", 3))
    history_size = int(options.get("history_size", 20))
    level = ctx["levels"][options.get("level", "probe")]
    train = ctx["splits"]["train"]
    state = ctx["state"]
    rng = random.Random(int(options.get("seed", 42)))

    baseline = state["rows"][state["archive"][0]["genid"]]
    first = ctx["bench"].evaluate(baseline["solver_dir"], train,
                                  level=level.name, billed=level.billed)
    ctx["record_result"](baseline["version_id"], first)
    # Row zero of the history OPRO re-ranks.
    history = [{"pipeline": tuple(baseline["pipeline"]), "score": first.mean_lut_ratio,
                "version_id": baseline["version_id"], "step": -1}]
    probes = 1

    for step in range(max_steps):
        if probes >= int(options.get("max_probes", 10 ** 9)):
            break
        # history_size bounds what the proposer is shown, not what is kept:
        # upstream appends to _history forever and re-ranks the whole pool.
        shown = _ranked(history)[:max(history_size, few_shot)]
        parents = shown[:max(1, few_shot)]
        for index in range(num_candidates):
            if probes >= int(options.get("max_probes", 10 ** 9)):
                break
            parent = parents[index % len(parents)]
            pipeline = _neighbour(rng, parent["pipeline"], ctx)
            if any(tuple(row["pipeline"]) == tuple(pipeline) for row in history):
                continue
            staged = ctx["stage_candidate"](
                pipeline=list(pipeline), parent=baseline["genid"],
                moves=["opro"], rationale=(
                    "opro step %d cand %d from score %.5f" %
                    (step, index, parent["score"])),
                label="opro-s%03dc%d" % (step, index))
            result = ctx["bench"].evaluate(staged["solver_dir"], train,
                                           level=level.name, billed=level.billed)
            probes += 1
            ctx["record_result"](staged["version_id"], result)
            # The incumbent is never moved: every scored instruction stays in
            # the pool and is re-ranked on the next step.
            history.append({"pipeline": tuple(pipeline),
                            "score": result.mean_lut_ratio,
                            "version_id": staged["version_id"], "step": step})

    best = _ranked(history)[0]
    state["opro_history"] = [
        {"pipeline": list(row["pipeline"]), "score": row["score"],
         "version_id": row["version_id"], "step": row["step"]}
        for row in _ranked(history)
    ]
    state["opro_probes"] = probes
    ranked = _ranked(history)
    return {
        # The observe fill: what it looked at and what it chose from. OPRO's
        # observing is the re-ranking of its own scored history.
        "selection": {"ranked": len(ranked),
                      "parent": baseline["genid"],
                      "shown": [{"pipeline": list(row["pipeline"]),
                                 "score": row["score"],
                                 "version_id": row["version_id"]}
                                for row in ranked[:max(1, few_shot)]],
                      "incumbent_moved": False},
        # The experiment fill: the measurement it took, at which level, on
        # which split, and what it cost. Nothing is promoted without it.
        "probe_scores": {"probes": probes, "split": train, "level": level.name,
                         "billed": bool(level.billed),
                         "best": best["score"], "baseline": first.mean_lut_ratio,
                         "scores": [row["score"] for row in ranked]},
        # The change fill: what it promoted, once, at the end.
        "candidate": {"pipeline": list(best["pipeline"]),
                      "parent": baseline["genid"],
                      "moves": ["opro_promote"],
                      "rationale": "promoted after %d unbilled probes on the %r "
                                   "split; best probe score %.6f, baseline %.6f"
                                   % (probes, train, best["score"],
                                      first.mean_lut_ratio)}}


def _ranked(history):
    # mean_lut_ratio is minimised.
    return sorted(history, key=lambda row: (float(row["score"]),
                                            "\n".join(row["pipeline"])))


def _neighbour(rng, pipeline, ctx):
    """One instruction-space neighbour, reusing the shared move set."""
    rows = list(pipeline)
    for _ in range(rng.randint(1, int(ctx["options"].get("max_edits", 2)))):
        move = rng.choice(("insert_synth", "insert_polish", "replace", "delete",
                           "swap_map"))
        if move == "insert_synth" and len(rows) < 20:
            rows.insert(rng.randrange(0, max(1, mut._last_map(rows))),
                        rng.choice(rep.SYNTH))
        elif move == "insert_polish":
            rows.append(rng.choice(rep.POLISH))
        elif move == "replace" and rows:
            at = rng.randrange(len(rows))
            current = rows[at]
            family = (rep.MAP if current.startswith("if ")
                      else rep.POLISH if current.startswith(("mfs", "lutpack"))
                      else rep.SYNTH)
            rows[at] = rng.choice([c for c in family if c != current] or list(family))
        elif move == "delete" and len(rows) > 2:
            choices = [i for i, c in enumerate(rows) if not c.startswith("if ")]
            if choices:
                rows.pop(rng.choice(choices))
        elif move == "swap_map":
            rows = [rng.choice(rep.MAP) if c.startswith("if ") else c for c in rows]
    return rep.normalise(rows)
