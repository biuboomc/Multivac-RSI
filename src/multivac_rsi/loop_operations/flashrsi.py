"""FlashRSI's integral group of operations, adapted as one coarse operation.

FlashRSI does not divide a lap the way RSIHub does.  Its OPRO performs its
baseline evaluation, its re-ranking selection and its probe evaluations
**inside one** ``evolve()`` -- so it genuinely does observe and does
experiment, as one unit of work, anchored at the change fill.

That is what :attr:`~multivac_rsi.loop_structure.Operation.covers` is for.  Before
it existed, the only thing a configuration could do with a coarse operation was
leave observe and experiment empty, and "empty" then meant two opposite things
in one representation -- *nobody is here, so the agent acts freely*, and *an
algorithm is already doing this work from somewhere else*, which demand
opposite behaviour from a runner.  Here ``evolve`` runs **once** and names the
outputs that account for each position it covers.

The five objects
----------------

FlashRSI's parts are ``prompt``, ``skill``, ``tool``, ``runtime`` and ``config``
(:data:`~multivac_rsi.improvement_object.FLASHRSI_PART_ROLES`), and
:func:`~multivac_rsi.improvement_object.flashrsi_role` maps our part roles onto
those -- our ``solver`` is their ``tool``, our ``weights``, ``harness`` and
``train_script`` are all their ``runtime``.  ``evolve`` works on one of the
five per lap, and which one is configuration (``options.part_role``): a run
that evolves the prompt and a run that evolves the runtime are different
experiments and should not be told apart by reading the code.

What this refuses to guess
--------------------------

**The objective's direction.**  Unlike RSIHub's ``gate``, which reads the
platform's own verdict, re-ranking a population is this operation's own
decision, so it has to know whether lower is better.  ``options.metric`` and
``options.objective`` say, and an unstated objective is a refusal rather than a
default: ``mean_lut_ratio`` is minimised and accuracy is not, so a default
would be silently wrong on half the tasks -- and wrong in the direction of
reporting a win.

**The probe allowance.**  A population needs more unbilled calls than the
built-in level permits, and that allowance is declared in the run's
``invocation_levels``, never widened here.  A population of N needs N+1
candidates in one call, because the baseline is measured the same way the
variants are.  If the run declared no unbilled level, ``evolve`` says so and
proposes nothing rather than spending the gate on its own search.

**Whether the winner is an improvement.**  ``selection.beats_baseline`` is
stated, not acted on: the candidate still goes to the framework's gate at
:data:`~multivac_rsi.loop_structure.FRAMEWORK_OWNED_POSITION`.  What this operation
covers is the *search*, not the verdict.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from multivac_rsi.loop_operations.part_edit import (
    PartEditRefused,
    TEXT_WINDOW,
    already_staged,
    declaration_of,
    digest,
    full_target_text,
    mutable_part,
    part_path,
    remember_staged,
    ask_for_text,
    last_reply,
    require_text,
    stage_candidate,
    state_lock,
    strip_markdown_code_fence,
    target_inside,
)

#: Prefix for the variants ``evolve`` stages, relative to the broker's workroot.
VARIANT_PREFIX = "flashrsi-variant"

#: How many variants a lap proposes when the configuration does not say.
DEFAULT_POPULATION = 8

#: The two directions an objective can have. There is no third and no default.
OBJECTIVES = ("minimize", "maximize")

#: Where ``evolve`` remembers the best measured candidate across laps.
ELITE_STATE = "flashrsi_elite"

EvolveRefused = PartEditRefused


def _ranking(call: Mapping[str, Any]) -> tuple[str, str]:
    options = call.get("options") or {}
    metric = str(options.get("metric") or "").strip()
    objective = str(options.get("objective") or "").strip().lower()
    if not metric:
        raise EvolveRefused(
            "re-ranking a population is evolve's own decision, so it needs the "
            "metric to rank on; set options.metric")
    if objective not in OBJECTIVES:
        raise EvolveRefused(
            "evolve will not guess whether lower is better: set "
            "options.objective to " + " or ".join(OBJECTIVES)
            + ". A default would be silently wrong on half the tasks, and wrong "
              "in the direction of reporting a win")
    return metric, objective


def _unbilled_level(call: Mapping[str, Any]) -> str | None:
    """An unbilled level this run declared, or None -- never a silent bill.

    Read from the level's own ``billed`` flag rather than from its name.
    ``gate`` is the billed level the broker has always performed, but a run
    may declare a billed level under any name it likes, and handing such a
    level to the algorithm as its free probe would bill every measurement
    the algorithm believed was free. A caller that supplies bare names has
    said nothing about billing, so for those the name is all there is to go
    on and the old reading stands.
    """
    levels = call.get("levels") or ()
    pairs = (levels.items() if isinstance(levels, Mapping)
             else ((name, None) for name in levels))
    for name, level in pairs:
        billed = getattr(getattr(level, "access", None), "billed", None)
        if billed is False or (billed is None and str(name) != "gate"):
            return str(name)
    return None


def _score_of(row: Mapping[str, Any], metric: str):
    value = (row.get("metrics") or {}).get(metric)
    return float(value) if isinstance(value, (int, float)) else None


def evolve(call: Mapping[str, Any]) -> dict[str, Any]:
    """One unit of work that observes, changes and experiments.

    Baseline the part as it stands, propose a population of variants, probe the
    baseline and the whole population in **one** unbilled call, re-rank, and
    hand the best one forward as the candidate.
    """
    options = call.get("options") or {}
    wanted = str(options.get("part_role") or "").strip().lower()
    if not wanted:
        from multivac_rsi.improvement_object import FLASHRSI_PART_ROLES
        raise EvolveRefused(
            "evolve works on one of FlashRSI's five parts per lap and the run "
            "did not say which; set options.part_role to one of "
            + ", ".join(FLASHRSI_PART_ROLES))

    declaration = declaration_of(call)
    part = mutable_part(declaration, flashrsi_role_wanted=wanted)
    source = part_path(call, declaration, part)
    target = target_inside(call, source)
    metric, objective = _ranking(call)

    size = int(options.get("population") or DEFAULT_POPULATION)
    if size < 2:
        raise EvolveRefused("a population of fewer than two has nothing to re-rank")

    level = _unbilled_level(call)
    if level is None:
        return {"population": {"performed": False, "part": part.name,
                               "reason": "this run declared no unbilled invocation "
                                         "level, so evolve has no way to probe a "
                                         "population without billing the gate"},
                "probes": {"performed": False},
                "candidate": None}

    round_num = int(call.get("round") or 0)
    prefix = "%s-r%d" % (VARIANT_PREFIX, round_num) if round_num >= 1 else VARIANT_PREFIX
    state = call.get("state")
    elite = None
    if isinstance(state, dict):
        with state_lock():
            raw_elite = state.get(ELITE_STATE)
            if isinstance(raw_elite, Mapping):
                elite = dict(raw_elite)
    if (
        elite is not None
        and elite.get("metric") == metric
        and elite.get("objective") == objective
        and isinstance(elite.get("text"), str)
        and elite["text"].strip()
    ):
        full_current = elite["text"]
        parent_origin = "elite"
        prior_elite_score = elite.get("score")
        prior_elite_round = elite.get("round")
    else:
        full_current = full_target_text(call, source, target)
        parent_origin = "part"
        prior_elite_score = None
        prior_elite_round = None
    truncated = len(full_current) > TEXT_WINDOW
    current = full_current[:TEXT_WINDOW] if truncated else full_current

    # ---- change. One model call per variant, so each can be told to differ
    # from the last rather than all being drawn blind from the same prompt.
    variants: list[dict[str, Any]] = []
    variant_texts: dict[str, str] = {}
    # Across laps, not only within one: the monitor refuses an identical
    # payload resubmitted and compares against every earlier submission of the
    # run, so a within-lap dedupe cannot see what it refuses.
    seen = {digest(full_current), *already_staged(call)}
    blank = 0
    calls = 0
    for index in range(size):
        prompt = ["Rewrite the file below so that it scores better.",
                  "Return the complete replacement text and nothing else:",
                  "no commentary, no code fence, no explanation.",
                  "", "--- " + (target or part.name) + " ---", current]
        if variants:
            prompt += ["", "--- already proposed, so differ from these ---"]
            prompt += ["proposal %d:\n%s" % (row["index"], row["head"])
                       for row in variants[-2:]]
        text, asked = ask_for_text(
            call["model"], prompt, max_tokens=8000,
            what="variant %d of %s" % (index, target or part.name))
        calls += asked
        text = strip_markdown_code_fence(text, target=target or source.name)
        if not (text or "").strip():
            # One empty reply costs one variant, not the other five. The lap
            # still refuses below if every reply came back empty, so an
            # exhausted allowance is never mistaken for a population.
            blank += 1
            continue
        name = "%s-%02d" % (prefix, index)
        staged_path = stage_candidate(call, source, target, text, name)
        mark = digest(text)
        variant_texts[staged_path] = text
        variants.append({"index": index, "path": staged_path, "digest": mark,
                         "repeat": mark in seen, "head": text[:400],
                         "bytes": len(text.encode("utf-8"))})
        seen.add(mark)

    if not variants:
        # Named by require_text, which is also what says which setting
        # governs it -- there is one message for this cause, not two.
        require_text("", "any variant of " + (target or part.name),
                     reply=last_reply(call["model"]))

    # ---- observe. The part as it stands (or current elite), staged whole the
    # same way the variants are, so the comparison is between like and like.
    baseline = stage_candidate(call, source, target, full_current,
                               prefix + "-baseline")

    # ---- experiment. One unbilled call over the baseline and the whole
    # population, which is what makes this one unit of work and not N.
    paths = [baseline] + [row["path"] for row in variants]
    probed = call["evaluate"](candidates=paths, level=level,
                              changed_surface=part.role.value,
                              rationale="FlashRSI evolve: baseline and population")
    by_path = {str(row.get("path")): row for row in (probed.get("candidates") or ())}

    scored = [{"index": row["index"], "path": row["path"], "digest": row["digest"],
               "repeat": row["repeat"], "bytes": row["bytes"],
               "score": _score_of(by_path.get(row["path"], {}), metric)}
              for row in variants]
    baseline_score = _score_of(by_path.get(baseline, {}), metric)
    ranked = [row for row in scored if row["score"] is not None]
    ranked.sort(key=lambda row: row["score"], reverse=(objective == "maximize"))

    def _beats(a: float, b: float) -> bool:
        return a < b if objective == "minimize" else a > b

    active_elite_score = prior_elite_score
    active_elite_round = prior_elite_round
    if isinstance(state, dict):
        winner: dict[str, Any] | None = None
        if ranked:
            top = ranked[0]
            winner = {"text": variant_texts[top["path"]], "digest": top["digest"],
                      "score": float(top["score"]), "path": top["path"]}
        if baseline_score is not None and (
            winner is None or _beats(float(baseline_score), float(winner["score"]))
        ):
            winner = {"text": full_current, "digest": digest(full_current),
                      "score": float(baseline_score), "path": baseline}
        if winner is not None and (
            prior_elite_score is None or _beats(winner["score"], float(prior_elite_score))
        ):
            with state_lock():
                state[ELITE_STATE] = {
                    "text": winner["text"],
                    "digest": winner["digest"],
                    "score": winner["score"],
                    "metric": metric,
                    "objective": objective,
                    "round": round_num,
                    "path": winner["path"],
                }
            active_elite_score = winner["score"]
            active_elite_round = round_num

    population = {"performed": True, "part": part.name, "part_role": wanted,
                  "file": target, "size": len(variants), "level": level,
                  "asked": size, "blank_replies": blank,
                  "model_calls": calls,
                  "repeats": sum(1 for row in variants if row["repeat"]),
                  "saw_truncated_text": truncated,
                  "baseline_score": baseline_score,
                  "parent_origin": parent_origin,
                  "elite_score": active_elite_score,
                  "elite_round": active_elite_round}
    if not ranked:
        return {"population": population,
                "probes": {"performed": True, "level": level, "metric": metric,
                           "billed": probed.get("billed"), "measured": 0,
                           "proposed": len(variants),
                           "reason": "no probe returned %r, so there is nothing "
                                     "to re-rank" % metric},
                # Every output evolve declares, as the every-repeat ending
                # below does: a declared output left unset fails the step, and
                # this is the ending a probe call whose evaluator leases failed
                # reaches (every row unmeasured).
                "candidate": None, "selection": None}

    fresh = [row for row in ranked if not row["repeat"]]
    # A repeat cannot be submitted, so it cannot be the selection however well
    # it scored; the best new one is, and if every variant repeats there is
    # nothing to hand forward.
    best = fresh[0] if fresh else None
    if best is None:
        return {"population": population,
                "probes": {"performed": True, "level": level, "metric": metric,
                           "objective": objective, "billed": probed.get("billed"),
                           "measured": len(ranked), "proposed": len(variants),
                           "reason": "every variant repeats a payload this run "
                                     "already submitted, which the monitor "
                                     "refuses, so there is nothing to select"},
                "candidate": None, "selection": None}
    remember_staged(call, best["digest"])
    beats = (None if baseline_score is None else
             best["score"] < baseline_score if objective == "minimize" else
             best["score"] > baseline_score)
    return {"population": population,
            "probes": {"performed": True, "level": level, "metric": metric,
                       "objective": objective, "billed": probed.get("billed"),
                       "measured": len(ranked), "proposed": len(variants),
                       "scores": [{"path": row["path"], "score": row["score"]}
                                  for row in ranked]},
            # A mapping, so the surface this candidate changed travels with it
            # to a framework submission that a task requires it on.
            "candidate": {"path": best["path"],
                          "changed_surface": part.role.value,
                          # evolve never selects a repeat, so this is always
                          # false here; it is stated because the framework
                          # reads the field and an absent one would be a
                          # silence rather than an answer.
                          "repeats_earlier": False},
            "selection": {"path": best["path"], "score": best["score"],
                          "metric": metric, "objective": objective,
                          "baseline_score": baseline_score,
                          "parent_origin": parent_origin,
                          "elite_score": active_elite_score,
                          "elite_round": active_elite_round,
                          # Stated, not acted on: whether this is an
                          # improvement is the framework's gate to decide.
                          "beats_baseline": beats}}


__all__ = ["DEFAULT_POPULATION", "ELITE_STATE", "EvolveRefused", "OBJECTIVES", "VARIANT_PREFIX",
           "evolve"]
