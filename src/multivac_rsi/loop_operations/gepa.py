"""GEPA's genetic-Pareto reflective evolution, adapted onto the six positions.

What is adapted is **what each of GEPA's steps controls**, remapped onto
operations the platform already orders -- not GEPA's own loop shape.  GEPA
differs from hill-climbing in two places, and those two are the whole reason
this adaptation exists:

1. **Selection is Pareto over per-instance scores, not over an aggregate.**  A
   candidate that is best on one instance stays in the pool even when its mean
   is worse, so the search keeps material a mean-ranked search throws away.
   This cannot be built at all without the instance rows, which is why this
   adaptation is also the check on the per-task channel: every operation here
   that claims to have compared instances says how many rows it read.
2. **Mutation is reflective.**  The rewrite is informed by what happened on
   named instances -- which ones the checker rejected, and where another pool
   member measured a lower figure -- and not by one number for the set.

The mapping, and why
--------------------

* ``OBSERVE`` -- :func:`pareto_select` then :func:`rollout`, in that order.
  Choosing the parent is an *observation* of the pool: it reads vectors the
  earlier laps measured and decides nothing about the change.  ``rollout``
  follows it because it measures **the parent that was just chosen**, and what
  it produces is the evidence the mutation consumes; at ``EXPERIMENT`` it would
  run after the mutation it is supposed to inform, which is the placement
  mistake ``rsihub`` records having made once already.
* ``CHANGE`` -- :func:`reflect_mutate`.  The reflective rewrite is the change,
  and in GEPA the reflection is *inside* the mutation: it reads this lap's own
  rollout feedback.  So this adaptation has no separate diagnosis step, which
  is a real difference from ``rsihub``'s ``analyze``/``mutate`` split and not
  an omission -- GEPA does not carry a remembered sentence from the last round,
  it re-reads the rows.
* ``change->experiment`` -- :func:`accept_child`.  GEPA evaluates the child on
  a minibatch first and only promotes it to the full evaluation when the
  minibatch does not say it is worse.  On this platform the expensive
  evaluation is the framework's billed gate, so GEPA's filter belongs at the
  guard in front of it.  The criterion stays GEPA's weak one -- the parent
  **dominates** the child only when it is at least as good everywhere and
  strictly better somewhere, so a child that improves even one instance of
  five is not dominated -- and whether domination *refuses* the candidate is
  configuration, because on this platform an ok-false validation ends the run
  while GEPA's own answer is to try another parent.  See :func:`accept_child`.
* ``experiment->observe`` -- :func:`pool_update`.  GEPA's archive write: the
  scored child enters the pool with its score vector, and the next lap's
  Pareto selection reads it.  The certified vector comes from the gate itself
  (``result["per_item"]``), so the pool holds billed rows where it can and
  probe rows otherwise, and says which.

What GEPA does **not** name here
--------------------------------

* ``EXPERIMENT`` is :data:`~multivac_rsi.loop_structure.FRAMEWORK_OWNED_POSITION`.
  GEPA's "evaluate on the full validation set" is the one evaluation that
  decides, and on this platform that is the gate, which the framework runs and
  bills.  It is a step name in GEPA and not an operation here, for the same
  reason it is not one in ``rsihub``: the framework owns the verdict.
* ``observe->change`` is **free**, and for a reason worth stating rather than
  hiding: GEPA puts minibatch sampling between selection and mutation, and
  this platform's ``evaluate`` measures a declared split whole -- there is no
  instance subset to ask for.  So the step GEPA would place there has no
  counterpart, nothing is scheduled, and freedom is the absence of operations.
  ``rollout`` therefore measures the whole probe split, which makes GEPA's
  "minibatch then full set" a single set measured twice at two prices.

What these operations refuse to guess
-------------------------------------

**Two directions, not one.**  ``options.objective`` is the direction of the
aggregate metric and ``options.instance_objective`` is the direction of each
instance's own ``measured_value``, and both are required.  They are not the
same statement: ``mean_lut_ratio`` is a ratio against a per-instance record, so
on epfl6 both are ``minimize``, but a target whose aggregate is a mean of gaps
closed is maximised out of measurements that are minimised.  Pareto domination
is computed from the per-instance direction, so assuming it from the aggregate
would silently invert the frontier -- and an inverted frontier reports a win.

**Whether the selection is an improvement.**  Nothing here calls a candidate
better than the baseline.  :func:`accept_child` says only whether the parent
dominates the child, and the verdict stays the framework's gate's.

**That it has rows.**  Every operation that compares instances reports
``instance_rows_read``, and a lap with none says so by name and falls back to
something it can state.  The rows arrive only when the run's unbilled level
declares ``openness.granularity: per_task`` **and** the task's evaluation
target declares ``feedback: per_task``; the published ``val_epfl6_rsihub.json``
and ``val_epfl6_flashrsi.json`` declare ``aggregate`` on their probe level, so
their probes get no rows however much the task offers them.

Figures are absolute throughout
-------------------------------

Every number an operation states, puts in front of a model, or compares, is a
measurement in the task's own units beside the record it is measured against --
never a ratio and never a gap.  A relative score reads as a ceiling once it
reaches zero, and an algorithm trading one instance off against another needs
the figures.  Two absolute measurements shown side by side is not a relative
score, and that is the only comparison the reflective prompt makes.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

from multivac_rsi.loop_operations.part_edit import (
    PartEditRefused,
    TEXT_WINDOW,
    already_staged,
    ask_for_text,
    declaration_of,
    digest,
    mutable_part,
    part_path,
    per_task_lines,
    remember_staged,
    last_reply,
    require_text,
    stage_candidate,
    state_lock,
    strip_markdown_code_fence,
    target_inside,
)

#: Where the pool lives, inside the run's own ``state`` handle. Laps share it,
#: which is the point: a Pareto frontier over one lap's single candidate is not
#: a frontier, and the whole difference from hill-climbing is that an earlier
#: lap's candidate stays selectable.
POOL = "gepa_pool"

#: ``digest -> the candidate's text``, beside the pool. A pool entry carries a
#: digest and not its text, so the entry can be written into the lap record
#: whole without putting a program in it.
TEXTS = "gepa_texts"

#: What :func:`rollout` stages the parent as, so the parent and the child are
#: measured the same way.
PARENT_NAME = "gepa-parent"

#: What :func:`reflect_mutate` stages a child as, one per round. Round-unique,
#: because a pool whose members were all staged under one name would hold
#: several entries pointing at whichever text was written last.
CANDIDATE_PREFIX = "gepa-candidate"

#: The two directions an objective can have. There is no third and no default.
OBJECTIVES = ("minimize", "maximize")

#: How many instances a stated frontier row reports. The sets this runs on have
#: five; a larger one should not put its whole breakdown in every lap record.
FRONTIER_INSTANCES_SHOWN = 32

GepaRefused = PartEditRefused


# --------------------------------------------------------------- the handles

def _part(call: Mapping[str, Any]):
    declaration = declaration_of(call)
    part = mutable_part(declaration)
    source = part_path(call, declaration, part)
    return declaration, part, source, target_inside(call, source)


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


def _state(call: Mapping[str, Any]) -> dict[str, Any] | None:
    found = call.get("state")
    return found if isinstance(found, dict) else None


def _metric(call: Mapping[str, Any]) -> str:
    metric = str((call.get("options") or {}).get("metric") or "").strip()
    if not metric:
        raise GepaRefused(
            "this operation reports the aggregate figure beside the instance "
            "rows and needs to know which one it is; set options.metric")
    return metric


def _direction(call: Mapping[str, Any], key: str, what: str) -> str:
    found = str((call.get("options") or {}).get(key) or "").strip().lower()
    if found in OBJECTIVES:
        return found
    raise GepaRefused(
        "GEPA will not guess whether lower is better for " + what + ": set "
        "options." + key + " to " + " or ".join(OBJECTIVES) + ". The aggregate "
        "metric's direction and each instance's own are two separate "
        "statements -- mean_lut_ratio is a ratio against a per-instance record "
        "so on that task both are minimize, but an aggregate that means 'gap "
        "closed' is maximised out of measurements that are minimised, and "
        "assuming one from the other inverts the Pareto frontier")


def _instance_objective(call: Mapping[str, Any]) -> str:
    return _direction(call, "instance_objective", "one instance's own measured value")


def _full_text(source: Path, target: str) -> str:
    """The target's complete text, for staging.

    :func:`~multivac_rsi.loop_operations.part_edit.read_target` returns a window --
    it exists to bound what a model is shown -- so staging what it returned
    would stage a *truncated program* for any target longer than that window
    and measure something other than the parent.  The window is right for the
    prompt and wrong for the payload, so the two reads are separate here, and
    :func:`_window` is the prompt's half.
    """
    path = source / target if target else source
    if not path.is_file():
        raise GepaRefused(
            repr(path.name) + " is not a file in this part, so there is nothing "
            "to read")
    return path.read_text(encoding="utf-8", errors="replace")


def _window(text: str) -> tuple[str, bool]:
    """What a model is shown of a text, and whether it was cut short.

    Applied to the text that is actually being rewritten -- which for a pool
    parent is not the file on disk -- so the truncation flag describes the
    prompt that was sent and not a different read of a different text.
    """
    if len(text) > TEXT_WINDOW:
        return text[:TEXT_WINDOW], True
    return text, False


# ------------------------------------------------------------- the pool maths

def _vector(rows: Any) -> dict[str, float | None]:
    """Each instance's own absolute measurement, or None where there is none.

    ``None`` is "this candidate produced no usable measurement on this
    instance" -- the checker rejected it, or it reported nothing numeric.  It
    is kept as a distinct value rather than dropped, because an instance a
    candidate fails is exactly where another pool member dominates it, and a
    dropped instance would silently narrow the comparison instead.
    """
    out: dict[str, float | None] = {}
    if not isinstance(rows, Mapping):
        return out
    for name, row in rows.items():
        if not isinstance(row, Mapping):
            continue
        value = row.get("measured_value")
        usable = (row.get("feasible") is not False
                  and isinstance(value, (int, float))
                  and not isinstance(value, bool))
        out[str(name)] = float(value) if usable else None
    return out


def _rows_read(vector: Mapping[str, Any]) -> int:
    return sum(1 for value in vector.values() if value is not None)


def _as_good(a: float | None, b: float | None, objective: str) -> bool:
    if a is None:
        return b is None
    if b is None:
        return True
    return a <= b if objective == "minimize" else a >= b


def _better(a: float | None, b: float | None, objective: str) -> bool:
    if a is None:
        return False
    if b is None:
        return True
    return a < b if objective == "minimize" else a > b


def _dominates(a: Mapping[str, float | None], b: Mapping[str, float | None],
               objective: str) -> bool:
    """``a`` dominates ``b``: no worse on any shared instance, better on one.

    Shared instances only.  Two candidates measured on different splits have no
    comparison to make, and claiming domination from a partial overlap is how a
    frontier comes to hold a member nothing ever beat because nothing was ever
    compared with it.
    """
    shared = sorted(set(a) & set(b))
    if not shared:
        return False
    if not all(_as_good(a[name], b[name], objective) for name in shared):
        return False
    return any(_better(a[name], b[name], objective) for name in shared)


def _frontier(entries: list[Mapping[str, Any]], objective: str) -> list[Mapping[str, Any]]:
    """The entries no other entry dominates."""
    out = []
    for entry in entries:
        beaten = any(_dominates(other["vector"], entry["vector"], objective)
                     for other in entries if other["name"] != entry["name"])
        if not beaten:
            out.append(entry)
    return out


def _wins(entries: list[Mapping[str, Any]], objective: str) -> dict[str, int]:
    """How many instances each entry is the **sole** best on.

    GEPA samples a parent from the frontier with probability proportional to
    the instances it wins.  This counts the same thing and then takes the
    maximum rather than sampling: a platform run has to be reproducible from
    its own files, and a stochastic parent choice would make the record
    unexplainable without the seed.  That is the one deviation from GEPA's own
    procedure here, and it changes which frontier member is chosen, not what
    the frontier is.
    """
    counts = {entry["name"]: 0 for entry in entries}
    instances = sorted({name for entry in entries for name in entry["vector"]})
    for instance in instances:
        have = [(entry["name"], entry["vector"].get(instance)) for entry in entries]
        have = [(name, value) for name, value in have if value is not None]
        if not have:
            continue
        values = [value for _name, value in have]
        best = min(values) if objective == "minimize" else max(values)
        holders = [name for name, value in have if value == best]
        if len(holders) == 1:
            counts[holders[0]] += 1
    return counts


def _shown(vector: Mapping[str, float | None]) -> dict[str, float | None]:
    names = sorted(vector)[:FRONTIER_INSTANCES_SHOWN]
    return {name: vector[name] for name in names}


def _pool(call: Mapping[str, Any]) -> list[dict[str, Any]]:
    state = _state(call)
    if state is None:
        return []
    return [dict(entry) for entry in (state.get(POOL) or ())
            if isinstance(entry, Mapping)]


def _scored(pool: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for entry in pool:
        vector = dict(entry.get("vector") or {})
        if _rows_read(vector):
            out.append({**entry, "vector": vector})
    return out


def _entry_name(mark: str) -> str:
    return "cand-" + mark[:12]


def _remember_entry(call: Mapping[str, Any], *, mark: str, vector: Mapping[str, Any],
                    rows: Any, metrics: Any, source: str,
                    aggregate_metric: str | None = None,
                    aggregate_value: float | None = None) -> dict[str, Any]:
    """Put one measured candidate in the pool, or improve the entry it has.

    Keyed by digest, so the same bytes measured twice are one pool member and
    not two indistinguishable ones.  A ``gate`` measurement replaces a
    ``probe`` one for the same bytes when it carries instance rows; an
    aggregate-only gate result attaches scalar metrics without overwriting an
    existing entry's probe vector.
    """
    state = _state(call)
    if state is None:
        return {}
    with state_lock():
        pool = list(state.get(POOL) or ())
        name = _entry_name(mark)
        entry = {"name": name, "digest": mark, "round": int(call.get("round") or 0),
                 "source": str(source), "vector": dict(vector),
                 "rows": dict(rows) if isinstance(rows, Mapping) else {},
                 "metrics": dict(metrics) if isinstance(metrics, Mapping) else {}}
        if aggregate_metric:
            entry["aggregate_metric"] = str(aggregate_metric)
        if aggregate_value is not None:
            entry["aggregate_value"] = float(aggregate_value)
        for index, held in enumerate(pool):
            if isinstance(held, Mapping) and held.get("digest") == mark:
                if held.get("source") == "gate" and source != "gate":
                    return dict(held)
                if _rows_read(dict(held.get("vector") or {})) > 0 and _rows_read(dict(vector)) == 0:
                    updated = dict(held)
                    if aggregate_metric:
                        updated["aggregate_metric"] = str(aggregate_metric)
                    if aggregate_value is not None:
                        updated["aggregate_value"] = float(aggregate_value)
                    if not updated.get("metrics") and entry["metrics"]:
                        updated["metrics"] = dict(entry["metrics"])
                    pool[index] = updated
                    state[POOL] = pool
                    return updated
                entry["round"] = held.get("round", entry["round"])
                if not entry.get("aggregate_metric") and held.get("aggregate_metric"):
                    entry["aggregate_metric"] = held.get("aggregate_metric")
                if "aggregate_value" not in entry and "aggregate_value" in held:
                    entry["aggregate_value"] = held.get("aggregate_value")
                pool[index] = entry
                state[POOL] = pool
                return entry
        pool.append(entry)
        state[POOL] = pool
        return entry


def _held(call: Mapping[str, Any], mark: str) -> dict[str, Any] | None:
    for entry in _pool(call):
        if entry.get("digest") == mark:
            return entry
    return None


def _remember_text(call: Mapping[str, Any], mark: str, text: str) -> None:
    state = _state(call)
    if state is None:
        return
    texts = dict(state.get(TEXTS) or {})
    texts[mark] = text
    state[TEXTS] = texts


def _text_of(call: Mapping[str, Any], mark: Any) -> str | None:
    state = _state(call)
    if state is None or not mark:
        return None
    found = (state.get(TEXTS) or {}).get(str(mark))
    return found if isinstance(found, str) and found else None


def _parent_text(call: Mapping[str, Any], parent: Mapping[str, Any],
                 source: Path, target: str) -> tuple[str, str, str]:
    """The parent's full text, its digest, and where it came from.

    A pool parent's text is the text this run staged for it.  When the pool
    holds the entry but not its text -- which a resumed run would -- the part
    on disk is used and that is said, rather than mutating something other than
    the parent the selection named.
    """
    if str(parent.get("origin") or "") == "pool":
        text = _text_of(call, parent.get("digest"))
        if text is not None:
            return text, digest(text), "pool"
        text = _full_text(source, target)
        return text, digest(text), ("pool entry selected but its text is not in "
                                    "this run's state, so the part as it stands "
                                    "was read instead")
    text = _full_text(source, target)
    return text, digest(text), "part"


# ------------------------------------------------------------------- observe

def _scalar_score_of(entry: Mapping[str, Any], preferred_metric: str) -> tuple[str, float] | None:
    metrics = entry.get("metrics")
    if isinstance(metrics, Mapping) and preferred_metric:
        val = metrics.get(preferred_metric)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            return preferred_metric, float(val)
    agg_val = entry.get("aggregate_value")
    if isinstance(agg_val, (int, float)) and not isinstance(agg_val, bool) and math.isfinite(float(agg_val)):
        agg_name = str(entry.get("aggregate_metric") or preferred_metric or "gate")
        return agg_name, float(agg_val)
    if isinstance(metrics, Mapping):
        for key, val in metrics.items():
            if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                return str(key), float(val)
    return None


def _scalar_objective(call: Mapping[str, Any], fallback: str) -> str:
    found = str((call.get("options") or {}).get("objective") or "").strip().lower()
    return found if found in OBJECTIVES else fallback


def pareto_select(call: Mapping[str, Any]) -> dict[str, Any]:
    """Choose this lap's parent by Pareto dominance over per-instance figures.

    The pool's entries are compared instance by instance.  An entry no other
    entry dominates is on the frontier, and the frontier member that is the
    sole best on the most instances becomes the parent -- so a candidate whose
    mean is worse but which holds one instance outright is selectable, which is
    the whole of what GEPA's selection controls.

    A lap that cannot do this says which of the two reasons it was and falls
    back to the part as it stands.  The reasons are different and the record
    should not conflate them: fewer than two measured entries is the first lap,
    and *no* measured entries after a lap that ran is the per-task channel not
    delivering -- a level whose ``openness.granularity`` is ``aggregate``, or a
    target whose ``feedback`` is.
    """
    objective = _instance_objective(call)
    pool = _pool(call)
    scored = _scored(pool)
    instances = sorted({name for entry in scored for name in entry["vector"]})
    rows_read = sum(_rows_read(entry["vector"]) for entry in scored)

    if len(scored) < 2:
        preferred_metric = str((call.get("options") or {}).get("metric") or "").strip()
        scalar_objective = _scalar_objective(call, objective)
        scalar_candidates = []
        for entry in pool:
            found = _scalar_score_of(entry, preferred_metric)
            if found is not None:
                scalar_candidates.append((entry, found[0], found[1]))
        if scalar_candidates:
            ranked_scalar = sorted(
                scalar_candidates,
                key=lambda item: (
                    (-item[2] if scalar_objective == "minimize" else item[2]),
                    int(item[0].get("round") or 0),
                    str(item[0].get("name") or ""),
                ),
            )
            chosen, chosen_metric, chosen_value = ranked_scalar[-1]
            reason = (
                "gepa.pareto_select could not build a Pareto frontier: the pool holds "
                + str(len(scored)) + " entr" + ("y" if len(scored) == 1 else "ies")
                + " with instance rows and a frontier needs two; per-instance rows arrive "
                  "only when the unbilled level's openness.granularity and the target's "
                  "feedback are per_task. Falling back to scalar_elitist selection from "
                + str(len(scalar_candidates)) + " scored pool entries under "
                + scalar_objective + ": selected " + str(chosen["name"])
                + " (" + str(chosen_metric) + "=" + str(chosen_value) + ")"
            )
            return {
                "parent": {
                    "origin": "pool",
                    "selection_mode": "scalar_elitist",
                    "name": chosen["name"],
                    "digest": chosen["digest"],
                    "from_round": chosen.get("round"),
                    "measured_by": chosen.get("source"),
                    "metrics": dict(chosen.get("metrics") or {}),
                    "scalar_metric": chosen_metric,
                    "scalar_value": chosen_value,
                    "reason": reason,
                },
                "frontier": {
                    "operation": "gepa.pareto_select",
                    "performed": False,
                    "reason": reason,
                    "pool_size": len(pool),
                    "entries_with_rows": len(scored),
                    "instance_rows_read": rows_read,
                    "instances": instances,
                    "instance_objective": objective,
                    "fallback": "scalar_elitist",
                    "selected_parent": chosen["name"],
                },
            }
        reason = (
            "gepa.pareto_select compared nothing: the pool holds "
            + str(len(scored)) + " entr" + ("y" if len(scored) == 1 else "ies")
            + " with instance rows and a frontier needs two. "
            + ("This is the first lap, so the pool has not been written yet."
               if not pool else
               "The pool holds " + str(len(pool)) + " entries and " +
               str(len(scored)) + " of them carry rows; an entry with no rows "
               "means the evaluation returned none, which happens when the "
               "unbilled level's openness.granularity or the target's feedback "
               "is aggregate rather than per_task.")
            + " Falling back to the part as it stands, which is a statement "
              "about the object and not about any measurement")
        return {"parent": {"origin": "part", "reason": reason},
                "frontier": {"operation": "gepa.pareto_select",
                             "performed": False, "reason": reason,
                             "pool_size": len(pool),
                             "entries_with_rows": len(scored),
                             "instance_rows_read": rows_read,
                             "instances": instances,
                             "instance_objective": objective}}

    front = _frontier(scored, objective)
    wins = _wins(front, objective)
    ranked = sorted(front, key=lambda entry: (wins[entry["name"]],
                                              int(entry.get("round") or 0),
                                              entry["name"]))
    chosen = ranked[-1]
    dominated = [entry["name"] for entry in scored
                 if entry["name"] not in {row["name"] for row in front}]
    return {"parent": {"origin": "pool", "name": chosen["name"],
                       "digest": chosen["digest"],
                       "from_round": chosen.get("round"),
                       "measured_by": chosen.get("source"),
                       "metrics": dict(chosen.get("metrics") or {}),
                       "instances_won": wins[chosen["name"]],
                       "reason": ("on the Pareto frontier of "
                                  + str(len(front)) + " of " + str(len(scored))
                                  + " measured pool entries, sole best on "
                                  + str(wins[chosen["name"]]) + " of "
                                  + str(len(instances)) + " instances")},
            "frontier": {"operation": "gepa.pareto_select", "performed": True,
                         "instance_objective": objective,
                         "pool_size": len(pool),
                         "entries_with_rows": len(scored),
                         # The hard number this whole adaptation turns on: how
                         # many real instance measurements the selection
                         # compared. Zero here would mean the frontier is a
                         # shape with nothing in it.
                         "instance_rows_read": rows_read,
                         "instances": instances,
                         "frontier": [{"name": entry["name"],
                                       "from_round": entry.get("round"),
                                       "measured_by": entry.get("source"),
                                       "instances_won": wins[entry["name"]],
                                       "measured": _shown(entry["vector"])}
                                      for entry in front],
                         "dominated": dominated,
                         "selected": chosen["name"]}}


def rollout(call: Mapping[str, Any]) -> dict[str, Any]:
    """Produce this lap's per-instance evidence for the chosen parent.

    Unbilled, through the run's own broker, and only at a level the run
    declared: an operation that quietly spent the gate to get its own evidence
    would bill the run for a measurement nobody asked for.

    A parent the pool already measured is **not** measured again.  The probe
    split is the same set every lap, so a second measurement of the same bytes
    would return the same figures and spend an allowance to learn nothing;
    reusing them is said in the output rather than hidden, and
    ``measured_now`` is how a reader tells a reused vector from a fresh one.
    """
    metric = _metric(call)
    _, part, source, target = _part(call)
    parent = dict(call["inputs"].get("parent") or {})
    text, mark, origin = _parent_text(call, parent, source, target)
    # Staged whole, never windowed: the window bounds a prompt and this is a
    # payload, and the payload has to be the parent the selection named.
    staged_bytes = len(text.encode("utf-8"))
    _remember_text(call, mark, text)

    held = _held(call, mark)
    if held and _rows_read(dict(held.get("vector") or {})):
        rows = dict(held.get("rows") or {})
        return {"evidence": {"operation": "gepa.rollout", "performed": True,
                             "measured_now": False,
                             "reason": ("this parent's rows are already in the "
                                        "pool from round "
                                        + str(held.get("round"))
                                        + ", measured by "
                                        + str(held.get("source"))
                                        + ", and the probe split does not "
                                          "change between laps"),
                             "parent_origin": origin,
                             "parent_digest": mark,
                             "pool_entry": held.get("name"),
                             "metric": metric,
                             "metrics": dict(held.get("metrics") or {}),
                             "per_task": rows,
                             "instance_rows_read": _rows_read(
                                 dict(held.get("vector") or {})),
                             "instances_measured": len(rows),
                             "parent_bytes": staged_bytes}}

    level = _unbilled_level(call)
    if level is None:
        return {"evidence": {"operation": "gepa.rollout", "performed": False,
                             "measured_now": False,
                             "parent_origin": origin, "parent_digest": mark,
                             "metric": metric, "per_task": {},
                             "instance_rows_read": 0, "instances_measured": 0,
                             "parent_bytes": staged_bytes,
                             "reason": "this run declared no unbilled "
                                       "invocation level, so gepa.rollout has "
                                       "no way to measure the parent without "
                                       "billing the gate"}}

    staged = stage_candidate(call, source, target, text, PARENT_NAME)
    out = call["evaluate"](path=staged, level=level,
                           changed_surface=part.role.value,
                           rationale="GEPA rollout: the parent's own figure on "
                                     "each instance")
    candidates = list(out.get("candidates") or ())
    row = candidates[0] if candidates else {}
    rows = dict(row.get("per_task") or {})
    metrics = dict(row.get("metrics") or {})
    vector = _vector(rows)
    read = _rows_read(vector)
    if read:
        _remember_entry(call, mark=mark, vector=vector, rows=rows,
                        metrics=metrics, source="probe")
    note = None
    if not rows:
        # Said by name, because a silent empty channel is what made the
        # per-task mode look as if it worked for several runs.
        note = ("the unbilled level returned no per-instance rows, so this lap "
                "has an aggregate figure and nothing for a Pareto comparison; "
                "rows arrive only when the level's openness.granularity is "
                "per_task and the evaluation target's feedback is too")
    return {"evidence": {"operation": "gepa.rollout", "performed": True,
                         "measured_now": True, "level": level,
                         "billed": out.get("billed"),
                         "parent_origin": origin, "parent_digest": mark,
                         "part": part.name, "file": target,
                         "metric": metric, "metrics": metrics,
                         "per_task": rows,
                         "instance_rows_read": read,
                         "instances_measured": len(rows),
                         "parent_bytes": staged_bytes,
                         "reason": note}}


# -------------------------------------------------------------------- change

def _reflection(rows: Mapping[str, Any], pool: list[dict[str, Any]],
                parent_vector: Mapping[str, float | None],
                objective: str, metric: str) -> list[str]:
    """What went wrong, instance by instance, in absolute figures.

    Two sections, and neither is a ratio or a gap:

    * the instances the checker rejected, with the word the checker itself
      used, because "no measurement" and "a poor measurement" are different
      things to fix;
    * the instances where some other pool member measured a better figure,
      stated as **both** absolute measurements side by side.  That is the
      per-instance trade-off GEPA reflects on, and it is the one comparison
      that needs more than this candidate's own rows.
    """
    out: list[str] = []
    rejected = []
    for name in sorted(rows):
        row = rows[name]
        if not isinstance(row, Mapping):
            continue
        if row.get("feasible") is False or row.get("measured_value") is None:
            note = str(row.get("note") or "").strip()
            rejected.append(name + (": " + note[:80] if note else ""))
    if rejected:
        out += ["", "--- instances that produced no usable result, in the "
                "checker's own words ---"] + rejected

    beaten = []
    for name in sorted(parent_vector):
        mine = parent_vector[name]
        others = [(entry["name"], entry["vector"][name]) for entry in pool
                  if name in entry["vector"] and entry["vector"][name] is not None]
        if not others:
            continue
        values = [value for _n, value in others]
        best = min(values) if objective == "minimize" else max(values)
        if mine is None:
            beaten.append("%s: this one produced nothing; another candidate of "
                          "this run measured %s" % (name, best))
        elif _better(best, mine, objective):
            beaten.append("%s: this one measured %s; another candidate of this "
                          "run measured %s" % (name, mine, best))
    if beaten:
        out += ["", "--- instances where another candidate of this run reached a "
                "better figure (both figures are absolute measurements, not a "
                "ratio) ---"] + beaten
    if out:
        out += ["", "Aim the rewrite at the instances named above. Do not trade "
                "every instance away for one of them: a change that is better "
                "on one instance and no worse on the others is what this search "
                "keeps.", "The aggregate figure reported for this candidate is "
                + metric + "."]
    return out


def reflect_mutate(call: Mapping[str, Any]) -> dict[str, Any]:
    """Rewrite the parent, informed by what happened on named instances.

    One model call, through
    :func:`~multivac_rsi.loop_operations.part_edit.ask_for_text` so an empty answer
    is asked again once rather than ending the run, and
    :func:`~multivac_rsi.loop_operations.part_edit.require_text` so an answer that
    is still empty is refused by name: staging it writes an empty file that
    scores ``infeasible_score`` on any task, which reads as a bad program when
    there was no program.

    A repeat is checked against **every earlier staging of this run** and the
    model is asked once more, told what not to return.  Whether the retry
    worked is stated on the candidate as ``repeats_earlier``, which the
    framework reads and declines the gate on -- so "ran out of new ideas" stays
    off the record as an anti-cheat trip, which is a different fact.
    """
    objective = _instance_objective(call)
    metric = _metric(call)
    _, part, source, target = _part(call)
    parent = dict(call["inputs"].get("parent") or {})
    evidence = dict(call["inputs"].get("evidence") or {})

    parent_mark = str(evidence.get("parent_digest") or "")
    text = _text_of(call, parent_mark)
    if text is None:
        text, parent_mark, _origin = _parent_text(call, parent, source, target)
    shown, truncated = _window(text)

    rows = dict(evidence.get("per_task") or {})
    pool = [entry for entry in _scored(_pool(call))
            if entry.get("digest") != parent_mark]
    parent_vector = _vector(rows)

    prompt = ["Rewrite the file below so that it scores better.",
              "Return the complete replacement text and nothing else:",
              "no commentary, no code fence, no explanation.",
              "", "--- " + (target or part.name) + " ---", shown]
    if evidence.get("performed") and evidence.get("metrics"):
        prompt += ["", "--- this candidate's own aggregate result ---",
                   str(evidence.get("metrics"))]
    prompt += per_task_lines(rows, metric=metric)
    prompt += _reflection(rows, pool, parent_vector, objective, metric)

    seen = set(already_staged(call))
    what = "the replacement of " + (target or part.name)
    proposed, calls = ask_for_text(call["model"], prompt, max_tokens=8000,
                                   what=what)
    proposed = strip_markdown_code_fence(proposed, target=target or source.name)
    asked_again = False
    if digest(proposed) in seen:
        again = prompt + ["", "--- already submitted in an earlier round of this "
                          "run, so do not return it again ---", proposed[:2000]]
        proposed, more = ask_for_text(call["model"], again, max_tokens=8000,
                                      what=what)
        proposed = strip_markdown_code_fence(proposed, target=target or source.name)
        calls += more
        asked_again = True

    proposed = require_text(proposed, what, reply=last_reply(call["model"]))
    mark = digest(proposed)
    fresh = remember_staged(call, mark)
    _remember_text(call, mark, proposed)
    staged = stage_candidate(call, source, target, proposed,
                             "%s-r%d" % (CANDIDATE_PREFIX, int(call.get("round") or 0)))
    return {"candidate": {"path": staged, "changed_surface": part.role.value,
                          "repeats_earlier": not fresh,
                          "digest": mark},
            "mutation": {"operation": "gepa.reflect_mutate", "part": part.name,
                         "file": target, "digest": mark,
                         "parent_digest": parent_mark,
                         "parent_origin": parent.get("origin"),
                         "bytes": len(proposed.encode("utf-8")),
                         "model_calls": calls,
                         "asked_again_to_differ": asked_again,
                         "repeats_an_earlier_candidate": not fresh,
                         "saw_truncated_text": truncated,
                         # What the reflection actually had to work with. A
                         # rewrite that saw no rows is a hill-climbing rewrite
                         # whatever this module is called.
                         "instance_rows_read": _rows_read(parent_vector),
                         "instances_shown": len(rows),
                         "instances_with_no_result": sum(
                             1 for value in parent_vector.values() if value is None),
                         "pool_entries_compared": len(pool)}}


# ----------------------------------------------------- change -> experiment

def accept_child(call: Mapping[str, Any]) -> dict[str, Any]:
    """GEPA's pre-promotion filter, in front of the framework's billed gate.

    Structural first: non-empty, and -- for a shell or Python target -- that it
    parses.  A candidate that cannot be parsed would otherwise spend a billed
    evaluation to learn that.

    Then, when ``options.probe_child`` is on and the run declared an unbilled
    level, the child is measured once at that level and compared with the
    parent **instance by instance**.  The comparison is Pareto domination: the
    parent dominates the child when it is no worse on every shared instance and
    better on at least one.  That is GEPA's criterion and it is deliberately
    weak -- a child that improves one instance of five is not dominated, where
    a mean-ranked filter would reject it.  Comparing means is what this
    adaptation exists not to do.

    **Whether domination refuses the candidate is configuration**
    (``options.refuse_dominated``), and it is off by default for a reason about
    this platform rather than about GEPA.  ``validation`` with ``ok: false`` is
    what the framework reads to decline the gate
    (``loop_host.loop_candidate_invalid``) -- and declining it ends the lap,
    which ends the run, because ``run_configured_loop`` stops after a stopped
    lap.  GEPA's own response to a child its minibatch rejects is to try
    another parent, not to stop searching.  So turning it on buys a saved
    billed attempt at the price of converting "skip this child" into "stop",
    and with it off the domination verdict is **stated and not acted on**, the
    way ``flashrsi.evolve`` states ``beats_baseline`` and leaves the verdict to
    the gate.

    A probe that returns no rows never refuses, whatever the setting: it says
    which of its own preconditions was missing.
    """
    objective = _instance_objective(call)
    metric = _metric(call)
    options = call.get("options") or {}
    _, part, source, target = _part(call)
    candidate = call["inputs"]["candidate"]
    rel = (str(candidate.get("path") or "") if isinstance(candidate, Mapping)
           else str(candidate))
    path = Path(call["workspace"]) / rel
    if target:
        path = path / target
    text = path.read_text(encoding="utf-8", errors="replace")
    name = target or source.name

    checks: dict[str, Any] = {"non_empty": bool(text.strip())}
    if name.endswith(".py"):
        try:
            compile(text, name, "exec")
            checks["parses"] = True
        except SyntaxError as error:
            checks["parses"] = False
            checks["error"] = "line %s: %s" % (error.lineno, error.msg)
    elif name.endswith(".sh"):
        import shutil
        import subprocess
        shell = shutil.which("sh")
        if shell is None:
            checks["parses"] = None
            checks["error"] = "no shell on the control host to parse with"
        else:
            done = subprocess.run([shell, "-n", str(path)], capture_output=True,
                                  text=True, timeout=30)
            checks["parses"] = done.returncode == 0
            if done.returncode != 0:
                checks["error"] = (done.stderr or done.stdout).strip()[:400]
    ok = bool(checks["non_empty"]) and checks.get("parses") is not False

    validation: dict[str, Any] = {"operation": "gepa.accept_child", "ok": ok,
                                  "file": name, "checks": checks,
                                  "instance_objective": objective}
    refuse = bool(options.get("refuse_dominated"))
    validation["refuses_on_domination"] = refuse
    if not ok or not options.get("probe_child"):
        validation["pareto"] = {
            "performed": False,
            "reason": ("the structural checks already refused this candidate"
                       if not ok else
                       "options.probe_child is off, so GEPA's pre-promotion "
                       "measurement was not made and the gate decides alone")}
        return {"validation": validation}

    level = _unbilled_level(call)
    evidence = dict(call["inputs"].get("evidence") or {})
    parent_vector = _vector(evidence.get("per_task"))
    if level is None:
        validation["pareto"] = {
            "performed": False,
            "reason": "this run declared no unbilled invocation level, so the "
                      "child cannot be measured without billing the gate -- "
                      "which is the cost this filter exists to avoid"}
        return {"validation": validation}
    if not _rows_read(parent_vector):
        validation["pareto"] = {
            "performed": False,
            "instance_rows_read": 0,
            "reason": "this lap measured no per-instance rows for the parent, "
                      "so there is no vector to compare the child with; "
                      "gepa.accept_child does not refuse for a reason it "
                      "cannot state"}
        return {"validation": validation}

    out = call["evaluate"](path=rel, level=level,
                           changed_surface=part.role.value,
                           rationale="GEPA pre-promotion filter: the child's "
                                     "figure on each instance")
    candidates = list(out.get("candidates") or ())
    row = candidates[0] if candidates else {}
    rows = dict(row.get("per_task") or {})
    metrics = dict(row.get("metrics") or {})
    child_vector = _vector(rows)
    read = _rows_read(child_vector)
    mark = (str(candidate.get("digest") or "") if isinstance(candidate, Mapping)
            else "") or digest(text)
    if read:
        _remember_entry(call, mark=mark, vector=child_vector, rows=rows,
                        metrics=metrics, source="probe")

    pareto: dict[str, Any] = {"performed": True, "level": level,
                              "billed": out.get("billed"), "metric": metric,
                              "instance_rows_read": read,
                              "instances_measured": len(rows),
                              "child_metrics": metrics,
                              "parent_metrics": dict(evidence.get("metrics") or {}),
                              "child_measured": _shown(child_vector),
                              "parent_measured": _shown(parent_vector)}
    if not read:
        pareto["dominated_by_parent"] = None
        pareto["reason"] = ("the probe returned no per-instance rows for the "
                            "child, so there is nothing to compare and this "
                            "filter does not refuse")
        validation["pareto"] = pareto
        return {"validation": validation}

    shared = sorted(set(child_vector) & set(parent_vector))
    better_on = [name for name in shared
                 if _better(child_vector[name], parent_vector[name], objective)]
    worse_on = [name for name in shared
                if _better(parent_vector[name], child_vector[name], objective)]
    dominated = _dominates(parent_vector, child_vector, objective)
    pareto.update({"instances_compared": len(shared),
                   "child_better_on": better_on, "child_worse_on": worse_on,
                   "dominated_by_parent": dominated})
    if dominated:
        pareto["reason"] = ("the parent is no worse on every one of "
                            + str(len(shared)) + " shared instances and better "
                            "on " + str(len(worse_on)) + ", so the child is "
                            "Pareto-dominated. This is GEPA's own criterion and "
                            "not a comparison of means: a child better on even "
                            "one instance would not be dominated. "
                            + ("options.refuse_dominated is on, so the gate is "
                               "not spent on it" if refuse else
                               "options.refuse_dominated is off, so this is "
                               "stated and not acted on and the gate decides"))
        if refuse:
            validation["ok"] = False
    else:
        pareto["reason"] = ("the parent does not dominate the child -- the "
                            "child is better on " + str(len(better_on))
                            + " of " + str(len(shared)) + " shared instances -- "
                            "so it goes to the gate, which decides the verdict")
    validation["pareto"] = pareto
    return {"validation": validation}


# ----------------------------------------------- experiment -> observe

def _gate_value(result: Any) -> tuple[str | None, float | None]:
    if not isinstance(result, Mapping):
        return None, None
    metrics = result.get("metrics")
    primary = str(result.get("primary_metric") or "")
    if isinstance(metrics, Mapping):
        if primary and isinstance(metrics.get(primary), (int, float)):
            return primary, float(metrics[primary])
        for name, found in metrics.items():
            if isinstance(found, (int, float)) and not isinstance(found, bool):
                return str(name), float(found)
    for key in ("aggregate", "score"):
        if isinstance(result.get(key), (int, float)) and not isinstance(result.get(key), bool):
            return (primary or key), float(result[key])
    return (primary or None), None


def pool_update(call: Mapping[str, Any]) -> dict[str, Any]:
    """GEPA's archive write, from the certified result.

    The gate's own result carries the per-instance rows for a target that
    declares ``feedback: per_task`` -- ``eval_broker._project_result`` puts
    them in ``per_item`` -- so the pool holds the **billed** vector for a
    candidate that reached the gate and the probe vector for one that did not.
    Which it is is recorded on the entry as ``source``, because a frontier
    mixing certified and probe figures should be readable as such.

    The version ledger is written here too.  It is the platform's own archive
    and this is the lap's own archive write; a version with no bound result is
    how a run came to hold no value at all for two laps the gate had scored.
    """
    objective = _instance_objective(call)
    gate = dict(call["inputs"]["gate"])
    candidate = call["inputs"].get("candidate")
    mutation = dict(call["inputs"].get("mutation") or {})
    validation = dict(call["inputs"].get("validation") or {})
    result = gate.get("result")
    mark = str(mutation.get("digest") or
               (candidate.get("digest") if isinstance(candidate, Mapping) else "") or "")

    rows = {}
    source = None
    if isinstance(result, Mapping) and isinstance(result.get("per_item"), Mapping):
        rows = dict(result["per_item"])
        source = "gate"
    vector = _vector(rows)
    read = _rows_read(vector)
    metric, value = _gate_value(result)
    gate_metrics = (
        dict(result.get("metrics"))
        if isinstance(result, Mapping) and isinstance(result.get("metrics"), Mapping)
        else {}
    )
    if not gate_metrics and metric and value is not None:
        gate_metrics = {str(metric): float(value)}
    entry = {}
    if mark and read:
        entry = _remember_entry(call, mark=mark, vector=vector, rows=rows,
                                metrics=gate_metrics,
                                source="gate",
                                aggregate_metric=metric,
                                aggregate_value=value)
    elif mark and value is not None:
        entry = _remember_entry(call, mark=mark, vector={}, rows={},
                                metrics=gate_metrics,
                                source="gate",
                                aggregate_metric=metric,
                                aggregate_value=value)
        if source is None and entry:
            source = entry.get("source")
    added_reason = None
    if not mark:
        added_reason = ("gepa.pool_update has no digest for this lap's "
                        "candidate, so it cannot key a pool entry to it")
    elif not read:
        held = _held(call, mark)
        added_reason = (
            "the gate's result carried no per-instance rows, so the pool keeps "
            + ("the probe vector gepa.accept_child measured for these same "
               "bytes" if held and _rows_read(dict(held.get("vector") or {})) else
               "no vector for this candidate at all")
            + "; the gate reports rows only for a target whose feedback is "
              "per_task")

    # The platform's own version of what this lap produced.
    declaration = declaration_of(call)
    roots = call.get("object_roots") or {}
    root = roots.get(declaration.object_id)
    verdict: dict[str, Any] = {"operation": "gepa.pool_update",
                               "accepted_by_platform": bool(gate.get("accepted")),
                               "recorded_metric": metric,
                               "recorded_value": value,
                               "value_found": value is not None}
    if root is None:
        verdict["version_id"] = None
        verdict["reason"] = ("the run bound no root for "
                             + repr(declaration.object_id)
                             + ", so there is nothing to scan into a version")
    else:
        version = call["ledger"].commit_boundary(
            declaration, root, produced_by=str(call["step"]),
            note="GEPA pool update: round " + str(call.get("round")),
            missing_ok=True)
        verdict["version_id"] = version.version_id
        if value is not None:
            call["record_result"](version.version_id, metric=str(metric or "gate"),
                                  value=float(value), step=str(call["step"]),
                                  billed=True,
                                  detail={"accepted": bool(gate.get("accepted")),
                                          "operation": "gepa.pool_update"})

    pool = _scored(_pool(call))
    front = _frontier(pool, objective) if len(pool) >= 2 else []
    wins = _wins(front, objective) if front else {}
    return {"pool": {"operation": "gepa.pool_update",
                     "instance_objective": objective,
                     "added": entry.get("name"),
                     "added_source": source,
                     "instance_rows_read": read,
                     "instances_measured": len(rows),
                     "reason": added_reason,
                     "pool_size": len(_pool(call)),
                     "entries_with_rows": len(pool),
                     "frontier": [{"name": row["name"],
                                   "from_round": row.get("round"),
                                   "measured_by": row.get("source"),
                                   "instances_won": wins.get(row["name"], 0),
                                   "measured": _shown(row["vector"])}
                                  for row in front],
                     # Stated, because the framework declines the gate on an
                     # ok-false validation and this lap then has no gate rows
                     # for a reason that is not the channel's fault.
                     "child_was_refused_before_the_gate":
                         validation.get("ok") is False},
            "verdict": verdict}


__all__ = ["CANDIDATE_PREFIX", "FRONTIER_INSTANCES_SHOWN", "GepaRefused",
           "OBJECTIVES", "PARENT_NAME", "POOL", "TEXTS", "accept_child",
           "pareto_select", "pool_update", "reflect_mutate", "rollout"]
