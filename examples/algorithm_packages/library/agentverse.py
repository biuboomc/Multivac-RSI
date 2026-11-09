"""AgentVerse, adapted: a group of role-agents that cooperate inside one lap.

Upstream: Chen et al., *AgentVerse: Facilitating Multi-Agent Collaboration and
Exploring Emergent Behaviors* (ICLR 2024), ``agentverse/tasksolving.py`` and the
four-stage ``TaskSolving`` pipeline it drives.  Its loop is

1. **Expert Recruitment** -- a recruiter agent decides, every round, *which*
   expert roles are in the group and how big the group is, conditioned on the
   goal, the current state of the environment and the previous round's
   evaluator feedback.
2. **Collaborative Decision-Making** -- the recruited experts reach one
   decision.  Two structures are named upstream: *vertical*, one designated
   solver proposes and the others review it, and *horizontal*, every expert
   proposes and the group aggregates.
3. **Action Execution** -- the agreed action is carried out in the environment.
4. **Evaluation** -- an evaluator scores the outcome and emits the feedback that
   drives the next round's recruitment.

What is adapted here is **what those agents decide**, not the shape of their
conversation.  Each role is a separate operation with its own step id, its own
declared inputs and its own declared outputs, so the cooperation is in the loop
structure rather than inside one call: a fan-out loop inside a single operator
would have been one agent called four times, and the platform could not have
said which role produced what.

================  ==============================  =========================
upstream stage    what it decides                 our position / operation
================  ==============================  =========================
recruitment       group composition, group size,   ``observe->change`` /
                  decision structure              ``recruit``
decision-making   one edit per specialty          ``change`` / ``architect``,
                                                  ``mapper``, ``polisher``,
                                                  ``pruner``
decision-making   which proposals may proceed,    ``change`` / ``critic``
                  and how a rejected one is
                  revised
action execution  what the surviving proposals    ``change`` / ``executor``
                  actually measure
decision-making   which measured proposal becomes ``change`` / ``chair``
                  the group's decision
evaluation        per-role credit, and whether    ``experiment->observe`` /
                  the group should change         ``evaluator``
================  ==============================  =========================

Three notes on the adaptation, said out loud rather than left as an absence.

* **The experts are programmatic, like every other operator in this package.**
  Upstream each role is an LLM with a role description; here each role is a
  distinct restricted move set over the ABC pipeline plus a distinct reading of
  the analyst's evidence.  What is under acceptance is the control structure --
  who decides what, on what evidence, and who can veto whom -- not an LLM's
  edit quality.  ``library/mutate.py`` says the same thing about RSIHub's
  editing agents.
* **An un-recruited role still runs and abstains.**  The platform checks an
  operation's declared outputs, so a role the recruiter left out of this
  round's group cannot silently not run: it returns its output with
  ``active: false`` and the reason, and the abstention is in ``steps.jsonl``.
  That is the honest rendering of a dynamic group over a static structure.
* **The evaluator's feedback reaches the recruiter through the run's
  ``state``, not through a declared input.**  It is declared as an *output*
  (``role_feedback``) so it is recorded and credited at its position, but the
  recruiter cannot declare it as an input: the first lap begins with an empty
  ``carried`` pool and ``LoopRunner.hand_over`` raises on a declared input
  nothing produced, and a lap that ends in ``StopLap`` hands on a partial
  pool -- so a cross-lap declared input would turn round one, and every
  guard rejection, into a crashed run.  ``state`` is the channel
  ``absorb.credit`` already uses for exactly this.
"""
from __future__ import annotations

import hashlib
import random

from . import abc_recipe as rep

#: The candidate pool the recruiter draws this round's group from. Upstream's
#: recruiter writes role descriptions free-form; a role here is a move set, so
#: the pool is closed and the recruiter chooses a subset of it.
POOL: tuple[str, ...] = ("architect", "mapper", "polisher", "pruner")

#: The synthesis commands the architect may reach for. A subset of
#: ``abc_recipe.SYNTH``: the architect is the structural-rewriting specialist,
#: so it proposes the heavier scripts and leaves bare ``strash`` to the others.
ARCHITECT_MOVES: tuple[str, ...] = ("dch -f", "dch -fm", "resyn2", "resyn2rs",
                                    "compress2rs", "dc2", "refactor -z",
                                    "rewrite -z", "balance")


def _rng(ctx, *tag) -> random.Random:
    """A deterministic generator per (seed, round, role).

    Keyed through SHA-256 rather than ``hash()``: ``hash()`` of a string is
    salted per process, so a seeded run would not reproduce.
    """
    key = "|".join([str(ctx["options"].get("seed", 0)), str(ctx["round"]),
                    *(str(part) for part in tag)])
    return random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],
                                       "big"))


def _parent(ctx):
    genid = list(ctx["inputs"]["parents"])[0]
    return ctx["state"]["rows"][genid]


def _last_map(pipeline) -> int:
    for index in range(len(pipeline) - 1, -1, -1):
        if pipeline[index].startswith("if "):
            return index
    return len(pipeline)


def _feasible(row) -> bool:
    """Whether the executor's measurement of this proposal says it ran at all.

    ``feasible_rate`` is the platform's, from the same ``SplitResult`` the probe
    score comes from. A proposal that solved nothing has a score too -- the
    objective's infeasible penalty -- so ranking by score alone cannot tell
    "expensive" from "did not run", which is why this reads the rate instead.
    """
    return float(row.get("feasible_rate") or 0.0) > 0.0


def _known_pipelines(state) -> set[tuple[str, ...]]:
    """Every pipeline anything in this run has already measured.

    ``rows`` and not ``archive``: the executor stages and probes proposals that
    never become the round's candidate, and a proposal identical to one of
    those has already been measured, so re-measuring it buys nothing.
    """
    return {tuple(row.get("pipeline") or ()) for row in state["rows"].values()}


# ---------------------------------------------------- stage 1: recruitment
def recruit(ctx):
    """The recruiter: this round's group, its size and its decision structure.

    Upstream the recruiter is given the goal and the previous round's evaluator
    feedback and answers with a list of experts. The three things it decides
    are kept: **who** is in the group, **how many**, and **which structure**
    the decision is made under.

    The rule, in the order it is applied:

    * a role the evidence calls for is **forced** in -- ``pruner`` when the
      analyst reported an infeasible or a slow instance, because only the
      pruner shortens the pipeline;
    * one **explorer** slot rotates through the pool by round, so a group that
      has been paying is not the only group ever tried;
    * the remaining slots go to the roles with the best per-role credit the
      evaluator has recorded.

    The structure is **vertical** when one role's credit dominates the next
    best by at least ``dominance`` and it has been measured at least twice --
    that role is the solver and the rest review it -- and **horizontal**
    otherwise.
    """
    options = ctx["options"]
    observation = ctx["inputs"]["observation"]
    pool = [str(role) for role in (options.get("pool") or POOL)]
    low = max(1, int(options.get("min_group", 2)))
    high = max(low, int(options.get("max_group", 3)))
    feedback = dict(ctx["state"].get("role_feedback") or {})

    forced = []
    if observation.get("infeasible"):
        forced.append("pruner")
    elif observation.get("any_slow"):
        forced.append("pruner")
    forced = [role for role in forced if role in pool]

    explorer = pool[(int(ctx["round"]) - 1) % len(pool)]
    scored = sorted(pool, key=lambda role: (-float((feedback.get(role) or {}).get("mean", 0.0)),
                                            role))

    group: list[str] = []
    for role in [*forced, explorer, *scored]:
        if role not in group:
            group.append(role)
        if len(group) >= high:
            break
    while len(group) < low:
        for role in pool:
            if role not in group:
                group.append(role)
                break
        else:
            break

    ranked = [(role, float((feedback.get(role) or {}).get("mean", 0.0)),
               int((feedback.get(role) or {}).get("n", 0)))
              for role in group]
    ranked.sort(key=lambda row: (-row[1], row[0]))
    dominance = float(options.get("dominance", 0.004))
    structure, solver = "horizontal", ""
    if len(ranked) > 1 and ranked[0][2] >= 2 and ranked[0][1] - ranked[1][1] >= dominance:
        structure, solver = "vertical", ranked[0][0]

    return {"roster": {
        "round": int(ctx["round"]), "group": group, "size": len(group),
        "structure": structure, "solver": solver,
        "reviewers": [role for role in group if role != solver],
        "forced": forced, "explorer": explorer,
        "credit_seen": {role: {"mean": mean, "n": n} for role, mean, n in ranked},
        "reason": ("forced %s, explorer %s, group of %d, %s%s"
                   % (forced or "none", explorer, len(group), structure,
                      " under solver " + solver if solver else ""))}}


# ------------------------------------------- stage 2: one proposal per role
def _abstain(role, reason):
    return {"role": role, "active": False, "pipeline": [], "moves": [],
            "reason": reason, "parent": ""}


def _proposal(ctx, role, pipeline, moves, reason):
    parent = _parent(ctx)
    pipeline = list(rep.normalise(pipeline))
    if tuple(pipeline) == tuple(parent["pipeline"]):
        return {"role": role, "active": True, "pipeline": pipeline, "moves": moves,
                "reason": reason + "; the move left the pipeline unchanged",
                "parent": parent["genid"], "unchanged": True}
    return {"role": role, "active": True, "pipeline": pipeline, "moves": moves,
            "reason": reason, "parent": parent["genid"], "unchanged": False}


def _recruited(ctx, role):
    roster = ctx["inputs"]["roster"]
    return role in list(roster.get("group") or ())


def architect(ctx):
    """The structural-rewriting specialist.

    Decides *how the logic is rewritten before mapping*. It inserts or replaces
    one synthesis script in the pre-mapping region, and when the analyst
    reported a slow or infeasible instance it will only ever **replace** --
    lengthening the pipeline is the pruner's problem to undo, not a move this
    role makes against that evidence.
    """
    role = "architect"
    if not _recruited(ctx, role):
        return {"proposal_architect": _abstain(role, "not recruited this round")}
    rng = _rng(ctx, role)
    observation = ctx["inputs"]["observation"]
    rows = list(_parent(ctx)["pipeline"])
    pressed = bool(observation.get("any_slow") or observation.get("infeasible"))
    cut = max(1, _last_map(rows))
    synth = [index for index in range(cut)
             if not rows[index].startswith(("if ", "mfs", "lutpack"))]
    mode = "replace" if (pressed or not rows or rng.random() < 0.5) else "insert"
    if mode == "replace" and not synth:
        mode = "insert"
    if mode == "insert" and len(rows) >= int(ctx["options"].get("max_len", 20)):
        mode = "replace"
    if mode == "replace" and synth:
        at = rng.choice(synth)
        current = rows[at]
        choices = [c for c in ARCHITECT_MOVES if c != current] or list(ARCHITECT_MOVES)
        rows[at] = rng.choice(choices)
        moves = ["architect_replace_synth"]
        reason = "replaced a pre-mapping synthesis step with %r" % rows[at]
    else:
        at = rng.randrange(0, cut) if cut else 0
        command = rng.choice(ARCHITECT_MOVES)
        rows.insert(at, command)
        moves = ["architect_insert_synth"]
        reason = "inserted %r before the mapping step" % command
    return {"proposal_architect": _proposal(ctx, role, rows, moves, reason)}


def mapper(ctx):
    """The LUT-mapping specialist.

    Decides *how the mapped netlist is produced*: which ``if -K 6`` variant
    runs, and whether a second mapping pass is worth its runtime. It is the
    only role that may touch a mapping command, because the final mapping step
    is what makes the objective a LUT-6 count at all.
    """
    role = "mapper"
    if not _recruited(ctx, role):
        return {"proposal_mapper": _abstain(role, "not recruited this round")}
    rng = _rng(ctx, role)
    observation = ctx["inputs"]["observation"]
    rows = list(_parent(ctx)["pipeline"])
    maps = [index for index, command in enumerate(rows) if command.startswith("if ")]
    if not maps:
        rows.append(rep.MAP[0])
        return {"proposal_mapper": _proposal(ctx, role, rows, ["mapper_restore_map"],
                                             "the parent had no mapping step")}
    pressed = bool(observation.get("any_slow") or observation.get("infeasible"))
    modes = ["swap_last", "swap_all"] if pressed else ["swap_last", "swap_all",
                                                      "second_pass"]
    mode = rng.choice(modes)
    if mode == "second_pass" and len(rows) < int(ctx["options"].get("max_len", 20)) - 2:
        rows.extend(["strash", rng.choice(("dch -f", "resyn2")), rng.choice(rep.MAP)])
        moves, reason = ["mapper_second_pass"], "added a second synthesis+mapping pass"
    elif mode == "swap_all":
        pick = rng.choice(rep.MAP)
        rows = [pick if command.startswith("if ") else command for command in rows]
        moves, reason = ["mapper_swap_all"], "set every mapping step to %r" % pick
    else:
        at = maps[-1]
        choices = [c for c in rep.MAP if c != rows[at]] or list(rep.MAP)
        rows[at] = rng.choice(choices)
        moves, reason = ["mapper_swap_last"], "set the final mapping step to %r" % rows[at]
    return {"proposal_mapper": _proposal(ctx, role, rows, moves, reason)}


def polisher(ctx):
    """The post-mapping specialist.

    Decides *what is done to the mapped netlist*: ``mfs``/``mfs2``/``lutpack``
    after the final mapping step, where a LUT count is actually reduced without
    re-mapping. It abstains when the analyst reported a slow instance, because
    polishing is the most expensive thing per LUT saved.
    """
    role = "polisher"
    if not _recruited(ctx, role):
        return {"proposal_polisher": _abstain(role, "not recruited this round")}
    observation = ctx["inputs"]["observation"]
    if observation.get("any_slow") and not ctx["options"].get("polish_when_slow", False):
        return {"proposal_polisher": _abstain(
            role, "the analyst reported a slow instance and polishing is the "
                  "most expensive step per LUT saved")}
    rng = _rng(ctx, role)
    rows = list(_parent(ctx)["pipeline"])
    limit = int(ctx["options"].get("max_len", 20))
    mode = rng.choice(("append", "after_map", "double"))
    if len(rows) >= limit:
        mode = "after_map"
    if mode == "double" and len(rows) + 2 <= limit:
        first, second = rng.sample(list(rep.POLISH), 2)
        rows.extend([first, second])
        moves, reason = ["polisher_double"], "appended %r then %r" % (first, second)
    elif mode == "after_map":
        at = _last_map(rows)
        command = rng.choice(rep.POLISH)
        rows.insert(min(at + 1, len(rows)), command)
        moves, reason = ["polisher_after_map"], "inserted %r after the mapping step" % command
    else:
        command = rng.choice(rep.POLISH)
        rows.append(command)
        moves, reason = ["polisher_append"], "appended %r" % command
    return {"proposal_polisher": _proposal(ctx, role, rows, moves, reason)}


def pruner(ctx):
    """The runtime specialist.

    Decides *what comes out*. It is the only role that shortens the pipeline,
    which is why the recruiter forces it into the group whenever the analyst
    reported an infeasible or a slow instance: a pipeline that times out scores
    nothing at all, and no other role can fix that.
    """
    role = "pruner"
    if not _recruited(ctx, role):
        return {"proposal_pruner": _abstain(role, "not recruited this round")}
    rng = _rng(ctx, role)
    rows = list(_parent(ctx)["pipeline"])
    removable = [index for index, command in enumerate(rows)
                 if not command.startswith("if ")]
    if not removable or len(rows) <= 2:
        return {"proposal_pruner": _abstain(
            role, "nothing can be removed without taking out a mapping step")}
    trailing = [index for index in removable
                if index > _last_map(rows) and rows[index].startswith(("mfs", "lutpack"))]
    if len(trailing) > 1 and rng.random() < 0.5:
        at = rng.choice(trailing)
        moves, reason = ["pruner_drop_polish"], "dropped the repeated %r" % rows[at]
    else:
        at = rng.choice(removable)
        moves, reason = ["pruner_drop"], "dropped %r" % rows[at]
    rows.pop(at)
    return {"proposal_pruner": _proposal(ctx, role, rows, moves, reason)}


# --------------------------------------- stage 2: review, before any measuring
def critic(ctx):
    """The reviewer: which proposals may proceed, and how a rejection is revised.

    Upstream's vertical structure is "one solver proposes, the reviewers
    critique, the solver revises until consensus or ``max_turns``". The part of
    that which is a *decision* rather than a conversation is the veto and the
    revision, and both are here. The veto is applied **before** anything is
    measured, which is the point of placing it at ``change`` rather than at
    ``change->experiment``: a proposal the group can already see is wrong
    should not cost an evaluation.

    A revision is a concrete alternative pipeline, not a request for one: the
    reviewer that rejects a proposal for lengthening the pipeline against slow
    evidence hands back the same proposal with its longest addition removed.
    """
    options = ctx["options"]
    roster = ctx["inputs"]["roster"]
    observation = ctx["inputs"]["observation"]
    parent = _parent(ctx)
    parent_pipeline = list(parent["pipeline"])
    known = _known_pipelines(ctx["state"])
    limit = int(options.get("max_len", 20))
    pressed = bool(observation.get("any_slow") or observation.get("infeasible"))

    reviews = []
    for role in POOL:
        proposal = ctx["inputs"].get("proposal_" + role) or {}
        if not proposal.get("active"):
            reviews.append({"role": role, "verdict": "abstained",
                            "reason": proposal.get("reason") or "no proposal",
                            "revision": None})
            continue
        pipeline = list(proposal["pipeline"])
        veto, reason, revision = None, "", None
        if proposal.get("unchanged"):
            veto, reason = "unchanged", "the proposal is the parent pipeline"
        elif not any(command.startswith("if ") for command in pipeline):
            veto, reason = "no_mapping", ("a pipeline without a mapping step measures a "
                                          "different objective, not a cheaper candidate")
        elif len(pipeline) > limit:
            veto = "too_long"
            reason = "%d commands exceeds the group's limit of %d" % (len(pipeline), limit)
            revision = list(rep.normalise(pipeline[:limit]))
        elif tuple(pipeline) in known:
            veto = "already_measured"
            reason = "this exact pipeline has already been measured in this run"
        elif pressed and len(pipeline) > len(parent_pipeline):
            veto = "lengthens_under_pressure"
            reason = ("the analyst reported %s, and this proposal is %d commands longer "
                      "than the parent"
                      % ("an infeasible instance" if observation.get("infeasible")
                         else "a slow instance", len(pipeline) - len(parent_pipeline)))
            trimmed = list(pipeline)
            while len(trimmed) > len(parent_pipeline) and len(trimmed) > 2:
                trimmed.pop()
            candidate = list(rep.normalise(trimmed))
            if tuple(candidate) == tuple(parent_pipeline) and len(candidate) > 2:
                # Trimming an appended addition back to the parent's length is
                # the parent again, which is no alternative at all. Under slow
                # evidence the reviewer's point is that the pipeline is too
                # long, so one step shorter than the parent is the revision it
                # actually means.
                candidate = list(rep.normalise(candidate[:-1]))
            if tuple(candidate) not in known and tuple(candidate) != tuple(parent_pipeline):
                revision = candidate
        if veto is None:
            reviews.append({"role": role, "verdict": "accept",
                            "reason": "within the surface and consistent with the evidence",
                            "revision": None})
        else:
            reviews.append({"role": role, "verdict": "veto", "objection": veto,
                            "reason": reason, "revision": revision})

    accepted = [row["role"] for row in reviews if row["verdict"] == "accept"]
    revised = [row["role"] for row in reviews
               if row["verdict"] == "veto" and row["revision"]]
    return {"critiques": {
        "reviewers": list(roster.get("reviewers") or ()),
        "structure": roster.get("structure"),
        "reviews": reviews, "accepted": accepted, "revised": revised,
        "vetoed": [row["role"] for row in reviews if row["verdict"] == "veto"],
        "abstained": [row["role"] for row in reviews if row["verdict"] == "abstained"],
        "consensus": bool(accepted) and not any(
            row["verdict"] == "veto" for row in reviews),
        "reason": "%d accepted, %d vetoed (%d with a revision), %d abstained"
                  % (len(accepted),
                     len([r for r in reviews if r["verdict"] == "veto"]),
                     len(revised),
                     len([r for r in reviews if r["verdict"] == "abstained"]))}}


# ------------------------------------------------- stage 3: action execution
def executor(ctx):
    """The executor: carry the surviving proposals out in the environment.

    Upstream's third stage executes the agreed action and returns what
    happened. Here the action is a candidate solver program, so executing it
    *is* measuring it -- at the **probe** level, on the training split,
    unbilled, which is the level that exists so that a group can look before it
    spends an attempt.

    It executes an accepted proposal, and a vetoed proposal **only** through
    the reviewer's revision. So a veto has teeth: the original is never
    measured, and what is measured instead is what the reviewer said should be.
    """
    options = ctx["options"]
    critiques = ctx["inputs"]["critiques"]
    level = ctx["levels"][options.get("level", "probe")]
    split = options.get("split") or ctx["splits"]["train"]
    parent = _parent(ctx)
    budget = int(options.get("max_execute", 4))

    queue = []
    for row in critiques["reviews"]:
        role = row["role"]
        proposal = ctx["inputs"].get("proposal_" + role) or {}
        if row["verdict"] == "accept":
            queue.append((role, list(proposal["pipeline"]), list(proposal["moves"]),
                          "accepted"))
        elif row["verdict"] == "veto" and row.get("revision"):
            queue.append((role, list(row["revision"]),
                          [*(proposal.get("moves") or ()), "critic_revision"],
                          "revised after %s" % row.get("objection")))
    queue = queue[:budget]

    seen = _known_pipelines(ctx["state"])
    results = []
    for role, pipeline, moves, origin in queue:
        if tuple(pipeline) in seen:
            results.append({"role": role, "pipeline": pipeline, "moves": moves,
                            "origin": origin, "executed": False,
                            "reason": "already measured in this run"})
            continue
        seen.add(tuple(pipeline))
        staged = ctx["stage_candidate"](
            pipeline=pipeline, parent=parent["genid"], moves=["by:" + role, *moves],
            rationale="%s proposal, %s; group %s"
                      % (role, origin, ",".join(critiques.get("accepted") or ()) or "none"),
            label="mas-r%02d-%s" % (int(ctx["round"]), role))
        result = ctx["bench"].evaluate(staged["solver_dir"], split,
                                       level=level.name, billed=level.billed)
        ctx["record_result"](staged["version_id"], result)
        results.append({"role": role, "pipeline": pipeline, "moves": moves,
                        "origin": origin, "executed": True,
                        "genid": staged["genid"], "version_id": staged["version_id"],
                        "probe_score": result.mean_lut_ratio,
                        "feasible_rate": result.feasible_rate})
    return {"execution": {
        "level": level.name, "billed": bool(level.billed), "split": split,
        "probes": len([row for row in results if row["executed"]]),
        "parent_probe_score": parent.get("probe_score"),
        "results": results,
        "reason": "executed %d of %d queued proposals on the %s split, unbilled"
                  % (len([r for r in results if r["executed"]]), len(queue), split)}}


# ------------------------------- stage 2 closes: the group's single decision
def chair(ctx):
    """The chair: the group's one decision, from what the executor measured.

    * **vertical** -- the designated solver's measured proposal is taken if it
      exists and the executor's measurement did not refute it. The chair falls
      back to the best-measured reviewer proposal when the solver abstained, was
      vetoed without a revision, or proposed something the executor measured as
      infeasible -- and it says which of the three happened.

      The third case is the one that had to be added after a run. In round 11 of
      the seed-23 run the group went vertical under the architect, the executor
      measured the architect's proposal infeasible on the whole training split
      while two reviewers' proposals measured 1.73 and 1.79, and the chair took
      the architect's anyway, because "the solver decides and the reviewers only
      gate" is what upstream's vertical structure says. It spent one of twelve
      billed gate attempts on a candidate the group had already measured as
      infeasible. The reviewers could not stop it: their veto is cast at
      ``critic``, before anything is measured, so nobody was left to object once
      measurement refuted the solver. Measurement therefore stands in for the
      veto the critic could not cast, and only for that: a solver proposal that
      is merely *worse* than a reviewer's still wins, which is the whole point
      of the vertical structure and is asserted separately.
    * **horizontal** -- the best-measured proposal wins, ties broken by the
      role's own accumulated credit and then by name, so the decision is
      reproducible.

    When nothing was measured at all -- every role abstained, or every proposal
    was already known -- upstream's decision-making stage ends without
    consensus and the chair still has to answer. It answers with one seeded
    move on the parent, stamped ``by:chair`` and marked ``forced``, and says in
    the decision that no expert proposal reached it. The loop needs a candidate
    at this position, and a candidate recorded as the chair's own is the honest
    version of that; the alternative -- handing on nothing -- would leave the
    previous round's candidate staged and have the billed gate re-score it.
    """
    roster = ctx["inputs"]["roster"]
    critiques = ctx["inputs"]["critiques"]
    execution = ctx["inputs"]["execution"]
    parent = _parent(ctx)
    measured = [row for row in execution["results"] if row.get("executed")]
    move_credit = {name: value for name, value in (ctx["state"].get("credit") or {}).items()
                   if not str(name).startswith("by:")}

    if not measured:
        rng = _rng(ctx, "chair")
        rows = list(rep.normalise(list(parent["pipeline"]) + [rng.choice(rep.POLISH)]))
        decision = {
            "structure": roster.get("structure"), "solver": roster.get("solver") or "",
            "group": list(roster.get("group") or ()), "chosen": "chair",
            "fallback": "no expert proposal reached the chair", "forced": True,
            "measured": [], "parent_probe_score": execution.get("parent_probe_score"),
            "beat_parent": None, "move_credit_consulted": move_credit,
            "critique": critiques["reason"],
            "reason": "no consensus and nothing measured: " + critiques["reason"]}
        return {"candidate": {
            "pipeline": rows, "parent": parent["genid"],
            "moves": ["by:chair", "chair_forced_polish"],
            "rationale": "agentverse chair forced a move: %s" % critiques["reason"]},
            "decision": decision}

    def rank(row):
        return (float(row["probe_score"]),
                -float((ctx["state"].get("role_feedback", {}).get(row["role"]) or {})
                       .get("mean", 0.0)),
                row["role"])

    best = min(measured, key=rank)
    solver = roster.get("solver") or ""
    fallback = "none"
    refuted: list = []
    if roster.get("structure") == "vertical" and solver:
        own = [row for row in measured if row["role"] == solver]
        refuted = [row for row in own if not _feasible(row)]
        own = [row for row in own if _feasible(row)]
        if own:
            chosen = own[0]
        elif refuted:
            chosen, fallback = best, (
                "the solver %s proposed a candidate the executor measured as "
                "infeasible (feasible_rate %.3f), so the measurement stands in for "
                "the veto the critic could not cast before anything was measured"
                % (solver, float(refuted[0].get("feasible_rate") or 0.0)))
        else:
            chosen, fallback = best, ("the solver %s had no measured proposal" % solver)
    else:
        chosen = best

    scores = {row["role"]: row["probe_score"] for row in measured}
    parent_probe = execution.get("parent_probe_score")
    decision = {
        "structure": roster.get("structure"), "solver": solver,
        "group": list(roster.get("group") or ()),
        "chosen": chosen["role"], "fallback": fallback, "forced": False,
        "solver_refuted": [row["role"] for row in refuted],
        "measured": [{"role": row["role"], "probe_score": row["probe_score"],
                      "feasible_rate": row["feasible_rate"], "origin": row["origin"]}
                     for row in sorted(measured, key=rank)],
        "parent_probe_score": parent_probe,
        "beat_parent": (None if parent_probe is None
                        else bool(float(chosen["probe_score"]) <= float(parent_probe))),
        "move_credit_consulted": move_credit,
        "critique": critiques["reason"],
        "reason": ("%s decision: %s wins with an unbilled probe of %.6f among %s"
                   % (roster.get("structure"), chosen["role"],
                      float(chosen["probe_score"]),
                      ", ".join("%s=%.6f" % item for item in sorted(scores.items()))))}
    rationale = ("agentverse %s group %s; %s proposed %s (%s); reviewers: %s; "
                 "unbilled probes %s; parent probe %s"
                 % (roster.get("structure"), ",".join(decision["group"]),
                    chosen["role"], "+".join(chosen["moves"]) or "none",
                    chosen["origin"], critiques["reason"],
                    ", ".join("%s=%.6f" % item for item in sorted(scores.items())),
                    "none" if parent_probe is None else "%.6f" % float(parent_probe)))
    return {"candidate": {"pipeline": list(chosen["pipeline"]),
                          "parent": parent["genid"],
                          "moves": ["by:" + chosen["role"], *chosen["moves"]],
                          "rationale": rationale},
            "decision": decision}


# --------------------------------------------------------- stage 4: evaluation
def evaluate_group(ctx):
    """The evaluator: per-role credit, and whether the group should change.

    Upstream's fourth stage scores the outcome and feeds the result back into
    recruitment. What it has to decide here is **which role earned the
    improvement**, which is answerable because the chair stamps the author into
    the candidate's moves as ``by:<role>`` -- so the attribution is in
    ``archive.jsonl`` and in the version ledger's note, not reconstructed.

    Credit is the mean certified gate-score improvement over the parent, per
    role, on the billed split -- the number the group is actually judged on.
    The recommendation it writes is the one thing the recruiter cannot work out
    for itself: whether the group has been too small to find anything.
    """
    gate = ctx["inputs"]["gate"]
    # ``rows`` and not ``archive``: the host appends the lap's candidate to the
    # archive *after* the lap, so an evaluator reading the archive at
    # ``experiment->observe`` cannot see the round it is evaluating -- it would
    # always be one round behind, and in a one-round run it would see nothing.
    # ``rows`` holds every staged candidate, and only a certified one can be
    # attributed, so the extra rows the executor staged are excluded by their
    # missing gate score rather than by a filter that has to know about them.
    archive = [row for row in ctx["state"]["rows"].values()
               if row.get("gate_score") is not None]
    by_role: dict[str, list[float]] = {}
    kept: dict[str, int] = {}
    for row in archive:
        role = next((str(move)[3:] for move in (row.get("moves") or ())
                     if str(move).startswith("by:")), "")
        if not role or row.get("gate_score") is None:
            continue
        parent = next((other for other in archive if other["genid"] == row.get("parent")),
                      None)
        if parent is None or parent.get("gate_score") is None:
            continue
        by_role.setdefault(role, []).append(
            float(parent["gate_score"]) - float(row["gate_score"]))
        if row.get("verdict") == "keep":
            kept[role] = kept.get(role, 0) + 1

    feedback = {role: {"mean": round(sum(values) / len(values), 6),
                       "n": len(values), "kept": kept.get(role, 0)}
                for role, values in by_role.items()}
    ctx["state"]["role_feedback"] = feedback

    best = max(feedback.items(), key=lambda item: item[1]["mean"], default=None)
    recommend = "hold"
    if feedback and all(row["kept"] == 0 for row in feedback.values()):
        recommend = "widen"
    elif best is not None and best[1]["mean"] > 0 and best[1]["n"] >= 2:
        recommend = "narrow"
    return {"role_feedback": {
        "verdict": gate.get("verdict"), "gate_reason": gate.get("reason"),
        "per_role": feedback, "recommend": recommend,
        "leader": "" if best is None else best[0],
        "reason": ("credit over %d attributed candidates; recommend %s"
                   % (sum(row["n"] for row in feedback.values()), recommend))}}
