"""A panel: several named model sessions inside one operation.

This is the third kind of "multi-agent" and the only one the platform already
carries, so it is worth saying which two it is **not**.  It is not several
Agent sessions at different positions of one lap -- that is a run with more
than one Agent and more than one thing to bill, and nothing here creates it.
It is not several performers inside one position either:
:class:`~multivac_rsi.loop_structure.Performer` has three values and says it is not
extensible, and three places refuse an unknown one.  What this is is the same
kind of object as :mod:`~multivac_rsi.loop_operations.gepa`,
:mod:`~multivac_rsi.loop_operations.rsihub` and
:mod:`~multivac_rsi.loop_operations.flashrsi` -- one registered algorithm at one
position -- whose inside happens to hold more than one model session.

So the platform needs no change for it, and this module adds none.  What it
uses is the one thing that was missing: ``_MeteredLLM.session(name)``, a second
handle on the **same** budget whose ledger ref is ``llm/<name>``.  One budget
is the point.  A panel of five seats buys no more inference than a single
session does; what it buys is a ledger and a trajectory in which the five can
be told apart, which is the only thing that makes a claim about *what each
session contributed* checkable afterwards.

How a seat becomes legible
--------------------------

Two records, and neither is a summary this operation writes about itself.

*The ledger.*  ``session`` records a ``NOTE`` against ``llm/<name>`` as the
seat opens, and every charge and every provider error from that handle carries
that ref.  When the driver owns the request budget the tokens are charged
there, which the note states (``attributed_here: False``) rather than leaving a
reader to read an empty column as "this seat spent nothing".

*The trajectory.*  **Each seat submits its own probe**, in its own
``evaluate`` call, with a rationale that names it.  The monitor's ``method``
row carries that rationale as ``declared``, so there is one ``event ==
"method"`` row per seat per lap with the seat's name in it.  One batched
submission over all the seats' candidates would measure exactly the same
numbers and would leave a single row that says only "the panel" -- and after
the run, no way to attribute anything.  That is why the probes are N calls and
not one.

Probe before you bill
---------------------

Measured on this platform, on epfl6, with the same model behind both: FlashRSI
reached 1.4278 and RSIHub 1.8077+ (the metric is minimised), and the difference
between them is that FlashRSI measured its population on an unbilled level
before submitting one candidate to the gate.  So this operation does the same,
and it does it in an order that makes the unbilled measurement *useful* rather
than merely cautious: the baseline is probed **first**, and each seat is shown
its own figures -- per instance, via
:func:`~multivac_rsi.loop_operations.part_edit.per_task_lines` -- when it proposes.
A run that declared no unbilled level gets no panel at all; it does not get a
panel that spends the gate on its own search.

What this refuses to guess
--------------------------

**The objective's direction.**  Choosing between the seats is this operation's
own decision, so it has to know whether lower is better.  ``options.metric``
and ``options.objective`` say, and an unstated objective is a refusal, not a
default: ``mean_lut_ratio`` is minimised and accuracy is not, so a default
would be silently wrong on half the tasks -- and wrong in the direction of
reporting a win.

**Who is on the panel.**  ``options.sessions`` is required and needs at least
:data:`MIN_SEATS` entries.  A one-seat panel is a single-session algorithm,
which this repository already has two of and has already measured; it would
produce the same ledger as those with a new name on it.

**Whether the winner is an improvement.**  ``selection.beats_baseline`` is
stated and not acted on.  The candidate goes to the framework's gate at
:data:`~multivac_rsi.loop_structure.FRAMEWORK_OWNED_POSITION` like every other
algorithm's, because what this operation covers is the search, not the verdict.

The seats do not see each other
-------------------------------

Each seat is shown the part as it stands and its own brief, and not the other
seats' proposals.  This is a choice and not an oversight: the claim a panel
makes is about what each session contributed, and a seat that was handed the
others' drafts has contributed something nobody can separate from them.  The
cost is that seats can converge on the same bytes; that is counted
(``duplicate_proposals``) and reported rather than hidden, and a repeat can
never be the selection because the monitor refuses a payload this run already
submitted.
"""

from __future__ import annotations

from typing import Any, Mapping

from multivac_rsi.loop_operations.part_edit import (
    PartEditRefused,
    already_staged,
    ask_for_text,
    declaration_of,
    digest,
    mutable_part,
    part_path,
    per_task_lines,
    read_target,
    remember_staged,
    last_reply,
    require_text,
    stage_candidate,
    strip_markdown_code_fence,
    target_inside,
)

#: Prefix for what a seat stages, relative to the broker's workroot.
SEAT_PREFIX = "panel-seat"

#: What the part as it stands is staged as, so the baseline and the seats are
#: measured the same way.
BASELINE_NAME = "panel-baseline"

#: The two directions an objective can have. There is no third and no default.
OBJECTIVES = ("minimize", "maximize")

#: Fewer seats than this is not a panel. See the module docstring.
MIN_SEATS = 2

#: How much of a seat's reply is kept in the step's own record.
HEAD = 400

PanelRefused = PartEditRefused


def _passes_through(error: BaseException) -> bool:
    """Whether an error ends the lap rather than costing one seat.

    A seat's model call is allowed to fail without ending the panel -- that is
    the whole reason to have several -- but two causes are not a seat's
    failure and must not be absorbed as one. A budget rejection means there is
    no inference left for any seat, so continuing would turn one honest stop
    into N identical ones and then report "every seat failed" as if the seats
    were at fault. A refusing model handle (``NoModelConfigured`` raises
    :class:`~multivac_rsi.loop_runner.LoopRunError` from every attribute) is a
    configuration fault that is identical for every seat, and naming it once is
    the only useful thing to do with it.
    """
    from multivac_rsi.budget import TokenBudgetRejected
    from multivac_rsi.loop_runner import LoopRunError, StopLap

    return isinstance(error, (TokenBudgetRejected, LoopRunError, StopLap))


def _ranking(call: Mapping[str, Any]) -> tuple[str, str]:
    options = call.get("options") or {}
    metric = str(options.get("metric") or "").strip()
    objective = str(options.get("objective") or "").strip().lower()
    if not metric:
        raise PanelRefused(
            "choosing between the seats is this operation's own decision, so "
            "it needs the metric to rank on; set options.metric")
    if objective not in OBJECTIVES:
        raise PanelRefused(
            "the panel will not guess whether lower is better: set "
            "options.objective to " + " or ".join(OBJECTIVES)
            + ". A default would be silently wrong on half the tasks, and "
              "wrong in the direction of reporting a win")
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


def seats(call: Mapping[str, Any]) -> list[dict[str, str]]:
    """Who is on the panel, from ``options.sessions``.

    An entry is a name, or a mapping with ``name`` and an optional ``brief``
    -- the brief being what makes two seats behind one model propose different
    things. Every refusal here is about the ledger: a nameless or ``/``-bearing
    seat has no unambiguous ref, and two seats with one name share a ref, which
    is the one thing several sessions must not do.
    """
    declared = (call.get("options") or {}).get("sessions")
    if not isinstance(declared, (list, tuple)) or not declared:
        raise PanelRefused(
            "this operation is a panel of named model sessions and the run "
            "named none; set options.sessions to at least %d entries, each a "
            "name or {\"name\": ..., \"brief\": ...}" % MIN_SEATS)
    out: list[dict[str, str]] = []
    for entry in declared:
        if isinstance(entry, Mapping):
            name = str(entry.get("name") or "").strip()
            brief = str(entry.get("brief") or "").strip()
        else:
            name, brief = str(entry or "").strip(), ""
        if not name or "/" in name:
            raise PanelRefused(
                "every entry of options.sessions is named and the name carries "
                "no '/': the ledger ref is \"llm/<name>\" and a second "
                "separator would make two sessions' refs ambiguous")
        if any(seat["name"] == name for seat in out):
            raise PanelRefused(
                "two sessions named %r would share one ledger ref, which is "
                "the one thing several sessions must not do" % name)
        out.append({"name": name, "brief": brief})
    if len(out) < MIN_SEATS:
        raise PanelRefused(
            "a panel of one session is a single-session algorithm, and this "
            "repository already has two that are measured -- "
            "multivac_rsi.loop_operations.flashrsi:evolve and "
            "multivac_rsi.loop_operations.rsihub; options.sessions needs at least "
            "%d" % MIN_SEATS)
    return out


def _ask_seat(seat: Mapping[str, Any], handle, *, target: str, current: str,
              figures: list[str], metric: str, objective: str,
              max_tokens: int) -> tuple[str, int]:
    prompt = ["You are %r, one of several independent sessions proposing a "
              "replacement for the same file." % seat["name"],
              "You do not see the other sessions' proposals, and they do not "
              "see yours.",
              "The objective is to %s %s." % (objective, metric)]
    if seat["brief"]:
        prompt += ["", "--- your brief ---", seat["brief"]]
    prompt += figures
    prompt += ["",
               "Return the complete replacement text and nothing else: no "
               "commentary, no code fence, no explanation.",
               "", "--- " + (target or "the file") + " ---", current]
    return ask_for_text(handle, prompt, max_tokens=max_tokens,
                        what="%s's proposal for %s" % (seat["name"],
                                                       target or "the part"))


def deliberate(call: Mapping[str, Any]) -> dict[str, Any]:
    """One lap of a panel: probe the baseline, seat N sessions, probe each, choose.

    Anchored at the change fill and covering observe, change and experiment,
    the same way ``flashrsi.evolve`` does: the baseline measurement and each
    seat's own measurement happen inside this one call, so a configuration
    names the outputs that account for each position it covers rather than
    leaving those positions empty -- where "empty" would mean both *nobody is
    here* and *this is being done from somewhere else*.
    """
    options = call.get("options") or {}
    panel = seats(call)
    metric, objective = _ranking(call)
    max_tokens = int(options.get("max_tokens") or 8000)

    declaration = declaration_of(call)
    part = mutable_part(declaration)
    source = part_path(call, declaration, part)
    target = target_inside(call, source)

    level = _unbilled_level(call)
    if level is None:
        # No panel at all, rather than a panel that spends the billed gate on
        # its own search: measuring before submitting is the one thing this
        # operation is for, and a run that declared no unbilled level cannot.
        return {"panel": {"performed": False, "part": part.name,
                          "seats": [seat["name"] for seat in panel],
                          "reason": "this run declared no unbilled invocation "
                                    "level, so neither the baseline nor any "
                                    "seat could be measured before the gate; "
                                    "declare one in invocation_levels"},
                "probes": {"performed": False},
                "candidate": None, "selection": None}

    current, truncated = read_target(call, source, target)

    # ---- observe. The part as it stands, staged the way a seat's proposal
    # will be and measured on the same unbilled level, so what the seats are
    # compared against is a figure and not an assumption.
    baseline_path = stage_candidate(call, source, target, current, BASELINE_NAME)
    baseline_out = call["evaluate"](
        candidates=[baseline_path], level=level,
        changed_surface=part.role.value,
        rationale="panel baseline: the part as it stands, measured unbilled "
                  "before any seat proposes, so every seat is shown the same "
                  "figures and is ranked against a measured parent")
    baseline_row = next((row for row in (baseline_out.get("candidates") or ())
                         if str(row.get("path")) == baseline_path), {})
    baseline_score = _score_of(baseline_row, metric)
    figures = per_task_lines(baseline_row.get("per_task"), metric=metric)

    # ---- change. One named session per seat, each on the same budget. The
    # ledger ref is recorded here so a trajectory row and a ledger column can
    # be joined afterwards without guessing the naming rule.
    seen = {digest(current), *already_staged(call)}
    records: list[dict[str, Any]] = []
    staged: list[dict[str, Any]] = []
    asks = 0
    for seat in panel:
        row: dict[str, Any] = {"session": seat["name"],
                               "brief": bool(seat["brief"])}
        handle = call["model"].session(seat["name"])
        ref = getattr(handle, "_ref", None)
        if ref:
            row["ledger_ref"] = str(ref)
        try:
            text, asked = _ask_seat(seat, handle, target=target,
                                    current=current, figures=figures,
                                    metric=metric, objective=objective,
                                    max_tokens=max_tokens)
        except Exception as error:  # noqa: BLE001 - one seat, not the panel
            if _passes_through(error):
                raise
            row.update({"proposed": False, "model_calls": 1,
                        "failure": type(error).__name__,
                        "reason": str(error)[:300]})
            records.append(row)
            continue
        asks += asked
        row["model_calls"] = asked
        text = strip_markdown_code_fence(text, target=target or source.name)
        if not (text or "").strip():
            # An empty reply costs this seat and not the others. The lap still
            # refuses below if **every** seat answered nothing, so an
            # exhausted allowance is never mistaken for a panel.
            row.update({"proposed": False, "failure": "empty_reply",
                        "reason": "this session returned no text after a retry"})
            # Counts and stop reason only, so the trajectory row and the
            # refusal below can say why the seat answered nothing.
            reply = last_reply(handle)
            if reply:
                row["reply"] = reply
            records.append(row)
            continue
        name = "%s-%s" % (SEAT_PREFIX, seat["name"])
        stage_candidate(call, source, target, text, name)
        mark = digest(text)
        row.update({"proposed": True, "path": name, "digest": mark,
                    "repeat": mark in seen, "head": text[:HEAD],
                    "bytes": len(text.encode("utf-8"))})
        seen.add(mark)
        records.append(row)
        staged.append(row)

    if not staged:
        raised = [row for row in records
                  if row.get("failure") not in (None, "empty_reply")]
        if raised:
            # An empty reply and a raising driver are two different causes, and
            # require_text's message is about the first one only -- it names
            # the reasoning allowance, which has nothing to do with a provider
            # error. A panel absorbs one seat's failure and not every seat's:
            # N identical failures are one cause, and letting them fall through
            # to "the model returned no text" would report the wrong setting.
            raise PanelRefused(
                "no seat proposed anything, and these did not merely answer "
                "nothing: "
                + "; ".join("%s raised %s (%s)"
                            % (row["session"], row["failure"],
                               str(row.get("reason") or "")[:120])
                            for row in raised))
        # Named by require_text, which is also what says which setting governs
        # it -- there is one message for this cause, not two.
        empty = [row["reply"] for row in records if row.get("reply")]
        require_text("", "any seat's proposal for " + (target or part.name),
                     reply=empty[-1] if empty else None)

    # ---- experiment. One unbilled call **per seat**, which is what gives each
    # seat its own method row in the trajectory. See the module docstring: a
    # batched call would measure the same numbers and attribute nothing.
    probed = 0
    for row in staged:
        try:
            out = call["evaluate"](
                candidates=[row["path"]], level=level,
                changed_surface=part.role.value,
                rationale="panel seat %s: its own proposal, measured unbilled "
                          "on its own submission so this seat's contribution "
                          "is attributable after the run" % row["session"])
        except Exception as error:  # noqa: BLE001 - one seat, not the panel
            if _passes_through(error):
                raise
            row.update({"score": None, "failure": "probe_" + type(error).__name__,
                        "reason": str(error)[:300]})
            continue
        probed += 1
        seat_row = next((item for item in (out.get("candidates") or ())
                         if str(item.get("path")) == row["path"]), {})
        row["score"] = _score_of(seat_row, metric)
        row["billed"] = out.get("billed")

    account = {"performed": True, "part": part.name, "file": target,
               "level": level, "part_role": part.role.value,
               "seats": [seat["name"] for seat in panel],
               "proposed": len(staged), "model_calls": asks,
               "duplicate_proposals": sum(1 for row in staged if row["repeat"]),
               "failed_seats": [row["session"] for row in records
                                if not row.get("proposed")],
               "saw_truncated_text": truncated,
               "baseline_score": baseline_score,
               "baseline_billed": baseline_out.get("billed"),
               "sessions": records}

    ranked = [row for row in staged if row.get("score") is not None]
    probes = {"performed": True, "level": level, "metric": metric,
              "objective": objective, "calls": 1 + probed,
              "baseline_score": baseline_score,
              "measured": len(ranked),
              "scores": [{"session": row["session"], "path": row["path"],
                          "score": row["score"]} for row in ranked]}
    if not ranked:
        probes["reason"] = ("no seat's probe returned %r, so there is nothing "
                            "to choose between" % metric)
        return {"panel": account, "probes": probes,
                "candidate": None, "selection": None}

    ranked.sort(key=lambda row: row["score"], reverse=(objective == "maximize"))
    # A repeat cannot be submitted -- the monitor refuses a payload this run
    # already submitted -- so it cannot be the selection however well it
    # scored, and a panel that converged entirely has nothing to hand forward.
    fresh = [row for row in ranked if not row["repeat"]]
    if not fresh:
        probes["reason"] = ("every seat proposed a payload this run already "
                            "submitted, which the monitor refuses, so there "
                            "is nothing to select")
        return {"panel": account, "probes": probes,
                "candidate": None, "selection": None}
    best = fresh[0]
    remember_staged(call, best["digest"])
    beats = (None if baseline_score is None else
             best["score"] < baseline_score if objective == "minimize" else
             best["score"] > baseline_score)
    return {"panel": account, "probes": probes,
            # A mapping, so the surface this candidate changed travels with it
            # to a framework submission that a task requires it on.
            "candidate": {"path": best["path"],
                          "changed_surface": part.role.value,
                          # Always false here, because a repeat is never
                          # selected above; stated because the framework reads
                          # the field and an absent one would be a silence.
                          "repeats_earlier": False},
            "selection": {"session": best["session"], "path": best["path"],
                          "score": best["score"], "metric": metric,
                          "objective": objective,
                          "baseline_score": baseline_score,
                          "ranking": [{"session": row["session"],
                                       "score": row["score"]}
                                      for row in ranked],
                          # Stated, not acted on: whether this is an
                          # improvement is the framework's gate to decide.
                          "beats_baseline": beats}}


__all__ = ["BASELINE_NAME", "HEAD", "MIN_SEATS", "OBJECTIVES", "PanelRefused",
           "SEAT_PREFIX", "deliberate", "seats"]
