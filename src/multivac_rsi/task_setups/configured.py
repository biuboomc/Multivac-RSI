"""One task lifecycle for every configured benchmark.

Tasks differ only by configuration: pinned sources, Agent-visible material,
workspace seeds, references, the final protocol and a registered evaluation
plugin (multivac_rsi.task_evaluations). The setup never launches research turns or
chooses the Agent's next experiment.

``baseline_before_agent`` evaluates the configured baseline reference
(``evaluation.baseline.reference_id``) after the worker is bound and before the
Agent starts, retrying a failed evaluation up to ``BASELINE_RETRIES`` times; the
Agent then starts with the reference measured. That moment is the run's
startup node (``multivac_rsi.run_nodes``): a run started from it replays the setup
and adopts the node's completed reference instead of evaluating it again.

``overrides`` replaces, for this run, package budget fields, the iteration
stop policy and the access policy.

``iteration_stop`` is this run's Agent iteration budget -- how many candidate
attempts the Agent may complete, and must complete before it may select
(:mod:`multivac_rsi.iteration_stop`). ``stop`` is its older spelling and still
works, because every shipped run config uses it; the two may not both be
given with different values, and the composed authority records which spelling
reached it (``task_spec.extra.agent_iteration_budget.configured_as``). The
spelling mattered: a task package declares this same policy twice, in
``extra.iteration_stop`` and on its evaluation target, and the frozen
``run_intent`` carried both under one word. A launch config that narrowed
aisle_color_4targets_openloop's declared 5-15 attempts to 1-1 updated three of
the four copies, and the fourth -- ``run_intent.evaluation.stop``, still 5-15
-- was read as a second, larger policy the Agent was being given. The run was
launched believing the Agent had 5 to 15 rounds when it had exactly one.
Narrowing is allowed; it is now recorded, in that record and in an
``agent_iteration_budget`` journal row written before the run spends anything. A package budget field is a **hard
ceiling**: this run may tighten it and never raise it, because ``replace``
semantics otherwise let a run configuration hand itself more wall time, more
GPU seconds or more leases than the package allowed -- a ceiling lifted by the
party it constrains. A package that says nothing has every budget field as a
ceiling (v02acc-b4: a patch asking wall_s 999999 of epfl_lut6_synthesis was
accepted while no package declared any). A package whose budget is a template
(``rsi_layer``'s is) says so with ``extra.budget_ceilings``, naming the fields
that do bind -- ``[]`` for none -- so loosening is the package author's
explicit decision and never the default. The access
policy: per-role policy fields (``roles``), the
Agent-requestable roles, the service-only roles, per-role lease images
(``lease_images``; ``framework:<role>/<adapter>`` names an image of the run's
``framework_images`` receipt) and the evaluation metrics/feedback the Agent
sees (``evaluation``). The effective values are part of the frozen run
authority and pass the same checks as package values; a plugin that requires
a package setting (for example service-only training) still rejects the run.

Two waiting limits are overridable here as well, and neither was reachable from
a run configuration before -- only by editing the task package, which is the
wrong place for a number that belongs to one run:

``provisioning_timeout_s`` (how long a lease may spend coming up),
``placement_timeout_s`` (how long it may wait in the scheduler's queue)
    How long a lease may stay PROVISIONING before it is called unusable
    (``multivac_rsi.compute.gateway``). ``0`` disables the deadline. It matters
    because this is the deadline that ends a lease that never becomes usable:
    healthy provisioning here takes 52 to 198 seconds, and the arms that
    produced this setting sat on that condition for 50072.
    ``placement_timeout_s`` is seconds or seconds per lease role
    (``{"default": 1800, "train": 7200}``); a lease that waits past it is
    stopped and the run ends with ``stop: placement_timeout``. A compute
    unit's own ``placement_timeout_s`` (or the run's ``placement`` section's)
    wins over this one, and this one over the site profile's
    (``multivac_rsi.placement``). ``queue_timeout_s`` is its older name, a single
    number for every role, used when ``placement_timeout_s`` is absent.

``lease_ready_retries``
    How many fresh leases replace one that failed before it became READY
    (``PolicyGateway.request_ready``; default 2, ``0`` turns replacement off).
    Such a lease ran nothing and is not billed, so an evaluation simply
    continues on its replacement; each one still counts against the scope's
    ``lease_count``.

``outside_step``
    The policy for a position the platform does not perform
    (``multivac_rsi.human_step``): ``deadline_s`` is how long the lap waits for an
    answer, and ``unreturned`` is what happens when none arrives --
    ``re_ask`` (``re_asks`` more times), ``carry_forward`` unmeasured, or
    ``stop``. ``carry_forward`` is the default because it is what the platform
    already did.

Both land in ``TaskSpec.extra`` under their own key, which is where the gateway
and ``human_step.OutsidePolicy.from_task`` read them, so they are part of the
frozen run authority like every other override here.

Two timing allowances, both calibrated on epfl6 and kept as the defaults,
are per-run numbers here too; a task package may also declare either in its
task spec's ``extra``, and a run's override wins over the package:

``script_evaluation_allowance_s``
    How long a ``script`` operation's lease is held for each evaluation the
    script may ask for (``multivac_rsi.script_lease``; default
    ``EVALUATION_ALLOWANCE_S`` = 3600, sized on one ~22 min EPFL probe
    evaluation). A task whose evaluations take longer needs more, or phase 2
    finds its lease gone.

``evaluation_overhead_s``
    Wall per evaluation for its leases to be provisioned and its checker to
    run, beside the solver time, in the inbound final-evaluation estimate
    (``multivac_rsi.inbound.final_evaluation_need_s``; default
    ``EVALUATION_OVERHEAD_S`` = 120, epfl6's ~35 s per lease, two per shard,
    and a sub-minute checker).

``unselected_fallback`` says what finalization does when the run ends with
scores and no selection. ``none`` is the default and is what the platform did
before: the run reports its best measured attempt as a reason and stops there.
``best_scored`` designates that attempt as the final candidate and runs the
fixed final protocol on it. It falls back on *selection* only -- the held-out
measurement still happens, so a fallback run reports a number measured on the
split a finished run is scored on, never the gate score that picked the
candidate. Of 27 runs that had a score and no selection, 24 ended on
infrastructure after the work was already measured and 3 lost research work.

``handover_triggers`` lists the platform-imposed session endings on which the
Host hands over the gate's best scored attempt without being asked by
``unselected_fallback``. ``operator_finish`` is one of them: an operator asked
the run to end its research (``run_control.finish``), the Agent was asked to
choose a final candidate and did not within the grace in the request, and the
gate's best is handed over for it. It is on by default, because a run that was
asked to finish and then reported nothing is the request not working -- and
because the alternative an operator has is a *stop*, which skips finalization
altogether and so loses the selection and the held-out measurement both. The
other two are clocks and failures rather than people. ``session_time``: the
Agent session ran into its own wall clock (``agent.timeout_s`` less what the
run had already used), usually with a turn killed mid-flight, and so never
reached a selection. It is on by default for the
reason the loop deadline's hand-over is: the platform ended the research, not
the Agent, and handing over what the gate measured is reporting, not choosing
for it. ``[]`` turns every trigger off and restores the earlier
``task_finalization_failed``
ending. ``infrastructure_failure``, also on by default:
evaluator infrastructure ended the run (an evaluation the Host waited on failed
on its leases after ``lease_ready_retries`` fresh ones), which is the platform
ending the research as surely as a clock is. The run still reports ``ok:
false`` with ``stop: infrastructure_failure``; the hand-over only means the
held-out number for what the gate had measured is not lost with it. v02cpu-flashrsi-20261114b ended this way with seven billed, scored
attempts (best 1.4319610123507471 on validation) and reported nothing.

``improvement_objects`` binds each object the task package declares
(``multivac_rsi.improvement_object``) to the root its parts live at, by the same
path references; the Broker then records a version of each at every round and
refuses a candidate that changed a part the declaration holds fixed.

The final evaluation record quotes, beside the scores, what the scores cannot
see: the task package's ``extra.known_gameable_surface``, verbatim, and -- when
the evaluation plugin recorded what identifies each instance -- what every
final candidate carries of the instances the Agent practised on
(:mod:`multivac_rsi.practice_carryover`), written to
``final_evaluation/practice_carryover.json`` (``control/practice_carryover.json``
when the plugin runs its own final) and journalled as
``practice_carryover_scan`` -- and each gate round's candidate the same way,
in ``heval/practice_carryover/<attempt>.json``, with a projection in the
Agent's feedback. Journal rows carry the practice side only; anything about a
held-out instance stays in the report files. Both are reports: neither
changes a score or a selection, and a scan that cannot run is recorded as
such, never raised.

Path references inside options use explicit roots:
  package:<rel>    file inside the selected task package
  source:<name>[/<rel>]  a pinned source declared under ``sources``
  workspace:<rel>  the allocated Agent workspace (references only)
  private:<rel>    Host-private files under run_dir/control/task
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
import hashlib
import json
import re
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import time

from multivac_rsi.config_snapshot import thaw_json
from multivac_rsi import plugin_reference
from multivac_rsi.plugin_reference import needs_package_root
from multivac_rsi.task_evaluation import TaskContext, load_task_evaluation
from multivac_rsi.evaluation_timing import TIMING_ALLOWANCES, check_allowances

_ROOTS = ("package", "source", "workspace", "private")
#: What a run may say about its own access and execution. Appended to, never
#: inserted into: ``_access`` below slices this tuple by index.
_ACCESS = ("roles", "agent_requestable", "service_only_roles", "lease_images", "evaluation",
           "service_execution")
#: Per-run waiting limits. Each is a cap on how long the run waits for
#: something it does not control, so neither is budget (which is what the run
#: may spend) nor access policy (which is what it may ask for), and each lands
#: in ``TaskSpec.extra`` under its own name rather than in a group of its own.
#: ``final_reserve_s`` is the run wall the Agent session leaves unspent for
#: finalization: the session's budget deadline comes that much before the run's,
#: so the fixed final protocol still has budget to measure in.
_LIMITS = ("provisioning_timeout_s", "queue_timeout_s", "placement_timeout_s", "lease_ready_retries", "outside_step",
           "final_reserve_s", "transient_retry_attempts", "transient_retry_total_s", "evaluation_drain_timeout_s",
           *TIMING_ALLOWANCES)
#: Agent session stops that mean a run budget ran out (wall through the
#: session's budget deadline, tokens through the driver), not the Agent's choice.
BUDGET_STOPS = frozenset({"budget_exhausted"})
#: What finalization does when the Agent selected nothing. Not a limit and not
#: access policy: it changes which candidate the fixed final protocol measures,
#: and it is read by ``finalize`` here rather than landing in ``TaskSpec.extra``,
#: because the worker never needs to know it.
_FINALIZATION = ("unselected_fallback", "handover_triggers")
_FALLBACKS = ("none", "best_scored")
#: Session endings the platform imposed on the Agent, on which finalization
#: hands over the gate's best scored attempt (``overrides.handover_triggers``).
#: ``session_time`` is the Agent session's own wall clock;
#: ``infrastructure_failure`` is evaluator infrastructure ending the run (an
#: evaluation the Host waited on failed on its leases after their fresh
#: replacements). ``operator_finish`` is an operator closing the research
#: (``run_control.finish``) on a session that then selected nothing anyway --
#: the clearest case of all, since a person ended it. The loop deadline is not
#: listed: declaring ``loop.deadline`` is already its switch.
#: ``plateau`` is the session's idle bound spent (``multivac_rsi.idle_boundary``):
#: the Agent stopped making progress, was reported, and did not resume.
HANDOVER_TRIGGERS = ("session_time", "infrastructure_failure", "operator_finish", "plateau")
DEFAULT_HANDOVER_TRIGGERS = ("session_time", "infrastructure_failure", "operator_finish", "plateau")
#: The run stop the controller gives an infrastructure ending
#: (``run_config.INFRASTRUCTURE_FAILURE_STOP``).
INFRASTRUCTURE_STOP = "infrastructure_failure"
#: Session stops that end through the ``infrastructure_failure`` trigger: the
#: controller's own abort, and one reference failing the same way at the
#: broker's cap (``eval_broker.REFERENCE_FAILED_STOP``), which ends the
#: session normally rather than aborting the run.
INFRASTRUCTURE_STOPS = (INFRASTRUCTURE_STOP, "reference_failed_repeatedly")
#: The session ending an operator's finish request produces when the Agent did
#: not choose in the grace it was given (``multivac_rsi.run_facts.OPERATOR_FINISH``,
#: ``runner.own_loop``). Not an operator *stop*: that one skips finalization
#: altogether and this one exists so it does not have to.
OPERATOR_FINISH_STOP = "operator_finish"
#: The session ending an idle bound produces (``multivac_rsi.idle_boundary``).
PLATEAU_STOP = "plateau"

#: Session endings a selection the Agent already made **outlives**: the clock,
#: the budget or the operator ran out, and nothing about the run is in doubt.
#: Such a selection stands and is measured like any other, which is what the
#: budget case has said since it was written ("A budget that ended the session
#: after the Agent had selected leaves that selection standing").
#:
#: An allow-set and not "any ending", which is the review's must-fix and the
#: reason is the gate: a run a monitor or a policy stopped for misconduct, a
#: guard stopped, a crash ended, or an operator hard-stopped is **not** a run
#: whose candidate should come back with a held-out number. Those keep today's
#: behaviour, which is to report the ending and measure nothing.
#:
#: ``session_time`` is read from ``stop`` or ``session_stop``, because the runner
#: rewrites a session that completed attempts and selected nothing to
#: ``selection_missing`` and keeps the clock in ``session_stop``. The loop wall
#: deadline and ``infrastructure_failure`` are not names in here: the first is a
#: shape (:func:`_loop_wall_deadline`) and the second is allowed only where the
#: run's own ``handover_triggers`` name it, both asked through
#: :meth:`ConfiguredTaskSetup._selection_outlives`.
#:
#: Deliberately **not** in the set, and named so the absence is a decision
#: rather than an oversight: ``max_turns``, ``wall_time`` and
#: ``process_timeout``. They are limits like the two above and the same argument
#: may well hold for them, but no run has been measured ending that way with a
#: selection in hand, and widening an allow-set is not a thing to do unmeasured.
#: ``plateau`` is not in it either, and cannot need to be: the idle count stops
#: once anything is selected (``BaseLayerAction._idle``), so no plateau ends a
#: session with a selection in hand.
SELECTION_OUTLIVES_STOPS = frozenset({OPERATOR_FINISH_STOP, "session_time"})
#: The one ending under which a clock in another field is read as the ending.
#: ``runner.main`` moves the session's own stop into ``session_stop`` and writes
#: this one when the session completed attempts and the gate it read held no
#: selection; ``ok`` there already requires one of six names, so this rewrite is
#: the only shape in which a clock reaches finalization without being the
#: ``stop``. Outside it, ``session_stop`` and ``loop.stopped`` are not asked at
#: all: a run a monitor, a guard or an operator's hard stop ended can carry a
#: clock in either field, and reading it would measure exactly the ending this
#: set refuses.
CLOCK_REWRITE_STOP = "selection_missing"
#: The session's own ending when the Agent selected: what it reports when it
#: answers an operator's finish promptly, instead of ``operator_finish``. On its
#: own it says nothing about a finish -- a selection under it is only measured
#: when the broker is holding the operator's request as well.
AGENT_SELECTED_STOP = "selected"
#: ``fallback.trigger`` when ``unselected_fallback: best_scored`` designated the
#: gate's best for an Agent that stopped without selecting -- the Host chose.
#: Runs before 2026-11-19 recorded ``agent_stopped_without_selecting``, which
#: is now the ending of the opposite case: nothing was designated.
UNSELECTED_FALLBACK_TRIGGER = "unselected_fallback"
from multivac_rsi.monitoring.runtime import (  # noqa: E402 -- beside the other stops
    AGENT_STOPPED_NO_ATTEMPT_COMPLETED, AGENT_STOPPED_WITHOUT_CANDIDATE, AGENT_STOPPED_WITHOUT_SELECTING)
#: The run's stop when a session-time hand-over was measured: distinct from
#: ``selected`` (the Agent chose) and from ``loop_wall_deadline``.
SESSION_HANDOVER_STOP = "session_handover"
#: The run's stop when a plateau hand-over was measured (``run_config._plateau_handover_completed``):
#: ok, with the session's own ``plateau`` kept as ``agent_stop``.
PLATEAU_HANDOVER_STOP = "plateau_handover"
_FRAMEWORK = "framework:"
BASELINE_RETRIES = 2


def declared_goal_directions(package) -> dict:
    """Each metric's direction as the task package declares its goals: ``{id: direction}``.

    Read from ``extra.evaluation_goals`` -- what the package says better means,
    and what the Agent is shown. A metric two targets declare differently is
    left out rather than guessed.
    """
    extra = getattr(getattr(package, "task_spec", None), "extra", None)
    goals = extra.get("evaluation_goals") if isinstance(extra, Mapping) else None
    seen: dict = {}
    for target in (goals or {}).get("targets", ()) if isinstance(goals, Mapping) else ():
        for metric in target.get("metrics", ()) if isinstance(target, Mapping) else ():
            if isinstance(metric, Mapping) and metric.get("direction") in ("minimize", "maximize"):
                seen.setdefault(str(metric.get("id")), set()).add(metric["direction"])
    return {name: next(iter(found)) for name, found in seen.items() if len(found) == 1}


def plugin_ranks_against_pool(plugin) -> bool:
    """Whether an evaluation plugin's primary score is a property of the pool (its ``ranks_against_pool()``)."""
    ranks = getattr(plugin, "ranks_against_pool", None)
    return bool(callable(ranks) and ranks() is True)


def _effective_stop(package, overrides):
    """The iteration stop the run will hold the Agent to: the override, else the package's.

    The same order ``prepare_package`` applies: ``overrides.stop`` (either
    spelling) replaces the package's ``extra.iteration_stop``, which falls back
    to its run intent's.
    """
    raw = overrides.get("iteration_stop") or overrides.get("stop")
    if raw is not None:
        return {"stop": raw}
    from multivac_rsi.iteration_stop import budget_mapping
    extra = getattr(getattr(package, "task_spec", None), "extra", None) or {}
    declared = (thaw_json(extra.get("iteration_stop"))
                or budget_mapping(thaw_json(extra.get("run_intent")) or {}, label="package run intent iteration budget")
                or thaw_json(getattr(getattr(getattr(package, "host", None), "run_intent", None), "stop", None)))
    return {"stop": declared} if declared else {}


def refuse_a_raised_idle_bound(package, overrides) -> None:
    """A run may tighten the package's idle bound, never loosen or remove it.

    ``iteration_stop.idle`` (``multivac_rsi.iteration_stop.IdleBound``) is how
    long a session that stopped making progress may go on. Where the package
    sets one -- by naming it, or by being a no-target ``score`` policy, which
    carries the default -- a run override's own stop must keep every field at
    or below it, and must keep one. The generic budget-ceiling check does not
    look inside the stop, so this one does, by name, at the launch check.
    """
    from multivac_rsi.iteration_stop import IterationStop
    raw = (overrides or {}).get("iteration_stop") or (overrides or {}).get("stop")
    if raw is None:
        return
    declared = _effective_stop(package, {}).get("stop")
    if not isinstance(declared, Mapping):
        return
    bound = IterationStop.from_mapping(declared).idle_bound()
    if bound is None:
        return
    chosen = IterationStop.from_mapping(raw).idle_bound()
    if chosen is None:
        raise ValueError(
            "overrides.stop removes the package's idle bound (iteration_stop.idle "
            f"{bound.to_dict()}); a run may lower its turns, seconds or boundaries, not remove it. A numeric "
            "target, attempts or wall_time stop carries no default bound: name an idle block "
            "(iteration_stop.idle: turns, seconds, boundaries) to keep one")
    from multivac_rsi.iteration_stop import ON_EXHAUSTED
    raised = [name for name in ("turns", "seconds", "boundaries") if getattr(chosen, name) > getattr(bound, name)]
    if ON_EXHAUSTED.index(chosen.on_exhausted) > ON_EXHAUSTED.index(bound.on_exhausted):
        # ``end`` stops sooner than ``escalate``: a run may not turn a package's
        # end into an escalation it did not ask for.
        raised.append("on_exhausted")
    if raised:
        raise ValueError(
            "overrides.stop raises the package's idle bound: " + ", ".join(
                f"{name} {getattr(chosen, name)!s} > {getattr(bound, name)!s}" for name in raised)
            + "; a run may only tighten it (on_exhausted: end is tighter than escalate)")


def refuse_a_numeric_target_on_a_pool_score(plugin, overrides) -> None:
    """A numeric ``score`` stop names no fixed achievement when the score is pool-relative.

    The same number means something else once the pool has grown, so it is
    refused at the launch check, before anything is leased. ``"none"``,
    ``attempts`` and ``wall_time`` stay allowed.
    """
    if not plugin_ranks_against_pool(plugin):
        return
    from multivac_rsi.iteration_stop import IterationStop
    raw = overrides.get("iteration_stop") or overrides.get("stop")
    if raw is None:
        return
    stop = IterationStop.from_mapping(raw)
    if stop.mode == "score" and stop.threshold is not None:
        raise ValueError(
            "a score stop with threshold %g on a pool-relative primary metric: the at-submit score is"
            " measured against a pool that grows, so no number names the same achievement twice."
            ' Use "threshold": "none" (the operator finishes), or an attempts or wall_time stop'
            % stop.threshold)


def refuse_contradicting_directions(directions, package, *, label) -> None:
    """Refuse an evaluation target that points a metric the other way from the package's goal.

    The broker reads the *target's* direction (``EvalBroker._public_goals``) for
    the stop, ``improved`` and the best-scored order. A plugin that wrote
    "minimize" for a metric its package declares "maximize" turned all three
    round, and nothing compared the two: the official TASR26 package ran that
    way, its first attempt tying the baseline, which hid it. Only metrics both
    sides name are compared.
    """
    declared = declared_goal_directions(package)
    wrong = sorted((name, direction, declared[name]) for name, direction in dict(directions or {}).items()
                   if name in declared and direction in ("minimize", "maximize") and direction != declared[name])
    if wrong:
        raise ValueError(
            label + " points " + "; ".join("%s %s where the task package declares %s" % item for item in wrong)
            + ": the broker would judge the stop, an improvement and the best attempt the wrong way round")


def _role_names(raw, label):
    from multivac_rsi.compute.lease import Role
    if not isinstance(raw, (list, tuple)) or any(not isinstance(name, str) for name in raw) or len(set(raw)) != len(raw):
        raise ValueError(label + " must be a list of distinct role names")
    for name in raw:
        Role(name)
    return list(raw)


def _check_access(overrides):
    from dataclasses import fields
    from multivac_rsi.compute.lease import Role
    from multivac_rsi.spec import RolePolicySpec
    names = {f.name for f in fields(RolePolicySpec)}
    for role, policy in dict(overrides.get("roles", {})).items():
        Role(role)
        _keys(dict(policy), names, "overrides.roles." + role)
    for key in ("agent_requestable", "service_only_roles"):
        if key in overrides:
            _role_names(overrides[key], "overrides." + key)
    for role, image in dict(overrides.get("lease_images", {})).items():
        Role(role)
        if not isinstance(image, str) or not image or any(c.isspace() for c in image):
            raise ValueError("overrides.lease_images values must be image references")
        if image.startswith(_FRAMEWORK) and image[len(_FRAMEWORK):].count("/") != 1:
            raise ValueError("framework image references are framework:<role>/<adapter>")
    if "service_execution" in overrides:
        # Checked here, where the configuration is read, rather than left to
        # the first Host: the rules are the policy's own, so the same
        # configuration is refused for the same reason whichever path reaches
        # it, and an operator sees it before a run starts rather than after.
        from multivac_rsi.service_execution import ServiceExecutionPolicy
        policies = thaw_json(overrides["service_execution"])
        if not isinstance(policies, dict) or not policies or set(policies) - {"train", "infer"}:
            raise ValueError("overrides.service_execution declares policies for train, infer or both")
        for role, body in policies.items():
            if not isinstance(body, dict):
                raise ValueError("overrides.service_execution." + role + " must be an object")
            ServiceExecutionPolicy(**_keys(dict(body), ("mode", "poll_interval_s", "ready_timeout_s"),
                                           "overrides.service_execution." + role))
    if "evaluation" in overrides:
        evaluation = _keys(dict(overrides["evaluation"]),
                           ("metrics", "feedback", "evaluator_env"), "overrides.evaluation")
        _check_evaluator_env(evaluation.get("evaluator_env"))
        from multivac_rsi.eval_config import FEEDBACKS
        if evaluation.get("feedback", "aggregate") not in FEEDBACKS:
            raise ValueError("overrides.evaluation.feedback must be one of "
                             + ", ".join(sorted(FEEDBACKS)))
        goals = evaluation.get("metrics", [])
        if not isinstance(goals, (list, tuple)) or any(not isinstance(goal, dict) or not goal.get("id") for goal in goals):
            raise ValueError("overrides.evaluation.metrics must list metric goals with an id")


#: Environment names a configuration may not set for an evaluator work unit.
#: ``evaluator_env`` lives in a config fragment, which is a tracked file, and
#: the one thing that must never be written into one is a credential. A
#: credential that an evaluator needs has a declared field for it -- the
#: evaluators that take one read ``api_key_env``, which names a variable rather
#: than carrying a value -- so there is no legitimate use for one here.
_CREDENTIAL_SUBSTRINGS = ("API_KEY", "APIKEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")


def _check_evaluator_env(env):
    """Refuse an evaluator environment this run cannot mean, before it starts.

    ``overrides.evaluation.evaluator_env`` is how a run configuration gives the
    evaluator's work unit its environment, and the case it exists for is
    outbound network access: a leased unit on a deployment like this one sets no
    proxy variables of its own, so a library that has to reach an endpoint needs
    the proxy *named in configuration* rather than compiled into an adapter. The
    value is a site value -- ``examples/config_fragments/evaluation_web_access.json``
    writes ``REPLACE_WITH_EGRESS_PROXY`` and ``scripts/launch_example.py``
    substitutes the site profile's ``egress_proxy`` across the bound
    configuration -- so no deployment's proxy address is in any tracked file,
    and nothing here knows what software answers at it.

    It is deliberately not restricted to proxy variables. An evaluator's
    environment is the evaluator's business, and a list of permitted names here
    would be this function guessing at libraries it has never seen. What it does
    refuse is a credential, because a tracked file is the wrong place for one.
    """
    if env is None:
        return
    if not isinstance(env, dict):
        raise ValueError("overrides.evaluation.evaluator_env must be an object")
    for name, value in env.items():
        if not isinstance(name, str) or not name or any(c.isspace() for c in name):
            raise ValueError("overrides.evaluation.evaluator_env names must be nonempty strings"
                             " without whitespace")
        if not isinstance(value, str):
            raise ValueError("overrides.evaluation.evaluator_env values must be strings")
        if any(part in name.upper() for part in _CREDENTIAL_SUBSTRINGS):
            raise ValueError("overrides.evaluation.evaluator_env must not carry a credential ("
                             + name + "): a config fragment is a tracked file, and an evaluator"
                             " that needs one names the variable it reads instead")


def _check_limits(overrides):
    """Refuse a waiting limit the run cannot mean, before the run starts.

    Both of these are read far from here -- one by the gateway when a lease is
    provisioned, one by the outside desk when a lap waits -- and a run that
    only finds out there is no such key as ``deadline`` when a person has
    already been asked to deploy something has found out too late.
    """
    for name in ("provisioning_timeout_s", "queue_timeout_s"):
        if name in overrides:
            value = overrides[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                raise ValueError("overrides." + name + " must be a non-negative number"
                                 " of seconds, or 0 to disable the deadline")
    if "placement_timeout_s" in overrides:
        from multivac_rsi.placement import parse_placement_timeout
        parse_placement_timeout(overrides["placement_timeout_s"], "overrides.placement_timeout_s")
    if "lease_ready_retries" in overrides:
        value = overrides["lease_ready_retries"]
        if type(value) is not int or not 0 <= value <= 10:
            raise ValueError("overrides.lease_ready_retries must be an integer from 0 to 10")
    check_allowances(overrides, "overrides")
    if "final_reserve_s" in overrides:
        value = overrides["final_reserve_s"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise ValueError("overrides.final_reserve_s must be a non-negative number of seconds")
    if "outside_step" in overrides:
        from multivac_rsi.human_step import POLICY_KEYS, OutsidePolicy
        try:
            raw = dict(overrides["outside_step"])
        except (TypeError, ValueError) as error:
            raise ValueError("overrides.outside_step must be an object") from error
        OutsidePolicy.from_mapping(_keys(raw, POLICY_KEYS, "overrides.outside_step"))


def _check_finalization(overrides):
    """Refuse a fallback choice the run cannot mean, before the run starts.

    This one is read only at the very end of a run, so a typo in it would
    otherwise surface after the compute is spent -- which is the same failure
    the run would have been configured to avoid.
    """
    if "unselected_fallback" in overrides:
        choice = overrides["unselected_fallback"]
        if choice not in _FALLBACKS:
            raise ValueError("overrides.unselected_fallback must be one of "
                             + ", ".join(_FALLBACKS))
    if "handover_triggers" in overrides:
        triggers = overrides["handover_triggers"]
        if (not isinstance(triggers, (list, tuple)) or len(set(map(str, triggers))) != len(triggers)
                or any(not isinstance(item, str) or item not in HANDOVER_TRIGGERS for item in triggers)):
            raise ValueError("overrides.handover_triggers must be a list of distinct triggers from "
                             + ", ".join(HANDOVER_TRIGGERS) + " (or [] for none)")


def _session_wall_clock(report):
    """Whether the Agent session's own wall clock ended it ("session_time").

    The runner reports it as ``stop`` when the session ended there, and keeps
    it as ``session_stop`` when it then rewrote ``stop`` -- ``selection_missing``
    for a session that had completed attempts and no selection, which is how
    v02cpu-flashrsi-20261114b reported a codex turn killed at the session's
    remaining 15108 s.
    """
    for key in ("stop", "session_stop"):
        if report.get(key) == "session_time":
            return "session_time"
    return None


def _one_iteration_budget(overrides):
    """Normalise this run's Agent iteration budget onto one key, and say which was used.

    ``overrides.iteration_stop`` is the name of the thing being set -- the
    Agent's own iteration budget. ``overrides.stop`` is the spelling every
    shipped run configuration uses and the one that shares a word with the
    evaluation target's copy of the same policy, so it keeps working and is
    recorded as what it was: a launch config that narrowed a package's declared
    budget 5x to 15x left no trace of having done so but the composed
    ``authority.json`` (aisle-color4targets-smoke-20261118a).

    Both keys, differing, is refused: a configuration that asks for two budgets
    has no reading the platform may pick for it.
    """
    from multivac_rsi.iteration_stop import BUDGET_KEY, BUDGET_KEY_LEGACY, budget_mapping
    if BUDGET_KEY not in overrides and BUDGET_KEY_LEGACY not in overrides:
        return overrides
    budget = budget_mapping(overrides, label="overrides iteration budget")
    spelling = BUDGET_KEY if BUDGET_KEY in overrides else "overrides." + BUDGET_KEY_LEGACY
    out = {key: value for key, value in overrides.items() if key != BUDGET_KEY}
    # One internal key from here on, so every propagation site reads one place.
    out[BUDGET_KEY_LEGACY] = budget
    out["_iteration_budget_configured_as"] = ("overrides." + BUDGET_KEY
                                              if spelling == BUDGET_KEY else spelling)
    return out


def _keys(raw, allowed, label):
    if not isinstance(raw, dict):
        raise ValueError(label + " must be an object")
    unknown = {key for key in set(raw) - set(allowed) if not key.startswith("_iteration_budget")}
    if unknown:
        raise ValueError(label + " has unknown fields: " + ", ".join(sorted(unknown)))
    return raw


def _relative(text, label):
    path = PurePosixPath(text)
    if not text or path.is_absolute() or ".." in path.parts or "\\" in text:
        raise ValueError(label + " must be a relative path inside its root")
    return path


def _split_ref(ref, label, roots=_ROOTS):
    root, sep, rest = str(ref).partition(":")
    if not sep or root not in roots:
        raise ValueError(label + " must start with one of " + ", ".join(r + ":" for r in roots))
    inner = rest.partition("/")[2] if root == "source" else rest
    if inner or root == "package":
        _relative(inner, label)
    return root, rest


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _budget_ceiling(field, value):
    """One comparable number per budget field (``multivac_rsi.spec.budget_bound``)."""
    from multivac_rsi.spec import budget_bound
    return budget_bound(field, value)


def declared_budget_ceilings(spec):
    """The budget fields of this task package that a run may only tighten.

    Saying nothing makes every budget field a ceiling. A package lists the
    fields that bind in ``extra.budget_ceilings`` -- ``[]`` for a budget that is
    only a template -- and the fields it leaves out keep replace semantics.
    """
    from dataclasses import fields as _fields
    from multivac_rsi.spec import BudgetSpec
    declared = (spec.extra or {}).get("budget_ceilings")
    known = {f.name for f in _fields(BudgetSpec)}
    if declared is None:
        return frozenset(known)
    if isinstance(declared, str) or not isinstance(declared, (list, tuple, set, frozenset)):
        raise ValueError("task package extra.budget_ceilings must be a list of budget field names")
    unknown = sorted(name for name in declared if name not in known)
    if unknown:
        raise ValueError("task package extra.budget_ceilings names no budget field: "
                         + ", ".join(unknown))
    return frozenset(declared)


def _tighten_only_budget(packaged, overrides, ceilings):
    """Refuse an ``overrides.budget`` field that raises a declared ceiling.

    Only the fields the task package declared are judged; the rest replace as
    before. Checked where both numbers exist -- the package's value and the one
    this run asks for -- since ``__init__`` sees the override without a package
    and can only say the values are non-negative.
    """
    refused = []
    for field in sorted(set(overrides) & set(ceilings)):
        asked, allowed = overrides[field], getattr(packaged, field)
        if _budget_ceiling(field, asked) > _budget_ceiling(field, allowed):
            refused.append("%s: the task package allows %r and this run asks for %r"
                           % (field, allowed, asked))
    if refused:
        from multivac_rsi.launch_readiness import LaunchRefusal
        raise LaunchRefusal(
            "overrides.budget may only tighten a ceiling the task package declared, "
            "never raise it -- " + "; ".join(refused)
            + ". Raising one is a change to the task package (its task_spec budget, or "
              "extra.budget_ceilings to make that field a template rather than a ceiling)")


def _agent_stopped(report) -> bool:
    """Whether the Agent ended its own session.

    ``stop: agent``, or the runner's ``selection_missing`` laid over it: the
    own loop reports an Agent that stopped with completed attempts and no
    selection as ``selection_missing`` (no ``session_stop``), and the runner
    rewrites an Agent stop without a selection to it, keeping ``session_stop:
    agent``.
    """
    stop = report.get("stop")
    return stop == "agent" or (stop == "selection_missing" and report.get("session_stop") in (None, "agent"))


def _loop_wall_deadline(report):
    """Whether the loop's own record says its wall deadline ended it.

    Read off ``report["loop"]["stopped"]``, which ``run_from_config`` already
    puts on the report, so the deadline travels to finalization as the loop's
    own statement and not as a second channel invented here.
    """
    from multivac_rsi.loop_host import WALL_DEADLINE
    loop = report.get("loop")
    if not isinstance(loop, Mapping):
        return None
    return WALL_DEADLINE if str(loop.get("stopped") or "") == WALL_DEADLINE else None


def _copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        shutil.copytree(source, destination, ignore=shutil.ignore_patterns(".cache"))
    else:
        shutil.copy2(source, destination)


def _evaluation_runtime_context(host):
    """The Host-only context an evaluation that leases its own compute is given.

    The same one ``Host.from_task_package`` gives the workspace-evaluation
    setup: the Host's ungated compute client, its artifact store and journal.
    Built here too, because this setup opens its sessions itself -- and until
    it did, a target asking for the ``compute`` transport could not run under
    it at all, while the probe session was handed the plugin's ``TaskContext``.
    """
    from multivac_rsi.adapters import ArtifactStoreAdapter, ComputeClientAdapter
    from multivac_rsi.evaluation_runtime import EvaluationRuntimeContext
    return EvaluationRuntimeContext(compute=ComputeClientAdapter(host.host_compute()),
                                    artifacts=ArtifactStoreAdapter(host.artifacts),
                                    journal=host.trajectory_journal(), run_dir=host.run_dir)


def plugin_inventory(plugin, context, inventory: dict) -> dict:
    """The plugin's last word on the Agent's inventory (``inventory(context, inventory)``), if it has one."""
    hook = getattr(plugin, "inventory", None)
    return dict(hook(context, inventory)) if callable(hook) else inventory


def plugin_opening_brief(plugin, context, package_brief: str, parts: list) -> list:
    """The plugin's last word on the opening brief's parts, if it has one."""
    hook = getattr(plugin, "opening_brief", None)
    return list(hook(context, package_brief, list(parts))) if callable(hook) else parts


def _receipt_label(label: str, repeat: int) -> str:
    """Where one measurement of ``label`` leaves its receipt (``DesignatedCandidate.receipt_label``)."""
    return label if repeat == 1 else "%s.repeat-%d" % (label, repeat)


def receipt_round_validity(answer) -> dict | None:
    """An evaluator's own verdict on whether a measured round may be read, from its receipt.

    An evaluator that judges a completed round to have measured nothing a
    decision may read says so in ``metadata["round_validity"]`` as
    ``{"valid": bool, "reasons": [...]}`` (the OSWorld weights evaluator does,
    and then writes no gain). The final protocol carries that verdict to
    promotion, which stops on it by name instead of raising for the metric the
    evaluator left out. None when the receipt carries no verdict or cannot be
    read: no verdict is inferred from scores.
    """
    directory = (answer or {}).get("receipt_dir") if isinstance(answer, Mapping) else None
    if not directory:
        return None
    try:
        receipt = json.loads((Path(str(directory)) / "receipt.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    metadata = receipt.get("metadata") if isinstance(receipt, Mapping) else None
    verdict = metadata.get("round_validity") if isinstance(metadata, Mapping) else None
    if not isinstance(verdict, Mapping) or not isinstance(verdict.get("valid"), bool):
        return None
    reasons = verdict.get("reasons")
    return {"valid": verdict["valid"], "reasons": [str(item) for item in reasons] if isinstance(reasons, list) else []}


def _mean_metrics(rounds) -> dict:
    """One scalar per metric over repeated measurements of one label.

    Selection, promotion and ``promotion.require`` read one number per metric,
    and with ``final.repeats`` that number is the mean of the repeats. Every
    repeat has to report the metric: a mean over the repeats that happen to
    report it is a number from a different set of measurements than the one
    beside it, and nothing in the result would say so. A non-numeric value is
    carried from the repeats (they all have it), because a mean of it would be
    an invention.
    """
    out: dict = {}
    for name in dict.fromkeys(name for row in rounds for name in row):
        missing = [index for index, row in enumerate(rounds, 1) if name not in row]
        if missing:
            raise ValueError(
                "%r was reported by %d of %d repeats, not by repeat %s; a mean over only the "
                "repeats that report a metric compares a different set of measurements"
                % (name, len(rounds) - len(missing), len(rounds),
                   ", ".join(str(index) for index in missing)))
        values = [row[name] for row in rounds]
        numbers = [float(value) for value in values
                   if isinstance(value, (int, float)) and not isinstance(value, bool)]
        out[name] = sum(numbers) / len(numbers) if len(numbers) == len(values) and numbers else values[0]
    return out


def _metric_spread(rounds) -> dict:
    """What the repeats of one label did, per metric: mean, range and count.

    Beside the mean, never inside it. A reader that only sees the mean cannot
    tell a harness difference from evaluator noise, which is the reason to
    repeat a measurement at all.
    """
    out: dict = {}
    for name in dict.fromkeys(name for row in rounds for name in row):
        numbers = [float(row[name]) for row in rounds if isinstance(row.get(name), (int, float))
                   and not isinstance(row.get(name), bool)]
        if not numbers:
            continue
        out[name] = {"mean": sum(numbers) / len(numbers), "min": min(numbers),
                     "max": max(numbers), "range": max(numbers) - min(numbers), "n": len(numbers)}
    return out


#: Fields of a pool entry that stay on the Host. They say where on the Host's
#: disk an attempt's receipts are: a rule that ranks a candidate against the
#: other attempts has to read them, and nothing a run reports has any use for
#: the path. Dropped where the designated candidate is built, so neither the
#: journal note nor the report nor anything derived from them can carry it --
#: including a rule that hands one back.
_HOST_ONLY_FIELDS = ("evaluation_run_dir",)


class ConfiguredTaskSetup:
    evaluation_binding = "worker_ready"
    finalization_phases = ("final",)

    def __init__(self, *, evaluation, sources=None, agent=None, workspace=None, references=None,
                 final=None, probe=None, research_services=(),
                 staging_prefix="/workspace/mount_space", overrides=None,
                 baseline_before_agent=False, improvement_objects=None,
                 invocation_levels=None, monitor_rules=None, actions=None):
        # ``training_sequence_bound`` is the platform's, not the plugin's: options
        # become the factory's keyword arguments, so a bound declared in there
        # would have to be a parameter of every evaluation plugin.
        _keys(evaluation, ("plugin", "options", "training_sequence_bound"), "evaluation")
        if type(baseline_before_agent) is not bool:
            raise ValueError("baseline_before_agent must be a boolean")
        self.baseline_before_agent = baseline_before_agent
        self.overrides = _keys(dict(overrides or {}),
                               ("budget", "stop", "iteration_stop", *_ACCESS, *_LIMITS, *_FINALIZATION),
                               "overrides")
        self.overrides = _one_iteration_budget(self.overrides)
        _check_access(self.overrides)
        _check_limits(self.overrides)
        _check_finalization(self.overrides)
        self.framework_images = None
        if "budget" in self.overrides:
            from dataclasses import fields
            from multivac_rsi.spec import BudgetSpec
            budget = _keys(dict(self.overrides["budget"]), {f.name for f in fields(BudgetSpec)}, "overrides.budget")
            if any(value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0)
                   for value in budget.values()):
                raise ValueError("overrides.budget values must be non-negative numbers")
        if "stop" in self.overrides:
            from multivac_rsi.iteration_stop import IterationStop
            IterationStop.from_mapping(self.overrides["stop"])
        self.sources_config = {name: _keys(spec, ("path", "git_commit", "files"), "sources." + name)
                               for name, spec in dict(sources or {}).items()}
        if any("/" in name or not name for name in self.sources_config):
            raise ValueError("source names must be non-empty and contain no '/'")
        self.agent_config = _keys(dict(agent or {}), ("brief", "inventory", "files", "package_brief", "observations"),
                                  "agent")
        if not isinstance(self.agent_config.get("package_brief", True), bool):
            raise ValueError("agent.package_brief must be a boolean")
        if self.agent_config.get("package_brief") is False and not self.agent_config.get("brief"):
            raise ValueError("agent.package_brief=false requires a configured agent.brief")
        self.workspace_config = _keys(dict(workspace or {}), ("seed", "writable"), "workspace")
        self.references_config = {name: _keys(spec, ("from", "as"), "references." + name)
                                  for name, spec in dict(references or {}).items()}
        # Where each improvement object the package declares has its parts. The
        # package says what the object is; only the run knows where it landed.
        self.object_roots = {str(name): ref for name, ref in dict(improvement_objects or {}).items()}
        for name, ref in self.object_roots.items():
            _split_ref(ref, "improvement_objects." + name)
        # Monitor rules this run contributes beside the task package's own.
        # Only the user and an algorithm may declare one from here: the task's
        # rules come from its package and the platform's from the platform, so
        # a run config claiming either would be a file naming its own author.
        self.monitor_sources = tuple(
            (name, spec) for name, spec in dict(monitor_rules or {}).items())
        for name, spec in self.monitor_sources:
            if name not in {"user", "algorithm"}:
                raise ValueError("monitor_rules may be declared here by 'user' or 'algorithm'; "
                                 f"{name!r} cannot -- the task's rules come from its package "
                                 "and the platform's from the platform")
            if isinstance(spec, str):
                _split_ref(spec, "monitor_rules." + name)
            elif not isinstance(spec, dict):
                raise ValueError(f"monitor_rules.{name} is a path reference or a rules object")
        # Invocation levels this run performs besides the billed gate score
        # (``multivac_rsi.eval_levels``). Declaring none is every run before this.
        from multivac_rsi.eval_levels import load_invocation_level
        self.invocation_levels = tuple(load_invocation_level(row)
                                       for row in tuple(invocation_levels or ()))
        self.final_config = (_keys(dict(final), ("candidates", "target", "report", "report_targets",
                                                 "repeats"), "final")
                             if final is not None else None)
        repeats = (self.final_config or {}).get("repeats", 1)
        if isinstance(repeats, bool) or not isinstance(repeats, int) or not 1 <= repeats <= 32:
            raise ValueError("final.repeats must be an integer from 1 to 32")
        # Further held-out sets measured on the same final candidates and
        # reported beside the final metrics, never in them: what selection and
        # promotion read is ``metrics``, so a report target cannot steer either.
        for name, overlay in dict((self.final_config or {}).get("report_targets") or {}).items():
            if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", name):
                raise ValueError("final.report_targets keys are short lower-case names")
            if not isinstance(overlay, Mapping) or not overlay:
                raise ValueError("final.report_targets.%s overlays the run's evaluation target" % name)
        # A second, unbilled set for the levels that name it. Shaped exactly
        # like ``final``: an overlay on the run's own evaluation target, which
        # is how the one other second-set session in this file is configured.
        # ``set`` is the name a level puts in ``evaluates``.
        self.probe_config = _keys(dict(probe), ("set", "target"), "probe") if probe is not None else None
        if self.probe_config is not None:
            if not str(self.probe_config.get("set") or "").strip():
                raise ValueError("probe.set names the set a level's 'evaluates' refers to")
            if not dict(self.probe_config.get("target") or {}):
                raise ValueError(
                    "probe.target selects the second set; an empty overlay would open a "
                    "second session on the set this run already evaluates")
            named = {level.evaluates for level in self.invocation_levels if level.evaluates}
            if named != {str(self.probe_config["set"]).strip()}:
                raise ValueError(
                    "probe.set is %r but the invocation levels are scored on %s; a set "
                    "nothing names is a session nothing calls"
                    % (str(self.probe_config["set"]).strip(),
                       ", ".join(sorted(repr(one) for one in named)) or "this run's own set"))
        self.required_research_services = tuple(research_services)
        self.staging_prefix = staging_prefix
        for item in self.agent_config.get("brief", ()):
            _split_ref(item, "agent.brief", ("package",))
        for destination, ref in self.agent_config.get("files", {}).items():
            _relative(destination, "agent.files destination")
            _split_ref(ref, "agent.files source", ("package", "source", "private"))
        # Image observations are declared by the package (``multivac_rsi.observations``);
        # a run only chooses each stepped channel's history inside the package's
        # ceiling and names the material that must stay sealed from the Agent.
        observations = _keys(dict(self.agent_config.get("observations") or {}), ("sealed", "history"),
                             "agent.observations")
        if not isinstance(observations.get("sealed", []), (list, tuple)):
            raise ValueError("agent.observations.sealed lists path references")
        for ref in observations.get("sealed", ()):
            _split_ref(ref, "agent.observations.sealed", ("package", "source", "private"))
        if not isinstance(observations.get("history", {}), Mapping):
            raise ValueError("agent.observations.history maps channel ids to keep_last")
        for seed in self.workspace_config.get("seed", ()):
            _keys(seed, ("from", "to", "generation", "verify", "mode", "file_mode",
                         "materialize"), "workspace.seed")
            if seed.get("materialize", "copy") not in {"copy", "link"}:
                raise ValueError("workspace.seed materialize is copy or link")
            if seed.get("materialize") == "link" and not seed.get("generation"):
                # Only a weight tree is big enough to be worth the inode
                # sharing, and only that path knows how to refuse a writable one.
                raise ValueError("workspace.seed materialize link belongs to a generation seed")
            _relative(seed["to"], "workspace.seed.to")
            _split_ref(seed["from"], "workspace.seed.from", ("package", "source", "private"))
            if seed.get("verify") not in (None, "training_model"):
                raise ValueError("workspace.seed.verify supports only training_model")
        self.writable = []
        for entry in self.workspace_config.get("writable", ()):
            entry = {"path": entry} if isinstance(entry, str) else _keys(dict(entry), ("path", "mode"), "workspace.writable")
            _relative(entry["path"], "workspace.writable")
            self.writable.append((entry["path"], int(str(entry.get("mode", "777")), 8)))
        for name, spec in self.references_config.items():
            _split_ref(spec["from"], "references." + name)
            if "as" in spec:
                _relative(spec["as"], "references." + name + ".as")
        if self.final_config is not None:
            candidates = self.final_config.get("candidates", ["selected"])
            if not candidates or any(label != "selected" and label not in self.references_config for label in candidates):
                raise ValueError("final.candidates must name selected or declared references")
            if any(".repeat-" in str(label) for label in candidates):
                # ``label.repeat-k`` is where repeat k of ``label`` keeps its
                # receipt, so a label spelled that way would share a directory
                # with another label's measurement.
                raise ValueError("final.candidates labels cannot contain '.repeat-': that is where a "
                                 "repeated measurement of another label keeps its receipt")
        self.evaluation_config = dict(evaluation)
        self._plugin = None
        if not needs_package_root(evaluation["plugin"]):
            # An installed or importable plugin still fails here, at launch.
            self._plugin = load_task_evaluation(evaluation["plugin"], evaluation.get("options", {}))
        if actions is not None and not isinstance(actions, Mapping):
            raise ValueError("actions must be a mapping of action names to {plugin, options?}")
        self.actions_config = {}
        self._action_factories = {}
        self._task_actions = None
        for name, spec in dict(actions or {}).items():
            if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", name):
                raise ValueError(f"actions.{name!r} must be a lower-case safe identifier")
            if not isinstance(spec, Mapping):
                raise ValueError(f"actions.{name} must be an object")
            checked = _keys(dict(spec), ("plugin", "options"), "actions." + name)
            plugin_ref = checked.get("plugin")
            if not isinstance(plugin_ref, str) or not plugin_ref.strip():
                raise ValueError(f"actions.{name}.plugin must be a non-empty string")
            options = checked.get("options", {})
            if not isinstance(options, Mapping):
                raise ValueError(f"actions.{name}.options must be a mapping")
            plugin_ref = plugin_ref.strip()
            self.actions_config[name] = {"plugin": plugin_ref, "options": thaw_json(options)}
            if not needs_package_root(self._action_selection(name, plugin_ref)):
                self._action_factories[name] = self._load_action_factory(name, plugin_ref)
        self.context = None
        self.registry = self.broker = self.workspace = None
        #: The run's resolved ``multivac_rsi.observation.ObservationPlan``, bound by the
        #: controller (``bind_observation``); None when a caller never binds one,
        #: and then the package's declaration is resolved here exactly as before.
        self.observation_plan = None
        self.reference_paths = {}
        self.capability_check = None
        #: The Host-only ``EvaluationRuntimeContext`` every session this setup
        #: opens is given, so an adapter whose target asks for the ``compute``
        #: transport (``evaluator_runtime.execution``) can take its lease.
        self.runtime_context = None
        self.training = None
        self._resolver = None

    @property
    def plugin(self):
        """The evaluation plugin, once there is somewhere to have loaded it from."""
        if self._plugin is None:
            raise ValueError("the evaluation plugin is in the task package; the run must"
                             " bind the package root before using it")
        return self._plugin

    @plugin.setter
    def plugin(self, value):
        self._plugin = value

    @staticmethod
    def _action_selection(name: str, plugin_ref: str) -> str:
        if "=" in plugin_ref:
            return plugin_ref
        if plugin_ref.startswith("package:") or ":" in plugin_ref:
            return f"{name} = {plugin_ref}"
        return plugin_ref

    def _load_action_factory(self, name: str, plugin_ref: str, *, package_root=None):
        selection = self._action_selection(name, plugin_ref)
        entry, = plugin_reference.resolve("multivac_rsi.task_actions", (selection,),
                                          package_root=package_root,
                                          missing="task action plugin is not registered")
        factory = entry.load()
        if not callable(factory):
            raise TypeError(f"task action plugin {plugin_ref!r} for {name!r} must load a callable factory")
        return factory

    def bind_package_root(self, root):
        """Load an evaluation plugin whose code the task package itself carries.

        A ``package:`` reference cannot be resolved when this setup is built,
        because the setup is built from its own options and the package root is
        the run's. The run calls this before any plugin hook.
        """
        self._package_root = root
        if self._plugin is None:
            self._plugin = load_task_evaluation(
                self.evaluation_config["plugin"], self.evaluation_config.get("options", {}),
                package_root=root)
        for name, spec in self.actions_config.items():
            if name not in self._action_factories and needs_package_root(
                    self._action_selection(name, spec["plugin"])):
                self._action_factories[name] = self._load_action_factory(name, spec["plugin"], package_root=root)
        return self._plugin

    def configure_compute(self, resolver):
        self._resolver = resolver
        hook = getattr(self.plugin, "configure_compute", None)
        if hook is not None:
            hook(resolver)

    def validate_backend(self, backend):
        hook = getattr(self.plugin, "validate_backend", None)
        if hook is not None:
            hook(backend)

    def validate_research_configuration(self, configuration):
        self.training = thaw_json(configuration.training) if configuration.training else None
        receipt = getattr(configuration, "framework_images", None)
        self.framework_images = thaw_json(receipt) if receipt else None
        for seed in self.workspace_config.get("seed", ()):
            if seed.get("verify") != "training_model":
                continue
            if not self.training:
                raise ValueError("workspace seed verification requires a training configuration")
            if self.context is not None:
                self._check_training_source(seed)

    def _check_training_source(self, seed):
        if self.training and Path(self.training["model"]["path"]).resolve() != self._resolve(seed["from"]).resolve():
            raise ValueError("workspace seed and training must select the same initial model source")

    # Path resolution -----------------------------------------------------

    def _resolve(self, ref):
        root, rest = _split_ref(ref, "path reference")
        if root == "package":
            base = Path(self.context.package.root)
        elif root == "source":
            name, _, rest = rest.partition("/")
            if name not in self.context.sources:
                raise ValueError("unknown source: " + name)
            base = self.context.sources[name]
        elif root == "workspace":
            if self.workspace is None:
                raise ValueError("workspace references resolve only after worker binding")
            base = self.workspace
        else:
            base = self.context.private_dir
        if not rest:
            return base
        path = (base / _relative(rest, ref).as_posix()).resolve()
        if not path.is_relative_to(base.resolve()):
            raise ValueError("path reference escapes its root: " + ref)
        return path

    def _verify_sources(self):
        sources = {}
        for name, spec in self.sources_config.items():
            path = Path(spec["path"]).resolve()
            if not path.exists():
                raise ValueError("configured source is missing: " + name)
            if "git_commit" in spec:
                commit = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                                        check=True, capture_output=True, text=True).stdout.strip()
                if commit != spec["git_commit"]:
                    raise ValueError("source " + name + " differs from its pinned commit")
            for rel, expected in dict(spec.get("files", {})).items():
                target = (path / _relative(rel, "sources.files").as_posix())
                if not target.is_file() or _sha256(target) != expected:
                    raise ValueError("source " + name + " file differs from its pinned digest: " + rel)
            sources[name] = path
        return sources

    # Lifecycle -------------------------------------------------------------

    def prepare_package(self, package):
        from multivac_rsi.run_intent import from_mapping
        self.context = TaskContext(package=package, sources=self._verify_sources(),
                                   observation_plan=getattr(self, "observation_plan", None),
                                   source_pins=thaw_json(self.sources_config),
                                   compute_resolver=self._resolver, training=self.training)
        for seed in self.workspace_config.get("seed", ()):
            if seed.get("verify") == "training_model":
                self._check_training_source(seed)
        package = self._override(package)
        self.context.package = package
        fields = dict(self.plugin.prepare(self.context))
        self._check_prepared_candidate_kind(fields)
        refuse_contradicting_directions(
            {str(m.get("id")): m.get("direction") for m in fields.get("metrics", ()) if isinstance(m, Mapping)},
            package, label="evaluation plugin %r's prepared target" % self.evaluation_config["plugin"])
        raw = package.host.run_intent.to_dict()
        raw["evaluation"].update(fields)
        if "stop" in self.overrides:
            from multivac_rsi.iteration_stop import BUDGET_KEY
            budget = thaw_json(self.overrides["stop"])
            raw.pop(BUDGET_KEY, None)
            raw["stop"] = budget
            if isinstance(raw["evaluation"].get("stop"), Mapping) or "stop" in raw["evaluation"]:
                # The evaluation target's copy of the *same* policy. Leaving it
                # at the package value is what made one budget look like two:
                # aisle-color4targets-smoke-20261118a froze
                # ``run_intent.stop`` {1,1} beside ``run_intent.evaluation.stop``
                # {5,15}, and the second was read as a 5-15 round window the
                # Agent was being given. Every shipped package writes these two
                # with identical values; an override now keeps them that way.
                raw["evaluation"]["stop"] = dict(budget)
        if "candidate_kind" in fields and "candidate_kind" in raw:
            raw["candidate_kind"] = fields["candidate_kind"]
        intent = from_mapping(raw)
        package = replace(package, host=replace(package.host, run_intent=intent),
                          agent=replace(package.agent, run_intent=intent.agent_projection()))
        adapt = getattr(self.plugin, "adapt_package", None)
        if adapt is not None:
            package = adapt(self.context, package)
        self.context.package = package
        # The targets are final now and nothing is leased yet: a backend that
        # would refuse one refuses it here, not when its session opens.
        self.capability_check = self.evaluation_capability_check(package, prepared=True)
        return package

    def _check_prepared_candidate_kind(self, fields) -> None:
        """Refuse a ``prepare`` whose candidate kind is not the one it declared.

        The launch check decides the training handoff -- that this run's
        training produces what the gate scores -- on the kind the plugin
        *declares* its prepare will set (``evaluation_fields``, read through
        ``multivac_rsi.evaluation_preflight.declared_fields``), because before
        ``prepare`` runs there is nothing else to read. ``prepare`` then sets
        the real one, and nothing compared the two: a plugin that contradicts
        its own declaration turned that check into a statement about a kind the
        run does not score, and the run found out at its gate, after training.

        Compared here rather than at the gate because this is the first moment
        both values exist and nothing has been leased yet.
        """
        from multivac_rsi.evaluation_preflight import declared_fields
        declared = declared_fields(self.plugin).get("candidate_kind")
        prepared = dict(fields or {}).get("candidate_kind")
        if declared and prepared and declared != prepared:
            raise ValueError(
                "evaluation plugin %r declares candidate_kind %r and its prepare set %r: the launch"
                " check reads the declaration to decide that this run's training produces what the"
                " gate scores, so that check was decided about a kind this run does not score"
                % (self.evaluation_config["plugin"], declared, prepared))

    def _ranks_against_pool(self) -> bool:
        return plugin_ranks_against_pool(getattr(self, "_plugin", None))

    def _bind_pool_order(self, broker):
        """Give the broker the plugin's pool order and ceiling check, when the plugin has them.

        Under a score that is a property of the pool, recorded numbers are not
        comparable across attempts (``EvalBroker.pool_ranker``). Any plugin may
        declare ``reference_at_ceiling``; it is a report, never a refusal.
        """
        if self._ranks_against_pool() and callable(getattr(self._plugin, "rank_pool", None)):
            broker.pool_ranker = self._plugin.rank_pool
        ceiling = getattr(self._plugin, "reference_at_ceiling", None)
        if callable(ceiling):
            broker.reference_ceiling = ceiling

    def evaluation_capability_check(self, package, *, prepared):
        """Check every target this run will open a session on against the plugin's declared backend.

        ``prepared`` is True once ``prepare_package`` has run: the targets are
        then the ones the sessions will be given. Before that (``--check-plugins``)
        the package's target is taken with this run's feedback override and the
        capability fields the plugin declares its ``prepare`` sets
        (``multivac_rsi.evaluation_preflight``). Either way nothing is leased yet.
        """
        from multivac_rsi.evaluation_preflight import check_targets, run_targets
        if getattr(self.plugin, "selection_free", False) is True:
            return {"checked": [], "unchecked": [], "skipped": "the plugin scores nothing"}
        refuse_a_numeric_target_on_a_pool_score(self.plugin, _effective_stop(package, getattr(self, "overrides", None) or {}))
        refuse_a_raised_idle_bound(package, getattr(self, "overrides", None) or {})
        declared = getattr(self.plugin, "metric_directions", None)
        if callable(declared):
            refuse_contradicting_directions(
                dict(declared()), package,
                label="evaluation plugin %r's declared metric directions" % self.evaluation_config["plugin"])
        evaluation = self.gate_target(package, prepared=prepared)
        targets = run_targets(evaluation, final_config=self.final_config, probe_config=self.probe_config)
        return check_targets(targets, self.plugin, label="evaluation plugin " + repr(self.evaluation_config["plugin"]))

    def gate_target(self, package, *, prepared):
        """The gate session's evaluation target, as far as it is known now.

        Prepared, it is the package's target as ``prepare_package`` left it.
        Before that (``--check-plugins``) it is the package's target with this
        run's feedback override and the capability fields the plugin declares
        its ``prepare`` sets (``multivac_rsi.evaluation_preflight``) -- among them
        the ``candidate_kind`` the gate scores, which is what the launch check
        compares with what the run's training produces.
        """
        from multivac_rsi.evaluation_preflight import declared_fields
        evaluation = thaw_json(package.host.run_intent.evaluation)
        if not prepared:
            # Of this run's overrides only the feedback mode is a capability
            # field (``_override``); the others need bindings made at launch.
            asked = dict(thaw_json(self.overrides.get("evaluation") or {}))
            if "feedback" in asked:
                evaluation["feedback"] = asked["feedback"]
            evaluation.update(declared_fields(self.plugin))
        return evaluation

    def _override(self, package):
        from multivac_rsi.run_intent import from_mapping
        from multivac_rsi.task_package import _agent_task_blob, _budget_summary
        spec = package.task_spec
        if "budget" in self.overrides:
            asked = thaw_json(self.overrides["budget"])
            if not getattr(self, "budget_carved_by_parent", False):
                # A layered child's budget is the parent's carve, bounded by the
                # parent's budget it is charged to; v02bfix-a3-20261113a's child
                # (wall_s 259200 over a 172800 package) was refused otherwise.
                _tighten_only_budget(spec.budget, asked, declared_budget_ceilings(spec))
            spec = replace(spec, budget=replace(spec.budget, **asked))
        # What the task package asked for, read before any override replaces it.
        # ``extra.iteration_stop`` is the package's own declaration;
        # ``run_intent`` is the Agent's projection of the same policy, under
        # either spelling, and the run intent itself is the last resort.
        from multivac_rsi.iteration_stop import budget_mapping
        declared = (thaw_json(spec.extra.get("iteration_stop"))
                    or budget_mapping(thaw_json(spec.extra.get("run_intent")) or {},
                                      label="package run intent iteration budget")
                    or thaw_json(package.host.run_intent.stop))
        if "stop" in self.overrides:
            spec = replace(spec, extra={**spec.extra, "iteration_stop": thaw_json(self.overrides["stop"])})
        # What the Agent actually gets, what its package asked for, and which
        # layer won -- frozen into the authority beside the budget itself, so
        # the narrowing cannot be invisible the way it was.
        from multivac_rsi.iteration_stop import budget_record
        self.iteration_budget = budget_record(
            thaw_json(spec.extra.get("iteration_stop")) or thaw_json(package.host.run_intent.stop),
            declared,
            configured_as=(self.overrides.get("_iteration_budget_configured_as", "overrides.stop")
                           if "stop" in self.overrides else "task package"))
        spec = replace(spec, extra={**spec.extra, "agent_iteration_budget": self.iteration_budget})
        for key in _LIMITS:
            if key in self.overrides:
                spec = replace(spec, extra={**spec.extra, key: thaw_json(self.overrides[key])})
        if ("stop" in self.overrides or "evaluation" in self.overrides) and spec.extra.get("evaluation_goals"):
            spec = replace(spec, extra={**spec.extra, "evaluation_goals": self._goals(spec.extra["evaluation_goals"])})
        spec = self.access_overrides(spec)
        host = replace(package.host, task_spec=spec)
        agent = replace(package.agent, task=_agent_task_blob(spec.agent_view()), budget_summary=_budget_summary(spec))
        if "evaluation" in self.overrides:
            raw = host.run_intent.to_dict()
            evaluation = raw["evaluation"]
            goals = [dict(goal) for goal in evaluation.get("metrics", ())]
            for goal in thaw_json(self.overrides["evaluation"].get("metrics", [])):
                known = next((item for item in goals if item.get("id") == goal["id"]), None)
                if known is None:
                    goals.append(goal)
                else:
                    known.update(goal)
            evaluation["metrics"] = goals
            if "feedback" in self.overrides["evaluation"]:
                evaluation["feedback"] = self.overrides["evaluation"]["feedback"]
            extra_env = thaw_json(self.overrides["evaluation"].get("evaluator_env", {}))
            if extra_env:
                # Merged into, not over: the package's own environment is what
                # makes the evaluator work at all (offline flags, interpreter
                # paths), and a run adds to it. The run wins on a shared name,
                # because the run is the later decision.
                runtime = dict(evaluation.get("evaluator_runtime") or {})
                runtime["env"] = {**dict(runtime.get("env") or {}), **extra_env}
                evaluation["evaluator_runtime"] = runtime
            intent = from_mapping(raw)
            host = replace(host, run_intent=intent)
            agent = replace(agent, run_intent=intent.agent_projection())
        if agent.evaluation_goals and ("stop" in self.overrides or "evaluation" in self.overrides):
            agent = replace(agent, evaluation_goals=self._goals(agent.evaluation_goals))
        return replace(package, host=host, agent=agent)

    def _goals(self, goals):
        """The Agent's evaluation goals with this run's stop and metric overrides (package values otherwise)."""
        goals = thaw_json(goals)
        evaluation = thaw_json(self.overrides.get("evaluation", {}))
        for target in goals.get("targets", ()):
            if "stop" in self.overrides:
                target["stop"] = thaw_json(self.overrides["stop"])
            metrics = [dict(metric) for metric in target.get("metrics", ())]
            for goal in evaluation.get("metrics", ()):
                known = next((item for item in metrics if item.get("id") == goal["id"]), None)
                if known is None:
                    metrics.append(dict(goal))
                else:
                    known.update(goal)
            target["metrics"] = metrics
            if "feedback" in evaluation:
                target["feedback"] = evaluation["feedback"]
        return goals

    def access_overrides(self, spec, *, lease_images=True):
        """``spec`` with this run's access overrides applied: what the Agent may ask for.

        The roles, which of them the Agent may request, the service-only
        routes and the role images. Separate from :meth:`_override` so the
        launch check reads the same thing a run will have -- a run that gives
        its Agent a GPU role, or takes one away, decides that here, and
        reading the package's own table instead got both directions wrong.

        ``lease_images`` is for that caller: a ``framework:`` role image names
        an image this run probes at launch, so resolving one before the launch
        has probed anything refuses a configuration that is fine
        (val_gpqa_two_inference_libraries). The launch check asks without it,
        because a role's image is not what it came to read.
        """
        from multivac_rsi.spec import TaskSpec
        # ``service_execution`` is applied for either caller: it takes no
        # lease and names no image, it only says how a service's command is
        # carried, and the launch check has to read the mode the run will
        # really use.
        keys = (*(_ACCESS[:4] if lease_images else _ACCESS[:3]), "service_execution")
        if not any(key in self.overrides for key in keys):
            return spec
        raw = spec.to_dict()
        for role, policy in thaw_json(self.overrides.get("roles", {})).items():
            raw["roles"][role] = {**raw["roles"][role], **policy}
        if "agent_requestable" in self.overrides:
            raw["agent_requestable"] = thaw_json(self.overrides["agent_requestable"])
        if "service_only_roles" in self.overrides:
            raw["extra"]["service_only_roles"] = thaw_json(self.overrides["service_only_roles"])
        if "service_execution" in self.overrides:
            # Merged per role rather than replacing the block: a package that
            # declares a role's ``ready_timeout_s`` and a run that declares
            # its ``mode`` are answering different questions, and a replacing
            # override would silently drop a two-day readiness window on a
            # package that has one (rsibench_aime_self27b declares exactly
            # that and no mode). The run's own keys win.
            declared = {role: dict(policy) for role, policy
                        in thaw_json(raw["extra"].get("service_execution", {}) or {}).items()}
            for role, policy in thaw_json(self.overrides["service_execution"]).items():
                declared[role] = {**declared.get(role, {}), **dict(policy)}
            raw["extra"]["service_execution"] = declared
        if lease_images and "lease_images" in self.overrides:
            raw["extra"]["lease_images"] = {**dict(raw["extra"].get("lease_images", {})), **self._lease_images()}
        return TaskSpec.from_dict(raw)

    def _lease_images(self):
        """Configured role images; framework references name a probed image of this run."""
        images = {}
        for role, image in thaw_json(self.overrides["lease_images"]).items():
            if image.startswith(_FRAMEWORK):
                selected, adapter = image[len(_FRAMEWORK):].split("/")
                entries = [item for item in (self.framework_images or {}).get("images", ())
                           if item.get("role") == selected and item.get("adapter") == adapter]
                if len(entries) != 1:
                    raise ValueError("framework image reference has no single entry in the run's framework_images: " + image)
                image = entries[0]["image"]
            images[role] = image
        return images

    def access_summary(self, package):
        """What the Agent may request in this run, by role (no Host paths)."""
        spec = package.task_spec
        service_only = set(spec.extra.get("service_only_roles", ()))
        images = dict(spec.extra.get("lease_images", {}))
        return {role.value: {"route": "service" if role.value in service_only else "direct",
                             "max_gpu": spec.roles[role].max_gpu, "session": spec.roles[role].allow_session,
                             "direct_ssh": spec.roles[role].direct_ssh,
                             **({"image": images[role.value]} if role.value in images else {})}
                for role in sorted(spec.agent_requestable, key=lambda role: role.value)}

    def restore_package(self, package, run_dir):
        """Re-derive the protocol and require the retained evaluator identity."""
        if getattr(self.plugin, "supports_resume", False) is not True:
            raise ValueError("selected task evaluation plugin does not support restoration")
        prepared = self.prepare_package(package)
        authority = json.loads((Path(run_dir) / "control/authority.json").read_text(encoding="utf-8"))
        saved = authority["configuration"]["run_intent"]["evaluation"]["evaluator_runtime"]["fingerprint"]
        if prepared.host.run_intent.evaluation["evaluator_runtime"]["fingerprint"] != saved:
            raise ValueError("evaluator version differs from the retained run")
        return prepared

    def prepare_agent(self, host, package):
        self.context.host, self.context.package = host, package
        self.context.private_dir = host.run_dir / "control/task"
        self.context.private_dir.mkdir(parents=True)
        self.context.resume = False
        # Which distribution the evaluation came from, and the digest of its
        # package: no evaluation is the platform's, so the run records whose it ran.
        from multivac_rsi.task_evaluation import evaluation_provenance
        journal = getattr(host, "trajectory_journal", None)
        if journal is not None:
            journal().append("evaluation_plugin_provenance", **evaluation_provenance(
                self.evaluation_config["plugin"], package_root=getattr(self, "_package_root", None)))
            # The Agent's iteration budget, said out loud at launch. Narrowing a
            # package's declared budget is allowed and now recorded: this row is
            # where an operator reading the trajectory from the top learns that
            # this run gives one attempt where the package asked for five to
            # fifteen, before the run has spent anything.
            budget = getattr(self, "iteration_budget", None) or {}
            if budget:
                journal().append("agent_iteration_budget",
                    ok=not budget.get("narrowed"),
                    configured_as=budget.get("configured_as"),
                    effective=budget.get("effective"),
                    package_declared=budget.get("package_declared"),
                    differs_from_package=budget.get("differs_from_package"),
                    narrowed=budget.get("narrowed"),
                    reason=budget.get("note"),
                    means=budget.get("means"))
        freeze = getattr(self.plugin, "freeze", None)
        facts = dict(freeze(self.context) or {}) if freeze is not None else {}
        stage = host.run_dir / "agent_stage"
        rsi = stage / ".rsi"
        rsi.mkdir(parents=True)
        for destination, ref in self.agent_config.get("files", {}).items():
            _copy(self._resolve(ref), stage / destination)
        hook = getattr(self.plugin, "stage", None)
        if hook is not None:
            hook(self.context, stage)
        observed, observes_channels = self._index_observations(package, stage)
        if observed is not None:
            facts["observations"] = observed
        inventory = {"package_id": package.agent.package_id, **thaw_json(self.agent_config.get("inventory", {})), **facts}
        inventory.setdefault("iteration_stop", thaw_json(package.host.run_intent.stop))
        if any(key in self.overrides for key in _ACCESS):
            inventory.setdefault("compute_access", self.access_summary(package))
        required = list(package.host.monitor_rules.required_submission_fields)
        if required:
            inventory.setdefault("required_submission_fields", required)
        inventory = plugin_inventory(self.plugin, self.context, inventory)
        (rsi / "inventory.json").write_text(json.dumps(inventory, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (rsi / "run_intent.json").write_text(json.dumps(package.host.run_intent.agent_projection(), indent=2) + "\n",
                                             encoding="utf-8")
        # A run config that selects a different research mode of the package
        # replaces the package's own opening brief with its configured one.
        parts = [package.agent.opening_brief.rstrip()] if self.agent_config.get("package_brief", True) else []
        parts += [self._resolve(ref).read_text(encoding="utf-8").rstrip() for ref in self.agent_config.get("brief", ())]
        parts = plugin_opening_brief(self.plugin, self.context, package.agent.opening_brief, parts)
        if observes_channels:
            # The Agent observes declared channels, so it may derive its own
            # (``multivac_rsi.observation.derived``); a capability nobody mentions is
            # one nobody uses. What to derive is the Agent's own decision.
            # Keyed on there being a channel, not on the inventory fact: a run
            # whose Agent declines its only channel still records the sealed
            # sweep, and telling that Agent it may derive channels would
            # describe a capability built on observations it does not receive.
            from multivac_rsi.observation.derived import brief_line
            parts.append(brief_line())
        (rsi / "opening_brief.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")
        if self.actions_config:
            self._bind_task_actions(host)
        return stage

    def _bind_task_actions(self, host):
        from multivac_rsi.task_actions import TaskActionRegistry
        bound = {}
        registry = None
        try:
            for name, spec in self.actions_config.items():
                factory = self._action_factories.get(name)
                if factory is None:
                    raise ValueError(
                        "task action %s plugin is in the task package; the run must bind the package root before using it"
                        % name)
                bound[name] = factory(host=host, setup=self, **dict(spec.get("options") or {}))
            registry = TaskActionRegistry(bound)
            host.bind_task_actions(registry)
        except Exception:
            if registry is not None:
                try:
                    registry.close()
                except Exception:
                    pass
            else:
                for action in bound.values():
                    close = getattr(action, "close", None)
                    if callable(close):
                        try:
                            close()
                        except Exception:
                            pass
            raise
        self._task_actions = registry
        return registry

    def bind_observation(self, plan):
        """Take the run's resolved observation plan (``multivac_rsi.observation``)."""
        self.observation_plan = plan
        if getattr(self, "context", None) is not None:
            self.context.observation_plan = plan

    def bind_derived_observation(self, host, spec=None):
        """Bind the run's derived observation channels once its workspace is bound.

        The Agent Gate's ``observation.*`` operations, and in a layer stack the
        link the layer above sends ``define_channel`` patches through. Nothing
        when the Agent observes no declared channel. Transforms run in the
        run's script leases; their model calls, when a definition declares
        any, go through the Agent's own metered driver (``spec``).
        """
        from multivac_rsi.observation import OUTER_AGENT, sealed_digests
        from multivac_rsi.observation.derived import DerivedChannels, ObservationAction
        from multivac_rsi.script_lease import for_host
        plan = getattr(self, "observation_plan", None)
        if plan is None or not plan.declared or not plan.channels(OUTER_AGENT):
            return None
        configured = thaw_json(self.agent_config.get("observations") or {})
        sealed = sealed_digests(self._resolve(ref) for ref in configured.get("sealed", ()))
        driver, transport = getattr(spec, "driver", None), getattr(spec, "driver_transport", None)
        session = None
        if driver is not None and transport:
            from multivac_rsi.driver_transport import configured_model_client

            def session():
                return configured_model_client(host, driver, transport)
        link = getattr(host, "layer_link", None)
        derived = DerivedChannels(run_dir=host.run_dir, plan=plan, stage=host.run_dir / "agent_stage",
                                  workspace=getattr(self, "workspace", None), sealed=sealed, scripts=for_host(host),
                                  model_session=session, journal=host.trajectory_journal(),
                                  layer_index=getattr(link, "index", None))
        broker = host.evaluation_session()

        def round_source():
            if broker is None:
                return None
            return int((broker.iteration_status() or {}).get("completed_attempts") or 0)
        host.bind_observation_action(ObservationAction(derived, round_source=round_source))
        if callable(getattr(link, "attach_observation", None)):
            link.attach_observation(derived)
        return derived

    def _stamp_observation(self, broker):
        # getattr: a setup restored or assembled without __init__ has bound no plan.
        plan = getattr(self, "observation_plan", None)
        if broker is not None and plan is not None and plan.feeds_evaluation():
            broker.observation = plan.receipt_stamp()

    def _index_observations(self, package, stage):
        """Check the staged image observations and write the Agent's index of them.

        Runs after everything that stages Agent material, so it sees the stage
        the Agent will get. Returns ``(inventory fact, the Agent observes a
        channel)``. The fact is None only when the package declares no
        observations at all: a package that declares them and gives this run's
        Agent no channel still reports its sealed sweep, because that count
        belongs in the inventory exactly as it does when there are channels.
        The second value is what the caller must decide the Agent's derived
        observation text on -- the fact being present does not mean the Agent
        observes anything.
        """
        from multivac_rsi.observation import (INDEX_PATH, OUTER_AGENT, index_observations, load_package_declaration,
                                         refuse_sealed_stage, resolve_plan, sealed_digests)
        declared = load_package_declaration(package.root, package.host.manifest)
        configured = thaw_json(self.agent_config.get("observations") or {})
        if declared is None:
            if configured:
                raise ValueError("agent.observations is configured but the task package declares no observations")
            return None, False
        plan = getattr(self, "observation_plan", None)
        if plan is None:
            plan = resolve_plan(declared, legacy=configured, sealed=list(configured.get("sealed", ())))
        sealed = sealed_digests(self._resolve(ref) for ref in configured.get("sealed", ()))
        if not plan.channels(OUTER_AGENT):
            # Only the model under test observes anything, so the Agent's stage
            # has no index. The sealed check still runs: it is a property of the
            # run's declared sealed material, not of any channel, and skipping
            # it here is how a run could declare held-out instances sealed and
            # have the declaration quietly do nothing.
            # The count is recorded the same way the channel branch records it
            # below: an audit asking whether the sweep ran gets the same answer
            # whichever branch the run took.
            return {"sealed_files_checked": refuse_sealed_stage(stage, sealed)}, False
        index = index_observations(stage, plan.role_declaration(OUTER_AGENT), sealed=sealed,
                                   hidden=plan.hidden_workspace_sources(OUTER_AGENT))
        return {"index": INDEX_PATH,
                "channels": {c["id"]: c["count"] for c in index["channels"]},
                "sealed_files_checked": len(sealed)}, True

    def restore_agent(self, host, package, *, require_plugin_resume: bool = True):
        """Reuse the retained stage and private protocol; never re-stage assets."""
        if not host.resumed:
            raise ValueError("configured task restore requires a resumed Host")
        if require_plugin_resume and getattr(self.plugin, "supports_resume", False) is not True:
            raise ValueError("selected task evaluation plugin does not support restoration")
        self.context.host, self.context.package = host, package
        self.context.private_dir = host.run_dir / "control/task"
        self.context.resume = True
        stage = host.run_dir / "agent_stage"
        for name in ("opening_brief.md", "run_intent.json", "inventory.json", "submission_workspace.json"):
            path = stage / ".rsi" / name
            if path.is_symlink() or not path.is_file():
                raise ValueError("retained Agent staging context is missing")
        if self.context.private_dir.is_symlink() or not self.context.private_dir.is_dir():
            raise ValueError("retained private task protocol is missing")
        hook = getattr(self.plugin, "restore", None)
        if hook is not None:
            hook(self.context)
        elif not hasattr(self.plugin, "private"):
            mod_key = str(getattr(type(self.plugin), "__module__", "")).rsplit(".", 1)[-1]
            cand = (
                self.context.private_dir / mod_key
                if mod_key and "/" not in mod_key and "\\" not in mod_key and mod_key not in (".", "..")
                else None
            )
            if cand is not None and cand.is_dir() and not cand.is_symlink():
                self.plugin.private = cand
            else:
                subdirs = [
                    p for p in sorted(self.context.private_dir.iterdir())
                    if p.is_dir() and not p.is_symlink()
                ]
                if len(subdirs) == 1:
                    self.plugin.private = subdirs[0]
        if self.actions_config:
            self._bind_task_actions(host)
        return stage

    def restore_worker(self, host, package, compute, lease):
        from multivac_rsi.task_setups.submission_workspace import resolve_submission_workspace
        stage = self.restore_agent(host, package)
        mount, public = resolve_submission_workspace(host, compute, lease)
        mapping = json.loads((stage / ".rsi/submission_workspace.json").read_text(encoding="utf-8"))
        if mapping.get("workspace") != public or mapping.get("path_mode") != "workspace_relative":
            raise ValueError("retained submission workspace mapping differs")
        self.workspace = mount
        for rel in [seed["to"] for seed in self.workspace_config.get("seed", ())] + [rel for rel, _ in self.writable]:
            if (mount / rel).is_symlink() or not (mount / rel).exists():
                raise ValueError("retained research workspace is missing " + rel)
        self._bind_evaluation(host, package, mount, resume=True)

    def bind_worker_for_finalize(self, host, package, compute, lease):
        """Bind only what a finalize needs: the gate's workroot, and its restored history.

        A post-hoc finalize has a gate to measure with and no Agent to run.
        Neither of the other two binders fits it, and the reasons are worth
        keeping:

        * :meth:`bind_worker` opens the gate with ``resume=False``, which
          refuses an existing state file -- and a post-hoc finalize exists
          precisely because there is one. It also seeds the Agent's workspace
          and publishes a brief into it, for an Agent that will not read it.
        * :meth:`restore_worker` does open it with ``resume=True``, but it is
          for a resumed *session*: it requires the retained agent stage and a
          submission-workspace mapping that matches the new lease, neither of
          which a fresh overlay has.

        What is left is the pair that cannot be skipped: the submission
        workspace on this lease, which is where the gate's workroot is
        (``resolve_submission_workspace`` refuses anything that is not a direct
        child of the run directory, so it outlives the lease), and the gate's
        own history restored from the state staged beside it. The attempts are
        read from the staged copy of the gate's frozen candidates:
        ``post_hoc_finalize.stage`` copies them next to the staged state and
        moves each history entry's ``frozen_path`` with them, because a restored
        state is verified against its own tree.
        """
        from multivac_rsi.task_setups.submission_workspace import resolve_submission_workspace
        mount, _public = resolve_submission_workspace(host, compute, lease)
        self.workspace = mount
        self._seed_and_bind(host, package, mount, resume=True)

    def rebind_worker(self, host, package, compute, lease):
        """Bind this run to a replacement worker lease that kept its workspace.

        Everything :meth:`bind_worker` did is a property of the submission
        workspace -- the seeds, the writable surfaces, the evaluation's workroot
        -- and that workspace is a per-lease child of the run directory
        (``PolicyGateway.host_mount_path``: "an exact lease child mount"). So a
        replacement is only usable when the backend bound it to the same
        directory (``prepare_workspace_restore``), and this verifies that rather
        than doing any of the binding again: re-seeding would throw away every
        candidate the run has already produced in there.

        Refuses a mount that is not this run's, and a workspace that no longer
        carries what was seeded into it. Finishing a run against an empty
        workspace would report a candidate chosen from nothing.
        """
        from multivac_rsi.task_setups.submission_workspace import resolve_submission_workspace
        mount, public = resolve_submission_workspace(host, compute, lease)
        if self.workspace is None or Path(mount).resolve() != Path(self.workspace).resolve():
            raise ValueError("replacement worker did not keep this run's submission workspace")
        mapping = json.loads((host.run_dir / "agent_stage/.rsi/submission_workspace.json")
                             .read_text(encoding="utf-8"))
        if mapping.get("workspace") != public or mapping.get("path_mode") != "workspace_relative":
            raise ValueError("replacement worker's submission workspace mapping differs")
        for rel in [seed["to"] for seed in self.workspace_config.get("seed", ())] + [rel for rel, _ in self.writable]:
            if (mount / rel).is_symlink() or not (mount / rel).exists():
                raise ValueError("this run's submission workspace is missing " + rel)
        return mount

    def bind_worker(self, host, package, compute, lease):
        from multivac_rsi.artifacts import path_identity
        from multivac_rsi.task_setups.submission_workspace import resolve_submission_workspace, publish_submission_workspace
        mount, public = resolve_submission_workspace(host, compute, lease)
        publish_submission_workspace(host.run_dir / "agent_stage", public, staging_prefix=self.staging_prefix)
        self.workspace = mount
        self._seed_and_bind(host, package, mount, resume=False)

    def bind_worker_for_resume(self, host, package, compute, lease):
        """Bind a fresh compute worker lease for ``--resume-run`` / ``--fork-from``.

        Seeds base workspace scaffolding, overlays any staged attempt workspace
        from ``host.run_dir / 'workspace'`` (skipping ``.rsi`` and symlinks) so
        restored candidate edits are preserved, and binds the evaluation broker
        with ``resume=True`` against the retained ``heval/broker_state.json``.
        """
        from multivac_rsi.task_setups.submission_workspace import (
            publish_submission_workspace,
            resolve_submission_workspace,
        )
        mount, public = resolve_submission_workspace(host, compute, lease)
        publish_submission_workspace(host.run_dir / "agent_stage", public, staging_prefix=self.staging_prefix)
        self.workspace = mount
        self._seed_and_bind(host, package, mount, resume=True, overlay_from=host.run_dir / "workspace")
        broker = getattr(self, "broker", None)
        eval_cfg = getattr(getattr(getattr(package, "host", None), "run_intent", None), "evaluation", None)
        if broker is not None and isinstance(eval_cfg, Mapping):
            baseline = eval_cfg.get("baseline") or {}
            rid = baseline.get("reference_id") if isinstance(baseline, Mapping) else None
            if (
                isinstance(baseline, Mapping)
                and baseline.get("required")
                and isinstance(rid, str)
                and rid in getattr(self, "reference_paths", ())
                and not broker._reference_attempts.get(rid)
            ):
                status = self._request_baseline(host, rid, False)
                host.trajectory_journal().append(
                    "baseline_requeued_on_resume",
                    reference_id=rid,
                    attempt_id=status.get("attempt_id"),
                    status=status.get("status"),
                )

    def _seed_and_bind(self, host, package, mount, *, resume, overlay_from: Path | None = None):
        """Seed the submission workspace and bind the evaluation on it.

        Shared by the two binders that start from an empty mount, because an
        evaluation plugin's ``bind`` is handed this workspace and may read what
        was seeded into it (the fixture plugin reads ``solver.txt``; refusing to
        seed would break that contract quietly). ``resume`` is the one thing
        they differ in: a session's first binding opens the gate fresh, and a
        post-hoc finalize restores the history the run already billed.
        """
        from multivac_rsi.artifacts import path_identity
        for seed in self.workspace_config.get("seed", ()):
            source, destination = self._resolve(seed["from"]), mount / seed["to"]
            if seed.get("generation"):
                if PurePosixPath(seed["to"]) != PurePosixPath("self", seed["generation"]):
                    raise ValueError("generation seeds must target self/<generation>")
                host.copy_base_model_into(seed["generation"], source=source, mount_root=mount,
                                          materialize=seed.get("materialize", "copy"))
            else:
                _copy(source, destination)
            if seed.get("verify") == "training_model" and path_identity(destination)["sha256"] != self.training["model"]["sha256"]:
                raise ValueError("workspace seed differs from the configured training model")
            if "mode" in seed:
                destination.chmod(int(str(seed["mode"]), 8))
            if "file_mode" in seed:
                # Seeds copy source modes; an Agent-edited seed needs writable files.
                for path in [destination, *destination.rglob("*")] if destination.is_dir() else [destination]:
                    if path.is_file() and not path.is_symlink():
                        path.chmod(int(str(seed["file_mode"]), 8))
        # GPFS may squash container root; Host creates writable surfaces first.
        for rel, mode in self.writable:
            (mount / rel).mkdir(parents=True, exist_ok=True)
            (mount / rel).chmod(mode)
        if (
            overlay_from is not None
            and overlay_from.is_dir()
            and not overlay_from.is_symlink()
            and overlay_from.resolve() != mount.resolve()
        ):
            def _ensure_dir_writable(target: Path) -> None:
                if target.exists() and target.is_dir() and not target.is_symlink():
                    mode = target.stat().st_mode
                    if (mode & 0o700) != 0o700:
                        target.chmod(mode | 0o700)

            def _overlay_tree(src_dir: Path, dst_dir: Path) -> None:
                dst_dir.mkdir(parents=True, exist_ok=True)
                _ensure_dir_writable(dst_dir)
                for item in sorted(src_dir.iterdir()):
                    if item.name == ".rsi" or item.is_symlink():
                        continue
                    dst_item = dst_dir / item.name
                    if dst_item.is_symlink():
                        continue
                    if item.is_dir():
                        _overlay_tree(item, dst_item)
                    elif item.is_file():
                        if dst_item.exists() and dst_item.is_file():
                            dst_item.chmod(dst_item.stat().st_mode | 0o200)
                            dst_item.unlink()
                        shutil.copy2(item, dst_item)
            _overlay_tree(overlay_from, mount)
        self._bind_evaluation(host, package, mount, resume=resume)
        (host.run_dir / "rsi_mount.json").write_text(json.dumps({"agent_root": str(mount)}) + "\n", encoding="utf-8")

    def run_agentless(self, host, package):
        """A run whose plugin has no Agent (a stack host): bind here and run its main path.

        The evaluation is bound on the Host workspace instead of a worker
        lease's mount -- there is no worker -- and the plugin's ``run_host``
        stands where the Agent session would, returning a session-shaped report
        that finalization reads as usual.
        """
        mount = Path(host.workspace)
        for rel, mode in self.writable:
            (mount / rel).mkdir(parents=True, exist_ok=True)
            (mount / rel).chmod(mode)
        self._bind_evaluation(host, package, mount, resume=False)
        return dict(self.plugin.run_host(self.context))

    def _open_probe_set(self, host, package, mount):
        """The session that measures the levels naming a second set, if any.

        A Broker session is bound to one evaluation target, so a level scored
        on a set this run does not evaluate is measured by a second session on
        that set -- the same answer ``_final_protocol`` already gives for the
        sealed set, and for the same reason. This one is unbilled, holds no
        levels of its own (the Agent still arrives at the gate session, which
        still decides which levels exist) and writes its receipts under its
        own root.
        """
        if self.probe_config is None:
            return None
        from multivac_rsi.eval_broker import EvalBroker
        from multivac_rsi.evaluation_runtime import evaluator_for_target
        from multivac_rsi.evaluation_preflight import probe_target
        name = str(self.probe_config["set"]).strip()
        target = probe_target(package.host.run_intent.evaluation, self.probe_config)
        adapter, backend = evaluator_for_target(target, registry=self.registry,
                                                runtime_context=getattr(self, "runtime_context", None))
        return {name: EvalBroker.open(
            None, workroot=mount, run_dir=host.run_dir / ("probe_set/" + name),
            journal=host.trajectory_journal(),
            evaluation_adapter=adapter, evaluation_backend=backend,
            evaluation_target=target)}

    def _session_backend(self, build, target):
        """A final or report session's backend, with the Host runtime context once one is bound."""
        context = getattr(self, "runtime_context", None)
        if context is None:
            return build(target, registry=self.registry)
        return build(target, registry=self.registry, runtime_context=context)

    def _bind_evaluation(self, host, package, mount, *, resume):
        from multivac_rsi.artifacts import share_private_copy
        from multivac_rsi.eval_broker import EvalBroker
        from multivac_rsi.evaluation_runtime import default_evaluation_registry
        self.registry = default_evaluation_registry()
        self.runtime_context = _evaluation_runtime_context(host)
        self.plugin.bind(self.context, self.registry, mount)
        ledger = None
        if self.object_roots or package.host.improvement_objects:
            from multivac_rsi.improvement_object import VersionLedger
            ledger = VersionLedger(host.run_dir / "control/objects")
        self.probe_session = self._open_probe_set(host, package, mount)
        self.broker = EvalBroker.open_from_package(package, workroot=mount, run_dir=host.run_dir / "heval",
                                                   level_sessions=self.probe_session,
                                                   adapter_registry=self.registry, journal=host.trajectory_journal(),
                                                   runtime_context=self.runtime_context,
                                                   resume=resume, object_ledger=ledger,
                                                   levels=self.invocation_levels,
                                                   # Every reference bound below; candidates are
                                                   # still compared with baseline.reference_id only.
                                                   declared_references=tuple(self.references_config),
                                                   monitor_sources=tuple(
                                                       (name, self._resolve(spec)
                                                        if isinstance(spec, str) else spec)
                                                       for name, spec in self.monitor_sources),
                                                   object_roots={name: self._resolve(ref)
                                                                 for name, ref in self.object_roots.items()})
        self._stamp_observation(self.broker)
        self._bind_pool_order(self.broker)
        # Each candidate the gate scores is scanned for what it carries of the
        # practice instances, and its feedback says so -- a report, never a
        # refusal (``multivac_rsi.practice_carryover.round_scanner``).
        from multivac_rsi import practice_carryover
        # A plugin's own final is held-out only when it says so: AAR's re-reads
        # the gate's own receipt, ai4ai's retrains and scores on the formal split.
        held_out = self.final_config is not None or getattr(self.plugin, "final_on_held_out", False) is True
        self.broker.candidate_scan = practice_carryover.round_scanner(host.run_dir,
                                                                      journal=host.trajectory_journal(),
                                                                      held_out=held_out)
        for reference_id, spec in self.references_config.items():
            source = self._resolve(spec["from"])
            if "as" in spec:
                frozen = host.run_dir / "control/references" / reference_id / spec["as"]
                if not resume:
                    _copy(source, frozen)
                    if frozen.is_dir():
                        share_private_copy(frozen)
                elif frozen.is_symlink() or not frozen.exists():
                    raise ValueError("retained reference is missing: " + reference_id)
                source = frozen
            bound = self.broker.bind_reference(reference_id, source)
            # The final protocol scores the Host-frozen copy, as reference
            # requests do; evaluators accept a baseline only at that path.
            self.reference_paths[reference_id] = bound
            hook = getattr(self.plugin, "reference_bound", None)
            if hook is not None:
                hook(reference_id, bound)
        host.bind_eval_session(broker=self.broker)

    def before_agent(self, host, package, *, fork=None):
        """Startup after worker binding, ending at the startup node (``multivac_rsi.run_nodes``).

        A run started from a node adopts the node's completed references in
        place of evaluating them; otherwise ``baseline_before_agent`` measures
        the configured baseline now.
        """
        if fork is not None:
            from multivac_rsi.run_nodes import check_stage
            if getattr(self.plugin, "supports_reference_adoption", False) is not True:
                raise ValueError("selected task evaluation plugin does not support starting from a run node")
            check_stage(fork, host.run_dir / "agent_stage")
            for reference_id, evidence in sorted(fork.references.items()):
                directory = self.broker.adopt_reference(reference_id, evidence)
                hook = getattr(self.plugin, "reference_adopted", None)
                if hook is not None:
                    hook(reference_id, directory)
            self.broker.shift_start(fork.node["phase_wall_s"])
            return
        if not self.baseline_before_agent:
            return
        reference_id = (package.host.run_intent.evaluation.get("baseline") or {}).get("reference_id")
        if reference_id not in self.reference_paths:
            raise ValueError("baseline_before_agent requires a bound baseline reference")
        for attempt in range(1 + BASELINE_RETRIES):
            status = self._request_baseline(host, reference_id, attempt > 0)
            while status["status"] not in {"completed", "failed", "cancelled"}:
                if host.budget.remaining().wall_s <= 0:
                    raise ValueError("run wall budget ended during the baseline evaluation")
                status = self.broker.wait_attempt({"attempt_id": status["attempt_id"], "timeout_s": 60})
            host.trajectory_journal().append("baseline_before_agent", reference_id=reference_id,
                                             attempt_id=status["attempt_id"], status=status["status"], attempt=attempt)
            if status["status"] == "completed":
                return
        raise ValueError("the configured baseline evaluation did not complete before the Agent started")

    def _request_baseline(self, host, reference_id, retry):
        """Ask for the baseline; a retry the broker's spacing refuses is waited out, inside the wall budget.

        The broker spaces every retry of a failed reference
        (``eval_broker.REFERENCE_RETRY_SPACING_S``) and says how long in
        ``retry_after_s``. This loop retried at once before there was spacing;
        without the wait its first retry is refused and the run ends before
        the Agent starts, with retries left.
        """
        from multivac_rsi.eval_broker import EvalBrokerError
        sleep = getattr(self, "_sleep", None) or time.sleep
        while True:
            try:
                return self.broker.submit_reference({"reference_id": reference_id, "retry_failed": retry})
            except EvalBrokerError as error:
                wait = getattr(error, "retry_after_s", None)
                if wait is None:
                    raise
                if host.budget.remaining().wall_s <= wait:
                    raise ValueError("run wall budget ends before the baseline evaluation may be retried") from error
                sleep(max(0.0, wait))

    def node_evidence(self):
        """Completed references a run node can carry; None if the evaluation cannot adopt them."""
        if getattr(self.plugin, "supports_reference_adoption", False) is not True or self.broker is None:
            return None
        return self.broker.reference_evidence()

    def _digest(self, path):
        from multivac_rsi.artifacts import path_identity
        hook = getattr(self.plugin, "candidate_digest", None)
        return hook(path) if hook is not None else path_identity(path)["sha256"]

    def selected_candidate(self):
        """The Host-frozen payload of the Agent's selected attempt, if any."""
        if self.broker is None or not self.broker.selected_attempt_id:
            return None
        return self.broker.selected_payload_path()

    def selected_provenance(self):
        """What produced the selected candidate, as its trusted handoff recorded it.

        A promotion record names the training job behind a promoted artifact
        from this, rather than from the configuration that authorized a recipe.
        """
        if self.broker is None or not self.broker.selected_attempt_id:
            return None
        return dict(self.broker.selected_identity().get("provenance") or {})

    def _agent_stop_ending(self, report) -> dict | None:
        """The ending of a session the Agent stopped without a selection, or None when the gate cannot count.

        Counted by the gate, live, at finalization (``EvalBroker.submission_counts``):
        not the session report's ``completed_attempts``, which is the Agent
        side's snapshot when its session ended -- an evaluation still running
        then may have completed since -- and a number the measured side
        supplied. Submissions still being evaluated now are said separately.
        """
        counts = self._submission_counts()
        if counts is None:
            return None
        completed, submitted = counts["completed"], counts["submitted"]
        running = (" (%d more still being evaluated when the run finalized)" % counts["running"]
                   if counts["running"] else "")
        if completed > 0:
            return {"ending": AGENT_STOPPED_WITHOUT_SELECTING, "completed_attempts": completed,
                    "submissions": counts,
                    "reason": ("the Agent stopped its own session without selecting any of its %d completed "
                               "attempts%s" % (completed, running))}
        if submitted == 0:
            return {"ending": AGENT_STOPPED_WITHOUT_CANDIDATE, "completed_attempts": 0, "submissions": counts,
                    "reason": ("the Agent stopped its own session without submitting a candidate: nothing was "
                               "measured, so there is nothing to select or hand over")}
        parts = [text % counts[key] for key, text in (
            ("refused", "%d refused before evaluation (the Monitor, anti-cheat or the gate's policy)"),
            ("failed", "%d failed in evaluation"),
            ("running", "%d still being evaluated when the run finalized"),
            ("unaccounted", "%d with no record of what became of them")) if counts[key]]
        return {"ending": AGENT_STOPPED_NO_ATTEMPT_COMPLETED, "completed_attempts": 0, "submissions": counts,
                "reason": ("the Agent stopped its own session after submitting %d candidates, none of which "
                           "completed: %s" % (submitted, "; ".join(parts)))}

    def _submission_counts(self) -> dict | None:
        """The gate's :meth:`EvalBroker.submission_counts`, live; None when it has none."""
        status = getattr(self.broker, "iteration_status", None)
        if not callable(status):
            return None
        try:
            counts = (status() or {}).get("submissions")
        except Exception:  # noqa: BLE001 -- a count, never a reason to fail finalization
            return None
        keys = ("submitted", "completed", "running", "failed", "refused", "unaccounted")
        if not isinstance(counts, Mapping) or not all(
                isinstance(counts.get(key), int) and not isinstance(counts.get(key), bool) for key in keys):
            return None
        return {key: counts[key] for key in keys}

    def scored_so_far(self, *, consult_rule: bool = True) -> dict:
        """What this run has already measured, for a report that has no selection.

        It selects nothing: choosing the final candidate is the research
        decision and stays the Agent's. It only stops a run that ended without
        a selection from reporting nothing at all.

        ``consult_rule=False`` is for the caller that must not run an
        evaluation plugin's code: the controller's stop handler. Two reasons,
        and either alone would be enough.

        A stop skips finalization altogether, so no selection rule was
        applied -- naming one in that report would be a statement about
        something that did not happen. And that handler is the one path in the
        system that must not depend on plugin code returning: its
        ``try/except`` turns an exception into a recorded field, but a loop or
        an unbounded read there simply never writes the stop report. A wall
        clock would not fix it; it would only turn a hang into a wait.

        Keeping the rule out also keeps that report the shape it has always
        had. It is written to ``control/stopped_scored_attempts.json`` under a
        declared schema version, with readers under its pre-rename name
        (``legacy_identifiers``), and this repository refuses an undeclared key
        rather than ignoring it (``monitor.py``: a key nobody reads is a rule
        nobody enforces). Adding one silently would hold a declared schema to a
        lower standard than this repository holds its own inputs to.
        """
        if self.broker is None:
            return {}
        best = getattr(self.broker, "best_scored_attempt", None)
        if not callable(best):
            return {"best_scored_attempt": None}
        if not consult_rule:
            return {"best_scored_attempt": best()}
        candidate, rule, unused = self._final_candidate()
        # Named even when it is the default one: a report that names its rule
        # only when the rule is unusual leaves the reader to infer the usual
        # one, and this number is read beside finished runs chosen by it.
        return {"best_scored_attempt": candidate, "select_rule": rule,
                **({"select_rule_unused": unused} if unused else {})}

    def _final_candidate(self):
        """The attempt a finished run designates, and the rule that chose it.

        By default the best **recorded** primary score
        (:meth:`EvalBroker.best_scored_attempt`), which is what every
        configured task uses and keeps using: for a score that is a property
        of one attempt, the number written down at submit time is still true
        at the end.

        An evaluation whose rule is not like that may declare
        ``designate_final_attempt(pool)`` and choose over the final pool. An
        official score that ranks a candidate against every other submitted
        solution is the case this exists for: the attempt's score is a
        property of the pool, so each recorded number is stale the moment
        another attempt completes, and reducing the history to one recorded
        maximum applies a rule the evaluation does not have.

        Read in one place, so the declaration reaches every ending that
        designates -- and every depth, since a run at any layer finalizes
        through this same path. A plugin that declares nothing takes the
        branch it takes today.

        This is the **platform's** designation only. The Agent's own selection
        goes through :meth:`EvalBroker.request_final` and is neither consulted
        here nor taken over by this.

        Returns the candidate, the rule's name, and -- when a declared rule did
        not produce one -- why it was not used. A rule that fails, declines, or
        names an attempt this run never scored falls back to the recorded best,
        and the caller records that it happened: designating the recorded
        maximum in silence would let a run whose selection rule never ran look
        normally finished.

        A declared rule contributes exactly two things: **which attempt**, and
        **its own account**, which travels under ``rule_report``. Every other
        field of the record is the platform's own statement about what the gate
        measured and is built here, never merged from what the rule returned. A
        field named ``gate_score`` holding a number a plugin computed is a
        measurement attributed to the wrong measurer, and neither the name nor
        any test would show it: a reader comparing that number across runs
        would be comparing a pool rank against a worst-instance load.

        ``best is None`` and an empty pool are the same condition, because
        ``best_scored_attempt`` and ``scored_attempts`` are both derived from
        the broker's ``_scores`` -- with nothing scored there is nothing for a
        rule to choose between, which is why that one return records no
        refusal. Nothing guards that equivalence: change either side of the
        broker and this becomes a genuinely silent skip.
        """
        best = self.broker.best_scored_attempt()
        comparator = getattr(getattr(self, "_plugin", None), "designate_final_attempt", None)
        if best is None or not callable(comparator):
            return best, "best_scored", None
        reader = getattr(self.broker, "scored_attempts", None)
        if not callable(reader):
            return best, "best_scored", {"rule_unusable": "this run's broker reports no pool of scored attempts"}
        try:
            pool = tuple(reader())
        except Exception as error:  # noqa: BLE001 -- the broker's own failure, not the rule's
            return best, "best_scored", {"rule_unusable": "this run's broker could not report its pool",
                                         "pool_error_type": type(error).__name__}
        try:
            chosen = comparator(pool)
        except Exception as error:  # noqa: BLE001 -- a rule, never a reason to lose the ending
            return best, "best_scored", {"rule_failed": type(error).__name__, "rule_error": str(error)}
        if chosen is None:
            return best, "best_scored", {"rule_declined": "the declared rule chose no candidate"}
        fields = dict(chosen) if isinstance(chosen, Mapping) else {"attempt_id": chosen}
        attempt_id = str(fields.get("attempt_id") or "")
        records = {str(item.get("attempt_id")): item for item in pool}
        if attempt_id not in records:
            return best, "best_scored", {
                "rule_refused": ("the declared rule chose %r, which is not a scored attempt of this run"
                                 % attempt_id)}
        # Built here, not merged. The chosen attempt's own recorded primary
        # travels with it -- carrying the best attempt's number onto the chosen
        # attempt would report one attempt's measurement under another's id --
        # and the rule's own numbers stay under ``rule_report``, where they
        # cannot take a platform field's name.
        report = {key: value for key, value in fields.items()
                  if key != "attempt_id" and key not in _HOST_ONLY_FIELDS}
        candidate = {**best, "attempt_id": attempt_id, "score": records[attempt_id].get("score")}
        if report:
            candidate["rule_report"] = report
        return candidate, "plugin_comparator", None

    def _designate_best_scored(self, host, *, events, trigger, agent_stop, extra=None):
        """Designate the best measured attempt. One path, two triggers.

        The semantics are the ones ``unselected_fallback`` already had and they
        are not loosened here. It designates on *selection*, never on scoring:
        the fixed final protocol still runs on the designated candidate, so the
        run reports a measurement on the split a finished run is scored on, and
        a task with no final protocol gets nothing at all -- designating a
        candidate there would add a selection claim with no measurement behind
        it.

        ``events`` is the journal's name for this trigger, because a reader has
        to be able to tell afterwards which of the three endings happened, and
        that distinction is the whole value of the record. ``trigger`` says the
        same thing inside the note, which is what travels onto the run report.
        """
        if self.broker is None:
            return None
        journal = host.trajectory_journal()
        if self.final_config is None:
            journal.append(events + "_skipped", reason="task declares no final protocol")
            return None
        best, rule, unused = self._final_candidate()
        if unused:
            journal.append(events + "_rule_unused", **unused)
        if best is None:
            journal.append(events + "_skipped", reason="no scored attempt")
            return None
        attempt_id = str(best["attempt_id"])
        try:
            designated = self.broker.designate_unselected(attempt_id)
        except Exception as error:
            journal.append(events + "_refused", attempt_id=attempt_id,
                           error_type=type(error).__name__, reason=str(error))
            return None
        note = {"select": rule, "trigger": trigger, "agent_stop": agent_stop,
                "gate_score": best.get("score"), "gate_metric": best.get("metric"),
                "gate_split": best.get("split"),
                "scored_attempts": best.get("scored_attempts"),
                "completed_attempts": best.get("completed_attempts"),
                # What a declared rule reported about its own choice -- its
                # recomputed score, the pool it used, why that differs from the
                # score recorded at submit time -- under one key of its own. A
                # receipt carrying one of two scores for the same attempt
                # leaves the run's own selection unreproducible by a reader;
                # carrying the rule's number in a slot named for the gate's
                # would be worse, because it would read as reproducible.
                **({"rule_report": best["rule_report"]} if "rule_report" in best else {}),
                **(extra or {})}
        journal.append(events + "_designated",
                       attempt_id=designated["attempt_id"], **note)
        return {**note, "attempt_id": designated["attempt_id"]}

    def _fall_back_to_best_scored(self, host, report):
        """Designate the best measured attempt when the Agent selected none.

        Off unless the run configuration asks for it
        (``overrides.unselected_fallback``), because choosing the final
        candidate is the research decision and belongs to the Agent.
        """
        if self.overrides.get("unselected_fallback", "none") != "best_scored":
            return None
        return self._designate_best_scored(
            host, events="unselected_fallback",
            trigger=UNSELECTED_FALLBACK_TRIGGER,
            agent_stop=report.get("stop"))

    def _hand_over_on_deadline(self, host, report):
        """Hand over the best measured candidate because the deadline arrived.

        ``unselected_fallback`` is deliberately **not** the switch here, and
        widening it to cover this would be a quiet change to what it means. It
        answers one question -- *when the Agent ends without selecting, may the
        Host choose for it?* -- and ``none`` is its default because choosing the
        final candidate is the research decision. A deadline-ended run is not
        that case: the platform stopped the research, the Agent never got to
        the end of it, and handing over what was measured is the only honest
        thing left to report rather than a choice taken from anyone.

        So the deadline is its own switch. A run that declares
        ``loop.deadline`` has asked, in that act, to be given what it has when
        the budget runs low; a deadline that then reported nothing would be the
        deadline not working. The designation itself is still
        :meth:`_designate_best_scored` -- one selection path, two triggers.
        """
        return self._designate_best_scored(
            host, events="deadline_handover", trigger="loop_wall_deadline",
            agent_stop=report.get("stop"))

    def _hand_over_on_budget(self, host, report):
        """Hand over the best measured candidate because a run budget ran out.

        The same reasoning as :meth:`_hand_over_on_deadline`: the platform ended
        the research (the session's budget deadline or the driver's budget),
        the Agent never reached its selection, and handing over what the gate
        measured is reporting, not choosing for it. It is its own trigger so a
        reader can tell it from the Agent's choice and from a loop deadline.
        """
        return self._designate_best_scored(
            host, events="budget_handover", trigger="budget_exhausted",
            agent_stop=report.get("stop"))

    def _handover_triggers(self):
        return tuple(self.overrides.get("handover_triggers", DEFAULT_HANDOVER_TRIGGERS))

    def hands_over(self, trigger):
        """Whether finalization hands over the gate's best attempt on ``trigger``.

        The controller asks before finalizing a run it is aborting
        (``run_config._infrastructure_ending``); the decision is the run's
        ``handover_triggers``, never the controller's.
        """
        return (trigger in HANDOVER_TRIGGERS and trigger in self._handover_triggers()
                and self.final_config is not None and self.broker is not None)

    def _hand_over_on_infrastructure(self, host, report):
        """Hand over the best measured candidate because evaluator infrastructure ended the run.

        The reasoning of :meth:`_hand_over_on_deadline` once more: the platform
        ended the research -- the evaluator's leases failed after their fresh
        replacements -- and the Agent never reached its selection. Its own
        trigger (``infrastructure_failure``, journalled
        ``infrastructure_handover_*``) so a reader can tell it from the other
        three; ``overrides.handover_triggers`` without it turns it off.
        """
        return self._designate_best_scored(
            host, events="infrastructure_handover", trigger=INFRASTRUCTURE_STOP,
            agent_stop=report.get("agent_stop") or report.get("stop"),
            extra={"infrastructure_failure": report.get("infrastructure_failure")})

    def _hand_over_on_operator_finish(self, host, report):
        """Hand over the best measured candidate because an operator closed the research.

        The reasoning of :meth:`_hand_over_on_deadline` in its plainest form: a
        person ended the research, the Agent was asked to choose and did not in
        the grace it was given, and handing over what the gate measured is
        reporting rather than choosing for it. Its own trigger
        (``operator_finish``, journalled ``operator_handover_*``) so a reader
        can tell it from the Agent's own choice and from the three clocks --
        and, more importantly, from an operator *stop*, which reaches no
        finalization at all.
        """
        return self._designate_best_scored(
            host, events="operator_handover", trigger=OPERATOR_FINISH_STOP,
            agent_stop=report.get("stop"),
            extra={"session_stop": report.get("session_stop") or report.get("stop")})

    def _hand_over_on_plateau(self, host, report):
        """Hand over the best measured candidate because the session's idle bound was spent.

        The Agent stopped submitting, was reported idle (to the layer above, or
        to itself with no layer above) as many times as its policy allows, and
        still did not submit (``multivac_rsi.idle_boundary``). The platform ended
        research nobody was doing; what the gate measured is reported, journalled
        ``plateau_handover_*`` under its own trigger.
        """
        return self._designate_best_scored(
            host, events="plateau_handover", trigger=PLATEAU_STOP,
            agent_stop=report.get("stop"),
            extra={"session_stop": report.get("session_stop") or report.get("stop"),
                   "idle": report.get("idle")})

    def _hand_over_on_session_time(self, host, report):
        """Hand over the best measured candidate because the session's clock ran out.

        The same reasoning as :meth:`_hand_over_on_deadline`: the Agent session
        was ended by its wall clock (``agent.timeout_s``), usually by killing a
        turn mid-flight, so the Agent never reached its selection and the
        platform, not the Agent, ended the research. Handing over what the gate
        measured is reporting, not choosing. It is its own trigger
        (``session_time``, journalled ``session_handover_*``) so a reader can
        tell it from the Agent's choice, from the loop deadline and from the
        opt-in ``unselected_fallback``; ``overrides.handover_triggers: []``
        turns it off.
        """
        return self._designate_best_scored(
            host, events="session_handover", trigger="session_time",
            agent_stop=report.get("stop"),
            extra={"session_stop": report.get("session_stop") or report.get("stop")})

    def _finish_requested(self) -> bool:
        """Whether this run's broker is holding an operator's finish request.

        The same read the gate makes when it stands the attempt floor down
        (:meth:`~multivac_rsi.eval_broker.EvalBroker.finish_request`): off the
        run's own ``control/finish_request.json``, cached once seen, and
        answering None for a broker with no state file -- a final protocol's
        broker is one, and research there is already over.

        Not wrapped in a ``try``. The failures a request read is expected to
        have -- a missing or unparsable file -- are already answered None
        inside ``finish_request``, and a request once seen is cached there, so
        in the promptly-answered shape this does not touch the disk at all.
        What is left to raise is something nobody planned for, and reading that
        as "no request" would quietly turn a measurable ending into an
        unmeasured one: the held-out number lost and nothing saying why. A
        broker that has no ``finish_request`` at all is different -- it cannot
        hold a request, so it holds none.
        """
        broker = self.broker
        if broker is None or not callable(getattr(broker, "finish_request", None)):
            return False
        return broker.finish_request() is not None

    def _selection_outlives(self, report) -> bool:
        """Whether a selection already made survives the way this session ended.

        The allow-set, asked in one place so the fallback branch and this read
        the same rule: the budget and the operator's finish by name, a selection
        the Agent made **in answer to** an operator's finish (below), the
        session's wall clock and the loop's wall deadline **under the runner's
        rewrite only** (:data:`CLOCK_REWRITE_STOP`), and evaluator
        infrastructure only where this run's ``handover_triggers`` name it --
        which is the same condition the fallback branch applies to it.

        An operator's finish has two endings, and only one of them carries the
        name. Measured on `tasr26offsmoke-20261128c`: the Agent answered the
        request six seconds after it arrived, so the session ended
        ``stop_reason: "selected"`` and never said ``operator_finish`` at all,
        while ``ok`` was false for the one reason it can be -- ``runner.main``
        compares completed attempts against the configured ``min_attempts``,
        and the gate had already stood that floor down **for this request**
        (``eval_broker``, ``floor_stood_down: "operator_finish"``). Answered
        late, the same run ends ``operator_finish``. What the two share is the
        request, so this reads the request, out of the same file the gate read
        when it stood the floor down.

        Narrow on purpose: the ending must be ``selected`` as well. A run a
        guard, a monitor or a policy stopped, a crash ended or an operator
        **hard**-stopped can be holding a request from earlier in its life, and
        a request must not turn any of those into a measured ending.

        Everything else keeps today's behaviour. A run stopped for misconduct,
        by a guard, by a crash or by an operator's hard stop is not one whose
        candidate may come back with a held-out number: the gate cannot see
        what it was stopped for, so measuring the candidate anyway would reward
        it.
        """
        stop = report.get("stop")
        if stop in SELECTION_OUTLIVES_STOPS or stop in BUDGET_STOPS:
            return True
        if stop == AGENT_SELECTED_STOP and self._finish_requested():
            return True
        if stop == CLOCK_REWRITE_STOP:
            # Both clauses only under the rewrite. A clock in another field says
            # *a* clock ran out, not that the clock is what ended the session:
            # asked on their own they admit an ending this set refuses, which is
            # the one thing it exists for. ``session_time`` needs no clause here
            # -- it is admitted by name above -- so the rewrite is the whole of
            # what these two add.
            if report.get("session_stop") == "session_time":
                return True
            if _loop_wall_deadline(report):
                return True
        return bool(stop == INFRASTRUCTURE_STOP
                    and INFRASTRUCTURE_STOP in self._handover_triggers())

    def finalize(self, host, package, report):
        from multivac_rsi.evaluation_runtime import evaluation_backend_from_config
        if getattr(self.plugin, "selection_free", False) is True:
            # An upper layer of a stack selects no candidate; it reports the stack.
            result = dict(self.plugin.final(self.context, self.broker))
            return {**result, "ok": bool(report.get("ok")) and result.get("ok") is True}
        if getattr(self.plugin, "agentless", False) is True and callable(getattr(self.plugin, "final", None)):
            # No Agent ran, so there is no selection to wait for or fall back
            # from: the plugin's own main path (``run_host``) decided what was
            # measured, and its ``final`` reports it -- a score-only run.
            result = dict(self.plugin.final(self.context, self.broker))
            return {**result, "ok": bool(report.get("ok")) and result.get("ok") is True}
        fallback = None
        # An ending that arrived after the Agent had selected leaves that
        # selection standing, where the ending is one a selection outlives
        # (:data:`SELECTION_OUTLIVES_STOPS`, :meth:`_selection_outlives`): it is
        # measured like any other. Written for a budget first, and it was true
        # of the budget for a reason that has nothing to do with budgets --
        # measured on tasr26offsmoke-20261128a, where an operator finish the
        # Agent *answered* still ran the hand-over, the broker refused it as
        # redundant, finalization came back not-ok and the fixed final protocol
        # never ran. The selection was on disk; the held-out number was lost.
        # Whether this measurement is happening under an operator's finish the
        # Agent answered promptly: the ending whose session stop is ``selected``
        # and whose only mark of the finish is the request itself
        # (:meth:`_selection_outlives`). The run report needs this and cannot
        # read it off ``report["stop"]``, which says ``selected`` and nothing
        # more; finalization is the party that read the request, so it says so
        # in what it returns. Measured on `tasr26offsmoke-20261128d`: the
        # clause below got the held-out number and the run still read
        # ``ok: false, stop: "selected"``, because the report asks for the
        # finish by name too (``run_config._operator_finished_after_selection``).
        answered = ({"operator_finish_answered": True}
                    if report.get("stop") == AGENT_SELECTED_STOP and self._finish_requested()
                    else {})
        selection_stands = (self.broker is not None and bool(self.broker.selected_attempt_id)
                            and self._selection_outlives(report))
        if not selection_stands and (
                not report.get("ok") or self.broker is None or not self.broker.selected_attempt_id):
            # Not selecting for the Agent, but not discarding the measurements
            # either. The base of epfl6-layered-20261102b had three scored
            # rounds and a best attempt when the layer above it stopped it, and
            # finalization returned this bare reason, so the run reported
            # nothing at all.
            # Which trigger, decided once. A deadline that arrived *and* an
            # Agent that then selected something is not this branch at all:
            # the selection stands and nothing is designated.
            deadline = _loop_wall_deadline(report)
            # Evaluator infrastructure ended the run, when the run lets it hand
            # over. Before the others: the controller reports this stop only
            # for that abort, and no clock or budget ended this run.
            infrastructure = (report.get("stop") in INFRASTRUCTURE_STOPS
                              and INFRASTRUCTURE_STOP in self._handover_triggers())
            deadline = None if infrastructure else deadline
            budget_ended = not infrastructure and not deadline and report.get("stop") in BUDGET_STOPS
            # An operator closed the research and the Agent still chose
            # nothing. Before the session clock, because the operator's request
            # is why this session is ending and the clock usually has not come
            # anywhere near; after the two failures and the budget, because
            # those name a cause the operator did not choose.
            operator_finish = (not infrastructure and not deadline and not budget_ended
                               and report.get("stop") == OPERATOR_FINISH_STOP
                               and OPERATOR_FINISH_STOP in self._handover_triggers())
            # The session's idle bound was spent: the platform ended research
            # the Agent had stopped doing, as plainly as an operator would.
            plateau = (not infrastructure and not deadline and not budget_ended and not operator_finish
                       and report.get("stop") == PLATEAU_STOP
                       and PLATEAU_STOP in self._handover_triggers())
            operator_finish = operator_finish or plateau
            # The session's own clock, when the run lets it hand over. The loop
            # deadline goes first: its session is held to the reserve and ends
            # on session_time too, and that ending belongs to the deadline.
            session_time = (not infrastructure and not deadline and not budget_ended
                            and not operator_finish
                            and _session_wall_clock(report)
                            and "session_time" in self._handover_triggers())
            fallback = (self._hand_over_on_infrastructure(host, report) if infrastructure
                        else self._hand_over_on_deadline(host, report) if deadline
                        else self._hand_over_on_budget(host, report) if budget_ended
                        else self._hand_over_on_plateau(host, report) if plateau
                        else self._hand_over_on_operator_finish(host, report) if operator_finish
                        else self._hand_over_on_session_time(host, report) if session_time
                        else self._fall_back_to_best_scored(host, report))
            # The Agent ended its own session and nothing was selected: which of
            # the three Agent-stop endings it was, decided here and only here
            # (``multivac_rsi.monitoring.runtime.AGENT_STOP_ENDINGS``). A run another
            # trigger ended is that trigger's, whatever the session wrote.
            if fallback is None and not (infrastructure or deadline or budget_ended
                                         or operator_finish or session_time) \
                    and _agent_stopped(report):
                ending = self._agent_stop_ending(report)
                if ending is not None:
                    return {"ok": False, **ending, **self.scored_so_far()}
            if fallback is None:
                # Nothing measured, so nothing to hand over -- and the run says
                # so instead of designating. Designating an unmeasured
                # candidate would attach a selection claim to something with no
                # measurement behind it, and the fixed final protocol would
                # then report a held-out number for a candidate the gate never
                # admitted: a run that reads exactly like a finished one. That
                # is the same refusal the fallback already makes for a task
                # with no final protocol, for the same reason.
                return {"ok": False,
                        "reason": ("evaluator infrastructure ended the run and no measured "
                                   "candidate could be handed over" if infrastructure else
                                   "the loop's wall deadline ended the run and no "
                                   "measured candidate could be handed over"
                                   if deadline else
                                   "a run budget ended the Agent session and no measured "
                                   "candidate could be handed over" if budget_ended else
                                   "the session made no progress under its idle bound and no "
                                   "measured candidate could be handed over" if plateau else
                                   "the operator closed this run's research and no measured "
                                   "candidate could be handed over" if operator_finish else
                                   "the Agent session's wall clock ended it and no "
                                   "measured candidate could be handed over"
                                   if session_time else
                                   "Agent did not finish and select a completed candidate"),
                        **({"trigger": "session_time"} if session_time else
                           {"trigger": PLATEAU_STOP} if plateau else
                           {"trigger": OPERATOR_FINISH_STOP} if operator_finish else
                           {"trigger": INFRASTRUCTURE_STOP} if infrastructure else {}),
                        **self.scored_so_far()}
        # No candidate beat the reference and the Agent kept it: a result, but
        # no improvement. The final protocol measures the reference.
        kept_id = getattr(self.broker, "selected_reference_id", None)
        kept = ({"selected_reference_id": kept_id, "selected_kind": "reference", "improvement": False}
                if kept_id is not None else {})
        hook = getattr(self.plugin, "final", None)
        if hook is not None:
            outcome = {**dict(hook(self.context, self.broker)), **kept, **answered,
                       **self._final_annotations(host, package, ["selected"], {})}
            return outcome if fallback is None else {
                **outcome, "selected_by": "host_fallback", "fallback": fallback}
        selected = self.broker.selected_payload_path()
        result = {"ok": True, "selected_attempt_id": self.broker.selected_attempt_id,
                  **kept, **answered}
        if fallback is not None:
            # The session still reports its own ok False; this says the number
            # below belongs to a candidate the Host designated, not one the
            # Agent chose, so no reader can take it for a finished run.
            result["selected_by"] = "host_fallback"
            result["fallback"] = fallback
        if self.final_config is None:
            return result
        from multivac_rsi.eval_broker import EvalBroker, EvalBrokerError
        from multivac_rsi.monitor import Monitor
        host.trajectory_journal().append("task_fixed_final_protocol", candidate_sha256=self._digest(selected),
            attempt_id=self.broker.selected_attempt_id, initiator="configured_protocol", research_owner="agent")
        from multivac_rsi.evaluation_preflight import final_target
        target = final_target(package.host.run_intent.evaluation, self.final_config)
        annotations = self._final_annotations(host, package, list(self.final_config.get("candidates", ["selected"])),
                                              target)
        # The final measurement goes through the evaluation module like every
        # other score in the run. It cannot go through the Agent's own session:
        # that session is bound to the gate target, its anti-cheat refuses the
        # candidate it already scored, and its attempt budget is spent -- see
        # ``EvalBroker.open_final``. So this is a second, Host-only session on
        # the final target, measuring candidates designated by the identity the
        # gate session recorded for them, with the same Monitor rules in force.
        final = EvalBroker.open_final(
            target, receipt_root=host.run_dir / "final_evaluation",
            evaluation_backend=self._session_backend(evaluation_backend_from_config, target),
            monitor=Monitor(journal=host.trajectory_journal(), rules=self.broker.monitor.rules))
        self._stamp_observation(final)
        repeats = int(self.final_config.get("repeats", 1))
        candidates = list(self.final_config.get("candidates", ["selected"]))
        try:
            paired_reference = self._paired_reference_label(candidates)
        except ValueError as error:
            # Refused before anything is measured: a protocol that pairs its
            # arms item by item and cannot say which measurement pairs with
            # which would otherwise report a comparison nobody declared.
            final.close()
            return {"ok": False, "reason": "fixed final protocol cannot pair its arms",
                    "error": str(error), **annotations}
        metrics, same_candidate_as, rounds, validity, outcomes = {}, {}, {}, {}, {}
        #: Per repeat, the receipt directory each label's measurement wrote (for
        #: the symmetric rescore of a pool score, ``_rescore_final_arms``). A
        #: label that was not evaluated again (``same_candidate_as``) answers
        #: with the earlier label's receipt directory, which is the one to read.
        measured_as: dict = {}
        try:
            # Repeat-major: repeat 1 measures the reference and then the
            # candidate, repeat 2 does it again, and so on. Label-major would
            # run every reference measurement before any candidate one, and
            # then "the reference" a candidate is paired with could only be
            # the last of them -- k candidate measurements against one
            # reference measurement, with the reference's own spread thrown
            # away.
            for index, label in [(step, name) for step in range(1, repeats + 1) for name in candidates]:
                phase = label if repeats == 1 else "%s repeat %d" % (label, index)
                try:
                    designated = self._designate(
                        label, target, repeat=index,
                        paired_with=(None if paired_reference is None or label != "selected"
                                     else _receipt_label(paired_reference, index)))
                    answer = final.submit_attempt(
                        {"kind": designated.kind, "resume": bool(host.resumed)},
                        designated=designated)
                except EvalBrokerError as error:
                    # The labels already measured are kept. In
                    # self-harness-gpqa-gen0-20261017e the selected candidate's
                    # own final evaluation completed (accuracy 0.84,
                    # invalid_answer_rate 0.12) and the *reference* label
                    # generation_harness failed afterwards; returning here
                    # discarded the completed measurement with it, so the run
                    # reported no number at all. This still reports ok False
                    # and selects nothing: an incomplete protocol is not a
                    # result. A missing repeat is the same: k-1 measurements
                    # are not the protocol that was declared.
                    failure = {"ok": False, "reason": "fixed final evaluation failed",
                               "phase": phase, "error": str(error)}
                    if metrics:
                        failure["measured"] = {key: dict(value) for key, value in metrics.items()}
                    if repeats != 1 and rounds:
                        failure["measured_repeats"] = {key: [dict(row) for row in rows]
                                                       for key, rows in rounds.items()}
                    return {**failure, **annotations}
                rounds.setdefault(label, []).append(dict(answer["metrics"]))
                measured_as.setdefault(index, {})[label] = answer.get("receipt_dir")
                if answer.get("outcomes"):
                    # One entry per measurement, not a sum over the repeats:
                    # what promotion shows beside a gain is how many units each
                    # arm scored, and a repeat that scored fewer is exactly what
                    # a sum would hide.
                    outcomes.setdefault(label, []).append(dict(answer["outcomes"]))
                verdict = receipt_round_validity(answer)
                if verdict is not None:
                    if not verdict["valid"] and repeats != 1:
                        verdict = {**verdict, "repeat": index}
                    # An arm is as valid as its first invalid measurement.
                    if label not in validity or (validity[label]["valid"] and not verdict["valid"]):
                        validity[label] = verdict
                # What selection, promotion and require read stays one scalar
                # per metric per label: with repeats it is the mean over them.
                try:
                    metrics[label] = _mean_metrics(rounds[label])
                except ValueError as error:
                    # The repeats did not measure the same thing, so there is
                    # no mean to report. Refused with what was measured, like
                    # every other incomplete protocol here.
                    return {"ok": False, "reason": "fixed final protocol repeats measured different metrics",
                            "phase": phase, "error": str(error),
                            "measured_repeats": {key: [dict(row) for row in rows]
                                                 for key, rows in rounds.items()},
                            **annotations}
                if answer.get("same_candidate_as"):
                    # Evaluated once: this label's numbers are the earlier label's receipt.
                    same_candidate_as[label] = str(answer["same_candidate_as"])
            rescore = self._rescore_final_arms(final, measured_as, rounds)
            if rescore is not None and "skipped" not in rescore:
                metrics = {label: _mean_metrics(rows) for label, rows in rounds.items()}
        finally:
            final.close()
        reported = self._report_targets(host, package)
        return {**result, "metrics": metrics, **annotations,
                **({"final_rescore": rescore} if rescore is not None else {}),
                **({"repeats": repeats,
                    "metric_repeats": {label: [dict(row) for row in rows] for label, rows in rounds.items()},
                    "metric_spread": {label: _metric_spread(rows) for label, rows in rounds.items()}}
                   if repeats != 1 else {}),
                **({"same_candidate_as": same_candidate_as} if same_candidate_as else {}),
                **({"round_validity": validity} if validity else {}),
                **({"round_outcomes": outcomes} if outcomes else {}),
                **({"report_metrics": reported} if reported else {}),
                **thaw_json(self.final_config.get("report", {}))}

    def _rescore_final_arms(self, final, measured_as, rounds):
        """Score a pool metric's final arms against each other, not in measurement order.

        The arms are measured one after another, so in order the first one
        (the baseline) is ranked against itself alone and every arm's number
        depends on when it ran. For a plugin that ranks against a pool, each
        repeat's arms are rescored against the other arms only
        (``final_arm_scores``), the primary of each row is replaced, and the
        in-order figure stays beside it as ``<primary>_in_order``. Returns the
        record of what was done, or None when nothing was.
        """
        scorer = getattr(self._plugin, "final_arm_scores", None)
        if not self._ranks_against_pool() or not callable(scorer):
            return None
        del final  # the answers carry their receipt directories (``measured_as``)
        primary = str(self.plugin.metric["id"])
        record = {"rule": "each arm ranked against the other arms of its repeat, order-free",
                  "metric": primary}

        def skipped(why):
            # Nothing has been written back: every row, and so ``metrics``, is
            # still the in-order figure, and the record says so.
            return {**record, "skipped": why, "metrics_are": "in-order (each arm scored when it ran)"}

        # Two passes, so the rows are rewritten only when every repeat could be
        # rescored: a half-rewritten result would report one repeat's
        # order-free number averaged with another's in-order one, or a
        # ``metric_repeats`` that disagrees with ``metrics``.
        #
        # Each arm is read where its measurement wrote: the final session keeps
        # a measurement under its *label* (``final_evaluation/<label>``), not
        # under an attempt id, and a reference arm is never among the scored
        # attempts at all -- smoke tasr26offsmoke-20261128j skipped this rescore
        # for that reason, until it read the answer's own ``receipt_dir``.
        computed = []
        for index in sorted(measured_as):
            arms = {}
            for label, receipt_dir in measured_as[index].items():
                if not receipt_dir or not Path(receipt_dir).is_dir():
                    return skipped("repeat %d: arm %s has no evaluation directory to read" % (index, label))
                arms[label] = receipt_dir
            if len(arms) < 2:
                return skipped("repeat %d has fewer than two arms to rank against each other" % index)
            try:
                scores = dict(scorer(arms))
            except Exception as error:  # noqa: BLE001 -- see above
                return skipped("repeat %d: %s: %s" % (index, type(error).__name__, error))
            computed.append((index, scores))
        for index, scores in computed:
            for label, value in scores.items():
                row = rounds[label][index - 1]
                row[primary + "_in_order"] = row.get(primary)
                row[primary] = value
        return {**record, "repeats": [{"repeat": index, "scores": scores} for index, scores in computed]}

    def _final_splits(self, package):
        """The splits the final protocol and its report targets measure, as their targets name them."""
        from multivac_rsi.evaluation_preflight import run_targets
        return [target["split"] for role, target in run_targets(package.host.run_intent.evaluation,
                                                                final_config=self.final_config)
                if (role == "final" or role.startswith("report:")) and isinstance(target.get("split"), str)]

    def _final_annotations(self, host, package, labels, target):
        """What the final evaluation record quotes beside the scores: what they cannot see.

        The task package's ``extra.known_gameable_surface``, verbatim, and
        what each final candidate carries of the instances the Agent practised
        on (``multivac_rsi.practice_carryover``): the identifiers the evaluation
        plugin recorded, when the package declares them, and the per-instance
        results the gate's receipts measured. Generation 1 of
        aisle-color001-gen5cont-20261118a selected a harness holding a lookup
        table keyed by all sixteen practised targets; the final protocol scored
        it on disjoint targets and nothing said what that number left out.
        Both are findings, never refusals: a scan that cannot run is recorded
        and the final protocol goes on, and a scan with nothing to read says
        ``not_scanned`` and why -- before, a package that declared no
        fingerprints left no record at all (gen4 of that chain).
        """
        from multivac_rsi import practice_carryover
        out = {}
        extra = getattr(getattr(package, "task_spec", None), "extra", None)
        surface = extra.get("known_gameable_surface") if isinstance(extra, Mapping) else None
        if isinstance(surface, str) and surface.strip():
            out["known_gameable_surface"] = surface
        run_dir = getattr(host, "run_dir", None)
        if run_dir is None:
            return out
        try:
            final_splits = self._final_splits(package) if self.final_config is not None else []
            candidates = []
            for label in labels:
                try:
                    designated = self._designate(label, target)
                except Exception as error:  # noqa: BLE001 -- the final protocol reports its own designation failure
                    candidates.append({"label": label, "error": "%s: %s" % (type(error).__name__, error)})
                    continue
                candidates.append({"label": label, "path": designated.source_path,
                                   "attempt_id": designated.attempt_id,
                                   "candidate_sha256": designated.candidate_sha256})
            # A plugin's own final (no final protocol here) keeps the report
            # in a Host directory: ``final_evaluation`` is the held-out record
            # ``run_result`` reads first, and must exist only when it is one.
            root = "final_evaluation" if self.final_config is not None else "control"
            found = practice_carryover.scan_final_candidates(run_dir, candidates, final_splits=final_splits,
                                                             journal=host.trajectory_journal(), receipt_root=root)
        except Exception as error:  # noqa: BLE001 -- a report that failed must not take the scores with it
            reason = "%s: %s" % (type(error).__name__, error)
            host.trajectory_journal().append("practice_carryover_scan", ok=False, status="error", error=reason)
            found = {"status": "error", "error": reason}
        if found is not None:
            out["practice_carryover"] = found
        return out

    def _designate(self, label, target, *, repeat: int = 1, paired_with: str | None = None):
        """The designated candidate a final or report session measures under ``label``.

        ``selected`` is the Agent's selection. When that selection is a kept
        reference -- no candidate beat it -- it is measured as that reference,
        exactly as the reference label itself is: ``purpose`` reference, its
        ``reference_id``, no artifact provenance. Which reference it is comes
        from the gate session's own record (``EvalBroker.selected_reference_id``:
        the attempt the Host scored for a reference it bound), and the path and
        digest are the ones ``bind_reference`` recorded, never anything the
        Agent sent. An evaluator that re-authorizes trained artifacts measures
        a reference only at its Host-bound path, so this opens no way around a
        trained artifact's provenance check: a trained selection still arrives
        with its handoff provenance and is re-authorized as before.

        v02gpu-c2-aime26-20261117a kept ``pristine_model`` and its final failed
        in 0.02 s: the selection was designated as a trained candidate with no
        provenance, and ``authorize_artifact`` refused it.
        """
        from multivac_rsi.eval_broker import DesignatedCandidate, EvalBrokerError
        if label == "selected":
            identity = self.broker.selected_identity()
            reference_id = self.broker.selected_reference_id
            if reference_id is not None:
                # The broker's bound record, not the selection's own claim.
                recorded = self.broker.reference_identity(reference_id)
                if (Path(identity["path"]).resolve() != Path(recorded["path"]).resolve()
                        or identity["recorded_sha256"] != recorded["recorded_sha256"]):
                    raise EvalBrokerError(
                        "the kept reference %r is not the one the Host bound" % reference_id, "policy")
                identity = {**recorded, "attempt_id": identity["attempt_id"]}
        else:
            identity = self.broker.reference_identity(label)
            reference_id = label
        source = Path(identity["path"]).resolve()
        # The plugin's own candidate screen still runs, and its digest is
        # what the evaluator fingerprints; a plugin whose digest is the
        # platform's (most of them) declares one identity, not two.
        return DesignatedCandidate(
            label=label, repeat=repeat, paired_with=paired_with,
            attempt_id=str(identity["attempt_id"] or label),
            kind=str(identity["kind"] or target.get("candidate_kind") or ""),
            source_path=source, recorded_sha256=str(identity["recorded_sha256"]),
            candidate_sha256=self._digest(source),
            purpose="selected" if reference_id is None else "reference",
            reference_id=reference_id,
            # A handed-off artifact (a trained checkpoint) keeps the
            # provenance its trusted handoff recorded; the evaluator
            # re-authorizes it as it did at the gate. A reference has none.
            provenance={} if reference_id is not None else identity.get("provenance") or {})

    def _paired_reference_label(self, candidates) -> str | None:
        """The reference label a paired evaluation compares ``selected`` against.

        An evaluation whose metric pairs the arms item by item says so
        (``paired_reference_required`` on the evaluation plugin). It then needs
        one reference, measured before the candidate in every repeat, because
        the candidate's measurement reads the reference's own per-item records.
        Nothing else is refused: an evaluation that needs no pairing keeps
        every order it ever had, and None means no pairing.
        """
        if not getattr(self.plugin, "paired_reference_required", False) or "selected" not in candidates:
            return None
        references = [name for name in candidates if name != "selected"]
        if len(references) != 1:
            raise ValueError("this evaluation pairs the arms item by item, so final.candidates names "
                             "exactly one reference beside selected; found "
                             + (", ".join(references) if references else "none"))
        if candidates.index(references[0]) > candidates.index("selected"):
            raise ValueError("this evaluation pairs the arms item by item, so final.candidates measures "
                             + references[0] + " before selected")
        return references[0]

    def _report_targets(self, host, package):
        """Score the final candidates on each ``final.report_targets`` set, for the record only.

        Runs after the final protocol has measured everything selection and
        promotion read, each set in its own Host-only session under
        ``report_targets/<name>/final_evaluation``. A failed set is recorded as such;
        it never turns a completed final protocol into a failed one.
        """
        from multivac_rsi.eval_broker import EvalBroker, EvalBrokerError
        from multivac_rsi.evaluation_runtime import evaluation_backend_from_config
        from multivac_rsi.monitor import Monitor
        out = {}
        from multivac_rsi.evaluation_preflight import final_target
        for name, overlay in dict(self.final_config.get("report_targets") or {}).items():
            target = final_target(package.host.run_intent.evaluation, self.final_config, overlay)
            session = EvalBroker.open_final(
                target, receipt_root=host.run_dir / "report_targets" / name / "final_evaluation",
                evaluation_backend=self._session_backend(evaluation_backend_from_config, target),
                monitor=Monitor(journal=host.trajectory_journal(), rules=self.broker.monitor.rules))
            self._stamp_observation(session)
            measured = {}
            try:
                for label in self.final_config.get("candidates", ["selected"]):
                    try:
                        designated = self._designate(label, target)
                        answer = session.submit_attempt({"kind": designated.kind, "resume": bool(host.resumed)},
                                                        designated=designated)
                    except EvalBrokerError as error:
                        measured[label] = {"error": str(error)}
                        continue
                    measured[label] = dict(answer["metrics"])
            finally:
                session.close()
            host.trajectory_journal().append("final_report_target_completed", report_target=name,
                                             split=target.get("split"), labels=sorted(measured))
            out[name] = {"split": target.get("split"), "metrics": measured}
        return out

    def close(self, host):
        try:
            plugin = self._plugin
            hook = getattr(plugin, "close", None) if plugin is not None else None
            if hook is not None and self.context is not None:
                hook(self.context)
        finally:
            actions = self._task_actions
            self._task_actions = None
            if actions is not None:
                actions.close()
