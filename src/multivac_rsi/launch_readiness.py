"""What a launch check verifies so that "the check passed" means "the run can finish".

``run_config --check-plugins`` (what ``launch_example.py --check-only`` and
every launch run first) used to stop at "the configuration loads and its
plugins import". Three runs this week passed it and then could not finish:

* AIME26 runs b and c died when the evaluation plugin's ``prepare`` read the
  sandbox credential from the controller's environment and it was not there --
  after the run had started. A plugin now *declares* the environment it reads
  (``required_environment()``), and the check refuses a launch whose controller
  environment lacks one of them or holds it empty.
* An AISLE weights configuration trained adapters for an evaluation that only
  accepts harness candidates. Nothing static looked, so it would have held an
  H200 for hours before ``train.evaluate`` refused the first trained candidate.
  The check now compares what the run produces with what its evaluation
  consumes.
* A task package's GPU ceiling could not hold the leases the configuration
  needs at once (a managed Driver plus a training lease under
  ``max_concurrent_gpus: 1``). The gateway refuses that lease at run time,
  hours in; the check now says so before any lease. An evaluation plugin's own
  leases count here too (Harbor serves each candidate on ``serve.gpu`` GPUs, a
  framework group scores in one ``heval`` lease), with the two allowances the
  gateway makes -- one 1-GPU ``heval`` lease may sit one GPU past the ceiling,
  and a deploy handing over to a deploy may hold two.
* The other direction of the handoff: a run whose evaluation scores trained
  weights, with no training service, no Agent role that may hold a GPU and a
  plugin that trains nothing itself, reaches its gate with nothing to score.
* Leases are counted as well as GPUs. The gateway refuses a lease past the
  run's ``max_concurrent_leases`` whatever its GPUs, and a 0-GPU lease -- the
  AISLE harness evaluation's session lease -- counts like any other. An
  evaluation plugin that runs ``max_parallel_evaluations`` evaluations at once
  holds that many sets of its leases, on both counts.
* Those refusals put the session's leases beside one more thing at a time,
  because that is what must fit for the run to finish. The gateway sums every
  live lease, though, so the check also adds up the worst case -- the
  session's leases, ``training.max_parallel`` training leases,
  ``inference.max_parallel`` inference leases and every running evaluation's
  -- and *warns* when that passes a ceiling (:func:`worst_case_demand`). The
  GPU leases the Agent requests itself are bounded by nothing but the
  ceilings, and get a warning of their own.

Every refusal here is a :class:`LaunchRefusal`: its message is built from
names, plugin selections and numbers only -- never a value read from the
environment or a file -- so the controller prints it whole.
"""
from __future__ import annotations

import inspect
import re
from collections.abc import Iterable, Mapping

from multivac_rsi.spec import PLATFORM_MAX_CONCURRENT_GPUS

#: An environment variable name as a plugin may declare it.
ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}")
#: The lease roles a plugin may declare, as the gateway knows them
#: (``multivac_rsi.compute.lease.Role``).
LEASE_ROLES = ("agent", "train", "infer", "env", "worker", "deploy", "heval", "judge")
#: Candidate kinds nothing but a training run produces.
TRAINED_KINDS = frozenset({"weights", "final_model"})

#: Every item a readiness report is expected to carry, in the order they run. An
#: item missing from a report is a fact about this run (it was skipped, or the
#: platform no longer has that check), and a reader can only see it against a
#: list of what should be there.
ITEMS = ("environment", "framework_images", "training_handoff", "candidate_production",
         "training_sequence_length", "gpu", "leases", "driver_service_paths")


def item_status(value) -> str:
    """What one readiness finding proves: checked, unchecked, empty or absent.

    Four outcomes read alike in a report and must not: a finding with content
    (**checked**); a check that ran with nothing to look at and said so, through
    ``checked: false`` with a reason or an ``unchecked`` note (**not-checked** /
    **unchecked**); a bare ``{}``, which is a check that ran over an empty set
    without saying so (**empty**); and a key that is not in the report at all
    (**absent**). "The check passed" has only ever meant the first.
    """
    if value is None:
        return "absent"
    if not isinstance(value, Mapping):
        return "checked"
    if value.get("checked") is False:
        return "not-checked"
    if "unchecked" in value:
        return "unchecked"
    return "checked" if value else "empty"


def item_statuses(findings: Mapping | None, items: Iterable[str] = ITEMS) -> dict:
    """``{item: status}`` over the expected items plus whatever else the report holds.

    ``warnings`` and ``worst_case`` are not items: they are what the run would
    demand, reported whether or not anything refused.
    """
    findings = findings or {}
    extra = [key for key in findings if key not in set(items) | {"warnings", "worst_case"}]
    return {key: item_status(findings.get(key)) for key in (*items, *extra)}
#: What an evaluation plugin may declare produces the candidates it scores:
#: the run's configured training service, the Agent in its own workspace, or
#: the plugin itself (it trains what it scores).
CANDIDATE_PRODUCERS = ("training_service", "agent", "evaluation")


class LaunchRefusal(ValueError):
    """A launch that would not finish, refused before anything is leased.

    ``public_message`` is safe to print: it names variables, plugins, leases
    and budget fields, and quotes numbers, and nothing else.
    """

    def __init__(self, message: str):
        super().__init__(message)
        self.public_message = message


# ---- the declaration hooks ---------------------------------------------------
def declaration_hook(label: str, provider: object, name: str):
    """A provider's declaration hook, ready to call with no arguments, or None.

    Which object a provider is depends on its kind: an evaluation plugin and a
    task setup are built for the check, so their hooks are ordinary methods,
    while a driver service is deliberately selected and never constructed
    before launch (``run_config._load_configured_factory``) -- its provider is
    the plugin's class, so a hook there has to be a ``classmethod`` or a
    ``staticmethod``. A plain method found on a class is a plugin defect, and
    saying that is more use to its author than a ``TypeError`` about ``self``.
    """
    hook = getattr(provider, name, None)
    if hook is None:
        return None
    if not callable(hook):
        raise TypeError("%s: %s must be callable" % (label, name))
    try:
        parameters = inspect.signature(hook).parameters.values()
    except (TypeError, ValueError):
        return hook
    if any(parameter.default is parameter.empty
           and parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD,
                                  parameter.KEYWORD_ONLY)
           for parameter in parameters):
        raise TypeError("%s: %s() takes no arguments; declared on a plugin class it must be a"
                        " classmethod or a staticmethod" % (label, name))
    return hook


# ---- environment -------------------------------------------------------------
def declared_environment(providers: Iterable[tuple[str, object]]) -> dict[str, list[str]]:
    """``{variable: [who requires it]}`` from every provider's ``required_environment()``.

    A provider that has no such hook declares nothing. A hook returns an
    iterable of variable names; anything that is not a plain name is a plugin
    defect and is refused as one. Every plugin kind the run selects and whose
    code reads the controller's environment declares the same way -- the
    evaluation plugin, the task setup, the driver service -- and this takes
    them in one list so the refusal names them all at once.
    """
    required: dict[str, list[str]] = {}
    for label, provider in providers:
        hook = declaration_hook(label, provider, "required_environment")
        if hook is None:
            continue
        names = hook()
        if isinstance(names, (str, bytes)) or not isinstance(names, Iterable):
            raise TypeError(label + ": required_environment() must return variable names")
        for name in names:
            if not isinstance(name, str) or not ENV_NAME.fullmatch(name):
                raise TypeError(label + ": required_environment() returned something that is "
                                "not an environment variable name")
            required.setdefault(name, [])
            if label not in required[name]:
                required[name].append(label)
    return required


def check_environment(required: Mapping[str, list[str]], environ: Mapping[str, str],
                      *, providers: Iterable[tuple[str, object]] = ()) -> dict:
    """Refuse when a required variable is absent or blank; report names only.

    Nothing to look at is not a clean look. A run whose plugins declare no
    variable and whose Agent Driver needs no key has an empty ``required``, and
    reporting that as ``{"required": []}`` read in the report exactly like a
    check that verified something (``item_status`` -> "checked"). It now says
    which providers were asked and that nothing was verified, so an empty
    answer reads as one ("unchecked").
    """
    missing = sorted(name for name in required if not str(environ.get(name) or "").strip())
    if missing:
        raise LaunchRefusal(
            "the controller environment lacks " + "; ".join(
                "%s (required by %s)" % (name, ", ".join(required[name])) for name in missing)
            + " -- the run would fail when that code first reads it. Export it before launching"
              " (the site profile's credential_files, or the launching shell)")
    if not required:
        asked = ", ".join(label for label, _ in providers)
        return {"required": [], "unchecked":
                "nothing declares an environment variable and the Agent Driver needs no key, so no"
                " variable was verified (asked: " + (asked or "no provider was built for this check") + ")"}
    return {"required": sorted(required)}


# ---- the leases a plugin takes itself ---------------------------------------
def declared_gpu_leases(providers: Iterable[tuple[str, object]]) -> list[dict]:
    """``[{"label", "gpu", "role"}]`` from every provider's ``required_gpu_leases()``.

    An evaluation plugin takes leases of its own: Harbor serves every
    candidate on ``serve.gpu`` GPUs (a ``deploy`` lease) while the Agent
    session holds its own, and a framework group scores in one ``heval``
    lease. What it will take is in the options it was constructed with, so it
    can say so before anything is leased. A declaration is
    ``{"gpu": int, "role"?: one of LEASE_ROLES, "label"?: what the lease is for}``,
    one per lease one evaluation holds at once; ``gpu`` may be 0, and such a
    lease still counts against ``max_concurrent_leases``
    (:func:`check_lease_demand`). A plugin that runs evaluations side by side
    says how many (:func:`declared_parallel_evaluations`); the declaration is
    still for one.
    """
    leases: list[dict] = []
    for label, provider in providers:
        hook = declaration_hook(label, provider, "required_gpu_leases")
        if hook is None:
            continue
        declared = hook()
        if isinstance(declared, (str, bytes, Mapping)) or not isinstance(declared, Iterable):
            raise TypeError(label + ": required_gpu_leases() must return lease declarations")
        for item in declared:
            if not isinstance(item, Mapping) or set(item) - {"gpu", "role", "label"}:
                raise TypeError(label + ": a declared lease is {gpu, role, label}")
            gpu = item.get("gpu")
            if type(gpu) is not int or gpu < 0:
                raise TypeError(label + ": a declared lease's gpu must be a whole number of GPUs")
            role = str(item.get("role") or "heval")
            if role not in LEASE_ROLES:
                raise TypeError(label + ": a declared lease's role must be one of " + ", ".join(LEASE_ROLES))
            leases.append({"label": "%s: %s" % (label, item.get("label") or "a lease"),
                           "gpu": gpu, "role": role})
    return leases


def declared_parallel_evaluations(label: str, provider: object) -> int:
    """How many evaluations the plugin runs at once: its ``max_parallel_evaluations``, or 1.

    Harbor and ``checked-plan-harness`` take the option and pass it to their
    threaded backend; each running evaluation takes its own leases, so the
    leases a plugin declares are held that many times over.
    """
    value = 1 if provider is None else getattr(provider, "max_parallel_evaluations", 1)
    if type(value) is not int or value < 1:
        raise TypeError(label + ": max_parallel_evaluations must be a positive whole number")
    return value


def declared_candidate_producer(label: str, provider: object) -> str | None:
    """What an evaluation plugin declares produces the candidates it scores, or None.

    One of :data:`CANDIDATE_PRODUCERS`. A plugin with an option for it (Harbor
    and the GPQA profile take ``candidate_source``) returns what it was
    configured with, so the check can tell a run that forgot its training
    service from one where the Agent trains.
    """
    hook = declaration_hook(label, provider, "required_candidate_producer")
    if hook is None:
        return None
    producer = hook()
    if producer is None:
        return None
    if producer not in CANDIDATE_PRODUCERS:
        raise TypeError("%s: required_candidate_producer() must return one of %s, or None"
                        % (label, ", ".join(CANDIDATE_PRODUCERS)))
    return producer


# ---- what the run produces vs what its evaluation consumes --------------------
def check_training_handoff(gate_kind: str | None, training_kinds: Mapping[str, Iterable[str]],
                           evaluation: str) -> dict:
    """The run's training service must produce a kind its evaluation scores.

    ``train.evaluate`` hands a completed job's candidate to the gate session
    only when the gate target's ``candidate_kind`` is among the training
    libraries' declared outputs (``multivac_rsi.training_action``). When it is not,
    every trained candidate is refused there -- after the leases that trained
    it -- so a run whose only product is trained weights cannot score one.
    """
    produced = {name: sorted(kinds) for name, kinds in training_kinds.items()}
    if not produced:
        return {}
    if not gate_kind:
        return {"training_outputs": produced, "evaluation_candidate_kind": None,
                "unchecked": "the evaluation declares no candidate kind before prepare"}
    if not any(gate_kind in kinds for kinds in produced.values()):
        raise LaunchRefusal(
            "this run trains with %s, which produce %s candidates, but evaluation plugin %r scores"
            " only %r candidates: train.evaluate would refuse every trained candidate, after the"
            " training leases had run. Select an evaluation that scores what the training"
            " produces, or drop the training service"
            % (", ".join(sorted(produced)),
               "/".join(sorted({kind for kinds in produced.values() for kind in kinds})),
               evaluation, gate_kind))
    return {"training_outputs": produced, "evaluation_candidate_kind": gate_kind}


def check_candidate_production(gate_kind: str | None, training_kinds: Mapping[str, Iterable[str]],
                               evaluation: str, *, producer: str | None = None,
                               plugin_leases: Iterable[Mapping] = (),
                               agent_gpu_roles: Iterable[str] = ()) -> dict:
    """Something in this run must produce the candidate its evaluation scores.

    The other direction of :func:`check_training_handoff`, which compares the
    kinds when there is a training service. Here there is none, and two
    configurations cannot then finish:

    * the evaluation accepts a candidate only from the run's training service
      (``candidate_source``), so nothing else may submit one;
    * the evaluation scores trained weights, and nothing in the run can
      train: no training service, no lease of the plugin's own, and no Agent
      role that may hold a GPU.

    Either way the gate is reached with nothing to score, after the run has
    spent its wall clock. Everything named here is a configuration field or a
    plugin name.
    """
    trained = {kind for kinds in training_kinds.values() for kind in kinds}
    roles = sorted(agent_gpu_roles)
    out = {"evaluation_candidate_kind": gate_kind, "candidate_producer": producer,
           "training_outputs": sorted(trained), "agent_gpu_roles": roles}
    if gate_kind is None:
        # The second refusal below needs the kind the gate will want, so without
        # one this item proves only the first. ``check_training_handoff`` already
        # annotates the same input; unannotated, this finding read as a pass.
        out["unchecked"] = "the evaluation declares no candidate kind before prepare"
    if producer == "training_service" and not training_kinds:
        raise LaunchRefusal(
            "evaluation plugin %r accepts a candidate only from the run's configured training"
            " service (its candidate_source), but this run configures no training service:"
            " nothing may submit a candidate, so the gate would score none. Configure the run's"
            " training service, or set the evaluation's candidate_source to agent where the"
            " Agent trains in its own workspace" % evaluation)
    if (gate_kind in TRAINED_KINDS and producer is None and not training_kinds
            and not any(int(lease.get("gpu") or 0) > 0 for lease in plugin_leases) and not roles):
        raise LaunchRefusal(
            "evaluation plugin %r scores %r candidates, which only training produces, but nothing"
            " in this run can train one: it configures no training service, its evaluation plugin"
            " declares no lease of its own, and its Agent may request no role that holds a GPU"
            " (the task package's agent_requestable roles, and their max_gpu). Configure the run's"
            " training service, or let the Agent request a GPU role" % (evaluation, gate_kind))
    return out


# ---- GPU demand against the budget ceiling -----------------------------------
def _leases(items: Iterable, role: str) -> list[dict]:
    """``(label, gpu)``, ``(label, gpu, role)`` or a declaration, as one shape."""
    out = []
    for item in items or ():
        if isinstance(item, Mapping):
            out.append({"label": str(item.get("label")), "gpu": int(item.get("gpu") or 0),
                        "role": str(item.get("role") or role)})
            continue
        label, gpu, *rest = item
        out.append({"label": str(label), "gpu": int(gpu), "role": str(rest[0]) if rest else role})
    return out


def _handover_allowance(held: Iterable[Mapping], *, rsi_identity: bool) -> bool:
    """True when the gateway's deploy-handover allowance would apply to a 1-GPU deploy lease.

    Two conditions, both the gateway's
    (``gateway._is_deploy_handover_overlap``): one 1-GPU deploy lease is all
    that is held, *and* the run has an ``rsi_id`` to key the overlap by --
    without one the gateway refuses the second deploy outright ("no rsi_id ->
    no overlap exception"), and only a self-iteration run sets one
    (``self_iteration`` calls ``host.set_rsi_id``).
    """
    holders = [lease for lease in held if lease["gpu"] > 0]
    return (rsi_identity and len(holders) == 1
            and holders[0]["role"] == "deploy" and holders[0]["gpu"] == 1)


def _where(field: str, fixed) -> str:
    """Where an operator changes ``field``: the package, when it declares the ceiling, else the run."""
    return (" (a ceiling the task package declares; a run may only tighten it -- raising it is a"
            " change to the package's task_spec budget, or its extra.budget_ceilings)"
            if field in fixed else " (raise it in overrides.budget)")


def _parallel_note(parallel: int) -> str:
    return (" for %d evaluations at once (max_parallel_evaluations)" % parallel) if parallel > 1 else ""


def check_gpu_demand(budget, *, held: Iterable, on_demand: Iterable, evaluation: Iterable = (),
                     ceilings: Iterable[str] = (), rsi_identity: bool = False, parallel: int = 1) -> dict:
    """Refuse a configuration whose own leases cannot fit the run's GPU ceilings.

    ``held`` are leases the run keeps for the whole Agent session (the Agent
    worker, a managed Driver service); ``on_demand`` are leases it takes while
    those are held (a training job); ``evaluation`` are the ones the
    evaluation plugin declares it takes to score a candidate
    (:func:`declared_gpu_leases`). All three are what the configuration itself
    declares, so the comparison is exact, not a forecast: the gateway sums the
    GPUs of live leases and refuses the one that would pass
    ``max_concurrent_gpus`` (``multivac_rsi.compute.gateway._enforce_resource_limits``).
    Its two allowances are honoured here as well -- a deploy handing over to a
    deploy may hold two GPUs, and while evaluation shares the work allowance
    one 1-GPU ``heval`` lease may sit one GPU past the ceiling (never past
    ``PLATFORM_MAX_CONCURRENT_GPUS``) --
    and so is ``max_concurrent_eval_gpus``, which gives evaluation an
    allowance of its own that training cannot crowd out. The first of those
    allowances is keyed by the run's ``rsi_id``, which only a self-iteration
    run has, so ``rsi_identity`` says whether this run will have one.
    ``ceilings`` names the budget fields the task package declares a run may
    not raise, which decides what the message tells the operator to change.

    ``parallel`` evaluations run at once (:func:`declared_parallel_evaluations`),
    each holding the leases ``evaluation`` declares, so each of those is
    needed ``parallel`` times. Both gateway allowances are for a single lease
    -- a second 1-GPU ``heval`` lease may not sit past the ceiling, and a
    handover is one deploy giving way to one -- so with ``parallel`` above 1
    neither applies. At 1 every number and message is what it was.
    """
    held, on_demand = _leases(held, "deploy"), _leases(on_demand, "train")
    evaluation = _leases(evaluation, "heval")
    if type(parallel) is not int or parallel < 1:
        raise TypeError("parallel evaluations must be a positive whole number")
    per = int(getattr(budget, "max_gpu_per_lease", 1))
    concurrent = int(getattr(budget, "max_concurrent_gpus", 4))
    eval_cap = getattr(budget, "max_concurrent_eval_gpus", None)
    eval_cap = None if eval_cap is None else int(eval_cap)
    fixed = set(ceilings)

    def where(field):
        return _where(field, fixed)

    refusals = ["%s asks for %d GPU, over max_gpu_per_lease=%d%s" % (lease["label"], lease["gpu"], per,
                                                                     where("max_gpu_per_lease"))
                for lease in (*held, *on_demand, *evaluation) if lease["gpu"] > per]
    standing = sum(lease["gpu"] for lease in held)
    holders = " + ".join("%s (%d GPU)" % (lease["label"], lease["gpu"]) for lease in held if lease["gpu"] > 0)
    plural = "is" if len([1 for lease in held if lease["gpu"] > 0]) == 1 else "are"
    if standing > concurrent:
        refusals.append("the leases held for the whole session need %d GPU at once (%s), over"
                        " max_concurrent_gpus=%d%s" % (standing, holders, concurrent, where("max_concurrent_gpus")))
    for lease in on_demand:
        if lease["gpu"] > 0 and standing + lease["gpu"] > concurrent:
            refusals.append("%s needs %d GPU while %s %s held, so %d at once, over max_concurrent_gpus=%d: it"
                            " could never start%s" % (lease["label"], lease["gpu"], holders or "nothing", plural,
                                                      standing + lease["gpu"], concurrent,
                                                      where("max_concurrent_gpus")))
    for lease in evaluation:
        gpu = parallel * lease["gpu"]
        if gpu <= 0:
            continue
        label = lease["label"] + _parallel_note(parallel)
        if lease["role"] == "heval" and eval_cap is not None:
            # Evaluation has an allowance of its own; work leases do not count
            # against it, and it does not count against theirs.
            if gpu > eval_cap:
                refusals.append("%s %s %d GPU, over max_concurrent_eval_gpus=%d%s"
                                % (label, "need" if parallel > 1 else "needs", gpu, eval_cap,
                                   where("max_concurrent_eval_gpus")))
            continue
        ceiling, allowance = concurrent, ""
        if lease["role"] == "heval" and gpu == 1:
            ceiling = min(PLATFORM_MAX_CONCURRENT_GPUS, concurrent + 1)
            allowance = (", even with the one GPU the gateway lets a single 1-GPU evaluation lease"
                         " sit past the ceiling")
        elif lease["role"] == "deploy" and gpu == 1 and _handover_allowance(held, rsi_identity=rsi_identity):
            ceiling = max(concurrent, 2)
            allowance = ", even with the deploy handover allowance of one more GPU"
        elif lease["role"] == "deploy" and gpu == 1 and _handover_allowance(held, rsi_identity=True):
            # The shape of a handover, without the rsi_id the gateway keys it
            # by: it would wait on request_deploy until queue_timeout_s.
            allowance = (" -- the gateway's deploy handover allowance needs the run's rsi_id, which only a"
                         " self_iteration run sets, so it does not apply here")
        if standing + gpu > ceiling:
            refusals.append("%s %s %d GPU while %s %s held, so %d at once, over"
                            " max_concurrent_gpus=%d%s: the candidate could never be scored%s"
                            % (label, "need" if parallel > 1 else "needs", gpu, holders or "nothing", plural,
                               standing + gpu, concurrent, allowance, where("max_concurrent_gpus")))
    if refusals:
        raise LaunchRefusal("the run's GPU budget cannot hold what this configuration asks for -- "
                            + "; ".join(refusals))
    out = {"max_gpu_per_lease": per, "max_concurrent_gpus": concurrent,
           "held": [{"lease": lease["label"], "gpu": lease["gpu"]} for lease in held],
           "on_demand": [{"lease": lease["label"], "gpu": lease["gpu"]} for lease in on_demand],
           "evaluation": [{"lease": lease["label"], "gpu": lease["gpu"], "role": lease["role"]}
                          for lease in evaluation]}
    if eval_cap is not None:
        out["max_concurrent_eval_gpus"] = eval_cap
    if parallel > 1:
        out["parallel_evaluations"] = parallel
    return out


# ---- leases live at once against max_concurrent_leases ------------------------
def check_lease_demand(budget, *, held: Iterable, on_demand: Iterable = (), evaluation: Iterable = (),
                       parallel: int = 1, ceilings: Iterable[str] = ()) -> dict:
    """Refuse a configuration whose own leases cannot be live at once under ``max_concurrent_leases``.

    The gateway counts every live lease, whatever its GPUs, and refuses the
    one past the ceiling ("max concurrent leases (N) reached",
    ``gateway.request``). ``held`` are the leases the run keeps for the whole
    Agent session (the Agent's worker lease, a managed Driver); ``evaluation``
    are the leases one evaluation holds at once (the plugin's declaration,
    :func:`declared_gpu_leases`), and ``parallel`` evaluations run side by
    side; ``on_demand`` are leases taken one at a time while the session's are
    held (a training job). As in :func:`check_gpu_demand`, an on-demand lease
    is not added to the evaluations': the configuration does not say they
    overlap. Leases the Agent itself asks for are its own choice and are not
    counted; the gateway answers those as they come.
    """
    held, on_demand = _leases(held, "deploy"), _leases(on_demand, "train")
    evaluation = _leases(evaluation, "heval")
    if type(parallel) is not int or parallel < 1:
        raise TypeError("parallel evaluations must be a positive whole number")
    limit = int(getattr(budget, "max_concurrent_leases", 4))
    fixed = set(ceilings)
    standing = len(held)
    at_once = standing + parallel * len(evaluation)
    holders = ", ".join(lease["label"] for lease in held) or "nothing"
    refusals = []
    if at_once > limit:
        parts = ["%d held for the whole session (%s)" % (standing, holders)]
        if evaluation:
            leases = "%d lease%s" % (len(evaluation), "" if len(evaluation) == 1 else "s")
            names = ", ".join(lease["label"] for lease in evaluation)
            parts.append(("%d evaluations at once (max_parallel_evaluations) x %s each (%s)"
                          % (parallel, leases, names)) if parallel > 1
                         else "one evaluation's %s (%s)" % (leases, names))
        refusals.append("the run would hold %d leases at once -- %s -- over max_concurrent_leases=%d%s"
                        % (at_once, " + ".join(parts), limit, _where("max_concurrent_leases", fixed)))
    for lease in on_demand:
        if standing + 1 > limit:
            refusals.append("%s would be lease %d of max_concurrent_leases=%d while %d %s held (%s): it could"
                            " never start%s" % (lease["label"], standing + 1, limit, standing,
                                                "is" if standing == 1 else "are", holders,
                                                _where("max_concurrent_leases", fixed)))
    if refusals:
        raise LaunchRefusal("the run's lease budget cannot hold what this configuration asks for -- "
                            + "; ".join(refusals))
    out = {"max_concurrent_leases": limit, "at_once": at_once,
           "held": [{"lease": lease["label"], "role": lease["role"]} for lease in held],
           "evaluation": [{"lease": lease["label"], "role": lease["role"]} for lease in evaluation]}
    if parallel > 1:
        out["parallel_evaluations"] = parallel
    return out


# ---- everything at once: a warning, not a refusal ------------------------------
def worst_case_demand(budget, *, held: Iterable = (), groups: Iterable[Mapping] = (),
                      evaluation: Iterable = (), parallel: int = 1,
                      agent_gpu_roles: Iterable[str] = (), rsi_identity: bool = False) -> dict:
    """GPUs and leases if everything the configuration declares were live at once, and what that passes.

    :func:`check_gpu_demand` and :func:`check_lease_demand` refuse what cannot
    finish: the session's leases beside one more thing at a time. The gateway
    sums every live lease (``Gateway._active_gpu_sum`` and the live-lease
    count) and refuses the one that would pass a ceiling, so a run whose parts
    overlap meets that refusal although each part fits alone. This adds the
    worst case up:

    * ``held``: the leases the Agent session keeps (its worker lease, a
      managed Driver). A managed Driver is held once per generation: each
      self-iteration generation is a run of its own whose Driver is closed
      before the next generation's starts;
    * ``groups``: ``{"label", "count", "gpu", "role"}`` -- leases the run takes
      up to ``count`` at a time, each of ``gpu`` GPUs (``training.max_parallel``
      training leases of the largest configured library,
      ``inference.max_parallel`` inference leases);
    * ``evaluation``: one evaluation's declared leases, ``parallel`` times.
      Some are deploy leases: a weights evaluation serves each candidate on a
      deploy lease of its own (``harbor_weights``, ``rsibench_gpqa_weights``
      call ``host.request_deploy``) while the managed Driver is held.

    Past a ceiling it *warns*: whether the parts overlap is the Agent's
    pacing, and the gateway refuses the lease past the ceiling when it is
    asked. A ``heval`` lease counts against ``max_concurrent_eval_gpus`` when
    the run sets one. The gateway's two allowances are counted the way
    :func:`check_gpu_demand` counts them, for the overlap they are for:

    * the deploy handover (``max(max_concurrent_gpus, 2)``) when the only GPU
      leases in the sum are the held 1-GPU deploy and one more 1-GPU deploy,
      and the run has the ``rsi_id`` the gateway keys it by
      (``rsi_identity``, a self-iteration run);
    * not the one-scoring-GPU allowance: the gateway lets a 1-GPU ``heval``
      lease past ``max_concurrent_gpus`` only when it is the request that
      would pass it, and in the worst case any lease may be the last one
      asked for, so a training lease asked for after the scoring lease is
      refused at ``max_concurrent_gpus``.

    ``agent_gpu_roles`` are the GPU roles the Agent may request itself. Nothing
    in the configuration bounds how many of those it holds but the ceilings,
    so they are not added up; when the run's own leases need a GPU too, a
    warning says they compete.
    """
    held, evaluation = _leases(held, "deploy"), _leases(evaluation, "heval")
    if type(parallel) is not int or parallel < 1:
        raise TypeError("parallel evaluations must be a positive whole number")
    concurrent = int(getattr(budget, "max_concurrent_gpus", 4))
    limit = int(getattr(budget, "max_concurrent_leases", 4))
    eval_cap = getattr(budget, "max_concurrent_eval_gpus", None)
    eval_cap = None if eval_cap is None else int(eval_cap)
    parts = [{"part": lease["label"], "leases": 1, "gpu": lease["gpu"], "role": lease["role"]} for lease in held]
    for group in groups or ():
        count, gpu = int(group["count"]), int(group["gpu"])
        if count > 0:
            parts.append({"part": "%s, %d at a time" % (group["label"], count), "leases": count,
                          "gpu": count * gpu, "role": str(group.get("role") or "train")})
    for lease in evaluation:
        label = lease["label"] + ((" x %d evaluations at once (max_parallel_evaluations)" % parallel)
                                  if parallel > 1 else "")
        parts.append({"part": label, "leases": parallel, "gpu": parallel * lease["gpu"], "role": lease["role"]})
    separate = eval_cap is not None
    scoring = [part for part in parts if part["role"] == "heval"]
    work = [part for part in parts if not (separate and part["role"] == "heval")]
    gpus = sum(part["gpu"] for part in work)
    leases = sum(part["leases"] for part in parts)
    ceiling = concurrent
    # The handover: the held 1-GPU deploy and exactly one more 1-GPU deploy
    # are every GPU in the work sum (``_handover_allowance``, as in
    # check_gpu_demand).
    rest = [part for part in parts[len(held):]
            if part["gpu"] > 0 and not (separate and part["role"] == "heval")]
    if (_handover_allowance(held, rsi_identity=rsi_identity) and len(rest) == 1
            and rest[0]["role"] == "deploy" and rest[0]["gpu"] == 1 and rest[0]["leases"] == 1):
        ceiling = max(concurrent, 2)

    def listed(items, key):
        return " + ".join("%s (%d)" % (part["part"], part[key]) for part in items if part[key] > 0) or "nothing"

    warnings = []
    if gpus > ceiling:
        warnings.append("at worst this configuration holds %d GPU at once -- %s -- over max_concurrent_gpus=%d%s:"
                        " when they overlap, the gateway refuses the lease that would pass it"
                        % (gpus, listed(work, "gpu"), concurrent,
                           "" if ceiling == concurrent else " (%d with the deploy handover allowance)" % ceiling))
    if separate:
        evaluating = sum(part["gpu"] for part in scoring)
        if evaluating > eval_cap:
            warnings.append("at worst its evaluations hold %d GPU at once -- %s -- over max_concurrent_eval_gpus=%d"
                            % (evaluating, listed(scoring, "gpu"), eval_cap))
    if leases > limit:
        warnings.append("at worst this configuration holds %d leases at once -- %s -- over max_concurrent_leases=%d:"
                        " when they overlap, the gateway refuses the lease that would pass it"
                        % (leases, listed(parts, "leases"), limit))
    roles = sorted({str(role) for role in agent_gpu_roles or ()})
    if roles and gpus + sum(part["gpu"] for part in scoring if separate) > 0:
        warnings.append("the Agent may also hold GPU leases it requests itself (roles %s); nothing in the"
                        " configuration bounds how many but max_concurrent_gpus=%d and max_concurrent_leases=%d,"
                        " so while it holds them the leases above may be refused"
                        % (", ".join(roles), concurrent, limit))
    out = {"gpus": gpus, "leases": leases, "max_concurrent_gpus": concurrent, "max_concurrent_leases": limit,
           "parts": parts}
    if separate:
        out["max_concurrent_eval_gpus"] = eval_cap
    if roles:
        out["agent_gpu_roles"] = roles
    if warnings:
        out["warnings"] = warnings
    return out


__all__ = ["CANDIDATE_PRODUCERS", "ENV_NAME", "LEASE_ROLES", "LaunchRefusal", "TRAINED_KINDS",
           "check_candidate_production", "check_environment", "check_gpu_demand", "check_lease_demand",
           "check_training_handoff", "declaration_hook", "declared_candidate_producer", "declared_environment",
           "declared_gpu_leases", "declared_parallel_evaluations", "worst_case_demand"]
