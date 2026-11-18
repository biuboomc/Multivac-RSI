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
  hours in; the check now says so before any lease.

Every refusal here is a :class:`LaunchRefusal`: its message is built from
names, plugin selections and numbers only -- never a value read from the
environment or a file -- so the controller prints it whole.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping

#: An environment variable name as a plugin may declare it.
ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,127}")


class LaunchRefusal(ValueError):
    """A launch that would not finish, refused before anything is leased.

    ``public_message`` is safe to print: it names variables, plugins, leases
    and budget fields, and quotes numbers, and nothing else.
    """

    def __init__(self, message: str):
        super().__init__(message)
        self.public_message = message


# ---- environment -------------------------------------------------------------
def declared_environment(providers: Iterable[tuple[str, object]]) -> dict[str, list[str]]:
    """``{variable: [who requires it]}`` from every provider's ``required_environment()``.

    A provider that has no such hook declares nothing. A hook returns an
    iterable of variable names; anything that is not a plain name is a plugin
    defect and is refused as one.
    """
    required: dict[str, list[str]] = {}
    for label, provider in providers:
        hook = getattr(provider, "required_environment", None)
        if not callable(hook):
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


def check_environment(required: Mapping[str, list[str]], environ: Mapping[str, str]) -> dict:
    """Refuse when a required variable is absent or blank; report names only."""
    missing = sorted(name for name in required if not str(environ.get(name) or "").strip())
    if missing:
        raise LaunchRefusal(
            "the controller environment lacks " + "; ".join(
                "%s (required by %s)" % (name, ", ".join(required[name])) for name in missing)
            + " -- the run would fail when that code first reads it. Export it before launching"
              " (the site profile's credential_files, or the launching shell)")
    return {"required": sorted(required)}


# ---- what the run produces vs what its evaluation consumes --------------------
def check_training_handoff(gate_kind: str | None, training_kinds: Mapping[str, Iterable[str]],
                           evaluation: str) -> dict:
    """The run's training service must produce a kind its evaluation scores.

    ``train.evaluate`` hands a completed job's candidate to the gate session
    only when the gate target's ``candidate_kind`` is among the training
    libraries' declared outputs (``rsiplat.training_action``). When it is not,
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


# ---- GPU demand against the budget ceiling -----------------------------------
def check_gpu_demand(budget, *, held: Iterable[tuple[str, int]], on_demand: Iterable[tuple[str, int]],
                     ceilings: Iterable[str] = ()) -> dict:
    """Refuse a configuration whose own leases cannot fit the run's GPU ceilings.

    ``held`` are leases the run keeps for the whole Agent session (the Agent
    worker, a managed Driver service); ``on_demand`` are leases it takes while
    those are held (a training job). Both are what the configuration itself
    declares, so the comparison is exact, not a forecast: the gateway sums the
    GPUs of live leases and refuses the one that would pass
    ``max_concurrent_gpus`` (``rsiplat.compute.gateway``), and only a Driver
    handing over to another Driver is let past it. ``ceilings`` names the
    budget fields the task package declares a run may not raise, which decides
    what the message tells the operator to change.
    """
    held, on_demand = [(label, int(gpu)) for label, gpu in held], [(label, int(gpu)) for label, gpu in on_demand]
    per = int(getattr(budget, "max_gpu_per_lease", 1))
    concurrent = int(getattr(budget, "max_concurrent_gpus", 4))
    fixed = set(ceilings)

    def where(field):
        return (" (a ceiling the task package declares; a run may only tighten it -- raising it is a"
                " change to the package's task_spec budget, or its extra.budget_ceilings)"
                if field in fixed else " (raise it in overrides.budget)")

    refusals = ["%s asks for %d GPU, over max_gpu_per_lease=%d%s" % (label, gpu, per, where("max_gpu_per_lease"))
                for label, gpu in (*held, *on_demand) if gpu > per]
    standing = sum(gpu for _label, gpu in held)
    holders = " + ".join("%s (%d GPU)" % (label, gpu) for label, gpu in held if gpu > 0)
    if standing > concurrent:
        refusals.append("the leases held for the whole session need %d GPU at once (%s), over"
                        " max_concurrent_gpus=%d%s" % (standing, holders, concurrent, where("max_concurrent_gpus")))
    for label, gpu in on_demand:
        if gpu > 0 and standing + gpu > concurrent:
            refusals.append("%s needs %d GPU while %s %s held, so %d at once, over max_concurrent_gpus=%d: it"
                            " could never start%s" % (label, gpu, holders or "nothing",
                                                       "is" if len([1 for _l, g in held if g > 0]) == 1 else "are",
                                                       standing + gpu, concurrent, where("max_concurrent_gpus")))
    if refusals:
        raise LaunchRefusal("the run's GPU budget cannot hold what this configuration asks for -- "
                            + "; ".join(refusals))
    return {"max_gpu_per_lease": per, "max_concurrent_gpus": concurrent,
            "held": [{"lease": label, "gpu": gpu} for label, gpu in held],
            "on_demand": [{"lease": label, "gpu": gpu} for label, gpu in on_demand]}


__all__ = ["ENV_NAME", "LaunchRefusal", "check_environment", "check_gpu_demand", "check_training_handoff",
           "declared_environment"]
