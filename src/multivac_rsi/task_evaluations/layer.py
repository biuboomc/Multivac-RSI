"""An upper layer of a stack as a configured task: the selection, not the method.

The method is :mod:`multivac_rsi.loop_operations.layer`, one registered algorithm
object. This module is only how a run **selects** it: a layered configuration
has always named ``task_setup.options.evaluation.plugin = "layer"``, and a
configuration that ran before must still express the same experiment, so that
name still resolves -- to this, which carries no layering logic of its own.

What it does is read the options, ask
:func:`multivac_rsi.loop_operations.layer.declare` for the stack's
:class:`~multivac_rsi.loop_structure.LoopStructure`, and hand that declaration to
the algorithm object's coordinator. So every layered run goes through the
registered operation, and the configuration's ``layers`` list is nothing but
the declaration in another notation: ``declare`` is the single place that turns
one into the other, and the run records what came out of it
(:meth:`freeze`, and ``control/layer/history.json``).

The run's Agent improves the harness of the layer below it. It has no
evaluation of its own: the base task's rounds are the stack's only evaluation,
so the evaluation target registered here refuses every request.

``layers`` lists the upper layers from L1 up; this run is the last one,
``L{len(layers)}``. Its lower layer is the same configuration with one layer
fewer, down to ``base_config``, the base task run (L0). ``base_patch`` lists
merge patches for the base config, each an object or an absolute path
(``{config_dir}/...``) to a JSON patch file such as an access preset; files
are read once here, so the stack records the patches it ran with. The base
config with its patches must name ``agent.harness_profile``, the harness L1
improves, so a patch can add it to a task config that has none.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from multivac_rsi.evaluation_backend import EvaluationCapabilities, ThreadedEvaluationBackend

ADAPTER = "layer"

#: Which layer the acceptance criterion reads. **That layer is L0**, and every
#: layer number is relative to it: with ``"base"`` the base task run is L0 and
#: the layers above it are L1..Ln, and with ``"top"`` the topmost layer is L0
#: and the run below it is L-1. The origin is declared rather than fixed
#: because the two stacks deliver different things. A stack accepted at its
#: base delivers the base task's held-out number, and the layers above it are
#: the machinery that produced it. A stack accepted at its top delivers *the
#: layer's own* work -- the harness or loop it committed -- and the run below
#: it is a component of that measurement, which is what a negative number
#: says. The stack's height is unchanged either way; only where zero is moves.
ACCEPTED = ("base", "top")
CANDIDATE_KIND = "layer_harness"
#: A stack host's own settings: it never opens an activation (it has no Agent).
HOST_SETTINGS = {"activation": {"plugin": "never"}}
_SOURCES = ("task_evaluations/layer.py", "layer_link.py", "loop_operations/layer.py", "child_runs.py",
            "loop_operations/stack.py", "loop_operations/relay.py", "stack_host.py")
_PLATFORM_KEYS = ("run_dir", "child_control")
#: Inventory keys the platform writes, which an inserted layer keeps.
_PLATFORM_INVENTORY = frozenset({"package_id", "layer", "iteration_stop", "compute_access",
                                 "required_submission_fields"})


def _patch_file(item):
    if not isinstance(item, str):
        return item
    path = Path(item)
    if not path.is_absolute() or not path.is_file():
        raise ValueError("a base_patch file must be an absolute path to a JSON patch (use {config_dir})")
    return json.loads(path.read_text(encoding="utf-8"))


def lower_run_preview(base_config, base_patch=None) -> dict:
    """The lower run as this plugin will build it, resolved before anything is leased.

    A layered configuration names its lower run in one of two shapes: a bound
    run config object, or an absolute path to one (``{config_dir}/...``, which
    the loader expands). A patch is an object or, equally, a path to one
    (``_patch_file``). The launch path resolves both, in ``__init__`` and
    ``_lower``; a check that wants to look at the lower run before the launch
    resolves them *here*, so a check and a launch cannot end up reading
    different lower runs.

    Raises ``ValueError`` in this plugin's own wording when a named file is not
    an absolute path or is not there -- a lower run nobody can read is a launch
    that fails once it is ten minutes in.
    """
    from multivac_rsi.config_snapshot import thaw_json
    # A loaded ``RunConfig`` holds its options frozen -- mappingproxy and tuple,
    # which no JSON writer accepts -- while ``check()`` and the plugin's own
    # construction both thaw first. Thawing here too means a caller holding
    # either shape reads the same lower run, instead of one of them meeting a
    # patch list that looks like a single unusable patch.
    base_config, base_patch = thaw_json(base_config), thaw_json(base_patch)
    config_dir = None
    if isinstance(base_config, str):
        path = Path(base_config)
        if not path.is_absolute() or not path.is_file():
            raise ValueError("base_config must be an absolute path to a run config (use {config_dir}) "
                             "or a bound config")
        raw = json.loads(path.read_text(encoding="utf-8"))
        config_dir = path.parent
    elif isinstance(base_config, dict):
        raw = base_config
    else:
        raise ValueError("base_config must be a path or a run config object")
    from multivac_rsi.agent_profiles import apply_agent_profile_overlays
    return apply_agent_profile_overlays(raw, lower_run_overlay(base_patch), config_dir=config_dir)


def _no_lower_harness() -> ValueError:
    """One wording for the refusal, raised from the two readings of a lower run."""
    return ValueError("the base task config or base_patch must name agent.harness_profile, the harness "
                      "L1 improves -- or, for a lower run that iterates on itself, "
                      "self_iteration.initial.harness with scope outer_rsi_agent")


def lower_agent_harness(config) -> Path:
    """The directory holding the harness a layer above ``config`` edits.

    A layer hands a new harness down each round, and the lower Agent reads it
    from one directory -- the profile seeded before that Agent's first turn. So
    the layer needs the same directory the lower run seeds its profile from,
    which is ``RunConfig.seeded_harness_profile``: ``agent.harness_profile``, or
    the generation harness of a run that iterates on itself.

    Requiring ``agent.harness_profile`` by name left a self-iteration lower run
    with no spelling that worked, which is why the first two configurations to
    put a layer over one (the pKa acceptance runs) could not be written:
    writing the field was refused by ``RunConfig.check`` -- it and the
    self-iteration harness both select the Agent harness -- and leaving it out
    was refused here. That pair of rules is kept; what changes is that this
    reads the field the lower run is allowed to have.

    ``generations > 1`` is refused when -- and only when -- the chain's own
    generation harness is this run's Agent harness, whatever the subject.
    Each generation of a chain is a complete run (``run_config._run_generations``
    calls ``_run_from_config`` per slot), so each leases its own worker and
    seeds its Agent from its own generation harness (``_on_ready`` ->
    ``self_iteration.seed_harness``): the next generation is seeded with what
    the chain promoted, or seeded again with the initial harness, and either way
    the harness this layer installed is not what it reads. Two writers of one
    object, which is worse than a refusal.

    The scope is what decides that, not the subject. A chain may iterate on
    weights and name no generation harness at all (acceptance run #5), or name
    one with ``scope: target_agent`` -- the benchmark's own Agent, which
    ``seed_harness`` returns early for and installs nothing from (acceptance run
    #6). In both the outer Agent's profile is a second object, named by
    ``agent.harness_profile``, and nothing in the chain writes it; refusing
    those would be a refusal for a mechanism that is not theirs. Measured on
    both shapes.

    One hazard those two keep, not refused here and not settled: every
    generation installs ``agent.harness_profile`` into its own fresh worker
    (``_on_ready``), so a chain under a layer starts each generation from the
    copy the layer froze at cold start rather than from its latest version.
    Whether the layer's next round boundary reaches the new generation's mount
    is not established, which is one more reason more than one generation under
    a layer is a design question rather than a configuration.
    """
    harness = config.seeded_harness_profile
    if harness is None:
        raise _no_lower_harness()
    generation = (config.self_iteration["state"]["generation"].get("harness")
                  if config.self_iteration else None)
    if generation is not None and generation.get("scope") == "outer_rsi_agent":
        generations = int(config.self_iteration["section"].get("generations") or 1)
        if generations > 1:
            raise ValueError("a layer cannot sit above a self-iteration run of %d generations whose "
                             "generation harness is its own Agent's: each generation is a run of its own "
                             "and seeds that Agent from its own generation harness, so the harness this "
                             "layer installs is dropped at the next generation boundary. Set "
                             "self_iteration.generations to 1, or run the layers without self-iteration "
                             "below them" % generations)
    return Path(harness)


def lower_run_overlay(base_patch=None) -> list:
    """``base_patch`` as merge patches, with any item that names a file read from it.

    The same list :func:`lower_run_preview` merges, for a caller that needs the
    patches rather than the merged run: ``RunConfig.load`` takes an overlay of
    patch *objects*, and a layered configuration may name patch files instead
    (``layered_gpqa`` does, and so do the TASR26 acceptance configurations,
    which reference one shared Agent fragment from both layers).
    """
    from multivac_rsi.child_runs import overlay_list
    from multivac_rsi.config_snapshot import thaw_json
    base_patch = thaw_json(base_patch)
    items = ([] if not base_patch else [base_patch]
             if isinstance(base_patch, (dict, str)) else list(base_patch))
    return overlay_list([_patch_file(item) for item in items], "base_patch")


_STACK_EDIT_EVENTS = {"layer_added": "insert", "layer_removed": "remove"}


def stack_edits(run_dir) -> dict | None:
    """The stack edits that took effect at a stack root, from its own journal.

    v02lay-s5-20261114a inserted L2 at round 1 and removed it at round 3, and
    the host's result said ``structure_patches: 0`` -- right, because that
    counts edits of a layer's loop, yet nothing in the result said the stack
    had changed. A ``layer_added`` / ``layer_removed`` event is written once
    the edit has been carried out, so this is the record of it taking effect.
    None when the journal cannot be read.
    """
    if not run_dir:
        return None
    path = Path(str(run_dir)) / "monitor_trajectory.jsonl"
    try:
        stream = path.open(encoding="utf-8")
    except OSError:
        return None
    edits = []
    with stream:
        for line in stream:
            if "layer_added" not in line and "layer_removed" not in line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            op = _STACK_EDIT_EVENTS.get(row.get("event")) if isinstance(row, dict) else None
            if op is not None:
                edits.append({"round": row.get("round"), "op": op, "label": row.get("label"),
                              "version": row.get("version"), "author": row.get("author")})
    return {"count": len(edits), "edits": edits}


def stack_timeline(run_dir, height_now) -> dict:
    """``structure_versions`` (a chain per layer of the tree) and ``height_timeline``.

    Read with :func:`multivac_rsi.run_facts.structure`, the reader the consoles use,
    so the result and the consoles cannot disagree. The height at round 0 is
    the one before the first edit (an insert raised it by one, a remove lowered
    it), or the stack's height now when it was never edited.
    """
    from multivac_rsi.run_facts import structure
    facts = structure(Path(str(run_dir))) if run_dir else {"layers": [], "stack_edits": []}
    edits = facts["stack_edits"]
    if edits:
        first = edits[0]
        start = (first.get("height") or 0) + (-1 if first["op"] == "insert" else 1)
    else:
        start = height_now
    timeline = [{"round": 0, "height": start}]
    timeline += [{"round": edit.get("round"), "height": edit.get("height")} for edit in edits]
    return {"structure_versions": {layer["run"]: [version["version"] for version in layer["versions"]]
                                   for layer in facts["layers"]},
            "height_timeline": timeline}


def structure_replacements(run_dir, event: str = "loop_structure_replaced") -> int | None:
    """``loop_structure_replaced`` events in a run's trajectory; None when unreadable.

    v02bfix-a3-20261113c: the child trajectory has two of them (rounds 2 and 3)
    and the layer's ``task_finalization`` said nothing about either, so whether
    a layered result came from the configured cycle or a replaced one was only
    findable by opening the child's journal. ``event`` counts another kind of
    structure change the same way -- ``loop_structure_patched`` for the typed
    edits of ``multivac_rsi.loop_patch``.
    """
    if not run_dir:
        return None
    path = Path(str(run_dir)) / "monitor_trajectory.jsonl"
    try:
        stream = path.open(encoding="utf-8")
    except OSError:
        return None
    count = 0
    with stream:
        for line in stream:
            if event not in line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and row.get("event") == event:
                count += 1
    return count


class _NoEvaluation:
    name = ADAPTER

    def prepare(self, target, *, run_dir: Path) -> Path:
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def score(self, candidate, target, *, run_dir: Path):
        raise ValueError("an upper layer has no evaluation of its own; the base task's rounds are the stack's "
                         "evaluation")

    def receipt(self):
        return None

    def project_feedback(self, receipt, *, policy):
        return {"metrics": {}}


# The child-run limits a configuration may set. Derived from ChildLimits rather
# than listed, because ca1b9a3e added finalize_grace_s to two shipped configs
# and this check -- then a literal {"timeout_s", "stop_grace_s"} -- refused
# them at launch while --check-only passed them, so the commit was never
# exercised by a run. What stays out is what this evaluation decides itself:
# ssh comes from lower_ssh, and a layer has exactly one lower layer.
_LAYER_OWNED_LIMITS = frozenset({"ssh", "max_children", "max_concurrent"})


def _configured_child_limits() -> frozenset:
    from multivac_rsi.child_runs import ChildLimits

    return frozenset(ChildLimits.__dataclass_fields__) - _LAYER_OWNED_LIMITS


CONFIGURED_CHILD_LIMITS = _configured_child_limits()


class LayerEvaluation:

    @classmethod
    def evaluation_shape(cls):
        return ('layer', ('llm',), ('layer_harness',))

    @classmethod
    def catalog_entry(cls):
        from multivac_rsi.library_catalog import LibraryEntry
        return LibraryEntry(
            'eval', 'layer', 'multivac_rsi', "evaluate the layer below as this layer's candidate",
            status='implemented', entrypoint='multivac_rsi.task_evaluations.layer:LayerEvaluation',
            notes='a multi-layer run is a run config whose evaluation is this plugin',
        )

    is_layer = True
    #: Finalization reports the stack's outcome; this layer selects no candidate.
    selection_free = True

    def __init__(self, *, base_config, layers, base_patch=None, layer_harness=None, propagate_up=True,
                 lower_ssh=True, final_review=True, budget=None, limits=None, poll_s=10.0, python=None,
                 accepted="base", driver_relay=None, stack=None, adopt_lower=None):
        from multivac_rsi.child_runs import overlay_list
        from multivac_rsi.loop_operations.layer import declare
        if isinstance(base_config, str):
            if not Path(base_config).is_absolute() or not Path(base_config).is_file():
                raise ValueError("base_config must be an absolute path to a run config (use {config_dir}) "
                                 "or a bound config")
        elif not isinstance(base_config, dict):
            raise ValueError("base_config must be a path or a run config object")
        self.base_config = base_config
        self.base_patch = overlay_list([_patch_file(item) for item in (
            base_patch if isinstance(base_patch, list) else [base_patch] if base_patch else [])], "base_patch")
        # declare() validates each layer's settings where it turns them into the
        # declaration, so the configuration and the structure cannot disagree
        # about what a layer setting is.
        self.structure = declare(layers)
        self.layers = [dict(item) for item in layers]
        self.index = len(self.layers)
        if accepted not in ACCEPTED:
            raise ValueError("accepted names the layer the acceptance criterion reads -- "
                             + " or ".join(ACCEPTED) + " -- and that layer is L0")
        self.accepted = accepted
        #: The absolute index of L0 and this layer's number under it.
        self.origin = self.index if accepted == "top" else 0
        self.level = self.index - self.origin
        if self.index > 1:
            if not isinstance(layer_harness, str) or not Path(layer_harness).is_absolute():
                raise ValueError("a stack of more than one upper layer needs layer_harness, the initial harness of "
                                 "the upper layers (use {config_dir})")
            from multivac_rsi.self_iteration import validate_harness
            validate_harness(layer_harness)
        self.layer_harness = layer_harness
        for name, value in (("propagate_up", propagate_up), ("lower_ssh", lower_ssh), ("final_review", final_review)):
            if type(value) is not bool:
                raise ValueError(name + " must be a boolean")
        self.propagate_up, self.lower_ssh, self.final_review = propagate_up, lower_ssh, final_review
        self.budget = dict(budget or {})
        if self.budget:
            from dataclasses import fields
            from multivac_rsi.spec import BudgetSpec
            unknown = set(self.budget) - {f.name for f in fields(BudgetSpec)}
            if unknown:
                raise ValueError("unknown lower layer budget fields: " + ", ".join(sorted(unknown)))
        limits = dict(limits or {})
        unknown = set(limits) - CONFIGURED_CHILD_LIMITS
        if unknown:
            raise ValueError("limits sets " + ", ".join(sorted(CONFIGURED_CHILD_LIMITS))
                             + " of the lower layer run, not " + ", ".join(sorted(unknown)))
        self.limits = limits
        if isinstance(poll_s, bool) or not isinstance(poll_s, (int, float)) or poll_s <= 0:
            raise ValueError("poll_s must be positive")
        self.poll_s, self.python = float(poll_s), python
        #: Test-fixture mode for the driver lease: lend the run below to an
        #: op-only relay layer for a span of rounds (``loop_operations.relay``).
        from multivac_rsi.loop_operations.relay import check_relay
        self.driver_relay = check_relay(driver_relay)
        #: ``stack``: the root's host mode, its layer template and height cap
        #: (``multivac_rsi.stack_host``); and ``adopt_lower``, set by a root on a
        #: layer it inserts: drive that run instead of starting one.
        from multivac_rsi.stack_host import check_stack
        self.stack = check_stack(stack)
        #: ``stack.host: platform`` -- this run is the stack host: a root with
        #: no Agent above the top layer, which it starts from the template.
        self.agentless = self.stack is not None and self.stack["host"] == "platform"
        if self.agentless:
            if adopt_lower is not None or driver_relay is not None:
                raise ValueError("a stack host adopts nothing and lends nothing; its layers do")
            self.index = len(self.layers) + 1
            self.origin = self.index - 1 if accepted == "top" else 0
            self.level = self.index - self.origin
            self.final_review = self.propagate_up = False
            self.structure = declare([*self.layers, HOST_SETTINGS])
        if adopt_lower is not None:
            if not isinstance(adopt_lower, dict) or set(adopt_lower) != {"ref_file"} or not Path(
                    str(adopt_lower["ref_file"])).is_absolute():
                raise ValueError("adopt_lower names the ref_file its root wrote; a configuration never sets it")
        self.adopt_lower = adopt_lower
        self.coordinator = None

    # ---- configured task protocol
    def prepare(self, context):
        root = Path(__file__).parents[1]
        manifest = {"base_config": self.base_config, "base_patch": self.base_patch, "layers": self.layers,
                    "propagate_up": self.propagate_up, "lower_ssh": self.lower_ssh, "budget": self.budget,
                    **({"driver_relay": self.driver_relay} if self.driver_relay else {}),
                    **({"stack": self.stack} if self.stack else {}),
                    "sources": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in _SOURCES}}
        self.fingerprint = "layer@sha256:" + hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        return {"adapter": ADAPTER, "candidate_kind": CANDIDATE_KIND,
                "backend_api_version": "multivac_rsi.evaluation_backend.v1", "execution_mode": "async",
                "required_capabilities": ["asynchronous"],
                "metrics": [{"id": "base_score", "direction": "maximize", "minimum_delta": 0.0}],
                "evaluator_runtime": {"fingerprint": self.fingerprint, "timeout_s": 60}}

    def _lent(self) -> dict | None:
        if self.adopt_lower is None:
            return None
        return json.loads(Path(self.adopt_lower["ref_file"]).read_text(encoding="utf-8"))

    def inventory(self, context, inventory: dict) -> dict:
        """The Agent's inventory. A layer its root inserted is told what is below it.

        The configuration it was started from is the stack's layer template,
        whose inventory describes the template's own lower run (for the
        shipped one, "L0 is a configured loop" and a loop to hand down).
        Inserted above another run, that text is false, so the template's
        descriptive keys are replaced by what the live stack says.
        """
        lent = self._lent()
        if lent is None or not isinstance(lent.get("stack"), dict):
            return inventory
        stack = lent["stack"]
        below = stack["below"]
        kept = {key: value for key, value in inventory.items()
                if key in _PLATFORM_INVENTORY}
        what = ("another layer: an Agent that improves the harness of the run below it"
                if below["kind"] == "layer" else "the base run of the stack")
        return {**kept, "stack": stack, "lower_cycle": "layer" if below["kind"] == "layer" else "base_run",
                "lower_object": f"{below['label']}-harness",
                "goal": (f"You are {stack['self']}, inserted into a running stack {stack['height']} high "
                         f"({', '.join(stack['paths'])}). The run below you is {below['label']} "
                         f"({below['child_id']}), {what}. Your improvement object is its harness: "
                         "AGENTS.md and skills/*.md of its Agent, which you change between its rounds."),
                "layer_commands": ("multivac-rsi layer describe|status|history|trajectory|trace|files|read|ssh to "
                                   "observe; multivac-rsi layer pass|commit|revert to end an activation")}

    def opening_brief(self, context, package_brief: str, parts: list) -> list:
        """The opening brief. An inserted layer gets the package's and the live stack's, not the template's."""
        lent = self._lent()
        if lent is None or not isinstance(lent.get("stack"), dict):
            return parts
        stack, below = lent["stack"], lent["stack"]["below"]
        return [package_brief.rstrip(),
                f"## Where you are\n\nYou are {stack['self']}. The root of this stack inserted you while it "
                f"ran, above {below['label']} ({below['child_id']}), which kept running: it was not restarted, "
                f"and its next round waits for your first boundary. The stack is now {stack['height']} high: "
                + ", ".join(stack["paths"]) + ". Each activation's brief says what has happened since."]

    def freeze(self, context):
        from multivac_rsi.loop_operations.layer import LAYER_OPERATION
        return {"layer": {"role": "layer", "index": self.index, "level": self.level,
                          "accepted": self.accepted, "lower": f"L{self.level - 1}",
                          "operation": LAYER_OPERATION, "depth": self.structure.depth,
                          "structure": self.structure.to_dict()}}

    def _lower_object(self, host) -> str:
        """The improvement object of the cycle below, when this plugin can tell.

        A loop object names the object of the cycle below it, and that
        reference is what makes layering a declaration rather than a
        mechanism. Above L1 the cycle below is itself a layer, so its object is
        its own loop object -- the same rule applied once more, and derivable.
        At L1 the cycle below is the base task; which of its objects its cycle
        improves is a statement only its configuration can make, so this
        answers only the unambiguous case of exactly one declared improvement
        object. Anything else is the layer's own ``lower_object`` to declare,
        and ``commit_loop`` says so rather than choosing.
        """
        if self.index > 1:
            return f"L{self.level - 1}-lower-loop"
        from multivac_rsi.child_runs import apply_overlays
        raw = self.base_config
        if not isinstance(raw, dict):
            try:
                raw = json.loads(Path(str(raw)).read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                return ""
        try:
            merged = apply_overlays(raw, self.base_patch)
        except Exception:  # noqa: BLE001 - a naming convenience never fails a launch
            return ""
        options = dict((merged.get("task_setup") or {}).get("options") or {})
        objects = options.get("improvement_objects") or {}
        names = sorted(objects) if isinstance(objects, dict) else []
        return names[0] if len(names) == 1 else ""

    def _with_placement(self, host):
        """``base_patch`` behind the run's placement, for a base run named by path.

        An inline base run inherited it when this run's configuration loaded
        (``multivac_rsi.placement.apply_placement``); a path is only read now.
        """
        config = getattr(host, "run_config", None)
        placement = getattr(config, "placement", None) or {}
        if not placement or isinstance(self.base_config, dict):
            return self.base_patch
        from multivac_rsi.child_runs import overlay_list
        from multivac_rsi.placement import lower_patch
        lower = json.loads(Path(self.base_config).read_text(encoding="utf-8"))
        return [*lower_patch(placement, lower), *overlay_list(self.base_patch or [], "base_patch")]

    def _lower(self, host):
        """(source, patches, initial harness, lower is a layer) of this run's lower layer."""
        from multivac_rsi.run_config import RunConfig, load_resolved_lower
        if self.index == 1:
            if isinstance(self.base_config, dict):
                # The bound shape a launch produces, read as it always was while
                # it names the field. Only a lower run that names none is loaded
                # as a configuration, because the other place its Agent harness
                # can be -- the resolved generation of a run that iterates on
                # itself -- is not a key anyone can read off the mapping. Read
                # cheaply first so every configuration that does name the field
                # reaches the coordinator exactly as before, validated once by
                # the start that follows rather than twice.
                from multivac_rsi.agent_profiles import apply_agent_profile_overlays
                merged = apply_agent_profile_overlays(self.base_config, self.base_patch or ())
                named = (merged.get("agent") or {}).get("harness_profile")
                harness = Path(named) if isinstance(named, str) and Path(named).is_absolute() else None
                if harness is None:
                    try:
                        lower, _unresolved = load_resolved_lower(merged)
                    except (ValueError, KeyError, TypeError, OSError):
                        # A lower run that does not load as a configuration
                        # names no generation harness either, and the start
                        # that follows reports why it does not load far better
                        # than this reading could.
                        lower = None
                    if lower is None:
                        raise _no_lower_harness()
                    harness = lower_agent_harness(lower)
            else:
                harness = lower_agent_harness(RunConfig.load(self.base_config, overlay=self.base_patch))
            return self.base_config, self._with_placement(host), harness, False
        from multivac_rsi.config_snapshot import thaw_json
        config = host.run_config
        if config is None or config.source_path is None:
            raise ValueError("an upper layer reloads its own configuration for the layer below it")
        shrink = {"task_setup": {"options": {"evaluation": {"options": {"layers": self.layers[:-1]}}}}}
        # This run's own platform binding (its run directory and control socket)
        # is not the lower layer's; the lower run gets its own.
        inherited = [{key: value for key, value in item.items() if key not in _PLATFORM_KEYS}
                     for item in thaw_json(config.source_overlay or ())]
        return config.source_path, [*(item for item in inherited if item), shrink], Path(self.layer_harness), True

    def bind(self, context, registry, workspace):
        from multivac_rsi.child_runs import ChildLimits, ChildRunService
        from multivac_rsi.layer_link import AgentProfile, LayerAction
        from multivac_rsi.loop_operations.layer import LayerCoordinator
        from multivac_rsi.config_snapshot import thaw_json
        host = context.host

        def adapter(target):
            if target.get("evaluator_runtime", {}).get("fingerprint") != self.fingerprint:
                raise ValueError("layer evaluator fingerprint differs from the bound protocol")
            return _NoEvaluation()

        def backend(target):
            adapter(target)
            return ThreadedEvaluationBackend(adapter, EvaluationCapabilities(name=ADAPTER,
                modalities=frozenset({"*"}), candidate_kinds=frozenset({CANDIDATE_KIND})), max_workers=1)
        registry.register("evaluation", ADAPTER, adapter)
        registry.register("evaluation_backend", ADAPTER, backend)

        adopt = None
        if self.adopt_lower is not None:
            # Inserted by the root above a run it owns: drive that run, on the
            # lease the root already lent to the token it drew for this layer.
            lent = json.loads(Path(self.adopt_lower["ref_file"]).read_text(encoding="utf-8"))
            adopt = {**lent["ref"], "token": lent["token"]}
            harness = Path(str(lent["ref"]["root"])) / "harness"
            service = ChildRunService.adopter(host, label=str(lent.get("label") or f"L{self.level}"))
        elif self.agentless:
            # The stack host starts its top layer from the template, like every
            # layer it will insert; the service is the template's.
            service, harness = self._template_service(host, self.layers), Path(
                self.stack["layer_template"]["harness"])
        else:
            source, patches, harness, _lower_is_layer = self._lower(host)
            service = ChildRunService(host, source=source, patch=patches, budget=self.budget,
                                      label=f"L{self.level}",
                                      limits=ChildLimits(ssh=self.lower_ssh, **self.limits), python=self.python)
        editor = None
        if self.stack is not None:
            service, editor = self._stack_editor(host, service)
        link = host.layer_link
        config = host.run_config
        profile = link.profile if link is not None else AgentProfile(
            host, thaw_json(config.agent).get("harness", "dsh") if config is not None else "dsh",
            config.harness_profile if config is not None else None)
        self.coordinator = LayerCoordinator(
            host, structure=self.structure, index=self.index, level=self.level, origin=self.origin,
            service=service, lower_harness=harness,
            workspace=Path(workspace), profile=profile, link=link,
            propagate_up=self.propagate_up, lower_ssh=self.lower_ssh,
            final_review=self.final_review, poll_s=self.poll_s,
            lower_object=self._lower_object(host))
        host.bind_layer_action(LayerAction(self.coordinator))
        if editor is not None:
            self.coordinator.stack_editor = editor
            self.coordinator.host_mode = self.stack["host"]
        self.coordinator.start(adopt=adopt)
        if editor is not None:
            key, settings, owned = editor.tree.rows[0]
            editor.tree.rows[0] = (self.coordinator.lower_id, settings, owned)
        if self.driver_relay:
            from multivac_rsi.loop_operations.relay import RelayStack
            self.coordinator.relay = RelayStack(
                host, owner_service=service, child_id=self.coordinator.lower_id, declaration=self.structure,
                index=self.index, **self.driver_relay)

    def _stack_editor(self, host, service):
        """The root's stack: its tree as configured, and the template it grows from."""
        from multivac_rsi.child_runs import ChildLimits, ChildRunService, overlay_list
        from multivac_rsi.config_snapshot import thaw_json
        from multivac_rsi.loop_operations.stack import StackTree
        from multivac_rsi.stack_host import FlatOwnership, StackEditor
        mode = self.stack["host"]
        below = len(self.layers) - (1 if mode == "legacy" else 0)
        rows = []
        for position in range(below + 1):
            absolute = below - position
            key = "lower" if position == 0 else "base" if absolute == 0 else f"L{absolute}"
            rows.append((key, self.layers[absolute - 1] if absolute >= 1 else {}, position == 0))
        tree = StackTree(rows, mode=mode, accepted=self.accepted, max_height=self.stack["max_height"],
                         root_settings=self.layers[-1] if mode == "legacy" else {})
        template = self.stack["layer_template"]
        if template is None:
            return service, StackEditor(tree)
        if self.agentless:
            return FlatOwnership(service), StackEditor(tree, template_service=service, template=template)
        grown = self._template_service(host)
        return FlatOwnership(service, grown), StackEditor(tree, template_service=grown, template=template)

    def _template_service(self, host, top_layers=None):
        """The service that starts layers from ``stack.layer_template``.

        ``top_layers`` is set for a stack host's own top layer: the template
        configuration with those layers and no stack of its own. A layer the
        root inserts gets its layers with the start (``StackEditor``).
        """
        from multivac_rsi.child_runs import ChildLimits, ChildRunService, overlay_list
        from multivac_rsi.config_snapshot import thaw_json
        template = self.stack["layer_template"]
        config = host.run_config
        source = template.get("config") or (config.source_path if config is not None else None)
        # (the host's own configuration file by default: one file declares the
        # stack and, with ``stack`` removed, every layer in it)
        if source is None:
            raise ValueError("stack.layer_template.config is needed where the run has no config file")
        inherited = [{key: value for key, value in item.items() if key not in _PLATFORM_KEYS}
                     for item in thaw_json(config.source_overlay or ())] if config is not None else []
        height = self.stack["max_height"] or 1
        own = [{"task_setup": {"options": {"evaluation": {"options": {
            "layers": list(top_layers), "stack": None}}}}}] if top_layers is not None else []
        return ChildRunService(host, source=source,
                               patch=[*(item for item in inherited if item),
                                      *overlay_list(template.get("patch") or [], "layer_template.patch"), *own],
                               budget=template.get("budget") or self.budget,
                               label="host" if self.agentless else f"L{self.level}",
                               limits=ChildLimits(ssh=self.lower_ssh, max_children=2 * height + 1,
                                                  max_concurrent=height + 1, **self.limits),
                               python=self.python)

    def run_host(self, context) -> dict:
        """A stack host's main path, in place of an Agent session: wait for the stack.

        Returns when the top layer's run has ended, as a session report would;
        ``final`` then reads the verdict from it like any layer run's.
        """
        c = self.coordinator
        if c is None:
            raise ValueError("the stack host did not start its top layer")
        with c._cond:
            while not c.finished and not c._stop.is_set():
                # Woken by the end of the top layer; the timeout keeps signals
                # (a controller stop) deliverable to this thread.
                c._cond.wait(5.0)
        if getattr(c, "fatal_error", None) is not None:
            return {"ok": False, "stop": "layer_coordinator_fatal",
                    "error": str(c.fatal_error)[:600],
                    "host": "platform", "height": c.stack_editor.tree.height if c.stack_editor else None}
        lower = c.lower_record()
        return {"ok": str(lower.get("state") or "") == "completed", "stop": "stack_finished",
                "host": "platform", "height": c.stack_editor.tree.height if c.stack_editor else None}

    def final(self, context, broker):
        c = self.coordinator
        if c is None:
            return {"ok": False, "reason": "the layer did not start its lower layer"}
        if getattr(c, "fatal_error", None) is not None:
            return {"ok": False, "stop": "layer_coordinator_fatal",
                    "reason": str(c.fatal_error)[:600]}
        lower = c.lower_record()
        result = lower.get("result") or {}
        # The acceptance criterion is the registered ``layer.accept`` operation
        # (multivac_rsi.loop_operations.stack.accept). ``accepted: top`` -- L0 is
        # this layer, so the verdict is this layer's own: it did its work if the
        # run below it (L-1, a component of this measurement now) reached a
        # terminal state; what that run sealed is reported under ``lower`` and
        # ``base`` and does not decide this. ``accepted: base`` -- L0 is the
        # base run, so the verdict is the one it sealed, ``task_finalization.ok``,
        # which recurses through each lower layer's own ``final()``.
        from multivac_rsi.loop_operations.stack import accept
        verdict = accept({"lower": lower, "accepted": self.accepted, "lower_is_layer": c.lower_is_layer})
        ok, base = verdict["ok"], verdict["base"]
        return {"ok": ok, "accepted": self.accepted, "layer": c.level, "height": c.index,
                "rounds": c.rounds,
                "activations": [{key: a.get(key) for key in ("id", "round", "kind", "decision")}
                                for a in c.activations],
                "versions": [record["version"] for record in c.versions.records()],
                "lower": {"state": lower.get("state"), "ok": result.get("ok"), "stop": result.get("stop")},
                # How many times the cycle below was replaced, counted from the
                # lower run's own loop_structure_replaced events -- the record of
                # a structure actually taking effect, not of a commit asking for it.
                "structure_replacements": structure_replacements(lower.get("run_dir")),
                # And how many typed edits took effect, counted the same way.
                "structure_patches": structure_replacements(lower.get("run_dir"),
                                                            "loop_structure_patched"),
                "base": base,
                # The stack's own edits (insert/remove a layer), kept apart from
                # structure_patches, which counts loop edits; and every layer's
                # structure chain with the height over rounds. Every layered
                # result carries them: v02lay-s67 patched its loop twice with no
                # stack host, and its result named neither version.
                "stack_edits": stack_edits(getattr(getattr(c, "host", None), "run_dir", None)),
                **stack_timeline(getattr(getattr(c, "host", None), "run_dir", None),
                                 getattr(getattr(getattr(c, "stack_editor", None), "tree", None),
                                         "height", None) or getattr(c, "index", None))}

    def close(self, context):
        if self.coordinator is not None:
            self.coordinator.close()
