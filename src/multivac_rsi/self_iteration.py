"""Self-iteration: a run improves its Driver weights or an Agent harness.

A generation is the pair (Driver, Agent harness). Its Driver is either a model
checkpoint served by the run's managed Driver service (``model``) or an
external OpenAI-compatible endpoint (``driver``: ``base_url`` and ``model``).
The ``self_iteration`` run-config section selects which part the run iterates:

* ``driver_weights`` — the managed Driver serves the generation's weights,
  the Agent trains a successor, and the selected result may become the next
  generation's Driver. ``weights.form`` says what a generation's weights are:
  ``full`` (the default, and what every earlier run did) is a whole
  checkpoint; ``adapter`` is a fixed ``base`` model plus a LoRA adapter, and
  then the generation artifact is the adapter alone -- the base never moves
  and is never stored again, and the generation identifies it by its
  publisher's revision rather than by a digest of its own tens of gigabytes. ``weights.lineage`` says whether
  generation k+1 continues training from generation k's adapter
  (``continue``, the default) or starts from the bare base (``restart``);
* ``harness`` — a versioned behavior surface for an Agent. Its descriptor
  says whether it belongs to the outer RSI Agent or a target Agent, and which
  runtime reads it. An outer profile is installed into the RSI Agent; a target
  Agent harness is instead supplied to that task's evaluator.

Each run records its generation in ``control/self_iteration/lineage.json``.
After the fixed final protocol, promotion compares the selected candidate with
the configured reference and writes ``control/self_iteration/promotion.json``;
a promoted artifact is copied to ``self_iteration/generation/<part>``. A child
run names its parent run directory and starts from the parent's promoted
generation, or keeps the parent's generation when nothing was promoted.

A run iterates on its own: with ``generations`` N > 1 the controller runs the
generations in sequence inside the run directory, ``generations/gen<k>``, each
a complete Agent session with its own final protocol. Generation k+1 starts
from generation k's promotion: the promoted checkpoint is what the managed
Driver serves, or the promoted harness is installed or evaluated according to
its scope. ``on_not_promoted`` says what a generation that promotes nothing
does to the chain: ``stop`` (the default) ends it there;
``continue_from_incumbent`` goes on, and the next generation starts again
from the incumbent -- the last generation that promoted, or the chain's
starting generation before any did -- never from the rejected candidate,
until the N generations are used. So the run directory ``gen<k>`` is a slot
in the budget, while the generation index (and the lineage depth) moves only
on a promotion. ``control/self_iteration/chain.json`` in the run directory
records each slot's parent, promotion and gain, the incumbent, and why the
chain stopped.

Promotion ``mode`` is ``never``, ``after_final`` (the selected candidate must
beat ``reference`` on ``metric`` by more than ``min_delta``) or ``always`` (any
finalized selected candidate is promoted; for validating the generation chain,
metrics are still recorded when configured). ``direction`` (``maximize``, the
default, or ``minimize``) says which way "beat" is, so the recorded ``gain`` is
positive when the candidate is better. ``constraints`` are declared selection
constraints: ``[{"metric", "direction", "max_worse"}]``, each a metric the
selected candidate may not be worse on than the reference by more than
``max_worse`` (default 0). A candidate that breaks one is not promoted, however
large its gain -- a safety task's violation count, say, under a pass-count
metric.

An ``adapter`` generation is identified by its base revision and its own
digest, and it records the digest of the adapter it was trained from. Nothing
but a LoRA adapter may be promoted: an artifact that carries full or merged
weights is refused rather than stored, because a generation artifact is what
later generations and the storage policy are sized for.

The section supplies placeholders to the rest of the run config:
``{self_model}`` and ``{self_model_sha256}`` (served model),
``{self_base}``, ``{self_base_revision}``, ``{self_adapter}``,
``{self_adapter_sha256}`` and ``{self_parent_adapter_sha256}`` (adapter form;
the three adapter values are empty strings in generation 0, which has no
adapter yet), ``{self_training_adapter}`` and
``{self_training_adapter_sha256}`` (the adapter training continues from, which
``lineage: restart`` leaves empty even when one is served) and
``{self_adapter_input}``, the recipe value that names it inside a training
unit: a configuration declares the adapter as the training asset
``self_adapter`` and puts this placeholder in its library's own
"continue from this adapter" field. All three are empty strings when there is
nothing to continue from, which is how one configuration serves every
generation of a chain: an empty training asset is absent, and a library's
adapter field that is empty trains from the bare base,
``{self_driver_base_url}`` and ``{self_driver_model}`` (external Driver) and
``{self_harness}``, ``{self_harness_scope}``, and
``{self_harness_runtime}``.
"""
from __future__ import annotations

from fnmatch import fnmatch
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
from typing import Mapping
from multivac_rsi import legacy_identifiers

LINEAGE_SCHEMA = "multivac_rsi.self_iteration.lineage.v1"
PROMOTION_SCHEMA = "multivac_rsi.self_iteration.promotion.v1"
CHAIN_SCHEMA = "multivac_rsi.self_iteration.chain.v1"
GENERATIONS_DIR = "generations"
SUBJECTS = {"driver_weights": "model", "harness": "harness"}
PROMOTION_MODES = ("never", "after_final", "always")
#: What a generation chain does after a generation that promotes nothing.
ON_NOT_PROMOTED = ("stop", "continue_from_incumbent")
DIRECTIONS = ("maximize", "minimize")
#: What a ``driver_weights`` generation's weights are.
WEIGHT_FORMS = ("full", "adapter")
#: Whether generation k+1 continues from generation k's adapter.
LINEAGE_MODES = ("continue", "restart")
#: The promoted part of an adapter generation, under ``self_iteration/generation``.
ADAPTER_PART = "adapter"
#: The training asset name a configuration declares the parent adapter under,
#: so that ``{self_adapter_input}`` can name it inside the training unit.
TRAINING_ADAPTER_ASSET = "self_adapter"
ADAPTER_CONFIG = "adapter_config.json"
ADAPTER_WEIGHTS = ("adapter_model.safetensors", "adapter_model.bin")
#: File names that mean full or merged weights. An adapter artifact that holds
#: one is refused: promoting it would store a second copy of the base and give
#: the next generation weights nobody reviewed as an adapter.
FULL_WEIGHT_NAMES = ("model*.safetensors", "model.safetensors.index.json",
                     "pytorch_model*.bin", "pytorch_model*.index.json",
                     "consolidated*.safetensors", "*.gguf", "*.pth")
#: Default ceiling for one adapter artifact; ``weights.max_adapter_bytes`` moves it.
ADAPTER_MAX_BYTES = 8 << 30
HARNESS_SCOPES = ("outer_rsi_agent", "target_agent")
# multivac_rsi owns the flat profile layout only for its outer Agent engines. A
# target runtime is evaluator-owned and deliberately not globally enumerated.
_RUNTIME_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z")
HARNESS_INSTRUCTIONS = "AGENTS.md"
HARNESS_SKILLS = "skills"
#: Upper bound for one harness candidate; it is instructions, not data.
HARNESS_MAX_BYTES = 1 << 20
SERVICE_NAME = "configured-driver"


def _object(value, label):
    if not isinstance(value, Mapping):
        raise ValueError(label + " must be an object")
    return dict(value)


def _fields(value, allowed, label):
    unknown = set(value) - set(allowed)
    if unknown:
        raise ValueError(label + " has unknown fields: " + ", ".join(sorted(unknown)))


def _number(value) -> str:
    return format(value, ".6g")


def _identity(path):
    from multivac_rsi.artifacts import path_identity
    return path_identity(path)["sha256"]


def validate_adapter(path, *, max_bytes: int = ADAPTER_MAX_BYTES) -> dict:
    """Check that ``path`` is a LoRA adapter and nothing more.

    A generation artifact in the adapter form is ``adapter_config.json`` plus
    ``adapter_model.safetensors`` (PEFT also writes ``.bin``), with whatever
    tokenizer or bookkeeping files the training library saved beside them. Full
    or merged weights are refused by name, so a run that trained a whole
    checkpoint cannot promote it into an adapter chain, and the returned rank is
    what the serving library is configured with.
    """
    root = Path(path)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("a weights adapter must be a directory")
    names, total = [], 0
    for item in sorted(root.rglob("*")):
        relative = item.relative_to(root).as_posix()
        if item.is_symlink():
            raise ValueError("adapter may not contain links: " + relative)
        if item.is_dir():
            continue
        name = PurePosixPath(relative).name
        if any(fnmatch(name, pattern) for pattern in FULL_WEIGHT_NAMES):
            raise ValueError("adapter artifact holds full or merged weights: " + relative)
        total += item.stat().st_size
        names.append(relative)
    if ADAPTER_CONFIG not in names:
        raise ValueError("adapter artifact requires " + ADAPTER_CONFIG)
    if not any(name in names for name in ADAPTER_WEIGHTS):
        raise ValueError("adapter artifact requires adapter_model.safetensors")
    if total > max_bytes:
        raise ValueError("adapter artifact exceeds its configured size limit")
    config = json.loads((root / ADAPTER_CONFIG).read_text(encoding="utf-8"))
    if not isinstance(config, Mapping):
        raise ValueError("adapter_config.json must be an object")
    rank = config.get("r")
    if type(rank) is not int or rank <= 0:
        raise ValueError("adapter_config.json must declare a positive LoRA rank r")
    if config.get("peft_type") not in (None, "LORA"):
        raise ValueError("a served weights adapter must be a LoRA adapter")
    return {"files": names, "bytes": total, "rank": rank,
            "alpha": config.get("lora_alpha"),
            "target_modules": sorted(config["target_modules"])
            if isinstance(config.get("target_modules"), (list, tuple, set)) else config.get("target_modules"),
            "base_model_name_or_path": config.get("base_model_name_or_path")}


def weights_form(generation: Mapping) -> str:
    """The weights form of a generation record, including pre-adapter ones."""
    return str((generation.get("weights") or {}).get("form", "full"))


def _validate_profile_harness(path) -> list[str]:
    """Check the flat platform-owned profile layout.

    A harness is ``AGENTS.md`` plus optional ``skills/<name>.md`` files, each
    skill with ``name``/``description`` frontmatter so DSH can discover it.
    Nothing else is accepted: links, nested directories and other files would
    become unreviewed behavior of the next generation.
    """
    root = Path(path)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("harness must be a directory")
    files, total = [], 0
    for item in sorted(root.rglob("*")):
        relative = item.relative_to(root).as_posix()
        if item.is_symlink():
            raise ValueError("harness may not contain links: " + relative)
        if item.is_dir():
            if relative != HARNESS_SKILLS:
                raise ValueError("harness may contain only AGENTS.md and skills/: " + relative)
            continue
        parts = PurePosixPath(relative).parts
        if relative != HARNESS_INSTRUCTIONS and not (
                len(parts) == 2 and parts[0] == HARNESS_SKILLS and parts[1].endswith(".md")):
            raise ValueError("harness may contain only AGENTS.md and skills/*.md: " + relative)
        data = item.read_bytes()
        total += len(data)
        text = data.decode("utf-8")
        if parts[0] == HARNESS_SKILLS:
            header = text.split("\n---\n", 1)[0] if text.startswith("---\n") else ""
            keys = {line.split(":", 1)[0].strip() for line in header.splitlines()[1:] if ":" in line}
            if not {"name", "description"} <= keys:
                raise ValueError("harness skill needs name/description frontmatter: " + relative)
        files.append(relative)
    if HARNESS_INSTRUCTIONS not in files:
        raise ValueError("harness requires AGENTS.md")
    if total > HARNESS_MAX_BYTES:
        raise ValueError("harness exceeds its size limit")
    return files


def _validate_harness_descriptor(*, scope: str, runtime: str, label: str) -> None:
    """Validate ownership and an identifier, but not target-harness layout."""
    if scope not in HARNESS_SCOPES:
        raise ValueError(label + ".scope must be outer_rsi_agent or target_agent")
    if not isinstance(runtime, str) or not _RUNTIME_ID.fullmatch(runtime):
        raise ValueError(label + ".runtime must be a nonempty runtime identifier")
    if scope == "outer_rsi_agent" and runtime not in profile_engines():
        raise ValueError(label + ".runtime must name a supported outer RSI Agent profile engine")


def validate_harness(path, *, runtime: str = "dsh", scope: str = "outer_rsi_agent") -> list[str]:
    """Validate the platform-owned portion of an Agent harness contract.

    The outer RSI Agent uses the flat ``AGENTS.md`` + ``skills/*.md`` profile
    owned by multivac_rsi. A target Agent's layout, image, mount and executable are
    owned by the selected benchmark evaluator; multivac_rsi records its identity
    without pretending every target runtime is a new global RSI subject.
    """
    _validate_harness_descriptor(scope=scope, runtime=runtime, label="harness")
    if scope == "target_agent":
        return []
    return _validate_profile_harness(path)


def _parse_harness(value, resolve) -> dict | None:
    """Normalize a harness input to a path, owner scope and runtime."""
    if value is None:
        return None
    # Preserve the existing shorthand for an outer DSH profile. Target-Agent
    # harnesses must make their ownership explicit.
    if isinstance(value, str):
        return {"path": resolve(value), "scope": "outer_rsi_agent", "runtime": "dsh"}
    harness = _object(value, "self_iteration.initial.harness")
    _fields(harness, ("path", "scope", "runtime"), "self_iteration.initial.harness")
    if not isinstance(harness.get("path"), str) or not harness["path"].strip():
        raise ValueError("self_iteration.initial.harness requires a path")
    _validate_harness_descriptor(scope=harness.get("scope"), runtime=harness.get("runtime"),
                                 label="self_iteration.initial.harness")
    return {"path": resolve(harness["path"]), "scope": harness["scope"], "runtime": harness["runtime"]}


def _generation_harness(harness: Mapping | None) -> dict | None:
    if harness is None:
        return None
    validate_harness(harness["path"], runtime=harness["runtime"], scope=harness["scope"])
    return {"path": harness["path"], "sha256": _identity(harness["path"]),
            "scope": harness["scope"], "runtime": harness["runtime"]}


#: What a lineage record written before these two fields existed is read as.
#: Named rather than inline because they are assumptions about somebody else's
#: run, and a chain continues on them: a parent that really ran another engine
#: is read as having run dsh, and the generation that inherits it is driven
#: accordingly.
INHERITED_HARNESS_DEFAULTS = {"scope": "outer_rsi_agent", "runtime": "dsh"}


def _inherited_harness(value) -> dict | None:
    """Read pre-scope and scope-aware lineage records without changing hashes.

    The defaults stay, and are deliberate: a record written before ``scope``
    and ``runtime`` existed is read rather than rewritten, because rewriting it
    would change the hashes the chain is identified by, and refusing it would
    make every pre-scope parent run un-continuable. What was wrong is that the
    assumption was invisible -- a parent that really ran another engine was
    read as having run dsh and nothing anywhere said that a default had been
    taken. So the record is read as before, byte for byte, and the assumption
    is reported.
    """
    if value is None:
        return None
    harness = _object(value, "parent generation harness")
    if not isinstance(harness.get("path"), str) or not isinstance(harness.get("sha256"), str):
        raise ValueError("parent generation harness is invalid")
    assumed = sorted(name for name in INHERITED_HARNESS_DEFAULTS if name not in harness)
    scope = harness.get("scope", INHERITED_HARNESS_DEFAULTS["scope"])
    runtime = harness.get("runtime", INHERITED_HARNESS_DEFAULTS["runtime"])
    try:
        _validate_harness_descriptor(scope=scope, runtime=runtime, label="parent generation harness")
    except ValueError as error:
        raise ValueError("parent generation harness has an unsupported scope or runtime") from error
    if assumed:
        # After validation, so a record that is wrong reports what is wrong with
        # it rather than what was assumed about it.
        print(json.dumps({"warning": "inherited_harness_assumed", "fields": assumed,
                          "assumed": {name: INHERITED_HARNESS_DEFAULTS[name] for name in assumed},
                          "note": "the parent generation's harness record predates these fields, "
                                  "so this chain continues as if the parent had run them"}),
              file=sys.stderr, flush=True)
    return {"path": harness["path"], "sha256": harness["sha256"], "scope": scope, "runtime": runtime}


def _floors(raw) -> list:
    """Validate ``promotion.require``: absolute floors every arm must clear.

    A constraint asks how much worse than the reference the candidate may be;
    a floor asks whether a round measured enough to compare at all. A round
    where half the tasks never got a score is not a worse candidate, and
    reading its mean as one is the error this guards: both arms must clear
    every floor or nothing is promoted, whatever the gain says.
    """
    if not isinstance(raw, list) or not raw:
        raise ValueError("self_iteration.promotion.require must be a non-empty list")
    out, seen = [], set()
    for item in raw:
        label = "self_iteration.promotion.require[%d]" % len(out)
        if not isinstance(item, Mapping):
            raise ValueError(label + " must be an object")
        _fields(item, ("metric", "min"), label)
        metric = item.get("metric")
        if not isinstance(metric, str) or not metric.strip() or metric in seen:
            raise ValueError(label + ".metric must name a distinct metric")
        floor = item.get("min")
        if isinstance(floor, bool) or not isinstance(floor, (int, float)):
            raise ValueError(label + ".min must be a number")
        seen.add(metric)
        out.append({"metric": metric, "min": floor})
    return out


def _constraints(raw) -> list:
    """Validate ``promotion.constraints``: metrics the selected candidate may not lose on."""
    if not isinstance(raw, list):
        raise ValueError("self_iteration.promotion.constraints must be a list")
    out, seen = [], set()
    for item in raw:
        label = "self_iteration.promotion.constraints[%d]" % len(out)
        if not isinstance(item, Mapping):
            raise ValueError(label + " must be an object")
        _fields(item, ("metric", "direction", "max_worse"), label)
        metric = item.get("metric")
        if not isinstance(metric, str) or not metric.strip() or metric in seen:
            raise ValueError(label + ".metric must name a distinct metric")
        if item.get("direction") not in DIRECTIONS:
            raise ValueError(label + ".direction must be maximize or minimize")
        slack = item.get("max_worse", 0)
        if isinstance(slack, bool) or not isinstance(slack, (int, float)) or slack < 0:
            raise ValueError(label + ".max_worse must be a non-negative number")
        seen.add(metric)
        out.append({"metric": metric, "direction": item["direction"], "max_worse": slack})
    return out


def parse_section(raw, config_dir: Path) -> dict:
    """Validate the run-config section; resolve paths against the config file."""
    section = _object(raw, "self_iteration")
    _fields(section, ("subject", "initial", "parent", "promotion", "generations", "on_not_promoted", "weights"),
            "self_iteration")
    if section.get("subject") not in SUBJECTS:
        raise ValueError("self_iteration.subject must be driver_weights or harness")
    weights = _object(section.get("weights", {}), "self_iteration.weights")
    _fields(weights, ("form", "lineage", "max_adapter_bytes"), "self_iteration.weights")
    form = weights.get("form", "full")
    if form not in WEIGHT_FORMS:
        raise ValueError("self_iteration.weights.form must be full or adapter")
    lineage = weights.get("lineage", "continue")
    if lineage not in LINEAGE_MODES:
        raise ValueError("self_iteration.weights.lineage must be continue or restart")
    limit = weights.get("max_adapter_bytes", ADAPTER_MAX_BYTES)
    if type(limit) is not int or limit <= 0:
        raise ValueError("self_iteration.weights.max_adapter_bytes must be a positive integer")
    if form == "adapter" and section["subject"] != "driver_weights":
        raise ValueError("the adapter weights form belongs to driver_weights self-iteration")
    weights = {"form": form, "lineage": lineage, "max_adapter_bytes": limit}
    initial = _object(section.get("initial"), "self_iteration.initial")
    _fields(initial, ("model", "driver", "harness", "base", "adapter"), "self_iteration.initial")
    resolve = lambda value: str((config_dir / value).resolve())  # noqa: E731
    if form == "adapter":
        if set(initial) & {"model", "driver"}:
            raise ValueError("an adapter generation names a base, not a model or an external driver")
        if "base" not in initial:
            raise ValueError("the adapter weights form requires self_iteration.initial.base")
        weights["base"] = _parse_base(initial["base"], resolve)
        weights["adapter"] = _parse_initial_adapter(initial.get("adapter"), resolve, limit)
    else:
        if set(initial) & {"base", "adapter"}:
            raise ValueError("base and adapter belong to the adapter weights form")
        if ("model" in initial) == ("driver" in initial):
            raise ValueError("self_iteration.initial names exactly one of model or driver")
    model = driver = None
    if "model" in initial:
        model = _object(initial["model"], "self_iteration.initial.model")
        _fields(model, ("path", "sha256"), "self_iteration.initial.model")
        if not isinstance(model.get("path"), str) or not isinstance(model.get("sha256"), str) or len(model["sha256"]) != 64:
            raise ValueError("self_iteration.initial.model requires path and sha256")
        model = {"path": resolve(model["path"]), "sha256": model["sha256"]}
    elif "driver" in initial:
        driver = _object(initial["driver"], "self_iteration.initial.driver")
        _fields(driver, ("base_url", "model"), "self_iteration.initial.driver")
        if not all(isinstance(driver.get(key), str) and driver[key].strip() for key in ("base_url", "model")):
            raise ValueError("self_iteration.initial.driver requires base_url and model")
    if section["subject"] == "driver_weights" and model is None and form != "adapter":
        raise ValueError("driver_weights self-iteration requires an initial model")
    initial = {"model": model, "driver": driver,
               "harness": _parse_harness(initial.get("harness"), resolve)}
    if section["subject"] == "harness" and initial["harness"] is None:
        raise ValueError("harness self-iteration requires an initial harness")
    parent = section.get("parent")
    if parent is not None and (not isinstance(parent, str) or not parent.strip()):
        raise ValueError("self_iteration.parent must name a parent run directory")
    promotion = _object(section.get("promotion", {"mode": "never"}), "self_iteration.promotion")
    _fields(promotion, ("mode", "reference", "metric", "min_delta", "direction", "constraints", "require"),
            "self_iteration.promotion")
    if promotion.get("mode") not in PROMOTION_MODES:
        raise ValueError("self_iteration.promotion.mode must be never, after_final or always")
    if promotion.get("direction", "maximize") not in DIRECTIONS:
        raise ValueError("self_iteration.promotion.direction must be maximize or minimize")
    if ("direction" in promotion or "constraints" in promotion) and "metric" not in promotion:
        raise ValueError("self_iteration.promotion direction and constraints compare against a reference metric")
    if "constraints" in promotion:
        promotion["constraints"] = _constraints(promotion["constraints"])
    if "require" in promotion:
        promotion["require"] = _floors(promotion["require"])
        if not isinstance(promotion.get("reference"), str):
            raise ValueError("self_iteration.promotion.require needs the reference label to read both arms")
    if promotion["mode"] == "after_final":
        if not isinstance(promotion.get("reference"), str) or not isinstance(promotion.get("metric"), str):
            raise ValueError("after_final promotion requires a reference label and metric")
        delta = promotion.setdefault("min_delta", 0.0)
        if isinstance(delta, bool) or not isinstance(delta, (int, float)) or delta < 0:
            raise ValueError("self_iteration.promotion.min_delta must be a non-negative number")
    if promotion["mode"] == "always":
        if "min_delta" in promotion:
            raise ValueError("always promotion has no min_delta")
        if ("reference" in promotion) != ("metric" in promotion) or not all(
                isinstance(promotion.get(key, ""), str) for key in ("reference", "metric")):
            raise ValueError("always promotion records a reference and metric together or neither")
    generations = section.get("generations", 1)
    if isinstance(generations, bool) or not isinstance(generations, int) or generations < 1:
        raise ValueError("self_iteration.generations must be a positive integer")
    if generations > 1 and promotion["mode"] == "never":
        raise ValueError("self_iteration.generations > 1 requires a promotion mode")
    on_not_promoted = section.get("on_not_promoted", "stop")
    if on_not_promoted not in ON_NOT_PROMOTED:
        raise ValueError("self_iteration.on_not_promoted must be stop or continue_from_incumbent")
    if on_not_promoted == "continue_from_incumbent":
        if generations == 1:
            raise ValueError("self_iteration.on_not_promoted continue_from_incumbent needs generations > 1")
        if promotion["mode"] != "after_final":
            # always promotes every finalized candidate: the incumbent would be
            # whatever came last, and a retry would only follow a failure.
            raise ValueError("self_iteration.on_not_promoted continue_from_incumbent needs after_final promotion")
    return {"subject": section["subject"], "initial": initial, "weights": weights,
            "parent": resolve(parent) if parent is not None else None, "promotion": promotion,
            "generations": generations, "on_not_promoted": on_not_promoted}


def _parse_base(value, resolve) -> dict:
    """The fixed base model of an adapter generation: a path and its revision.

    The base is identified by the revision its publisher gave it, not by a
    digest of its own bytes: it is tens of gigabytes, it is read-only, and
    every generation of a chain serves the same one, so hashing it would cost
    minutes per generation and prove nothing a revision does not.
    """
    base = _object(value, "self_iteration.initial.base")
    _fields(base, ("path", "revision", "sha256"), "self_iteration.initial.base")
    if not isinstance(base.get("path"), str) or not base["path"].strip():
        raise ValueError("self_iteration.initial.base requires a path")
    if not isinstance(base.get("revision"), str) or not base["revision"].strip():
        raise ValueError("self_iteration.initial.base requires the base model revision")
    record = {"path": resolve(base["path"]), "revision": base["revision"].strip()}
    if "sha256" in base:
        # Declared, never computed here. A configuration states it when
        # something downstream needs it -- the training service verifies its
        # own model input by digest -- and the digest it states is then part of
        # the lineage record, beside the revision.
        if not isinstance(base["sha256"], str) or len(base["sha256"]) != 64:
            raise ValueError("self_iteration.initial.base sha256 must be a sha256 digest")
        record["sha256"] = base["sha256"]
    return record


def _parse_initial_adapter(value, resolve, limit) -> dict | None:
    """A generation-0 adapter, for a chain that starts from an adapter it was given."""
    if value is None:
        return None
    adapter = _object(value, "self_iteration.initial.adapter")
    _fields(adapter, ("path", "sha256"), "self_iteration.initial.adapter")
    if (not isinstance(adapter.get("path"), str) or not isinstance(adapter.get("sha256"), str)
            or len(adapter["sha256"]) != 64):
        raise ValueError("self_iteration.initial.adapter requires path and sha256")
    path = resolve(adapter["path"])
    validate_adapter(path, max_bytes=limit)
    return {"path": path, "sha256": adapter["sha256"]}


def resolve_generation(section: Mapping) -> dict:
    """The generation this run starts from, with its parentage.

    Without a parent it is the configured initial generation. With a parent,
    the parent's promotion decides: a promoted part replaces the parent's,
    otherwise the parent's generation is kept. Harness copies are re-hashed
    here; the model is re-hashed once when the run begins.
    """
    parent_dir = section.get("parent")
    if parent_dir is None:
        initial = section["initial"]
        generation = {"index": 0, "origin": "initial",
                      "model": dict(initial["model"]) if initial.get("model") else None,
                      "driver": dict(initial["driver"]) if initial.get("driver") else None,
                      "harness": _generation_harness(initial.get("harness")),
                      "weights": _initial_weights(section)}
        return {"generation": generation, "parent": None, "depth": 0}
    parent_dir = Path(parent_dir)
    lineage = json.loads((parent_dir / "control/self_iteration/lineage.json").read_text(encoding="utf-8"))
    if legacy_identifiers.current(lineage.get("schema_version")) != LINEAGE_SCHEMA:
        raise ValueError("parent run has no self-iteration lineage")
    promotion_path = parent_dir / "control/self_iteration/promotion.json"
    if not promotion_path.is_file():
        raise ValueError("parent run has not recorded its promotion decision")
    promotion = json.loads(promotion_path.read_text(encoding="utf-8"))
    if legacy_identifiers.current(promotion.get("schema_version")) != PROMOTION_SCHEMA:
        raise ValueError("parent promotion record is invalid")
    inherited = lineage["generation"]
    generation = {"index": inherited["index"], "origin": "inherited",
                  "model": dict(inherited["model"]) if inherited.get("model") else None,
                  "driver": dict(inherited["driver"]) if inherited.get("driver") else None,
                  "harness": _inherited_harness(inherited.get("harness")),
                  "weights": _inherited_weights(section, inherited)}
    if promotion.get("promoted") is True:
        subject = promotion.get("subject")
        if subject not in SUBJECTS:
            raise ValueError("parent promotion subject is unsupported")
        part = SUBJECTS[subject]
        artifact = promotion["artifact"]
        if part == "harness":
            previous = generation["harness"] or section["initial"].get("harness")
            if previous is None:
                raise ValueError("parent promoted a harness without its scope and runtime")
            generation["harness"] = {"path": artifact["path"], "sha256": artifact["sha256"],
                                      "scope": previous["scope"], "runtime": previous["runtime"]}
        elif weights_form(generation) == "adapter":
            previous = generation["weights"].get("adapter")
            generation["weights"]["parent_adapter_sha256"] = (previous or {}).get("sha256")
            generation["weights"]["adapter"] = {"path": artifact["path"], "sha256": artifact["sha256"]}
        else:
            generation[part] = {"path": artifact["path"], "sha256": artifact["sha256"]}
        generation["index"] = inherited["index"] + 1
        generation["origin"] = "promoted"
    if generation["harness"] is None and section["initial"]["harness"] is not None:
        generation["harness"] = _generation_harness(section["initial"]["harness"])
    if section["subject"] == "harness" and generation["harness"] is None:
        raise ValueError("harness self-iteration requires a generation harness")
    if generation["harness"] is not None:
        validate_harness(generation["harness"]["path"], runtime=generation["harness"]["runtime"],
                         scope=generation["harness"]["scope"])
        if _identity(generation["harness"]["path"]) != generation["harness"]["sha256"]:
            raise ValueError("generation harness differs from its recorded identity")
    if weights_form(generation) == "adapter":
        _check_inherited_adapter(generation["weights"], section["weights"])
    return {"generation": generation,
            "parent": {"run_dir": str(parent_dir), "run_id": lineage.get("run_id") or parent_dir.name,
                       "generation_index": inherited["index"], "promoted": promotion.get("promoted") is True},
            "depth": int(lineage.get("depth", 0)) + 1}


def _initial_weights(section: Mapping) -> dict:
    """This run's starting weights record, for either form."""
    weights = section["weights"]
    if weights["form"] != "adapter":
        return {"form": "full"}
    adapter = weights.get("adapter")
    return {"form": "adapter", "base": dict(weights["base"]), "lineage": weights["lineage"],
            "adapter": dict(adapter) if adapter else None, "parent_adapter_sha256": None}


def _inherited_weights(section: Mapping, inherited: Mapping) -> dict:
    """The parent generation's weights record, refusing a changed form or base.

    A lineage record written before the adapter form existed carries no
    ``weights``; it is a full-weights generation, which is what it was.
    """
    record = inherited.get("weights")
    if record is None:
        record = {"form": "full"}
    record = dict(_object(record, "parent generation weights"))
    configured = section["weights"]
    if record.get("form", "full") != configured["form"]:
        raise ValueError("parent generation weights form differs from this run's")
    if configured["form"] != "adapter":
        return {"form": "full"}
    base = _object(record.get("base"), "parent generation base")
    if (base.get("path") != configured["base"]["path"]
            or base.get("revision") != configured["base"]["revision"]
            or base.get("sha256") != configured["base"].get("sha256")):
        raise ValueError("parent generation served a different base model or revision")
    adapter = record.get("adapter")
    return {"form": "adapter", "base": dict(base), "lineage": configured["lineage"],
            "adapter": dict(_object(adapter, "parent generation adapter")) if adapter else None,
            "parent_adapter_sha256": record.get("parent_adapter_sha256")}


def _check_inherited_adapter(weights: Mapping, configured: Mapping) -> None:
    """An inherited adapter must still be the adapter that was recorded."""
    adapter = weights.get("adapter")
    if adapter is None:
        return
    if not isinstance(adapter.get("path"), str) or not isinstance(adapter.get("sha256"), str):
        raise ValueError("inherited generation adapter is invalid")
    validate_adapter(adapter["path"], max_bytes=configured["max_adapter_bytes"])
    if _identity(adapter["path"]) != adapter["sha256"]:
        raise ValueError("generation adapter differs from its recorded identity")


def training_base(state: Mapping) -> dict | None:
    """The adapter the next training run continues from, under the lineage policy.

    ``restart`` trains every generation from the bare base, so there is nothing
    to continue from even when the generation serves an adapter.
    """
    generation = state["generation"]
    if weights_form(generation) != "adapter":
        return None
    if section_lineage(state) == "restart":
        return None
    return generation["weights"].get("adapter")


def section_lineage(state: Mapping) -> str:
    """The lineage mode recorded with this generation's weights."""
    return str((state["generation"].get("weights") or {}).get("lineage", "continue"))


def placeholders(state: Mapping) -> dict[str, str]:
    generation = state["generation"]
    values = {}
    if generation.get("model"):
        values.update({"{self_model}": generation["model"]["path"], "{self_model_sha256}": generation["model"]["sha256"]})
    if generation.get("driver"):
        values.update({"{self_driver_base_url}": generation["driver"]["base_url"],
                       "{self_driver_model}": generation["driver"]["model"]})
    if weights_form(generation) == "adapter":
        weights = generation["weights"]
        adapter = weights.get("adapter") or {}
        values.update({"{self_base}": weights["base"]["path"],
                       "{self_base_revision}": weights["base"]["revision"],
                       "{self_base_sha256}": weights["base"].get("sha256", ""),
                       # Generation 0 has no adapter: the placeholders are empty,
                       # which is how a configuration says "the bare base".
                       "{self_adapter}": adapter.get("path", ""),
                       "{self_adapter_sha256}": adapter.get("sha256", ""),
                       "{self_parent_adapter_sha256}": weights.get("parent_adapter_sha256") or ""})
        lineage = training_base(state) or {}
        values.update({"{self_training_adapter}": lineage.get("path", ""),
                       "{self_training_adapter_sha256}": lineage.get("sha256", ""),
                       "{self_adapter_input}": "{input:" + TRAINING_ADAPTER_ASSET + "}" if lineage else ""})
    if generation.get("harness"):
        values["{self_harness}"] = generation["harness"]["path"]
        values["{self_harness_scope}"] = generation["harness"]["scope"]
        values["{self_harness_runtime}"] = generation["harness"]["runtime"]
    return values


def generation_id(state: Mapping) -> str:
    return "gen" + str(state["generation"]["index"])


def begin(host, section: Mapping, state: Mapping) -> dict:
    """Verify and record this run's generation and register it with the Host."""
    model = state["generation"].get("model")
    if model and _identity(model["path"]) != model["sha256"]:
        raise ValueError("generation model differs from its recorded identity")
    weights = state["generation"].get("weights") or {"form": "full"}
    if weights.get("form") == "adapter":
        _begin_adapter(section, weights)
    directory = host.run_dir / "control/self_iteration"
    directory.mkdir(parents=True)
    lineage = {"schema_version": LINEAGE_SCHEMA, "run_id": host.run_dir.name, "subject": section["subject"],
               "generation": state["generation"], "parent": state["parent"], "depth": state["depth"],
               "promotion": section["promotion"]}
    with (directory / "lineage.json").open("x", encoding="utf-8") as output:
        json.dump(lineage, output, indent=2)
        output.write("\n")
    gid = generation_id(state)
    host.generations.register(gid)
    if model:
        host.generations.set_weight_dir(gid, model["path"])
    elif weights.get("form") == "adapter":
        host.generations.set_weight_dir(gid, weights["base"]["path"])
    host.set_rsi_id(host.run_dir.name)
    host.trajectory_journal().append("self_iteration_generation", generation_id=gid, subject=section["subject"],
        origin=state["generation"]["origin"], depth=state["depth"],
        parent_run_id=(state["parent"] or {}).get("run_id"),
        model_sha256=(model or {}).get("sha256"),
        driver_model=(state["generation"].get("driver") or {}).get("model"),
        harness_sha256=(state["generation"].get("harness") or {}).get("sha256"),
        harness_scope=(state["generation"].get("harness") or {}).get("scope"),
        harness_runtime=(state["generation"].get("harness") or {}).get("runtime"),
        weights_form=weights.get("form", "full"),
        base_revision=(weights.get("base") or {}).get("revision"),
        adapter_sha256=(weights.get("adapter") or {}).get("sha256"),
        parent_adapter_sha256=weights.get("parent_adapter_sha256"))
    return lineage


def _begin_adapter(section: Mapping, weights: Mapping) -> None:
    """Verify an adapter generation's base and adapter before the run starts."""
    from multivac_rsi.model_architecture import declared_architecture
    base = Path(weights["base"]["path"])
    if base.is_symlink() or not base.is_dir():
        raise ValueError("the generation base model must be a directory")
    # Reads config.json, which is also the cheapest proof the base is a model.
    declared_architecture(base)
    revision = weights["base"]["revision"]
    _check_inherited_adapter(weights, section["weights"])
    if revision not in {part for part in base.resolve().parts}:
        # A Hugging Face snapshot directory is named after its revision. A base
        # kept anywhere else is accepted, and the record says the revision was
        # declared rather than read off the path it was served from.
        weights.setdefault("revision_source", "declared")
    else:
        weights.setdefault("revision_source", "path")


def check_driver(state: Mapping, *, managed: bool, driver) -> None:
    """Refuse a run whose Agent Driver is not the generation's Driver.

    ``managed`` is whether a managed Driver service is held for this run --
    one it configures itself (``driver_service``) or one a layer above holds
    for it (``served_driver``). Which of the two it is says where the service
    process runs; it does not change what must be true here, that a generation
    model reaches the Agent through a managed service rather than an endpoint
    nobody can tie to these weights. That the service really serves *this*
    generation's weights is not a question a configuration can answer, and is
    asked of the running service in :func:`attach_driver`.
    """
    generation = state["generation"]
    if generation.get("model") or weights_form(generation) == "adapter":
        if not managed:
            raise ValueError("a generation model is served by the managed Driver service, held by this"
                             " run (driver_service) or by a layer above it (served_driver)")
    elif managed:
        raise ValueError("an external generation Driver does not use a managed Driver service")
    elif (driver.base_url.rstrip("/"), driver.model) != (generation["driver"]["base_url"].rstrip("/"),
                                                       generation["driver"]["model"]):
        raise ValueError("the Agent Driver must be the generation's external Driver")


def attach_external_driver(host, state: Mapping) -> None:
    """Record that the generation's external Driver drives this Agent."""
    gid = generation_id(state)
    host.generations.attach_harness(gid)
    host.trajectory_journal().append("self_iteration_driver_attached", generation_id=gid, kind="external",
        driver_model=state["generation"]["driver"]["model"])


def attach_driver(host, service, state: Mapping) -> None:
    """Bind the managed Driver to the generation it must serve."""
    generation = state["generation"]
    served = service.served_model()
    adapter_sha256 = None
    if weights_form(generation) == "adapter":
        weights = generation["weights"]
        adapter = weights.get("adapter")
        if Path(served["weight_dir"]).resolve() != Path(weights["base"]["path"]).resolve():
            raise ValueError("managed Driver must serve the generation base model")
        serving = served.get("adapter_dir")
        if (serving is None) != (adapter is None) or (
                adapter is not None and Path(serving).resolve() != Path(adapter["path"]).resolve()):
            raise ValueError("managed Driver must serve the generation adapter")
        if adapter is not None:
            adapter_sha256 = adapter["sha256"]
    elif Path(served["weight_dir"]).resolve() != Path(generation["model"]["path"]).resolve():
        raise ValueError("managed Driver must serve the generation model")
    gid = generation_id(state)
    host.generations.bind_deploy_lease(gid, served["lease_id"])
    host.generations.set_serve_url(gid, served["serve_url"])
    host.generations.mark_served(gid)
    host.generations.attach_harness(gid)
    host.trajectory_journal().append("self_iteration_driver_attached", generation_id=gid,
        lease_id=str(served["lease_id"]),
        model_sha256=(generation.get("model") or {}).get("sha256"),
        weights_form=weights_form(generation),
        base_revision=((generation.get("weights") or {}).get("base") or {}).get("revision"),
        served_model=served.get("served_model_name"), adapter_sha256=adapter_sha256,
        adapter_dir=served.get("adapter_dir"))


def profile_engines() -> tuple[str, ...]:
    """Engines that read a configured harness profile.

    Off the one harness registry, where each engine declares it, rather than
    a fourth list of engine names here.  ``PROFILE_ENGINES`` stays importable
    as the name this module has always exported.
    """
    from multivac_rsi.harness_engine import harness_engines

    return tuple(name for name, engine in harness_engines().items() if engine.harness_profile)


def _profile_refusal(engine: str) -> str:
    """Why ``engine`` cannot take a harness profile, naming the engines that can."""
    return (f"a configured harness profile supports the {', '.join(profile_engines())} harnesses, "
            f"not {engine!r}")


def __getattr__(name):
    if name == "PROFILE_ENGINES":
        return profile_engines()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def seed_harness(state: Mapping, mount_root: Path, engine: str) -> list[str]:
    """Install only outer-RSI-Agent profiles; target harnesses stay evaluator-owned."""
    harness = state["generation"].get("harness")
    if harness is None or harness.get("scope") != "outer_rsi_agent":
        return []
    if engine not in profile_engines():
        raise ValueError(_profile_refusal(engine))
    if harness.get("runtime") != engine:
        raise ValueError("the outer RSI Agent harness runtime must match agent.harness")
    return install_harness(harness["path"], mount_root, engine)


def install_harness(path, mount_root: Path, engine: str) -> list[str]:
    """Install a harness directory as the Agent's harness profile.

    The runner's harness surface for ``engine`` lives at
    ``<mount>/harness/<engine>/profile``; DSH reads ``AGENTS.md`` and
    ``skills/`` from there, and the Claude Code glue renders them into the
    CLI's own configuration before each turn. Runner seeding keeps existing files.
    """
    if engine not in profile_engines():
        raise ValueError(_profile_refusal(engine))
    files = validate_harness(path, runtime=engine, scope="outer_rsi_agent")
    root = Path(mount_root)
    profile = root / "harness" / engine / "profile"
    # The worker may run as a squashed root that cannot create entries in
    # Host-owned directories; the engine adds its own state beside these.
    for directory in (root / "harness", root / "harness" / engine, profile, profile / "skills"):
        directory.mkdir(parents=True, exist_ok=True)
        directory.chmod(0o777)
    for relative in files:
        target = profile / relative
        shutil.copyfile(Path(path) / relative, target)
        target.chmod(0o666)
    return files


def promote(host, section: Mapping, state: Mapping, finalization: Mapping, selected,
            provenance: Mapping | None = None) -> dict:
    """Decide and record whether the selected candidate becomes the next generation."""
    from multivac_rsi.artifacts import link_or_copy_tree
    policy = section["promotion"]
    record = {"schema_version": PROMOTION_SCHEMA, "subject": section["subject"],
              "generation_id": generation_id(state), "mode": policy["mode"], "promoted": False}
    if policy["mode"] == "never":
        record["reason"] = "promotion disabled"
    elif not finalization.get("ok") or selected is None:
        record["reason"] = "no finalized selected candidate"
    elif _invalid_final_arms(finalization, policy):
        # The evaluator said a compared arm's final round measured nothing a
        # decision may read (and may have left its gain out for that reason).
        # A round that cannot be compared, like one below a ``require`` floor:
        # not a loss, not promoted, said by name -- rather than ``_pair``
        # raising for the missing metric after the whole protocol was measured.
        text = "final round invalid: " + "; ".join(
            "%s: %s" % (arm, "; ".join(verdict.get("reasons") or ()) or "its evaluator judged it invalid")
            for arm, verdict in _invalid_final_arms(finalization, policy))
        record.update({"selected_attempt_id": finalization.get("selected_attempt_id"),
                       "round_valid": False, "invalid_reason": text, "reason": text})
    else:
        record["selected_attempt_id"] = finalization.get("selected_attempt_id")
        # Beside whatever this mode decides: the denominators the decision's
        # numbers were measured over. Written for every mode, because a
        # promotion that reads no metric is still a result somebody compares.
        arm_outcomes = _arm_outcomes(finalization, policy.get("reference"))
        if arm_outcomes:
            record["outcomes"] = arm_outcomes
        exceeded, broken = None, []
        if "metric" in policy:
            metrics = finalization.get("metrics") or {}
            name, reference = policy["metric"], policy["reference"]
            candidate_value, reference_value = _pair(metrics, name, reference)
            direction = policy.get("direction", "maximize")
            gain = (candidate_value - reference_value if direction == "maximize"
                    else reference_value - candidate_value)
            record.update({"metric": name, "reference": reference, "selected_value": candidate_value,
                           "reference_value": reference_value, "gain": gain})
            if "direction" in policy:
                record["direction"] = direction
            if "min_delta" in policy:
                record["min_delta"] = policy["min_delta"]
                exceeded = gain > policy["min_delta"]
            if policy.get("constraints"):
                record["constraints"] = []
                for constraint in policy["constraints"]:
                    selected_value, reference_value = _pair(metrics, constraint["metric"], reference)
                    worse = (reference_value - selected_value if constraint["direction"] == "maximize"
                             else selected_value - reference_value)
                    held = worse <= constraint["max_worse"]
                    record["constraints"].append({**constraint, "selected_value": selected_value,
                                                  "reference_value": reference_value, "held": held})
                    if not held:
                        broken.append(constraint["metric"])
        below = []
        if policy.get("require"):
            # ``reference`` is validated present whenever require is, with or
            # without a comparison metric, so a floor can read both arms.
            floors_reference = policy["reference"]
            metrics = finalization.get("metrics") or {}
            record["require"] = []
            for floor in policy["require"]:
                selected_value, reference_value = _pair(metrics, floor["metric"], floors_reference,
                                                        kind="required metric")
                failed, checked = [], 0
                for arm in ("selected", floors_reference):
                    rounds = _arm_repeats(finalization, metrics, arm, floor["metric"])
                    checked = max(checked, len(rounds))
                    failed.extend((arm, position, value) for position, value in rounds
                                  if value < floor["min"])
                record["require"].append({**floor, "selected_value": selected_value,
                                          "reference_value": reference_value, "held": not failed,
                                          **({"checked_repeats": checked} if checked > 1 else {})})
                below.extend((arm, floor["metric"], value, floor["min"], position)
                             for arm, position, value in failed)
        if policy.get("require"):
            # The floors are what say whether this round measured enough to be
            # compared at all, so their verdict is a field, not only wording in
            # a sentence: a reader (and the next generation's decision) can see
            # an invalid round without parsing ``reason``.
            record["round_valid"] = not below
            if below:
                record["invalid_reason"] = _floor_text(below)
        kept = finalization.get("selected_reference_id")
        # Both arms below a floor is not "the Agent kept the reference": the
        # round did not measure either arm well enough to say that. The kept
        # reference is a result, an invalid round is not, so the invalid round
        # is what the reason reports.
        both_arms_below = len({arm for arm, _metric, _value, _floor, _position in below}) > 1
        if kept is not None and not both_arms_below:
            # The Agent kept a reference: no candidate improved on it, so there
            # is nothing new to promote under any mode. ``always`` would
            # otherwise store the reference (for an adapter chain, the base
            # model, which validate_adapter refuses) as a new generation.
            record["selected_reference_id"] = kept
            record["reason"] = "the selection is the reference %s: no improvement to promote" % kept
        elif below:
            # Not a worse candidate: a round that did not measure enough to be
            # compared. The wording stays apart from the min_delta verdict so a
            # reader never takes an unmeasured round for a measured loss.
            record["reason"] = _floor_text(below)
            if kept is not None:
                # Kept, and not comparable: both facts stay on the record.
                record["selected_reference_id"] = kept
        elif broken:
            record["reason"] = "selected candidate breaks the declared constraint on " + ", ".join(broken)
        elif policy["mode"] == "always" or exceeded:
            part = SUBJECTS[section["subject"]]
            details = None
            if part == "harness":
                harness = state["generation"].get("harness")
                if harness is None:
                    raise ValueError("harness promotion requires a generation harness")
                validate_harness(selected, runtime=harness["runtime"], scope=harness["scope"])
            elif weights_form(state["generation"]) == "adapter":
                # The refusal is the point: a candidate that carries full or
                # merged weights is not an adapter generation's artifact, and
                # promoting it would store the base again under another name.
                part = ADAPTER_PART
                details = validate_adapter(selected, max_bytes=section["weights"]["max_adapter_bytes"])
            destination = host.run_dir / "self_iteration/generation" / part
            link_or_copy_tree(selected, destination)
            record.update({"promoted": True, "artifact": {"path": str(destination), "sha256": _identity(destination)},
                           "reason": "selected candidate exceeded the reference" if exceeded
                           else "always promotion: selected candidate finalized"})
            if details is not None:
                record["adapter"] = {key: details[key] for key in ("rank", "alpha", "bytes", "target_modules")}
                record["provenance"] = _adapter_provenance(host, state, provenance)
        else:
            record["reason"] = "selected candidate did not exceed the reference by min_delta"
    path = host.run_dir / "control/self_iteration/promotion.json"
    temporary = path.with_suffix(".tmp")
    with temporary.open("x", encoding="utf-8") as output:
        json.dump(record, output, indent=2)
        output.write("\n")
    os.replace(temporary, path)
    host.trajectory_journal().append("self_iteration_promotion", generation_id=record["generation_id"],
        subject=record["subject"], promoted=record["promoted"], reason=record["reason"],
        round_valid=record.get("round_valid"), invalid_reason=record.get("invalid_reason"),
        gain=record.get("gain"), artifact_sha256=(record.get("artifact") or {}).get("sha256"),
        adapter_rank=(record.get("adapter") or {}).get("rank"),
        base_revision=(record.get("provenance") or {}).get("base_revision"),
        parent_adapter_sha256=(record.get("provenance") or {}).get("parent_adapter_sha256"),
        training_recipe_sha256=(record.get("provenance") or {}).get("training_recipe_sha256"))
    return record


def _adapter_provenance(host, state: Mapping, provenance: Mapping | None) -> dict:
    """Where a promoted adapter came from: base revision, parent adapter, recipe.

    The recipe digest is read from the training job the candidate's own
    provenance names, so it is the recipe that really produced these weights
    rather than the one the configuration authorized.
    """
    weights = state["generation"]["weights"]
    adapter = weights.get("adapter") or {}
    record = {"base_path": weights["base"]["path"], "base_revision": weights["base"]["revision"],
              "revision_source": weights.get("revision_source"),
              "parent_adapter_sha256": adapter.get("sha256"),
              "lineage": weights.get("lineage", "continue"), "training_job_id": None, "training_plan_sha256": None,
              "training_recipe_sha256": None, "recipe_policy_sha256": None, "training_library": None}
    job_id = (provenance or {}).get("job_id")
    action = host.training_action() if callable(getattr(host, "training_action", None)) else None
    if job_id is not None and action is not None and callable(getattr(action, "recipe_provenance", None)):
        found = action.recipe_provenance(job_id)
        if found:
            record.update({key: found.get(key) for key in
                           ("training_job_id", "training_plan_sha256", "training_recipe_sha256",
                            "recipe_policy_sha256", "training_library")})
            record["trained_from_adapter"] = found.get("adapter_input")
    return record


def _floor_text(below) -> str:
    """Why a round is not comparable: which arm, which metric, which floor."""
    return "arm below required floor: " + "; ".join(
        "%s %s %s below %s%s" % (arm, metric, _number(value), _number(floor),
                                 "" if position is None else " (repeat %d)" % position)
        for arm, metric, value, floor, position in below)


def _arm_repeats(finalization: Mapping, metrics: Mapping, label: str, name: str) -> list:
    """One arm's values of ``name``: every repeat when the protocol repeated, else the one value.

    ``final.repeats`` measures a label k times and hands promotion the mean,
    which is right for a gain. A floor is not an average: a repeat that did not
    measure enough did not measure enough, however well the others went, so a
    floor is checked against every repeat. The entries are ``(index, value)``
    with ``index`` None when there is only one measurement.
    """
    rows = (finalization.get("metric_repeats") or {}).get(label)
    if isinstance(rows, list) and rows:
        out = []
        for position, row in enumerate(rows, start=1):
            value = (row or {}).get(name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("final protocol repeat %d of %r lacks the required metric %s"
                                 % (position, label, name))
            out.append((position, float(value)))
        return out
    value = (metrics.get(label) or {}).get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("final protocol lacks the required metric %s for %s" % (name, label))
    return [(None, float(value))]


def _invalid_final_arms(finalization: Mapping, policy: Mapping) -> list:
    """The compared arms whose final round their evaluator judged invalid, with its verdict.

    Read from ``finalization["round_validity"]``, which the final protocol
    fills from each arm's receipt (``configured.receipt_round_validity``). An
    arm with no verdict is not judged here.
    """
    verdicts = finalization.get("round_validity") or {}
    arms = ["selected"] + ([policy["reference"]] if policy.get("reference") else [])
    return [(arm, verdicts[arm]) for arm in arms
            if isinstance(verdicts.get(arm), Mapping) and verdicts[arm].get("valid") is False]


def _arm_outcomes(finalization: Mapping, reference) -> dict:
    """Each compared arm's per-class counts, side by side.

    The two numbers a gain is computed from can be measured over different
    numbers of units, and the record used to say so nowhere: in the acceptance
    runs #9, #10 and #13 the reference arm scored 7 of its 8 instances where
    the selected arm scored 8 of 8, so the gain was a difference between a mean
    over eight units and a mean over seven -- readable only by opening both
    receipts. One entry per measurement of the arm, because ``final.repeats``
    measures a label more than once and a sum over the repeats would hide a
    repeat that scored fewer units than the others.

    Empty when the final protocol reported no counts (an evaluation that
    classifies nothing), which is the shape every run before 2026-11-26 has.
    """
    rows = finalization.get("round_outcomes") or {}
    arms = ("selected", *((reference,) if reference else ()))
    out = {}
    for arm in arms:
        entries = rows.get(arm)
        if not isinstance(entries, list):
            continue
        counted = [{"items": entry.get("items"), "counts": dict(entry.get("counts") or {})}
                   for entry in entries if isinstance(entry, Mapping)]
        if counted:
            out[arm] = counted
    return out


def _pair(metrics: Mapping, name: str, reference: str, *, kind: str = "promotion metric"):
    """The selected candidate's and the reference's value of ``name`` on the final protocol."""
    candidate_value = (metrics.get("selected") or {}).get(name)
    reference_value = (metrics.get(reference) or {}).get(name)
    if not all(isinstance(value, (int, float)) and not isinstance(value, bool)
               for value in (candidate_value, reference_value)):
        raise ValueError("final protocol lacks the %s %s for selected and reference" % (kind, name))
    return candidate_value, reference_value


def record_chain(run_dir: Path, chain: Mapping) -> None:
    """Replace the run's generation-chain record."""
    path = Path(run_dir) / "control/self_iteration/chain.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as output:
        json.dump(chain, output, indent=2)
        output.write("\n")
    os.replace(temporary, path)
