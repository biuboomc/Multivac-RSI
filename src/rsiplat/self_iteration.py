"""Self-iteration: a run improves its Driver weights or an Agent harness.

A generation is the pair (Driver, Agent harness). Its Driver is either a model
checkpoint served by the run's managed Driver service (``model``) or an
external OpenAI-compatible endpoint (``driver``: ``base_url`` and ``model``).
The ``self_iteration`` run-config section selects which part the run iterates:

* ``driver_weights`` — the managed Driver serves the generation's model, the
  Agent trains a successor checkpoint, and the selected checkpoint may become
  the next generation's Driver;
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
its scope. The chain stops
after N generations or at the first generation that promotes nothing;
``control/self_iteration/chain.json`` in the run directory records it.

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

The section supplies placeholders to the rest of the run config:
``{self_model}`` and ``{self_model_sha256}`` (served model),
``{self_driver_base_url}`` and ``{self_driver_model}`` (external Driver) and
``{self_harness}``, ``{self_harness_scope}``, and
``{self_harness_runtime}``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
from typing import Mapping

LINEAGE_SCHEMA = "rsiplat.self_iteration.lineage.v1"
PROMOTION_SCHEMA = "rsiplat.self_iteration.promotion.v1"
CHAIN_SCHEMA = "rsiplat.self_iteration.chain.v1"
GENERATIONS_DIR = "generations"
SUBJECTS = {"driver_weights": "model", "harness": "harness"}
PROMOTION_MODES = ("never", "after_final", "always")
DIRECTIONS = ("maximize", "minimize")
HARNESS_SCOPES = ("outer_rsi_agent", "target_agent")
# rsiplat owns the flat profile layout only for its outer Agent engines. A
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


def _identity(path):
    from rsiplat.artifacts import path_identity
    return path_identity(path)["sha256"]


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
    owned by rsiplat. A target Agent's layout, image, mount and executable are
    owned by the selected benchmark evaluator; rsiplat records its identity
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


def _inherited_harness(value) -> dict | None:
    """Read pre-scope and scope-aware lineage records without changing hashes."""
    if value is None:
        return None
    harness = _object(value, "parent generation harness")
    if not isinstance(harness.get("path"), str) or not isinstance(harness.get("sha256"), str):
        raise ValueError("parent generation harness is invalid")
    scope, runtime = harness.get("scope", "outer_rsi_agent"), harness.get("runtime", "dsh")
    try:
        _validate_harness_descriptor(scope=scope, runtime=runtime, label="parent generation harness")
    except ValueError as error:
        raise ValueError("parent generation harness has an unsupported scope or runtime") from error
    return {"path": harness["path"], "sha256": harness["sha256"], "scope": scope, "runtime": runtime}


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
    _fields(section, ("subject", "initial", "parent", "promotion", "generations"), "self_iteration")
    if section.get("subject") not in SUBJECTS:
        raise ValueError("self_iteration.subject must be driver_weights or harness")
    initial = _object(section.get("initial"), "self_iteration.initial")
    _fields(initial, ("model", "driver", "harness"), "self_iteration.initial")
    if ("model" in initial) == ("driver" in initial):
        raise ValueError("self_iteration.initial names exactly one of model or driver")
    resolve = lambda value: str((config_dir / value).resolve())  # noqa: E731
    model = driver = None
    if "model" in initial:
        model = _object(initial["model"], "self_iteration.initial.model")
        _fields(model, ("path", "sha256"), "self_iteration.initial.model")
        if not isinstance(model.get("path"), str) or not isinstance(model.get("sha256"), str) or len(model["sha256"]) != 64:
            raise ValueError("self_iteration.initial.model requires path and sha256")
        model = {"path": resolve(model["path"]), "sha256": model["sha256"]}
    else:
        driver = _object(initial["driver"], "self_iteration.initial.driver")
        _fields(driver, ("base_url", "model"), "self_iteration.initial.driver")
        if not all(isinstance(driver.get(key), str) and driver[key].strip() for key in ("base_url", "model")):
            raise ValueError("self_iteration.initial.driver requires base_url and model")
    if section["subject"] == "driver_weights" and model is None:
        raise ValueError("driver_weights self-iteration requires an initial model")
    initial = {"model": model, "driver": driver,
               "harness": _parse_harness(initial.get("harness"), resolve)}
    if section["subject"] == "harness" and initial["harness"] is None:
        raise ValueError("harness self-iteration requires an initial harness")
    parent = section.get("parent")
    if parent is not None and (not isinstance(parent, str) or not parent.strip()):
        raise ValueError("self_iteration.parent must name a parent run directory")
    promotion = _object(section.get("promotion", {"mode": "never"}), "self_iteration.promotion")
    _fields(promotion, ("mode", "reference", "metric", "min_delta", "direction", "constraints"),
            "self_iteration.promotion")
    if promotion.get("mode") not in PROMOTION_MODES:
        raise ValueError("self_iteration.promotion.mode must be never, after_final or always")
    if promotion.get("direction", "maximize") not in DIRECTIONS:
        raise ValueError("self_iteration.promotion.direction must be maximize or minimize")
    if ("direction" in promotion or "constraints" in promotion) and "metric" not in promotion:
        raise ValueError("self_iteration.promotion direction and constraints compare against a reference metric")
    if "constraints" in promotion:
        promotion["constraints"] = _constraints(promotion["constraints"])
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
    return {"subject": section["subject"], "initial": initial,
            "parent": resolve(parent) if parent is not None else None, "promotion": promotion,
            "generations": generations}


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
                      "harness": _generation_harness(initial.get("harness"))}
        return {"generation": generation, "parent": None, "depth": 0}
    parent_dir = Path(parent_dir)
    lineage = json.loads((parent_dir / "control/self_iteration/lineage.json").read_text(encoding="utf-8"))
    if lineage.get("schema_version") != LINEAGE_SCHEMA:
        raise ValueError("parent run has no self-iteration lineage")
    promotion_path = parent_dir / "control/self_iteration/promotion.json"
    if not promotion_path.is_file():
        raise ValueError("parent run has not recorded its promotion decision")
    promotion = json.loads(promotion_path.read_text(encoding="utf-8"))
    if promotion.get("schema_version") != PROMOTION_SCHEMA:
        raise ValueError("parent promotion record is invalid")
    inherited = lineage["generation"]
    generation = {"index": inherited["index"], "origin": "inherited",
                  "model": dict(inherited["model"]) if inherited.get("model") else None,
                  "driver": dict(inherited["driver"]) if inherited.get("driver") else None,
                  "harness": _inherited_harness(inherited.get("harness"))}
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
    return {"generation": generation,
            "parent": {"run_dir": str(parent_dir), "run_id": lineage.get("run_id") or parent_dir.name,
                       "generation_index": inherited["index"], "promoted": promotion.get("promoted") is True},
            "depth": int(lineage.get("depth", 0)) + 1}


def placeholders(state: Mapping) -> dict[str, str]:
    generation = state["generation"]
    values = {}
    if generation.get("model"):
        values.update({"{self_model}": generation["model"]["path"], "{self_model_sha256}": generation["model"]["sha256"]})
    if generation.get("driver"):
        values.update({"{self_driver_base_url}": generation["driver"]["base_url"],
                       "{self_driver_model}": generation["driver"]["model"]})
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
    host.set_rsi_id(host.run_dir.name)
    host.trajectory_journal().append("self_iteration_generation", generation_id=gid, subject=section["subject"],
        origin=state["generation"]["origin"], depth=state["depth"],
        parent_run_id=(state["parent"] or {}).get("run_id"),
        model_sha256=(model or {}).get("sha256"),
        driver_model=(state["generation"].get("driver") or {}).get("model"),
        harness_sha256=(state["generation"].get("harness") or {}).get("sha256"),
        harness_scope=(state["generation"].get("harness") or {}).get("scope"),
        harness_runtime=(state["generation"].get("harness") or {}).get("runtime"))
    return lineage


def check_driver(state: Mapping, *, managed: bool, driver) -> None:
    """Refuse a run whose Agent Driver is not the generation's Driver."""
    generation = state["generation"]
    if generation.get("model"):
        if not managed:
            raise ValueError("a generation model is served by the managed Driver service")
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
    served = service.served_model()
    if Path(served["weight_dir"]).resolve() != Path(state["generation"]["model"]["path"]).resolve():
        raise ValueError("managed Driver must serve the generation model")
    gid = generation_id(state)
    host.generations.bind_deploy_lease(gid, served["lease_id"])
    host.generations.set_serve_url(gid, served["serve_url"])
    host.generations.mark_served(gid)
    host.generations.attach_harness(gid)
    host.trajectory_journal().append("self_iteration_driver_attached", generation_id=gid,
        lease_id=str(served["lease_id"]), model_sha256=state["generation"]["model"]["sha256"])


def profile_engines() -> tuple[str, ...]:
    """Engines that read a configured harness profile.

    Off the one harness registry, where each engine declares it, rather than
    a fourth list of engine names here.  ``PROFILE_ENGINES`` stays importable
    as the name this module has always exported.
    """
    from rsiplat.harness_engine import harness_engines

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


def promote(host, section: Mapping, state: Mapping, finalization: Mapping, selected) -> dict:
    """Decide and record whether the selected candidate becomes the next generation."""
    from rsiplat.artifacts import link_or_copy_tree
    policy = section["promotion"]
    record = {"schema_version": PROMOTION_SCHEMA, "subject": section["subject"],
              "generation_id": generation_id(state), "mode": policy["mode"], "promoted": False}
    if policy["mode"] == "never":
        record["reason"] = "promotion disabled"
    elif not finalization.get("ok") or selected is None:
        record["reason"] = "no finalized selected candidate"
    else:
        record["selected_attempt_id"] = finalization.get("selected_attempt_id")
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
        if broken:
            record["reason"] = "selected candidate breaks the declared constraint on " + ", ".join(broken)
        elif policy["mode"] == "always" or exceeded:
            part = SUBJECTS[section["subject"]]
            if part == "harness":
                harness = state["generation"].get("harness")
                if harness is None:
                    raise ValueError("harness promotion requires a generation harness")
                validate_harness(selected, runtime=harness["runtime"], scope=harness["scope"])
            destination = host.run_dir / "self_iteration/generation" / part
            link_or_copy_tree(selected, destination)
            record.update({"promoted": True, "artifact": {"path": str(destination), "sha256": _identity(destination)},
                           "reason": "selected candidate exceeded the reference" if exceeded
                           else "always promotion: selected candidate finalized"})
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
        gain=record.get("gain"), artifact_sha256=(record.get("artifact") or {}).get("sha256"))
    return record


def _pair(metrics: Mapping, name: str, reference: str):
    """The selected candidate's and the reference's value of ``name`` on the final protocol."""
    candidate_value = (metrics.get("selected") or {}).get(name)
    reference_value = (metrics.get(reference) or {}).get(name)
    if not all(isinstance(value, (int, float)) and not isinstance(value, bool)
               for value in (candidate_value, reference_value)):
        raise ValueError("final protocol lacks the promotion metric %s for selected and reference" % name)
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
