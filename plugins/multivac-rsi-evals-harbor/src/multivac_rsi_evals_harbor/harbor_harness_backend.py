"""Host-only Harbor scoring of an Agent harness on fixed served weights.

The candidate is a harness directory that declares itself in ``harness.json``.
The model is the configured fixed checkpoint, served exactly as
``harbor_weights`` serves a candidate checkpoint (a Host DEPLOY lease, the
token proxy where configured, the pinned Harbor job). What the harness changes
is what the agent is told and how it samples:

* ``prompt``: the standing instructions the agent runs under. ``agents`` (a
  file, e.g. ``AGENTS.md``) and ``skills`` (a directory of ``*.md`` files with
  ``name``/``description`` frontmatter) are what the harness says;
  ``prefix``/``suffix`` strings wrap it. How it reaches the model is the
  configured ``delivery``, one of :data:`DELIVERIES`:

  ``"system_prompt"`` -- the text becomes the token proxy's ``system`` message,
  which heads every conversation of the evaluation. The task statement is the
  configured dataset's bytes, untouched, and no copy of the dataset is made.
  This is what a harness is: standing instructions, separate from the problem.

  ``"custom_agent"`` -- as ``system_prompt`` for the ``agents`` file, and each
  skill is staged as a ``SKILL.md`` directory passed to the Harbor agent's own
  ``skills``. Harbor uploads them into each task environment and tells the agent
  each skill's name, description and path; the agent reads the body when it
  wants it. Only an engine with a skills mechanism can take this.

  ``"instruction"`` -- the text is rendered into ``instruction.md`` of a
  per-evaluation copy of the dataset, ``template`` (a file holding
  ``{instruction}`` once and ``{context}`` at most once) placing it. Everything
  else in each task (environment, tests, solution) is the configured dataset's
  bytes. This was the only mechanism, and it is kept to reproduce the runs made
  under it -- not because it measures a harness. It does not: it changes the
  task statement, and `docs/AGENT_HARNESS_DELIVERY.md` has what that measured.

  A ``template`` is refused under any delivery that does not write the
  instruction, because the evaluation would not place it.
* ``sampling``: the token proxy's fixed sampling for this evaluation. It is the
  configured ``proxy.fixed`` with the candidate's keys put over it -- the
  candidate's sampling sets the proxy, it is not overridden by it -- within the
  configured ``sampling_bounds``. A key with no bound cannot be changed.
* ``tools``: agent keyword arguments, only through the configured
  ``tool_options`` table (``{"kwarg", "choices"? | "range"?}`` or
  ``{"fixed": value}``).

The delivery is a declared option of the run, never a default chosen here, and
it is part of the evaluation protocol: two deliveries are two protocols, so a
score measured under one is never compared with a baseline measured under the
other.

Every other top-level field must be named in the configured ``fixed`` mapping
and equal its value there (for example ``scope``, ``runtime``, or a ``voting``
rule the evaluation does not implement). A field or a file the evaluation would
not apply is refused rather than silently ignored: a candidate that changed it
would be scored as if it had not. Nothing here is task-specific; the task's
policy is configuration.
"""
from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path, PurePosixPath

# The sampling keys a harness may set are exactly what the proxy fixes.
from multivac_rsi_evals_harbor.harbor_runtime.token_sampling_proxy import FIXED_KEYS as SAMPLING_KEYS
from multivac_rsi_evals_harbor.harbor_weights import HarborWeightsScorer

NAME = "harbor_harness"
CANDIDATE_KIND = "agent_harness"
DESCRIPTOR = "harness.json"
#: How a candidate harness reaches the evaluated model. A run declares one.
DELIVERIES = ("instruction", "system_prompt", "custom_agent")
#: Deliveries that leave the configured task statement exactly as it is.
SYSTEM_DELIVERIES = ("system_prompt", "custom_agent")
#: The Agent Skills file name an engine's own skills mechanism reads.
SKILL_FILE = "SKILL.md"
#: Upper bound for one harness candidate; it is instructions, not data.
MAX_BYTES = 1 << 20
INTEGER_SAMPLING = ("max_tokens", "top_k")
PROMPT_FIELDS = ("agents", "skills", "template", "prefix", "suffix")
OWN_FIELDS = ("schema_version", "prompt", "sampling", "tools")
POLICY_FIELDS = ("fixed", "sampling_bounds", "tool_options")
INSTRUCTION, CONTEXT = "{instruction}", "{context}"


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_delivery(delivery):
    """One of :data:`DELIVERIES`; there is no default, so no run is scored under an unstated one."""
    if delivery not in DELIVERIES:
        raise ValueError(f"harness delivery must be one of {DELIVERIES}")
    return str(delivery)


def validate_policy(policy, *, base_fixed, max_context=None):
    """Check the configured harness policy against the configured proxy sampling; return it normalized."""
    if not isinstance(policy, dict) or set(policy) - set(POLICY_FIELDS):
        raise ValueError(f"harness policy takes only {POLICY_FIELDS}")
    fixed = policy.get("fixed", {})
    if not isinstance(fixed, dict) or set(fixed) & set(OWN_FIELDS):
        raise ValueError(f"harness.fixed names fields the evaluation does not apply; {OWN_FIELDS} are its own")
    bounds = policy.get("sampling_bounds", {})
    if not isinstance(bounds, dict) or set(bounds) - set(SAMPLING_KEYS):
        raise ValueError(f"harness.sampling_bounds takes only {SAMPLING_KEYS}")
    for key, pair in bounds.items():
        if (not isinstance(pair, list) or len(pair) != 2 or not all(_number(v) for v in pair) or pair[0] > pair[1]
                or not pair[0] <= base_fixed[key] <= pair[1]):
            raise ValueError(f"harness.sampling_bounds.{key} must be [low, high] around the configured value")
    if max_context is not None and "max_tokens" in bounds and bounds["max_tokens"][1] >= int(max_context):
        raise ValueError("harness.sampling_bounds.max_tokens must leave room for a prompt in max_context")
    tools = policy.get("tool_options", {})
    if not isinstance(tools, dict):
        raise ValueError("harness.tool_options must be an object")
    for key, rule in tools.items():
        if not isinstance(rule, dict) or not rule or set(rule) - {"kwarg", "choices", "range", "fixed"}:
            raise ValueError(f"harness.tool_options.{key} takes kwarg with choices or range, or fixed")
        if "fixed" in rule:
            if len(rule) != 1:
                raise ValueError(f"harness.tool_options.{key}: fixed stands alone")
            continue
        if not isinstance(rule.get("kwarg"), str) or not rule["kwarg"].isidentifier():
            raise ValueError(f"harness.tool_options.{key}.kwarg must name an agent keyword argument")
        if ("choices" in rule) == ("range" in rule):
            raise ValueError(f"harness.tool_options.{key} needs exactly one of choices or range")
        if "choices" in rule and (not isinstance(rule["choices"], list) or not rule["choices"]):
            raise ValueError(f"harness.tool_options.{key}.choices must be a nonempty list")
        if "range" in rule and (not isinstance(rule["range"], list) or len(rule["range"]) != 2
                                or not all(_number(v) for v in rule["range"]) or rule["range"][0] > rule["range"][1]):
            raise ValueError(f"harness.tool_options.{key}.range must be [low, high]")
    return {"fixed": dict(fixed), "sampling_bounds": {k: list(v) for k, v in bounds.items()},
            "tool_options": {k: dict(v) for k, v in tools.items()}}


def _inside(root, relative, label):
    if not isinstance(relative, str) or not relative or PurePosixPath(relative).is_absolute() \
            or ".." in PurePosixPath(relative).parts:
        raise ValueError(f"harness {label} must be a relative path inside the harness")
    return root / relative


def _skill(path, relative):
    """``{"name", "description", "block", "source"}`` of one harness skill file.

    ``block`` is the whole skill as a context block, for a delivery that says
    everything up front; ``source`` is the file's own bytes, for a delivery that
    hands the engine the skill and lets the agent read it.
    """
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---\n") or "\n---\n" not in text[4:]:
        raise ValueError("harness skill needs name/description frontmatter: " + relative)
    header, body = text[4:].split("\n---\n", 1)
    fields = {line.split(":", 1)[0].strip(): line.split(":", 1)[1].strip() for line in header.splitlines() if ":" in line}
    if not fields.get("name") or not fields.get("description"):
        raise ValueError("harness skill needs name/description frontmatter: " + relative)
    return {"name": fields["name"], "description": fields["description"], "source": text,
            "directory": path.stem,
            "block": f"## Skill: {fields['name']}\n{fields['description']}\n\n{body.strip()}"}


def load_harness(path, policy, *, base_fixed, delivery):
    """Validate a harness candidate under ``policy``; return what the evaluation applies.

    ``{"delivery", "context", "template", "prefix", "suffix", "sampling",
    "agent_kwargs", "skills"}``, where ``sampling`` is the complete fixed
    sampling of the proxy. ``delivery`` decides what the candidate's prompt
    becomes: ``context`` holds the text this delivery says up front, and
    ``skills`` the skills it hands to the engine instead (empty otherwise).
    """
    delivery = validate_delivery(delivery)
    root = Path(path)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("harness must be a directory")
    files, total = set(), 0
    for item in root.rglob("*"):
        if item.is_symlink():
            raise ValueError("harness may not contain links: " + item.relative_to(root).as_posix())
        if item.is_file():
            files.add(item.relative_to(root).as_posix())
            total += item.stat().st_size
    if total > MAX_BYTES:
        raise ValueError("harness exceeds its size limit")
    if DESCRIPTOR not in files:
        raise ValueError(f"harness requires {DESCRIPTOR}")
    try:
        declared = json.loads((root / DESCRIPTOR).read_text(encoding="utf-8"))
    except ValueError as error:
        raise ValueError(f"{DESCRIPTOR} is not JSON") from error
    if not isinstance(declared, dict):
        raise ValueError(f"{DESCRIPTOR} must be an object")
    fixed = policy["fixed"]
    for key in sorted(set(declared) - set(OWN_FIELDS)):
        if key not in fixed:
            raise ValueError(f"{DESCRIPTOR} field {key!r} is not applied by this evaluation")
        if declared[key] != fixed[key]:
            raise ValueError(f"{DESCRIPTOR} field {key!r} must be {json.dumps(fixed[key])} for this evaluation")
    used = {DESCRIPTOR}

    prompt = declared.get("prompt", {})
    if not isinstance(prompt, dict) or set(prompt) - set(PROMPT_FIELDS):
        raise ValueError(f"{DESCRIPTOR} prompt takes only {PROMPT_FIELDS}")
    parts, skills_declared = [], []
    if "agents" in prompt:
        agents = _inside(root, prompt["agents"], "prompt.agents")
        if not agents.is_file():
            raise ValueError("harness prompt.agents names no file")
        used.add(agents.relative_to(root).as_posix())
        parts.append(agents.read_text(encoding="utf-8").strip())
    if "skills" in prompt:
        skills = _inside(root, prompt["skills"], "prompt.skills")
        if not skills.is_dir():
            raise ValueError("harness prompt.skills names no directory")
        for skill in sorted(skills.glob("*.md")):
            relative = skill.relative_to(root).as_posix()
            used.add(relative)
            parsed = _skill(skill, relative)
            if delivery == "custom_agent":
                skills_declared.append(parsed)
            else:
                parts.append(parsed["block"])
    template = None
    if "template" in prompt:
        if delivery != "instruction":
            raise ValueError(f"harness prompt.template is not applied under {delivery} delivery, "
                             "which does not write the task instruction")
        source = _inside(root, prompt["template"], "prompt.template")
        if not source.is_file():
            raise ValueError("harness prompt.template names no file")
        used.add(source.relative_to(root).as_posix())
        template = source.read_text(encoding="utf-8")
        if template.count(INSTRUCTION) != 1 or template.count(CONTEXT) > 1:
            raise ValueError("harness prompt.template holds {instruction} once and {context} at most once")
    for key in ("prefix", "suffix"):
        if not isinstance(prompt.get(key, ""), str):
            raise ValueError(f"harness prompt.{key} must be a string")
        if prompt.get(key) and delivery in SYSTEM_DELIVERIES and not parts:
            # They wrap what the harness says; under these deliveries there is no
            # instruction for them to wrap instead, so they would be dropped.
            raise ValueError(f"harness prompt.{key} wraps what the harness says, and it says nothing")
    unused = sorted(files - used)
    if unused:
        raise ValueError("harness files are not applied by this evaluation: " + ", ".join(unused))

    sampling = declared.get("sampling", {})
    if not isinstance(sampling, dict):
        raise ValueError(f"{DESCRIPTOR} sampling must be an object")
    bounds = policy["sampling_bounds"]
    for key, value in sampling.items():
        if key not in SAMPLING_KEYS:
            raise ValueError(f"harness sampling takes only {SAMPLING_KEYS}")
        if not _number(value) or (key in INTEGER_SAMPLING and type(value) is not int):
            raise ValueError(f"harness sampling.{key} must be a number" + (" (integer)" if key in INTEGER_SAMPLING else ""))
        if key not in bounds:
            if value != base_fixed[key]:
                raise ValueError(f"harness sampling.{key} is fixed at {base_fixed[key]} by this evaluation")
        elif not bounds[key][0] <= value <= bounds[key][1]:
            raise ValueError(f"harness sampling.{key} must lie in {bounds[key]}")

    tools = declared.get("tools", {})
    if not isinstance(tools, dict):
        raise ValueError(f"{DESCRIPTOR} tools must be an object")
    kwargs = {}
    for key, value in tools.items():
        rule = policy["tool_options"].get(key)
        if rule is None:
            raise ValueError(f"harness tools.{key} is not applied by this evaluation")
        if "fixed" in rule:
            if value != rule["fixed"]:
                raise ValueError(f"harness tools.{key} must be {json.dumps(rule['fixed'])} for this evaluation")
            continue
        if "choices" in rule and value not in rule["choices"]:
            raise ValueError(f"harness tools.{key} must be one of {rule['choices']}")
        if "range" in rule:
            low, high = rule["range"]
            whole = type(low) is int and type(high) is int
            if not _number(value) or (whole and type(value) is not int) or not low <= value <= high:
                raise ValueError(f"harness tools.{key} must lie in {rule['range']}" + (" (integer)" if whole else ""))
        kwargs[rule["kwarg"]] = value
    return {"delivery": delivery, "context": "\n\n".join(part for part in parts if part), "template": template,
            "prefix": prompt.get("prefix", ""), "suffix": prompt.get("suffix", ""),
            "sampling": {**base_fixed, **sampling}, "agent_kwargs": kwargs,
            "skills": tuple(skills_declared)}


def render_instruction(instruction, harness):
    """The instruction an agent receives under an ``instruction`` ``harness``."""
    if harness["delivery"] != "instruction":
        raise ValueError("only instruction delivery rewrites the task instruction")
    context = harness["context"]
    if harness["template"] is not None:
        body = harness["template"].replace(CONTEXT, context).replace(INSTRUCTION, instruction) \
            if CONTEXT in harness["template"] else harness["template"].replace(INSTRUCTION, instruction)
    else:
        body = f"{context}\n\n{instruction}" if context else instruction
    return harness["prefix"] + body + harness["suffix"]


def system_prompt(harness):
    """The system message ``harness`` heads every conversation of the evaluation with.

    Empty when the harness says nothing up front: a control arm that applies no
    harness adds no system message at all, so its conversations are the ones the
    configured dataset and agent produce on their own. ``prefix``/``suffix``
    wrap the system text here, as they wrap the instruction under ``instruction``
    delivery: they are the harness's own framing of what it says.
    """
    if harness["delivery"] not in SYSTEM_DELIVERIES:
        raise ValueError(f"only {SYSTEM_DELIVERIES} deliver the harness as a system message")
    if not harness["context"]:
        return ""  # load_harness has already refused a prefix/suffix with nothing to wrap
    return harness["prefix"] + harness["context"] + harness["suffix"]


def stage_agent_skills(harness, destination):
    """Write each declared skill as ``<destination>/<name>/SKILL.md``; return those directories.

    This is the engine's own skills mechanism rather than a context block: the
    agent is told each skill's name, description and path, and reads the body
    itself when it decides the skill applies. The file is the candidate's own
    bytes, frontmatter included, so what the engine parses is what the Agent
    wrote.
    """
    if harness["delivery"] != "custom_agent":
        raise ValueError("only custom_agent delivery stages agent skills")
    destination = Path(destination)
    staged = []
    for skill in harness["skills"]:
        directory = destination / skill["directory"]
        directory.mkdir(parents=True, exist_ok=False)
        (directory / SKILL_FILE).write_text(skill["source"], encoding="utf-8")
        staged.append(str(directory))
    return staged


def _link_or_copy(source, destination):
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def derive_dataset(source, destination, harness, *, task_names=None):
    """Copy the Harbor dataset ``source`` to ``destination`` with each instruction rendered.

    Task files are hard-linked where the file system allows; ``instruction.md``
    is always a new file, so the configured dataset is never written through a
    link. Returns the task names written.
    """
    source, destination = Path(source), Path(destination)
    wanted = set(task_names or ())
    written = []
    destination.mkdir(parents=True, exist_ok=False)
    for task in sorted(p for p in source.iterdir() if p.is_dir() and (p / "task.toml").is_file()):
        if wanted and task.name not in wanted:
            continue
        instruction = task / "instruction.md"
        if not instruction.is_file():
            raise ValueError(f"Harbor task {task.name} has no instruction.md; multi-step tasks are not supported")
        target = destination / task.name
        shutil.copytree(task, target, copy_function=_link_or_copy, symlinks=True)
        (target / "instruction.md").unlink()
        (target / "instruction.md").write_text(render_instruction(instruction.read_text(encoding="utf-8"), harness),
                                               encoding="utf-8")
        written.append(task.name)
    if wanted - set(written):
        raise ValueError("Harbor dataset lacks tasks: " + ", ".join(sorted(wanted - set(written))))
    return written


class HarborHarnessScorer(HarborWeightsScorer):
    """Serve the fixed model and run the configured Harbor job under a candidate harness."""

    def __init__(self, host, rsi_root, *, model, harness_policy, delivery, forbidden_agent_root=None, **options):
        super().__init__(host, rsi_root, **options)
        self.model = Path(model).resolve()
        self.harness_policy = dict(harness_policy)
        self.delivery = validate_delivery(delivery)
        self.forbidden_agent_root = Path(forbidden_agent_root).resolve() if forbidden_agent_root else None

    def load(self, path):
        return load_harness(path, self.harness_policy, base_fixed=self.protocol["proxy"]["fixed"],
                            delivery=self.delivery)

    def __call__(self, path, *, baseline=False, provenance=None, split=None):
        candidate = Path(path).resolve()
        if baseline:
            if not self._bound_reference(candidate):
                raise ValueError("baseline must be a Host-bound reference harness")
        elif self.forbidden_agent_root is not None and candidate.is_relative_to(self.forbidden_agent_root):
            raise ValueError("score the Host-frozen candidate, never the live Agent tree")
        self.load(candidate)
        with self._slots:
            return self._score(self.model, purpose="reference" if baseline else "candidate", subject=candidate,
                               split=split)

    def _variant(self, evidence, subject, split=None):
        """What the configured delivery changes in the configured job for this candidate.

        The record names the delivery, so a reader of the evidence can tell
        which mechanism produced the score beside it.
        """
        from multivac_rsi.monitor import payload_digest
        harness = self.load(subject)
        dataset = self.dataset_for(split)
        record = {"harness": str(subject), "delivery": self.delivery,
                  "harness_sha256": payload_digest(kind=CANDIDATE_KIND, answers={}, path=Path(subject)),
                  "sampling": harness["sampling"], "agent_kwargs": harness["agent_kwargs"]}
        variant = {"fixed": harness["sampling"], "agent_kwargs": harness["agent_kwargs"]}
        if self.delivery == "instruction":
            tasks = derive_dataset(dataset["path"], evidence / "dataset", harness,
                                   task_names=dataset.get("task_names"))
            record["tasks"] = len(tasks)
            variant["dataset_path"] = evidence / "dataset"
        else:
            system = system_prompt(harness)
            (evidence / "system_prompt.md").write_text(system, encoding="utf-8")
            record["system_prompt_chars"] = len(system)
            variant["system"] = system
            if self.delivery == "custom_agent":
                staged = stage_agent_skills(harness, evidence / "skills")
                record["agent_skills"] = [Path(item).name for item in staged]
                variant["agent_skills"] = staged
        (evidence / "harness_applied.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        variant["record"] = record
        return variant
