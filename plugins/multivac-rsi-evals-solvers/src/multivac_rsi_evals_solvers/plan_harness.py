"""Any open-loop task whose checker scores a JSON plan, scored on an Agent harness.

The registered plugin ``checked-plan-harness``. The candidate is a harness
(``AGENTS.md`` plus ``skills/*.md``); it is measured by fresh DSH sessions
under that harness, one per task instance, driven by the generation's own
Driver, each ending with a JSON plan that the task's own checker scores. So the
model that solves the task is the model the harness will drive -- what a
self-iterating harness run needs.

Everything task-specific is configuration or package content:

* the pinned source (instances, checker, splits, references, checksums), the
  checker command line and the metric are exactly the ``solver-checker``
  options, minus ``solver``: the plan takes the solver's place;
* ``session_brief`` is a package file: what each session is told;
* ``prompt_files`` lists the instance files a session's prompt carries; no
  other instance file is ever read into a prompt;
* images reach the sessions only as the package's ``inner_model`` observation
  channels delivered ``session_inline`` (``multivac_rsi.observation``);
* ``counts`` declares extra metrics counted from the checker's own result
  fields, so a constraint such as "no more violations than the reference" is
  a run's ``self_iteration.promotion.constraints`` over a declared count, not
  a rule in this file;
* ``held_out`` declares which instance values fingerprint a held-out instance
  for the training guard (``multivac_rsi.heldout_guard``);
* the package's ``extra.instance_fingerprints`` declares what identifies every
  instance for the practice-carryover scan, exactly as for ``solver-checker``;
  the splits the Agent saw are ``agent_splits``.

``agent_splits`` are staged for the Agent (allow-listed files and session
images only, never a reference); every other split is held out.

``max_parallel_evaluations`` (default 1): how many submitted evaluations run
at once; the rest wait in submission order. Each running evaluation takes its
own env lease for its sessions (``session.cpu``, ``session.mem_gb``) and calls
the Driver from ``session.concurrency`` sessions of its own, so N of them hold
N env leases and up to N x ``session.concurrency`` sessions at once. The
checker step after the sessions -- seconds: the packed plans are only copied
and checked -- still runs one evaluation at a time on the evaluator Host
(``SolverCheckerRunner``). It is not part of the evaluation identity: the
fingerprint, the protocol and every score are the same at any setting.
:meth:`PlanHarnessEvaluation.required_gpu_leases` declares one evaluation's lease.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil

from multivac_rsi_evals_solvers.solver_checker import SolverCheckerEvaluation, _dotted, _require, values_at

_SESSION_FIELDS = {"worker_image", "runtime_source_root", "python", "concurrency", "session_timeout_s",
                   "request_timeout_s", "execution_timeout_s", "queue_timeout_s", "cpu", "mem_gb", "environment",
                   "egress", "egress_violation", "split_session_timeout_s"}
#: ``session.split_session_timeout_s``: ``{split: seconds}``, a session deadline
#: for the named splits in place of ``session_timeout_s`` (for example a longer
#: one for the held-out splits the final evaluation reads, while practice keeps
#: the cheaper deadline). Every split it names must exist in the source, and the
#: env lease (``execution_timeout_s``) must outlast the longest deadline.
#: ``session.egress``: ``open`` (the default) leaves the env lease as it is;
#: ``driver_only`` makes the sessions' egress advisory-only-to-the-Driver and
#: detected (``multivac_rsi.egress_watch``). ``egress_violation`` says what a
#: detected non-Driver connection does: ``record`` it, or ``fail`` the evaluation.
EGRESS_MODES, EGRESS_VIOLATIONS = ("open", "driver_only"), ("record", "fail")
_PLAN_FIELDS = {"output", "max_bytes"}
_COUNT_FIELDS = {"field", "equals", "sum", "direction"}
_HELD_OUT_FIELDS = {"numbers", "tolerance"}
#: The packed plans run as a solver with these fixed limits: copying one file.
_PLAN_SOLVER = {"argv": ["sh", "{solver}/run.sh", "{instance}", "{output}"], "time_limit_s": 30, "grace_s": 30,
                "cpu": 1, "mem_gb": 1, "disk_gb": 2, "threads": 1}


def _relative(value, label):
    path = PurePosixPath(str(value))
    if not value or path.is_absolute() or ".." in path.parts or path.as_posix() != value:
        raise ValueError(label + " must be a plain relative path")
    return value


class PlanHarnessEvaluation(SolverCheckerEvaluation):
    """Harness candidates measured by sessions whose JSON plans the task checker scores."""

    @classmethod
    def evaluation_shape(cls):
        return ('checked_plan_harness', ('llm',), ('agent_harness',))

    @classmethod
    def catalog_entry(cls):
        from multivac_rsi.library_catalog import LibraryEntry
        return LibraryEntry(
            'eval', 'checked_plan_harness', 'multivac_rsi', 'score an Agent harness by sessions whose JSON plans a task checker scores',
            status='implemented', entrypoint='registered:multivac_rsi.task_evaluations:checked-plan-harness',
            notes="the solver-checker source, splits and checker with the plan in the solver's place; one fresh DSH session per instance under the candidate harness, driven by the run's own Driver; images only as session_inline observation channels; no launch yet",
        )


    supports_resume = False

    def __init__(self, *, evaluator_compute, image, source, splits, checker, metric, reference_id, session_brief,
                 session, plan, prompt_files=("instance.json",), counts=None, held_out=None, agent_splits=("dev",),
                 feedback_split="validation", final_split="test", instances_dir="instances", checker_dir="checker",
                 references="references.json", suite="checked plan task", require_offline=True, checksums=None,
                 shards=1, max_output_mb=16, ready_timeout_s=7200, max_evaluator_leases=400,
                 service="configured-driver", driver=None, driver_transport=None, image_input=False,
                 checker_only=(), feedback_detail="measure", session_trace_max_bytes=None,
                 max_parallel_evaluations=1):
        if type(max_parallel_evaluations) is not int or max_parallel_evaluations <= 0:
            raise ValueError("max_parallel_evaluations must be a positive integer")
        # Not part of the protocol: how many evaluations overlap does not change
        # what any one of them measures, so it does not change the fingerprint.
        self.max_parallel_evaluations = max_parallel_evaluations
        # Bytes of evaluated sessions' native traces each evaluation keeps
        # (multivac_rsi_evals_harness_support.harness_session_evidence; default 256 MiB, 0 none).
        from multivac_rsi_evals_harness_support.harness_session_evidence import (DEFAULT_SESSION_TRACE_MAX_BYTES,
                                                                     parse_trace_cap)
        self.session_trace_max_bytes = parse_trace_cap(
            DEFAULT_SESSION_TRACE_MAX_BYTES if session_trace_max_bytes is None else session_trace_max_bytes)
        plan = _require(plan, _PLAN_FIELDS, {"output"}, "plan")
        plan.setdefault("max_bytes", 262144)
        if isinstance(plan["max_bytes"], bool) or not isinstance(plan["max_bytes"], int) or not 0 < plan["max_bytes"] <= 16 << 20:
            raise ValueError("plan.max_bytes must be a positive integer up to 16 MiB")
        agent_splits = list(agent_splits or ())
        if any(not isinstance(name, str) or not name for name in agent_splits) or len(set(agent_splits)) != len(agent_splits):
            raise ValueError("agent_splits must list distinct split names")
        if {feedback_split, final_split} & set(agent_splits) - {feedback_split}:
            raise ValueError("the final split cannot be Agent-visible")
        super().__init__(evaluator_compute=evaluator_compute, image=image, source=source, splits=splits,
                         solver={**_PLAN_SOLVER, "output": plan["output"]}, checker=checker, metric=metric,
                         reference_id=reference_id, instances_dir=instances_dir, checker_dir=checker_dir,
                         references=references, feedback_split=feedback_split, final_split=final_split,
                         agent_split=agent_splits[0] if agent_splits else None, suite=suite,
                         candidate_kind="checked_plans", entrypoint="run.sh", require_offline=require_offline,
                         checksums=checksums, shards=shards, max_candidate_mb=64, max_output_mb=max_output_mb,
                         ready_timeout_s=ready_timeout_s, max_evaluator_leases=max_evaluator_leases,
                         checker_only=checker_only, feedback_detail=feedback_detail)
        self.agent_splits = agent_splits
        self.plan = plan
        self.session_brief = _relative(session_brief, "session_brief")
        if (not isinstance(prompt_files, (list, tuple)) or not prompt_files
                or len(set(prompt_files)) != len(prompt_files)):
            raise ValueError("prompt_files must list distinct instance files")
        self.prompt_files = [_relative(item, "prompt_files") for item in prompt_files]
        import fnmatch
        if any(fnmatch.fnmatchcase(rel, pattern) for rel in self.prompt_files for pattern in self.checker_only):
            raise ValueError("a prompt file is declared checker_only: a session would read what only the checker may")
        counts = dict(counts or {})
        for name, spec in counts.items():
            spec = _require(spec, _COUNT_FIELDS, {"field"}, "counts." + str(name))
            if not isinstance(name, str) or not name.replace("_", "").isalnum() or name in {
                    metric.get("id"), "feasible_rate"}:
                raise ValueError("count names are safe names other than the metric and feasible_rate")
            if ("sum" in spec) == ("equals" in spec) or spec.get("sum") not in (None, True):
                raise ValueError("counts.%s counts equals or sums a field, exactly one" % name)
            if spec.setdefault("direction", "minimize") not in ("minimize", "maximize"):
                raise ValueError("counts.%s.direction is minimize or maximize" % name)
            counts[name] = spec
        self.counts = counts
        held_out = _require(held_out or {}, _HELD_OUT_FIELDS, (), "held_out")
        self.held_out = {"numbers": [_dotted(p, "held_out.numbers") for p in held_out.get("numbers", [])],
                         "tolerance": held_out.get("tolerance", 0.005)}
        session = _require(session, _SESSION_FIELDS, {"worker_image", "runtime_source_root"}, "session")
        session = {"python": "python3", "concurrency": 4, "session_timeout_s": 1800, "request_timeout_s": 1800,
                   "execution_timeout_s": 21600, "queue_timeout_s": 7200, "cpu": 4, "mem_gb": 16,
                   "environment": {}, **session}
        for key in ("concurrency", "session_timeout_s", "request_timeout_s", "execution_timeout_s", "queue_timeout_s",
                    "cpu", "mem_gb"):
            value = session[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                raise ValueError("session." + key + " must be positive")
        per_split = session.get("split_session_timeout_s", {})
        if not isinstance(per_split, dict) or any(
                not isinstance(k, str) or not k or isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0
                for k, v in per_split.items()):
            raise ValueError("session.split_session_timeout_s maps split names to positive seconds")
        if per_split and max(per_split.values()) > session["execution_timeout_s"]:
            raise ValueError("session.execution_timeout_s must outlast every split_session_timeout_s")
        if "split_session_timeout_s" in session:
            session["split_session_timeout_s"] = dict(per_split)
        if any(not isinstance(k, str) or not isinstance(v, str) for k, v in session["environment"].items()):
            raise ValueError("session.environment must be strings")
        if {"PYTHONPATH", "NO_PROXY", "no_proxy", "RSI_AGENT_IMAGE_INPUT"} & set(session["environment"]):
            raise ValueError("session.environment cannot replace runtime selection or the image declaration")
        if session["environment"].get("RSI_DSH_WEB_TOOLS", "disabled") != "disabled":
            raise ValueError("evaluated sessions run without web tools: session.environment.RSI_DSH_WEB_TOOLS "
                             "may only be disabled")
        if session.get("egress", "open") not in EGRESS_MODES:
            raise ValueError("session.egress is open or driver_only")
        if session.get("egress_violation", "record") not in EGRESS_VIOLATIONS:
            raise ValueError("session.egress_violation is record or fail")
        if "egress_violation" in session and session.get("egress") != "driver_only":
            raise ValueError("session.egress_violation applies to egress driver_only")
        if session.get("egress") == "driver_only":
            from multivac_rsi.egress_watch import PROXY_VARIABLES
            if set(PROXY_VARIABLES) & set(session["environment"]):
                raise ValueError("session.environment cannot name an egress proxy for driver_only sessions")
        if type(image_input) is not bool:
            raise ValueError("image_input must be a boolean")
        if (driver is None) != (driver_transport is None):
            raise ValueError("an external session driver requires driver and driver_transport together")
        self.session = {**session, "image_input": image_input, "concurrency": int(session["concurrency"]),
                        "mem_gb": int(session["mem_gb"])}
        if driver is not None:
            from multivac_rsi.agent_driver import AgentDriverSpec
            from multivac_rsi.driver_transport import validate_transport
            spec = AgentDriverSpec(**driver)
            if spec.kind != "openai_compatible":
                raise ValueError("an external session driver is openai_compatible")
            transport = validate_transport(driver_transport)
            if not transport or not transport.get("advertise_host") or transport.get("service_binding"):
                raise ValueError("an external session driver needs a metered transport with advertise_host")
            self.session.update({"driver": spec.to_dict(), "driver_transport": dict(transport)})
        else:
            if not isinstance(service, str) or not service:
                raise ValueError("service names the run's managed Driver service")
            self.session["service"] = service
        self.scorer = None

    # -- the evaluated sessions, declared for the launch preflight ---------------------

    def required_gpu_leases(self):
        """The lease one evaluation holds on the run's own Host: its sessions' env lease, no GPU.

        Each evaluation takes one env lease for its sessions
        (``session.cpu``, ``session.mem_gb``) and releases it before its
        checker step. It holds no GPU, but the gateway counts it against
        ``max_concurrent_leases`` beside the run's own (the Agent's worker, a
        managed Driver), and with ``max_parallel_evaluations`` N there are N
        of them (``multivac_rsi.launch_readiness.check_lease_demand``).

        The checker's leases are not here: the evaluator Host takes them
        (``bind``), a gateway of its own whose ceiling is
        ``max(max_concurrent_leases, shards)``, one evaluation at a time.
        """
        return ({"gpu": 0, "role": "env", "label": "the evaluated sessions' lease"},)

    @classmethod
    def evaluated_session(cls, options, agent_spec):
        """``(engine, driver, transport, environment)`` of the sessions this plugin runs, for ``multivac_rsi.observation``.

        The worker runs DSH. With the managed service the sessions call the
        model the run's own Driver serves, so the run's ``agent.driver`` is that
        model; ``image_input`` must then say the same thing about it. The
        environment is ``session.environment``: it configures the sessions' DSH
        (``RSI_DSH_FILE_TOOLS=shell`` removes its image tool).
        """
        from dataclasses import replace
        from multivac_rsi.agent_driver import AgentDriverSpec
        image_input = options.get("image_input", False)
        environment = dict((options.get("session") or {}).get("environment") or {})
        if options.get("driver") is not None:
            return ("dsh", replace(AgentDriverSpec(**options["driver"]), image_input=bool(image_input)),
                    options.get("driver_transport"), environment)
        if bool(image_input) != bool(agent_spec.driver.image_input):
            raise ValueError("checked-plan-harness image_input must equal agent.driver.image_input: the sessions "
                             "call the model the run's managed Driver serves")
        # They reach it through the run's own metered transport, so its bound decides what they may send.
        return "dsh", agent_spec.driver, getattr(agent_spec, "driver_transport", None), environment

    # -- lifecycle ------------------------------------------------------------------------

    def _agent_ids(self):
        return [name for split in self.agent_splits for name in self.splits.get(split, ())]

    def _visible_splits(self):
        return list(self.agent_splits)

    def _session_channels(self, context):
        from multivac_rsi.observation import INNER_MODEL, SESSION_INLINE, load_package_declaration, resolve_plan
        plan = getattr(context, "observation_plan", None)
        if plan is None:
            declared = load_package_declaration(context.package.root, context.package.host.manifest)
            plan = resolve_plan(declared) if declared is not None else None
        if plan is None:
            return [], {}
        channels = [c for c in plan.channels(INNER_MODEL) if c.get("delivery") == SESSION_INLINE]
        sources = {item["id"]: item for item in (plan.resolved.get("sources") or ())}
        return channels, sources

    def evaluation_capabilities(self):
        """The registered backend's capabilities, checked before any lease (``multivac_rsi.evaluation_preflight``)."""
        from multivac_rsi_evals_solvers.plan_harness_backend import plan_harness_capabilities
        return plan_harness_capabilities()

    def evaluation_fields(self):
        """The capability fields :meth:`prepare` sets: the solver's, with this harness's identity over them.

        The package's target describes its solver (modality "program"); the
        candidate here is a harness scored by Driver sessions, and the backend
        registered for it declares modality "llm". Keeping the package's
        modality refused every run at bind time ("unsupported modality=program")
        after its leases were up.
        """
        from multivac_rsi_evals_solvers.plan_harness_backend import CANDIDATE_KIND, MODALITY, NAME
        return {**super().evaluation_fields(), "adapter": NAME, "candidate_kind": CANDIDATE_KIND,
                "modality": MODALITY}

    def prepare(self, context):
        from multivac_rsi.agent_cpu import assert_image_digest_pinned
        from multivac_rsi_evals_solvers.plan_harness_backend import plan_harness_fingerprint
        target = super().prepare(context)
        missing = [name for name in self.agent_splits if name not in self.splits]
        if missing:
            raise ValueError("agent_splits names splits the source does not have: " + ", ".join(missing))
        unknown = sorted(set(self.session.get("split_session_timeout_s", {})) - set(self.splits))
        if unknown:
            raise ValueError("session.split_session_timeout_s names splits the source does not have: "
                             + ", ".join(unknown))
        self.session["worker_image"] = assert_image_digest_pinned(self.session["worker_image"])
        root = Path(self.session["runtime_source_root"])
        if not (root / "src/multivac_rsi").is_dir():
            raise ValueError("session.runtime_source_root must contain src/multivac_rsi")
        brief = (Path(context.package.root) / self.session_brief)
        if brief.is_symlink() or not brief.is_file():
            raise ValueError("session_brief is not a file in the task package: " + self.session_brief)
        self.brief = brief.read_text(encoding="utf-8")
        self.channels, self.observation_sources = self._session_channels(context)
        if self.session["image_input"] is False and self.channels:
            raise ValueError("the package delivers images to evaluated sessions; set image_input")
        protocol = self.protocol
        protocol.update({"harness_session": {k: v for k, v in self.session.items() if k != "runtime_source_root"},
                         "prompt_files": list(self.prompt_files), "plan": dict(self.plan),
                         "counts": {k: dict(v) for k, v in self.counts.items()},
                         "session_brief_sha256": hashlib.sha256(self.brief.encode("utf-8")).hexdigest(),
                         "session_channels": [c["id"] for c in self.channels],
                         "agent_splits": list(self.agent_splits)})
        self.fingerprint = plan_harness_fingerprint(protocol)
        metric = target["metrics"][0]
        return {**target, **self.evaluation_fields(),
                "metrics": [metric, target["metrics"][1],
                            # A count is a measurement too (``passed`` is a threshold on the distance).
                            *({"id": name, "direction": spec["direction"], "public": self.feedback_detail == "measure"}
                              for name, spec in self.counts.items())],
                "baseline": {"required": True, "reference_id": self.reference_id,
                             "comparison": "generation_harness", "metric": self.metric["id"]},
                "evaluator_runtime": {"fingerprint": self.fingerprint}}

    #: This evaluation records the held-out fingerprints itself, below, with
    #: the files of every held-out instance and the number tuples its prompt
    #: files carry; the base class leaves the record to it.
    records_held_out_fingerprints = True

    def freeze(self, context):
        from multivac_rsi.heldout_guard import file_fingerprint, record_fingerprints
        inventory = super().freeze(context)
        held = [split for split in self.splits if split not in self.agent_splits]
        instances = []
        for split in held:
            for name in self.splits[split]:
                folder = self.private / "splits" / split / name
                numbers = []
                # The dotted paths are read in every JSON prompt file: what a session is shown is what
                # could reach a transcript.
                for document in (folder / rel for rel in self.prompt_files if rel.endswith(".json")):
                    if not document.is_file() or not self.held_out["numbers"]:
                        continue
                    body = json.loads(document.read_text(encoding="utf-8"))
                    for path in self.held_out["numbers"]:
                        numbers += [list(v) for v in values_at(body, path)
                                    if isinstance(v, list) and len(v) >= 2
                                    and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)]
                files = [file_fingerprint(item) for item in sorted(folder.rglob("*"))
                         if item.is_file() and not item.is_symlink()]
                instances.append({"id": name, "split": split, "strings": [name] if len(name) >= 4 else [],
                                  "numbers": numbers, "files": files})
        if instances and context.host is not None:
            record_fingerprints(context.host.run_dir, instances, tolerance=self.held_out["tolerance"],
                                source=self.source)
        for key in [k for k in inventory if k.startswith("solver_") or k in {"time_limit_s", "timeout_after_s",
                                                                          "dev_instances", "dev_checker"}]:
            inventory.pop(key)
        inventory.update({"candidate_kind": "agent_harness", "plan_output": self.plan["output"],
                          "session_brief": "evaluated_sessions/session_brief.md",
                          "prompt_files": list(self.prompt_files),
                          "agent_instances": {split: split + "/instances" for split in self.agent_splits},
                          "held_out_splits": held,
                          "counts": sorted(self.counts),
                          "session_images": [c["id"] for c in self.channels]})
        return inventory

    def stage(self, context, stage):
        """The Agent-visible splits as sessions see them: allow-listed files and session images only.

        The session images are the evaluated sessions' channel, staged here so
        the Agent can see what a session receives. A run that declines a
        channel and is left with no image channel for the Agent gets none of
        them: it has said this Agent does not receive images, and a PNG in its
        workspace is the images however the brief is worded -- bash and the
        standard library decode one, and "build stdlib PNG decoder" is what
        the Agent of aisle-pka-harness-20261119a put on its todo list before
        spending the run reading spectra instead of improving the harness. A
        run that declines nothing is unchanged, including a package whose only
        declared image channel is the sessions' own: the staging is keyed on
        the run having said no, not on the package never having offered.
        """
        from multivac_rsi.observation import OUTER_AGENT, session_files
        plan = getattr(context, "observation_plan", None)
        channels = self.channels
        if channels and plan is not None and getattr(plan, "declared", False):
            if plan.declines(OUTER_AGENT) and not any(
                    c.get("modality", "image") == "image" for c in plan.channels(OUTER_AGENT)):
                channels = []
        for split in self.agent_splits:
            for name in self.splits[split]:
                source = self.data["instances"] / name
                target = stage / split / "instances" / name
                target.mkdir(parents=True)
                for rel in self.prompt_files:
                    (target / rel).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source / rel, target / rel)
                for entry in session_files(source, channels, self.observation_sources) if channels else ():
                    (target / entry["path"]).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source / entry["path"], target / entry["path"])
        (stage / "evaluated_sessions").mkdir(parents=True, exist_ok=True)
        (stage / "evaluated_sessions/session_brief.md").write_text(self.brief, encoding="utf-8")

    def bind(self, context, registry, workspace):
        from dataclasses import replace
        from multivac_rsi.execution_accounting import record_private_scope
        from multivac_rsi.host import Host
        from multivac_rsi_evals_solvers.plan_harness_backend import PlanHarnessScorer, register_plan_harness_evaluation
        from multivac_rsi_evals_solvers.solver_checker_backend import SolverCheckerRunner
        task = context.package.task_spec
        task = replace(task, budget=replace(task.budget, lease_count=self.limits["max_evaluator_leases"],
                                            max_concurrent_leases=max(task.budget.max_concurrent_leases, self.shards)))
        eval_dir = context.host.run_dir / "evaluator_host"
        eval_control = eval_dir / "control"
        eval_auth = eval_control / "authority.json"
        eval_resume = (
            bool(getattr(context.host, "resumed", False))
            and not eval_dir.is_symlink()
            and not eval_control.is_symlink()
            and eval_auth.is_file()
            and not eval_auth.is_symlink()
        )
        self.eval_host = Host.create(task, self.backend, eval_dir, resume=eval_resume)
        record_private_scope(context.host, self.eval_host, purpose="evaluator_host")
        runner = SolverCheckerRunner(self.eval_host, self.protocol, splits_root=self.private / "splits",
                                     checker_root=self.private / "checker")
        self.scorer = PlanHarnessScorer(context.host, runner, self.protocol, splits_root=self.private / "splits",
                                        brief=self.brief, session_channels=self.channels,
                                        sources=self.observation_sources,
                                        runtime_source_root=self.session["runtime_source_root"],
                                        forbidden_agent_root=workspace,
                                        session_trace_max_bytes=self.session_trace_max_bytes)
        register_plan_harness_evaluation(registry, scorer=self.scorer, protocol=self.protocol,
                                         max_parallel=self.max_parallel_evaluations)

    def candidate_digest(self, path):
        from multivac_rsi_evals_solvers.plan_harness_backend import harness_digest
        from multivac_rsi.self_iteration import validate_harness
        validate_harness(path)
        return harness_digest(path)
