"""Any open-loop task whose checker scores a JSON plan, scored on the Driver's own weights.

The registered plugin ``checked-plan-weights``: ``checked-plan-harness`` with
the two roles swapped. Its options are that plugin's, so one task package and
one source serve both arms of an acceptance, and it adds exactly what makes
the model the candidate:

* ``harness`` -- the harness every session runs under, fixed for the
  generation (``{self_harness}``). It is frozen Host-side at ``freeze`` and
  scored from there, never from the workspace copy, so the Agent cannot change
  what its candidates are measured under;
* ``adapter_base`` -- the base model an adapter candidate is served over
  (``{self_base}``), and the pristine comparison arm itself;
* ``candidate_service`` -- the one-GPU vLLM this evaluation runs to serve each
  candidate, declared to the launch check before anything is leased;
* ``candidate_transport`` -- how the evaluated sessions reach that server, and
  which request bound meters it. It is the candidate's own, not the run
  Driver's: a Driver's reviewed-deployment bound is tied to the Driver's
  endpoint and model, so it refuses a candidate this evaluation served itself.
  The bound is built at ``prepare``, so ``--check-only`` refuses a transport
  whose bound cannot admit the candidate;
* ``candidate_source`` -- where candidates come from. Only
  ``training_service``: weights reach this evaluation through
  ``train.evaluate`` on a completed owned training job, and an adapter's
  provenance is checked against that job before it is scored, so a hand-written
  adapter in the Agent's workspace is refused;
* ``adapter_base_sha256`` -- the identity the configuration declares for the
  base (``{self_base_sha256}``). It goes into the evaluator's fingerprint and
  every evaluation's facts; the base itself is served from the Host-frozen
  reference copy when the run declares one.

The metric, the splits, the checker, the counts, the held-out numbers, the
feedback split and the session block all mean what they mean for
``checked-plan-harness``; the sibling configurations of one task differ in the
candidate and in nothing else.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from multivac_rsi_evals_solvers.plan_harness import PlanHarnessEvaluation
from multivac_rsi_evals_solvers.solver_checker import _require

#: What the candidate's own server may be configured with. Its GPU count is
#: declared, not configurable upward: one card serves one candidate.
_SERVICE_FIELDS = {"image", "python", "port", "cpu", "mem_gb", "served_name", "serve_timeout_s",
                   "queue_timeout_s", "execution_timeout_s", "server_args", "environment"}
#: Where candidates may come from (``multivac_rsi.launch_readiness.CANDIDATE_PRODUCERS``).
CANDIDATE_SOURCES = ("training_service",)


class PlanWeightsEvaluation(PlanHarnessEvaluation):
    """Driver weights measured by sessions, under a fixed harness, whose plans the checker scores."""

    def __init__(self, *, harness, adapter_base, candidate_service, candidate_transport,
                 adapter_base_sha256=None, candidate_source="training_service", **options):
        from multivac_rsi.agent_cpu import assert_image_digest_pinned
        from multivac_rsi.driver_transport import validate_transport
        from multivac_rsi_evals_solvers.plan_weights_backend import (SERVED_ENVIRONMENT_OWNED,
                                                        candidate_driver_spec,
                                                        check_candidate_bound)
        super().__init__(**options)
        if candidate_source not in CANDIDATE_SOURCES:
            raise ValueError("candidate_source must be one of " + ", ".join(CANDIDATE_SOURCES)
                             + ": served weights reach this evaluation only through a completed "
                               "training job of the run's own training service")
        self.candidate_source = candidate_source
        for value, label in ((harness, "harness"), (adapter_base, "adapter_base")):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(label + " must name a directory")
        self.harness_source, self.adapter_base = Path(harness), Path(adapter_base)
        from multivac_rsi_evals_harness_support.served_weights import serving_interpreter
        if isinstance(candidate_service, dict) and "python" not in candidate_service:
            raise ValueError("candidate_service.python is required: the serving image's absolute interpreter "
                             "path (for example /usr/bin/python3.12). This plugin cannot inspect the image "
                             "when a launch is checked, and a vLLM image has no bare python on its PATH")
        service = _require(candidate_service, _SERVICE_FIELDS, {"image", "python"}, "candidate_service")
        serving_interpreter(service["python"], "candidate_service.python")
        service = {"port": 8000, "cpu": 8, "mem_gb": 64, "served_name": "plan-candidate",
                   "serve_timeout_s": 7200, "queue_timeout_s": 172800, "execution_timeout_s": 21600,
                   "server_args": (), "environment": {}, **service, "gpu": 1}
        for key in ("port", "cpu", "mem_gb", "serve_timeout_s", "queue_timeout_s", "execution_timeout_s"):
            value = service[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                raise ValueError("candidate_service." + key + " must be positive")
        if not isinstance(service["served_name"], str) or not service["served_name"].replace("-", "").isalnum():
            raise ValueError("candidate_service.served_name must be a safe served model name")
        if any(not isinstance(key, str) or not isinstance(value, str)
               for key, value in dict(service["environment"]).items()):
            raise ValueError("candidate_service.environment must be strings")
        for owned in SERVED_ENVIRONMENT_OWNED:
            if owned in dict(service["environment"]):
                # Naming the multivac-rsi-qualified cache manager here is what made
                # vLLM exit during startup in the OSWorld lane's measurement: a
                # serving image has no multivac_rsi. The plugin ships the module as
                # a file and names it itself.
                raise ValueError("candidate_service.environment may not set " + owned + ": it is the "
                                 "plugin's to set, because the module it names travels into the lease "
                                 "as a file")
        service["image"] = assert_image_digest_pinned(str(service["image"]))
        service["server_args"] = [str(item) for item in service["server_args"]]
        self.candidate_service = service
        transport = validate_transport(candidate_transport)
        if not transport or not transport.get("advertise_host") or transport.get("service_binding"):
            raise ValueError("candidate_transport is a budgeted_proxy with a bounds plugin and an "
                             "advertise_host, and binds no Driver service: the candidate's endpoint is a "
                             "lease of this evaluation's own")
        self.candidate_transport = transport
        # The bound that will meter every evaluated session, built for real
        # here and not in ``prepare``: a launch check constructs this plugin
        # and does not prepare it, so a transport whose bound cannot admit an
        # endpoint this evaluation serves itself is a ``--check-only`` refusal
        # instead of a refusal on the first attempt, after its card (the 11-19
        # review's first finding). Building one takes nothing: it reads the
        # bound's own declared limits, and no endpoint exists yet.
        self.candidate_bound = check_candidate_bound(transport, candidate_driver_spec(
            served_name=service["served_name"], base_url="http://127.0.0.1:1/v1",
            image_input=self.session["image_input"],
            timeout_s=self.session.get("request_timeout_s") or 1800))
        if adapter_base_sha256 is not None and (not isinstance(adapter_base_sha256, str)
                                                or not adapter_base_sha256.strip()):
            raise ValueError("adapter_base_sha256 is the base's declared identity, or absent")
        self.adapter_base_sha256 = (adapter_base_sha256 or "").strip()
        self.frozen_harness = None

    @classmethod
    def evaluated_session(cls, options, agent_spec):
        """``(engine, driver, transport, environment)`` of the sessions, for ``multivac_rsi.observation``.

        The sessions call the candidate rather than the run's own Driver, and
        the candidate is this same base model with an adapter over its language
        model, served by the same image: what it accepts is what
        ``agent.driver`` declares, which is what the preflight reads. vLLM
        applies a LoRA to the language model only, so an adapter never changes
        whether the model takes images.
        """
        from dataclasses import replace
        image_input = bool(options.get("image_input", False))
        if image_input != bool(agent_spec.driver.image_input):
            raise ValueError("checked-plan-weights image_input must equal agent.driver.image_input: a candidate "
                             "is the generation's base model with an adapter over it")
        environment = dict((options.get("session") or {}).get("environment") or {})
        return "dsh", replace(agent_spec.driver, image_input=image_input), None, environment

    # -- what the launch check reads before anything is leased -------------------------

    def required_gpu_leases(self):
        """The one-GPU deploy lease :class:`PlanWeightsScorer` serves every candidate on.

        It is taken while the run's managed Driver holds its own card and the
        Agent session is up, so the launch check counts it against the run's
        GPU ceilings instead of the gateway refusing it when the first
        candidate is scored (``multivac_rsi.launch_readiness.check_gpu_demand``).
        """
        return ({"gpu": int(self.candidate_service["gpu"]), "role": "deploy",
                 "label": "the lease serving each candidate (candidate_service)"},)

    def required_candidate_producer(self):
        """``training_service``: nothing else may submit weights to this evaluation."""
        return self.candidate_source

    # -- the fixed harness and the candidate kind --------------------------------------

    def evaluation_capabilities(self):
        from multivac_rsi_evals_solvers.plan_weights_backend import plan_weights_capabilities
        return plan_weights_capabilities()

    def evaluation_fields(self):
        """The harness plugin's fields, with this evaluator's name and candidate kind over them."""
        from multivac_rsi_evals_solvers.plan_weights_backend import CANDIDATE_KIND, MODALITY, NAME
        return {**super().evaluation_fields(), "adapter": NAME, "candidate_kind": CANDIDATE_KIND,
                "modality": MODALITY}

    def prepare(self, context):
        from multivac_rsi.self_iteration import validate_harness
        from multivac_rsi_evals_solvers.plan_weights_backend import plan_weights_fingerprint
        from multivac_rsi_evals_solvers.solver_checker import source_identity
        target = super().prepare(context)
        for path, label in ((self.harness_source, "harness"), (self.adapter_base, "adapter_base")):
            if path.is_symlink() or not path.is_dir():
                raise ValueError(label + " is not a directory: " + str(path))
        validate_harness(self.harness_source)
        if not (self.adapter_base / "config.json").is_file():
            raise ValueError("adapter_base has no config.json, so it is not a served model directory")
        bound = self.candidate_bound
        self.protocol.update({
            # What every session of every candidate runs under. It is part of
            # what is measured, so it is part of the evaluator's identity: a
            # score under one harness is not a score under another.
            "generation_harness_sha256": source_identity(self.harness_source)["sha256"],
            "candidate_service": {key: value for key, value in self.candidate_service.items()
                                  if key not in {"image", "environment"}},
            "candidate_transport": {"bounds_plugin": bound["bounds_plugin"],
                                    "options": dict(self.candidate_transport.get("options") or {})},
            # Declared, not re-hashed: the platform does not read 52 GiB at run
            # start. What the measurement claims its base was.
            "adapter_base_sha256": self.adapter_base_sha256,
            "candidate_source": self.candidate_source})
        self.fingerprint = plan_weights_fingerprint(self.protocol)
        return {**target, **self.evaluation_fields(),
                "baseline": {"required": True, "reference_id": self.reference_id,
                             "comparison": "pristine_base_model", "metric": self.metric["id"]},
                "evaluator_runtime": {"fingerprint": self.fingerprint}}

    def freeze(self, context):
        """Freeze the generation harness beside the splits, and say what the candidate is."""
        from multivac_rsi.artifacts import path_identity
        from multivac_rsi_evals_solvers.solver_checker import IGNORE_BYTECODE
        inventory = super().freeze(context)
        self.frozen_harness = context.private_dir / "generation_harness"
        if not self.frozen_harness.exists():
            # The generation harness is Python the platform imports, so the source
            # collects bytecode; the frozen copy must not, or it would not match.
            shutil.copytree(self.harness_source, self.frozen_harness, ignore=IGNORE_BYTECODE)
        if path_identity(self.frozen_harness)["sha256"] != self.protocol["generation_harness_sha256"]:
            raise ValueError("the generation harness changed while freezing")
        inventory.update({"candidate_kind": "weights", "candidate_source": self.candidate_source,
                          "generation_harness_sha256": self.protocol["generation_harness_sha256"],
                          "served_candidate": "one %d-GPU vLLM lease per evaluation, the adapter over the "
                                              "configured base" % int(self.candidate_service["gpu"]),
                          "comparison_arm": "the pristine base model, served under the same harness"})
        return inventory

    def bind(self, context, registry, workspace):
        from dataclasses import replace
        from multivac_rsi.execution_accounting import record_private_scope
        from multivac_rsi.host import Host
        from multivac_rsi_evals_solvers.plan_weights_backend import (PlanWeightsScorer,
                                                                register_plan_weights_evaluation)
        from multivac_rsi_evals_solvers.solver_checker_backend import SolverCheckerRunner
        if self.frozen_harness is None:
            raise ValueError("the generation harness is frozen at freeze(), before anything is bound")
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
        host = context.host

        def authorize(provenance, path):
            """Only a completed owned training job of this run's training service.

            The same closure Harbor and the GPQA profile bind, minus their
            ``agent`` branch: this evaluation's only ``candidate_source`` is
            ``training_service``, so there is no mode in which an adapter
            without provenance is scoreable.
            """
            action = host.training_action()
            if action is None:
                raise ValueError("the run's training service is not bound, so no candidate can be authorized")
            return action.authorize_artifact(provenance, path, require_gpu=True)

        self.scorer = PlanWeightsScorer(host, runner, self.protocol, splits_root=self.private / "splits",
                                        brief=self.brief, session_channels=self.channels,
                                        sources=self.observation_sources,
                                        runtime_source_root=self.session["runtime_source_root"],
                                        harness_root=self.frozen_harness, adapter_base=self.adapter_base,
                                        adapter_base_sha256=self.adapter_base_sha256,
                                        candidate_service=self.candidate_service,
                                        candidate_transport=self.candidate_transport,
                                        candidate_authorizer=authorize, mount_root=workspace,
                                        forbidden_agent_root=workspace,
                                        session_trace_max_bytes=self.session_trace_max_bytes)
        register_plan_weights_evaluation(registry, scorer=self.scorer, protocol=self.protocol)

    def reference_bound(self, reference_id, path):
        """The Host-frozen pristine base, at the path every evaluation of it will be given.

        ``bind_reference`` freezes a declared reference into Host storage and
        scores it there, so the comparison arm never arrives at the configured
        base's own path; without this the scorer would refuse its own reference
        as "not the configured base" (what the GPQA weights scorer keeps as
        ``baseline_reference``).
        """
        if self.scorer is not None and reference_id == self.reference_id:
            self.scorer.pristine_reference = Path(path).resolve()

    def candidate_digest(self, path):
        from multivac_rsi_evals_solvers.plan_weights_backend import weights_digest
        if self.scorer is not None:
            self.scorer._candidate(path)
        return weights_digest(path)

    @classmethod
    def enforced_output_cap(cls, options):
        """Return the enforced completion cap from ``candidate_transport.options.max_output_tokens``."""
        from multivac_rsi.training import read_positive_int_path

        found = read_positive_int_path(options, ("candidate_transport", "options", "max_output_tokens"))
        return (found[0], f"{found[1]} (enforced by the declared-api-limits bounds plugin)") if found else None
