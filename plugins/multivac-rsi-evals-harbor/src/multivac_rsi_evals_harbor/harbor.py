"""Harbor benchmark scored on served candidate weights, as a registered plugin.

Everything task-specific is configuration: the Harbor dataset directory and
task selection, the agent and its arguments, the registered execution
environment, the decoding protocol enforced by the Host token proxy, the
serving image and resources, and the Host files that hold environment
credentials. The dataset bytes and codec are pinned by sha256 at prepare.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import shutil
from typing import Mapping


def tree_sha256(root):
    root = Path(root)
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).hexdigest().encode() + b"\n")
    return digest.hexdigest()


RETRY_FIELDS = ("max_retries", "include_exceptions", "min_wait_sec", "max_wait_sec", "wait_multiplier")


def retry_policy(retry):
    from multivac_rsi_evals_harbor.harbor_runtime.job_runner import SCORED_EXCEPTIONS
    if (not isinstance(retry, dict) or set(retry) - set(RETRY_FIELDS)
            or not {"max_retries", "include_exceptions"} <= set(retry)):
        raise ValueError(f"retry takes max_retries, include_exceptions and optional waits: {RETRY_FIELDS}")
    if type(retry["max_retries"]) is not int or not 1 <= retry["max_retries"] <= 10:
        raise ValueError("retry.max_retries must be an integer from 1 to 10")
    names = retry["include_exceptions"]
    if (not isinstance(names, list) or not names or len(set(names)) != len(names)
            or any(not isinstance(name, str) or not name.isidentifier() for name in names)):
        raise ValueError("retry.include_exceptions must list distinct exception type names")
    if set(names) & SCORED_EXCEPTIONS:
        raise ValueError(f"the candidate's own failures are scored, not retried: {sorted(set(names) & SCORED_EXCEPTIONS)}")
    for name in ("min_wait_sec", "max_wait_sec", "wait_multiplier"):
        value = retry.get(name)
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
            raise ValueError(f"retry.{name} must be a finite non-negative number")
    return {**retry, "include_exceptions": sorted(names)}


class HarborWeightsEvaluation:
    """Options (all from ``task_setup.options.evaluation.options``):

    ``dataset``: ``{"path", "sha256", "task_names"?, "n_tasks"?}``, the one dataset every session
    scores; or ``datasets``, a mapping from split name to such a dataset, when the run's gate and
    its final protocol score different problems -- practice on one year's and held out on another's.
    Exactly one of the two is declared. With ``datasets``, the package's own split must be among the
    keys (that is what the gate scores), the other splits are what a run's ``final.target`` or a
    report target may name, and each dataset is pinned and checked separately. A gain is only ever
    measured within a split: each split keeps its own baseline receipt, so a candidate is never
    compared with a number measured on other problems. Declaring more than one dataset also means a
    run node's measured baseline cannot be adopted, because such a baseline belongs to one split;
    ``agent``: Harbor ``{"name"|"import_path", "model_name", "kwargs"}``;
    ``environment``: ``{"type"|"import_path", "kwargs"}`` (see ``multivac_rsi_evals_harbor.harbor_environments``);
    ``proxy``: ``{"codec", "codec_sha256", "fixed", "max_context", "max_prompt", "timeout_s"?, "extra_body"?}``;
    ``serve``: ``{"image", "python"?, "gpu"?, "cpu"?, "mem_gb"?, "port"?, "server_args"?, "environment"?,
    "ready_timeout_s"?, "triton_cache_manager"? ("native" | "same_directory"), "input_modalities"?}``.
    ``serve.input_modalities`` declares the inputs the evaluation sends the served model, ``"text"``
    among them; ``["text"]`` alone starts vLLM text-only (``harbor_weights.TEXT_ONLY_SERVER_ARGS``),
    which skips its multi-modal warmup. Undeclared, the server starts as it always has. It is part of
    the evaluation identity, as all of ``serve`` is;
    ``harbor_python``, ``n_attempts``, ``n_concurrent``, ``credential_files`` ``{ENV: host path | null}``
    (null takes the value from the controller's environment);
    ``adapter_base``: the base model a LoRA adapter candidate is served over. Set it, and a
    candidate that is a PEFT adapter (``adapter_config.json`` and no ``config.json``) is served as
    base-plus-adapter by one vLLM, the way ``rsibench-gpqa-weights`` already serves one; left out,
    this evaluation takes whole checkpoints only, exactly as before. Scoring an adapter over a base
    is not the same measurement as scoring a checkpoint, so it is part of the evaluation identity;
    ``retry``: ``{"max_retries", "include_exceptions", "min_wait_sec"?, "max_wait_sec"?, "wait_multiplier"?}``
    reruns trials that failed with one of the named infrastructure exceptions. It is part of the
    evaluation identity, and the candidate's own failures (timeouts, unreadable rewards) are never retried.
    ``max_parallel_evaluations`` (default 1): how many submitted evaluations run at once, each with its
    own serving lease and ``n_concurrent`` sandboxes; the rest wait in submission order. It is not part
    of the evaluation identity.
    ``runtime_threads`` (default twice ``n_concurrent``): threads of the Harbor job runner's asyncio
    default executor, which also resolves host names for every trial connection. Configured, never
    derived from the machine's CPU count; not part of the evaluation identity.
    ``proxy_placement`` (default ``"control_host"``): where the token proxy runs. ``"serving_lease"``
    runs it on the serving worker, beside the weights, so rendering and tokenizing a conversation cost
    that lease rather than the control host every run shares. ``proxy_lease``
    ``{"python"?, "port"?, "ready_timeout_s"?}`` configures that placement; ``python`` defaults to the
    serving interpreter, which must import ``transformers``. Neither is part of the evaluation
    identity: the proxy's code, codec and parameters are, and none of them change with where it runs.
    """

    @classmethod
    def evaluation_shape(cls):
        return ('harbor', ('llm',), ('weights',))

    @classmethod
    def catalog_entry(cls):
        from multivac_rsi.library_catalog import LibraryEntry
        return LibraryEntry(
            'eval', 'harbor', 'harbor', 'agent environment evaluation: task execution, trajectories, acceptance',
            status='implemented', entrypoint='registered:multivac_rsi.task_evaluations:harbor-weights',
            notes='runs the AIME26 weights task; the agent loop and its proxy run on the control host',
        )


    #: A run started from a run node adopts the node's measured baseline
    #: (multivac_rsi.run_nodes). Set per instance: a baseline belongs to one split, so
    #: an evaluation with several datasets cannot say which one an adopted
    #: receipt was measured on.
    supports_reference_adoption = True
    #: Further score-backend modules whose code is part of the evaluation identity.
    EXTRA_SOURCES = ()

    def __init__(self, *, agent, environment, proxy, serve, harbor_python, dataset=None, datasets=None,
                 n_attempts=1, n_concurrent=8,
                 credential_files=None, served_model="candidate", delete_environment=True,
                 candidate_source="training_service", queue_timeout_s=172800, execution_timeout_s=14400, retry=None,
                 max_parallel_evaluations=1, runtime_threads=None, proxy_placement="control_host",
                 proxy_lease=None, adapter_base=None):
        if candidate_source not in ("training_service", "agent"):
            raise ValueError("candidate_source must be training_service or agent")
        if runtime_threads is None and type(n_concurrent) is int:
            runtime_threads = 2 * n_concurrent
        for name, value in (("n_attempts", n_attempts), ("n_concurrent", n_concurrent),
                            ("max_parallel_evaluations", max_parallel_evaluations), ("runtime_threads", runtime_threads)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not Path(harbor_python).is_absolute() or not Path(harbor_python).is_file():
            raise ValueError("harbor_python must be an absolute interpreter path")
        if any(not isinstance(k, str) or not k or v is not None and not Path(str(v)).expanduser().is_absolute()
               for k, v in (credential_files or {}).items()):
            raise ValueError("credential_files map environment names to absolute Host paths or null (controller env)")
        from multivac_rsi_evals_harbor.harbor_weights import check_server_args
        check_server_args(serve or {})
        serve_environment = (serve or {}).get("environment") or {}
        if isinstance(serve_environment, dict):
            from multivac_rsi_evals_harbor.harbor_weights import SERVE_ENVIRONMENT_RESERVED
            reserved = sorted(set(serve_environment) & set(SERVE_ENVIRONMENT_RESERVED))
            if reserved:
                raise ValueError("serve.environment may not set %s: with triton_cache_manager "
                                 "same_directory the serving command sets both for the module it stages, so a "
                                 "configured value would be silently replaced -- and either way a manager named "
                                 "inside the platform's own package cannot be imported on a serving image that "
                                 "has no platform package in it" % ", ".join(reserved))
        self.adapter_base = None
        if adapter_base:
            # Checked here rather than at bind, so a run whose base is missing
            # is refused by the launch check instead of after it started.
            base = Path(adapter_base)
            if not base.is_absolute() or not (base / "config.json").is_file():
                raise ValueError("adapter_base must be an absolute path to a model directory")
            self.adapter_base = str(base.resolve())
        if (dataset is None) == (datasets is None):
            raise ValueError("declare exactly one of dataset (one dataset for every session) or "
                             "datasets (one per split)")
        self.datasets = None
        if datasets is not None:
            if (not isinstance(datasets, Mapping) or not datasets
                    or any(not isinstance(split, str) or not split.strip() or not isinstance(spec, Mapping)
                           for split, spec in datasets.items())):
                raise ValueError("datasets maps a split name to that split's dataset")
            self.datasets = {str(split): dict(spec) for split, spec in datasets.items()}
            # Resolved in prepare, once the package says which split the gate scores.
            dataset = next(iter(self.datasets.values()))
            self.supports_reference_adoption = False
        self.dataset, self.agent, self.environment = dict(dataset), dict(agent), dict(environment)
        self.proxy, self.serve = dict(proxy), dict(serve)
        self.harbor_python, self.credential_files = str(harbor_python), dict(credential_files or {})
        self.job = {"n_attempts": n_attempts, "n_concurrent": n_concurrent, "delete_environment": bool(delete_environment)}
        if retry is not None:
            self.job["retry"] = retry_policy(retry)
        self.served_model, self.candidate_source = served_model, candidate_source
        self.timeouts = {"queue_timeout_s": float(queue_timeout_s), "execution_timeout_s": float(execution_timeout_s)}
        self.max_parallel_evaluations = max_parallel_evaluations
        self.runtime_threads = runtime_threads
        self.proxy_placement, self.proxy_lease = proxy_placement, dict(proxy_lease or {})
        self.scorer = self.baseline_receipt_path = None

    def required_environment(self):
        """The credentials read from the controller's environment (``credential_files`` entries
        whose path is null), so the launch check refuses a controller without them rather than
        ``prepare`` failing after the run started (AIME26 runs b and c)."""
        return sorted(name for name, path in self.credential_files.items() if path is None)

    def required_gpu_leases(self):
        """The deploy lease that serves a candidate while it is scored (``serve.gpu``).

        ``HarborWeightsScorer`` takes it for every candidate
        (``host.request_deploy``) while the Agent session's own leases are
        held, so the launch check counts it against the run's GPU ceilings
        instead of the gateway refusing it when the first candidate is scored.
        """
        return ({"gpu": int(self.serve.get("gpu", 1)), "role": "deploy",
                 "label": "the lease serving each candidate (serve.gpu)"},)

    def required_candidate_producer(self):
        """Where the candidates it scores come from: ``candidate_source``.

        ``training_service`` accepts only a completed job of the run's
        configured training service, so a run that configures none would reach
        its gate with nothing to score.
        """
        return self.candidate_source

    def prepare(self, context):
        from multivac_rsi.agent_cpu import assert_image_digest_pinned
        from multivac_rsi_evals_harbor.harbor_evaluation import evaluator_fingerprint
        from multivac_rsi_evals_harbor.harbor_runtime.token_sampling_proxy import FIXED_KEYS
        package = context.package
        self.serve["image"] = assert_image_digest_pinned(self.serve["image"])
        from multivac_rsi_evals_harbor.harbor_weights import read_credentials
        read_credentials(self.credential_files)
        self._check_candidate_source(package)
        self.split = package.primary_profile.official_eval.dataset_order
        if self.datasets is None:
            self.splits = (self.split,)
        else:
            if self.split not in self.datasets:
                raise ValueError("datasets must declare the split this package's gate scores (%s); it "
                                 "declares %s" % (self.split, ", ".join(sorted(self.datasets))))
            # The gate's dataset is the package's split; the rest are what a
            # final or report target may name.
            self.dataset = dict(self.datasets[self.split])
            self.splits = tuple(sorted(self.datasets))
        for split, spec in (self.datasets or {self.split: self.dataset}).items():
            root = Path(spec["path"])
            if not root.is_dir() or tree_sha256(root) != spec.get("sha256"):
                raise ValueError("Harbor dataset for split %s differs from its configured sha256" % split)
            for name in spec.get("task_names") or ():
                if not (root / name / "task.toml").is_file():
                    raise ValueError(f"Harbor dataset lacks task {name}")
        codec = Path(self.proxy["codec"])
        if hashlib.sha256(codec.read_bytes()).hexdigest() != self.proxy.get("codec_sha256"):
            raise ValueError("Harbor proxy codec differs from its configured sha256")
        environment = self.serve.get("environment", {})
        if not isinstance(environment, dict) or any(not isinstance(k, str) or not k.isidentifier() or not isinstance(v, str)
                                                    for k, v in environment.items()):
            raise ValueError("serve.environment maps variable names to strings")
        from multivac_rsi_evals_harbor.harbor_weights import TRITON_CACHE_MANAGERS, TRITON_COMPAT
        from multivac_rsi_evals_harbor.harbor_weights import input_modality_args
        input_modality_args(self.serve)
        if self.serve.get("triton_cache_manager", "native") not in TRITON_CACHE_MANAGERS:
            raise ValueError(f"serve.triton_cache_manager must be one of {TRITON_CACHE_MANAGERS}")
        if self.serve.get("triton_cache_manager", "native") != "native":
            self.serve["triton_compat_sha256"] = hashlib.sha256(TRITON_COMPAT.read_bytes()).hexdigest()
        if set(self.proxy.get("fixed", {})) != set(FIXED_KEYS):
            raise ValueError(f"proxy.fixed must set exactly {FIXED_KEYS}")
        if not self.agent.get("model_name") or not (self.agent.get("name") or self.agent.get("import_path")):
            raise ValueError("Harbor agent needs model_name and name or import_path")
        evaluation = package.host.run_intent.to_dict()["evaluation"]
        self._check_baseline(evaluation)
        environment = {**self.environment, "kwargs": {k: v for k, v in self.environment.get("kwargs", {}).items()
                                                      if k != "record_path"}}
        self.protocol = {"dataset": self.dataset, "agent": self.agent, "environment": environment, "proxy": self.proxy,
                         "served_model": self.served_model, "serve": self.serve, **self.job,
                         # Only when a run declares them, so one dataset keeps its protocol -- and
                         # therefore its fingerprint and its comparability -- exactly as before.
                         **({"datasets": {split: dict(spec) for split, spec in sorted(self.datasets.items())}}
                            if self.datasets is not None else {}),
                         "harbor_python": self.harbor_python, "credential_envs": sorted(self.credential_files),
                         **({"adapter_base": self.adapter_base} if self.adapter_base else {}),
                         **self._protocol_extra(context)}
        self.fingerprint = evaluator_fingerprint(self.protocol, extra_sources=self.EXTRA_SOURCES)
        metrics = list(evaluation["metrics"])
        if not any(metric["id"] == "accuracy_gain" for metric in metrics):
            metrics.append({"id": "accuracy_gain", "direction": "maximize", "public": True})
        return {"backend_api_version": "multivac_rsi.evaluation_backend.v1", "execution_mode": "async",
                "required_capabilities": ["asynchronous"], "metrics": metrics,
                "evaluator_runtime": {"image": self.serve["image"], "timeout_s": self.timeouts["execution_timeout_s"],
                                      "fingerprint": self.fingerprint}}

    def _protocol_extra(self, context):
        """Further protocol fields a variant of this evaluation scores under; none for weights."""
        return {}

    def _check_baseline(self, evaluation):
        if not evaluation.get("baseline", {}).get("reference_id"):
            raise ValueError("Harbor evaluation configuration must declare a baseline reference_id")

    def _check_candidate_source(self, package):
        if self.candidate_source == "training_service" and "train" not in package.task_spec.extra.get("service_only_roles", []):
            raise ValueError("Harbor weights training requires the configured service-only TRAIN route")

    def candidate_digest(self, path):
        """The broker's own payload digest: the one candidate-digest convention.

        Without this hook the final protocol fingerprinted the checkpoint with the
        ArtifactStore digest while the gate and the run result use
        ``payload_digest``, so every harbor-weights run reported
        ``digest_verified: false`` (v02gpu-c2-aime26-20261115d).
        """
        from multivac_rsi.monitor import payload_digest
        return payload_digest(kind="weights", answers={}, path=Path(path))

    def bind(self, context, registry, workspace):
        from multivac_rsi_evals_harbor.harbor_evaluation import register_harbor_evaluation
        from multivac_rsi_evals_harbor.harbor_weights import HarborWeightsScorer
        host = context.host
        for split, spec in (self.datasets or {self.split: self.dataset}).items():
            if tree_sha256(spec["path"]) != spec["sha256"]:
                raise ValueError("Harbor dataset for split %s changed after prepare" % split)

        def authorize(provenance, path):
            if provenance is None and self.candidate_source == "agent":
                return None
            action = host.training_action()
            if action is None:
                raise ValueError("Harbor training service is not bound")
            return action.authorize_artifact(provenance, path, require_gpu=True)

        self.scorer = HarborWeightsScorer(host, workspace, protocol=self.protocol, harbor_python=self.harbor_python,
                                          serve=self.serve, credential_files=self.credential_files,
                                          candidate_authorizer=authorize, max_parallel=self.max_parallel_evaluations,
                                          runtime_threads=self.runtime_threads,
                                          proxy_placement=self.proxy_placement, proxy_lease=self.proxy_lease,
                                          adapter_base=self.adapter_base, **self.timeouts)
        self.baseline_receipt_path = host.run_dir / "heval/baseline_receipt.json"
        register_harbor_evaluation(registry, scorer=self.scorer, protocol=self.protocol, split=self.split,
                                   splits=self.splits, max_parallel=self.max_parallel_evaluations,
                                   baseline_receipt_path=self.baseline_receipt_path)

    def reference_bound(self, reference_id, path):
        self.scorer.bind_reference(reference_id, path)

    def reference_adopted(self, reference_id, directory):
        """Candidates compare against the adopted receipt, as the evaluator itself writes it."""
        shutil.copyfile(Path(directory) / "receipt.json", self.baseline_receipt_path)

    @classmethod
    def enforced_output_cap(cls, options):
        """Return the enforced completion cap from ``proxy.fixed.max_tokens``."""
        from multivac_rsi.training import read_positive_int_path

        found = read_positive_int_path(options, ("proxy", "fixed", "max_tokens"))
        return (found[0], f"{found[1]} (enforced by harbor's token sampling proxy)") if found else None
