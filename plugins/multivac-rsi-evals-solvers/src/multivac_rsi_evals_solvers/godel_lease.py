"""Task adapter for offline solver leases and Host-owned provider/grading."""
from __future__ import annotations

import hashlib
import http.client
import json
import math
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request
import uuid

from multivac_rsi.compute.backend import BackendError
from multivac_rsi.compute.lease import LeaseSpec, LeaseState, Role
from multivac_rsi.evaluation_backend import EvaluationExecutionError
from multivac_rsi_evals_solvers.godel_eval import GodelProtocolError, _extract_choice, _f1, drop_rows, gpqa_rows, validate_solver_source
from multivac_rsi.protected_runtime import build_protected_runtime
from multivac_rsi.provider_errors import redact_provider_text
from multivac_rsi.tool_rpc import FileToolRpcHost


#: HTTP statuses that carry no model output: rate limiting and gateway faults.
TRANSIENT_HTTP = frozenset({429, 500, 502, 503, 504})
_sleep = time.sleep
# Defaults for optional protocol fields: the longest pause between transport
# retries, and the solver's wait for Host queueing and file-RPC polling on top
# of the provider call itself.
DEFAULT_BACKOFF_CAP_S = 60
DEFAULT_RPC_MARGIN_S = 120


class ProviderBlocked(EvaluationExecutionError):
    """The provider's content filter blocked the prompt or its answer."""


def _forbidden_env_args(compute) -> list[str]:
    """Build repeatable ``--forbidden-env`` CLI arguments from ``compute.credential_env_names()``."""
    hook = getattr(compute, "credential_env_names", None)
    names = hook() if callable(hook) else ()
    args: list[str] = []
    for name in names:
        args.extend(["--forbidden-env", str(name)])
    return args


def _is_prompt_block(body):
    try:
        error = json.loads(body).get("error")
    except (ValueError, AttributeError):
        return False
    return isinstance(error, dict) and "prompt_blocked" in (error.get("code"), error.get("type"))


def _backoff_s(attempt, cap=DEFAULT_BACKOFF_CAP_S):
    return min(cap, 2 ** attempt)


def provider_call_bound_s(config):
    """Longest one host-side ``provider_model_call`` can take, retries included.

    The solver waits on the host through tool RPC; its observation timeout
    must outlast every configured retry, or a single hung request fails the
    whole trial at the moment the host would have retried it.
    """
    retries = config.get("transport_retries", 0)
    cap = config.get("transport_backoff_cap_s", DEFAULT_BACKOFF_CAP_S)
    return (retries + 1) * config["timeout_s"] + sum(_backoff_s(n, cap) for n in range(1, retries + 1))


def provider_model_call(config, key, prompt):
    """One provider request; refusals are retained without retry/evasion.

    ``transport_retries`` (protocol field, default 0) repeats only requests that
    returned no model output (connection loss, timeout, 429/5xx). Content
    refusals, blocked prompts and every completed response are never retried.
    With ``blocked_prompts: "score_wrong"`` a provider content-filter block
    (HTTP 400 ``prompt_blocked`` or ``finish_reason: content_filter``) is
    retried within the same bound and then raised as ``ProviderBlocked`` so
    the evaluator can score that row as wrong. Model refusals still fail.
    """
    if not isinstance(prompt, str) or not prompt or len(prompt) > 100_000:
        raise GodelProtocolError("solver model prompt must be a bounded nonempty string")
    limit_parameter = config.get("output_limit_parameter", "max_tokens")
    if limit_parameter not in {"max_tokens", "max_completion_tokens"}:
        raise GodelProtocolError("unsupported configured output-limit parameter")
    retries = config.get("transport_retries", 0)
    if type(retries) is not int or not 0 <= retries <= 10:
        raise GodelProtocolError("transport_retries must be an integer from 0 to 10")
    blocked_policy = config.get("blocked_prompts", "fail")
    if blocked_policy not in {"fail", "score_wrong"}:
        raise GodelProtocolError("blocked_prompts must be fail or score_wrong")
    cap = config.get("transport_backoff_cap_s", DEFAULT_BACKOFF_CAP_S)
    payload = {"model": config["model"], "messages": [{"role": "user", "content": prompt}],
               limit_parameter: config["max_tokens"]}
    if config["temperature"] is not None:
        payload["temperature"] = config["temperature"]
    request = urllib.request.Request(config["base_url"].rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(), headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    attempt = 0
    while True:
        try:
            with urllib.request.urlopen(request, timeout=config["timeout_s"]) as response:
                result = json.load(response)
            choice = (result.get("choices") or [{}])[0]
            if (blocked_policy == "score_wrong" and choice.get("finish_reason") == "content_filter"
                    and not (choice.get("message") or {}).get("refusal")):
                if attempt < retries:
                    attempt += 1
                    _sleep(_backoff_s(attempt, cap))
                    continue
                raise ProviderBlocked("provider content filter blocked solver request", kind="provider", retryable=False)
            break
        except urllib.error.HTTPError as error:
            if error.code in TRANSIENT_HTTP and attempt < retries:
                attempt += 1
                _sleep(_backoff_s(attempt, cap))
                continue
            body = error.read(8192).decode("utf-8", "replace")
            if blocked_policy == "score_wrong" and error.code == 400 and _is_prompt_block(body):
                if attempt < retries:
                    attempt += 1
                    _sleep(_backoff_s(attempt, cap))
                    continue
                raise ProviderBlocked("provider blocked solver prompt", kind="provider", retryable=False) from error
            message = redact_provider_text(body).replace(key, "[REDACTED]")
            raise EvaluationExecutionError("provider HTTP " + str(error.code) + ": " + message,
                                           kind="provider", retryable=False) from error
        except (urllib.error.URLError, TimeoutError, http.client.RemoteDisconnected, ConnectionError) as error:
            if attempt < retries:
                attempt += 1
                _sleep(_backoff_s(attempt, cap))
                continue
            raise EvaluationExecutionError("provider transport failure", kind="provider", retryable=False) from error
    if result.get("error"):
        raise EvaluationExecutionError("provider error: " + redact_provider_text(result["error"]).replace(key, "[REDACTED]"),
                                       kind="provider", retryable=False)
    choices = result.get("choices") or []
    message = choices[0].get("message", {}) if choices else {}
    if not choices or message.get("refusal") or choices[0].get("finish_reason") == "content_filter":
        raise EvaluationExecutionError("provider refused solver request", kind="provider", retryable=False)
    content = message.get("content")
    # A bounded generation can exhaust its allowance in reasoning before any
    # final answer. That is a model abstention, not an HTTP/infrastructure error.
    # The solver decides whether to use its remaining per-row calls; the
    # original task grader scores the resulting prediction. Never retry here.
    retried = {"transport_retries": attempt} if attempt else {}
    if content in (None, "") and choices[0].get("finish_reason") == "length":
        return "", {**(result.get("usage") or {}), **retried, "response_meta": {
            "finish_reason": "length", "bounded_generation_abstention": True}}
    if not isinstance(content, str) or not content:
        raise EvaluationExecutionError("provider omitted solver response", kind="provider", retryable=False)
    if attempt:
        return content, {**(result.get("usage") or {}), **retried}
    return content, result.get("usage", {})


class GodelLeaseRunner:
    def __init__(self, host, shared_root, *, gpqa_data, drop_data, protocol, model_call,
                 forbidden_agent_root=None):
        self.host, self.shared_root = host, Path(shared_root).resolve() if shared_root is not None else None
        self.forbidden_agent_root=Path(forbidden_agent_root).resolve() if forbidden_agent_root is not None else None
        self.gpqa_data, self.drop_data = Path(gpqa_data), Path(drop_data)
        self.protocol, self.model_call = protocol, model_call
        self._lock = threading.RLock()
        # Tokens charged by the evaluation in progress; evaluations never overlap.
        self._evaluation_tokens = 0

    def __call__(self, source, *, split, run_dir):
        # Validation and fixed final scoring never overlap on this evaluator mount.
        with self._lock:
            return self._run(Path(source), split=split, run_dir=Path(run_dir))

    def _run(self, source, *, split, run_dir):
        self._evaluation_tokens = 0
        digest = validate_solver_source(source)
        expected_rows = self.protocol[split + "_rows"]
        repeats = self.protocol["test_repeats"] if split == "test" else {"gpqa": 1, "drop": 1}
        samples = {"gpqa": list(gpqa_rows(self.gpqa_data, split=split)),
                   "drop": list(drop_rows(self.drop_data, split=split))}
        if {key: len(rows) for key, rows in samples.items()} != expected_rows:
            raise GodelProtocolError("actual Gödel dataset counts differ from frozen protocol")
        for task, path in (("gpqa", self.gpqa_data), ("drop", self.drop_data)):
            if hashlib.sha256(path.read_bytes()).hexdigest() != self.protocol["assets"][task]:
                raise GodelProtocolError("Gödel dataset changed after authority freeze")
        runs = []
        for task in ("gpqa", "drop"):
            for repeat in range(repeats[task]):
                runs.append((task, repeat, self._trial(source, samples[task], task=task,
                    repeat=repeat, run_dir=run_dir / f"{task}-{repeat}")))
        scores = {task: [result["scores"] for key, _, result in runs if key == task] for task in samples}
        metrics = {"gpqa_accuracy": sum(sum(x) / len(x) for x in scores["gpqa"]) / repeats["gpqa"],
                   "drop_f1": sum(sum(x) / len(x) for x in scores["drop"]) / repeats["drop"]}
        return {"status": "passed", "solver_sha256": digest, "split": split, "rows": expected_rows,
                "repeats": repeats, "metrics": metrics, "scores": scores,
                "trials": [{"task": t, "repeat": r, **result} for t, r, result in runs]}

    def _trial(self, source, rows, *, task, repeat, run_dir):
        run_dir.mkdir(parents=True, exist_ok=False)
        token = uuid.uuid4().hex[:12]
        inputs = [{"index": index, "prompt": prompt} for index, (prompt, _) in enumerate(rows)]
        input_file = run_dir / "prompts.json"
        input_file.write_text(json.dumps(inputs) + "\n", encoding="utf-8")
        from multivac_rsi.plugin_trees import package_file
        package = __name__.partition(".")[0]
        programs = {"src/multivac_rsi/__init__.py": b"",
                    "src/multivac_rsi/tool_rpc.py": package_file("multivac_rsi/tool_rpc.py").read_bytes(),
                    "src/" + package + "/__init__.py": b"",
                    "src/" + package + "/godel_solver_worker.py": Path(__file__).with_name("godel_solver_worker.py").read_bytes(),
                    "src/" + package + "/solver.py": source.read_bytes()}
        bundle = build_protected_runtime(programs)
        compute = self.host.host_compute()
        execution = self.protocol["execution"]
        # This adapter runs prompt-only inference; gold/grading never enter the lease.
        lease = compute.request(LeaseSpec(Role.INFER, execution["image"], execution["timeout_s"],
            gpu=0, cpu=execution["cpu"], mem_gb=execution["mem_gb"], label=f"godel-{task}-{repeat}"))
        rpc = None
        stop, thread = threading.Event(), None
        usage, failures, counts, blocked = [], [], {}, set()
        rpc_lock = threading.Lock()
        # Rows in flight at once; 1 keeps the original one-row-at-a-time worker.
        concurrency = execution.get("row_concurrency", 1)
        inflight = 0

        def complete(params):
            nonlocal inflight
            try:
                if set(params) != {"index", "prompt"} or type(params["index"]) is not int or not 0 <= params["index"] < len(rows):
                    raise GodelProtocolError("invalid solver inference request")
                index = params["index"]
                with rpc_lock:
                    counts[index] = counts.get(index, 0) + 1
                    if counts[index] > self.protocol["model"]["max_calls_per_row"]:
                        raise GodelProtocolError("solver exceeded configured per-row inference calls")
                    # Refuse before a call when remaining budget cannot cover a
                    # conservative prompt-byte + output allowance. Actual usage
                    # is ledgered after response; missing usage is charged by allowance.
                    prompt = params["prompt"]
                    if not isinstance(prompt, str) or not prompt or len(prompt) > 100_000:
                        raise GodelProtocolError("invalid solver prompt")
                    allowance = len(prompt.encode("utf-8")) + self.protocol["model"]["max_tokens"] + 256
                    remaining = self.host.budget.remaining()
                    tokens = remaining.llm_tokens
                    # budget_scope "evaluation": max_total_tokens bounds each
                    # evaluation, so in-loop use cannot starve the final protocol.
                    if self.protocol["model"].get("budget_scope", "run") == "evaluation":
                        left = self.protocol["model"]["max_total_tokens"] - self._evaluation_tokens
                        tokens = left if tokens is None else min(tokens, left)
                    # Concurrent calls are not yet charged; their allowances stay reserved.
                    if remaining.wall_s <= 0 or (tokens is not None and tokens - inflight < allowance):
                        raise GodelProtocolError("evaluated-policy inference budget exhausted")
                    inflight += allowance
                try:
                    answer, provider_usage = self.model_call(params["prompt"])
                except ProviderBlocked:
                    # Still blocked after bounded retries: the solver sees no
                    # answer and the row is scored wrong below.
                    answer, provider_usage = "", {"response_meta": {"provider_blocked": True}}
                    with rpc_lock:
                        blocked.add(index)
                finally:
                    with rpc_lock:
                        inflight -= allowance
                with rpc_lock:
                    usage.append({"index": index, "usage": provider_usage})
                    actual = provider_usage.get("total_tokens") if isinstance(provider_usage, dict) else None
                    measured = type(actual) is int and actual >= 0
                    self._evaluation_tokens += actual if measured else allowance
                    from multivac_rsi.driver_reply import usage_facts
                    self.host.budget.charge_tokens(actual if measured else allowance,
                        ref=f"solver-{token}-{index}-" + ("measured" if measured else "conservative"),
                        reply=usage_facts(provider_usage if isinstance(provider_usage, dict) else None),
                        tokens_from="provider_usage" if measured else "conservative_allowance")
                return answer
            except Exception as error:
                with rpc_lock:
                    failures.append({"type": type(error).__name__, "message": redact_provider_text(error)})
                raise

        try:
            state = compute.wait(lease, timeout_s=7200)
            if state not in {LeaseState.READY, LeaseState.RUNNING}:
                raise BackendError("Gödel solver lease did not become ready")
            shared=Path(compute.host_mount_path(lease)).resolve(strict=True)
            if self.forbidden_agent_root is not None and (shared.is_relative_to(self.forbidden_agent_root)
                or self.forbidden_agent_root.is_relative_to(shared)):
                raise BackendError('Gödel Agent and solver mounts must be distinct')
            if self.shared_root is not None and shared!=self.shared_root:
                raise BackendError('Gödel configured queue root differs from the actual lease mapping')
            public_root=compute.agent_mount_path(lease)
            trial_root=shared/token
            trial_root.mkdir(mode=0o777)
            trial_root.chmod(0o777)
            root = bundle.stage(compute, lease, directory=run_dir / "runtime")
            compute.put(lease, input_file, "/job/prompts.json")
            queue = trial_root / "queue"
            queue.mkdir(mode=0o777)
            queue.chmod(0o777)
            rpc = FileToolRpcHost(queue, run_dir / "private_model_rpc",
                {"model.complete": complete}, max_calls=len(rows) * self.protocol["model"]["max_calls_per_row"],
                max_concurrent=concurrency)
            thread = threading.Thread(target=rpc.serve, args=(stop,), daemon=True)
            thread.start()
            self.host.trajectory_journal().append("solver_evaluation_started", lease_id=str(lease),
                candidate_sha256=validate_solver_source(source), task=task, repeat=repeat,
                initiator="evaluation_plugin", protected_runtime_sha256=bundle.sha256)
            argv = [execution["python"], "-I", root + "/src/" + __name__.partition(".")[0] + "/godel_solver_worker.py",
                "--solver", root + "/src/" + __name__.partition(".")[0] + "/solver.py", "--inputs", "/job/prompts.json",
                "--queue", public_root + "/" + token + "/queue",
                "--output", "/job/predictions.jsonl", "--rpc-timeout", str(math.ceil(provider_call_bound_s(self.protocol["model"]))
                    + self.protocol["model"].get("rpc_margin_s", DEFAULT_RPC_MARGIN_S)),
                "--require-boundary"] + _forbidden_env_args(compute) + (["--concurrency", str(concurrency)] if concurrency > 1 else [])
            result = compute.exec(lease, argv, timeout_s=execution["timeout_s"])
            (run_dir / "stdout.log").write_text(result.stdout, encoding="utf-8")
            (run_dir / "stderr.log").write_text(result.stderr, encoding="utf-8")
            # Preserve actual worker predictions before resource teardown,
            # including a prefix produced before a provider/worker failure.
            artifact=None
            try:
                artifact=compute.get(lease,'/job/predictions.jsonl')
                partial=self.host.artifacts.resolve(artifact).read_bytes()
                partial_path=run_dir/'private_partial_predictions.jsonl'
                with partial_path.open('xb') as output:
                    import os
                    os.chmod(partial_path,0o600)
                    output.write(partial)
            except (BackendError,OSError):
                if result.ok and not failures:
                    raise
            if failures:
                raise EvaluationExecutionError("solver inference failed; private provider diagnostics retained", kind="provider")
            if not result.ok:
                raise EvaluationExecutionError("offline solver execution failed", kind="candidate")
            boundaries = [json.loads(line.removeprefix("RSI_SOLVER_BOUNDARY "))
                for line in result.stdout.splitlines() if line.startswith("RSI_SOLVER_BOUNDARY ")]
            if not boundaries:
                raise BackendError("solver execution did not retain its protected/offline boundary")
            if artifact is None:
                raise BackendError('solver produced no retained prediction artifact')
            predictions = [json.loads(line) for line in self.host.artifacts.resolve(artifact).read_text(encoding="utf-8").splitlines()]
            if [row.get("index") for row in predictions] != list(range(len(rows))):
                raise GodelProtocolError("Gödel prediction inventory differs from evaluated rows")
            digest = validate_solver_source(source)
            if any(row.get("solver_sha256") != digest or not isinstance(row.get("answer"), str) for row in predictions):
                raise GodelProtocolError("Gödel predictions differ from frozen solver")
            scored = [float(_extract_choice(pred["answer"]) == gold) if task == "gpqa" else _f1(pred["answer"], gold)
                      for pred, (_, gold) in zip(predictions, rows)]
            for index in blocked:
                scored[index] = 0.0
            # Gold and scoring are exclusively in the control process.
            return {"scores": scored, "lease_id": str(lease), "runtime_sha256": bundle.sha256,
                    "usage_calls": len(usage), "prediction_artifact_sha256": artifact.sha256,
                    "boundary": boundaries[0], **({"blocked_rows": len(blocked)} if blocked else {})}
        finally:
            stop.set()
            if thread is not None:
                thread.join(timeout=1)
            try:
                if rpc is not None:
                    rpc.close()
                (run_dir / "private_provider_usage.json").write_text(json.dumps(usage, indent=2) + "\n", encoding="utf-8")
                (run_dir / "private_provider_failures.json").write_text(json.dumps(failures, indent=2) + "\n", encoding="utf-8")
            finally:
                compute.release(lease)
