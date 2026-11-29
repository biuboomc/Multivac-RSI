"""Host-side scoring of an Agent harness on an open-loop task whose checker scores a JSON plan.

The candidate is a harness directory (``AGENTS.md`` plus ``skills/*.md``). For
each instance of the requested split, a fresh DSH session under that harness,
driven by the generation's own Driver, reads the task's session brief and the
instance's allow-listed files (and, for a ``session_inline`` observation
channel, the instance's images) and ends its reply with one fenced JSON plan.
The sessions run in one Host-owned evaluation lease from the Agent runner
image (``dsh_harness_worker``); only prompts and session files enter it.
Every session reaches its model through a Host-side metered proxy, so its
tokens count toward the run budget: with the managed service, the run's own
bound transport (the one the Agent's traffic uses); with an external Driver,
the configured transport.

The plans then go through the task's own checker exactly as a solver
program's output would: they are packed as a fixed, platform-written program
whose only action is to copy one instance's plan to the output path, and
:class:`~multivac_rsi_evals_solvers.solver_checker_backend.SolverCheckerRunner` runs that
program and the checker in the evaluator Host's protected offline leases. So
the checker, the frozen splits, the score modes and the per-task rows are the
solver-checker ones, unchanged. Nothing here names a task.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import tempfile
import time
import uuid

from multivac_rsi.adapters import EvaluationReceipt
from multivac_rsi.compute.backend import BackendError
from multivac_rsi.config_snapshot import thaw_json
from multivac_rsi.evaluation_backend import EvaluationCapabilities, EvaluationExecutionError, ThreadedEvaluationBackend
from multivac_rsi import outcome_classes
from multivac_rsi_evals_solvers.solver_checker_backend import FEASIBLE_RATE, FEEDBACK_MODES, PER_TASK, instance_outcome, outcome_record

NAME = "checked_plan_harness"
CANDIDATE_KIND = "agent_harness"
#: What the evaluated candidate is measured through: Driver sessions, not a program.
MODALITY = "llm"


def harness_digest(path) -> str:
    """The one identity of a harness candidate: the broker's own payload digest.

    The broker writes ``payload_digest`` into every reference's and attempt's
    ``execution_context.candidate_sha256``; this backend compared it with
    ``path_identity`` instead, so every Agent reference and attempt failed with
    "harness differs from the frozen candidate" before a session ran
    (aisle-color001-smoke-20261116f). The final protocol and the plugin's
    ``candidate_digest`` use this too, so there is one digest, not two.
    """
    from multivac_rsi.monitor import payload_digest
    return payload_digest(kind=CANDIDATE_KIND, answers={}, path=Path(path))
#: The fixed program a split's plans are packed as. ``$1`` is the instance
#: directory, ``$2`` the output path the checker reads.
PLAN_PROGRAM = """#!/bin/sh
set -eu
here=$(dirname "$0")
name=$(basename "$1")
[ -f "$here/plans/$name.json" ] || exit 3
cp "$here/plans/$name.json" "$2"
"""
PLAN_SUFFIX = ("\n\nEnd your reply with the plan as exactly one fenced code block that starts with ```json "
               "and holds only the plan's JSON. Write nothing after that block.")
_FENCE = re.compile(r"```json[ \t]*\n(.*?)\n?```", re.DOTALL)
_SOURCES = ("multivac_rsi_evals_solvers/plan_harness_backend.py", "multivac_rsi_evals_solvers/plan_harness.py",
            "multivac_rsi_evals_harness_support/dsh_harness_worker.py", "multivac_rsi_evals_solvers/solver_checker_backend.py",
            "multivac_rsi/self_iteration.py", "multivac_rsi/runner/engines.py")
#: The packages the session worker imports beside multivac_rsi, staged and pinned with it.
WORKER_PACKAGES = ("multivac_rsi_evals_harness_support",)


class DriverAdmissionRefused(BackendError):
    """The run's managed Driver cannot be used at all, refused before any lease is taken.

    A configuration refusal (no binding and nothing served; an unmetered
    transport), not a service that is down: asking again changes nothing, so
    the evaluation fails not retryable, under ``DRIVER_ADMISSION_REFUSED``,
    and the broker stops a reference that keeps failing this way
    (``eval_broker.REFERENCE_FAILURE_CAP``). pkasmoke08-20261129c's 595
    reference retries were this refusal, reported as retryable infrastructure.
    """

    def __init__(self, message, code=None):
        super().__init__(message)
        self.code = code or DRIVER_ADMISSION_REFUSED


#: The failure code a ``DriverAdmissionRefused`` evaluation is recorded under.
DRIVER_ADMISSION_REFUSED = "driver_admission_refused"
#: ... and the one when the endpoint a layer above serves lists another model
#: (``managed_driver.ServedModelMismatch``): just as deterministic, its own class.
SERVED_MODEL_MISMATCH = "served_model_mismatch"


class PlanHarnessError(ValueError):
    pass


#: What an evaluated session could act on to reach the network: a URL to a
#: non-loopback host, a fetching command or library, or a DSH web tool. A
#: candidate harness is model-written text the sessions follow, so one that
#: names these is refused before any lease (run i's sessions, and its Agent,
#: tried to fetch the task's upstream benchmark repository). This is a
#: tripwire on the text, not containment: the tools themselves are removed
#: (``RSI_DSH_WEB_TOOLS=disabled``) and egress is the session's ``egress`` mode.
_NETWORK_INSTRUCTIONS = (
    ("url", re.compile(r"\b(?:https?|ftp)://(?!(?:localhost|127\.0\.0\.1|0\.0\.0\.0|\[::1\])(?:[:/]|\b))\S+", re.I)),
    ("fetch command", re.compile(r"\b(?:curl|wget|aria2c|git\s+(?:clone|fetch|pull|ls-remote)"
                                 r"|pip3?\s+(?:install|download)|-m\s+pip\s+(?:install|download)"
                                 r"|npm\s+(?:install|i)|apt(?:-get)?\s+install)\b", re.I)),
    ("fetch library", re.compile(r"\b(?:urllib\.request|urlopen|requests\.(?:get|post|session|request)"
                                 r"|httpx|aiohttp|http\.client|socket\.create_connection)\b", re.I)),
    ("web tool", re.compile(r"\bweb[_-](?:fetch|search)\b", re.I)),
)


def network_instructions(path) -> list[str]:
    """``file:line: kind 'match'`` for each network reach a harness's text names."""
    from multivac_rsi.self_iteration import validate_harness
    root = Path(path)
    found = []
    for relative in validate_harness(root):
        for number, line in enumerate((root / relative).read_text(encoding="utf-8").splitlines(), 1):
            for kind, pattern in _NETWORK_INSTRUCTIONS:
                match = pattern.search(line)
                if match:
                    found.append("%s:%d: %s %r" % (relative, number, kind, match.group(0)[:80]))
    return found


def plan_harness_fingerprint(protocol) -> str:
    from multivac_rsi.plugin_trees import package_file
    manifest = {"sources": {name: hashlib.sha256(package_file(name).read_bytes()).hexdigest() for name in _SOURCES},
                "protocol": thaw_json(protocol), "plan_program": PLAN_PROGRAM, "plan_suffix": PLAN_SUFFIX}
    return "checked-plan-harness@sha256:" + hashlib.sha256(json.dumps(
        manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def extract_plan(text, max_bytes):
    """The last fenced ``json`` block of a reply, as canonical JSON bytes; None when there is none."""
    blocks = _FENCE.findall(text or "")
    if not blocks:
        return None, "no_json_block"
    try:
        value = json.loads(blocks[-1])
    except ValueError:
        return None, "invalid_json"
    data = (json.dumps(value, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
    if len(data) > max_bytes:
        return None, "plan_too_large"
    return data, None


def count_metrics(counts, results, ids):
    """Declared counts over the checker's own result fields: ``equals`` counts, ``sum`` adds."""
    out = {}
    for name, spec in counts.items():
        if spec.get("sum"):
            total = 0.0
            for instance in ids:
                value = results.get(instance, {}).get(spec["field"])
                if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                    total += float(value)
            out[name] = total
        else:
            out[name] = float(sum(results.get(instance, {}).get(spec["field"]) == spec["equals"] for instance in ids))
    return out


def session_outcome(row, checked):
    """One instance's outcome class: the session's own end first, then the checker's.

    A session that produced a plan is classed by what the checker made of it
    (``checked``). Otherwise the plan program had nothing to copy and the
    checker saw only a failed program, so the session says why: it ran out its
    deadline, it failed, it ended without a plan block, or its plan block was
    not a usable plan.
    """
    if row.get("plan") == "extracted":
        return checked
    status = row.get("status")
    if status == "timeout":
        return outcome_classes.TIMEOUT
    if status != "ok":
        return outcome_classes.ERROR
    if row.get("plan") == "no_json_block":
        return outcome_classes.NO_SUBMISSION
    return outcome_classes.REJECTED


def session_deadline(session, split):
    """The deadline, in seconds, each evaluated session of ``split`` runs under.

    ``session.split_session_timeout_s[split]`` where the configuration names
    the split, otherwise ``session.session_timeout_s``. The deadline decides
    what an unanswered instance scores, so the receipt quotes it
    (``session_deadline_s``); no metric, gate or Agent feedback reads it.
    """
    per_split = session.get("split_session_timeout_s") or {}
    return per_split.get(split, session["session_timeout_s"])


def session_seconds(rows, ids):
    """Each evaluated session's own wall-clock seconds, from its worker row's ``elapsed_s``.

    ``per_task`` rows carry ``seconds`` too, but those time the checker's run of
    the packed plan program, which only prints a plan back -- so they read 0.0
    on every harness evaluation. This is the session itself: from its start in
    the worker to its row, a timed-out one included. A receipt fact only: no
    metric, gate or Agent feedback reads it (``project_feedback`` passes
    ``per_task`` and the metrics alone).
    """
    wanted = set(ids)
    out = {}
    for row in rows:
        name, value = row.get("id"), row.get("elapsed_s")
        if (name in wanted and isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value) and value >= 0):
            out[str(name)] = round(float(value), 3)
    return out


def reached_model(row) -> bool:
    """Whether one evaluated session reached the model.

    It did if it ended ``ok``, or if its native traces record at least one
    model response (``tokens.model_calls``, counted from the usage records
    ``harness_session_evidence.token_totals`` reads). A session cut at its
    deadline after 47 model calls reached the model; one whose every request
    was refused, or that never started, did not. Trajectory events alone do
    not count: a session whose requests all failed still writes them.
    """
    if row.get("status") == "ok":
        return True
    tokens = row.get("tokens")
    calls = tokens.get("model_calls") if isinstance(tokens, Mapping) else None
    return isinstance(calls, int) and not isinstance(calls, bool) and calls > 0


def session_outcomes(rows, detail, ids, metric):
    """The outcome record of a split's sessions over the checker's per-instance scores.

    ``metric`` is the metric **mapping**, and the id is taken out of it here.
    It used to be the id alone, which was enough while what counted as a
    measured instance did not depend on the score mode. It does now
    (:func:`instance_outcome` reads the mode to decide), and a parameter named
    ``metric`` that held only an id made passing it on look like a one-argument
    change -- it is not, and the mismatch showed up as ``'str' object has no
    attribute 'get'``.
    """
    sessions = {row.get("id"): row for row in rows}
    classes = {name: session_outcome(sessions.get(name) or {}, instance_outcome(detail[name], metric))
               for name in ids}
    return outcome_classes.summarize(classes, {name: detail[name].get("score") for name in ids},
                                     metric=metric["id"])


def instance_prompt(brief, instance_dir, prompt_files, images):
    parts = [brief.rstrip(), "", "## This instance"]
    for rel in prompt_files:
        text = (Path(instance_dir) / rel).read_text(encoding="utf-8")
        fence = "json" if rel.endswith(".json") else ""
        parts += ["", "### " + rel, "```" + fence, text.rstrip(), "```"]
    if images:
        parts += ["", "### Images",
                  "These image files are in your working directory. Open each one with your image-reading "
                  "tool; reading them as text shows only bytes."]
        parts += ["- " + item for item in images]
    return "\n".join(parts) + PLAN_SUFFIX


class PlanHarnessScorer:
    """Candidate harness -> one session per instance -> plans -> the task's checker."""

    #: What every token request of an evaluated session is booked as.
    PURPOSE = "harness_evaluation"
    #: The Host-side summary this scorer writes beside its sessions.
    SUMMARY = "plan_harness.json"

    def __init__(self, host, runner, protocol, *, splits_root, brief, session_channels, sources,
                 runtime_source_root, forbidden_agent_root=None, session_trace_max_bytes=None):
        from multivac_rsi_evals_harness_support.harness_session_evidence import (DEFAULT_SESSION_TRACE_MAX_BYTES,
                                                                     parse_trace_cap)
        self.host, self.runner, self.protocol = host, runner, thaw_json(protocol)
        # Not part of the protocol: how much evidence is kept does not change
        # what is measured, so it must not change the evaluator's fingerprint.
        self.session_trace_max_bytes = parse_trace_cap(
            DEFAULT_SESSION_TRACE_MAX_BYTES if session_trace_max_bytes is None else session_trace_max_bytes)
        self.splits_root, self.brief = Path(splits_root), brief
        self.channels, self.sources = list(session_channels), dict(sources)
        self.runtime_source_root = Path(runtime_source_root)
        self.forbidden_agent_root = Path(forbidden_agent_root).resolve() if forbidden_agent_root else None
        self.session = self.protocol["harness_session"]

    # -- the generation's Driver, as GPQA's harness evaluation reaches it ------------

    def _managed_transport(self):
        """The run's managed Driver as the Agent reaches it: held here, or served from above.

        :func:`multivac_rsi.managed_driver.evaluation_driver` decides, for both
        harness-evaluation plugins; this one only names the failure in its own
        error type, so an evaluation that cannot reach its Driver fails as a
        backend error either way.
        """
        from multivac_rsi import managed_driver
        try:
            return managed_driver.evaluation_driver(self.host, self.session["service"])
        except managed_driver.ServedModelMismatch as error:
            raise DriverAdmissionRefused(str(error), SERVED_MODEL_MISMATCH) from None
        except ValueError as error:
            raise DriverAdmissionRefused(str(error)) from None
        except managed_driver.ManagedDriverUnavailable as error:
            raise BackendError(str(error)) from None

    def _driver_spec(self):
        """The model the evaluated sessions call, and the transport that meters it.

        Lifted out of :meth:`_session_driver` unchanged: the run's managed
        service reached through its own bound transport, or the configured
        external Driver. A sibling plugin whose candidate *is* the model
        (``checked-plan-weights`` serves it on a lease of its own) overrides
        this one method and keeps the metered proxy below as it is.
        """
        from multivac_rsi.agent_driver import AgentDriverSpec
        session = self.session
        if self._drives_the_managed_service():
            return self._managed_transport()
        return AgentDriverSpec(**session["driver"]), session["driver_transport"]

    def _drives_the_managed_service(self):
        """Whether the sessions are driven by the run's managed Driver (held or served).

        One answer for :meth:`_driver_spec` and for the check after the
        sessions, so the two cannot disagree. A sibling whose sessions drive a
        server of its own overrides it.
        """
        return "driver" not in self.session

    @contextmanager
    def _session_driver(self):
        """Yield (worker driver config, extra environment, credential).

        Both modes put a Host-side metered proxy in front of the model, so every
        evaluated session's tokens are charged to the run budget: the external
        Driver through the configured transport, the managed service through
        the run's own bound transport (the one the Agent's traffic uses).
        """
        from multivac_rsi.agent_process import DRIVER_CREDENTIAL_ENV
        from multivac_rsi.driver_proxy import DriverStreamProxy, failure_event
        from multivac_rsi.driver_transport import SCOPE_ENV, configured_model_client
        session = self.session
        image = {"image_input": True} if session["image_input"] else {}
        spec, transport = self._driver_spec()
        journal = self.host.trajectory_journal()
        with configured_model_client(self.host, spec, transport, purpose=self.PURPOSE) as client:
            proxy = DriverStreamProxy(client, host=transport.get("listen_host", "0.0.0.0"), port=transport.get("port", 0),
                                      on_failure=lambda **fields: journal.append(
                                          failure_event(fields), purpose=self.PURPOSE, **fields))
            proxy.start()
            try:
                address = transport["advertise_host"]
                address = "[" + address + "]" if ":" in address else address
                yield ({"kind": "openai_compatible", "base_url": f"http://{address}:{proxy.server.server_port}/v1",
                        "model": spec.model, "api_key_env": DRIVER_CREDENTIAL_ENV, "timeout_s": spec.timeout_s,
                        "api_protocol": spec.api_protocol, "output_limit_parameter": spec.output_limit_parameter,
                        **image}, {SCOPE_ENV: proxy.scope_id}, proxy.api_key)
            finally:
                proxy.close()
        if self._drives_the_managed_service():
            # Still there once the sessions are over, or what they wrote is not
            # a measurement: a session whose Driver went away mid-evaluation
            # ends without a plan and would be scored at the penalty, quietly
            # lowering the candidate. Asked here, before any checker runs, so a
            # Driver that is gone fails the evaluation as infrastructure --
            # retryable, whatever the reason: leases were taken by now, so this
            # is no refusal at admission.
            try:
                self._managed_transport()
            except DriverAdmissionRefused as error:
                raise BackendError(str(error)) from None

    def _record_egress(self, compute, lease, run_dir):
        """Keep the sessions' egress report, journal it, and refuse the evaluation when configured to."""
        report = _egress_report(compute, lease, self.host)
        (Path(run_dir) / "egress.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                                                   encoding="utf-8")
        seen = report.get("non_driver_endpoints")
        self.host.trajectory_journal().append(
            "evaluated_session_egress", purpose=self.PURPOSE, enforcement="advisory",
            non_driver_endpoints=seen, samples=report.get("samples"), missing=report.get("missing"))
        if self.session.get("egress_violation") == "fail" and (seen is None or seen > 0):
            raise BackendError("evaluated sessions reached %s endpoint(s) other than the Driver proxy (or left no "
                               "egress report); see Host egress.json" % ("unknown" if seen is None else seen))

    # -- one evaluation ---------------------------------------------------------------

    def __call__(self, candidate, *, split, run_dir):
        from multivac_rsi.self_iteration import validate_harness
        candidate = Path(candidate).resolve()
        if self.forbidden_agent_root is not None and candidate.is_relative_to(self.forbidden_agent_root):
            raise PlanHarnessError("score the Host-frozen candidate, never the live Agent tree")
        validate_harness(candidate)
        reach = network_instructions(candidate)
        if reach:
            raise PlanHarnessError(
                "evaluated sessions run offline with no web tools; the candidate harness names network access "
                "it could act on, so it is not evaluated. Remove these and resubmit: " + "; ".join(reach[:20]))
        ids = sorted(self.protocol["splits"].get(split) or ())
        if not ids:
            raise PlanHarnessError("split is not part of the frozen protocol: " + str(split))
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        with self._session_driver() as (driver, environment, credential):
            rows = self._sessions(candidate, split, ids, run_dir, driver, environment, credential)
        program = run_dir / "plans_program"
        (program / "plans").mkdir(parents=True)
        (program / "run.sh").write_text(PLAN_PROGRAM, encoding="utf-8")
        plans = {}
        for row in rows:
            data, reason = extract_plan(row.get("final", ""), self.protocol["plan"]["max_bytes"])
            row["plan"] = "extracted" if data is not None else reason
            if data is not None:
                (program / "plans" / (row["id"] + ".json")).write_bytes(data)
                plans[row["id"]] = hashlib.sha256(data).hexdigest()
        (run_dir / "sessions.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                                                encoding="utf-8")
        raw = dict(self.runner(program, split=split, run_dir=run_dir / "checker"))
        detail = json.loads((run_dir / "checker" / "private_instance_results.json").read_text(encoding="utf-8"))
        metrics = dict(raw["metrics"])
        metrics.update(count_metrics(self.protocol["counts"], detail, ids))
        from multivac_rsi_evals_harness_support.harness_session_evidence import token_receipt
        tokens = token_receipt(rows)
        summary = {"split": split, "instances": len(ids), "sessions_ok": sum(r.get("status") == "ok" for r in rows),
                   "sessions_reached_model": sum(reached_model(r) for r in rows),
                   "plans_extracted": len(plans), "plans_sha256": plans, "metrics": metrics,
                   "session_tokens": tokens, "session_deadline_s": session_deadline(self.session, split)}
        if "driver" not in self.session:
            # Which lease served the sessions: this run's own, or the holder's
            # when a layer above served it (no process identity to record then).
            from multivac_rsi.managed_driver import evaluation_driver_source
            summary["driver_service"] = evaluation_driver_source(self.host, self.session["service"])
        (run_dir / self.SUMMARY).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n",
                                            encoding="utf-8")
        if rows and not summary["sessions_reached_model"]:
            # No session reached the model: that measures the setup, not the
            # harness. Until 11-19 the test was "no session ended ok", which
            # voided aisle-pka-smoke-20261118g's final evaluation: both sessions
            # ran out their 7200 s after 47 and 59 model calls, the checker had
            # scored both instances at the infeasible penalty, and the platform
            # threw that away as an infrastructure failure. A session that timed
            # out after reaching the model is a measured instance that wrote no
            # plan -- scored at the penalty, classed ``timeout`` -- exactly as a
            # timed-out instance already was in an evaluation where another
            # session ended ok, and as upstream AISLE scores a missing answer.
            #
            # ``retryable`` (the adapter's ``score``) is the diagnostic the Agent
            # and the run report see; the platform does not act on it. Running
            # again can help here and does happen: a baseline measured before the
            # Agent is re-run up to twice, and the Agent may resubmit a practice
            # attempt or a reference (``retry_failed``). A final evaluation is
            # never re-run: its receipt directory is sealed once it holds evidence.
            raise BackendError("no harness evaluation session reached the model (none ended ok and no "
                               "session's traces record a model call); see Host sessions.jsonl")
        return {"status": "passed", "split": split, "instances": ids, "metrics": metrics,
                "per_task": raw.get("per_task"), "output_artifact_sha256": raw["output_artifact_sha256"],
                "sessions_ok": summary["sessions_ok"], "plans_extracted": len(plans), "session_tokens": tokens,
                "session_seconds": session_seconds(rows, ids),
                "session_deadline_s": summary["session_deadline_s"],
                # Beside the metrics: which sessions were measured, which timed
                # out or wrote no plan, and the mean over the measured alone.
                outcome_classes.METADATA_KEY: session_outcomes(rows, detail, ids, self.protocol["metric"])}

    def _sessions(self, candidate, split, ids, run_dir, driver, driver_environment, credential):
        """Run one evaluated session per instance of ``split``, each under :func:`session_deadline`."""
        from multivac_rsi.agent_cpu import stage_platform_runtime
        from multivac_rsi.compute.lease import LeaseSpec, Role
        from multivac_rsi.compute.readiness import wait_compute_ready
        from multivac_rsi.observation import session_files
        session = self.session
        base_url = driver["base_url"]
        compute = self.host.host_compute()
        lease = compute.request(LeaseSpec(Role.ENV, session["worker_image"], int(session["execution_timeout_s"]),
                                          gpu=0, cpu=session["cpu"], mem_gb=session["mem_gb"],
                                          label="plan-harness-evaluation"))
        observed = {}
        try:
            wait_compute_ready(compute, lease, session["queue_timeout_s"])
            runtime = stage_platform_runtime(compute, lease, self.runtime_source_root, WORKER_PACKAGES)
            compute.put(lease, candidate, "/job/harness")
            with tempfile.TemporaryDirectory(prefix="rsi-plan-harness-") as temporary:
                temporary = Path(temporary)
                questions, files_root = [], temporary / "files"
                files_root.mkdir()
                for name in ids:
                    instance = self.splits_root / split / name
                    # Only the declared image files leave the frozen instance; the
                    # prompt carries only the allow-listed text files.
                    entries = session_files(instance, self.channels, self.sources) if self.channels else []
                    observed[name] = [{k: e[k] for k in ("channel", "path", "sha256", "bytes")} for e in entries]
                    files = []
                    for entry in entries:
                        target = files_root / name / entry["path"]
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(instance / entry["path"], target)
                        files.append({"from": "/job/files/%s/%s" % (name, entry["path"]),
                                      "to": "observations/" + entry["path"]})
                    questions.append({"id": name, "files": files, "prompt": instance_prompt(
                        self.brief, instance, self.protocol["prompt_files"], [f["to"] for f in files])})
                config = {"harness": "/job/harness", "questions": "/job/questions.json",
                          "output": "/job/out/answers.jsonl", "workroot": "/job/sessions",
                          "concurrency": session["concurrency"], "session_timeout_s": session_deadline(session, split),
                          "driver": driver}
                if credential is not None:
                    config["credential_file"] = "/job/driver_credential"
                    secret = temporary / "driver_credential"
                    secret.touch(mode=0o600)
                    secret.write_text(credential, encoding="utf-8")
                    compute.put(lease, secret, "/job/driver_credential")
                (temporary / "questions.json").write_text(json.dumps(questions), encoding="utf-8")
                (temporary / "config.json").write_text(json.dumps(config), encoding="utf-8")
                compute.put(lease, files_root, "/job/files")
                compute.put(lease, temporary / "questions.json", "/job/questions.json")
                compute.put(lease, temporary / "config.json", "/job/config.json")
            environment = {**session["environment"], **driver_environment, "PYTHONPATH": runtime["PYTHONPATH"],
                           "NO_PROXY": "localhost,127.0.0.1," + base_url.split("//", 1)[1].split(":", 1)[0].split("/", 1)[0]}
            environment["no_proxy"] = environment["NO_PROXY"]
            # Evaluated sessions never get DSH web_search/web_fetch, whatever the
            # egress mode: web_search also sends the session's scoped Driver
            # credential to a third-party search API.
            environment["RSI_DSH_WEB_TOOLS"] = "disabled"
            if session["image_input"]:
                environment["RSI_AGENT_IMAGE_INPUT"] = "1"
            command = [session["python"], "-m", "multivac_rsi_evals_harness_support.dsh_harness_worker", "/job/config.json"]
            driver_only = session.get("egress") == "driver_only"
            if driver_only:
                # Advisory routing plus detection; the unit itself stays open
                # (multivac_rsi.egress_watch says why nothing stronger is available).
                from multivac_rsi.egress_watch import advisory_environment
                from urllib.parse import urlsplit
                endpoint = urlsplit(base_url)
                environment.update(advisory_environment(endpoint.hostname))
                environment["RSI_DSH_WEB_TOOLS"] = "disabled"
                command = [session["python"], "-m", "multivac_rsi.egress_watch",
                           "--allow", "%s:%d" % (endpoint.hostname, endpoint.port or 80),
                           "--out", "/job/out/egress.json", "--", *command]
            started = time.monotonic()
            result = compute.connect_exec(lease, ["env", *[f"{k}={v}" for k, v in sorted(environment.items())],
                *command], timeout_s=int(session["execution_timeout_s"]))
            if driver_only:
                self._record_egress(compute, lease, run_dir)
            (run_dir / "worker.json").write_text(json.dumps({"exit_code": result.exit_code,
                "timed_out": result.timed_out, "stdout_tail": result.stdout[-4000:], "stderr_tail": result.stderr[-8000:],
                "elapsed_s": round(time.monotonic() - started, 3), "lease_id": str(lease),
                "session_files": observed}, indent=2) + "\n", encoding="utf-8")
            if result.exit_code != 0 or result.timed_out:
                raise BackendError("harness evaluation worker failed; see Host worker.json")
            artifact = compute.get(lease, "/job/out/answers.jsonl")
            rows = [json.loads(line) for line in
                    self.host.artifacts.resolve(artifact).read_text(encoding="utf-8").splitlines() if line]
            # Before the release: the traces exist only in the lease.
            from multivac_rsi_evals_harness_support.harness_session_evidence import retain_session_traces
            retain_session_traces(compute, lease, rows, run_dir / "sessions", max_bytes=self.session_trace_max_bytes,
                                  resolve=self.host.artifacts.resolve)
        finally:
            compute.release(lease)
        if [row.get("id") for row in rows] != ids:
            raise BackendError("harness evaluation returned a different instance set")
        return rows


def _egress_report(compute, lease, host):
    try:
        artifact = compute.get(lease, "/job/out/egress.json")
        return json.loads(host.artifacts.resolve(artifact).read_text(encoding="utf-8"))
    except Exception as error:  # noqa: BLE001 -- a missing report is itself the finding
        return {"schema": "multivac_rsi.egress_watch.v1", "missing": type(error).__name__}


class PlanHarnessAdapter:
    name = NAME
    #: The candidate kind a target of this adapter must declare.
    KIND = CANDIDATE_KIND
    #: How a refusal names this evaluator, and what it calls its candidate.
    LABEL = "checked-plan harness"
    DIFFERS = "harness differs from the frozen candidate"
    CHANGED = "harness changed during evaluation"

    def __init__(self, scorer, protocol, fingerprint):
        self.scorer, self.protocol, self.fingerprint = scorer, thaw_json(protocol), fingerprint
        self._receipt = None

    def metric_names(self):
        return [self.protocol["metric"]["id"], FEASIBLE_RATE, *self.protocol["counts"]]

    def validate_target(self, target):
        if target.get("adapter") != self.name:
            raise PlanHarnessError("target does not select the %s evaluator" % self.LABEL)
        if target.get("candidate_kind") != self.KIND:
            raise PlanHarnessError("candidate kind is " + self.KIND)
        if target.get("split") not in self.protocol["splits"]:
            raise PlanHarnessError("evaluation requires one frozen Host split")
        names = [m.get("id") if isinstance(m, dict) else None for m in target.get("metrics", ())]
        if names != self.metric_names():
            raise PlanHarnessError(self.LABEL + " reports the configured score, feasible_rate, then its counts")
        feedback = target.get("feedback", "aggregate")
        if feedback not in FEEDBACK_MODES:
            raise PlanHarnessError(self.LABEL + " supports " + ", ".join(FEEDBACK_MODES) + " feedback")
        if feedback == PER_TASK and len(self.protocol["splits"].get(target.get("split")) or ()) < 2:
            raise PlanHarnessError("per-task feedback needs a split with more than one instance")
        if target.get("evaluator_runtime", {}).get("fingerprint") != self.fingerprint:
            raise PlanHarnessError("evaluator fingerprint differs from frozen protocol")

    def prepare(self, target, *, run_dir):
        self.validate_target(target)
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def _validate_candidate(self, candidate, target):
        """What a candidate of this adapter's kind must be; a sibling overrides it.

        A harness is judged by its own contents alone. ``target`` is here for
        the sibling whose candidate is weights: that one must also read the
        target's ``execution_context`` to see where the candidate came from.
        """
        from multivac_rsi.self_iteration import validate_harness
        validate_harness(candidate)

    def _candidate_digest(self, candidate):
        """The one digest of a candidate: the broker's own payload digest."""
        return harness_digest(candidate)

    def score(self, candidate, target, *, run_dir):
        self.prepare(target, run_dir=run_dir)
        try:
            self._validate_candidate(candidate, target)
        except ValueError as error:
            raise EvaluationExecutionError(str(error), kind="candidate") from error
        digest = self._candidate_digest(candidate)
        expected = target.get("execution_context", {}).get("candidate_sha256")
        if expected and expected != digest:
            raise PlanHarnessError(self.DIFFERS)
        try:
            raw = dict(self.scorer(Path(candidate), split=target["split"], run_dir=run_dir))
        except DriverAdmissionRefused as error:
            raise EvaluationExecutionError(str(error), kind="infrastructure", retryable=False,
                                           code=error.code) from error
        except BackendError as error:
            raise EvaluationExecutionError(str(error), kind="infrastructure", retryable=True) from error
        metrics = raw.get("metrics")
        names = self.metric_names()
        if (raw.get("status") != "passed" or raw.get("split") != target["split"]
                or raw.get("instances") != sorted(self.protocol["splits"][target["split"]])
                or not isinstance(metrics, Mapping) or not set(names) <= set(metrics)
                or any(isinstance(metrics[k], bool) or not isinstance(metrics[k], (int, float))
                       or not math.isfinite(metrics[k]) for k in names)):
            raise PlanHarnessError(self.LABEL + " result is incomplete or mismatches the split")
        if self._candidate_digest(candidate) != digest:
            raise PlanHarnessError(self.CHANGED)
        metadata = {"split": target["split"], "instances": len(raw["instances"]),
                    "output_artifact_sha256": raw["output_artifact_sha256"], "score": self.protocol["metric"]["score"],
                    "sessions_ok": raw["sessions_ok"], "plans_extracted": raw["plans_extracted"]}
        if isinstance(raw.get("session_tokens"), Mapping):
            # Per-session token totals read from the retained traces (Host-side
            # receipt only; project_feedback shows the Agent metrics alone).
            metadata["session_tokens"] = thaw_json(raw["session_tokens"])
        if isinstance(raw.get("session_seconds"), Mapping):
            # Each session's own wall-clock time (``session_seconds``); Host-side receipt only.
            metadata["session_seconds"] = {str(name): float(value)
                                           for name, value in sorted(raw["session_seconds"].items())}
        deadline = raw.get("session_deadline_s")
        if isinstance(deadline, (int, float)) and not isinstance(deadline, bool):
            # The deadline these sessions ran under (``session_deadline``); Host-side receipt only.
            metadata["session_deadline_s"] = float(deadline)
        if target.get("feedback") == PER_TASK:
            rows = raw.get("per_task")
            if not isinstance(rows, Mapping) or sorted(rows) != sorted(raw["instances"]):
                raise PlanHarnessError("per-task feedback needs one row per instance of the scored split")
            metadata[PER_TASK] = {name: dict(rows[name]) for name in sorted(rows)}
        outcome_record(raw, metadata)
        receipt = EvaluationReceipt(self.name, self.fingerprint, digest, {name: float(metrics[name]) for name in names},
                                    str(run_dir / "receipt.json"), metadata)
        (run_dir / "receipt.json").write_text(json.dumps(asdict(receipt), indent=2) + "\n", encoding="utf-8")
        self._receipt = receipt
        return receipt

    def receipt(self):
        return self._receipt

    def project_feedback(self, receipt, *, policy):
        mode = policy.get("feedback", "aggregate")
        names = set(policy.get("metrics", ())) if mode in ("aggregate", PER_TASK) else set()
        if self.protocol.get("feedback_detail") == "validity":
            names &= {FEASIBLE_RATE}
        out = {"metrics": {key: value for key, value in receipt.metrics.items() if key in names}}
        if mode == PER_TASK:
            rows = receipt.metadata.get(PER_TASK) if isinstance(receipt.metadata, Mapping) else None
            if rows is not None:
                out[PER_TASK] = {str(name): dict(row) for name, row in rows.items()}
        return out


def plan_harness_capabilities():
    """What the registered backend accepts: a harness candidate measured through ``llm`` sessions."""
    return EvaluationCapabilities(name=NAME, modalities=frozenset({MODALITY}),
                                  candidate_kinds=frozenset({CANDIDATE_KIND}),
                                  feedback_modes=frozenset(FEEDBACK_MODES))


def register_plan_harness_evaluation(registry, *, scorer, protocol, max_parallel=1):
    """Register ``checked-plan-harness``; ``max_parallel`` evaluations run at once (``max_parallel_evaluations``)."""
    if type(max_parallel) is not int or max_parallel <= 0:
        raise ValueError("max_parallel must be a positive integer")
    fingerprint = plan_harness_fingerprint(protocol)

    def adapter(target):
        instance = PlanHarnessAdapter(scorer, protocol, fingerprint)
        instance.validate_target(target)
        return instance

    def backend(target):
        adapter(target)
        return ThreadedEvaluationBackend(adapter, plan_harness_capabilities(), max_workers=max_parallel)
    registry.register("evaluation", NAME, adapter)
    registry.register("evaluation_backend", NAME, backend)
    return fingerprint


__all__ = ["CANDIDATE_KIND", "MODALITY", "NAME", "harness_digest", "PLAN_PROGRAM", "PlanHarnessAdapter", "PlanHarnessScorer", "count_metrics",
           "extract_plan", "instance_prompt", "plan_harness_capabilities", "plan_harness_fingerprint", "register_plan_harness_evaluation",
           "session_outcome", "session_outcomes", "session_seconds", "session_deadline"]
