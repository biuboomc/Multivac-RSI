"""Launch a configured autonomous Agent in a separate process.

This reference transport shares a filesystem with Host and is dev-open only.
It launches runner.main once; research turns and tools belong to the Harness.
Remote/container transports use the same runner through agent_cpu.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from multivac_rsi.agent_driver import AgentDriverSpec, driver_env
from multivac_rsi.config_snapshot import freeze_json, thaw_json
from multivac_rsi.runner.trace_evidence import AgentEvidenceSpec
from multivac_rsi.runner.session_liveness import SCHEMA as HEARTBEAT_SCHEMA
from multivac_rsi import event_outcome, legacy_identifiers

DRIVER_CREDENTIAL_ENV = "RSI_AGENT_DRIVER_API_KEY"

#: The platform's own inactivity bound for an Agent session whose run config
#: names none. Neutral -- an hour of a session doing nothing visible, under a
#: heartbeat every minute -- and only a default: ``agent.inactivity_timeout_s``
#: replaces it. It is not a site's lease-lifetime rule (that is the site
#: profile's ``placeholder_max_s``, applied to the unit and not to a session).
#: v02acc-g2-pi-epfl6-20261112a is the run without one: a 23-day wall, no
#: bound, and ten silent hours on a held lease before a person noticed.
DEFAULT_INACTIVITY_TIMEOUT_S = 3600


def agent_evidence_spec(raw: Mapping[str, object], *, harness: str) -> AgentEvidenceSpec:
    """The evidence policy of a configured run, defaulted from what the engine can do.

    A configuration that states ``native_trace`` gets exactly what it states.
    One that says nothing gets ``required`` from an engine that declares
    ``native_trace_export`` and ``optional`` from one that does not.

    The default follows the declaration rather than a blanket value for two
    reasons that pull opposite ways. A platform whose product is evidence must
    not finish a run quietly without the Agent's own trajectory when the
    engine could have exported one -- under ``optional`` that was not even
    reported until ``native_trace_retained`` and ``result.json`` started
    saying so. But ``required`` on an engine that declares no export is
    refused before the research session starts (:mod:`multivac_rsi.runner.main`),
    so a blanket ``required`` default would refuse to run such an engine at
    all. All five shipped engines declare the export, so every one of them
    gets ``required`` here; the weaker value is kept for an engine, in or out
    of tree, that genuinely cannot export a trajectory.

    This is the default a configured run reads. :class:`AgentEvidenceSpec`
    keeps ``optional`` as its own field default, which is what a spec built in
    code with no engine in hand gets.
    """
    from multivac_rsi.harness_engine import exports_native_trace
    if not isinstance(raw, Mapping):
        raise ValueError("invalid Agent evidence configuration")
    if "native_trace" in raw:
        return AgentEvidenceSpec.from_mapping(raw)
    return AgentEvidenceSpec.from_mapping(
        {**dict(raw), "native_trace": "required" if exports_native_trace(harness) else "optional"})


@dataclass(frozen=True)
class AgentProcessSpec:
    harness: str
    driver: AgentDriverSpec
    python: str = sys.executable
    timeout_s: int = 7200
    session_id: str = "agent"
    env: Mapping[str, str] = field(default_factory=dict)
    evidence: AgentEvidenceSpec = field(default_factory=AgentEvidenceSpec)
    driver_transport: Mapping = field(default_factory=dict)
    # Seconds before timeout_s at which the runner stops between turns;
    # None uses min(900, timeout_s // 10).
    session_grace_s: int | None = None
    #: Seconds the session's own command may produce no output before the
    #: transport stops waiting for it. None leaves only ``timeout_s``, which is
    #: what every run did before this existed. It belongs to the session and
    #: not to the lease: a training step on the same unit may legitimately be
    #: silent for an hour, and a session cannot, because since
    #: ``runner/session_liveness`` it writes a heartbeat line at every point
    #: where it is waiting rather than working. So silence here means stuck,
    #: and `ac001-val-ai4ai-double-20261107a` is the run that showed what the
    #: absence costs: 7h26m holding a lease after its channel went quiet.
    #: None now means the platform default (:data:`DEFAULT_INACTIVITY_TIMEOUT_S`);
    #: see :attr:`session_inactivity_s`.
    inactivity_timeout_s: int | None = None

    def __post_init__(self) -> None:
        if not self.harness.strip() or self.harness == "stub":
            raise ValueError("autonomous runs require an actual Agent harness")
        if self.timeout_s < 1:
            raise ValueError("Agent process timeout_s must be positive")
        if self.session_grace_s is not None and (type(self.session_grace_s) is not int
                                                 or not 0 < self.session_grace_s):
            # Added to timeout_s for the lease, not taken from it, so it need not be below it.
            raise ValueError("Agent session_grace_s must be a positive integer")
        if self.inactivity_timeout_s is not None and (type(self.inactivity_timeout_s) is not int
                                                      or not 0 < self.inactivity_timeout_s < self.timeout_s):
            raise ValueError(
                "Agent inactivity_timeout_s must be a positive integer below timeout_s; it is a "
                "progress deadline inside the wall, not a second wall")
        object.__setattr__(self, "env", freeze_json(self.env))
        from multivac_rsi.driver_transport import validate_transport
        object.__setattr__(self,'driver_transport',freeze_json(validate_transport(self.driver_transport)))
        if not isinstance(self.evidence, AgentEvidenceSpec):
            raise ValueError("Agent evidence must be an AgentEvidenceSpec")
        from multivac_rsi.harness_engine import fixed_api_protocol
        fixed = fixed_api_protocol(self.harness)
        if fixed is not None and self.driver.api_protocol != fixed:
            raise ValueError(
                f"the {self.harness} engine speaks only api_protocol {fixed!r}, so a driver "
                f"declaring {self.driver.api_protocol!r} cannot reach a model: the driver proxy "
                f"opens the one operation the declared protocol names and every turn would get "
                f"404 unsupported_operation")

    @property
    def session_inactivity_s(self) -> int | None:
        """The inactivity bound this session runs under.

        The configured one, else the platform default. None only when the wall
        itself is no longer than the default, because the wall then ends a
        silent session first and a second, longer bound would never fire.
        """
        if self.inactivity_timeout_s is not None:
            return self.inactivity_timeout_s
        return DEFAULT_INACTIVITY_TIMEOUT_S if DEFAULT_INACTIVITY_TIMEOUT_S < self.timeout_s else None

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> "AgentProcessSpec":
        driver = raw.get("driver")
        if not isinstance(driver, Mapping):
            raise ValueError("agent.driver configuration is required")
        return cls(harness=str(raw.get("harness") or ""),
                   driver=AgentDriverSpec(**dict(driver)),
                   python=str(raw.get("python") or sys.executable),
                   timeout_s=int(raw.get("timeout_s", 7200)),
                   session_id=str(raw.get("session_id") or "agent"),
                   env=dict(raw.get("env") or {}),
                   evidence=agent_evidence_spec(raw.get("evidence", {}),
                                                harness=str(raw.get("harness") or "")),
                   driver_transport=raw.get('driver_transport',{}),
                   session_grace_s=raw.get('session_grace_s'),
                   inactivity_timeout_s=raw.get('inactivity_timeout_s'))


def configured_agent_env(spec: AgentProcessSpec, *, credential_override: str | None = None) -> dict[str, str]:
    """Only explicit Agent settings and the selected driver credential.

    Suitable for a remote worker; never copy the Host's ambient environment.
    """
    env = thaw_json(spec.env)
    runtime_driver = spec.driver.to_dict()
    if spec.driver.api_key_env:
        key = credential_override if credential_override is not None else os.environ.get(spec.driver.api_key_env)
        if not key:
            raise ValueError("configured Agent credential environment variable is missing")
        env[DRIVER_CREDENTIAL_ENV] = key
        env["OPENAI_API_KEY"] = key
        runtime_driver["api_key_env"] = DRIVER_CREDENTIAL_ENV
    env.update(driver_env(spec.driver))
    env["RSI_AGENT_TIMEOUT_S"] = str(spec.driver.timeout_s)
    env["RSI_AGENT_API_KEY_ENV"] = runtime_driver["api_key_env"]
    env["RSI_TURN_TIMEOUT_S"] = str(spec.timeout_s)
    # The runner ends a silent turn itself, a little before the transport would
    # give up on the whole session, so the session still reports.
    from multivac_rsi.runner.turn_watch import ENV as TURN_INACTIVITY_ENV, turn_bound_for
    env.pop(TURN_INACTIVITY_ENV, None)
    if spec.session_inactivity_s:
        env[TURN_INACTIVITY_ENV] = str(turn_bound_for(spec.session_inactivity_s))
    env["RSI_CODEX_COMPUTE_HINT"] = "0"
    env["RSI_AGENT_RUNTIME_CONFIG"] = json.dumps({"agent_driver": runtime_driver, "loop_ownership": "agent_owned"})
    env.update(spec.evidence.worker_env())
    return env


def check_session_waits(spec: AgentProcessSpec) -> int | None:
    """Refuse a session whose silence nothing would end before its wall.

    Returns the inactivity bound the session will run under. A bound that
    fires only after the runner's own session deadline (the wall less its
    grace) is no bound: the session would sit silent for as long as the wall
    allows, which is what an unbounded wait is.
    """
    from multivac_rsi.agent_cpu import default_session_grace_s
    quiet = spec.session_inactivity_s
    grace = spec.session_grace_s if spec.session_grace_s is not None else default_session_grace_s(spec.timeout_s)
    if quiet is not None and quiet >= spec.timeout_s - grace:
        raise ValueError(
            f"agent.inactivity_timeout_s {quiet} s is effectively unbounded: it cannot fire before "
            f"the session's own deadline ({spec.timeout_s} s wall less {grace} s grace), so a silent "
            f"session would hold its lease for the whole wall; set a bound well below it, or leave it "
            f"unset for the platform default of {DEFAULT_INACTIVITY_TIMEOUT_S} s")
    return quiet


#: Seconds the runner takes, after its last turn has ended, to read its
#: progress once more, export the trace and write the report. Each read past
#: the deadline is one attempt of at most ``gate_wait.AFTER_SESSION_WAIT_S``
#: (30 s); the rest is file work. Counted generously: it is checked against
#: the session's grace, whose floor is 900 s.
RUNNER_REPORT_GRACE_S = 300


def check_session_deadline_fits(spec: AgentProcessSpec, *, wall_s=None, final_reserve_s=None,
                                agent_env=None) -> None:
    """Refuse a launch whose session deadline leaves too little after it (Q8 C).

    Two inequalities, one per lease, each with its own refusal:

    * the session lease: the deadline, then the turn's grace (its processes are
      stopped ``RSI_TURN_DEADLINE_STOP_S`` after it and killed
      ``KILL_WAIT_S`` later), then the runner's report, all before the
      session's exec limit (the session's limit plus its grace);
    * the run: the deadline, then the final reserve, within the run wall. The
      session's deadline is the earlier of its own limit and the run's budget
      deadline, which is the wall less the reserve as applied -- at most half
      the wall (``bind_agent_runtime_authority``) -- so this refuses a reserve
      the run would not keep.
    """
    from multivac_rsi.agent_cpu import default_session_grace_s
    from multivac_rsi.runner.turn_deadline import KILL_WAIT_S, STOP_ENV, stop_after_s
    timeout = int(spec.timeout_s)
    grace = spec.session_grace_s if spec.session_grace_s is not None else default_session_grace_s(timeout)
    stop_s = stop_after_s({STOP_ENV: (agent_env or {}).get(STOP_ENV)} if (agent_env or {}).get(STOP_ENV) is not None else {})
    after = timeout + stop_s + KILL_WAIT_S + RUNNER_REPORT_GRACE_S
    limit = timeout + grace
    if after > limit:
        raise ValueError(
            f"session deadline + turn grace + report grace exceeds the session lease's exec limit "
            f"({int(after)} s > {int(limit)} s): the session deadline is at {timeout} s, a running turn is "
            f"stopped {stop_s:g} + {KILL_WAIT_S:g} s after it, the runner reports in {RUNNER_REPORT_GRACE_S} s, "
            f"and the exec limit is the session's {timeout} s plus its {grace} s grace; raise "
            f"agent.session_grace_s or lower {STOP_ENV}")
    if isinstance(wall_s, (int, float)) and not isinstance(wall_s, bool) and wall_s > 0:
        reserve = float(final_reserve_s) if isinstance(final_reserve_s, (int, float)) and not isinstance(final_reserve_s, bool) else 0.0
        applied = min(reserve, float(wall_s) / 2.0)
        deadline = min(float(timeout), float(wall_s) - applied)
        if deadline + reserve > wall_s:
            raise ValueError(
                f"session deadline + final reserve exceeds the run wall ({int(deadline + reserve)} s > {int(wall_s)} s): "
                f"the session ends by {int(deadline)} s (its {timeout} s limit, or the wall less the reserve as "
                f"applied, at most half the wall), and final_reserve_s is {reserve:g} s; lower "
                f"task_setup.options.overrides.final_reserve_s to at most half of wall_s")


def _longest_limit_that_fits(cap: int, session_grace_s) -> int:
    """The largest ``agent.timeout_s`` whose lease, plus the margin, fits ``cap``."""
    from multivac_rsi.agent_cpu import default_session_grace_s
    from multivac_rsi.compute.placeholder import LIFETIME_MARGIN_S

    def needed(limit: int) -> int:
        grace = session_grace_s if session_grace_s is not None else default_session_grace_s(limit)
        return limit + grace + LIFETIME_MARGIN_S

    low, high = 0, max(0, int(cap))
    while low < high:  # needed() is increasing in the limit
        middle = (low + high + 1) // 2
        if needed(middle) <= cap:
            low = middle
        else:
            high = middle - 1
    return low


def check_unit_outlives_session(
    spec: AgentProcessSpec, compute_options, *, backend: str | None = None
) -> None:
    """Refuse a session lease its unit's placeholder cannot carry (E.3).

    A unit's main process is ``sleep min(lifetime + LIFETIME_MARGIN_S,
    placeholder_max_s)`` (``multivac_rsi.compute.placeholder``), and a session
    lease lives for the session's limit plus its grace. When the cap is below
    that, the unit ends under a running session: formal b's three Agent pods
    all ended 24 h into a 44-day session. ``compute_options`` are the bound
    options -- the run config's own value, or the site's that the launch
    filled in -- so the check never reads a site value itself, and no cap
    means the lease's lifetime alone bounds the sleep.
    """
    from multivac_rsi.agent_cpu import default_session_grace_s
    from multivac_rsi.compute.placeholder import LIFETIME_MARGIN_S

    cap = None
    opts = compute_options or {}
    if isinstance(backend, str) and backend:
        from multivac_rsi.compute.deployment_hooks import deployment_hook_for

        hook = deployment_hook_for(backend)
        fn = getattr(hook, "unit_lifetime_cap_s", None) if hook is not None else None
        if callable(fn):
            cap = fn(opts)
        else:
            cap = opts.get("placeholder_max_s")
    else:
        cap = opts.get("placeholder_max_s")
    if cap is None:
        return
    cap = int(cap)
    timeout = int(spec.timeout_s)
    grace = spec.session_grace_s if spec.session_grace_s is not None else default_session_grace_s(timeout)
    needed = timeout + grace + LIFETIME_MARGIN_S
    if needed <= cap:
        return
    shorter = _longest_limit_that_fits(cap, spec.session_grace_s)
    raise ValueError(
        f"session lease lifetime exceeds the unit's placeholder cap ({needed} s > {cap} s): the session "
        f"lease lives {timeout} s plus its {grace} s grace, and the unit's placeholder sleeps that plus "
        f"{LIFETIME_MARGIN_S} s, at most placeholder_max_s, so the unit would end under a running session. "
        f"Either set compute.options.placeholder_max_s to at least {needed} s for this run (each layer's own "
        f"compute section; evaluator_compute keeps its own), or shorten agent.timeout_s to at most {shorter} s")


def bind_agent_runtime_authority(host, environment):
    """Inject frozen run ownership/stop; workspace inventory cannot change them."""
    authority = host.authority.to_dict() if getattr(host, "authority", None) is not None else {}
    intent = authority.get("run_intent")
    if not isinstance(intent, Mapping):
        return
    if intent.get("ownership") != "agent_owned":
        raise ValueError("configured Agent runtime requires agent_owned authority")
    runtime = json.loads(environment["RSI_AGENT_RUNTIME_CONFIG"])
    runtime["loop_ownership"] = intent["ownership"]
    from multivac_rsi.iteration_stop import budget_mapping
    # Either spelling: a run frozen before the budget got its own name has
    # ``stop`` here, and this is the one place the session's budget is bound.
    budget = budget_mapping(intent, label="frozen run authority iteration budget")
    if not budget:
        raise ValueError("configured Agent authority requires an iteration budget "
                         "(run_intent.iteration_stop)")
    runtime["iteration_stop"] = dict(budget)
    runtime['submission_fields']=list(intent.get('monitor',{}).get('required_submission_fields',[]))
    budget=getattr(host,'budget',None)
    if budget is None:
        raise ValueError('configured Agent authority requires persisted run timing')
    # The session's budget deadline leaves ``final_reserve_s`` of the run's wall
    # unspent (overrides.final_reserve_s, at most half the run's wall), so the
    # fixed final protocol after it is not refused for an exhausted budget.
    task=getattr(host,'task',None)
    reserve=float(((getattr(task,'extra',None) or {}).get('final_reserve_s')) or 0.0)
    if reserve>0:
        reserve=min(reserve,(float(budget.deadline_at_wall)-float(budget.started_at_wall))/2.0)
    runtime['run_deadline_at']=budget.deadline_at_wall-reserve
    runtime['iteration_deadline_at']=(budget.started_at_wall+float(runtime['iteration_stop']['wall_s'])
        if runtime['iteration_stop'].get('mode') in ('wall_time','score')
        and runtime['iteration_stop'].get('wall_s') else None)
    environment["RSI_AGENT_RUNTIME_CONFIG"] = json.dumps(runtime)


def session_report(stdout: str, returncode: int, *, session_id: str, timed_out: bool = False) -> dict[str, object]:
    """What the session said, or -- when it said nothing -- why there is nothing.

    A session that never spoke and a session that spoke until its transport
    ended are different failures, and before this they were the same word.
    Measured on ``ac001-val-ai4ai-double-20261107d``: the layer session wrote
    **665** heartbeats over 8.87 hours, its last at ``23:02:41Z``, and at
    ``23:03:29Z`` the remote closed the connection -- ``returncode 255``, with
    a 52-byte stderr whose whole content was one sentence saying the remote
    host had closed the connection. The run then recorded
    ``missing_session_report``, which reads as
    "the session produced no report" when in fact it had been reporting every
    45 seconds right up to the end.

    So the absence of a report is split by the only evidence that is actually
    here: whether the session was alive. A heartbeat carries neither ``ok`` nor
    ``stop`` (:mod:`multivac_rsi.runner.session_liveness` keeps it that way on
    purpose, so it can never be mistaken for the answer), but it does prove the
    session was running and writing to the same channel the report travels on.
    With heartbeats and no report the stop is ``transport_lost`` and carries
    the last one's clock and turn count; with neither it stays
    ``missing_session_report``.

    What this deliberately does **not** do is guess from ``returncode`` or from
    the remote's message text. 255 is also an ordinary program exit code, and
    the sentence a gateway prints when it closes a connection is that
    deployment's wording, not a contract.

    Why the distinction is not cosmetic: the drop in that run was **not** an
    idle-data timeout. ``ssh_channel`` already sends ``ServerAliveInterval=30``
    and :func:`~multivac_rsi.runner.session_liveness.heartbeat_writer` flushes every
    line, so channel data was flowing the whole time. Of three parent sessions
    in that batch, the one that ran 6.57 hours ended cleanly and the one that
    ran 8.87 hours was cut, so the cause is still open -- and a stop word that
    says "the transport ended" rather than "there was no report" is what makes
    it investigable instead of looking like the Agent's own failure.
    """
    report = None
    heartbeat = None
    for line in stdout.splitlines():
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if not isinstance(value, dict):
            continue
        if legacy_identifiers.current(value.get("schema_version")) == HEARTBEAT_SCHEMA:
            heartbeat = value
            continue
        if "stop" in value and "ok" in value:
            if value.get("stop") == "evidence_capture_error" and report is not None:
                value = {**value, "agent_report": report.get("agent_report", report),
                         "agent_stop": value.get("agent_stop") or report.get("stop")}
            report = value
    if timed_out:
        report = {"ok": False, "stop": "process_timeout"}
    if report is None:
        report = _report_absent(heartbeat)
    return {**report, "ok": report.get("ok") is True and returncode == 0 and not timed_out,
            "returncode": returncode, "session_id": session_id}


def _report_absent(heartbeat: Mapping | None) -> dict[str, object]:
    """The stop for a session that produced no report, named by what is known."""
    if heartbeat is None:
        return {"ok": False, "stop": "missing_session_report"}
    return {"ok": False, "stop": "transport_lost",
            "last_heartbeat_at": heartbeat.get("at"),
            "last_heartbeat_turns": heartbeat.get("turns")}


def _evidence_failure(report: Mapping, stop: str) -> dict[str, object]:
    """``report`` failed by an evidence stop, keeping the session's own stop.

    epfl6-layered-20261102b read agent_session_end stop_reason
    "evidence_capture_error" at every level, and the real cause -- a layer
    whose image had no claude, so "driver_unavailable" -- was only in the
    agent process stdout, four files away. An evidence failure is a second
    fact about the session, not a replacement for the first: the session's
    report stays in "agent_report" and its stop in "agent_stop". A stop an
    earlier wrap (agent_cpu's stdout marker) already displaced is kept.
    """
    return {**report, "ok": False, "stop": stop,
            "agent_report": report.get("agent_report", dict(report)),
            "agent_stop": report.get("agent_stop") or report.get("stop")}


#: Stops that only say a required native evidence capture failed.
EVIDENCE_STOPS = ("evidence_capture_error", "checkpoint_capture_error")

#: Stops a runner reports when it ended before its harness session started
#: (multivac_rsi.runner.main._startup_exit).
STARTUP_STOPS = ("configuration_error", "harness_start_error", "evidence_capability_error",
                 "checkpoint_capability_error", "evidence_configuration_error", "gate_transport_error")


def _session_cause(report: Mapping) -> dict[str, object]:
    """The session's own report under any evidence stops wrapped around it."""
    cause = dict(report)
    while cause.get("stop") in EVIDENCE_STOPS and isinstance(cause.get("agent_report"), Mapping):
        cause = dict(cause["agent_report"])
    return cause


def _no_native_session(report: Mapping, receipt: Mapping | None) -> bool:
    """Whether this evidence failure is only that no native session ever existed.

    Either the worker said so in its receipt, or it wrote no receipt at all and
    the session's own report shows the runner never got to start one (an old
    runner that exited early, or a process that never reported).
    """
    receipt = receipt or {}
    if receipt.get("native_session") is False:
        return True
    return (receipt.get("worker_receipt") == "missing"
            and _session_cause(report).get("stop") in (*STARTUP_STOPS, "missing_session_report"))


def _evidence_absent(report: Mapping, stop: str, receipt: Mapping | None) -> dict[str, object]:
    """``report`` failed because required evidence of a session that never existed is missing.

    Nine runs (layered2-loop-epfl6-20261109b among them: a layer whose lower
    run failed before the layer's first turn, stop "lower_finished") and four
    whose runner failed at startup ("unknown harness 'claude-code'", "harness
    not open source") were recorded as "checkpoint_capture_error" /
    "evidence_capture_error", sending each investigation to evidence retention.
    With no native session there was nothing to capture: the stop stays the
    session's own, the run is still not ok (the evidence policy was not met),
    and the evidence failure is listed in "evidence_failures".
    """
    cause = _session_cause(report)
    failures = [*report.get("evidence_failures", ()), {
        "stop": stop, "reason": "no_native_session",
        **{key: (receipt or {})[key] for key in ("startup_stop", "worker_receipt", "error", "worker_error")
           if key in (receipt or {})}}]
    return {**cause, "ok": False, "returncode": report.get("returncode", cause.get("returncode")),
            "session_id": report.get("session_id", cause.get("session_id")),
            "evidence_failures": failures}


def _journal_live_stream(journal, native_trace: Path, spec: AgentProcessSpec, report: dict) -> None:
    """What the session's live view (multivac_rsi.live_pull) came to, once its final archive is in.

    Nothing for a session that had none (an older worker writes no chunks). A view that stopped says why
    (``activity_stream_stopped``); a view that does not agree with the archive says by how much
    (``activity_stream_mismatch``) -- the sign that something changed the stream. Neither changes the
    session's ``ok`` or ``stop``: the live view is not evidence.
    """
    from multivac_rsi.live_pull import live_record
    live = live_record(native_trace)
    if live is None:
        return
    # A manifest from before pulls were timed has no pull_s_* keys: they read None (not measured), never 0.
    host = {key: live.get(key) for key in ("chunks", "bytes", "stopped", "pulls", "pull_s_median", "pull_s_p90",
                                           "pull_s_max")}
    if live.get("stopped"):
        journal.append("activity_stream_stopped", session_id=spec.session_id, engine=spec.harness,
                       reason=live["stopped"], chunks=live.get("chunks"))
    try:
        from multivac_rsi.activity import compare_live
        compared = compare_live(native_trace)
    except Exception as error:  # noqa: BLE001 - a comparison that cannot be made is reported, never raised
        compared = {"error_type": type(error).__name__}
    if compared is not None:
        host["compared"] = compared
        if compared.get("mismatched"):
            journal.append("activity_stream_mismatch", session_id=spec.session_id, engine=spec.harness,
                           rows_compared=compared["rows_compared"], mismatched=compared["mismatched"])
    report["live_stream_host"] = host


def finish_session(journal, evidence: Path, spec: AgentProcessSpec, report: Mapping, *,
                   trace: Mapping | None = None, snapshot: Mapping | None = None,
                   checkpoint: Mapping | None = None) -> dict[str, object]:
    """The one end of an Agent session, for every transport.

    The transport retrieves the evidence its own way and passes the receipts:
    ``trace`` and ``checkpoint`` are the retention receipts (``None`` reads as
    not retained), ``snapshot`` an accepted mid-session native-trace snapshot.
    Here the configured ``required`` policies are applied, the evidence rows
    and ``agent_session_end`` are journalled and ``report.json`` is written.
    """
    report = dict(report)
    trace_failed = False
    if spec.evidence.native_trace != "disabled":
        # ``mode`` is the policy this session ran under. It is on the receipt
        # the Host writes (trace_retention) but not on the one synthesized
        # here, and a record of a missing trace that does not say whether the
        # run was allowed to continue cannot be read: under "optional" the run
        # completes either way.
        native = {"mode": spec.evidence.native_trace,
                  **dict(trace or {"ok": False, "retained": False,
                                   "reason": event_outcome.NEVER_PRODUCED[0]})}
        # What the periodic snapshot has been doing. The session counts it
        # (``runner.trace_evidence.snapshot_writer``) because ``at_rest``
        # discards the writer's answer; without this a snapshot failing every
        # interval for hours looks exactly like one never asked to run.
        snapshots = report.get("trace_snapshots")
        if isinstance(snapshots, Mapping):
            native["snapshots"] = {key: snapshots.get(key) for key in
                                   ("requested", "written", "failed", "last_error_type",
                                    "last_error_turn") if snapshots.get(key) is not None}
        # A snapshot pulled while the session ran is a complete, validated
        # archive of a *prefix* of the session, so a transport that dies at the
        # end costs the tail rather than the whole; agent_cpu already declines
        # to fail the session over that and this has to agree.
        trace_retained = native.get("retained") is True or snapshot is not None
        if spec.evidence.native_trace == "required" and not trace_retained:
            if _no_native_session(report, native):
                report = _evidence_absent(report, "evidence_capture_error", native)
            else:
                report, trace_failed = _evidence_failure(report, "evidence_capture_error"), True
        # A run saved by a snapshot has to say so where a person will read it.
        # ok alone cannot carry the distinction: the trace is a prefix of the
        # session, not the session's own export, and no console shows evidence
        # completeness (runs.py and run_facts.py have no such field).
        report["native_evidence"] = native if snapshot is None else {**native, "snapshot": dict(snapshot)}
        journal.append("native_trace_retained", session_id=spec.session_id, engine=spec.harness,
            ok=trace_retained, mode=spec.evidence.native_trace,
            archive_sha256=native.get("archive_sha256"),
            native_records=native.get("native_records"), artifact_id=native.get("artifact_id"),
            from_snapshot=snapshot is not None,
            snapshot_is_prefix_of_session=bool(snapshot and snapshot.get("is_prefix_of_session")),
            snapshot_archive_sha256=(snapshot or {}).get("archive_sha256"),
            snapshot_pulled_at=(snapshot or {}).get("pulled_at"),
            # The periodic snapshot's own record, whatever the end-of-session
            # export did: a run whose snapshots were all failing says so even
            # when the final export succeeded and nothing looked wrong.
            snapshots_written=(native.get("snapshots") or {}).get("written"),
            snapshots_failed=(native.get("snapshots") or {}).get("failed"),
            snapshot_last_error_type=(native.get("snapshots") or {}).get("last_error_type"),
            # Why the Agent's own trajectory is not here, as the type and the
            # fixed reason -- never the message, which can name a path. Under
            # "optional" this row is the only place in the trajectory an
            # operator learns of it at all, because the run does not fail.
            **({"error_type": native.get("error_type"), "reason": native.get("reason")}
               if not trace_retained else {}))
        _journal_live_stream(journal, evidence / "native_trace", spec, report)
    if spec.evidence.native_checkpoint != "disabled":
        from multivac_rsi.harness_engine import CHECKPOINT_NOT_APPLICABLE
        retained = {"mode": spec.evidence.native_checkpoint,
                    **dict(checkpoint or {"ok": False, "retained": False,
                                          "reason": event_outcome.NEVER_PRODUCED[1]})}
        not_applicable = retained.get("status") == CHECKPOINT_NOT_APPLICABLE
        if spec.evidence.native_checkpoint == "required" and retained.get("retained") is not True:
            if _no_native_session(report, retained) and not trace_failed:
                report = _evidence_absent(report, "checkpoint_capture_error", retained)
            else:
                report = _evidence_failure(report, "checkpoint_capture_error")
        # The same shape as the trace record, one surface over: the allowlist
        # kept ("ok","retained","status","archive_sha256","session_sha256",
        # "minimum_seq") and dropped error_type, reason and mode, so a
        # retention that failed or was skipped reached the Host record as a
        # bare ``retained: false`` and the *why* stayed in the worker. ``mode``
        # is the policy the session ran under, which decides whether the run
        # was allowed to continue; ``status`` plainly says not_applicable for an
        # engine that exports no checkpoint, which is not a failure at all.
        report["native_checkpoint"] = {key: retained[key] for key in
            ("ok", "retained", "status", "mode", "archive_sha256", "session_sha256", "minimum_seq")
            if key in retained}
        if not retained.get("retained") is True:
            report["native_checkpoint"].setdefault("status",
                CHECKPOINT_NOT_APPLICABLE if not_applicable else "capture_failed")
            for key in ("error_type", "reason"):
                if retained.get(key) is not None:
                    report["native_checkpoint"][key] = retained[key]
        if not_applicable:
            # The engine exports no native checkpoint: recorded as such, not as a failure.
            journal.append("native_checkpoint_retained", session_id=spec.session_id, engine=spec.harness,
                status=CHECKPOINT_NOT_APPLICABLE, mode=spec.evidence.native_checkpoint,
                reason=retained.get("reason"))
        else:
            journal.append("native_checkpoint_retained", session_id=spec.session_id, engine=spec.harness,
                ok=retained.get("retained") is True, mode=spec.evidence.native_checkpoint,
                archive_sha256=retained.get("archive_sha256"),
                minimum_seq=retained.get("minimum_seq"),
                **({"error_type": retained.get("error_type"), "reason": retained.get("reason")}
                   if retained.get("retained") is not True else {}))
    # The cause an evidence failure displaced is in "agent_stop"; carry it onto
    # the row too, so a reader of the trajectory alone sees it without report.json.
    displaced = report.get("agent_stop")
    absent = [item["stop"] for item in report.get("evidence_failures", ())]
    # DSH's events file rewritten at a turn's end (runner.dsh_live_events): written whenever the session
    # reports it, zeros included, so that one rewrite in a long run is seen where the session ends.
    rewrites = report.get("harness_events_rewrites")
    journal.append("agent_session_end", session_id=spec.session_id, ok=report["ok"],
        stop_reason=report["stop"], **({"agent_stop": displaced} if displaced else {}),
        **({"evidence_failures": absent} if absent else {}),
        **({"harness_events_rewrites": dict(rewrites)} if isinstance(rewrites, Mapping) else {}))
    (evidence / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def run_agent_process(host: object, spec: AgentProcessSpec) -> dict[str, object]:
    from multivac_rsi.driver_transport import configured_driver_transport
    with configured_driver_transport(host,spec) as binding:
        return _run_agent_process(host,binding.spec,credential_override=binding.credential,
            upstream_key_env=binding.upstream_key_env)


def _run_agent_process(host: object, spec: AgentProcessSpec, *, credential_override=None,upstream_key_env='') -> dict[str, object]:
    """Host launches one process; it does not supply follow-up research plans."""
    if host.task.isolation_label != "dev-open":
        raise ValueError("shared-filesystem Agent process supports dev-open tasks only")
    intent = host.authority.to_dict().get("run_intent") if host.authority else None
    if not isinstance(intent, Mapping) or intent.get("ownership") != "agent_owned":
        raise ValueError("Agent process requires configured agent_owned task ownership")
    if host._eval_broker is None:
        raise ValueError("configure evaluation before launching the Agent")
    env = os.environ.copy()
    # Remove ambient provider selections: explicit driver is the single source.
    for name in ("DSH_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY", "RSI_LLM_API_KEY", "RSI_AGENT_API_KEY"):
        env.pop(name, None)
    if spec.driver.api_key_env:
        env.pop(spec.driver.api_key_env, None)
    if upstream_key_env:env.pop(upstream_key_env,None)
    env.update(configured_agent_env(spec,credential_override=credential_override))
    bind_agent_runtime_authority(host, env)
    # Linux Unix sockets have a short pathname limit; shared-storage run roots
    # commonly exceed it. This local transport uses a short ephemeral address.
    if (env.get("RSI_PENDING_JOB_POLICY") or "").strip():
        host.bind_pending_job_policy(env["RSI_PENDING_JOB_POLICY"])
    if (env.get("RSI_MAX_INFLIGHT_JOBS") or "").strip():
        host.bind_max_inflight_jobs(env["RSI_MAX_INFLIGHT_JOBS"])
    gate = host.agent_gate_path or host.start_agent_gate(Path(tempfile.gettempdir()) / ("multivac-rsi-" + uuid.uuid4().hex + ".sock"), listen_tcp="")
    env["RSI_AGENT_GATE"] = str(gate)
    # No image here: the runner's refusals name a PATH to fix, not an image to rebuild.
    env["RSI_AGENT_PLACEMENT"] = "local_process"
    env["RSI_WORKDIR"] = str(host.workspace.resolve())
    argv = [spec.python, "-m", "multivac_rsi.runner.main", "--harness", spec.harness,
            "--workdir", env["RSI_WORKDIR"], "--session-id", spec.session_id]
    evidence = host.run_dir / "agent_process"
    evidence.mkdir(exist_ok=True)
    journal = host.trajectory_journal()
    journal.append("agent_session_start", session_id=spec.session_id, harness=spec.harness,
                   driver_model=spec.driver.model, initiator="platform", research_owner="agent")
    with (evidence / "stdout.log").open("w", encoding="utf-8") as stdout, (evidence / "stderr.log").open("w", encoding="utf-8") as stderr:
        try:
            proc = subprocess.run(argv, cwd=str(host.workspace), env=env, stdout=stdout, stderr=stderr,
                                  timeout=spec.timeout_s, check=False)
        except subprocess.TimeoutExpired:
            journal.append("agent_session_end", session_id=spec.session_id, ok=False, stop_reason="process_timeout")
            return {"ok": False, "stop": "process_timeout", "session_id": spec.session_id}
    report = session_report((evidence / "stdout.log").read_text(encoding="utf-8"), proc.returncode,
                            session_id=spec.session_id)
    from multivac_rsi.runner.trace_evidence import credential_values, TraceEvidenceError
    native = checkpoint = None
    if spec.evidence.native_trace != "disabled":
        from multivac_rsi.trace_retention import retain_local_native_trace
        try:
            native = retain_local_native_trace(host.workspace, destination=evidence / "native_trace",
                engine=spec.harness, session_id=spec.session_id, spec=spec.evidence, secrets=credential_values(env))
        except TraceEvidenceError:
            native = json.loads((evidence / "native_trace/retention_receipt.json").read_text())
    if spec.evidence.native_checkpoint != 'disabled':
        from multivac_rsi.trace_retention import retain_worker_native_checkpoint
        class LocalFiles:
            def get(self,lease,path):return Path(path)
        try:
            checkpoint=retain_worker_native_checkpoint(LocalFiles(),None,workdir=str(host.workspace),
                destination=evidence/'native_checkpoint',engine=spec.harness,session_id=spec.session_id,
                spec=spec.evidence,secrets=credential_values(env),resolver=lambda path:path)
        except TraceEvidenceError:
            checkpoint=json.loads((evidence/'native_checkpoint/retention_receipt.json').read_text())
    return finish_session(journal, evidence, spec, report, trace=native, checkpoint=checkpoint)
