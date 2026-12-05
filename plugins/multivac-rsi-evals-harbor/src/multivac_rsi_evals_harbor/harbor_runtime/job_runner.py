"""Run one Harbor job from a JSON protocol and write its scores.

Runs under the interpreter that has the pinned Harbor installed. The protocol
names the dataset directory, the agent (built-in ``name`` or ``import_path``,
``model_name``, ``kwargs`` and ``skills``), the environment section resolved
through ``multivac_rsi_evals_harbor.harbor_environments``, and the job shape. ``skills`` are
directories Harbor uploads into each task environment for the agent to
discover, which is how a candidate harness reaches an agent that has its own
skills mechanism. The agent's ``api_base``
is supplied separately so a per-run endpoint does not change the protocol.

The score is Harbor's first reported metric mean, as RSIBench-Data reads it;
trials that raised are listed by exception type for diagnostics.

An optional ``retry`` policy reruns a trial whose exception type it names.
Harbor removes a retried attempt's directory, so every attempt's outcome is
also appended to the attempts log and counted in the scores.

asyncio's default executor runs blocking calls for every trial, and resolves
the host name of every new connection. Its size is ``runtime_threads`` from the
protocol (default twice ``n_concurrent``), never derived from the machine's CPU
count.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Outcomes of the candidate itself: always scored, never retried.
SCORED_EXCEPTIONS = frozenset({"AgentTimeoutError", "VerifierTimeoutError", "RewardFileNotFoundError",
                               "RewardFileEmptyError", "VerifierOutputParseError", "ApiUsageLimitError"})


def runtime_executor(protocol):
    threads = protocol.get("runtime_threads", 2 * int(protocol["n_concurrent"]))
    if type(threads) is not int or threads <= 0:
        raise ValueError("runtime_threads must be a positive integer")
    return ThreadPoolExecutor(threads, thread_name_prefix="harbor-runtime")


def deliver_access_key(access_key, environ=None):
    """Put the proxy's access key where LiteLLM reads it: this process's environment.

    Not the configuration: see :func:`agent_kwargs`. One process's
    environment is readable by the same user and by root, which is what the
    controller's own credentials already are; what this avoids is the key
    reaching a file Harbor writes beside the scores and a trajectory that is
    copied, archived and quoted.
    """
    import os
    (environ if environ is not None else os.environ)["OPENAI_API_KEY"] = str(access_key)


#: What a graceful stop needs from the running job, set by :func:`run`. A stop
#: comes from a watchdog thread, which cannot reach into the event loop without
#: these.
_RUNNING = {}


#: How long the trials get to end on SIGTERM before they are killed.
MEMBER_GRACE_S = 10.0


def group_members(pgid=None, procfs="/proc"):
    """The pids in this process group other than this process.

    Read from procfs rather than signalled with ``killpg``, because this
    process is in the group it is ending: a group signal would be delivered
    here too, and the disposition dance that used to avoid that is what
    swallowed the kill. Signalling the members by pid never touches us, so the
    two stages can both run.
    """
    pgid = os.getpgrp() if pgid is None else pgid
    mine, members = os.getpid(), []
    for entry in sorted(Path(procfs).iterdir() if Path(procfs).is_dir() else []):
        if not entry.name.isdigit() or int(entry.name) == mine:
            continue
        try:
            # "pid (comm) state ppid pgrp ..." -- comm can hold spaces and
            # parentheses, so the fields are counted from the last ')'.
            fields = (entry / "stat").read_text(encoding="utf-8", errors="replace").rsplit(")", 1)[1].split()
            if int(fields[2]) == pgid:
                members.append(int(entry.name))
        except (OSError, IndexError, ValueError):
            continue
    return members


def end_this_process_group(grace_s=0.0, member_grace_s=MEMBER_GRACE_S, sleep=time.sleep):
    """End the trials and leave. Does not return.

    With ``grace_s``, the running job is first asked to stop -- its coroutine
    cancelled through the loop and awaited -- so Harbor can delete the
    environments it created. Then every other member of this process group is
    sent SIGTERM, given ``member_grace_s``, and SIGKILLed: a single SIGTERM
    left anything that ignores it running, and this process is deliberately
    not among the recipients, so both stages actually happen.
    """
    if grace_s > 0:
        loop, task, done = _RUNNING.get("loop"), _RUNNING.get("task"), _RUNNING.get("done")
        if loop is not None and task is not None and done is not None:
            try:
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:  # the loop is already closed
                pass
            done.wait(grace_s)
    members = group_members()
    for signal_number, wait in ((signal.SIGTERM, True), (signal.SIGKILL, False)):
        for pid in members:
            try:
                os.kill(pid, signal_number)
            except OSError:
                continue
        if wait and members and member_grace_s > 0:
            sleep(member_grace_s)
            members = group_members()
    os._exit(143)


def controller_gone(parent_pid):
    """Whether the process that started this one is gone.

    By existence, not by ``getppid``: an interpreter that is reached through a
    wrapper script which does not ``exec`` is not the controller's direct
    child, and comparing parents would have declared the controller dead at
    startup and ended every evaluation. A pid the kernel has reused would be
    read as alive, which costs nothing but a missed stop.
    """
    try:
        os.kill(int(parent_pid), 0)
    except ProcessLookupError:
        return True
    except PermissionError:  # exists, owned by another user
        return False
    return False


def die_with_the_controller(parent_pid=None, interval_s=5.0, grace_s=60.0):
    """Take this process and its trials down when the controller that started it goes.

    The controller's stop path calls ``os._exit`` when a worker thread is stuck
    in a provider call, so nothing unwinds: no ``finally`` runs here and this
    process is not signalled. It would go on running trials, writing their
    records and spending the model.

    ``parent_pid`` is the controller's own, passed on the command line, and is
    watched by :func:`controller_gone`.

    A SIGTERM -- which the controller sends when it is still alive enough to
    kill this process group -- is answered by asking the job to stop and
    returning, so the event loop can act on the cancellation; a thread ends the
    group once the job is down or the grace has run out.
    """
    def on_sigterm(_signum, _frame):
        threading.Thread(target=end_this_process_group, args=(grace_s,),
                         name="stop-after-sigterm", daemon=True).start()

    try:
        signal.signal(signal.SIGTERM, on_sigterm)
    except ValueError:  # not the main thread; the watchdog still applies
        pass
    if parent_pid and controller_gone(parent_pid):
        end_this_process_group(grace_s=0.0)
        return None

    def watch():
        while True:
            if parent_pid and controller_gone(parent_pid):
                end_this_process_group(grace_s=grace_s)
            elif not parent_pid and os.getppid() != parent:
                end_this_process_group(grace_s=grace_s)
            time.sleep(interval_s)

    parent = os.getppid()
    thread = threading.Thread(target=watch, name="parent-watchdog", daemon=True)
    thread.start()
    return thread


def agent_kwargs(agent, *, api_base, access_key=None):
    """The kwargs one job's agent is configured with: the endpoint, and no credential.

    Its own function because Harbor is not installed everywhere this is
    tested, and what it decides -- that the proxy's access key does not
    enter a configuration Harbor serializes -- has to be tested wherever
    the suite runs.
    """
    agent = dict(agent)
    kwargs = dict(agent.get("kwargs") or {})
    kwargs["api_base"] = api_base
    if access_key:
        # The proxy on a serving worker is reachable from the cluster and asks
        # for this key -- but Harbor serializes the whole configuration it is
        # given into the job's config.json, into every trial's, and from there
        # into the trajectory, redacting the environment and not the agent's
        # kwargs. So the key is not put in them: LiteLLM resolves an absent
        # api_key from the provider's own environment variable at call time
        # (``api_key or litellm.api_key or ... or get_secret("OPENAI_API_KEY")``
        # in litellm/main.py), inside this process, and :func:`deliver_access_key`
        # has set it there. The ``os.environ/NAME`` indirection some
        # configurations use is litellm's *Router*, not completion(), so naming
        # the variable in the configuration would send that literal string as
        # the bearer token.
        provider = str(agent["model_name"]).split("/", 1)[0]
        if provider != "openai":
            raise SystemExit("the token proxy's access key is delivered through OPENAI_API_KEY, which "
                             "LiteLLM reads for an openai-compatible model name; this protocol names "
                             + repr(agent["model_name"]))
        llm_kwargs = {key: value for key, value in (kwargs.get("llm_kwargs") or {}).items()
                      if key != "api_key"}
        if llm_kwargs:
            kwargs["llm_kwargs"] = llm_kwargs
        else:
            kwargs.pop("llm_kwargs", None)
    return kwargs


def build_job_config(protocol, *, api_base, jobs_dir, job_name, access_key=None):
    from harbor.models.job.config import DatasetConfig, JobConfig
    from harbor.models.trial.config import AgentConfig, EnvironmentConfig
    from multivac_rsi_evals_harbor.harbor_environments import harbor_environment_config

    agent = dict(protocol["agent"])
    kwargs = agent_kwargs(agent, api_base=api_base, access_key=access_key)
    agent_fields = {key: agent[key] for key in ("name", "import_path", "skills") if agent.get(key)}
    dataset = {"path": Path(protocol["dataset"]["path"])}
    if protocol["dataset"].get("n_tasks"):
        dataset["n_tasks"] = int(protocol["dataset"]["n_tasks"])
    if protocol["dataset"].get("task_names"):
        dataset["task_names"] = list(protocol["dataset"]["task_names"])
    environment = harbor_environment_config(protocol["environment"])
    extra = {}
    if protocol.get("retry"):
        from harbor.models.job.config import RetryConfig
        extra["retry"] = RetryConfig(**protocol["retry"], exclude_exceptions=set(SCORED_EXCEPTIONS))
    return JobConfig(job_name=job_name, jobs_dir=jobs_dir, n_attempts=int(protocol["n_attempts"]), **extra,
                     n_concurrent_trials=int(protocol["n_concurrent"]), quiet=True,
                     agents=[AgentConfig(model_name=agent["model_name"], kwargs=kwargs, **agent_fields)],
                     datasets=[DatasetConfig(**dataset)],
                     environment=EnvironmentConfig(delete=bool(protocol.get("delete_environment", True)), **environment))


def extract_scores(result):
    stats = result.stats
    evaluation = next(iter(stats.evals.values())) if stats.evals else None
    score, errors = 0.0, {}
    if evaluation is not None:
        if evaluation.metrics:
            score = float(evaluation.metrics[0].get("mean", 0.0))
        errors = {name: sorted(trials) for name, trials in evaluation.exception_stats.items() if trials}
    return {"harbor_score": score, "n_total": int(result.n_total_trials),
            "n_errored_trials": len({trial for trials in errors.values() for trial in trials}),
            "errors_by_type": {name: len(trials) for name, trials in errors.items()},
            "error_trials": errors, "tokens_in": getattr(stats, "n_input_tokens", None),
            "tokens_out": getattr(stats, "n_output_tokens", None)}


def summarize_attempts(attempts):
    """Every attempt before a trial's last one was retried."""
    by_trial = {}
    for attempt in attempts:
        by_trial.setdefault(attempt["trial_name"], []).append(attempt["exception_type"])
    retried = {}
    for outcomes in by_trial.values():
        for name in outcomes[:-1]:
            retried[name] = retried.get(name, 0) + 1
    return {"n_attempts_run": len(attempts), "n_retries": sum(retried.values()), "retried_by_type": retried}


async def run(protocol, *, api_base, jobs_dir, job_name, attempts_log=None, access_key=None):
    from harbor import Job
    asyncio.get_running_loop().set_default_executor(runtime_executor(protocol))
    # What :func:`end_this_process_group` needs to ask this job to stop from a
    # thread, and to tell when it has.
    _RUNNING.update(loop=asyncio.get_running_loop(), task=asyncio.current_task(),
                    done=threading.Event())
    job = await Job.create(build_job_config(protocol, api_base=api_base, jobs_dir=jobs_dir, job_name=job_name,
                                            access_key=access_key))
    attempts = []

    async def record(event):
        failure = event.result.exception_info
        attempt = {"trial_name": event.trial_name, "exception_type": failure.exception_type if failure else None,
                   "at": event.timestamp.isoformat()}
        attempts.append(attempt)
        if attempts_log is not None:
            with Path(attempts_log).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(attempt) + "\n")

    job.on_trial_ended(record)
    try:
        scores = extract_scores(await job.run())
    finally:
        _RUNNING["done"].set()
    scores.update(summarize_attempts(attempts))
    return scores


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--api-base", required=True)
    parser.add_argument("--jobs-dir", required=True)
    parser.add_argument("--job-name", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--attempts-log")
    parser.add_argument("--access-key-stdin", action="store_true",
                        help="read the token proxy's access key from the first line of stdin")
    parser.add_argument("--parent-pid", type=int,
                        help="the controller's pid; this process ends when it is no longer the parent")
    args = parser.parse_args(argv)
    access_key = sys.stdin.readline().strip() if args.access_key_stdin else None
    if args.access_key_stdin and not access_key:
        raise SystemExit("--access-key-stdin was given but no key arrived on stdin")
    if access_key:
        deliver_access_key(access_key)
    die_with_the_controller(parent_pid=args.parent_pid)
    protocol = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
    scores = asyncio.run(run(protocol, api_base=args.api_base, jobs_dir=Path(args.jobs_dir), job_name=args.job_name,
                             attempts_log=args.attempts_log, access_key=access_key))
    Path(args.output).write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
