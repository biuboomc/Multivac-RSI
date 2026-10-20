"""Run one Harbor job from a JSON protocol and write its scores.

Runs under the interpreter that has the pinned Harbor installed. The protocol
names the dataset directory, the agent (built-in ``name`` or ``import_path``,
``model_name`` and ``kwargs``), the environment section resolved through
``rsiplat.harbor_environments``, and the job shape. The agent's ``api_base``
is supplied separately so a per-run endpoint does not change the protocol.

The score is Harbor's first reported metric mean, as RSIBench-Data reads it;
trials that raised are listed by exception type for diagnostics.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path


def build_job_config(protocol, *, api_base, jobs_dir, job_name):
    from harbor.models.job.config import DatasetConfig, JobConfig
    from harbor.models.trial.config import AgentConfig, EnvironmentConfig
    from rsiplat.harbor_environments import harbor_environment_config

    agent = dict(protocol["agent"])
    kwargs = dict(agent.get("kwargs") or {})
    kwargs["api_base"] = api_base
    agent_fields = {key: agent[key] for key in ("name", "import_path") if agent.get(key)}
    dataset = {"path": Path(protocol["dataset"]["path"])}
    if protocol["dataset"].get("n_tasks"):
        dataset["n_tasks"] = int(protocol["dataset"]["n_tasks"])
    if protocol["dataset"].get("task_names"):
        dataset["task_names"] = list(protocol["dataset"]["task_names"])
    environment = harbor_environment_config(protocol["environment"])
    return JobConfig(job_name=job_name, jobs_dir=jobs_dir, n_attempts=int(protocol["n_attempts"]),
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


async def run(protocol, *, api_base, jobs_dir, job_name):
    from harbor import Job
    job = await Job.create(build_job_config(protocol, api_base=api_base, jobs_dir=jobs_dir, job_name=job_name))
    return extract_scores(await job.run())


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--api-base", required=True)
    parser.add_argument("--jobs-dir", required=True)
    parser.add_argument("--job-name", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    protocol = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
    scores = asyncio.run(run(protocol, api_base=args.api_base, jobs_dir=Path(args.jobs_dir), job_name=args.job_name))
    Path(args.output).write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
