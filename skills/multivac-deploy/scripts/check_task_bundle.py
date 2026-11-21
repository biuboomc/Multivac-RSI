#!/usr/bin/env python3
"""Check a solver/checker task bundle the way the platform will, without the platform.

    python3 -I check_task_bundle.py <run_config.json> [--split dev] [--no-run]

It imports nothing from the platform, leases nothing and calls no model. It
reads the run configuration, then answers the questions that otherwise only a
launched run answers -- and answers them in seconds instead of after a model has
spent its budget:

1. Does every instance id in ``splits`` exist under ``<source>/instances/``,
   appear in exactly one split, and have a value in ``references.json``?
2. Does the reference program actually run, under the configured argv and the
   configured time limit, and write the configured output file?
3. Does the checker print one JSON object with ``feasible`` and, when feasible,
   a finite numeric ``objective``?
4. What score would the Host compute from that pair, under the configured
   ``metric``?
5. Is the reference beatable at all -- or does it already achieve the reference
   value everywhere (nothing to beat), or score the infeasible penalty
   everywhere (nothing to lose to)? Either passes every other check and makes
   the run measure nothing.

What it does **not** cover: it runs the reference program on one split, ``dev``
by default. The bookkeeping in question 1 covers every split, but a ``test``
instance whose files the program cannot read is not found until the final
evaluation. Run it once per split (``--split validation``, ``--split test``)
before you launch.

A checker that prints nothing usable is the most common reason a run produces
only penalty scores, and from inside a run it looks like a bad candidate rather
than a bad checker. That is what question 3 is for.

Exit status is 0 when nothing is wrong, 1 when something is, 2 when the
configuration could not be read at all.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

PENALTY_REASONS = ("timeout", "no_output", "exit_code", "checker_failed")


def fail(message):
    print("cannot read the bundle: " + message, file=sys.stderr)
    return 2


def expand(token, values):
    for marker, replacement in values.items():
        token = token.replace(marker, replacement)
    return token


def instance_score(result, reference, metric):
    """What the Host would score. Mirrors rsiplat_evals_solvers.solver_checker_backend."""
    penalty = float(metric["infeasible_score"])
    objective = result.get("objective")
    if (result.get("feasible") is not True or isinstance(objective, bool)
            or not isinstance(objective, (int, float)) or not math.isfinite(objective)):
        return penalty
    objective, reference, mode = float(objective), float(reference), metric.get("score", "relative_gap")
    minimise = metric.get("objective", "minimize") == "minimize"
    if mode == "primal_gap":
        if objective == reference:
            return 0.0
        if objective * reference < 0:
            return min(penalty, 1.0)
        return min(penalty, abs(objective - reference) / max(abs(objective), abs(reference)))
    if mode == "ratio":
        if reference == 0:
            raise ValueError("ratio scores need a nonzero reference value")
        return min(penalty, objective / reference)
    if mode == "objective":
        return min(penalty, objective) if minimise else max(penalty, objective)
    scale = max(abs(reference), float(metric.get("scale_floor", 1e-9)))
    gap = (objective - reference) / scale if minimise else (reference - objective) / scale
    return min(penalty, gap)


def read_json(path, label, problems):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        problems.append("%s is unreadable (%s: %s)" % (label, type(error).__name__, error))
        return None


def checker_report(output, problems, label):
    """The last JSON object the checker printed, with the contract spelled out."""
    for line in reversed(output.splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            report = json.loads(line)
        except ValueError:
            continue
        if isinstance(report, dict):
            if "feasible" not in report:
                problems.append(label + ": the checker printed a JSON object with no"
                                        " \"feasible\" field; the Host reads that field and nothing else"
                                        " decides whether the result is scored")
            return report
    problems.append(label + ": the checker printed no JSON object. It must print one line of JSON"
                            " on stdout: {\"feasible\": true, \"objective\": <number>} or"
                            " {\"feasible\": false, \"reason\": \"...\"}")
    return None


def run_one(instance_dir, reference_program, checker_dir, solver, checker, work, problems, label):
    output = work / solver.get("output", "output")
    values = {"{solver}": str(reference_program), "{instance}": str(instance_dir),
              "{output}": str(output), "{checker}": str(checker_dir),
              "{time_limit_s}": str(solver.get("time_limit_s", 60)),
              "{threads}": str(solver.get("threads", 1))}
    argv = [expand(token, values) for token in solver["argv"]]
    limit = int(solver.get("time_limit_s", 60)) + int(solver.get("grace_s", 30))
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=limit, cwd=str(work))
    except subprocess.TimeoutExpired:
        problems.append(label + ": the reference program did not finish within time_limit_s +"
                                " grace_s (%ds). The Host would score this instance as"
                                " infeasible." % limit)
        return {"instance": instance_dir.name, "solver": "timeout"}
    except OSError as error:
        problems.append("%s: the reference program could not be started (%s). Check solver.argv"
                        " and that run.sh is executable." % (label, type(error).__name__))
        return {"instance": instance_dir.name, "solver": "not_started"}
    if done.returncode != 0:
        problems.append("%s: the reference program exited %d. stderr tail: %s"
                        % (label, done.returncode, done.stderr.strip()[-300:]))
        return {"instance": instance_dir.name, "solver": "exit_%d" % done.returncode}
    if not output.is_file():
        problems.append("%s: the reference program wrote no %s. solver.output names the file the"
                        " Host collects, and the program is given its path as an argument."
                        % (label, solver.get("output", "output")))
        return {"instance": instance_dir.name, "solver": "no_output"}

    argv = [expand(token, values) for token in checker["argv"]]
    try:
        scored = subprocess.run(argv, capture_output=True, text=True,
                                timeout=int(checker.get("timeout_s", 120)))
    except subprocess.TimeoutExpired:
        problems.append(label + ": the checker did not finish within checker.timeout_s")
        return {"instance": instance_dir.name, "solver": "ok", "checker": "timeout"}
    except OSError as error:
        problems.append("%s: the checker could not be started (%s). Check checker.argv."
                        % (label, type(error).__name__))
        return {"instance": instance_dir.name, "solver": "ok", "checker": "not_started"}
    report = checker_report(scored.stdout, problems, label)
    if report is None:
        return {"instance": instance_dir.name, "solver": "ok", "checker": "no_report",
                "checker_exit": scored.returncode, "stderr_tail": scored.stderr.strip()[-200:]}
    return {"instance": instance_dir.name, "solver": "ok", "checker": "ok", "report": report}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_config", type=Path)
    parser.add_argument("--split", default="dev",
                        help="which split to actually run the reference program on (default dev)")
    parser.add_argument("--no-run", action="store_true",
                        help="only check the instance/split/reference bookkeeping")
    args = parser.parse_args(argv)

    config_path = args.run_config.resolve()
    problems = []
    config = read_json(config_path, "the run configuration", problems)
    if config is None:
        return fail(problems[-1])
    try:
        setup = config["task_setup"]["options"]
        options = setup["evaluation"]["options"]
        splits, metric = options["splits"], options["metric"]
        solver, checker = options["solver"], options["checker"]
        source_name = options["source"]
        source_raw = setup["sources"][source_name]["path"]
        package = (config_path.parent / config["package"]).resolve()
    except (KeyError, TypeError) as error:
        return fail("task_setup.options is not a solver-checker configuration (%s)" % error)
    if not isinstance(splits, dict):
        return fail("this script only reads inline splits; options.splits names a file instead")

    source = Path(expand(str(source_raw), {"{config_dir}": str(config_path.parent)}))
    if not source.is_absolute():
        source = (config_path.parent / source).resolve()
    instances_root, checker_dir = source / "instances", source / "checker"
    references = read_json(source / "references.json", "references.json", problems) or {}

    seen, membership = {}, {}
    for split, ids in sorted(splits.items()):
        if not isinstance(ids, list) or not ids:
            problems.append("split %r lists no instances" % split)
            continue
        for name in ids:
            membership.setdefault(name, []).append(split)
            seen[name] = split
    for name, where in sorted(membership.items()):
        if len(where) > 1:
            problems.append("instance %r is in %d splits (%s); the plugin refuses that, because an"
                            " instance the Agent practised on cannot also hold the result out"
                            % (name, len(where), ", ".join(where)))
        if not (instances_root / name).is_dir():
            problems.append("instance %r has no directory at %s"
                            % (name, instances_root / name))
        if name not in references:
            problems.append("instance %r has no value in references.json; the metric divides by it"
                            % name)
    for extra in sorted(set(references) - set(membership)):
        problems.append("references.json has a value for %r, which is in no split" % extra)
    if not checker_dir.is_dir():
        problems.append("no checker directory at %s" % checker_dir)
    reference_program = package / "baseline"
    for key, entry in (setup.get("references") or {}).items():
        origin = str(entry.get("from", ""))
        if origin.startswith("package:"):
            reference_program = package / origin.split(":", 1)[1]
    if not reference_program.is_dir():
        problems.append("the reference program directory %s does not exist" % reference_program)

    results, scores = [], {}
    if not args.no_run and not problems:
        chosen = splits.get(args.split)
        if not chosen:
            problems.append("--split %r is not one of %s" % (args.split, ", ".join(sorted(splits))))
        else:
            with tempfile.TemporaryDirectory(prefix="bundle-check-") as temporary:
                for index, name in enumerate(chosen):
                    work = Path(temporary) / ("%02d-%s" % (index, name))
                    work.mkdir()
                    outcome = run_one(instances_root / name, reference_program, checker_dir,
                                      solver, checker, work, problems,
                                      "instance " + name)
                    if outcome.get("checker") == "ok":
                        try:
                            scores[name] = instance_score(outcome["report"], references[name], metric)
                        except (ValueError, KeyError) as error:
                            problems.append("instance %s: the score could not be computed (%s)"
                                            % (name, error))
                    results.append(outcome)
            # A reference that is infeasible everywhere passes every other check
            # and makes the whole run meaningless: every candidate is compared
            # against the penalty, so any feasible answer "wins" and the number
            # measures nothing. It looks like a configuration that works.
            penalty = float(metric["infeasible_score"])
            if scores and all(value >= penalty for value in scores.values()):
                problems.append(
                    "the reference program scores the infeasible penalty (%g) on every instance of"
                    " the %r split. Every check above passes and the run would still measure"
                    " nothing: the candidate is compared against the penalty, so anything feasible"
                    " wins. Fix the reference program, the checker, or the instances before"
                    " launching." % (penalty, args.split))
            # The mirror of that, and the one that actually shipped once: a
            # reference program that already achieves the reference value
            # everywhere. Nothing is wrong with the configuration and the task
            # cannot be improved -- the best a candidate can do is tie.
            scored = [outcome for outcome in results if outcome["instance"] in scores]
            # Only for the modes that put the reference in the score. In
            # ``objective`` mode the reference is not read at all, so a
            # reference equal to the objective says nothing about headroom.
            uses_reference = metric.get("score", "relative_gap") != "objective"
            matched = [outcome for outcome in scored
                       if uses_reference
                       and isinstance(outcome.get("report", {}).get("objective"), (int, float))
                       and float(outcome["report"]["objective"])
                       == float(references[outcome["instance"]])]
            if scored and len(matched) == len(scored):
                problems.append(
                    "the reference program already achieves the reference value on every instance"
                    " of the %r split, so the best a candidate can do is tie and the run would"
                    " measure nothing. Either references.json holds this program's own output"
                    " rather than the best known value, or the problem as stated has no headroom."
                    % args.split)
            # The same thing on some instances and not others, which the mean
            # hides: a split whose mean reference score is comfortably above
            # zero can still carry instances where the reference is exactly
            # what this program achieves. Those contribute a tie to every
            # attempt the Agent makes, so they dilute the comparison the whole
            # run exists to make, and they look like ordinary instances in
            # every other output. Found by a reader who had to read
            # reference_scores by hand to see it.
            elif matched:
                problems.append(
                    "the reference program already achieves the reference value on %d of the %d"
                    " scored instances of the %r split (%s), so on those the best a candidate can"
                    " do is tie. The mean does not show this. Either those references are this"
                    " program's own output rather than the best known value, or those instances"
                    " have no headroom and belong out of the split."
                    % (len(matched), len(scored), args.split,
                       ", ".join(sorted(outcome["instance"] for outcome in matched))))

    summary = {
        "run_config": str(config_path),
        "package": str(package),
        "source": str(source),
        "reference_program": str(reference_program),
        "splits": {split: len(ids) for split, ids in sorted(splits.items())
                   if isinstance(ids, list)},
        "metric": metric,
        "ran": None if args.no_run else args.split,
        "results": results,
        "reference_scores": scores,
        "mean_reference_score": (round(sum(scores.values()) / len(scores), 6) if scores else None),
        "problems": problems,
        "ok": not problems,
    }
    print(json.dumps(summary, indent=2, sort_keys=False))
    if problems:
        print("\n%d problem(s); the list above is in the order found." % len(problems),
              file=sys.stderr)
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
