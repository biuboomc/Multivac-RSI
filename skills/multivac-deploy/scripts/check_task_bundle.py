#!/usr/bin/env python3
"""Check a solver/checker task bundle the way the platform will, without the platform.

    python3 -I check_task_bundle.py <run_config.json> [--split dev] [--no-run]

It imports nothing from the platform, leases nothing and calls no model. But it
**executes the bundle's own programs** -- the reference program and the checker
-- and it runs them with *your* environment variables and *your* network access,
as you, with no container and no network namespace. The only things it does take
away are the credential-shaped variables (see ``REDACT_ENV``), which it drops
from the child environment and lists in ``dropped_env``. So: check packages you
trust. A package someone else wrote, or one an Agent produced, is a program you
are about to run, and ``--no-run`` is how you look at such a bundle without
running anything.

It reads the run configuration, then answers the questions that otherwise only a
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
   value everywhere (nothing to beat), on *some* instances (ties the mean
   hides), or score the infeasible penalty everywhere (nothing to lose to)?
   Each of those passes every other check and makes the run measure nothing.
6. Does the candidate program get to see the answer? The solver side runs
   against the same filtered copy of the instance the Host stages for it
   (``options.checker_only``, instance-relative globs), while the checker keeps
   the whole instance directory -- so a program that reads a checker-only file
   fails here the way it would fail there. With no ``checker_only`` declared,
   anything in the instance directory is readable by the candidate, and a file
   that looks like a per-instance answer is reported.

What it does **not** cover: it runs the reference program on one split, ``dev``
by default. The bookkeeping in question 1 covers every split, but a ``test``
instance whose files the program cannot read is not found until the final
evaluation. Run it once per split (``--split validation``, ``--split test``)
before you launch. It reads ``options.splits`` in either form -- the mapping
written inline, or the name of a JSON file inside the source directory.

A checker that prints nothing usable is the most common reason a run produces
only penalty scores, and from inside a run it looks like a bad candidate rather
than a bad checker. That is what question 3 is for.

Exit status is 0 when nothing is wrong, 1 when something is, 2 when the
configuration could not be read at all.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

PENALTY_REASONS = ("timeout", "no_output", "exit_code", "checker_failed")
#: Environment variable names whose value is not handed to the bundle's own
#: programs. Credential-shaped names only: the rest of the environment is
#: inherited, because a program that cannot see PATH, HOME or a locale fails for
#: a reason that has nothing to do with the bundle. This is not isolation -- the
#: child still has your network access and your filesystem permissions -- it
#: only keeps the one class of value that has no business in a solver.
#:
#: These two lists are copies of ``multivac_rsi.redaction.CREDENTIAL_WORDS`` and
#: ``GLUED_WORDS``, because this script imports nothing from the platform (that
#: is what lets ``python3 -I`` run it in a checkout with no metadata yet).
#: Copies drift, so ``tests/test_user_manual_and_skill.py`` asserts the two
#: pairs are equal; the first version of this list was missing ``secrets`` and
#: ``passwords``. Neither list has ``keys`` or ``tokens``: for the platform
#: because ``sort_keys`` and ``max_tokens`` are ordinary code, and here for the
#: same reason the lists are kept identical, so ``API_KEYS`` is inherited.
REDACT_ENV = ("key", "apikey", "token", "secret", "secrets", "password", "passwords", "passwd",
              "credential", "credentials", "auth", "authorization", "bearer")
#: The same words written as one: ``PGPASSWORD``, ``AUTHTOKEN``. Matched as a
#: suffix of the name's last component, which is how the platform reads them --
#: and without this ``PGPASSWORD`` reached the child, since its only component
#: is in neither list.
REDACT_ENV_GLUED = ("password", "passwd", "token", "secret", "apikey", "credential")
#: Names that look like a per-instance answer. Reported whenever one is still
#: readable by the candidate after the declared globs are applied -- which
#: includes "nothing is declared", and includes a glob that covers the file at
#: one depth and misses it at another.
ANSWER_SHAPES = ("answer*", "*answer.*", "solution*", "*solution.*", "label*", "labels*",
                 "expected*", "truth*", "*.ans", "*.key", "reference_output*")


def fail(message):
    print("cannot read the bundle: " + message, file=sys.stderr)
    return 2


def child_env():
    """The environment the bundle's programs get, and the names kept out of it."""
    kept, dropped = {}, []
    for name, value in os.environ.items():
        parts = [part for part in name.replace("-", "_").replace(".", "_").lower().split("_") if part]
        last = parts[-1] if parts else ""
        if last in REDACT_ENV or last.endswith(REDACT_ENV_GLUED):
            dropped.append(name)
        else:
            kept[name] = value
    return kept, sorted(dropped)


def solver_view(instance, patterns, into):
    """What the candidate side may see of one instance: a copy without the checker-only files.

    Mirrors ``multivac_rsi_evals_solvers.solver_checker_backend.solver_view``, and
    deliberately **not** its post-copy re-check. That check asks whether any
    file under the copy matches a ``checker_only`` glob, using the same
    predicate on the same instance-relative paths that decided what to drop --
    so every file it could flag was dropped a moment earlier, and it cannot
    fire. A review measured 99 layout x glob combinations and produced the
    refusal zero times. The platform's docstring says such a check means "a
    pattern that misses a nested file cannot pass silently"; that case
    (``checker_only: ["answer.json"]`` with a ``nested/answer.json`` beside it)
    is exactly the one that does pass silently, there and here. What catches it
    instead is ``what_stays_visible`` below, which asks the opposite question:
    not "did I hide what I meant to" but "what can the candidate still read".

    Returns the path the candidate side should be given and the files this copy
    did hide.
    """
    instance, into = Path(instance), Path(into)
    if not patterns:
        return instance, []

    def ignore(folder, names):
        base = Path(folder).relative_to(instance)
        return [name for name in names if (Path(folder) / name).is_file()
                and any(fnmatch.fnmatchcase((base / name).as_posix(), pattern) for pattern in patterns)]

    shutil.copytree(instance, into, ignore=ignore)
    return into, matching(instance, patterns)


def what_stays_visible(instance, patterns, shapes=ANSWER_SHAPES):
    """Answer-shaped files the candidate can still read, given these globs.

    **Given no symlinks in the instance**, this is the same set as scanning the
    staged copy, without copying: a file is in the copy exactly when no glob
    matches its instance-relative path. The caller is what keeps the condition
    true: an instance holding a link is reported by ``symlink_problems`` and
    then **not asked this question at all**, because the honest answer is not
    "nothing" but "this scan cannot say". The condition fails loudly: a link to
    a directory is walked by ``copytree`` but not by ``rglob``, so the copy
    holds paths this scan never saw (measured on the
    host's Python 3.10: ``real/answer.json`` hidden, ``link/answer.json``
    delivered).

    Asked of every instance of every split, declared globs or none, because the
    expensive failure is not "the declaration is missing" but "the declaration
    looks right and leaves a file readable".
    """
    return [rel for rel in matching(instance, shapes)
            if not any(fnmatch.fnmatchcase(rel, pattern) for pattern in patterns)]


#: Why a symlink inside an instance is refused, one entry per shape. Five, and
#: the count matters: four were measured on the host's Python 3.10 against
#: ``shutil.copytree(symlinks=False)`` (which is how the Host stages an
#: instance), and the fifth was not measured because there is nothing to
#: measure -- it is refused on the argument stated in its text. Every one of
#: these has to be described on a page, and
#: ``tests/test_user_manual_and_skill.py`` asserts that: a reader who gets one
#: of these refusals should be able to find it written down.
SYMLINK_REASONS = {
    # Measured: the copy holds ``link/answer.json`` while the source scan and
    # the plugin's own post-copy check both report nothing, so
    # ``checker_only: ["real/answer.json"]`` hides the answer and delivers it
    # in the same breath.
    "directory": "points at a directory, whose contents arrive in the copy under paths nothing"
                 " here can see",
    # Measured: the link is not the target, so no glob written for the target
    # touches it, and the copy carries the hidden file's bytes under the link's
    # name.
    "hidden": "points at a checker_only file, which no glob written for the target covers: the"
              " copy carries its bytes",
    # Measured: the copy carries that file's bytes in. A link to
    # ``../references.json`` hands over every reference value under a name no
    # scan would think to look at.
    "outside": "points out of the instance, so the copy carries that file's bytes in",
    # Measured: ``copytree`` raises ``shutil.Error``, so the Host's staging
    # dies in the middle of an evaluation instead of here.
    "broken": "points at nothing that exists; the Host's copytree raises",
    # Not measured, and not a defect of its own: it behaves. It is refused
    # because a second readable path to the same bytes is one more thing every
    # glob has to cover, and a real file does the same job.
    "plain": "is a second readable path to the same bytes; use the file",
}


def symlink_problems(instance, patterns):
    """Every symlink inside an instance, with the reason it is refused.

    The reasons and what was measured for each are in :data:`SYMLINK_REASONS`.
    Each branch below names a **key** and the text is looked up once, at the
    end: a branch cannot carry its own sentence, because an unknown key raises
    ``KeyError`` here and a test reads this function's own source and requires
    every string it appends to be a key of the table. That closes the gap a
    review measured -- the table was pinned against the pages, the branches
    were not, so a sixth branch with an inline sentence passed both guards and
    appeared on no page. Which is the original defect with one more layer.

    The evaluation plugin takes the same position wherever it looks at the
    source at all: ``source data must not contain links:``, raised while
    verifying checksums -- which only runs when ``checksums`` is configured.
    The generator in this skill writes no ``checksums``, so a bundle built the
    way these pages describe never reaches that refusal, which is why this
    check covers every shape rather than the one that is provably unsafe.
    """
    instance = Path(instance)
    resolved_root = instance.resolve()
    found = []
    for path in sorted(instance.rglob("*")):
        if not path.is_symlink():
            continue
        relative = path.relative_to(instance).as_posix()
        try:
            target = path.resolve(strict=True)
        except (OSError, RuntimeError):
            found.append((relative, "broken"))
            continue
        if target.is_dir():
            found.append((relative, "directory"))
        elif not str(target).startswith(str(resolved_root) + os.sep):
            found.append((relative, "outside"))
        elif any(fnmatch.fnmatchcase(target.relative_to(resolved_root).as_posix(), pattern)
                 for pattern in patterns):
            found.append((relative, "hidden"))
        else:
            found.append((relative, "plain"))
    # One lookup for all of them, so an invented reason cannot reach a user.
    return [(relative, SYMLINK_REASONS[key]) for relative, key in found]


def matching(instance, patterns):
    """Instance-relative paths under ``instance`` matching any of ``patterns``."""
    instance = Path(instance)
    return sorted(rel for rel in (path.relative_to(instance).as_posix()
                                  for path in instance.rglob("*") if path.is_file())
                  if any(fnmatch.fnmatchcase(rel, pattern) for pattern in patterns))


def expand(token, values):
    for marker, replacement in values.items():
        token = token.replace(marker, replacement)
    return token


def instance_score(result, reference, metric):
    """What the Host would score. Mirrors multivac_rsi_evals_solvers.solver_checker_backend."""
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


def run_one(instance_dir, reference_program, checker_dir, solver, checker, work, problems, label,
            checker_only=(), env=None):
    output = work / solver.get("output", "output")
    # The candidate side sees the filtered copy, the checker the whole
    # instance: that is the split the Host stages, and the only way this check
    # can catch a program that reads an answer it is not meant to have.
    view, hidden = solver_view(instance_dir, checker_only, work / "instance_view")
    common = {"{output}": str(output), "{checker}": str(checker_dir),
              "{time_limit_s}": str(solver.get("time_limit_s", 60)),
              "{threads}": str(solver.get("threads", 1))}
    values = {"{solver}": str(reference_program), "{instance}": str(view), **common}
    argv = [expand(token, values) for token in solver["argv"]]
    limit = int(solver.get("time_limit_s", 60)) + int(solver.get("grace_s", 30))
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=limit, cwd=str(work),
                              env=env)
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

    argv = [expand(token, {"{solver}": str(reference_program),
                           "{instance}": str(instance_dir), **common})
            for token in checker["argv"]]
    try:
        scored = subprocess.run(argv, capture_output=True, text=True, env=env,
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
    return {"instance": instance_dir.name, "solver": "ok", "checker": "ok", "report": report,
            **({"hidden_from_solver": hidden} if hidden else {})}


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

    source = Path(expand(str(source_raw), {"{config_dir}": str(config_path.parent)}))
    if not source.is_absolute():
        source = (config_path.parent / source).resolve()
    splits_file = None
    if isinstance(splits, str):
        # The other legal form: a JSON file inside the source directory, which
        # puts the split assignment under the source digests. The plugin
        # resolves it the same way and refuses a path that leaves the source
        # (``solver_checker.py``: "must be a relative path inside the source").
        splits_file = splits
        candidate = Path(splits)
        if candidate.is_absolute() or ".." in candidate.parts:
            return fail("options.splits must be a relative path inside the source: %r" % splits)
        splits = read_json(source / splits_file, "the splits file %s" % splits_file, problems)
        if splits is None:
            return fail(problems[-1])
    if not isinstance(splits, dict):
        return fail("options.splits is neither a mapping nor the name of a file in the source")
    checker_only = options.get("checker_only") or []
    if isinstance(checker_only, str) or not isinstance(checker_only, list):
        return fail("options.checker_only lists instance-relative globs")
    for pattern in checker_only:
        if (not isinstance(pattern, str) or not pattern or Path(pattern).is_absolute()
                or ".." in Path(pattern).parts):
            return fail("options.checker_only entries are instance-relative globs: %r" % (pattern,))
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

    # The bookkeeping half of question 6, over every split, not only the one
    # that runs. With globs declared, an instance they match nothing in hides
    # nothing there; with none declared, a file shaped like a per-instance
    # answer is a file the candidate program can read.
    exposed, uncovered, linked = {}, [], {}
    for name in sorted(membership):
        instance = instances_root / name
        if not instance.is_dir():
            continue
        links = symlink_problems(instance, checker_only)
        if links:
            # And then nothing else about this instance. Everything below asks
            # what the staged copy will hold, and with a link in the instance
            # this scan cannot answer that -- which is the whole reason links
            # are refused. Printing "nothing is visible" for such an instance
            # would be the one number this check must never print: a review
            # found the receipt saying `symlinks: {dev-1: …}` and `exposed: {}`
            # at the same time, while the copy really did hold
            # link/answer.json. The instance is named in ``unscanned`` instead.
            linked[name] = links
            continue
        if checker_only and not matching(instance, checker_only):
            uncovered.append(name)
        # Not an ``elif``. A glob that matches the top-level ``answer.json`` and
        # misses ``nested/answer.json`` leaves ``uncovered`` empty, and the
        # platform's own post-copy check cannot fire (see ``solver_view``), so
        # with this as the other arm of a branch nothing reported it at all.
        still_visible = what_stays_visible(instance, checker_only)
        if still_visible:
            exposed[name] = still_visible
    if linked:
        first = sorted(linked)[0]
        problems.append("%d instance(s) contain a symlink, and an instance may not (%s: %s)%s. The"
                        " Host stages an instance with shutil.copytree(symlinks=False), so what a"
                        " link means for the copy depends on what it points at -- a link to a"
                        " directory delivers that tree under paths no scan of the source can see,"
                        " a link to a checker_only file carries its bytes past the glob written"
                        " for the target, a link out of the instance carries a foreign file's"
                        " bytes in, and a broken link makes the Host's own copy raise. The"
                        " evaluation plugin refuses links wherever it reads the source at all"
                        " (`source data must not contain links:`, while verifying checksums), and"
                        " that only runs when checksums are configured. Replace each link with"
                        " the file or directory itself -- or, for a large input shared across"
                        " instances, put it in the bundle's own data directory, or configure"
                        " checksums and let the platform refuse links for you. **These instances"
                        " were not scanned for readable answers** (they are listed in"
                        " `unscanned`): with a link in the instance this check cannot say what the"
                        " staged copy will hold, so expect a second, different refusal after you"
                        " replace the links and run it again."
                        % (len(linked), first,
                           "; ".join("%s %s" % pair for pair in linked[first][:2]),
                           " …" if len(linked) > 1 else ""))
    if uncovered:
        problems.append("options.checker_only is declared, but matches no file in %d of the %d"
                        " instances (%s%s). The candidate program sees the whole instance"
                        " directory there: a glob that is right for one instance and misses in the"
                        " others hides nothing where it misses."
                        % (len(uncovered), len(membership), ", ".join(uncovered[:6]),
                           ", …" if len(uncovered) > 6 else ""))
    if exposed:
        names = sorted(exposed)
        problems.append("%d instance(s) hold a file whose name reads like a per-instance answer and"
                        " that the candidate program can still read (%s: %s%s)%s. The solver side is"
                        " given the instance directory minus the checker_only globs, so these are in"
                        " it -- the one failure this check exists to stop is a task that can be"
                        " solved by opening the answer, which no score and no other check will tell"
                        " you about. List the globs in"
                        " task_setup.options.evaluation.options.checker_only and give each file a"
                        " pattern for every depth it can appear at (`answer.json` **and**"
                        " `**/answer.json`: fnmatch's `**/` needs a slash in the path, so on its own"
                        " it lets the top-level copy through). Or rename the file if it is not an"
                        " answer."
                        % (len(exposed), names[0], ", ".join(exposed[names[0]][:4]),
                           " …" if len(names) > 1 else "",
                           "" if not checker_only else " -- these are what is left after"
                           " checker_only=%r" % (checker_only,)))
    if not checker_dir.is_dir():
        problems.append("no checker directory at %s" % checker_dir)
    reference_program = package / "baseline"
    for key, entry in (setup.get("references") or {}).items():
        origin = str(entry.get("from", ""))
        if origin.startswith("package:"):
            reference_program = package / origin.split(":", 1)[1]
    if not reference_program.is_dir():
        problems.append("the reference program directory %s does not exist" % reference_program)

    # Declared higher-is-better, scored as higher-is-better per instance, and
    # then the winner is picked with ``min`` because the plugin declares the
    # metric's direction as "minimize" regardless (solver_checker.py:476,
    # eval_broker.py:3009). Read the run config, not the output, to see it.
    mode = metric.get("score", "relative_gap")
    if mode == "objective" and metric.get("objective", "minimize") != "minimize":
        problems.append("metric.score is 'objective' with metric.objective 'maximize'. Per-instance"
                        " scores are then higher-is-better, but the evaluation plugin declares the"
                        " metric direction as 'minimize' whatever this says, and the broker picks"
                        " the winning attempt with min() -- so the run would select the *worst*"
                        " candidate it measured. Known platform defect, not something you can fix"
                        " in this configuration: until it is fixed, express the task as a"
                        " minimization (negate the objective in the checker, or use relative_gap"
                        " against a best-known reference).")

    results, scores = [], {}
    kept_env, dropped_env = child_env()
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
                                      "instance " + name, checker_only=checker_only,
                                      env=kept_env)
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
            # In 'objective' + maximize an instance scores max(penalty, objective),
            # so "every instance is at or above the penalty" is true of every
            # bundle and diagnoses nothing. That combination is reported above
            # for what it really is.
            vacuous = mode == "objective" and metric.get("objective", "minimize") != "minimize"
            if scores and not vacuous and all(value >= penalty for value in scores.values()):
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
                    " rather than the best known value, or the problem as stated has no headroom,"
                    " or the measure has a ceiling this program already reaches -- accuracy, F1 and"
                    " exact match cap at 1.0, and against a best-known reference that is the cap"
                    " there is nothing left to win. A capped measure wants a harder split, not"
                    " different references." % args.split)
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
                    " have no headroom and belong out of the split -- and with a capped measure"
                    " (accuracy, F1, exact match) this is structural rather than a mistake: every"
                    " instance the reference already solves perfectly can only ever tie, so moving"
                    " them out leaves the split easier, not more informative."
                    % (len(matched), len(scored), args.split,
                       ", ".join(sorted(outcome["instance"] for outcome in matched))))

    summary = {
        "run_config": str(config_path),
        "package": str(package),
        "source": str(source),
        "reference_program": str(reference_program),
        "splits": {split: len(ids) for split, ids in sorted(splits.items())
                   if isinstance(ids, list)},
        "splits_from": splits_file or "inline",
        "metric": metric,
        "checker_only": checker_only,
        "symlinks": {name: dict(pairs) for name, pairs in sorted(linked.items())},
        # Instances the two scans above say nothing about, because they hold a
        # link. Read beside ``exposed``: an empty ``exposed`` means nothing was
        # found in the instances that were scanned, not in these.
        "unscanned": sorted(linked),
        "ran": None if args.no_run else args.split,
        "dropped_env": dropped_env,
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
