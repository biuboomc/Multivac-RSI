#!/usr/bin/env python3
"""Write a working CPU task bundle: task package, source, run configuration.

    python3 -I new_cpu_task.py --repo <checkout> --output <dir> [--task-id name]

The bundle it writes runs as it stands -- a placeholder optimisation problem
("pick items whose values reach a target, spending as little as possible"),
scored by a checker that is part of the source rather than part of the
candidate. That is on purpose: a bundle that already passes ``--check`` and
already scores a candidate is something to edit, and each edit can be checked
again. A skeleton that has never run cannot tell you whether your edit or the
skeleton broke it.

The placeholder problem has **headroom on purpose**, and this script refuses to
write a bundle where it does not. The reference program takes the largest values
first, which overshoots; the reference values are the exact optimum, computed
here by exhaustive search. A first version of this script minimised the *number*
of items instead, for which largest-first is provably optimal -- so every
instance scored exactly 0, the Agent could at best tie, and nothing in the
toolchain said so. :func:`headroom` is why that cannot ship again.

Four files hold the placeholder problem, and they are the four to replace with
your own (NEXT_STEPS.md in the bundle names them again):

    source/instances/<id>/items.json   one problem instance
    source/checker/check.py            scores one output: {"feasible", "objective"}
    source/references.json             the value each instance is scored against
    package/baseline/solve.py          the program the Agent starts from

Nothing here contacts a network, a scheduler or a model. The output directory
must not exist.

The paths in the generated configuration are absolute, which is not a style
choice. ``scripts/launch_example.py --config <file>`` copies the configuration
into the read-only snapshot it archives, as
``examples/run_configs/caller_config.json`` -- so a relative ``package`` or
source path resolves *inside the snapshot* and the launch refuses with
``task package path not found: .../platform-snapshot-<commit>/examples/run_configs/package``.
Moving the bundle therefore means editing ``package``, ``run_dir`` and
``sources.data.path``, or generating it again at its new place.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import sys

CHECKER = '''"""Score one candidate output for one instance. Replace this with your own.

argv: check.py <instance_dir> <output_file>

Print exactly one JSON object on stdout:

    {"feasible": true, "objective": <number>}   scored
    {"feasible": false, "reason": "<why>"}      not scored; the Host applies
                                                metric.infeasible_score

Here: the output is a list of item indices. It is feasible when the indices are
distinct and in range and their values sum to at least the target, and then the
objective is the sum of the chosen values -- smaller is better, so overshooting
the target costs. references.json holds the exact minimum for each instance.

The candidate never runs in the same unit as this file. Read only the instance
directory and the output file, and never trust the output file's contents.
"""
import json
import sys


def main(argv):
    if len(argv) != 3:
        print(json.dumps({"feasible": False, "reason": "usage: check.py <instance_dir> <output>"}))
        return 0
    try:
        instance = json.load(open(argv[1] + "/items.json"))
    except Exception as error:
        print(json.dumps({"feasible": False, "reason": "instance unreadable: " + type(error).__name__}))
        return 0
    try:
        picked = json.load(open(argv[2]))
    except Exception as error:
        print(json.dumps({"feasible": False, "reason": "no usable output: " + type(error).__name__}))
        return 0
    values = instance["values"]
    if not (isinstance(picked, list) and len(set(picked)) == len(picked)
            and all(type(index) is int and 0 <= index < len(values) for index in picked)):
        print(json.dumps({"feasible": False, "reason": "not a list of distinct valid indices"}))
        return 0
    total = sum(values[index] for index in picked)
    if total < instance["target"]:
        print(json.dumps({"feasible": False, "reason": "sum %d is below the target %d"
                                                       % (total, instance["target"])}))
        return 0
    print(json.dumps({"feasible": True, "objective": total}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
'''

BASELINE = '''"""The program the Agent starts from. Replace this with your own.

argv: solve.py <instance_dir> <output_file>

It gets one instance directory and writes one output file -- here a JSON list of
item indices, at the path given as argv[2], whose name the run configuration
fixes as solver.output. It has a wall-clock limit (solver.time_limit_s) and no
network.

This one takes the largest values first and stops as soon as the target is
reached. That overshoots: the metric is the *sum* of what it picked, so a
tighter combination of smaller items scores better. Every shipped instance has
a strictly better answer than this program finds, which is what makes the
placeholder worth improving.
"""
import json
import sys


def main(argv):
    instance = json.load(open(argv[1] + "/items.json"))
    values = instance["values"]
    order = sorted(range(len(values)), key=lambda index: -values[index])
    picked, total = [], 0
    for index in order:
        if total >= instance["target"]:
            break
        picked.append(index)
        total += values[index]
    json.dump(picked, open(argv[2], "w"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
'''

RUN_SH = '''#!/bin/sh
# The entrypoint the Host runs. argv: <instance_dir> <output_file> [<time_limit_s>]
# Keep this file's name and its two arguments; change what it runs.
set -e
exec python3 "$(dirname "$0")/solve.py" "$1" "$2"
'''

# Twelve instances, four per split. Each is (values, target), chosen so that
# taking the largest values first overshoots -- see headroom(). Small so a whole
# run finishes in minutes; the shape is what matters, and four per split is far
# too few for a held-out mean to mean anything (see NEXT_STEPS.md).
INSTANCES = {
    "dev-1": ([1, 9, 2, 8], 10), "dev-2": ([10, 6, 5], 11),
    "dev-3": ([12, 7, 6, 5], 13), "dev-4": ([6, 6, 6, 20], 17),
    "val-1": ([9, 8, 7, 3], 11), "val-2": ([15, 9, 8, 7], 16),
    "val-3": ([6, 5, 4, 3, 2], 8), "val-4": ([14, 8, 7, 6, 5], 13),
    "test-1": ([20, 11, 10, 9], 21), "test-2": ([11, 10, 4, 3], 12),
    "test-3": ([18, 13, 12, 7], 19), "test-4": ([25, 14, 13, 12], 26),
}
SPLITS = {"dev": ["dev-1", "dev-2", "dev-3", "dev-4"],
          "validation": ["val-1", "val-2", "val-3", "val-4"],
          "test": ["test-1", "test-2", "test-3", "test-4"]}


def optimum(values, target):
    """The exact minimum sum reaching the target. Exhaustive; instances are tiny."""
    best = None
    for size in range(1, len(values) + 1):
        for chosen in itertools.combinations(values, size):
            total = sum(chosen)
            if total >= target and (best is None or total < best):
                best = total
    return best


def greedy(values, target):
    """What the reference program scores: largest first until the target is reached."""
    total = 0
    for value in sorted(values, reverse=True):
        if total >= target:
            break
        total += value
    return total


def headroom():
    """The reference values, and a refusal if the reference program is already optimal.

    A placeholder whose reference program cannot be beaten is not a starting
    point: every score is 0, the best a candidate can do is tie, and no check in
    the toolchain notices. So this computes both numbers and refuses rather than
    writing such a bundle.
    """
    references, gaps = {}, {}
    for name, (values, target) in INSTANCES.items():
        best, reached = optimum(values, target), greedy(values, target)
        if best is None:
            raise ValueError("instance %s: no subset reaches the target" % name)
        gaps[name] = (reached - best) / best
        if gaps[name] <= 0:
            raise ValueError(
                "instance %s: the reference program already scores the optimum (%d), so this"
                " instance has no headroom and a run on it would measure nothing" % (name, best))
        references[name] = best
    return references, gaps

# What each harness needs in agent.driver and agent.env, following the
# committed fragments in examples/config_fragments/agent_<harness>.json.
# ``python3 -m multivac_rsi.harness_engine`` prints the registry these come from, and
# a harness id that is not in it refuses the run on its first line.
HARNESS_SETUP = {
    "claude-code": {
        "driver": {"api_protocol": "messages", "output_limit_parameter": "max_tokens"},
        # A proprietary harness runs only where it is named: installed is not allowed.
        "env": {"RSI_ACCEPTED_PROPRIETARY_HARNESSES": "claude-code",
                "RSI_HARNESS_SETTINGS":
                    '{"skipWebFetchPreflight":true,"permissions":{"deny":["WebSearch"]}}'},
    },
    "codex": {
        "driver": {"api_protocol": "responses", "output_limit_parameter": "max_output_tokens"},
        "env": {"RSI_CODEX_SANDBOX": "danger-full-access", "RSI_CODEX_RESUME": "1"},
    },
    "dsh": {
        "driver": {"api_protocol": "chat_completions", "output_limit_parameter": "max_tokens"},
        # danger-full-access turns off DSH's own interactive permission prompts.
        # It is not a loosening of the platform's boundary: the Agent is inside a
        # unit whose network, mounts and command denylist come from the role
        # policy, and every request to the outside goes through the gate, which
        # is where permission is actually decided. A harness stopping to ask a
        # human it does not have would simply hang. RSI_DSH_FILE_TOOLS=shell is
        # for kernels offering only Landlock ABI 1; use shell_with_read when the
        # Agent needs to read images.
        "env": {"DSH_PERMISSION_MODE": "danger-full-access", "RSI_DSH_FILE_TOOLS": "shell"},
    },
    "opencode": {"driver": {"api_protocol": "chat_completions",
                            "output_limit_parameter": "max_tokens"}, "env": {}},
    "pi": {"driver": {"api_protocol": "chat_completions",
                      "output_limit_parameter": "max_tokens"}, "env": {}},
}

ROLE = {"network": "none", "egress_whitelist": [], "max_gpu": 0, "gpu_types": [],
        "ro_mounts": [], "rw_mounts": [], "secret_names": [], "allow_session": False,
        "command_denylist": [], "gpu_pool": None, "idle_gpu_release_s": None}
DENYLIST = ["^ssh\\b", "^scp\\b", "^sftp\\b", "^mount\\b", "^sudo\\b"]

BRIEF = """# {title}

Read `.rsi/inventory.json` first: it says where your program is, where you may
write, and how to submit.

You improve one program. It is given one problem instance directory and writes
one output file; a checker that is not yours scores the output. Lower is
better: one instance scores `(objective - reference) / |reference|`, the gap
between the objective the checker reports and the best known value for that
instance, and the split's score is the mean of those. Zero means you matched
the best known value; a negative score means you beat it.

The instances in `dev/instances` and the checker in `dev/checker` are yours to
run as often as you like. The instances your submissions are scored on, and the
ones the final evaluation uses, are not in your workspace.

Submit with:

    multivac-rsi eval submit-attempt --kind solver_program --path solver --async

Then read the feedback and change the program. A complete run needs the
reference program evaluated, at least {min_attempts} of your own attempts, and
one candidate selected.
"""

PROTOCOL = """# Protocol

- The candidate is the directory `solver/`. Its entrypoint is `solver/run.sh`,
  called as `run.sh <instance_dir> <output_file>`. Keep that name and shape.
- One instance at a time, in a unit of its own, with no network and a wall-clock
  limit. A program that overruns the limit scores as infeasible.
- `multivac-rsi eval task-view` is the task as the Host projects it; `multivac-rsi eval
  last-result` is the feedback from your most recent attempt.
- What you may say about a submission is checked: give a `rationale` and name
  the `changed_surface`.
- Nothing you write outside `solver/` and `scratch/` is kept.
"""

NEXT_STEPS = """# What to do with this bundle

It runs as it stands, on a placeholder problem. Check it first, then replace the
problem.

One thing to know before you move anything: the paths in `run_config.json` are
**absolute** — `package`, and `task_setup.options.sources.<name>.path`. Copying
this directory to try a variant therefore gives you a copy whose configuration
still points at the original, and every check you then run measures the original
while appearing to measure the copy. After a copy, rewrite those two fields
(that is also why `launch_example --config` refuses a relative `package`).

## 1. Check it

    cd {repo}
    export PYTHONPATH=src
    python3 -m multivac_rsi.run_config {bundle}/run_config.json --check
    python3 -m multivac_rsi.run_config {bundle}/run_config.json --check-plugins

`--check` validates the configuration and the task package and imports nothing.
`--check-plugins` also imports the task-setup and evaluation plugins and checks
their arguments. Neither leases anything, calls a model or writes a run
directory. Passing them does not prove a run will start.

## 2. Point it at a model

`run_config.json` has `agent.driver`: `base_url`, `model`, and `api_key_env` --
the *name* of the environment variable holding the key, never the key. Export
that variable in the shell you launch from.

## 3. Replace the placeholder problem

| File | What it is | What yours must do |
|---|---|---|
| `source/instances/<id>/items.json` | one instance | any files you like, any names; the program is given the **directory** as its first argument |
| `source/checker/check.py` | the checker | print **one** JSON object on stdout: `{{"feasible": true, "objective": <number>}}`, or `{{"feasible": false, "reason": "…"}}`. Nothing else is read |
| `source/references.json` | one number per instance id | the **best known** value for that instance — what this run's metric compares against. Not your program's own output: a reference equal to it scores 0 and the Agent can only tie |
| `package/baseline/solve.py` | the program the Agent starts from | read the instance directory (argv[1]), write the output file at argv[2]. Its name is fixed by `solver.output` in `run_config.json` (here `picked.json`) and capped by `max_output_mb`. Renaming it means editing that one field and nothing else — no other generated file names the output |
| `…evaluation.options.checker_only` | instance-relative globs only the checker may read | **declare every per-instance answer file here.** Nothing else hides it — see below |

**If an instance directory holds the answer, declare it checker_only.** This
placeholder is an optimisation problem: there is no answer to hide, so the list
is empty, and reading that as "instances have no private part" is the single
most expensive mistake you can make here. For any task with a per-instance
answer — a label, an expected output, a key — list
`task_setup.options.evaluation.options.checker_only` as instance-relative globs
(`answer.json`, `**/answer.json`). The Host then stages a copy of the instance
without those files for the solver lease *and* for the Agent's `dev` split,
keeps the whole directory for the checker, and runs a re-check afterwards that
**cannot catch a glob that misses a nested copy of the same file** (it applies
the predicate that already dropped the files; 99 measured layout and glob
combinations produced its refusal zero times). So give each file a pattern per
depth: `answer.json` **and** `**/answer.json` — fnmatch's `**/` needs a slash in
the path, so alone it lets the top-level file through. Leave it empty and
every file in the instance directory is readable by the candidate program: the
task is then solvable by opening the answer, the scores look excellent, and
nothing in any output says why. `check_task_bundle.py` runs the reference
program against the same filtered copy, and reports the answer-shaped files
still readable after your globs — per instance, of every split. It also refuses
an instance that holds a **symlink**: the Host copies an instance with
`shutil.copytree(symlinks=False)`, and a link to a directory then delivers that
tree under paths nothing reading the source can see, a link to a `checker_only`
file carries its bytes past the glob written for the target, a link out of the
instance carries a foreign file's bytes in, and a broken one makes the copy
raise. A link to an ordinary file inside the instance behaves and is refused
anyway, as a second readable path every glob would have to cover. Use real files
and real directories — and if a large input is shared across instances, put it
in the bundle's own data directory, or configure `checksums` (which this
generator does not write) so the platform's own link refusal applies.

The metric is `relative_gap`, minimising: one instance scores
`(objective - reference) / max(|reference|, scale_floor)`, capped at
`infeasible_score`, and the target's score is the mean over the split. So the
reference must be non-zero to mean anything, and an objective that can
legitimately be 0 wants `ratio` or `objective` instead — `ratio` refuses a zero
reference outright. The four modes are listed in the skill's
task-and-evaluation reference.

**Do not pair `score: objective` with `objective: maximize` yet.** Per-instance
scores are then higher-is-better, but the evaluation plugin declares the
metric's direction as `minimize` whatever the configuration says, and the broker
picks the winning attempt with `min()` — so the run selects the *worst*
candidate it measured. It is a platform defect, not something a configuration
can fix; express the task as a minimisation (negate in the checker, or score
`relative_gap` against a best-known reference). `check_task_bundle.py` refuses
the combination.

Check the references **per instance**, not on the mean. A mean comfortably
above zero hides individual instances whose reference is exactly what your own
program achieves, and on those the best any attempt can do is tie — so they
dilute every comparison the run makes while looking like ordinary instances.
`check_task_bundle.py` prints the per-instance map and flags the ones at zero.

Then fix the three lists in `run_config.json` under
`task_setup.options.evaluation.options.splits` so every instance id you created
appears in exactly one split, and re-run step 1. An id in two splits is
refused; an id with no reference value is refused. That field is **either** the
mapping written here **or** a string naming a file under `source/` (a
`splits.json`) — one or the other, not both, and the string form is what keeps
the split assignment under the source digests. `check_task_bundle.py` reads
both forms, and prints which one it read as `splits_from`.

`dev` has to be drawn from the same distribution as the other two. It is the
only split the Agent can run itself, so it is where every idea it has comes
from; instances that are easier, smaller or differently shaped than the scored
ones train it to improve something you are not measuring. The split sizes need
not match.

**Bring more instances than this ships.** Four per split keeps the placeholder
fast; it is far too few for the mean of a held-out split to distinguish anything.
Aim for enough that the spread of your metric across instances is small beside
the difference you would act on — the platform's own solver tasks use dozens,
and the user manual quotes the measured spreads for two of them. Two knobs
follow from the count, and nothing checks either: evaluation concurrency, which
is `task_setup.options.evaluation.options.shards` (an integer 1–64, default 1,
each shard a lease of its own), and the budget — raising the count multiplies
the work in every evaluation, so revisit `task_spec.json`'s `wall_s` and
`lease_count`, and `solver.time_limit_s` if your instances grew.

Edit `package/opening_brief.md` so it describes your problem: it is the first
part of what the Agent reads (the package's own brief always is, unless
`agent.package_brief` is set to false; anything listed in
`task_setup.options.agent.brief` is appended after it). A brief about someone
else's problem is the fastest way to waste a run. **Read its scoring paragraph
too, not only the problem description**: it states the metric in words, so if
you change `metric` away from `relative_gap` and leave that paragraph alone,
the Agent optimises against a rule the Host is not using.

## 4. Launch

This bundle was generated for the **{backend}** backend.{starts}

    export RSI_DRIVER_KEY=...        # the variable agent.driver.api_key_env names
    python3 scripts/launch_example.py --config {bundle}/run_config.json {task_id}-001 --check-only
    python3 scripts/launch_example.py --config {bundle}/run_config.json {task_id}-001

`launch_example.py` archives the committed HEAD of the checkout as a read-only
snapshot and runs the controller from that, so commit before you launch:
uncommitted edits to the checkout do not reach the run. Edits to *this bundle*
do, because the bundle is outside the checkout.

It needs a site profile at `~/.config/multivac-rsi/site.json`; without one it refuses
and prints where to put it. This bundle references no `{{site:NAME}}` value, so a
profile with only the required fields is enough -- `schema_version`,
`control_host`, `snapshots_root`, `runs_root`, `records_root`, `python`,
`tmp_root`. The refusal also offers `touch ~/.config/multivac-rsi/no-site-profile` as
a third way out; that satisfies the leak check, not this launcher, which reads
only whether a profile was found.

The paths in `run_config.json` are absolute on purpose: `--config` copies the
configuration into the snapshot, where a relative one would resolve against
`examples/run_configs/`. If you move the bundle, edit `package`, `run_dir` and
`sources.data.path`.

Watch it with `python3 -m multivac_rsi.runs`, and read
`<run_dir>/control/monitor_result.json` when it ends.

Run directory for this bundle: `{run_dir}`
"""


def write(path: Path, text: str, *, executable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    if executable:
        path.chmod(0o755)


def document(path: Path, payload) -> None:
    write(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def roles() -> dict:
    table = {name: dict(ROLE) for name in
             ("agent", "worker", "infer", "env", "train", "deploy", "heval", "judge")}
    table["agent"]["network"] = "open"          # the Agent dials back to the Gate and the Driver proxy
    table["worker"]["allow_session"] = True
    table["worker"]["command_denylist"] = list(DENYLIST)
    return table


def agent_section(task_id, harness, *, backend, base_url, model, api_key_env, worker_image,
                  advertise_host, repo):
    """The Agent's half of the run configuration.

    ``local`` runs the Agent beside the controller. That passes every check and
    **cannot start**: the ``configured`` task setup refuses
    ``local_process`` with ``worker_ready task setup requires compute_worker
    transport``, and with ``compute_worker`` the local backend refuses again
    with ``compute backend has no Host shared mount capability`` -- only
    ``docker`` and cluster backend plugins offer the Host-visible mount a configured setup
    seeds the Agent's workspace in. So ``local`` is for checking a bundle, and a
    first real run wants ``docker``.
    """
    agent = {
        "transport": "local_process" if backend == "local" else "compute_worker",
        "harness": harness,
        "timeout_s": 7200,
        "session_id": task_id,
        "driver": {"kind": "openai_compatible", "base_url": base_url, "model": model,
                   "api_key_env": api_key_env, "timeout_s": 7200,
                   **HARNESS_SETUP[harness]["driver"]},
        "env": {"NO_PROXY": "localhost,127.0.0.1", "RSI_MAX_TOKENS": "32768",
                **HARNESS_SETUP[harness]["env"]},
        # A harness that exports a native trace gets native_trace "required" by
        # default, and a run whose trace cannot be retrieved then ends with
        # stop_reason "evidence_capture_error" -- after the Agent has worked.
        # On a first run, where the retrieval path itself is unproven, that
        # trades the whole run for an audit artefact. Set it back to "required"
        # once a run of yours has retained one, which the trajectory's
        # native_trace_retained event reports.
        "evidence": {"native_trace": "optional", "native_checkpoint": "disabled",
                     "max_bytes": 33554432},
    }
    if backend == "local":
        return agent
    agent["python"] = "python3"
    agent["worker"] = {
        "image": worker_image,
        "resources": {"cpu": 2, "mem_gb": 8, "disk_gb": 20},
        # Not /workspace, which is the obvious choice and does not work on the
        # docker backend: it runs the unit as root with --cap-drop ALL, so root
        # has no CAP_DAC_OVERRIDE, and /workspace in the agent-runner image is
        # owned by a non-root user with mode 0755. Staging then fails with
        # "mkdir: cannot create directory '/workspace/.rsi': Permission denied"
        # before the Agent's first turn. A directory under /tmp (mode 1777) is
        # writable whatever the image's ownership is.
        "workdir": "/tmp/agent",
        "tool_gate_transport": "unix_relay",
        # The worker runs the controller's own snapshot source rather than a
        # wheel baked into the image, so the two cannot disagree about which
        # platform version is running.
        "runtime_source_root": str(repo),
        # A loopback advertise address is refused: the worker dials this from
        # inside its own network namespace, where 127.0.0.1 is itself.
        "gate": {"listen": "tcp://0.0.0.0:0", "advertise_host": advertise_host},
    }
    agent["driver_transport"] = {
        "kind": "budgeted_proxy", "bounds_plugin": "declared-api-limits",
        "options": {"max_output_tokens": 32768},
        "listen_host": "0.0.0.0", "advertise_host": advertise_host, "port": 0,
    }
    return agent


def build(output: Path, repo: Path, task_id: str, title: str, *, base_url: str, model: str,
          api_key_env: str, harness: str, min_attempts: int, max_attempts: int,
          time_limit_s: int, runs_root: Path, backend: str, worker_image: str,
          advertise_host: str) -> None:
    package, source = output / "package", output / "source"
    references, gaps = headroom()

    for name, (values, target) in INSTANCES.items():
        document(source / "instances" / name / "items.json", {"values": values, "target": target})
    write(source / "checker" / "check.py", CHECKER)
    document(source / "references.json", references)

    write(package / "baseline" / "solve.py", BASELINE)
    write(package / "baseline" / "run.sh", RUN_SH, executable=True)
    write(package / "opening_brief.md", BRIEF.format(title=title, min_attempts=min_attempts))
    write(package / "agent_protocol.md", PROTOCOL)

    document(package / "manifest.json", {
        "schema_version": "1.0.0",
        "package_id": task_id,
        "package_kind": "task",
        "task_spec": "task_spec.json",
        "opening_brief": "opening_brief.md",
        "target_scope": "targets.json",
        "score_backend": "solver_checker",
        "evaluation_config": "evaluation.json",
        "monitor_rules": "monitor_rules.json",
        "readable_files": [".rsi/inventory.json"],
        "harness_model": "platform-owned",
        "target_model": "solver-program",
    })
    document(package / "targets.json", {
        "mode": "fixed", "fixed_ids": [task_id],
        "target_model": "solver-program", "harness_model": "platform-owned",
        "target_locked": True,
    })
    document(package / "monitor_rules.json", {
        "required_submission_fields": ["rationale", "changed_surface"],
        "forbid_eval_path_leak": True,
        "extra_forbid_patterns": ["private_instance_results", "solver_checker/splits"],
    })
    document(package / "evaluation.json", {
        "schema_version": "multivac_rsi.evaluation_config.v1",
        "config_id": task_id,
        "benchmark": title,
        "ownership": "agent_owned",
        "baseline": {"required": True, "comparison": "matched_reference_solver",
                     "metric": "mean_gap", "reference_id": "reference-solver"},
        "targets": [{
            "id": "main",
            "modality": "program",
            "adapter": "solver_checker",
            "suite": title,
            "split": "validation",
            "candidate_kind": "solver_program",
            "feedback": "aggregate",
            "metrics": [{"id": "mean_gap", "direction": "minimize", "minimum_delta": 0.0},
                        {"id": "feasible_rate", "direction": "maximize", "public": True}],
            "stop": {"mode": "attempts", "min_attempts": min_attempts, "max_attempts": max_attempts},
            "resources": {"gpu": 0, "max_concurrent_gpus": 0},
            "backend_api_version": "multivac_rsi.evaluation_backend.v1",
            "execution_mode": "async",
            "required_capabilities": ["asynchronous"],
        }],
    })
    document(package / "task_spec.json", {
        "task_id": task_id,
        "run_id": task_id,
        "goal": title + ". Improve the program in solver/; a fixed checker scores its output.",
        "domain": "optimization",
        "feedback": "aggregate",
        "compute_mode": "interactive_worker",
        "budget": {"wall_s": 7200, "gpu_s": 0, "llm_tokens": None, "lease_count": 60,
                   "max_concurrent_leases": 2, "max_gpu_per_lease": 0, "max_concurrent_gpus": 0,
                   "max_cpu_per_lease": 4},
        "roles": roles(),
        "agent_requestable": ["worker"],
        "fixed_recipe_cmd": [],
        "default_image": "local-process",
        "isolation_label": "dev-open",
        "hidden": {"heval_ref": "", "holdout_registry_ref": "", "seeds": [0],
                   "condition_label": "", "audit_rules_ref": ""},
        "extra": {
            "budget_ceilings": ["gpu_s", "max_gpu_per_lease", "max_concurrent_gpus"],
            "iteration_stop": {"mode": "attempts", "min_attempts": min_attempts,
                               "max_attempts": max_attempts},
            "solver_surface": "solver/",
            "candidate_kind": "solver_program",
        },
    })

    # workspace_root is the run directory itself, not a folder inside it: the
    # backend creates one direct child of it per worker lease, and
    # resolve_submission_workspace requires that child to be a direct child of
    # the run directory. A nested workspace_root refuses the run with
    # "evaluation workspace must be a separate direct run child".
    docker_options = {"workspace_root": "{run_dir}"}
    compute = ({"backend": "local", "options": {"root": "{run_dir}/units"}} if backend == "local"
               else {"backend": "docker", "options": dict(docker_options)})
    evaluator_compute = ({"backend": "local", "options": {"root": "{run_dir}/eval_units"}}
                         if backend == "local"
                         else {"backend": "docker", "options": dict(docker_options)})
    document(output / "run_config.json", {
        "schema_version": "multivac_rsi.run_config.v1",
        "package": str(package),
        "run_dir": str(runs_root / task_id),
        "compute": compute,
        "agent": agent_section(task_id, harness, backend=backend, base_url=base_url, model=model,
                               api_key_env=api_key_env, worker_image=worker_image,
                               advertise_host=advertise_host, repo=repo),
        "plugins": {"compute": [], "adapters": []},
        "task_setup": {"plugin": "configured", "options": {
            "evaluation": {"plugin": "solver-checker", "options": {
                "evaluator_compute": evaluator_compute,
                # On the local backend the image is only a label: the configured
                # interpreter runs the work. A real backend pulls it, so it is
                # digest-pinned here too -- the plugin refuses a floating tag at
                # prepare time, before it leases anything.
                "image": worker_image,
                "source": "data",
                "suite": title,
                # Inline splits: every instance id appears in exactly one.
                "splits": SPLITS,
                # This is the one line that lets a candidate reach the network
                # while it is being scored, so it is false only because neither
                # supported backend can satisfy it: the plugin wants
                # capabilities().protected_runtime AND NetworkMode.NONE, and
                # protected_runtime is declared only by isolated cluster backend plugins
                # (local declares network_modes={OPEN} as well). With it true on
                # local or docker the run refuses at prepare time with
                # "solver-checker requires protected offline execution". Set it
                # to true the moment your backend honestly declares both.
                "require_offline": False,
                "solver": {"argv": ["sh", "{solver}/run.sh", "{instance}", "{output}"],
                           "time_limit_s": time_limit_s, "grace_s": 30,
                           "output": "picked.json", "cpu": 1, "mem_gb": 2, "disk_gb": 2},
                "checker": {"argv": ["python3", "{checker}/check.py", "{instance}", "{output}"],
                            "timeout_s": 120, "cpu": 1, "mem_gb": 2},
                "metric": {"id": "mean_gap", "objective": "minimize", "score": "relative_gap",
                           "infeasible_score": 2.0},
                "reference_id": "reference-solver",
                "max_candidate_mb": 16,
                "max_output_mb": 4,
            }},
            "sources": {"data": {"path": str(source)}},
            "agent": {
                "brief": ["package:agent_protocol.md"],
                "inventory": {"candidate_kind": "solver_program", "source": "solver",
                              "scratch": "scratch",
                              "submission": "multivac-rsi eval submit-attempt --kind solver_program"
                                            " --path solver --async"},
            },
            "workspace": {
                "seed": [{"from": "package:baseline", "to": "solver", "mode": "777",
                          "file_mode": "666"}],
                "writable": ["scratch"],
            },
            "references": {"reference-solver": {"from": "package:baseline", "as": "solver"}},
            "final": {
                "candidates": ["reference-solver", "selected"],
                "target": {"split": "test"},
                "report": {"scope": "program improvement on held-out instances;"
                                    " checker, instances and reference values fixed"},
            },
        }},
    })

    starts = ("""

**How far each backend has been seen to get**, measured, so you know what to
expect before you spend a budget.

| Backend | Gets to |
|---|---|
| `local` | every check passes, the controller then refuses. `worker_ready task setup requires compute_worker transport` with `local_process`; switch the transport and the next refusal is `compute backend has no Host shared mount capability`, because only `docker` and cluster backend plugins implement the Host-visible mount a configured task setup seeds the workspace in |
| `docker` | the run starts, the Agent's session runs real turns, the reference program is frozen and executed in a unit of its own, and the evaluation then fails with `solver lease could not clear an instance`. The docker backend runs a unit as root with `--cap-drop ALL`, so root has no `CAP_DAC_OVERRIDE` and cannot remove the files `docker cp` placed with the host's ownership. No configuration here fixes that |
| cluster backend plugin | complete multi-unit runs with protected offline isolation |

So a **complete** run of this route wants a cluster backend plugin, or a backend of your own that
implements `host_mount_path` / `agent_mount_path`, declares `protected_runtime`
with `NetworkMode.NONE`, and handles Host-copied files without needing
`CAP_DAC_OVERRIDE`. `docker` is still the right place to see the loop move.""")
    write(output / "NEXT_STEPS.md", NEXT_STEPS.format(
        repo=repo, bundle=output, task_id=task_id, run_dir=runs_root / task_id,
        backend=backend, starts=starts))
    return gaps


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", required=True, type=Path,
                        help="bundle directory to write; must not exist")
    parser.add_argument("--repo", required=True, type=Path,
                        help="the Multivac-RSI checkout the commands in NEXT_STEPS.md run from")
    parser.add_argument("--task-id", default="my-cpu-task",
                        help="lower-case id, used as package id, run id and session id")
    parser.add_argument("--title", default=None, help="one line naming the problem")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1",
                        help="the Agent model's OpenAI-compatible base URL")
    parser.add_argument("--model", default="REPLACE_WITH_YOUR_MODEL")
    parser.add_argument("--api-key-env", default="RSI_DRIVER_KEY",
                        help="name of the environment variable holding the key, never the key")
    parser.add_argument("--harness", default="dsh", choices=sorted(HARNESS_SETUP),
                        help="python3 -m multivac_rsi.harness_engine lists what each one needs")
    parser.add_argument("--min-attempts", type=int, default=2)
    parser.add_argument("--max-attempts", type=int, default=6)
    parser.add_argument("--time-limit-s", type=int, default=30,
                        help="wall-clock limit for one instance")
    parser.add_argument("--backend", default="local", choices=("local", "docker"),
                        help="local: the bundle passes every check and cannot start"
                             " (see NEXT_STEPS.md). docker: it can start, and then needs"
                             " --worker-image and --advertise-host")
    parser.add_argument("--worker-image", default=None,
                        help="digest-pinned image for the Agent worker and the evaluation units;"
                             " required with --backend docker")
    parser.add_argument("--advertise-host", default=None,
                        help="an address the worker can dial back on; required with"
                             " --backend docker, and never a loopback address")
    parser.add_argument("--runs-root", default=None, type=Path,
                        help="where the run directory goes; default <output>/runs."
                             " Point it at the site profile's runs_root so one console"
                             " sees this run beside the others")
    args = parser.parse_args(argv)

    output = args.output.resolve()
    if output.exists():
        print("refusing to write into " + str(output) + ": it already exists", file=sys.stderr)
        return 2
    if not (args.repo / "src" / "multivac_rsi").is_dir():
        print("--repo " + str(args.repo) + " is not a Multivac-RSI checkout"
              " (no src/multivac_rsi)", file=sys.stderr)
        return 2
    if args.task_id != args.task_id.lower().strip() or not args.task_id:
        print("--task-id must be lower case with no surrounding space", file=sys.stderr)
        return 2
    if args.min_attempts < 1 or args.max_attempts < args.min_attempts:
        print("--max-attempts must be at least --min-attempts, which is at least 1", file=sys.stderr)
        return 2
    worker_image = args.worker_image or ("local-process@sha256:" + "0" * 64)
    if "@sha256:" not in worker_image:
        print("--worker-image must be digest-pinned (name@sha256:<64 hex>): the evaluation"
              " plugin refuses a floating tag before it leases anything", file=sys.stderr)
        return 2
    advertise_host = args.advertise_host or ""
    if args.backend == "docker":
        if not args.worker_image or not advertise_host:
            print("--backend docker needs --worker-image and --advertise-host; an image the"
                  " daemon can run and carries the harness binary, and an address the worker"
                  " can dial back on", file=sys.stderr)
            return 2
        if advertise_host.startswith("127.") or advertise_host in {"localhost", "::1"}:
            print("--advertise-host must not be a loopback address: the worker dials it from"
                  " inside its own namespace, where loopback is itself", file=sys.stderr)
            return 2

    runs_root = (args.runs_root.resolve() if args.runs_root else output / "runs")
    try:
        headroom()
    except ValueError as error:
        print("refusing to write a bundle: " + str(error), file=sys.stderr)
        return 2
    gaps = build(output, args.repo.resolve(), args.task_id,
                 args.title or ("Placeholder CPU optimisation task: " + args.task_id),
                 base_url=args.base_url, model=args.model, api_key_env=args.api_key_env,
                 harness=args.harness, min_attempts=args.min_attempts,
                 max_attempts=args.max_attempts, time_limit_s=args.time_limit_s,
                 runs_root=runs_root, backend=args.backend, worker_image=worker_image,
                 advertise_host=advertise_host)
    print(json.dumps({"bundle": str(output), "run_config": str(output / "run_config.json"),
                      "package": str(output / "package"), "source": str(output / "source"),
                      "run_dir": str(runs_root / args.task_id), "backend": args.backend,
                      # What this backend has been *seen* to reach, not what it
                      # is meant to reach. NEXT_STEPS.md has the refusal text.
                      "observed_ceiling": {
                          "local": "checks pass; the controller refuses to start",
                          "docker": "starts and the Agent works; the evaluation"
                                    " fails clearing an instance",
                      }[args.backend],
                      "instances": sum(len(ids) for ids in SPLITS.values()),
                      # What the reference program leaves on the table, per
                      # split: the placeholder problem is only worth running
                      # because these are above zero.
                      "reference_headroom": {
                          split: round(sum(gaps[name] for name in ids) / len(ids), 6)
                          for split, ids in sorted(SPLITS.items())},
                      "next": str(output / "NEXT_STEPS.md")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
