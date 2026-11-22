"""The external harness entry: submit a run config, ask how it is doing, fetch what it made.

An ordinary harness outside the platform breaks a hard problem down into a run
configuration, hands it in, and later collects one result file and one
artifact. Three commands, all thin over what already exists::

    python -m multivac_rsi.inbound submit --config FILE|- [--run-id ID] [--patch NAME ...]
                                     [--budget FIELD=VALUE ...] [--deadline SECONDS|ISO8601]
                                     [--check-only] [--site PROFILE]
    python -m multivac_rsi.inbound status RUN_ID [--site PROFILE]
    python -m multivac_rsi.inbound fetch RUN_ID DEST_DIR [--site PROFILE]
    python -m multivac_rsi.inbound result RUN_DIR [--out FILE]

``submit`` is ``launch_example.py --config`` (bound, site-resolved and
``--check-plugins``-checked exactly like an example) through
``multivac_rsi.run_control.launch``; the controller it starts is already detached, so
submit returns the run id once the launch has been recorded. ``--budget`` and
``--deadline`` may only **tighten** what the config (and its task package)
already allow: they are written into ``task_setup.options.overrides.budget``,
a field raised above its current value is refused. A deadline sets
``wall_s = min(current, deadline)`` and ``overrides.final_reserve_s`` to
``max(multivac_rsi.spec.finalization_reserve_s(deadline), final need)``: the Agent
session's budget deadline comes that much earlier, so the final evaluation --
of the Agent's selection, or of the hand-over when the budget ended the session
-- runs inside the deadline and inside the budget. ``submit`` warns when a
tightened budget leaves less than the config's own final evaluation needs. A layer
stack's lower layers inherit it: ``multivac_rsi.child_runs`` bounds each child's
``wall_s`` by the parent's remaining wall minus the same reserve.

``status`` reads the controller record and the run's own facts; ``fetch`` copies
the run's ``control/result.json`` (``multivac_rsi.run_result``) and the final
candidate -- and, for a layer stack, the selected strategy -- into a directory
of the caller's, and checks the copied candidate against its recorded digest.
``result`` derives the result file for any run directory without writing into
it, which is how runs that ended before the file existed are read.

Every command prints one JSON object on stdout.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import secrets
import shutil
import sys
import tempfile
import time
from dataclasses import MISSING, fields
from pathlib import Path

from multivac_rsi import run_control
from multivac_rsi.run_result import RESULT_FILE, derive_result, read_result

SUBMIT_SCHEMA = "multivac_rsi.inbound_submit.v1"
#: Written beside launch.json when a submit was recorded.
SUBMIT_RECORD = "inbound_submit.json"


class InboundError(RuntimeError):
    """A submit, status or fetch that was refused, with the reason."""


# ---- budget and deadline: tighten only ---------------------------------------
def parse_deadline(value: str, now: float | None = None) -> float:
    """Seconds of wall time from now: a number of seconds, or an ISO-8601 instant."""
    now = time.time() if now is None else now
    try:
        seconds = float(value)
    except ValueError:
        try:
            moment = datetime.datetime.fromisoformat(value)
        except ValueError:
            raise InboundError(f"a deadline is seconds or an ISO-8601 time, not {value!r}") from None
        if moment.tzinfo is None:
            moment = moment.astimezone()
        seconds = moment.timestamp() - now
    if not seconds > 0:
        raise InboundError("the deadline has already passed")
    return float(seconds)


def parse_budget(items) -> dict:
    """``FIELD=VALUE`` pairs over the run budget's own fields."""
    from multivac_rsi.spec import BudgetSpec
    known = {f.name for f in fields(BudgetSpec)}
    out = {}
    for item in items or ():
        name, sep, raw = str(item).partition("=")
        if not sep or name not in known:
            raise InboundError(f"--budget takes FIELD=VALUE with FIELD one of {sorted(known)}; got {item!r}")
        try:
            value = float(raw)
        except ValueError:
            raise InboundError(f"--budget {name} needs a number, not {raw!r}") from None
        if value < 0:
            raise InboundError(f"--budget {name} cannot be negative")
        out[name] = int(value) if value.is_integer() else value
    return out


def _package_budget(config: dict, examples_dir: Path) -> dict:
    """The task package's budget, when the package can be found from the config."""
    package = config.get("package")
    if not isinstance(package, str) or "{" in package:
        return {}
    root = Path(package) if Path(package).is_absolute() else (examples_dir / package)
    try:
        spec = json.loads((root / "task_spec.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    budget = spec.get("budget") if isinstance(spec, dict) else None
    return dict(budget) if isinstance(budget, dict) else {}


def tighten(config: dict, *, budget: dict | None = None, deadline_s: float | None = None,
            examples_dir: Path | None = None, site: dict | None = None) -> tuple[dict, dict]:
    """The config with the caller's budget and deadline applied, and what changed.

    A value is compared with what the run would otherwise get: the config's own
    ``overrides.budget`` field, else the task package's, else the budget
    default. Lower is tighter (``None`` is uncapped for ``llm_tokens`` and
    ``max_cpu_per_lease``), as ``multivac_rsi.spec.budget_tightens`` judges it
    (the rule ``multivac_rsi.task_setups.configured`` applies to declared ceilings).
    """
    from multivac_rsi.spec import BudgetSpec, budget_tightens
    budget = dict(budget or {})
    if not budget and deadline_s is None:
        return config, {}
    out = json.loads(json.dumps(config))
    options = out.setdefault("task_setup", {}).setdefault("options", {})
    if not isinstance(options, dict):
        raise InboundError("this config has no task_setup.options to carry a budget")
    overrides = options.setdefault("overrides", {}).setdefault("budget", {})
    current = {**_package_budget(config, examples_dir or run_control.REPO / "examples" / "run_configs"),
               **overrides}
    defaults = {f.name: f.default for f in fields(BudgetSpec) if f.default is not MISSING}
    changes = {}

    def now_value(name):
        if name in current:
            return current[name]
        if name in defaults:
            return defaults[name]
        raise InboundError(f"cannot tell what {name} this run would otherwise get, so it cannot be "
                           "shown to be a tightening; set it in the config")

    for name, asked in budget.items():
        allowed = now_value(name)
        if not budget_tightens(name, asked, allowed):
            raise InboundError(f"--budget may only tighten: {name} is {allowed!r} and {asked!r} would raise it")
        overrides[name] = asked
        changes[name] = {"from": allowed, "to": asked}
    if deadline_s is not None:
        # The deadline is the run's whole wall budget. The Agent session's own
        # budget deadline comes ``final_reserve_s`` earlier, so the fixed final
        # protocol -- of the Agent's selection, or of the hand-over when the
        # budget ended the session -- still has budget to measure in.
        from multivac_rsi.spec import finalization_reserve_s
        need = final_evaluation_need_s(out, split_sizes(out, site)) or 0.0
        reserve = max(finalization_reserve_s(deadline_s), min(need, float(deadline_s) / 2.0))
        allowed = budget.get("wall_s", now_value("wall_s"))
        wall = int(deadline_s)
        if wall < float(allowed):
            overrides["wall_s"] = wall
            changes["wall_s"] = {"from": allowed, "to": wall, "by": "deadline"}
        else:
            changes.setdefault("wall_s", {"from": allowed, "to": allowed,
                                          "by": "deadline (already tighter than the deadline)"})
        held = options.get("overrides", {}).get("final_reserve_s")
        if not isinstance(held, (int, float)) or isinstance(held, bool) or held < reserve:
            options["overrides"]["final_reserve_s"] = int(reserve)
            changes["final_reserve_s"] = {"from": held, "to": int(reserve), "by": "deadline"}
    return out, changes


#: Wall allowed per evaluation for its leases to be provisioned and its
#: checker to run, beside the solver time (epfl6: about 35 s per lease, two
#: leases per shard, and a checker under a minute). The default only: a run
#: sets ``task_setup.options.overrides.evaluation_overhead_s`` and a task
#: package its spec's ``extra`` of that name (``multivac_rsi.evaluation_timing``).
from multivac_rsi.evaluation_timing import EVALUATION_OVERHEAD_S


def split_sizes(config: dict, site: dict | None) -> dict | None:
    """Instances per split of the config's evaluation source, where its ``splits`` file can be read.

    The source path may carry ``{site:NAME}``, so only a caller with the site
    profile can tell; anything unreadable is None and the estimate falls back
    to one round per shard.
    """
    from multivac_rsi.site_profile import bind_values
    options = ((config.get("task_setup") or {}).get("options") or {}) if isinstance(config, dict) else {}
    evaluation = ((options.get("evaluation") or {}).get("options") or {})
    source = (options.get("sources") or {}).get(evaluation.get("source"))
    if site is None or not isinstance(source, dict) or not isinstance(source.get("path"), str):
        return None
    try:
        root = Path(json.loads(bind_values(json.dumps(source["path"]), site)))
        splits = json.loads((root / str(evaluation.get("splits") or "splits.json")).read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not isinstance(splits, dict):
        return None
    return {name: len(ids) for name, ids in splits.items() if isinstance(ids, list)}


def final_evaluation_need_s(config: dict, split_sizes: dict | None = None) -> float | None:
    """Wall the Host needs after the Agent session ends, where the config says enough to tell.

    That is one Gate evaluation still running when the session ends (the Host
    lets it finish), then each final candidate (``final.candidates``, measured
    in turn). Each evaluation runs its split on ``shards`` leases, so a shard
    solves ``ceil(instances / shards)`` instances in turn at the solver's
    ``time_limit_s + grace_s``, plus the evaluation overhead
    (``multivac_rsi.evaluation_timing.evaluation_overhead_s``: the run's override,
    else the task package's, else :data:`EVALUATION_OVERHEAD_S`). Without
    split sizes a shard is counted as one instance. inb-e4-epfl6-20261112c
    needed 16 + 3 + 19 min of the 30 it had. Configs whose evaluation declares
    no solver time say nothing to estimate from: None.
    """
    options = ((config.get("task_setup") or {}).get("options") or {}) if isinstance(config, dict) else {}
    final = options.get("final")
    if not isinstance(final, dict):
        return None
    evaluation = ((options.get("evaluation") or {}).get("options") or {})
    solver = evaluation.get("solver") or {}
    limit = solver.get("time_limit_s")
    if not isinstance(limit, (int, float)) or isinstance(limit, bool):
        return None
    grace = solver.get("grace_s") if isinstance(solver.get("grace_s"), (int, float)) else 0
    shards = evaluation.get("shards") if isinstance(evaluation.get("shards"), int) and evaluation["shards"] > 0 else 1
    split = ((final.get("target") or {}).get("split")) or "test"
    instances = (split_sizes or {}).get(split)
    rounds = math.ceil(instances / shards) if isinstance(instances, int) and instances > 0 else 1
    from multivac_rsi.evaluation_timing import evaluation_overhead_s, package_extra
    overhead = evaluation_overhead_s(options.get("overrides") or {}, package_extra(config.get("package")))
    per_evaluation = rounds * (float(limit) + float(grace)) + overhead
    candidates = final.get("candidates") or ["selected"]
    return float(len(candidates) + 1) * per_evaluation


def budget_warnings(config: dict, changes: dict, site: dict | None = None) -> list[str]:
    """What a tightened budget leaves too little of for the config's own final evaluation."""
    need = final_evaluation_need_s(config, split_sizes(config, site))
    if need is None or not changes:
        return []
    overrides = (((config.get("task_setup") or {}).get("options") or {}).get("overrides") or {})
    out = []
    wall = (overrides.get("budget") or {}).get("wall_s")
    if isinstance(wall, (int, float)) and wall < 2 * need:
        out.append(f"wall_s {wall} leaves little beside the final evaluation, which needs about {int(need)} s "
                   "(the Gate evaluation still running, then each final candidate)")
    reserve = overrides.get("final_reserve_s")
    if isinstance(reserve, (int, float)) and reserve < need:
        out.append(f"final_reserve_s {reserve} is below the final evaluation's {int(need)} s; a final "
                   "protocol still measuring at the wall is let finish, so the run may end after its deadline")
    elif reserve is None and "wall_s" in changes:
        out.append(f"no final_reserve_s: the Agent session may spend the whole wall_s and leave the final "
                   f"evaluation (about {int(need)} s) nothing; give --deadline, or set "
                   "task_setup.options.overrides.final_reserve_s")
    return out


# ---- the three commands -------------------------------------------------------
def new_run_id() -> str:
    return time.strftime("inb-%Y%m%d-%H%M%S-") + secrets.token_hex(2)


def submit(config_text: str, *, site_path: Path | None = None, run_id: str | None = None, patches=(),
           budget: dict | None = None, deadline_s: float | None = None, check_only: bool = False,
           repo: Path | None = None, launch=None) -> dict:
    """Bind, check and (unless ``check_only``) start a caller's config; return its run id."""
    try:
        config = json.loads(config_text)
    except ValueError as error:
        raise InboundError(f"the config is not JSON: {error.msg}") from None
    if not isinstance(config, dict):
        raise InboundError("a run config is a JSON object")
    site_file, site = run_control.site_profile(site_path)
    run_id = run_id or new_run_id()
    examples_dir = (repo or run_control.REPO) / "examples" / "run_configs"
    bound, changes = tighten(config, budget=budget, deadline_s=deadline_s, examples_dir=examples_dir, site=site)
    text = json.dumps(bound, indent=2, ensure_ascii=False) + "\n" if changes else config_text
    launch = launch or run_control.launch
    with tempfile.TemporaryDirectory(prefix="multivac-rsi-inbound-") as scratch:
        staged = Path(scratch) / "config.json"
        staged.write_text(text, encoding="utf-8")
        try:
            report = launch(site_file, site, None, run_id, config_path=staged, patches=tuple(patches),
                            check_only=check_only, repo=repo)
        except run_control.ControlError as error:
            raise InboundError(str(error)) from error
    out = {"run_id": run_id, "ok": bool(report.get("ok")), "check_ok": report.get("check_ok"),
           "recorded": bool(report.get("recorded")), "check_only": check_only,
           "run_dir": report.get("run_dir"), "pid": report.get("pid"), "tightened": changes,
           "warnings": budget_warnings(bound, changes, site),
           "config_sha256": hashlib.sha256(config_text.encode("utf-8")).hexdigest()}
    for name in ("check_tail", "driver_probe", "storage_warning", "commit"):
        if name in report:
            out[name] = report[name]
    if out["recorded"]:
        record = run_control.record_dir(site, run_id) / SUBMIT_RECORD
        record.write_text(json.dumps({
            "schema_version": SUBMIT_SCHEMA, "run_id": run_id,
            "submitted_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            "config_sha256": out["config_sha256"], "patches": list(patches),
            "budget": budget or {}, "deadline_s": deadline_s, "tightened": changes}, indent=2) + "\n",
            encoding="utf-8")
    return out


def _run_dir(site: dict, run_id: str) -> Path:
    if not run_control.RUN_ID.fullmatch(run_id):
        raise InboundError(f"not a run id: {run_id!r}")
    return Path(site["runs_root"]) / run_id


def status(site: dict, run_id: str) -> dict:
    """Where a submitted run is: running, ended (with its verdict), or neither."""
    from multivac_rsi.run_facts import read_facts
    run = _run_dir(site, run_id)
    controller = run_control.controller(site, run_id)
    ended = (run / "control" / "monitor_result.json").is_file()
    if controller.get("alive"):
        state = "running"
    elif ended:
        state = "ended"
    elif run.is_dir():
        # The controller is gone and never wrote its outcome: killed, or it failed hard.
        state = "stopped_without_result" if controller.get("recorded") else "unknown"
    else:
        state = "not_started" if controller.get("recorded") else "unknown"
    out = {"run_id": run_id, "state": state, "controller": controller,
           "result_file": (run / RESULT_FILE).is_file()}
    if run.is_dir():
        facts = read_facts(run)
        out.update(layers=facts.layers, rounds=len(facts.rounds),
                   scores=list(facts.scores)[-5:], last_activity=facts.last_activity or None)
        if ended:
            result = read_result(run)
            out.update(verdict=result.get("verdict"), run_verdict=result.get("run_verdict"),
                       candidate_kind=result.get("candidate_kind"),
                       candidate_attempt_kind=result.get("candidate_attempt_kind"))
    return out


def _copy(source: Path, target: Path) -> None:
    if source.is_dir():
        shutil.copytree(source, target)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def fetch(site: dict, run_id: str, destination: Path, *, run_dir: Path | None = None) -> dict:
    """Copy the result file and the final artifacts of an ended run to ``destination``."""
    from multivac_rsi.monitor import payload_digest
    run = Path(run_dir) if run_dir is not None else _run_dir(site, run_id)
    if run_dir is None and run_control.controller(site, run_id).get("alive"):
        raise InboundError(f"{run_id} is still running; fetch it once it has ended")
    if not (run / "control" / "monitor_result.json").is_file():
        raise InboundError(f"{run_id} has no recorded outcome (control/monitor_result.json), so it has "
                           "not ended or ended without one; see status")
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise InboundError(f"{destination} is not empty; fetch into a new directory")
    destination.mkdir(parents=True, exist_ok=True)
    result = read_result(run)
    (destination / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                                             encoding="utf-8")
    out = {"run_id": result.get("run_id"), "result": str(destination / "result.json"),
           "result_was_recorded": (run / RESULT_FILE).is_file(),
           "verdict": result.get("verdict"), "candidate_kind": result.get("candidate_kind"),
           "candidate_attempt_kind": result.get("candidate_attempt_kind")}
    for label in ("candidate", "strategy"):
        item = result.get(label)
        if not isinstance(item, dict) or not item.get("path"):
            out[label] = None
            continue
        source = Path(item["path"])
        source = source if source.is_absolute() else run / source
        if not source.exists():
            out[label] = {"copied": False, "reason": "the recorded path is no longer there"}
            continue
        target = destination / label / source.name
        _copy(source, target)
        entry = {"copied": True, "path": str(target), "digest": item.get("digest")}
        if label == "candidate" and item.get("digest"):
            # The same digest the run recorded, recomputed over the copy.
            entry["digest_matches"] = "sha256:" + payload_digest(kind="", answers=None, path=target) \
                == item["digest"]
        out[label] = entry
    return out


# ---- the command line ---------------------------------------------------------
def _read_text(source: str) -> str:
    return sys.stdin.read() if source == "-" else Path(source).read_text(encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m multivac_rsi.inbound",
                                     description="Submit a run config, see its state, fetch its result, "
                                                 "or release a directory a wedged controller holds.")
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("submit", help="bind, check and start a caller's run config")
    one.add_argument("--config", required=True, metavar="FILE|-")
    one.add_argument("--run-id")
    one.add_argument("--patch", action="append", default=[], help="an examples/config_fragments name")
    one.add_argument("--budget", action="append", default=[], metavar="FIELD=VALUE",
                     help="tighten a run budget field (wall_s, llm_tokens, gpu_s, lease_count, ...)")
    one.add_argument("--deadline", help="seconds from now, or an ISO-8601 time; tightens wall_s")
    one.add_argument("--check-only", action="store_true")
    one.add_argument("--site", type=Path)
    two = commands.add_parser("status", help="state and verdict of a run")
    two.add_argument("run_id")
    two.add_argument("--site", type=Path)
    three = commands.add_parser("fetch", help="copy the result file and final artifacts of an ended run")
    three.add_argument("run_id")
    three.add_argument("destination", type=Path)
    three.add_argument("--site", type=Path)
    four = commands.add_parser("result", help="derive the result file of any run directory (never writes into it)")
    four.add_argument("run_dir", type=Path)
    four.add_argument("--out", type=Path)
    five = commands.add_parser("ownership", help="who holds a run directory, and what the kernel says "
                                                "about the process that holds it")
    five.add_argument("run_id")
    five.add_argument("--site", type=Path)
    six = commands.add_parser("disown", help="release a run directory a wedged controller still holds, "
                                            "without starting anything in it")
    six.add_argument("run_id")
    six.add_argument("--because", required=True,
                     help="why; it goes into the ownership record, not only into the journal")
    six.add_argument("--by", help="who is doing it (default: this account)")
    six.add_argument("--site", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "submit":
            text = _read_text(args.config)
            report = submit(text, site_path=args.site, run_id=args.run_id, patches=args.patch,
                            budget=parse_budget(args.budget),
                            deadline_s=parse_deadline(args.deadline) if args.deadline else None,
                            check_only=args.check_only)
            print(json.dumps(report))
            return 0 if report["ok"] else 1
        if args.command == "result":
            result = derive_result(args.run_dir)
            if args.out is not None:
                if args.out.resolve().is_relative_to(args.run_dir.resolve()):
                    raise InboundError("--out must be outside the run directory")
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                print(json.dumps({"written": str(args.out)}))
            else:
                print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0
        _site_file, site = run_control.site_profile(args.site)
        if args.command == "status":
            print(json.dumps(status(site, args.run_id)))
            return 0
        if args.command == "ownership":
            print(json.dumps(run_control.ownership(site, args.run_id)))
            return 0
        if args.command == "disown":
            # A refusal is this command's normal answer for a run that is still
            # beating, so it leaves by the same door as every other answer --
            # one JSON object and a non-zero code -- not as a traceback.
            from multivac_rsi.run_takeover import OwnershipRefused
            try:
                print(json.dumps(run_control.disown(site, args.run_id,
                                                    because=args.because, by=args.by)))
            except OwnershipRefused as refusal:
                print(json.dumps({"ok": False, "refused": str(refusal)}))
                return 1
            return 0
        print(json.dumps(fetch(site, args.run_id, args.destination)))
        return 0
    except (InboundError, run_control.ControlError, OSError) as error:
        print(json.dumps({"ok": False, "error": str(error)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
