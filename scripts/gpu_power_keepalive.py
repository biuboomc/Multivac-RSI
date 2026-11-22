#!/usr/bin/env python3
"""Raise a GPU's power draw when it is low, without touching the real work.

Low power is **not** a reason to refuse a lease, and it is not evidence that a
lease is idle. Measured here on an H200 (700 W limit), averaged over 30 one-second
samples:

===================================  ==========  ===============  ===========
state                                power.draw  utilization.gpu  memory.used
===================================  ==========  ===============  ===========
pod up, nothing started                 124.5 W              0 %        0 MiB
8 GB streaming in, GPU untouched        125.0 W              0 %        4 MiB
4B model resident, between steps        117.7 W              0 %     8315 MiB
``swift sft`` stepping                  130.2 W             21 %     8625 MiB
===================================  ==========  ===============  ===========

12.5 W separates doing nothing from doing work, so **power cannot detect
idleness** -- which is why ``scripts/gpu_lease_watchdog.py`` condemns a lease on
``utilization.gpu`` and a heartbeat and samples power only for the record. That
stays as it is. This script is the other concern, and the two deliberately do
not share a number: when the per-GPU average power is below a floor, start a
keepalive that lifts it toward a target.

The load itself is not written here. ``scripts/gpu_keepalive.py`` is the
operator's own, reused as it stands, and its rules are this script's rules:

* run it on the worker, not on the control host;
* never kill or restart the real work -- the only process this will ever signal
  is one it started itself, identified by a pidfile **and** by its own path
  appearing in that pid's ``/proc`` command line, so a recycled pid cannot be
  mistaken for ours;
* treat throughput as the constraint. Higher power is worth nothing if the real
  work's step time degrades, so ``--guard-file`` names a file the real work
  keeps touching and the keepalive is stopped if it stops advancing. Without
  that flag nothing about throughput is checked, and the report says so.

A power target is not one of ``gpu_keepalive.py``'s knobs -- it takes
``KEEPALIVE_TARGET_GIB``, ``KEEPALIVE_MATMUL_N``, ``KEEPALIVE_SLEEP`` and
``KEEPALIVE_CHUNK_MIB`` -- so the target is reached by trying rungs. The first
rung is the setting that worked on 4-GPU Qwen3-14B SFT workers; each rung is
measured the same way, and the ladder stops as soon as the target is met.

    # on the worker
    python3 scripts/gpu_power_keepalive.py --status
    python3 scripts/gpu_power_keepalive.py --floor-w 200 --target-w 300 \\
        --guard-file /path/to/metrics.csv
    python3 scripts/gpu_power_keepalive.py --stop

``/usr/local/nvidia/bin`` does not exist in these images; bare ``nvidia-smi``
resolves on the lease's non-login PATH.

One measurement, two ways of taking it
--------------------------------------

The sampling command this was written against is the skill's::

    nvidia-smi --query-gpu=power.draw,utilization.gpu,memory.used \
        --format=csv,noheader,nounits -lms 1000 -c 30

On one H200 of this cluster's own GPU base, measured 2026-11-03, that command
is **refused**::

    ERROR: Option --query-gpu=index,power.draw,utilization.gpu,memory.used
    is not recognized.

while the same ``--query-gpu`` without the loop flags answers immediately. The
reason is ``-c``: to this ``nvidia-smi`` build ``-c`` is ``--compute-mode``, so
``-c 30`` puts it in device-modification mode, where ``--query-gpu`` really is
not a valid option. So the looped form is tried first -- it is the skill's
command, it is one process holding one driver handle, and where it works it is
the better measurement -- and when it is refused the same query is simply
invoked ``--samples`` times at ``--interval-ms``. Thirty separately invoked
reads, averaged, are the same statistic: what made the earlier numbers
misleading was taking one reading, not taking them from one process. Every
report says which of the two it used, so no number here is ambiguous about how
it was taken.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent

#: The fields, in this order. ``index`` is prefixed so that rows from several
#: cards in one ``-c`` loop can be grouped; the other three are the operator's.
QUERY = "--query-gpu=index,power.draw,utilization.gpu,memory.used"
FORMAT = "--format=csv,noheader,nounits"

#: Average this many one-second samples. A single-shot read of ``power.draw``
#: moves enough between loops to reverse a comparison, which is how an earlier
#: reading of the table above came out wrong.
DEFAULT_SAMPLES = 30
DEFAULT_INTERVAL_MS = 1000

#: Below this per-GPU average, power is "low" and worth lifting. Every state in
#: the table above -- including a card genuinely stepping an SFT job -- is under
#: 131 W, so this is comfortably above all of them and comfortably under the
#: target; a card already past it is within a third of the target and not worth
#: adding load to.
DEFAULT_FLOOR_W = 200.0

#: What to lift toward. The operator named about 300 W.
DEFAULT_TARGET_W = 300.0

#: The first rung is the setting that worked on 4-GPU Qwen3-14B SFT workers;
#: the rest shorten the sleep, which is the knob that adds load without adding
#: memory. Measured per rung, stopping as soon as the target is met.
DEFAULT_SLEEP_LADDER = (0.0028, 0.002, 0.0015, 0.0)
DEFAULT_TARGET_GIB = 8
DEFAULT_MATMUL_N = 8192
DEFAULT_CHUNK_MIB = 512

DEFAULT_STATE_DIR = os.environ.get("KEEPALIVE_STATE_DIR", "/var/tmp/multivac-rsi-gpu-keepalive")
PID_FILE = "gpu_keepalive.pid"
LOG_FILE = "gpu_keepalive.log"


class KeepaliveError(RuntimeError):
    """Something this script will not do, said before it does anything."""


# --------------------------------------------------------------- measuring
def smi_argv(samples: int = DEFAULT_SAMPLES, interval_ms: int = DEFAULT_INTERVAL_MS,
             smi: str = "nvidia-smi") -> list[str]:
    """The skill's own sampling command: one process, N samples, one interval."""
    if int(samples) < 1:
        raise KeepaliveError("a measurement is at least one sample")
    if int(interval_ms) < 1:
        raise KeepaliveError("a sampling interval is at least one millisecond")
    return [smi, QUERY, FORMAT, "-lms", str(int(interval_ms)), "-c", str(int(samples))]


def smi_argv_once(smi: str = "nvidia-smi") -> list[str]:
    """The same query with no loop flags, which is what the fallback repeats."""
    return [smi, QUERY, FORMAT]


def parse_samples(text: str) -> dict[int, list[tuple[float, float, float]]]:
    """``{gpu index: [(power_w, util_pct, memory_mib), ...]}`` from csv output.

    A row a card declines to answer reads ``[N/A]``; it is dropped rather than
    counted as a zero, because a zero here would pull an average down and look
    like the very thing this script is deciding on.
    """
    out: dict[int, list[tuple[float, float, float]]] = {}
    for line in text.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 4:
            continue
        try:
            index = int(fields[0])
            reading = (float(fields[1]), float(fields[2]), float(fields[3]))
        except ValueError:
            continue
        out.setdefault(index, []).append(reading)
    return out


@dataclass(frozen=True)
class Average:
    """One GPU's averages over a window, and how many samples made them."""

    index: int
    power_w: float
    util_pct: float
    memory_mib: float
    samples: int

    def to_dict(self) -> dict[str, float | int]:
        return {"index": self.index, "power_w": round(self.power_w, 2),
                "util_pct": round(self.util_pct, 2),
                "memory_mib": round(self.memory_mib, 1), "samples": self.samples}

    def __str__(self) -> str:
        return (f"gpu={self.index} power_avg={self.power_w:.1f}W "
                f"util_avg={self.util_pct:.1f}% mem_avg={self.memory_mib:.0f}MiB "
                f"n={self.samples}")


def averages(samples: dict[int, list[tuple[float, float, float]]]) -> list[Average]:
    out = []
    for index in sorted(samples):
        rows = samples[index]
        count = len(rows)
        out.append(Average(index=index,
                           power_w=sum(row[0] for row in rows) / count,
                           util_pct=sum(row[1] for row in rows) / count,
                           memory_mib=sum(row[2] for row in rows) / count,
                           samples=count))
    return out


@dataclass(frozen=True)
class Window:
    """One measurement window: the per-GPU averages and how they were taken."""

    gpus: list[Average]
    method: str
    note: str = ""

    def to_dict(self) -> dict:
        return {"method": self.method, "note": self.note,
                "gpus": [item.to_dict() for item in self.gpus]}


def _run(argv, runner, timeout, smi):
    try:
        return runner(argv, capture_output=True, text=True, timeout=timeout,
                      stdin=subprocess.DEVNULL)
    except FileNotFoundError as error:
        raise KeepaliveError(
            f"{smi} is not on this PATH. Run this on the worker, not the control host; "
            "/usr/local/nvidia/bin does not exist in these images and bare nvidia-smi "
            "resolves on the lease's own non-login PATH") from error
    except (OSError, subprocess.TimeoutExpired) as error:
        raise KeepaliveError(f"{smi} did not answer within {timeout:g}s: {error}") from error


def sample_text(samples: int = DEFAULT_SAMPLES, interval_ms: int = DEFAULT_INTERVAL_MS,
                smi: str = "nvidia-smi", runner=subprocess.run,
                sleeper=time.sleep) -> tuple[str, str, str]:
    """``(csv, method, note)``: the skill's looped command, or the fallback.

    ``method`` is ``loop`` when one process produced the whole window and
    ``repeat`` when the query had to be invoked once per sample, and ``note``
    carries what the looped form said when it refused.
    """
    budget = (samples * interval_ms / 1000.0) + 60.0
    done = _run(smi_argv(samples, interval_ms, smi), runner, budget, smi)
    if done.returncode == 0 and (done.stdout or "").strip():
        return done.stdout or "", "loop", ""
    refusal = ((done.stderr or "") + (done.stdout or "")).strip().splitlines()
    note = (refusal[0] if refusal else f"exit {done.returncode}")[:200]
    chunks = []
    for index in range(int(samples)):
        if index:
            sleeper(interval_ms / 1000.0)
        single = _run(smi_argv_once(smi), runner, 30.0, smi)
        if single.returncode != 0:
            raise KeepaliveError(
                f"{smi} refused the looped query ({note}) and then exited "
                f"{single.returncode} on the plain one: "
                + ((single.stderr or single.stdout or "").strip() or "no output"))
        chunks.append(single.stdout or "")
    return "".join(chunks), "repeat", note


def measure(samples: int = DEFAULT_SAMPLES, interval_ms: int = DEFAULT_INTERVAL_MS,
            smi: str = "nvidia-smi", allow_short: bool = False,
            runner=subprocess.run, sleeper=time.sleep) -> Window:
    text, method, note = sample_text(samples, interval_ms, smi, runner, sleeper)
    found = averages(parse_samples(text))
    if not found:
        raise KeepaliveError(f"{smi} answered with no usable row: " + repr(text[:200]))
    short = [item for item in found if item.samples < samples]
    if short and not allow_short:
        raise KeepaliveError(
            "averaged fewer samples than asked for ("
            + ", ".join(f"gpu={item.index} n={item.samples}" for item in short)
            + f" of {samples}); a short window is what made the earlier readings "
            "misleading, so pass --allow-short to accept one deliberately")
    return Window(gpus=found, method=method, note=note)


# --------------------------------------------------------------- deciding
def below(found: list[Average], floor_w: float) -> list[Average]:
    """The GPUs whose average power is under the floor."""
    return [item for item in found if item.power_w < float(floor_w)]


def reached(found: list[Average], target_w: float) -> bool:
    """Whether every GPU is at or above the target."""
    return bool(found) and all(item.power_w >= float(target_w) for item in found)


def keepalive_env(sleep_s: float, target_gib: int = DEFAULT_TARGET_GIB,
                  matmul_n: int = DEFAULT_MATMUL_N,
                  chunk_mib: int = DEFAULT_CHUNK_MIB) -> dict[str, str]:
    """The four knobs ``gpu_keepalive.py`` reads, as it reads them."""
    if float(sleep_s) < 0:
        raise KeepaliveError("a sleep of less than zero is not a rung")
    return {"KEEPALIVE_TARGET_GIB": str(target_gib), "KEEPALIVE_MATMUL_N": str(matmul_n),
            "KEEPALIVE_SLEEP": repr(float(sleep_s)), "KEEPALIVE_CHUNK_MIB": str(chunk_mib)}


# --------------------------------------------------------------- the process
def _cmdline(pid: int, proc: Path = Path("/proc")) -> str:
    try:
        return (proc / str(int(pid)) / "cmdline").read_bytes().replace(b"\0", b" ").decode(
            "utf-8", "replace")
    except OSError:
        return ""


def owns(pid: int, keepalive: Path, proc: Path = Path("/proc")) -> bool:
    """Whether this pid is the keepalive *we* started.

    Both halves matter. A pidfile alone is not enough -- pids are recycled, and
    the thing that would be signalled instead is whatever took the number, which
    on a training worker is plausibly the training. So the path has to be in the
    command line too.
    """
    return str(keepalive) in _cmdline(pid, proc)


def running(state_dir: Path, keepalive: Path, proc: Path = Path("/proc")) -> int | None:
    """The pid of a keepalive this script started and still owns, or None."""
    path = Path(state_dir) / PID_FILE
    try:
        pid = int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    return pid if owns(pid, keepalive, proc) else None


def start(state_dir: Path, keepalive: Path, env: dict[str, str], *,
          python: str = sys.executable, popen=subprocess.Popen) -> int:
    """Start one keepalive in its own process group and write its pidfile."""
    state_dir = Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    log = state_dir / LOG_FILE
    with log.open("ab") as handle:
        handle.write(("\n=== %s %s\n" % (time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                         json.dumps(env, sort_keys=True))).encode())
        child = popen([python, "-u", str(keepalive)], env={**os.environ, **env},
                      stdout=handle, stderr=subprocess.STDOUT,
                      stdin=subprocess.DEVNULL, start_new_session=True)
    (state_dir / PID_FILE).write_text(str(child.pid) + "\n", encoding="utf-8")
    return child.pid


def stop(state_dir: Path, keepalive: Path, *, proc: Path = Path("/proc"),
         killpg=os.killpg, getpgid=os.getpgid) -> int | None:
    """Signal only the process group of the keepalive this script started.

    Returns the pid it signalled, or None when there was nothing of ours to
    signal. A pid the ownership check does not recognise is left alone and the
    pidfile is cleared, because the alternative is signalling somebody else's
    process group on a worker that is running training.
    """
    state_dir = Path(state_dir)
    path = state_dir / PID_FILE
    try:
        pid = int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    if not owns(pid, keepalive, proc):
        path.unlink(missing_ok=True)
        return None
    killpg(getpgid(pid), signal.SIGTERM)
    path.unlink(missing_ok=True)
    return pid


# --------------------------------------------------------------- throughput
def advanced(guard_file: Path | None, since: float | None) -> bool | None:
    """Whether the real work's own file has been touched since *since*.

    ``None`` means nothing was checked, which the report prints rather than
    quietly treating as a pass.
    """
    if guard_file is None or since is None:
        return None
    try:
        return Path(guard_file).stat().st_mtime > float(since)
    except OSError:
        return False


def _mtime(guard_file: Path | None) -> float | None:
    if guard_file is None:
        return None
    try:
        return Path(guard_file).stat().st_mtime
    except OSError:
        return None


# --------------------------------------------------------------- the command
def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="gpu_power_keepalive.py", description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--floor-w", type=float, default=DEFAULT_FLOOR_W,
                        help="below this per-GPU average, start a keepalive (default %(default)s)")
    parser.add_argument("--target-w", type=float, default=DEFAULT_TARGET_W,
                        help="lift toward this per-GPU average (default %(default)s)")
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES)
    parser.add_argument("--interval-ms", type=int, default=DEFAULT_INTERVAL_MS)
    parser.add_argument("--allow-short", action="store_true",
                        help="accept a window shorter than --samples")
    parser.add_argument("--smi", default="nvidia-smi")
    parser.add_argument("--keepalive", default=str(HERE / "gpu_keepalive.py"),
                        help="the load to run (default: beside this script)")
    parser.add_argument("--state-dir", default=DEFAULT_STATE_DIR,
                        help="pidfile and log (default %(default)s)")
    parser.add_argument("--target-gib", type=int, default=DEFAULT_TARGET_GIB)
    parser.add_argument("--matmul-n", type=int, default=DEFAULT_MATMUL_N)
    parser.add_argument("--chunk-mib", type=int, default=DEFAULT_CHUNK_MIB)
    parser.add_argument("--sleep-ladder", default=",".join(repr(v) for v in DEFAULT_SLEEP_LADDER),
                        help="KEEPALIVE_SLEEP rungs, tried in order (default %(default)s)")
    parser.add_argument("--guard-file", default=None,
                        help="a file the real work keeps touching; the keepalive is "
                             "stopped if it stops advancing")
    parser.add_argument("--status", action="store_true", help="measure and report only")
    parser.add_argument("--stop", action="store_true",
                        help="stop only the keepalive this script started")
    parser.add_argument("--dry-run", action="store_true",
                        help="measure, decide, and print what would be started")
    return parser.parse_args(argv)


def ladder(text: str) -> list[float]:
    rungs = []
    for piece in str(text).split(","):
        piece = piece.strip()
        if not piece:
            continue
        try:
            rungs.append(float(piece))
        except ValueError as error:
            raise KeepaliveError(f"--sleep-ladder rung {piece!r} is not a number") from error
    if not rungs:
        raise KeepaliveError("--sleep-ladder names no rung")
    return rungs


def main(argv=None) -> int:
    args = parse_args(argv)
    keepalive = Path(args.keepalive).resolve()
    state_dir = Path(args.state_dir)
    report: dict = {"floor_w": args.floor_w, "target_w": args.target_w,
                    "samples": args.samples, "keepalive": str(keepalive)}

    def say(**fields):
        print(json.dumps({"ts": round(time.time(), 3), **fields}, sort_keys=True), flush=True)

    try:
        if args.stop:
            pid = stop(state_dir, keepalive)
            say(event="stopped", pid=pid, note=None if pid else "nothing of ours was running")
            return 0
        if not keepalive.is_file():
            raise KeepaliveError(f"no keepalive load at {keepalive}")

        before = measure(args.samples, args.interval_ms, args.smi, args.allow_short)
        report["before"] = before.to_dict()
        for item in before.gpus:
            print(f"before [{before.method}]: " + str(item), flush=True)
        low = below(before.gpus, args.floor_w)
        say(event="measured", phase="before", method=before.method, note=before.note,
            low=[item.index for item in low], reached=reached(before.gpus, args.target_w))

        if args.status:
            say(event="status", **report)
            return 0
        if not low:
            say(event="no-action", note=f"every GPU averages at or above {args.floor_w:g}W")
            return 0

        rungs = ladder(args.sleep_ladder)
        if args.dry_run:
            say(event="would-start", sleep_s=rungs[0],
                env=keepalive_env(rungs[0], args.target_gib, args.matmul_n, args.chunk_mib),
                argv=[sys.executable, "-u", str(keepalive)])
            return 0

        standing = running(state_dir, keepalive)
        if standing is not None:
            say(event="already-running", pid=standing,
                note="stop it first; this script signals only its own process group")
            return 0

        guard_at = _mtime(Path(args.guard_file)) if args.guard_file else None
        if args.guard_file and guard_at is None:
            raise KeepaliveError(f"--guard-file {args.guard_file} cannot be read, so "
                                 "throughput cannot be the constraint it is meant to be")

        after = before
        for rung in rungs:
            env = keepalive_env(rung, args.target_gib, args.matmul_n, args.chunk_mib)
            pid = start(state_dir, keepalive, env)
            say(event="started", pid=pid, sleep_s=rung, env=env)
            after = measure(args.samples, args.interval_ms, args.smi, args.allow_short)
            for item in after.gpus:
                print(f"after sleep={rung:g} [{after.method}]: " + str(item), flush=True)
            moved = advanced(Path(args.guard_file) if args.guard_file else None, guard_at)
            say(event="measured", phase="after", sleep_s=rung, after=after.to_dict(),
                reached=reached(after.gpus, args.target_w), work_advanced=moved)
            if moved is False:
                stop(state_dir, keepalive)
                say(event="stopped", reason="the real work's own file stopped advancing, so "
                                            "this keepalive is not worth its throughput")
                report["after"] = after.to_dict()
                say(event="report", **report)
                return 1
            if reached(after.gpus, args.target_w) or rung == rungs[-1]:
                break
            stop(state_dir, keepalive)
            say(event="stopped", reason=f"still under {args.target_w:g}W, trying the next rung")

        report["after"] = after.to_dict()
        report["reached"] = reached(after.gpus, args.target_w)
        report["throughput_checked"] = bool(args.guard_file)
        if not args.guard_file:
            say(event="unchecked", note="no --guard-file, so nothing about the real work's "
                                        "step time was checked by this run")
        say(event="report", **report)
        return 0
    except KeepaliveError as error:
        say(event="refused", error=str(error))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
