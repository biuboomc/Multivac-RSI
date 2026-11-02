"""Raising a low GPU's power, and the measurement that says power is not idleness."""

from __future__ import annotations

import importlib.util
import json
import signal
import sys
from pathlib import Path

import pytest

TRIGGER = Path(__file__).resolve().parents[1] / "scripts/gpu_power_keepalive.py"
LOAD = Path(__file__).resolve().parents[1] / "scripts/gpu_keepalive.py"

# Measured on this cluster, 2026-11-02, one H200 (700 W limit), each row the
# average of 30 one-second samples of
# `nvidia-smi --query-gpu=power.draw,utilization.gpu,memory.used
#  --format=csv,noheader,nounits -lms 1000 -c 30`.
#                         power W  util %  memory MiB
POD_UP_NOTHING_STARTED = (124.5, 0.0, 0.0)
STREAMING_IN_8GB = (125.0, 0.0, 4.0)
MODEL_RESIDENT_IDLE = (117.7, 0.0, 8315.0)
SWIFT_SFT_STEPPING = (130.2, 21.0, 8625.0)

# What this cluster's GPU base answered when given the skill's looped command,
# on one H200, 2026-11-03 (job gpu-keepalive-probe-20261103a-33831278). The
# same --query-gpu with no loop flags answered immediately: to this nvidia-smi
# build -c is --compute-mode, so -c 30 puts it in device-modification mode where
# --query-gpu is genuinely not a valid option.
LOOP_REFUSED = ("ERROR: Option --query-gpu=index,power.draw,utilization.gpu,memory.used "
                "is not recognized. Please run 'nvidia-smi -h' for help.")

#: The setting that worked on 4-GPU Qwen3-14B SFT workers, from the operator's
#: own keepalive skill. The first rung of the ladder has to stay this.
KNOWN_GOOD = {"KEEPALIVE_TARGET_GIB": "8", "KEEPALIVE_MATMUL_N": "8192",
              "KEEPALIVE_SLEEP": "0.0028", "KEEPALIVE_CHUNK_MIB": "512"}


def _module():
    spec = importlib.util.spec_from_file_location("gpu_power_keepalive", TRIGGER)
    module = importlib.util.module_from_spec(spec)
    # Registered before exec because @dataclass resolves its own module out of
    # sys.modules; a script loaded by path without this dies in dataclasses.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def trigger():
    return _module()


def csv_rows(rows, repeat=1):
    """What `nvidia-smi -c N` prints: one line per card per loop, in index order."""
    lines = []
    for _ in range(repeat):
        for index, (power, util, memory) in enumerate(rows):
            lines.append(f"{index}, {power}, {util}, {memory}")
    return "\n".join(lines) + "\n"


# ------------------------------------------- the two concerns are not one number
def test_power_is_too_narrow_a_signal_to_decide_idleness_on(trigger):
    """Why this script and the lease watchdog deliberately share no number.

    A threshold does exist among these four readings. It has no margin, which
    on a sampled quantity is the same as not having one, and that is the whole
    reason this script never claims to detect idleness -- it only claims that
    power is low.
    """
    idle = (POD_UP_NOTHING_STARTED, STREAMING_IN_8GB, MODEL_RESIDENT_IDLE)
    working = SWIFT_SFT_STEPPING
    powers = [state[0] for state in idle + (working,)]
    # Everything from a pod that has started nothing to a card stepping an SFT
    # job fits in 12.5 W, on a card whose limit is 700 W...
    assert max(powers) - min(powers) == pytest.approx(12.5)
    # ...and only 5.2 W of that separates the busiest idle state from working.
    assert working[0] - max(state[0] for state in idle) == pytest.approx(5.2)
    # Utilisation separates them with the whole range to spare, and memory
    # tells a resident model from eight gigabytes still arriving.
    assert working[1] == 21.0 and all(state[1] == 0.0 for state in idle)
    assert MODEL_RESIDENT_IDLE[2] > 8000 and STREAMING_IN_8GB[2] < 10


def test_the_lease_watchdog_still_decides_on_utilisation_and_not_on_power():
    """The brief's one conditional: fix the watchdog only if it reads power for
    idleness. It does not -- power is sampled into the journal and the
    condemnation is `utilization.gpu` plus a heartbeat -- so it is left alone,
    and this is the check that notices if that ever changes."""
    source = (Path(__file__).resolve().parents[1] / "scripts/gpu_lease_watchdog.py") \
        .read_text(encoding="utf-8")
    decision = [line for line in source.splitlines()
                if "self.quiet_since.setdefault" in line or "beat_age < window" in line]
    assert decision, "the watchdog's decision line moved; re-read it before trusting this"
    assert all("power" not in line for line in decision), decision


# ------------------------------------------------------------------- measuring
def test_the_sampling_command_is_the_one_in_the_skill(trigger):
    argv = trigger.smi_argv()
    assert argv == ["nvidia-smi",
                    "--query-gpu=index,power.draw,utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits", "-lms", "1000", "-c", "30"]
    # index is prefixed only so several cards in one loop can be grouped; the
    # three fields and the 30x1s window are the skill's.
    assert "power.draw,utilization.gpu,memory.used" in argv[1]
    # The fallback is the same query with the loop flags removed, nothing else.
    assert trigger.smi_argv_once() == argv[:3]
    for bad in ((0, 1000), (30, 0)):
        with pytest.raises(trigger.KeepaliveError):
            trigger.smi_argv(*bad)


def _runner(answers):
    """A subprocess.run that replies per invocation, recording each argv."""
    from types import SimpleNamespace
    seen = []

    def runner(argv, **kwargs):
        seen.append(argv)
        reply = answers(argv, len(seen))
        return SimpleNamespace(returncode=reply[0], stdout=reply[1], stderr=reply[2])

    runner.seen = seen
    return runner


def test_a_build_that_refuses_the_looped_flags_is_measured_one_read_at_a_time(trigger):
    """Measured on a real H200: this cluster's GPU base refuses the skill's
    looped command outright, and answers the same query without the loop flags.
    Thirty separately invoked reads averaged are the same statistic -- what made
    the earlier numbers misleading was taking *one* reading, not taking them
    from one process -- so the window is taken that way and says that it was."""
    def answers(argv, call):
        if "-lms" in argv:
            return (255, "", LOOP_REFUSED)
        return (0, csv_rows([MODEL_RESIDENT_IDLE]), "")

    runner = _runner(answers)
    slept = []
    window = trigger.measure(samples=5, interval_ms=250, runner=runner,
                             sleeper=slept.append)
    assert window.method == "repeat"
    assert "is not recognized" in window.note
    assert window.gpus[0].samples == 5
    assert window.gpus[0].power_w == pytest.approx(117.7)
    # One looped attempt, then one plain read per sample, with the interval
    # between them and not before the first.
    assert len(runner.seen) == 6
    assert slept == [0.25] * 4
    assert window.to_dict()["method"] == "repeat"


def test_the_looped_command_is_preferred_where_it_works(trigger):
    def answers(argv, call):
        assert "-lms" in argv, "the fallback was used although the loop worked"
        return (0, csv_rows([MODEL_RESIDENT_IDLE], repeat=30), "")

    runner = _runner(answers)
    window = trigger.measure(runner=runner, sleeper=lambda s: pytest.fail("slept"))
    assert window.method == "loop" and window.note == ""
    assert len(runner.seen) == 1 and window.gpus[0].samples == 30


def test_a_build_that_refuses_both_forms_is_refused_back(trigger):
    def answers(argv, call):
        return (255, "", LOOP_REFUSED if "-lms" in argv else "no devices were found")

    with pytest.raises(trigger.KeepaliveError, match="then exited 255 on the plain one"):
        trigger.measure(samples=2, interval_ms=1, runner=_runner(answers),
                        sleeper=lambda s: None)


def test_thirty_samples_are_averaged_per_gpu(trigger):
    text = csv_rows([POD_UP_NOTHING_STARTED, SWIFT_SFT_STEPPING], repeat=30)
    found = trigger.averages(trigger.parse_samples(text))
    assert [item.index for item in found] == [0, 1]
    assert all(item.samples == 30 for item in found)
    assert found[0].power_w == pytest.approx(124.5)
    assert found[1].util_pct == pytest.approx(21.0)
    assert str(found[1]).startswith("gpu=1 power_avg=130.2W util_avg=21.0%")


def test_a_card_that_declines_a_reading_is_dropped_and_not_counted_as_zero(trigger):
    """`[N/A]` averaged in as 0 W would look exactly like the thing being
    decided on, so it is dropped and the sample count says so."""
    text = "0, 300.0, 50, 1000\n0, [N/A], [N/A], [N/A]\n0, 310.0, 50, 1000\n"
    found = trigger.averages(trigger.parse_samples(text))
    assert len(found) == 1 and found[0].samples == 2
    assert found[0].power_w == pytest.approx(305.0)


def test_a_window_shorter_than_asked_for_is_refused_rather_than_averaged(trigger):
    """A single-shot read is what made the earlier numbers misleading."""
    def runner(argv, **kwargs):
        from types import SimpleNamespace
        return SimpleNamespace(returncode=0, stdout=csv_rows([MODEL_RESIDENT_IDLE], repeat=1),
                               stderr="")
    with pytest.raises(trigger.KeepaliveError, match="fewer samples than asked for"):
        trigger.measure(runner=runner)
    short = trigger.measure(allow_short=True, runner=runner)
    assert short.gpus[0].samples == 1 and short.method == "loop"


def test_a_missing_nvidia_smi_says_to_run_this_on_the_worker(trigger):
    def runner(argv, **kwargs):
        raise FileNotFoundError(argv[0])
    with pytest.raises(trigger.KeepaliveError, match="on the worker, not the control host"):
        trigger.measure(runner=runner)


# ------------------------------------------------------------------- deciding
def test_the_floor_decides_and_the_target_is_what_it_lifts_toward(trigger):
    found = trigger.averages(trigger.parse_samples(
        csv_rows([MODEL_RESIDENT_IDLE, SWIFT_SFT_STEPPING], repeat=30)))
    assert [item.index for item in trigger.below(found, trigger.DEFAULT_FLOOR_W)] == [0, 1]
    assert trigger.below(found, 100.0) == []
    assert not trigger.reached(found, trigger.DEFAULT_TARGET_W)
    lifted = trigger.averages(trigger.parse_samples(csv_rows([(305.0, 99.0, 9000.0)], repeat=30)))
    assert trigger.reached(lifted, trigger.DEFAULT_TARGET_W)
    assert trigger.reached([], 300.0) is False, "no card is not every card"
    assert trigger.DEFAULT_TARGET_W == 300.0, "the operator named about 300 W"
    assert trigger.DEFAULT_FLOOR_W > SWIFT_SFT_STEPPING[0], \
        "the floor has to be above every power this cluster was measured at"


def test_the_first_rung_is_the_setting_that_worked_on_the_sft_workers(trigger):
    rungs = trigger.ladder(",".join(repr(v) for v in trigger.DEFAULT_SLEEP_LADDER))
    assert rungs[0] == 0.0028
    assert rungs == sorted(rungs, reverse=True), "each rung adds load"
    assert trigger.keepalive_env(rungs[0]) == KNOWN_GOOD
    with pytest.raises(trigger.KeepaliveError):
        trigger.ladder("")
    with pytest.raises(trigger.KeepaliveError):
        trigger.keepalive_env(-1.0)


def test_the_load_is_the_operators_own_script_reused(trigger):
    """Reused, not rewritten: the four knobs this trigger sets are the four the
    load reads, and nothing here re-implements the matmul loop."""
    source = LOAD.read_text(encoding="utf-8")
    for key in KNOWN_GOOD:
        assert key in source, key
    assert "byte-for-byte" in source, "the provenance header is the point of the copy"
    assert "torch.multiprocessing" in source
    trigger_source = TRIGGER.read_text(encoding="utf-8")
    assert "import torch" not in trigger_source, "the trigger is not a second keepalive"


# -------------------------------------------------- what it will and will not kill
def test_only_a_process_whose_command_line_names_the_load_is_ours(trigger, tmp_path):
    """A pidfile alone is not enough. Pids are recycled, and on a training
    worker the thing that took the number is plausibly the training."""
    proc = tmp_path / "proc"
    (proc / "4242").mkdir(parents=True)
    (proc / "4242" / "cmdline").write_bytes(b"python3\x00-u\x00" + str(LOAD).encode() + b"\x00")
    (proc / "9999").mkdir(parents=True)
    (proc / "9999" / "cmdline").write_bytes(b"torchrun\x00--nproc_per_node=4\x00train.py\x00")
    assert trigger.owns(4242, LOAD, proc=proc) is True
    assert trigger.owns(9999, LOAD, proc=proc) is False
    assert trigger.owns(1, LOAD, proc=proc) is False


def test_stop_signals_only_its_own_process_group(trigger, tmp_path):
    proc = tmp_path / "proc"
    (proc / "4242").mkdir(parents=True)
    (proc / "4242" / "cmdline").write_bytes(b"python3\x00-u\x00" + str(LOAD).encode() + b"\x00")
    state = tmp_path / "state"
    state.mkdir()
    (state / trigger.PID_FILE).write_text("4242\n")
    killed = []
    pid = trigger.stop(state, LOAD, proc=proc,
                       killpg=lambda pgid, sig: killed.append((pgid, sig)),
                       getpgid=lambda pid: 7000 + pid)
    assert pid == 4242 and killed == [(11242, signal.SIGTERM)]
    assert not (state / trigger.PID_FILE).exists()


def test_a_pid_we_do_not_recognise_is_left_alone(trigger, tmp_path):
    """The alternative is signalling somebody else's process group on a worker
    that is running training, which is the one thing this must never do."""
    proc = tmp_path / "proc"
    (proc / "9999").mkdir(parents=True)
    (proc / "9999" / "cmdline").write_bytes(b"torchrun\x00train.py\x00")
    state = tmp_path / "state"
    state.mkdir()
    (state / trigger.PID_FILE).write_text("9999\n")
    killed = []
    assert trigger.stop(state, LOAD, proc=proc,
                        killpg=lambda pgid, sig: killed.append(pgid),
                        getpgid=lambda pid: pid) is None
    assert killed == [], "a process we do not own is never signalled"
    assert trigger.stop(state, LOAD, proc=proc) is None, "and the stale pidfile is gone"


def test_the_load_starts_in_its_own_session_so_the_group_is_only_ours(trigger, tmp_path):
    seen = {}

    class Fake:
        pid = 5150

    def popen(argv, **kwargs):
        seen.update(argv=argv, **kwargs)
        return Fake()

    pid = trigger.start(tmp_path / "state", LOAD, KNOWN_GOOD, python="/usr/bin/python3",
                        popen=popen)
    assert pid == 5150
    assert seen["argv"] == ["/usr/bin/python3", "-u", str(LOAD)]
    assert seen["start_new_session"] is True
    for key, value in KNOWN_GOOD.items():
        assert seen["env"][key] == value
    assert (tmp_path / "state" / trigger.PID_FILE).read_text().strip() == "5150"
    assert json.loads((tmp_path / "state" / trigger.LOG_FILE).read_text().splitlines()[1]
                      .partition(" ")[2].partition(" ")[2]) == KNOWN_GOOD


# -------------------------------------------------------------- throughput first
def test_throughput_is_the_constraint_and_an_unchecked_one_is_reported_as_such(trigger, tmp_path):
    work = tmp_path / "metrics.csv"
    work.write_text("step,loss\n1,2.0\n")
    before = work.stat().st_mtime
    assert trigger.advanced(work, before) is False, "not touched since"
    work.write_text("step,loss\n1,2.0\n2,1.9\n")
    import os
    os.utime(work, (before + 10, before + 10))
    assert trigger.advanced(work, before) is True
    # Nothing to check is not the same as a pass, and does not read as one.
    assert trigger.advanced(None, before) is None
    assert trigger.advanced(work, None) is None
    assert trigger.advanced(tmp_path / "gone.csv", before) is False


# ----------------------------------------------------------------- the command
def _window(trigger, rows, repeat=30, method="loop"):
    return trigger.Window(gpus=trigger.averages(trigger.parse_samples(
        csv_rows(rows, repeat=repeat))), method=method)


def test_status_measures_and_changes_nothing(trigger, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(trigger, "measure",
                        lambda *a, **k: _window(trigger, [MODEL_RESIDENT_IDLE]))
    monkeypatch.setattr(trigger, "start", lambda *a, **k: pytest.fail("status started a load"))
    assert trigger.main(["--status", "--state-dir", str(tmp_path / "state")]) == 0
    out = capsys.readouterr().out
    assert "before [loop]: gpu=0 power_avg=117.7W" in out
    assert not (tmp_path / "state").exists()


def test_a_card_already_above_the_floor_starts_nothing(trigger, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(trigger, "measure",
                        lambda *a, **k: _window(trigger, [(305.0, 99.0, 9000.0)]))
    monkeypatch.setattr(trigger, "start", lambda *a, **k: pytest.fail("started a load anyway"))
    assert trigger.main(["--state-dir", str(tmp_path / "state")]) == 0
    assert "no-action" in capsys.readouterr().out


def test_dry_run_prints_the_rung_it_would_start_and_starts_nothing(trigger, tmp_path,
                                                                    monkeypatch, capsys):
    monkeypatch.setattr(trigger, "measure",
                        lambda *a, **k: _window(trigger, [MODEL_RESIDENT_IDLE]))
    monkeypatch.setattr(trigger, "start", lambda *a, **k: pytest.fail("dry run started a load"))
    assert trigger.main(["--dry-run", "--state-dir", str(tmp_path / "state")]) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()
             if line.startswith("{")]
    would = [line for line in lines if line["event"] == "would-start"]
    assert len(would) == 1 and would[0]["sleep_s"] == 0.0028
    assert would[0]["env"] == KNOWN_GOOD


def test_the_ladder_climbs_until_the_target_is_met(trigger, tmp_path, monkeypatch, capsys):
    """A power target is not one of the load's knobs, so it is reached by
    rungs: each one is measured the same way and the ladder stops on arrival."""
    phases = [[MODEL_RESIDENT_IDLE], [(210.0, 60.0, 9000.0)],
              [(301.0, 95.0, 9000.0)], [(400.0, 99.0, 9000.0)]]
    monkeypatch.setattr(trigger, "measure",
                        lambda *a, **k: _window(trigger, phases.pop(0)))
    started, stopped = [], []
    monkeypatch.setattr(trigger, "start",
                        lambda state, load, env, **k: started.append(env["KEEPALIVE_SLEEP"]) or 1)
    monkeypatch.setattr(trigger, "stop", lambda *a, **k: stopped.append(1) or 1)
    monkeypatch.setattr(trigger, "running", lambda *a, **k: None)
    assert trigger.main(["--state-dir", str(tmp_path / "state"),
                         "--keepalive", str(LOAD)]) == 0
    assert started == ["0.0028", "0.002"], "the second rung met the target"
    assert len(stopped) == 1, "the rung that was replaced is stopped, the one that worked is not"
    report = [json.loads(line) for line in capsys.readouterr().out.splitlines()
              if line.startswith("{") and '"report"' in line]
    assert report and report[-1]["reached"] is True
    assert report[-1]["throughput_checked"] is False


def test_a_keepalive_that_costs_the_real_work_its_progress_is_stopped(trigger, tmp_path,
                                                                      monkeypatch, capsys):
    work = tmp_path / "metrics.csv"
    work.write_text("step,loss\n")
    phases = [[MODEL_RESIDENT_IDLE], [(320.0, 99.0, 9000.0)]]
    monkeypatch.setattr(trigger, "measure",
                        lambda *a, **k: _window(trigger, phases.pop(0)))
    monkeypatch.setattr(trigger, "start", lambda *a, **k: 1)
    monkeypatch.setattr(trigger, "running", lambda *a, **k: None)
    stopped = []
    monkeypatch.setattr(trigger, "stop", lambda *a, **k: stopped.append(1) or 1)
    # The guard file never advances, so the power gain is refused even though
    # the target was met: higher power is worth nothing if the work stalls.
    assert trigger.main(["--state-dir", str(tmp_path / "state"), "--keepalive", str(LOAD),
                         "--guard-file", str(work)]) == 1
    assert stopped, "the keepalive was left running"
    assert "not worth its throughput" in capsys.readouterr().out


def test_an_existing_keepalive_of_ours_is_not_doubled(trigger, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(trigger, "measure",
                        lambda *a, **k: _window(trigger, [MODEL_RESIDENT_IDLE]))
    monkeypatch.setattr(trigger, "running", lambda *a, **k: 4242)
    monkeypatch.setattr(trigger, "start", lambda *a, **k: pytest.fail("started a second load"))
    assert trigger.main(["--state-dir", str(tmp_path / "state"), "--keepalive", str(LOAD)]) == 0
    assert "already-running" in capsys.readouterr().out
