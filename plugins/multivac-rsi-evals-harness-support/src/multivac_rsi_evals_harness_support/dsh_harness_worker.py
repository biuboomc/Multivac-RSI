"""Answer questions with real DSH sessions under a candidate harness.

Runs inside a Host-owned evaluation lease from the Agent runner image. Every
question gets a fresh workdir whose DSH profile holds the candidate
``AGENTS.md`` and ``skills/``; the platform DSH glue drives the configured
model endpoint. Only questions enter the lease; responses go back to the Host,
which owns the answers and scoring.

    python -m multivac_rsi_evals_harness_support.dsh_harness_worker CONFIG.json

CONFIG names ``harness``, ``questions`` (JSON list of ``{id, prompt}``, each
optionally with ``files``: ``[{"from": <path in the lease>, "to": <path relative
to the session workdir>}]``, the files a ``session_inline`` observation channel
delivers with the opening turn -- placed before the session starts, named in
its prompt by the Host, shown to the model by the engine's image tool),
``output`` (JSONL path), ``driver`` (AgentDriverSpec fields), ``concurrency``,
``session_timeout_s`` and optionally ``credential_file`` holding the key for
the driver's ``api_key_env``. Each row also lists the session's native trace
files (``trace_files``) and the tokens they record (``tokens``), which the Host
keeps before it releases the lease (``harness_session_evidence``). Each session runs in its own process so a stuck
session is killed at its deadline without affecting the others.

The DSH runtime unpacks its native modules (``$HOME/.cache/pkg``) on first
start, and concurrent first starts race on partly written files
(ERR_DLOPEN_FAILED, SIGBUS). Before any session, one warm-up process starts the
runtime and initializes it -- no session, no model request -- which unpacks the
same cache; every evaluated session then runs at the configured concurrency
from the first. Until 11-16 the first *evaluated* session ran alone for that
purpose, which with a 3600 s session limit could add an hour to an evaluation.
If the warm-up fails, the first session runs alone as before, so the cache is
complete before concurrent sessions start either way.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def _session(config_path: Path, index: int) -> int:
    """Child process: one DSH session for one question."""
    from multivac_rsi.runner.engines import DshHarness
    from multivac_rsi.self_iteration import validate_harness
    config = json.loads(config_path.read_text(encoding="utf-8"))
    item = json.loads(Path(config["questions"]).read_text(encoding="utf-8"))[index]
    workdir = Path(config["workroot"]) / f"q{index:04d}"
    profile = workdir / "harness/dsh/profile"
    for relative in validate_harness(config["harness"]):
        target = profile / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(config["harness"]) / relative, target)
    images = [f["to"] for f in item.get("files") or () if Path(f["to"]).suffix.lower() in IMAGE_SUFFIXES]
    removed = DshHarness.image_tool_removed_by(os.environ) if images else None
    if removed:
        # The launch preflight refuses this configuration; a session must not
        # start without the tool that would show its model these files.
        raise SystemExit("session files include images (%s) and this DSH has no image tool: %s"
                         % (", ".join(images[:3]), removed))
    for item_file in item.get("files") or ():
        relative = Path(item_file["to"])
        if relative.is_absolute() or ".." in relative.parts or not relative.parts or relative.parts[0] in {
                ".rsi", "harness"}:
            raise SystemExit("session file must be a plain workdir-relative path")
        target = workdir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(item_file["from"], target)
    harness = DshHarness()
    harness.start(workdir=workdir, config={"agent_driver": config["driver"]})
    try:
        result = harness.run_turn(item["prompt"], session_id=f"harness-eval-{index:04d}")
    finally:
        harness.stop()
    final = next((m.content for m in reversed(result.messages) if m.role == "assistant"), "")
    meta = next((m.meta for m in reversed(result.messages) if m.role == "assistant"), {}) or {}
    events = 0
    trace = workdir / ".rsi/harness_trajectory.jsonl"
    if trace.is_file():
        events = sum(1 for _ in trace.open(encoding="utf-8"))
    # The session's native traces and the tokens they record, for the Host to
    # keep before it releases the lease (harness_session_evidence).
    from multivac_rsi_evals_harness_support.harness_session_evidence import session_trace_summary
    print(json.dumps({"status": result.status, "final": final, "error": result.error,
                      "finish_reason": meta.get("finish_reason"), "trace_events": events,
                      **session_trace_summary(workdir)}))
    return 0


#: Suffixes of the files an image observation channel delivers (``multivac_rsi.observation.sources``).
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".gif")

#: Seconds the warm-up may take; the runtime's own initialize bound is 30 s.
WARM_TIMEOUT_S = 300.0
#: Placeholder bearer for the warm-up runtime; it sends no request.
_WARM_KEY = "multivac-rsi-warm-up-no-request"


def _warm(config_path: Path) -> int:
    """Child process: start and initialize the DSH runtime once, then close it.

    Initializing starts the bundled runtime, which unpacks its native modules
    into the shared cache; it opens no session and sends no model request.
    """
    from deepseek_harness import DeepSeekHarness
    config = json.loads(config_path.read_text(encoding="utf-8"))
    root = Path(config["workroot"]) / "warm-up"
    (root / "cwd").mkdir(parents=True, exist_ok=True)
    (root / "dsh_home").mkdir(parents=True, exist_ok=True)
    harness = DeepSeekHarness(cwd=str(root / "cwd"), dsh_home=str(root / "dsh_home"), api_key=_WARM_KEY)
    try:
        harness.start()
    finally:
        harness.close()
    print(json.dumps({"warm": True}))
    return 0


def _warm_cache(config_path: Path) -> bool:
    """Run the warm-up child to completion; whether it succeeded."""
    try:
        done = subprocess.run([sys.executable, "-m", "multivac_rsi_evals_harness_support.dsh_harness_worker", "--warm",
                               str(config_path)], capture_output=True, text=True, timeout=WARM_TIMEOUT_S)
    except (subprocess.TimeoutExpired, OSError):
        return False
    return done.returncode == 0


def _run(config_path: Path) -> int:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("credential_file"):
        # The Host's scoped proxy credential reaches each session through the
        # environment variable the driver names, never through argv.
        os.environ[config["driver"]["api_key_env"]] = Path(config["credential_file"]).read_text(encoding="utf-8").strip()
    questions = json.loads(Path(config["questions"]).read_text(encoding="utf-8"))
    Path(config["workroot"]).mkdir(parents=True, exist_ok=True)
    timeout = float(config["session_timeout_s"])

    def answer(index):
        started = time.monotonic()
        row = {"id": questions[index]["id"]}
        try:
            done = subprocess.run([sys.executable, "-m", "multivac_rsi_evals_harness_support.dsh_harness_worker", "--session", str(config_path), str(index)],
                                  capture_output=True, text=True, timeout=timeout)
            lines = done.stdout.strip().splitlines()
            if done.returncode == 0 and lines:
                row.update(json.loads(lines[-1]))
            else:
                row.update({"status": "error", "final": "", "error": "session exited " + str(done.returncode),
                            "stderr_tail": done.stderr[-2000:]})
        except subprocess.TimeoutExpired:
            row.update({"status": "timeout", "final": "", "error": "session deadline exceeded"})
        if "trace_files" not in row:
            # A session that timed out or exited without its row still left its
            # native traces in its workdir; those are the sessions whose traces
            # say most, so list them here for the Host to keep before release.
            from multivac_rsi_evals_harness_support.harness_session_evidence import session_trace_summary
            try:
                row.update(session_trace_summary(Path(config["workroot"]) / f"q{index:04d}"))
            except Exception as error:  # noqa: BLE001 - a diagnostic must not fail the evaluation
                row.update({"trace_files": [], "tokens": None, "tokens_error": type(error).__name__})
        row["elapsed_s"] = round(time.monotonic() - started, 3)
        return row

    # The DSH runtime unpacks native modules into a shared cache on first use;
    # concurrent first uses race on partly written files. A warm-up that only
    # initializes the runtime fills it, so every session starts concurrently.
    # Without a warm-up the first session runs alone, as before.
    rows = []
    if questions and not _warm_cache(config_path):
        rows.append(answer(0))
    with ThreadPoolExecutor(max_workers=int(config["concurrency"])) as pool:
        rows += list(pool.map(answer, range(len(rows), len(questions))))
    output = Path(config["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return 0


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) == 3 and args[0] == "--session":
        return _session(Path(args[1]), int(args[2]))
    if len(args) == 2 and args[0] == "--warm":
        return _warm(Path(args[1]))
    if len(args) != 1:
        raise SystemExit("usage: dsh_harness_worker CONFIG.json")
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    return _run(Path(args[0]))


if __name__ == "__main__":
    raise SystemExit(main())
