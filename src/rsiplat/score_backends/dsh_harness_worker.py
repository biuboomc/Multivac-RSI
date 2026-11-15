"""Answer questions with real DSH sessions under a candidate harness.

Runs inside a Host-owned evaluation lease from the Agent runner image. Every
question gets a fresh workdir whose DSH profile holds the candidate
``AGENTS.md`` and ``skills/``; the platform DSH glue drives the configured
model endpoint. Only questions enter the lease; responses go back to the Host,
which owns the answers and scoring.

    python -m rsiplat.score_backends.dsh_harness_worker CONFIG.json

CONFIG names ``harness``, ``questions`` (JSON list of ``{id, prompt}``, each
optionally with ``files``: ``[{"from": <path in the lease>, "to": <path relative
to the session workdir>}]``, the files a ``session_inline`` observation channel
delivers with the opening turn -- placed before the session starts, named in
its prompt by the Host, shown to the model by the engine's image tool),
``output`` (JSONL path), ``driver`` (AgentDriverSpec fields), ``concurrency``,
``session_timeout_s`` and optionally ``credential_file`` holding the key for
the driver's ``api_key_env``. Each session runs in its own process so a stuck
session is killed at its deadline without affecting the others; the first
runs alone so the DSH runtime's native cache is complete before the rest.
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
    from rsiplat.runner.engines import DshHarness
    from rsiplat.self_iteration import validate_harness
    config = json.loads(config_path.read_text(encoding="utf-8"))
    item = json.loads(Path(config["questions"]).read_text(encoding="utf-8"))[index]
    workdir = Path(config["workroot"]) / f"q{index:04d}"
    profile = workdir / "harness/dsh/profile"
    for relative in validate_harness(config["harness"]):
        target = profile / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(config["harness"]) / relative, target)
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
    print(json.dumps({"status": result.status, "final": final, "error": result.error,
                      "finish_reason": meta.get("finish_reason"), "trace_events": events}))
    return 0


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
            done = subprocess.run([sys.executable, "-m", "rsiplat.score_backends.dsh_harness_worker", "--session", str(config_path), str(index)],
                                  capture_output=True, text=True, timeout=timeout)
            lines = done.stdout.strip().splitlines()
            if done.returncode == 0 and lines:
                row.update(json.loads(lines[-1]))
            else:
                row.update({"status": "error", "final": "", "error": "session exited " + str(done.returncode),
                            "stderr_tail": done.stderr[-2000:]})
        except subprocess.TimeoutExpired:
            row.update({"status": "timeout", "final": "", "error": "session deadline exceeded"})
        row["elapsed_s"] = round(time.monotonic() - started, 3)
        return row

    # The DSH runtime unpacks native modules into a shared cache on first use;
    # concurrent first uses race on partly written files. One session runs
    # alone first so the parallel ones find the cache complete.
    rows = [answer(0)] if questions else []
    with ThreadPoolExecutor(max_workers=int(config["concurrency"])) as pool:
        rows += list(pool.map(answer, range(1, len(questions))))
    output = Path(config["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return 0


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) == 3 and args[0] == "--session":
        return _session(Path(args[1]), int(args[2]))
    if len(args) != 1:
        raise SystemExit("usage: dsh_harness_worker CONFIG.json")
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    return _run(Path(args[0]))


if __name__ == "__main__":
    raise SystemExit(main())
