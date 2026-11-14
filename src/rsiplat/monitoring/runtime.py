"""Best-effort observation writer. Never dispatches work or changes budgets."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import uuid


def structure_replacement_count(report) -> int | None:
    """How often the run's loop structure was replaced, where the report says.

    A layered run counts it in ``task_finalization`` (from the lower run's
    events); a configured loop lists its replacements under ``loop``.
    """
    finalization = report.get("task_finalization")
    if isinstance(finalization, dict) and type(finalization.get("structure_replacements")) is int:
        return finalization["structure_replacements"]
    rows = (report.get("loop") or {}).get("structure_replacements") if isinstance(report.get("loop"), dict) else None
    return len(rows) if isinstance(rows, list) else None


class RuntimeObserver:
    def __init__(self, host, *, interval_s=5):
        if interval_s <= 0:
            raise ValueError("monitor interval must be positive")
        self.host, self.interval = host, interval_s
        self.path = Path(host.run_dir) / "control/monitor_runtime.json"
        self.episode = uuid.uuid4().hex
        self.phase = "running"
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="rsi-monitor", daemon=True)
        self.write_error = None

    def _write(self, **fields):
        body = {"schema_version": "rsiplat.monitor.runtime.v1", "pid": os.getpid(),
                "episode": self.episode, "observed_at": datetime.now(timezone.utc).isoformat(),
                "phase": self.phase, **fields}
        try:
            body["resources"] = self.host.monitor_resources()
        except Exception as error:
            body["resources"] = []
            body["observation_error"] = type(error).__name__
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_name(self.path.name + "." + self.episode + ".tmp")
            with temporary.open("w", encoding="utf-8") as stream:
                os.chmod(temporary, 0o600)
                json.dump(body, stream, ensure_ascii=False, allow_nan=False)
            os.replace(temporary, self.path)
        except OSError as error:
            self.write_error = type(error).__name__

    def start(self):
        self._write()
        self._thread.start()
        return self

    def _loop(self):
        while not self._stop.wait(self.interval):
            self._write()

    def close(self, *, report=None, failed=False, failure_stage=None):
        self._stop.set()
        self._thread.join(timeout=max(1, self.interval + 1))
        self.phase = "finished"
        report = report or {}
        self._write(ok=report.get("ok") is True and not failed, stop=report.get("stop"))
        # No raw provider errors, environment or private evaluator output.
        result = {"schema_version": "rsiplat.monitor.result.v1", "ok": report.get("ok") is True and not failed,
                  "stop": report.get("stop"), "task_finalization": report.get("task_finalization")}
        replaced = structure_replacement_count(report)
        if replaced is not None:
            result["structure_replacements"] = replaced
        # Why it stopped, where the report says: the agent's own stop behind a
        # failed finalization, and who asked for an operator's stop.
        for name in ("agent_stop", "stop_request"):
            if report.get(name):
                result[name] = report[name]
        if failure_stage is not None:
            # Which stage of the worker session raised (agent_cpu.SESSION_FAILURE_STOPS).
            result["failure_stage"] = failure_stage
        try:
            path = self.path.with_name("monitor_result.json")
            temporary = path.with_suffix(".tmp")
            with temporary.open("w", encoding="utf-8") as stream:
                os.chmod(temporary, 0o600)
                json.dump(result, stream, ensure_ascii=False, default=str)
            os.replace(temporary, path)
        except OSError as error:
            self.write_error = type(error).__name__
