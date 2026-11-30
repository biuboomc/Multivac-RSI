"""Where a ``script`` operation runs: an ``env`` compute lease, never the controller.

A script definition (:mod:`multivac_rsi.op_definitions`, kind ``script``) is code a
layer wrote. The interpreter (:func:`multivac_rsi.loop_operations.declared.script`)
hands it here, and this module is the whole of what the code is given:

* one lease of role ``env`` -- no GPU, the definition's ``cpu`` (at most
  :data:`~multivac_rsi.op_definitions.SCRIPT_MAX_CPU`, and at most the run's own
  ``max_cpu`` when that is lower), no network and no policy mounts (the role
  table's ``env`` row), on the run's own image and gateway, so the run's
  budget, lease caps and node placement apply to it as to any lease;
* ``/job/code`` -- the definition's files; ``/job/part`` -- a copy of the
  candidate part, made read-only before the script starts; ``/job/inputs-N.json``
  -- the declared inputs, plus, in a second phase, the projected evaluations it
  asked for.

It writes ``/job/out/outputs-N.json`` and nothing else is read back. The
checker, the data, the splits and the held-out set are on the evaluator's own
compute and are never put here; remote scheduler backends give an ``env`` lease a fresh
RSI child directory of its own and keeps it from becoming the directory later
research leases remount.

Each call leaves one row in ``loop/script_leases.jsonl`` (the lease shape, the
policy it ran under, every put by destination and digest, the exit codes) and a
``script_lease_finished`` event, so "cpu <= 4, gpu 0, no checker mount" is
checkable from the run's records rather than asserted.
"""

from __future__ import annotations

import json
import shlex
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping

from multivac_rsi.compute.lease import LeaseSpec, LeaseState, Role
from multivac_rsi.op_definitions import SCRIPT_MAX_CPU

JOB = "/job"
#: How much a script's outputs file may hold.
OUTPUT_BYTES_CAP = 1_000_000
#: How long a lease may take to become usable (remote provisioning included).
READY_TIMEOUT_S = 1800
#: How long the lease is kept for each evaluation a script may ask for: the
#: lease is held while the run measures them between phase 1 and phase 2, and
#: one probe evaluation of a solver candidate has been observed to take ~22 min. The
#: default only: a run sets ``overrides.script_evaluation_allowance_s`` and a
#: task package its spec's ``extra`` of that name (``multivac_rsi.evaluation_timing``).
from multivac_rsi.evaluation_timing import SCRIPT_EVALUATION_ALLOWANCE_S as EVALUATION_ALLOWANCE_S
RECORD = "loop/script_leases.jsonl"


class ScriptLeaseError(RuntimeError):
    """The script did not run, or did not leave outputs this module accepts."""


class ScriptSession:
    """One lease, held for the phases of one call, released on exit whatever happened."""

    def __init__(self, owner: "ScriptLeases", ref: str, definition: Mapping[str, Any], *,
                 round_: Any, step: Any):
        self.owner, self.ref, self.definition = owner, ref, definition
        self.round, self.step = round_, step
        self.lease: str | None = None
        self.puts: list[dict[str, str]] = []
        self.exit_codes: list[int] = []
        self.phase = 0
        self.ok = False
        self.error: str | None = None
        self._scratch = Path(tempfile.mkdtemp(prefix="script-", dir=owner.scratch_root()))

    # ------------------------------------------------------------ lifecycle
    def __enter__(self) -> "ScriptSession":
        definition = self.definition
        spec = LeaseSpec(role=Role.ENV, image=self.owner.image, gpu=0,
                         cpu=float(definition["cpu"]), mem_gb=int(definition["mem_gb"]), disk_gb=5,
                         timeout_s=READY_TIMEOUT_S + 2 * int(definition["timeout_s"]) + 300
                         + int(definition.get("max_evaluations") or 0) * self.owner.evaluation_allowance_s,
                         label="script:" + str(definition["name"]))
        self.spec = spec
        self.lease = self.owner.compute.request(spec)
        state = self.owner.compute.wait(self.lease, "READY", READY_TIMEOUT_S)
        if getattr(state, "terminal", False) or state not in (LeaseState.READY, LeaseState.RUNNING):
            raise ScriptLeaseError(f"the script's lease {self.lease} ended before it was usable ({state})")
        return self

    def __exit__(self, kind, value, _traceback) -> None:
        receipt = None
        if self.lease is not None:
            try:
                receipt = self.owner.compute.release(self.lease)
            except Exception as error:  # noqa: BLE001 - recorded; the call's own outcome stands
                self.error = (self.error or "") + f" (release failed: {type(error).__name__})"
        if value is not None and self.error is None:
            self.error = str(value)[:300]
        self.owner.record(self, receipt)
        shutil.rmtree(self._scratch, ignore_errors=True)

    # ------------------------------------------------------------ I/O
    def _put(self, local: Path, destination: str) -> None:
        ref = self.owner.artifacts.add_path(local)
        self.owner.compute.put(self.lease, ref, destination)
        self.puts.append({"to": destination, "sha256": ref.sha256})

    def stage(self, part: Path) -> None:
        """The code and a copy of the candidate part; nothing else is ever put."""
        code = self._scratch / "code"
        code.mkdir()
        for name, body in self.definition["files"].items():
            (code / name).write_text(body, encoding="utf-8")
        self._put(code, f"{JOB}/code")
        copy = self._scratch / "part"
        if part.is_dir():
            shutil.copytree(part, copy, symlinks=False)
        else:
            copy.mkdir()
            shutil.copyfile(part, copy / part.name)
        self._put(copy, f"{JOB}/part")

    def run(self, inputs: Mapping[str, Any]) -> dict[str, Any]:
        """One phase: write the inputs, run the entry, read back its outputs JSON."""
        self.phase += 1
        n = self.phase
        local = self._scratch / f"inputs-{n}.json"
        local.write_text(json.dumps(dict(inputs), ensure_ascii=False, sort_keys=True, default=str),
                         encoding="utf-8")
        self._put(local, f"{JOB}/inputs-{n}.json")
        entry = str(self.definition["entry"])
        runner = "python3" if entry.endswith(".py") else "sh"
        out = f"{JOB}/out/outputs-{n}.json"
        command = " ".join([
            f"chmod -R a-w {JOB}/part {JOB}/code 2>/dev/null;", f"mkdir -p {JOB}/out &&",
            f"cd {JOB}/code &&", "exec", runner, shlex.quote(entry),
            "--inputs", f"{JOB}/inputs-{n}.json", "--part", f"{JOB}/part", "--out", out,
            *(shlex.quote(arg) for arg in self.definition.get("argv") or ())])
        result = self.owner.compute.exec(self.lease, ["bash", "-c", command],
                                         int(self.definition["timeout_s"]))
        self.exit_codes.append(int(result.exit_code))
        if getattr(result, "timed_out", False):
            raise ScriptLeaseError(f"the script ran past its timeout_s ({self.definition['timeout_s']})")
        if result.exit_code != 0:
            raise ScriptLeaseError(f"the script's phase {n} ended with exit code {result.exit_code}: "
                                   + (result.stderr or result.stdout or "")[-300:])
        try:
            ref = self.owner.compute.get(self.lease, out)
            path = self.owner.artifacts.resolve(ref)
        except (FileNotFoundError, KeyError, OSError) as error:
            raise ScriptLeaseError(f"the script's phase {n} wrote no {out}: {error}") from None
        if path.is_dir() or path.stat().st_size > OUTPUT_BYTES_CAP:
            raise ScriptLeaseError(f"{out} is one JSON file of at most {OUTPUT_BYTES_CAP} bytes")
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            raise ScriptLeaseError(f"{out} is not JSON") from None
        if not isinstance(value, dict):
            raise ScriptLeaseError(f"{out} holds a JSON object of the declared outputs")
        return value


class ScriptLeases:
    """The run's handle for ``script`` operations (``call["script_leases"]``)."""

    def __init__(self, compute: Any, artifacts: Any, *, image: str, run_dir: Path | str,
                 journal: Any = None, policy: Any = None, max_cpu: float = SCRIPT_MAX_CPU,
                 evaluation_allowance_s: int = EVALUATION_ALLOWANCE_S):
        self.compute, self.artifacts, self.image = compute, artifacts, image
        self.evaluation_allowance_s = int(evaluation_allowance_s)
        self.run_dir = Path(run_dir)
        self.journal, self.policy = journal, policy
        self.max_cpu = min(float(max_cpu), float(SCRIPT_MAX_CPU))

    def scratch_root(self) -> Path:
        root = self.run_dir / "loop/script_scratch"
        root.mkdir(parents=True, exist_ok=True)
        return root

    def session(self, ref: str, definition: Mapping[str, Any], *, round_: Any = None,
                step: Any = None) -> ScriptSession:
        if float(definition["cpu"]) > self.max_cpu:
            raise ScriptLeaseError(f"{ref} asks for cpu {definition['cpu']}, and this run's script "
                                   f"leases take at most {self.max_cpu:g}")
        return ScriptSession(self, ref, definition, round_=round_, step=step)

    def _policy_view(self) -> dict[str, Any]:
        policy = self.policy
        if policy is None:
            return {"network": None, "mounts": None}
        network = getattr(policy, "network", None)
        mounts = [*(getattr(policy, "ro_mounts", ()) or ()), *(getattr(policy, "rw_mounts", ()) or ())]
        return {"network": getattr(network, "value", network),
                "mounts": [getattr(mount, "dst", str(mount)) for mount in mounts]}

    def record(self, session: ScriptSession, receipt: Any) -> None:
        spec = getattr(session, "spec", None)
        row = {"at": time.time(), "round": session.round, "step": session.step,
               "definition": session.ref, "lease_id": session.lease,
               "role": Role.ENV.value, "image": self.image,
               "cpu": getattr(spec, "cpu", None), "gpu": getattr(spec, "gpu", None),
               "mem_gb": getattr(spec, "mem_gb", None), **self._policy_view(),
               "puts": list(session.puts), "phases": session.phase,
               "exit_codes": list(session.exit_codes), "ok": session.error is None,
               "error": session.error,
               "final_state": getattr(getattr(receipt, "final_state", None), "value", None),
               "held_s": getattr(receipt, "held_s", None)}
        if row["cpu"] is not None and float(row["cpu"]).is_integer():
            row["cpu"] = int(row["cpu"])
        path = self.run_dir / RECORD
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True, default=str) + "\n")
        if self.journal is not None:
            self.journal.append("script_lease_finished", round=session.round, step=session.step,
                                definition=session.ref, lease_id=session.lease, cpu=row["cpu"],
                                gpu=row["gpu"], network=row["network"], mounts=row["mounts"],
                                phases=session.phase, ok=row["ok"])


def for_host(host: Any) -> ScriptLeases | None:
    """The run's script leases: its host compute, artifacts and ``env`` policy. None without compute.

    The image is the run's ``lease_images.env``, else ``lease_images.worker``
    (the image the part already runs on), else the package's ``default_image``.
    """
    try:
        compute = host.host_compute()
        artifacts = host.artifacts
        task = host.task
    except Exception:  # noqa: BLE001 - a host without compute has no script leases
        return None
    # The run's configured image for env leases, else the one its research
    # leases run on: a package's default_image is a name, not always pullable.
    images = dict((getattr(task, "extra", None) or {}).get("lease_images") or {})
    image = images.get(Role.ENV.value) or images.get(Role.WORKER.value) or getattr(task, "default_image", None)
    if not image:
        return None
    roles = getattr(task, "roles", None) or {}
    budget = getattr(task, "budget", None)
    cap = getattr(budget, "max_cpu_per_lease", None)
    from multivac_rsi.evaluation_timing import script_evaluation_allowance_s
    return ScriptLeases(compute, artifacts, image=str(image), run_dir=host.run_dir,
                        journal=host.trajectory_journal(), policy=roles.get(Role.ENV),
                        max_cpu=float(cap) if isinstance(cap, (int, float)) and cap > 0 else SCRIPT_MAX_CPU,
                        evaluation_allowance_s=script_evaluation_allowance_s(
                            getattr(task, "extra", None) or {}))


__all__ = ["EVALUATION_ALLOWANCE_S", "READY_TIMEOUT_S", "ScriptLeaseError", "ScriptLeases", "ScriptSession", "for_host"]
