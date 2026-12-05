"""Harbor environment on Brainbox sandboxes.

Brainbox speaks the OpenSandbox data plane, so commands and file transfer reuse
Harbor's OpenSandbox environment unchanged. Creation and teardown go through
the Brainbox management API instead: the sandbox comes from an immutable
environment template in the configured project, and teardown stops the
sandbox, retaining its record, unless the configuration explicitly allows
permanent deletion.

Every value comes from the Harbor environment ``kwargs`` in run configuration.
Tasks that ship a Dockerfile rather than ``docker_image`` are mapped to a
prepared image by the Dockerfile's sha256, so a changed Dockerfile is refused
instead of silently running on a stale image.

Brainbox's execd streams command output one line per message with the newline
removed; ``exec`` puts the newlines back, so agents see the terminal as printed
(a final line printed without a newline gains one).

Brainbox sandboxes reach the internet whatever the template says, so network
isolation is enforced inside the sandbox. ``network: "task"`` follows the
task's Harbor network policy; ``network: "none"`` isolates every task. An
isolated sandbox gets one network namespace whose only interface is loopback,
and every command enters it without CAP_SYS_ADMIN, so it cannot leave. Brainbox
grants no CAP_NET_ADMIN and no user namespaces, so loopback normally stays down
there: no TCP/UDP at all, 127.0.0.1 included; abstract Unix sockets are shared
by every command. Before the trial starts the namespace is checked from inside
and recorded, loopback state included.

Management calls (create, status, stop) run in a process-wide pool of
``management_threads`` threads, never in asyncio's default executor: asyncio
resolves host names there, so calls parked in it would stall every new
connection the trials open. Waiting for a queued sandbox is one status request
per ``ready_poll_interval_sec``, so Harbor's start timeout cancels the wait
itself, and a sandbox whose start is cancelled is stopped, even one whose
create request was still in flight.

Files come back from the sandbox streamed to disk and capped at ``max_download_bytes``
per file (default 64 MiB); a longer file keeps its first ``max_download_bytes`` and the
truncation is recorded. Harbor's own download reads each file whole into the job
runner's memory, and in v02gpu-c2-aime26-20261115c one candidate's 3 GB terminal
recording took the job runner to 7.7 GB on the control host, where it was OOM-killed.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shlex
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path, PurePosixPath
from typing import Any, Mapping
from uuid import uuid4

from harbor.environments.base import ExecResult
from harbor.environments.capabilities import EnvironmentCapabilities
from harbor.environments.opensandbox import OpenSandboxEnvironment

from multivac_rsi_evals_harbor.sandboxes.brainbox import (BrainboxClient, environment_spec, resolve_credential, safe_name,
                                        sdk_domain)

NETWORK_MODES = ("task", "none")
OFFLINE_NAMESPACE = "/run/multivac-rsi/offline-net"
_CAP_SYS_ADMIN = 1 << 21
_CAP_NET_ADMIN = 1 << 12
# Devices the kernel itself puts in every new network namespace once the matching tunnel module
# is loaded on the node (v02gpu-c2-aime26-20261115b: some Brainbox nodes give each namespace a
# tunl0). Created down and without an address; a namespace holding one is still offline as long
# as nothing routes through it and the task cannot configure it (no CAP_NET_ADMIN).
_FALLBACK_TUNNELS = frozenset({"tunl0", "sit0", "ip6tnl0", "gre0", "gretap0", "erspan0", "ip_vti0",
                               "ip6_vti0", "ip6gre0"})
# Best effort: needs CAP_NET_ADMIN, which Brainbox sandboxes lack.
_LOOPBACK_UP_PY = ("import fcntl,socket,struct\n"
                   "s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)\n"
                   "f=struct.unpack('16sH22x',fcntl.ioctl(s,0x8913,struct.pack('16sH22x',b'lo',0)))[1]\n"
                   "fcntl.ioctl(s,0x8914,struct.pack('16sH22x',b'lo',f|1))\n")
_LOOPBACK_UP = ('if command -v ip >/dev/null 2>&1; then ip link set lo up; '
                'elif command -v python3 >/dev/null 2>&1; then python3 -c "$1"; else exit 3; fi')
_OFFLINE_SETUP = f"""set -eu
missing=""
for tool in unshare nsenter setpriv bash; do command -v "$tool" >/dev/null 2>&1 || missing="$missing $tool"; done
if [ -n "$missing" ]; then echo "offline network needs:$missing" >&2; exit 3; fi
mkdir -p {shlex.quote(os.path.dirname(OFFLINE_NAMESPACE))}
touch {shlex.quote(OFFLINE_NAMESPACE)}
unshare --net={shlex.quote(OFFLINE_NAMESPACE)} true
nsenter --net={shlex.quote(OFFLINE_NAMESPACE)} -- bash -c {shlex.quote(_LOOPBACK_UP)} multivac-rsi-offline \
    {shlex.quote(_LOOPBACK_UP_PY)} >/dev/null 2>&1 || true
"""
# Run inside the namespace: interfaces, effective capabilities, loopback state.
_OFFLINE_CHECK = """export LC_ALL=C
printf 'interfaces=%s\n' "$(tail -n +3 /proc/self/net/dev | cut -d: -f1 | tr -d ' ' | sort | paste -sd, -)"
printf 'capeff=%s\n' "$(sed -n 's/^CapEff:[[:space:]]*//p' /proc/self/status)"
printf 'routed=%s\n' "$( { tail -n +2 /proc/self/net/route | cut -f1; sed 's/.* //' /proc/self/net/ipv6_route 2>/dev/null; } | grep -vx lo | sort -u | paste -sd, -)"
if out=$( (exec 3<>/dev/tcp/127.0.0.1/9) 2>&1 ); then echo loopback=up
else case $out in *refused*) echo loopback=up;; *) echo loopback=down;; esac; fi
"""


def offline_command(command: str) -> str:
    """``command`` run in the offline namespace, unable to leave it."""
    return (f"nsenter --net={shlex.quote(OFFLINE_NAMESPACE)} -- "
            f"setpriv --inh-caps=-sys_admin --bounding-set=-sys_admin -- bash -c {shlex.quote(command)}")


def _lines(messages: Any) -> str:
    return "".join(m.text if m.text.endswith("\n") else m.text + "\n" for m in messages)


def _output(execution: Any) -> tuple[int, str, str]:
    # Exit code as Harbor's OpenSandbox environment infers it.
    code = execution.exit_code
    if code is None:
        code = 1 if execution.error is not None else 0
    return code, _lines(execution.logs.stdout), _lines(execution.logs.stderr)


def _facts(text: str) -> dict[str, str]:
    return dict(line.split("=", 1) for line in text.splitlines() if "=" in line)


_EXECUTORS: dict[int, ThreadPoolExecutor] = {}
_EXECUTORS_LOCK = threading.Lock()


def management_executor(threads: int) -> ThreadPoolExecutor:
    """The process-wide pool of ``threads`` threads for Brainbox management calls."""
    with _EXECUTORS_LOCK:
        executor = _EXECUTORS.get(threads)
        if executor is None:
            executor = _EXECUTORS[threads] = ThreadPoolExecutor(threads, thread_name_prefix="brainbox-management")
        return executor


class BrainboxEnvironment(OpenSandboxEnvironment):
    def __init__(self, environment_dir: Path, environment_name: str, session_id: str, trial_paths: Any,
                 task_env_config: Any, *, project: str, api_base: str | None = None, api_base_env: str | None = None,
                 credential_env: str | None = None, ak_env: str | None = None, sk_env: str | None = None,
                 dockerfile_images: Mapping[str, str] | None = None, cpu: str = "2", memory: str = "4Gi",
                 request_cpu: str | None = None, request_memory: str | None = None,
                 lifecycle_minutes: int = 120, instance_capacity: int = 100, prewarm_size: int = 0,
                 template_prefix: str = "harbor", sandbox_prefix: str = "harbor",
                 management_timeout_sec: float = 60.0, hard_delete: bool = False,
                 record_path: str | None = None, network: str = "task", management_threads: int = 32,
                 ready_poll_interval_sec: float = 2.0, max_download_bytes: int = 64 * 1024 * 1024,
                 **kwargs: Any) -> None:
        if type(max_download_bytes) is not int or max_download_bytes <= 0:
            raise ValueError("max_download_bytes must be a positive integer")
        self._max_download_bytes = max_download_bytes
        if network not in NETWORK_MODES:
            raise ValueError(f"network must be one of {NETWORK_MODES}, got {network!r}")
        if type(management_threads) is not int or management_threads <= 0:
            raise ValueError("management_threads must be a positive integer")
        if isinstance(ready_poll_interval_sec, bool) or not isinstance(ready_poll_interval_sec, (int, float)) \
                or not ready_poll_interval_sec > 0:
            raise ValueError("ready_poll_interval_sec must be a positive number")
        self._network = network
        self._management_executor = management_executor(management_threads)
        self._ready_poll_interval_sec = float(ready_poll_interval_sec)
        for reserved in ("domain", "api_key", "protocol", "use_server_proxy"):
            if reserved in kwargs:
                raise ValueError(f"{reserved} is derived from api_base and the credential variables")
        if (api_base is None) == (api_base_env is None):
            raise ValueError("set exactly one of api_base or api_base_env")
        if api_base is None:
            api_base = os.environ.get(api_base_env, "").replace("\r", "").strip()
            if not api_base:
                raise ValueError(f"{api_base_env} is not set")
        credential = resolve_credential(credential_env, ak_env, sk_env)
        self._brainbox = BrainboxClient(api_base=api_base, project=project, credential=credential,
                                        timeout_s=management_timeout_sec)
        self._dockerfile_images = {str(key).lower(): str(value) for key, value in (dockerfile_images or {}).items()}
        self._template = {"cpu": str(cpu), "memory": str(memory), "request_cpu": request_cpu,
                          "request_memory": request_memory, "lifecycle_minutes": int(lifecycle_minutes),
                          "instance_capacity": int(instance_capacity), "prewarm_size": int(prewarm_size),
                          "name_prefix": template_prefix}
        self._sandbox_prefix = sandbox_prefix
        self._hard_delete = bool(hard_delete)
        self._record_path = Path(record_path) if record_path else None
        self._brainbox_sandbox_id: str | None = None
        domain = sdk_domain(api_base)
        super().__init__(environment_dir, environment_name, session_id, trial_paths, task_env_config,
                         domain=domain, api_key=credential, protocol=domain.split(":", 1)[0],
                         use_server_proxy=True, **kwargs)

    @property
    def capabilities(self) -> EnvironmentCapabilities:
        # Templates carry no GPU; no-network is enforced in the sandbox, allowlists
        # and switching policy between phases are not, so Harbor refuses them.
        return EnvironmentCapabilities(gpus=False, disable_internet=True, mounted=False)

    @property
    def _offline(self) -> bool:
        return self._network == "none" or self._network_disabled

    def _dockerfile_sha256(self) -> str | None:
        path = self._dockerfile_path
        return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None

    def _validate_definition(self) -> None:
        if (self.environment_dir / "docker-compose.yaml").exists() or (self.environment_dir / "docker-compose.yml").exists():
            raise ValueError("BrainboxEnvironment does not support docker-compose tasks")
        if self.task_env_config.docker_image:
            return
        digest = self._dockerfile_sha256()
        if digest is None:
            raise FileNotFoundError("task has neither docker_image nor environment/Dockerfile")
        if digest not in self._dockerfile_images:
            raise ValueError(f"no prepared image is configured for Dockerfile sha256 {digest}")

    def _image(self) -> str:
        return self.task_env_config.docker_image or self._dockerfile_images[self._dockerfile_sha256() or ""]

    def _record(self, event: str, **fields: Any) -> None:
        if self._record_path is None:
            return
        self._record_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {"ts": time.time(), "event": event, "session_id": self.session_id,
                 "project": self._brainbox.project, **fields}
        with self._record_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, sort_keys=True) + "\n")

    def _provision(self) -> str:
        template = dict(self._template)
        resource = self._build_resource()
        if "cpu" in resource:
            template["cpu"] = resource["cpu"]
        if "memory" in resource:
            template["memory"] = resource["memory"]
        spec = environment_spec(self._image(), **template)
        environment, created = self._brainbox.ensure_environment(spec)
        environment_id = str(environment.get("id") or "")
        if not environment_id:
            raise RuntimeError("Brainbox environment response has no id")
        self._record("environment", environment_id=environment_id, name=spec["name"], created=created,
                     image=spec["image"]["uri"])
        name = f"{safe_name(self._sandbox_prefix, 20)}-{safe_name(self.session_id, 24)}-{uuid4().hex[:8]}"
        try:
            sandbox = self._brainbox.create_sandbox(environment_id, name, template["lifecycle_minutes"])
        except Exception:
            # The request may have reached Brainbox: leave the unique name for reconciliation.
            self._record("sandbox_unknown", environment_id=environment_id, name=name)
            raise
        sandbox_id = str(sandbox.get("id") or "")
        if not sandbox_id:
            self._record("sandbox_unknown", environment_id=environment_id, name=name)
            raise RuntimeError(f"Brainbox returned no sandbox id for {name}; reconcile by name")
        self._brainbox_sandbox_id = sandbox_id
        self._record("sandbox", environment_id=environment_id, sandbox_id=sandbox_id, name=name)
        return sandbox_id

    def _release(self, sandbox_id: str, delete: bool) -> None:
        if delete and self._hard_delete:
            self._brainbox.delete_sandbox(sandbox_id)
            self._record("deleted", sandbox_id=sandbox_id)
        else:
            self._brainbox.stop_sandbox(sandbox_id)
            self._record("stopped", sandbox_id=sandbox_id)

    async def _management(self, function: Any, *args: Any) -> Any:
        return await asyncio.get_running_loop().run_in_executor(self._management_executor, function, *args)

    def _release_late(self, provisioning: asyncio.Future) -> None:
        # The start was cancelled while the create request was in flight.
        if provisioning.cancelled() or provisioning.exception() is not None:
            return
        sandbox_id = provisioning.result()
        if self._brainbox_sandbox_id != sandbox_id:
            return  # stop() already released it
        self._brainbox_sandbox_id = None
        self._management_executor.submit(self._release, sandbox_id, False)

    async def _wait_running(self, sandbox_id: str) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._ready_timeout_sec
        while await self._management(self._brainbox.poll_running, sandbox_id) is None:
            if loop.time() >= deadline:
                raise TimeoutError(f"Brainbox sandbox {sandbox_id} not running after {self._ready_timeout_sec}s")
            await asyncio.sleep(self._ready_poll_interval_sec)

    async def _create_sandbox(self, sdk: dict[str, Any]) -> Any:
        provisioning = asyncio.get_running_loop().run_in_executor(self._management_executor, self._provision)
        try:
            sandbox_id = await asyncio.shield(provisioning)
        except asyncio.CancelledError:
            provisioning.add_done_callback(self._release_late)
            raise
        try:
            await self._wait_running(sandbox_id)
            sandbox = await sdk["Sandbox"].connect(
                sandbox_id, connection_config=self._build_connection_config(sdk),
                connect_timeout=timedelta(seconds=self._ready_timeout_sec), skip_health_check=True)
            if not self._skip_health_check:
                await self._wait_until_ready(sandbox)
            await self._apply_network(sandbox, sdk, sandbox_id)
            return sandbox
        except BaseException:
            await self._management(self._release, sandbox_id, False)
            self._brainbox_sandbox_id = None
            raise

    async def _apply_network(self, sandbox: Any, sdk: dict[str, Any], sandbox_id: str) -> None:
        source = "config" if self._network == "none" else "task"
        policy = self._network_policy.network_mode.value
        if not self._offline:
            self._record("network", sandbox_id=sandbox_id, mode="public", source=source, task_policy=policy)
            return
        code, _, err = _output(await sandbox.commands.run(
            _OFFLINE_SETUP, opts=self._build_run_command_opts(sdk, "/", None, 120, "root")))
        if code != 0:
            raise RuntimeError(f"offline network setup failed (exit {code}): {err.strip()[-400:]}")
        # The check runs exactly as task commands will: default user, wrapped.
        code, out, err = _output(await sandbox.commands.run(
            offline_command(_OFFLINE_CHECK), opts=self._build_run_command_opts(sdk, "/", None, 60, None)))
        facts = _facts(out)
        try:
            capeff = int(facts.get("capeff", ""), 16)
        except ValueError:
            capeff = None
        interfaces = [name for name in facts.get("interfaces", "").split(",") if name]
        fallback = sorted(set(interfaces) - {"lo"})
        if (code != 0 or "lo" not in interfaces or facts.get("loopback") not in ("up", "down")
                or capeff is None or capeff & _CAP_SYS_ADMIN
                or (fallback and (not set(fallback) <= _FALLBACK_TUNNELS or capeff & _CAP_NET_ADMIN
                                  or facts.get("routed", None) != ""))):
            raise RuntimeError(f"offline network check failed (exit {code}): {facts} {err.strip()[-400:]}")
        self._record("network", sandbox_id=sandbox_id, mode="none", source=source, task_policy=policy,
                     interfaces=["lo"], loopback=facts["loopback"], capeff=facts["capeff"],
                     **({"unrouted_fallback_devices": fallback} if fallback else {}))

    async def exec(self, command: str, cwd: str | None = None, env: dict[str, str] | None = None,
                   timeout_sec: int | None = None, user: str | int | None = None) -> ExecResult:
        if not self._sandbox:
            raise RuntimeError("Sandbox not found. Please start the environment first.")
        if self._offline:
            resolved = self._resolve_user(user)
            if resolved is not None and self._resolve_uid(resolved) not in (0, None):
                # Entering the namespace needs root; dropping to another user is not implemented.
                raise ValueError(f"offline Brainbox sandboxes run commands as root only, not {resolved!r}")
            command = offline_command(command)
        sdk = self._load_opensandbox()
        code, stdout, stderr = _output(await self._sandbox.commands.run(
            command, opts=self._build_run_command_opts(sdk, cwd, self._merge_env(env), timeout_sec, user)))
        return ExecResult(stdout=stdout, stderr=stderr, return_code=code)

    async def _download_bounded(self, source_path: str, target_path: Path) -> None:
        """Stream one sandbox file to ``target_path``, keeping at most ``max_download_bytes``."""
        stream = await self._sandbox.files.read_bytes_stream(source_path)
        kept, truncated = 0, False
        try:
            with target_path.open("wb") as handle:
                async for chunk in stream:
                    room = self._max_download_bytes - kept
                    if len(chunk) > room:
                        handle.write(chunk[:room])
                        kept += room
                        truncated = True
                        break
                    handle.write(chunk)
                    kept += len(chunk)
        finally:
            close = getattr(stream, "aclose", None)
            if close is not None:
                await close()
        if truncated:
            self.logger.warning("Kept the first %d bytes of %s; it is longer than max_download_bytes",
                                kept, source_path)
            self._record("download_truncated", path=source_path, kept_bytes=kept)

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        if not self._sandbox:
            raise RuntimeError("Sandbox not found. Please start the environment first.")
        target_path = Path(target_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        await self._download_bounded(source_path, target_path)

    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        # Harbor's OpenSandbox download_dir, with each file streamed and bounded.
        if not self._sandbox:
            raise RuntimeError("Sandbox not found. Please start the environment first.")
        sdk = self._load_opensandbox()
        target_dir = Path(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        matches = await self._sandbox.files.search(sdk["SearchEntry"](path=source_dir, pattern="**"))
        for entry in matches:
            relative = PurePosixPath(entry.path).relative_to(PurePosixPath(source_dir))
            local_path = target_dir if relative == PurePosixPath(".") else target_dir / relative
            etype = str(getattr(entry, "entry_type", "") or "").lower()
            is_directory = etype.endswith("directory")
            is_regular = etype.endswith("file")
            if not (is_directory or is_regular):
                is_directory = await self.is_dir(entry.path)
                is_regular = not is_directory and await self.is_file(entry.path)
            if is_directory:
                local_path.mkdir(parents=True, exist_ok=True)
            elif is_regular:
                local_path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    await self._download_bounded(entry.path, local_path)
                except Exception as exc:
                    self.logger.warning("Skipping unreadable entry %s during download_dir: %s", entry.path, exc)
            else:
                self.logger.warning("Skipping non-regular entry %s (type=%r) during download_dir.",
                                    entry.path, etype or "unknown")

    async def _safe_kill(self, sandbox: Any) -> None:
        # The SDK kill deletes; Brainbox teardown is owned by _release.
        try:
            await sandbox.close()
        except Exception:
            pass

    async def stop(self, delete: bool) -> None:
        sandbox, self._sandbox = self._sandbox, None
        try:
            if sandbox is not None:
                await sandbox.close()
        finally:
            sandbox_id, self._brainbox_sandbox_id = self._brainbox_sandbox_id, None
            if sandbox_id:
                await self._management(self._release, sandbox_id, delete)
