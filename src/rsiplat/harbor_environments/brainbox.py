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
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from datetime import timedelta
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4

from harbor.environments.capabilities import EnvironmentCapabilities
from harbor.environments.opensandbox import OpenSandboxEnvironment

from rsiplat.sandboxes.brainbox import (BrainboxClient, environment_spec, resolve_credential, safe_name,
                                        sdk_domain)


class BrainboxEnvironment(OpenSandboxEnvironment):
    def __init__(self, environment_dir: Path, environment_name: str, session_id: str, trial_paths: Any,
                 task_env_config: Any, *, project: str, api_base: str | None = None, api_base_env: str | None = None,
                 credential_env: str | None = None, ak_env: str | None = None, sk_env: str | None = None,
                 dockerfile_images: Mapping[str, str] | None = None, cpu: str = "2", memory: str = "4Gi",
                 request_cpu: str | None = None, request_memory: str | None = None,
                 lifecycle_minutes: int = 120, instance_capacity: int = 100, prewarm_size: int = 0,
                 template_prefix: str = "harbor", sandbox_prefix: str = "harbor",
                 management_timeout_sec: float = 60.0, hard_delete: bool = False,
                 record_path: str | None = None, **kwargs: Any) -> None:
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
        # Templates carry no GPU or egress policy; refuse tasks that need them.
        return EnvironmentCapabilities(gpus=False, disable_internet=False, mounted=False)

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
        self._brainbox.wait_running(sandbox_id, self._ready_timeout_sec)
        return sandbox_id

    def _release(self, sandbox_id: str, delete: bool) -> None:
        if delete and self._hard_delete:
            self._brainbox.delete_sandbox(sandbox_id)
            self._record("deleted", sandbox_id=sandbox_id)
        else:
            self._brainbox.stop_sandbox(sandbox_id)
            self._record("stopped", sandbox_id=sandbox_id)

    async def _create_sandbox(self, sdk: dict[str, Any]) -> Any:
        sandbox_id = await asyncio.to_thread(self._provision)
        try:
            sandbox = await sdk["Sandbox"].connect(
                sandbox_id, connection_config=self._build_connection_config(sdk),
                connect_timeout=timedelta(seconds=self._ready_timeout_sec), skip_health_check=True)
            if not self._skip_health_check:
                await self._wait_until_ready(sandbox)
            return sandbox
        except BaseException:
            await asyncio.to_thread(self._release, sandbox_id, False)
            self._brainbox_sandbox_id = None
            raise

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
                await asyncio.to_thread(self._release, sandbox_id, delete)
