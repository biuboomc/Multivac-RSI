"""Brainbox management API: environment templates and sandbox lifecycle.

Brainbox serves the OpenSandbox data plane (commands and files through the
OpenSandbox SDK) behind its own management layer: every call is scoped to a
project, sandboxes are created from immutable environment templates, and the
credential is an ``ak:sk`` pair sent in ``OPEN-SANDBOX-API-KEY``. Callers pass
the names of the environment variables that hold the credential, never the
value. Responses are returned with access tokens removed.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from typing import Any, Callable, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

Transport = Callable[[str, str, Mapping[str, str], "bytes | None", float], "tuple[int, bytes]"]

SYSTEM_PORT = 44772
_IMMUTABLE_FIELDS = ("image", "entrypoint", "env", "resources", "resourceRequests", "ports",
                     "volumes", "defaultLifecycleMinutes", "instanceCapacity", "prewarmSize")
_RUNNING = {"running", "ready"}
_TERMINAL = {"failed", "stopped", "terminated", "expired", "error"}
_SECRET_KEYS = {"accesstoken", "apikey", "authorization", "password", "secret", "token"}


class BrainboxError(RuntimeError):
    pass


class BrainboxHTTPError(BrainboxError):
    def __init__(self, status: int, method: str, path: str, detail: str) -> None:
        super().__init__(f"Brainbox {method} {path} returned HTTP {status}: {detail}")
        self.status = status


def resolve_credential(credential_env: str | None = None, ak_env: str | None = None,
                       sk_env: str | None = None, environ: Mapping[str, str] | None = None) -> str:
    """Read the ``ak:sk`` credential from the configured variable names."""
    env = os.environ if environ is None else environ
    if credential_env:
        value = str(env.get(credential_env) or "").strip()
        if value:
            return value
    if ak_env and sk_env:
        ak, sk = str(env.get(ak_env) or "").strip(), str(env.get(sk_env) or "").strip()
        if ak and sk:
            return f"{ak}:{sk}"
    names = [name for name in (credential_env, ak_env, sk_env) if name]
    raise BrainboxError(f"Brainbox credential is not set in {names or 'any configured variable'}")


def normalize_api_base(value: str) -> str:
    base = str(value or "").strip().rstrip("/")
    if not base.startswith(("http://", "https://")):
        raise ValueError("Brainbox api_base must use http:// or https://")
    return base if base.endswith("/v1") else base + "/v1"


def sdk_domain(api_base: str) -> str:
    """The OpenSandbox SDK domain is the API base without ``/v1``."""
    return normalize_api_base(api_base)[:-3].rstrip("/")


def redact(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: ("<redacted>" if str(key).lower().replace("_", "") in _SECRET_KEYS else redact(item))
                for key, item in value.items()}
    if isinstance(value, list):
        return [redact(item) for item in value]
    return value


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def safe_name(value: str, limit: int = 48) -> str:
    cleaned = re.sub(r"[^a-z0-9-]+", "-", str(value).lower()).strip("-")
    return cleaned[:limit].strip("-") or "sandbox"


def environment_spec(image: str, *, cpu: str, memory: str, lifecycle_minutes: int,
                     name_prefix: str = "sandbox", request_cpu: str | None = None,
                     request_memory: str | None = None, entrypoint: Sequence[str] | None = None,
                     ports: Sequence[Mapping[str, Any]] | None = None, instance_capacity: int = 100,
                     prewarm_size: int = 0, placeholder_max_s: int | None = None) -> dict[str, Any]:
    """An environment template whose name is derived from its immutable fields.

    Without an ``entrypoint`` the sandbox is kept alive by a finite sleep
    bounded by its lifecycle (``multivac_rsi.compute.placeholder``).
    """
    if not 3 <= int(lifecycle_minutes) <= 1440:
        raise ValueError("lifecycle_minutes must be in range 3..1440")
    if bool(request_cpu) != bool(request_memory):
        raise ValueError("request_cpu and request_memory must be given together")
    if entrypoint:
        command = [str(item) for item in entrypoint]
    else:
        from multivac_rsi.compute.placeholder import PlaceholderBound
        bound = PlaceholderBound.from_options(placeholder_max_s)
        command = bound.argv(int(lifecycle_minutes) * 60)
    if not command or not all(item.strip() for item in command):
        raise ValueError("entrypoint must contain non-empty arguments")
    port_list = [dict(item) for item in (ports or ())]
    if not any(int(item.get("containerPort", 0)) == SYSTEM_PORT for item in port_list):
        port_list.insert(0, {"containerPort": SYSTEM_PORT, "purpose": "system service"})
    spec: dict[str, Any] = {
        "image": {"uri": image}, "entrypoint": command, "resources": {"cpu": str(cpu), "memory": str(memory)},
        "ports": port_list, "defaultLifecycleMinutes": int(lifecycle_minutes),
        "instanceCapacity": int(instance_capacity), "prewarmSize": int(prewarm_size),
    }
    if request_cpu and request_memory:
        spec["resourceRequests"] = {"cpu": str(request_cpu), "memory": str(request_memory)}
    digest = hashlib.sha256(_canonical(spec).encode()).hexdigest()[:16]
    return {"name": f"{safe_name(name_prefix)}-{digest}", **spec}


def _urllib_transport(method: str, url: str, headers: Mapping[str, str], data: bytes | None,
                      timeout: float) -> tuple[int, bytes]:
    try:
        with urlopen(Request(url, data=data, headers=dict(headers), method=method), timeout=timeout) as response:
            return response.status, response.read()
    except HTTPError as error:
        return error.code, error.read()
    except URLError as error:
        raise BrainboxError(f"Brainbox connection failed: {error.reason}") from error


def _state(info: Mapping[str, Any]) -> str:
    status = info.get("status")
    state = status.get("state") if isinstance(status, Mapping) else status
    return str(info.get("runState") or state or "").lower()


class BrainboxClient:
    def __init__(self, *, api_base: str, project: str, credential: str, timeout_s: float = 60.0,
                 transport: Transport | None = None, user_agent: str = "multivac-rsi-brainbox/1") -> None:
        if not str(project or "").strip():
            raise ValueError("Brainbox project must not be empty")
        if not credential:
            raise ValueError("Brainbox credential must not be empty")
        if any(ch.isspace() or not ch.isprintable() for ch in credential):
            # Header libraries echo rejected values in their errors; refuse before any request.
            raise ValueError("Brainbox credential contains whitespace or control characters "
                             "(check the variable for CRLF line endings)")
        self.api_base = normalize_api_base(api_base)
        self.project = str(project).strip()
        self._credential = credential
        self.timeout_s = float(timeout_s)
        self._transport = transport or _urllib_transport
        self._user_agent = user_agent

    @property
    def credential(self) -> str:
        """For the OpenSandbox SDK connection only; never log it."""
        return self._credential

    def _scrub(self, text: str) -> str:
        text = text.replace(self._credential, "<redacted>")
        for part in self._credential.split(":"):
            if len(part) >= 6:
                text = text.replace(part, "<redacted>")
        return text

    def request(self, method: str, path: str, *, payload: Mapping[str, Any] | None = None,
                query: Mapping[str, Any] | None = None, expected: Sequence[int] = (200,)) -> Any:
        params: dict[str, Any] = {"project": self.project}
        params.update({key: value for key, value in (query or {}).items() if value is not None})
        url = f"{self.api_base}/{path.lstrip('/')}?{urlencode(params, doseq=True)}"
        headers = {"Accept": "application/json", "OPEN-SANDBOX-API-KEY": self._credential,
                   "User-Agent": self._user_agent}
        data = None
        if payload is not None:
            data = (_canonical(payload) + "\n").encode()
            headers["Content-Type"] = "application/json"
        try:
            status, body = self._transport(method.upper(), url, headers, data, self.timeout_s)
        except BrainboxError as error:
            raise BrainboxError(self._scrub(str(error))) from None
        except Exception as error:
            # Never chain the original: its message or traceback may carry the header value.
            raise BrainboxError(f"Brainbox {method.upper()} {path} failed: "
                                f"{type(error).__name__}: {self._scrub(str(error))}") from None
        text = body.decode("utf-8", "replace")
        if status not in expected:
            raise BrainboxHTTPError(status, method.upper(), path, self._scrub(text[:2000]).strip() or "<empty>")
        if not text.strip():
            return {}
        try:
            return json.loads(text)
        except json.JSONDecodeError as error:
            raise BrainboxError(f"Brainbox {method.upper()} {path} returned invalid JSON") from error

    def _pages(self, path: str, query: Mapping[str, Any]) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for page in range(1, 10001):
            response = self.request("GET", path, query={**query, "page": page, "pageSize": 200})
            if not isinstance(response, Mapping) or not isinstance(response.get("items") or [], list):
                raise BrainboxError(f"Brainbox {path} list response is malformed")
            items.extend(dict(item) for item in response.get("items") or [])
            pagination = response.get("pagination")
            if not (isinstance(pagination, Mapping) and pagination.get("hasNextPage")):
                return items
        raise BrainboxError(f"Brainbox {path} pagination exceeded 10000 pages")

    def list_environments(self, keyword: str | None = None) -> list[dict[str, Any]]:
        return self._pages("/sandbox-environments", {"keyword": keyword})

    def list_sandboxes(self, **filters: Any) -> list[dict[str, Any]]:
        return self._pages("/sandboxes", filters)

    @staticmethod
    def _same_environment(existing: Mapping[str, Any], requested: Mapping[str, Any]) -> bool:
        def normalized(field: str, record: Mapping[str, Any]) -> Any:
            value = record.get(field)
            if field == "image" and isinstance(value, Mapping):
                return {"uri": value.get("uri")}
            if field == "env":
                return value or {}
            if field == "volumes":
                return value or []
            if field == "resourceRequests":
                return value or record.get("resources")
            if field == "ports":
                return [{"containerPort": item.get("containerPort"), "purpose": item.get("purpose")}
                        for item in (value or [])]
            return value
        return all(normalized(field, existing) == normalized(field, requested) for field in _IMMUTABLE_FIELDS)

    def ensure_environment(self, spec: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
        """Reuse the template with this exact name and immutable fields, else create it."""
        name = str(spec.get("name") or "")
        if not name:
            raise ValueError("environment spec requires a name")

        def existing() -> dict[str, Any] | None:
            matches = [item for item in self.list_environments(keyword=name) if item.get("name") == name]
            if len(matches) > 1:
                raise BrainboxError(f"multiple Brainbox environments are named {name!r}")
            if matches and not self._same_environment(matches[0], spec):
                raise BrainboxError(f"Brainbox environment {name!r} has different immutable fields")
            return matches[0] if matches else None

        found = existing()
        if found is not None:
            return found, False
        try:
            return dict(self.request("POST", "/sandbox-environments", payload=spec, expected=(201,))), True
        except BrainboxHTTPError as error:
            if error.status != 409:
                raise
            for attempt in range(3):
                found = existing()
                if found is not None:
                    return found, False
                time.sleep(0.2 * (attempt + 1))
            raise

    def create_sandbox(self, environment_id: str, name: str, lifecycle_minutes: int) -> dict[str, Any]:
        return dict(self.request("POST", "/sandboxes", expected=(202,), payload={
            "environmentId": environment_id, "name": name, "lifecycleMinutes": int(lifecycle_minutes)}))

    def get_sandbox(self, sandbox_id: str) -> dict[str, Any]:
        return dict(self.request("GET", f"/sandboxes/{sandbox_id}"))

    def stop_sandbox(self, sandbox_id: str) -> None:
        self.request("POST", f"/sandboxes/{sandbox_id}/stop", expected=(204,))

    def delete_sandbox(self, sandbox_id: str) -> None:
        self.request("DELETE", f"/sandboxes/{sandbox_id}", expected=(204,))

    def poll_running(self, sandbox_id: str) -> dict[str, Any] | None:
        """One status check: the redacted record once running, None while it is still starting."""
        info = self.get_sandbox(sandbox_id)
        state = _state(info)
        if state in _RUNNING:
            return redact(info)
        if state in _TERMINAL:
            raise BrainboxError(f"Brainbox sandbox {sandbox_id} entered {state} before running")
        return None

    def wait_running(self, sandbox_id: str, timeout_s: float, interval_s: float = 2.0,
                     sleep: Callable[[float], None] = time.sleep,
                     clock: Callable[[], float] = time.monotonic) -> dict[str, Any]:
        deadline = clock() + timeout_s
        while True:
            info = self.poll_running(sandbox_id)
            if info is not None:
                return info
            if clock() >= deadline:
                raise TimeoutError(f"Brainbox sandbox {sandbox_id} not running after {timeout_s}s")
            sleep(interval_s)
