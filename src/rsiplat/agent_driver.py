"""Agent model drivers.

The RSI platform has two independent model roles:

* the **agent driver** produces the controller's next turn; and
* the **target model** is trained, deployed and evaluated by a task package.

This module only implements the first role.  A local vLLM/SGLang endpoint is
an ``OpenAICompatibleDriver`` with ``kind='local_serve'``; it is not inferred
from a target generation's ``serve_url``.  Keeping the two explicit prevents
an accidentally newly-trained model from becoming its own controller.
"""

from __future__ import annotations

import json
import os
import socket
import time
from dataclasses import dataclass, field
from typing import Callable, Mapping, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from rsiplat.generation_limits import DEFAULT_MAX_TOKENS

class AgentDriver(Protocol):
    """Minimal host-side contract for the model that drives the agent."""

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> str: ...

    def health(self) -> bool: ...

    def describe(self) -> Mapping[str, object]: ...

    def fingerprint(self) -> str | None:
        """Return the controller model fingerprint, if known."""


#: Inference operation per supported API protocol (relative to the base URL).
OPERATIONS = {"chat_completions": "/chat/completions", "responses": "/responses", "messages": "/messages"}


@dataclass(frozen=True)
class AgentDriverSpec:
    """Serializable driver selection used by Host and AgentHarness.

    ``base_url`` is an OpenAI-compatible API base (usually ending in ``/v1``).
    ``api_key_env`` names a host-side environment variable.  The key is read
    only while making the request or starting a harness and is never included
    in ``to_dict``/``describe`` output.

    ``reasoning_allowance`` declares output tokens a reasoning model spends on
    hidden thinking before visible text.  ``complete`` adds it to the caller's
    visible-output limit so a protocol written for non-reasoning models (for
    example a 1024-token monitor verdict) is not truncated by hidden tokens.
    """

    kind: str = "local_serve"
    base_url: str = ""
    model: str = ""
    api_key_env: str = ""
    timeout_s: float = 120.0
    health_path: str = "/models"
    output_limit_parameter: str = "max_tokens"
    api_protocol: str = "chat_completions"
    reasoning_allowance: int = 0

    def __post_init__(self) -> None:
        if not self.base_url.strip():
            raise ValueError("agent driver base_url is required")
        if self.timeout_s <= 0:
            raise ValueError("agent driver timeout_s must be positive")
        if self.kind not in {"local_serve", "openai_compatible"}:
            raise ValueError(f"unknown agent driver kind: {self.kind!r}")
        if self.api_protocol not in OPERATIONS:
            raise ValueError("agent driver api_protocol is invalid")
        parameters = {"responses": {"max_output_tokens"}, "messages": {"max_tokens"}}.get(
            self.api_protocol, {"max_tokens", "max_completion_tokens"})
        if self.output_limit_parameter not in parameters:
            raise ValueError("agent driver output_limit_parameter is invalid")
        if type(self.reasoning_allowance) is not int or self.reasoning_allowance < 0:
            raise ValueError("agent driver reasoning_allowance must be a non-negative integer")

    @property
    def normalized_base_url(self) -> str:
        return self.base_url.rstrip("/")

    @property
    def operation(self) -> str:
        """The one inference operation this driver's protocol uses."""
        return OPERATIONS[self.api_protocol]

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "base_url": self.normalized_base_url,
            "model": self.model,
            "api_key_env": self.api_key_env,
            "timeout_s": self.timeout_s,
            "health_path": self.health_path,
            "output_limit_parameter": self.output_limit_parameter,
            "api_protocol": self.api_protocol,
            # Omitted at the default so existing driver identities are unchanged.
            **({"reasoning_allowance": self.reasoning_allowance} if self.reasoning_allowance else {}),
        }

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "AgentDriverSpec":
        """One compatibility mapping; configured runtime specs take precedence."""
        src = os.environ if env is None else env
        try:
            timeout = float(src.get("RSI_AGENT_TIMEOUT_S", "120"))
        except ValueError:
            timeout = 120.0
        protocol = src.get("RSI_AGENT_API_PROTOCOL", "chat_completions")
        parameter = src.get("RSI_AGENT_OUTPUT_LIMIT_PARAMETER") or (
            "max_output_tokens" if protocol == "responses" else "max_tokens")
        return cls(
            kind=(src.get("RSI_AGENT_DRIVER") or "local_serve").strip().lower(),
            base_url=(src.get("RSI_AGENT_BASE_URL") or src.get("RSI_AGENT_SERVE_URL")
                      or src.get("RSI_SERVE_URL") or src.get("OPENAI_BASE_URL") or "").strip(),
            model=(src.get("RSI_AGENT_MODEL") or src.get("RSI_CODEX_MODEL")
                   or src.get("OPENAI_MODEL") or "").strip(),
            api_key_env=(src.get("RSI_AGENT_API_KEY_ENV") or "").strip(),
            timeout_s=timeout, health_path=src.get("RSI_AGENT_HEALTH_PATH", "/models"),
            output_limit_parameter=parameter, api_protocol=protocol,
        )


@dataclass
class DriverUsage:
    requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    failures: int = 0

    def __call__(self) -> dict[str, int]:
        """Expose the stable ``usage()`` contract while keeping legacy access."""
        return self.to_dict()

    def to_dict(self) -> dict[str, int]:
        return {
            "requests": self.requests,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "failures": self.failures,
        }


Opener = Callable[..., object]


class OpenAICompatibleDriver:
    """HTTP driver for vLLM, SGLang, LiteLLM, NewAPI, or similar servers.

    The implementation intentionally uses the standard library so the core
    platform does not require an SDK.  The server may be local or remote; the
    difference is recorded in ``kind`` and policy can reject remote endpoints
    when a task requires a local-only controller.
    """

    def __init__(
        self,
        spec: AgentDriverSpec,
        *,
        api_key: str | None = None,
        opener: Opener | None = None,
        budget=None,
        request_token_bound: Callable[[str, bytes], int] | None = None,
        request_context=None,
        request_prepare: Callable[[str, bytes], bytes] | None = None,
    ) -> None:
        self.spec = spec
        self._api_key = api_key
        self._opener = opener or urlopen
        if (budget is None) != (request_token_bound is None):
            raise ValueError('metered driver requires both Budget and an enforced request-bound transport')
        if request_token_bound is not None and not callable(request_token_bound):
            raise ValueError('driver request-bound transport must be callable')
        from rsiplat.driver_requests import BudgetedDriverRequests
        self._request_budget = BudgetedDriverRequests(budget) if budget is not None else None
        self._request_token_bound = request_token_bound
        if request_prepare is not None and request_token_bound is None:
            raise ValueError('driver request preparation belongs to an enforced request-bound transport')
        self._request_prepare = request_prepare
        if request_context is not None and budget is None:raise ValueError('driver request context requires metered admission')
        if request_context is not None and not callable(request_context):raise ValueError('driver request context must be callable')
        from contextlib import nullcontext
        self._request_context=request_context or nullcontext
        self.usage = DriverUsage()
        self._model_fingerprint: str | None = None

    @property
    def request_budget_owner(self):
        """Host composition can avoid charging an additional text estimate."""
        return self._request_budget.budget if self._request_budget is not None else None

    @classmethod
    def local_serve(
        cls,
        base_url: str,
        *,
        model: str,
        timeout_s: float = 120.0,
        api_key: str | None = None,
        opener: Opener | None = None,
        budget=None,
        request_token_bound: Callable[[str, bytes], int] | None = None,
    ) -> "OpenAICompatibleDriver":
        return cls(
            AgentDriverSpec(
                kind="local_serve",
                base_url=base_url,
                model=model,
                timeout_s=timeout_s,
            ),
            api_key=api_key,
            opener=opener,
            budget=budget,
            request_token_bound=request_token_bound,
        )

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "OpenAICompatibleDriver":
        src = os.environ if env is None else env
        spec = AgentDriverSpec.from_env(src)
        key_env = spec.api_key_env
        key = src.get(key_env) if key_env else (src.get("RSI_AGENT_API_KEY") or None)
        return cls(spec, api_key=key)

    def _request(self, path: str, payload: bytes | None = None) -> dict:
        if payload is not None and self._request_budget is not None:
            from rsiplat.driver_requests import openai_usage_tokens
            if path not in set(OPERATIONS.values()):
                raise ValueError('unsupported metered driver operation')
            with self._request_context():
                return self._request_budget.execute(operation=path, payload=payload,
                    token_bound=self._request_token_bound(path, payload),
                    send=lambda: self._send_request(path, payload),
                    usage=lambda response: openai_usage_tokens(response, protocol=self.spec.api_protocol))
        return self._send_request(path, payload)

    def _auth_headers(self) -> dict[str, str]:
        if not self._api_key:
            return {}
        headers = {"Authorization": f"Bearer {self._api_key}"}
        if self.spec.api_protocol == "messages":
            # Anthropic-style endpoints authenticate with x-api-key and a version.
            headers.update({"x-api-key": self._api_key, "anthropic-version": "2023-06-01"})
        return headers

    def forward_request(self, payload: bytes, *, request_id: str | None = None) -> Mapping[str, object]:
        """Host transport for an already serialized non-streaming request."""
        if self._request_budget is None:
            raise ValueError('forwarded driver requests require request-budget admission')
        if not isinstance(payload, bytes):
            raise ValueError('forwarded driver requests require exact serialized request bytes')
        payload = self._prepared(payload)
        def pairs(items):
            result = {}
            for key, value in items:
                if key in result:
                    raise ValueError('duplicate driver request JSON key')
                result[key] = value
            return result
        body = json.loads(payload, object_pairs_hook=pairs)
        if not isinstance(body, dict) or body.get('stream') not in (None, False) or body.get('model') != self.spec.model:
            raise ValueError('forwarded request must bind the selected driver model without streaming')
        from rsiplat.driver_requests import openai_usage_tokens
        path = self.spec.operation
        with self._request_context():
            return self._request_budget.execute(operation=path, payload=payload,
                token_bound=self._request_token_bound(path, payload), send=lambda: self._send_request(path, payload),
                usage=lambda response: openai_usage_tokens(response, protocol=self.spec.api_protocol),
                request_id=request_id)

    def _prepared(self, payload: bytes) -> bytes:
        """The request as the bound transport sends it; it may add the declared output allowance."""
        if self._request_prepare is None:
            return payload
        prepared = self._request_prepare(self.spec.operation, payload)
        if not isinstance(prepared, bytes):
            raise ValueError('driver request preparation must return request bytes')
        return prepared

    def _send_request(self, path: str, payload: bytes | None = None) -> dict:
        headers = {"Accept": "application/json"}
        if payload is not None:
            headers["Content-Type"] = "application/json"
        headers.update(self._auth_headers())
        req = Request(self.spec.normalized_base_url + path, data=payload, headers=headers,
                      method="POST" if payload is not None else "GET")
        try:
            with self._opener(req, timeout=self.spec.timeout_s) as resp:  # type: ignore[call-arg]
                raw = resp.read()
        except (HTTPError, URLError, OSError, TimeoutError, socket.timeout):
            raise
        def pairs(items):
            value = {}
            for key, child in items:
                if key in value:
                    raise ValueError('duplicate provider response JSON key')
                value[key] = child
            return value
        def constant(_):
            raise ValueError('nonfinite provider response JSON value')
        return json.loads(raw.decode("utf-8"), object_pairs_hook=pairs, parse_constant=constant)

    def stream_request(self, payload: bytes, *, reject_unresolved: bool = False, request_id: str | None = None):
        """Host transport for already serialized SSE requests.

        Requires the metered transport configuration. Streaming usage lives in
        the request ledger; the legacy complete()-only usage counter is separate.
        This entry point does not yet route DSH's own internal provider.
        """
        if self._request_budget is None:
            raise ValueError('streaming driver requires request-budget admission')
        if not isinstance(payload, bytes):
            raise ValueError('streaming driver requires exact serialized request bytes')
        payload = self._prepared(payload)
        def pairs(items):
            result = {}
            for key, value in items:
                if key in result:
                    raise ValueError('duplicate driver request JSON key')
                result[key] = value
            return result
        def constant(_):
            raise ValueError('nonfinite driver request JSON value')
        body = json.loads(payload, object_pairs_hook=pairs, parse_constant=constant)
        if not isinstance(body, dict) or body.get('stream') is not True or body.get('model') != self.spec.model:
            raise ValueError('streaming request must bind the selected driver model')
        path = self.spec.operation
        def guarded_stream():
            with self._request_context():
                yield from self._request_budget.execute_stream(operation=path,payload=payload,
                    token_bound=self._request_token_bound(path,payload),protocol=self.spec.api_protocol,
                    send=lambda:self._send_stream_request(path,payload),reject_unresolved=reject_unresolved,request_id=request_id)
        return guarded_stream()

    def _send_stream_request(self, path: str, payload: bytes):
        from rsiplat.driver_requests import DriverUsageUnavailable
        headers = {'Accept': 'text/event-stream', 'Content-Type': 'application/json'}
        headers.update(self._auth_headers())
        request = Request(self.spec.normalized_base_url+path, data=payload, headers=headers, method='POST')
        with self._opener(request, timeout=self.spec.timeout_s) as response:
            if response.headers.get_content_type() != 'text/event-stream':
                raise DriverUsageUnavailable('provider did not return an SSE stream')
            while True:
                chunk = response.read(8192)
                if not chunk:
                    break
                yield chunk

    def complete(self, prompt: str, *, system: str | None = None,
                 max_tokens: int = DEFAULT_MAX_TOKENS) -> str:
        messages: list[dict[str, str]] = []
        if system and self.spec.api_protocol != "messages":
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        input_field = "input" if self.spec.api_protocol == "responses" else "messages"
        body = {"model": self.spec.model, input_field: messages,
                self.spec.output_limit_parameter: int(max_tokens) + self.spec.reasoning_allowance}
        if system and self.spec.api_protocol == "messages":
            body["system"] = system
        result = self.request_json(self.spec.operation, body)
        if self.spec.api_protocol == "messages":
            blocks = [block for block in result.get("content", ()) if isinstance(block, dict) and block.get("type") == "text"]
            text = "".join(str(block.get("text") or "") for block in blocks) if blocks else None
        elif self.spec.api_protocol == "responses":
            blocks = [block for item in result.get("output", ()) if isinstance(item, dict)
                      and item.get("type") == "message" for block in item.get("content", ())
                      if isinstance(block, dict) and block.get("type") == "output_text"]
            text = "".join(str(block.get("text") or "") for block in blocks) if blocks else None
        else:
            choices = result.get("choices") or []
            if not choices or not isinstance(choices[0], dict):
                raise RuntimeError("agent driver returned no choices")
            message = choices[0].get("message") or {}
            text = message.get("content") if isinstance(message, dict) else None
        if not isinstance(text, str):
            raise RuntimeError("agent driver returned no message content")
        return text

    def request_json(self, operation: str, payload: Mapping[str, object]) -> Mapping[str, object]:
        """Exact configured inference dialect; original reasoning/tool fields survive.

        Useful to trusted evaluators and deployment probes that must inspect
        the original response rather than require final assistant text.
        """
        if operation!=self.spec.operation or not isinstance(payload,Mapping) or payload.get('model')!=self.spec.model:
            raise ValueError('inference operation/model differs from configured client')
        body=json.dumps(dict(payload)).encode('utf-8')
        self.usage.requests += 1
        try:
            result = self._request(operation, body)
        except Exception:
            self.usage.failures += 1
            raise
        usage = result.get("usage") or {}
        self.usage.prompt_tokens += int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        self.usage.completion_tokens += int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        return result

    def health(self) -> bool:
        try:
            result = self._request(self.spec.health_path)
        except Exception:
            return False
        models = result.get("data") if isinstance(result, dict) else None
        if isinstance(models, list) and models:
            mid = models[0].get("id") if isinstance(models[0], dict) else None
            if mid:
                self._model_fingerprint = str(mid)
        return True

    def describe(self) -> Mapping[str, object]:
        return {
            "kind": self.spec.kind,
            "base_url": self.spec.normalized_base_url,
            "model": self.spec.model,
            "model_fingerprint": self._model_fingerprint,
            "usage": self.usage.to_dict(),
            "api_key_configured": bool(self._api_key),
        }

    def fingerprint(self) -> str | None:
        """Stable controller identity without exposing endpoint credentials."""
        return self._model_fingerprint or (self.spec.model.strip() or None)


def driver_env(spec: AgentDriverSpec) -> dict[str, str]:
    """Map a driver spec to harness environment without carrying secrets.

    All supported harnesses already speak OpenAI-compatible APIs.  This helper
    centralizes the endpoint/model mapping so a local serve is selected once,
    rather than by provider-specific ad-hoc environment variables.
    """
    base = spec.normalized_base_url
    out = {
        "RSI_AGENT_DRIVER": spec.kind,
        "RSI_AGENT_BASE_URL": base,
        "RSI_AGENT_MODEL": spec.model,
        "RSI_AGENT_TIMEOUT_S": str(spec.timeout_s),
        "RSI_AGENT_OUTPUT_LIMIT_PARAMETER": spec.output_limit_parameter,
        "RSI_AGENT_API_PROTOCOL": spec.api_protocol,
        "OPENAI_BASE_URL": base,
        "RSI_CODEX_BASE_URL": base,
        "DSH_BASE_URL": base,
        "RSI_OPENCODE_BASE_URL": base,
        "RSI_PI_BASE_URL": base,
    }
    if spec.model:
        out.update({
            "OPENAI_MODEL": spec.model,
            "RSI_CODEX_MODEL": spec.model,
            "DSH_MODEL": spec.model,
            "RSI_OPENCODE_MODEL": spec.model,
            "RSI_PI_MODEL": spec.model,
        })
    return out


__all__ = ["AgentDriver", "AgentDriverSpec", "DriverUsage", "OpenAICompatibleDriver", "driver_env"]
