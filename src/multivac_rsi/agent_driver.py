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
import logging
import math
import os
import re
import socket
import time
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Mapping, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from multivac_rsi.generation_limits import DEFAULT_MAX_TOKENS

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


def _accepts_keyword(func, name: str) -> bool:
    """Whether ``func`` takes ``name`` as a keyword; False when it cannot be read."""
    import inspect
    if func is None:
        return False
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


#: Inference operation per supported API protocol (relative to the base URL).
OPERATIONS = {"chat_completions": "/chat/completions", "responses": "/responses", "messages": "/messages"}

#: The key billed one call at the endpoint named in the reading.
BILLED = "billed"
#: The endpoint answered and refused: this key will not bill a call there.
COULD_NOT_BILL = "could_not_bill"
#: A precondition was missing, so nothing at all was established either way.
NOT_PROBED = "not_probed"

#: Body fields that have carried a remaining balance, innermost first.
#: Measured against the real new-api gateway on 2026-11-09: **none of these
#: appear**. Its 403 body is ``{"error": {"code", "message", "param",
#: "type"}}`` and the balance exists only inside the prose message, so on that
#: gateway :data:`_BALANCE_IN_TEXT` is the only path that fires. They are kept
#: because a gateway that states a balance in a field of its own is the easier
#: case, not because one has been seen doing it.
_BALANCE_FIELDS = ("balance", "user_quota", "remaining_quota", "quota_remaining",
                   "remaining", "credit", "credits", "quota")
#: A balance stated in prose rather than in a field of its own. new-api writes
#: its quota refusals in Chinese, so both spellings are matched.
#:
#: The gap is **lazy**. Greedy, ``\D{0,24}`` eats the minus sign of a negative
#: balance before the capture is tried, and the real reading this was built
#: from is ``remaining quota: ＄-0.033030`` -- an overdrawn account that was
#: reported as ``0.033030 remaining``, which reads as money in hand. A sign is
#: the one character in a balance that must not be dropped.
_BALANCE_IN_TEXT = re.compile(
    r"(?:balance|quota|credit|余额|额度)\D{0,24}?(-?\d+(?:\.\d+)?)", re.IGNORECASE)
#: How long a pre-flight waits. Deliberately not ``spec.timeout_s``: that is an
#: inference deadline (7200s in every shipped example) and a pre-flight that
#: inherits it stops being a pre-flight -- it becomes a two-hour hang in front
#: of a launch, which is the failure mode it exists to prevent.
PROBE_TIMEOUT_S = 30.0
#: The Responses API refuses ``max_output_tokens`` below this.
RESPONSES_MIN_OUTPUT_TOKENS = 16

#: Statuses that say "not now", not "not this request": rate limiting and the
#: gateway/upstream 5xx family. Every other 4xx is a statement about the
#: request itself (key, model, body) and sending it again changes nothing.
RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})
#: Defaults for :class:`AgentDriverSpec`'s retry fields. Four attempts with
#: 2s/4s/8s between them ride out a gateway blip (v02cpu-flashrsi-20261114a
#: lost two improving rounds to one 502) without hiding an outage.
DEFAULT_RETRY_ATTEMPTS = 4
DEFAULT_RETRY_BASE_DELAY_S = 2.0
DEFAULT_RETRY_MAX_DELAY_S = 30.0
#: Transport failures urllib raises *before any response is read*. urllib
#: wraps errors from connecting and sending the request in ``URLError``; an
#: error while reading the status line or body (a read timeout, a reset after
#: the request was delivered) surfaces unwrapped. Only the wrapped ones are
#: resent: a request the provider may already be generating for is never sent
#: twice, because a second send could bill twice for one answer.
_RETRYABLE_TRANSPORT = (ConnectionRefusedError, ConnectionResetError, ConnectionAbortedError,
                        TimeoutError, socket.timeout)

_log = logging.getLogger(__name__)


def transient_failure(error: BaseException) -> tuple[int | None, str] | None:
    """``(status, reason)`` when ``error`` may be sent again, else ``None``.

    ``reason`` is a status or an exception class name -- never an exception
    message, which can carry a URL or a credential.
    """
    if isinstance(error, HTTPError):
        code = getattr(error, "code", None)
        return (int(code), f"HTTP {int(code)}") if code in RETRYABLE_STATUSES else None
    if isinstance(error, URLError) and isinstance(error.reason, _RETRYABLE_TRANSPORT):
        return None, type(error.reason).__name__
    return None


def retry_after_s(error: BaseException, *, now: Callable[[], float] = time.time) -> float | None:
    """The response's ``Retry-After`` in seconds (delta or HTTP-date), if stated."""
    headers = getattr(error, "headers", None)
    try:
        value = headers.get("Retry-After") if headers is not None else None
    except Exception:  # noqa: BLE001 - a malformed header object states nothing
        return None
    if not isinstance(value, str) or not value.strip():
        return None
    value = value.strip()
    try:
        seconds = float(value)
    except ValueError:
        try:
            seconds = parsedate_to_datetime(value).timestamp() - now()
        except (TypeError, ValueError, IndexError, OverflowError):
            return None
    if not math.isfinite(seconds):
        return None
    return max(0.0, seconds)


_ERROR_TOKEN = re.compile(r"[A-Za-z0-9_.:-]{1,64}")


def upstream_error_facts(error: BaseException) -> dict[str, str]:
    """The provider's own ``code`` / ``type`` for an HTTP refusal, for the run journal.

    Only those two identifiers, and only when each is a short plain token
    (``insufficient_quota``, ``rate_limit_exceeded``, ``new_api_error``):
    never the provider's message, which can echo request text or a key.
    A 403 alone does not say whether the gateway refused the model, the
    endpoint, the size or the key; these two fields usually do.
    """
    from multivac_rsi.driver_requests import DriverUpstreamStreamError

    if isinstance(error, DriverUpstreamStreamError):
        code, kind = error.provider_error_code, error.provider_error_type
    else:
        if not isinstance(error, HTTPError):
            return {}
        try:
            raw = error.read(1 << 16)
            parsed = json.loads(raw.decode("utf-8", errors="replace")) if raw else None
        except Exception:  # noqa: BLE001 - an unreadable body states nothing
            return {}
        code, kind, _ = _error_body_fields(parsed)
    facts = {}
    for name, value in (("provider_error_code", code), ("provider_error_type", kind)):
        if isinstance(value, (str, int)) and not isinstance(value, bool) and _ERROR_TOKEN.fullmatch(str(value)):
            facts[name] = str(value)
    return facts


def _error_body_fields(body: object) -> tuple[Any, Any, Any]:
    """``(code, type, message)`` as the body states them, at either nesting.

    Three shapes are in play and none of them is a superset of the others::

        {"type": "new_api_error", "message": "Invalid token"}      # new-api, direct
        {"code": "invalid_api_key", "message": "Invalid API key"}  # tensoris, proxied
        {"error": {"code": ..., "type": ..., "message": ...}}      # OpenAI's own

    ``code`` and ``type`` are kept apart rather than folded into one
    "signature", because which of the two a gateway fills *is* how the two
    gateways above are told apart; collapsing them loses the distinction that
    makes a refusal attributable.
    """
    if not isinstance(body, dict):
        return None, None, None
    inner = body.get("error") if isinstance(body.get("error"), dict) else {}

    def pick(name: str):
        return inner.get(name) if inner.get(name) is not None else body.get(name)

    return pick("code"), pick("type"), pick("message")


def _balance_in(value: object, depth: int = 0) -> str | None:
    """Any remaining balance the body states, as the body wrote it."""
    if depth > 6:
        return None
    if isinstance(value, dict):
        for name in _BALANCE_FIELDS:
            found = value.get(name)
            if isinstance(found, (int, float)) and not isinstance(found, bool):
                return str(found)
            if isinstance(found, str) and found.strip():
                return found.strip()
        for child in value.values():
            found = _balance_in(child, depth + 1)
            if found is not None:
                return found
    elif isinstance(value, list):
        for child in value:
            found = _balance_in(child, depth + 1)
            if found is not None:
                return found
    return None


@dataclass(frozen=True)
class DriverProbe:
    """What one minimal *billed* call established about a driver's credential.

    This is the reading ``health()`` could never be.  A bool cannot say which
    of several very different things happened, and the thing it reported --
    that a listing path answered -- is not the thing anyone wanted to know.
    Measured on the gateways this platform uses: ``/models`` answers 200 for a
    key that is refused on a completion in the same second.  So the only
    question worth asking is whether the key *bills a call*, and the only way
    to ask it is to bill one.

    ``outcome`` is one of three, never two:

    ``BILLED``
        The endpoint named here accepted a completion for this key.
    ``COULD_NOT_BILL``
        The endpoint answered and refused.  A run started on this credential
        dies on its first turn.  ``status``, ``error_code``, ``error_type`` and
        ``balance`` are what it said, so the refusal is attributable.
    ``NOT_PROBED``
        Nothing was established, in either direction, and ``reason`` says why:
        no driver was configured, no key resolved for ``api_key_env``, or
        nothing answered at the endpoint at all.  This is not a pass.  It is
        also not a failure: the pre-flight runs on the control host, and a
        control host that cannot reach the gateway does not prove a worker
        cannot (workers reach it through the configured driver proxy).

    A 2xx that is not shaped like a completion is ``COULD_NOT_BILL``, not
    ``BILLED``.  That clause is the whole point: a listing answer, which is
    what a 200 on ``/models`` is, must never be reported as the key working.

    ``base_url`` and ``path`` name the endpoint reached.  The key itself is
    never a field here, never in ``to_dict``, and never in ``summary``.
    """

    outcome: str
    base_url: str = ""
    path: str = ""
    model: str = ""
    api_key_env: str = ""
    status: int | None = None
    error_code: str | None = None
    error_type: str | None = None
    message: str | None = None
    balance: str | None = None
    completion_shaped: bool = False
    usage: dict[str, int] | None = None
    reason: str = ""

    def __post_init__(self) -> None:
        if self.outcome not in {BILLED, COULD_NOT_BILL, NOT_PROBED}:
            raise ValueError(f"unknown driver probe outcome: {self.outcome!r}")

    @property
    def billed(self) -> bool:
        """Did this key bill a call?  Only ``BILLED`` answers yes."""
        return self.outcome == BILLED

    @property
    def established(self) -> bool:
        """Did the probe establish anything at all about the credential?"""
        return self.outcome != NOT_PROBED

    def to_dict(self) -> dict[str, object]:
        return {
            "outcome": self.outcome, "billed": self.billed, "base_url": self.base_url,
            "path": self.path, "model": self.model, "api_key_env": self.api_key_env,
            "status": self.status, "error_code": self.error_code, "error_type": self.error_type,
            "message": self.message, "balance": self.balance,
            "completion_shaped": self.completion_shaped, "usage": self.usage,
            "reason": self.reason, "summary": self.summary(),
        }

    def summary(self) -> str:
        """One line an operator can act on, naming the endpoint and the signature."""
        where = f"{self.base_url}{self.path}"
        if self.outcome == BILLED:
            spent = f", usage {self.usage}" if self.usage else ""
            return f"the key in {self.api_key_env or '(none)'} billed a call at {where}{spent}"
        if self.outcome == NOT_PROBED:
            return f"nothing established about {where}: {self.reason}"
        said = ", ".join(part for part in (
            f"status {self.status}" if self.status is not None else "",
            f"code {self.error_code!r}" if self.error_code is not None else "",
            f"type {self.error_type!r}" if self.error_type is not None else "",
            f"balance {self.balance}" if self.balance is not None else "",
        ) if part)
        return f"{where} refused the call ({said or 'no signature in the body'}); {self.reason}"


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

    ``retry_attempts`` bounds how many times one host-side request is sent
    when the failure is transient (see :func:`transient_failure`); 1 disables
    retry. The wait before attempt ``n+1`` is ``retry_base_delay_s * 2**(n-1)``
    capped at ``retry_max_delay_s``, or the response's ``Retry-After`` when that
    is longer. A ``Retry-After`` beyond ``retry_max_delay_s`` ends the retries:
    the provider said not before then, and this driver will not wait that long.

    ``image_input`` declares that the model accepts image input. It is a fact
    about the configured model, set by a driver preset in configuration (never
    inferred from a model name); harness adapters read it to switch their
    image-reading tool on, and the request bound must then declare a per-image
    token cost (see ``declared_driver_bounds``).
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
    retry_attempts: int = DEFAULT_RETRY_ATTEMPTS
    retry_base_delay_s: float = DEFAULT_RETRY_BASE_DELAY_S
    retry_max_delay_s: float = DEFAULT_RETRY_MAX_DELAY_S
    image_input: bool = False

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
        if type(self.retry_attempts) is not int or not 1 <= self.retry_attempts <= 20:
            raise ValueError("agent driver retry_attempts must be an integer from 1 to 20")
        for name in ("retry_base_delay_s", "retry_max_delay_s"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"agent driver {name} must be a finite non-negative number")
        if self.retry_max_delay_s < self.retry_base_delay_s:
            raise ValueError("agent driver retry_max_delay_s must not be below retry_base_delay_s")
        if type(self.image_input) is not bool:
            raise ValueError("agent driver image_input must be a boolean")

    def retry_settings(self) -> dict[str, object]:
        """The retry fields that differ from the defaults (identity stays unchanged otherwise)."""
        out: dict[str, object] = {}
        if self.retry_attempts != DEFAULT_RETRY_ATTEMPTS:
            out["retry_attempts"] = self.retry_attempts
        if self.retry_base_delay_s != DEFAULT_RETRY_BASE_DELAY_S:
            out["retry_base_delay_s"] = self.retry_base_delay_s
        if self.retry_max_delay_s != DEFAULT_RETRY_MAX_DELAY_S:
            out["retry_max_delay_s"] = self.retry_max_delay_s
        return out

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
            **self.retry_settings(),
            **({"image_input": True} if self.image_input else {}),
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

        def number(name: str, default, kind):
            try:
                return kind(src.get(name) or default)
            except ValueError:
                return default
        return cls(
            retry_attempts=number("RSI_AGENT_RETRY_ATTEMPTS", DEFAULT_RETRY_ATTEMPTS, int),
            retry_base_delay_s=number("RSI_AGENT_RETRY_BASE_DELAY_S", DEFAULT_RETRY_BASE_DELAY_S, float),
            retry_max_delay_s=number("RSI_AGENT_RETRY_MAX_DELAY_S", DEFAULT_RETRY_MAX_DELAY_S, float),
            kind=(src.get("RSI_AGENT_DRIVER") or "local_serve").strip().lower(),
            base_url=(src.get("RSI_AGENT_BASE_URL") or src.get("RSI_AGENT_SERVE_URL")
                      or src.get("RSI_SERVE_URL") or src.get("OPENAI_BASE_URL") or "").strip(),
            model=(src.get("RSI_AGENT_MODEL") or src.get("RSI_CODEX_MODEL")
                   or src.get("OPENAI_MODEL") or "").strip(),
            api_key_env=(src.get("RSI_AGENT_API_KEY_ENV") or "").strip(),
            timeout_s=timeout, health_path=src.get("RSI_AGENT_HEALTH_PATH", "/models"),
            output_limit_parameter=parameter, api_protocol=protocol,
            image_input=(src.get("RSI_AGENT_IMAGE_INPUT") or "").strip() == "1",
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
        sleeper: Callable[[float], None] | None = None,
        purpose: str | None = None,
    ) -> None:
        self.spec = spec
        self._sleep = sleeper or time.sleep
        #: Where each retry is recorded; the metered budget's own ledger when
        #: there is one, else whatever :meth:`observe_retries` was given.
        self._retry_ledger = getattr(budget, "ledger", None)
        self._retry_ref = "driver"
        self._api_key = api_key
        self._opener = opener or urlopen
        if (budget is None) != (request_token_bound is None):
            raise ValueError('metered driver requires both Budget and an enforced request-bound transport')
        if request_token_bound is not None and not callable(request_token_bound):
            raise ValueError('driver request-bound transport must be callable')
        from multivac_rsi.driver_requests import BudgetedDriverRequests
        # ``purpose`` names whose requests these are on every ledger row.
        self._request_budget = BudgetedDriverRequests(budget, purpose=purpose) if budget is not None else None
        self._request_token_bound = request_token_bound
        if request_prepare is not None and request_token_bound is None:
            raise ValueError('driver request preparation belongs to an enforced request-bound transport')
        self._request_prepare = request_prepare
        if request_context is not None and budget is None:raise ValueError('driver request context requires metered admission')
        if request_context is not None and not callable(request_context):raise ValueError('driver request context must be callable')
        from contextlib import nullcontext
        self._request_context=request_context or nullcontext
        #: Whether the context can bound a client's wait for a service slot.
        #: Only :meth:`forward_request` and :meth:`stream_request` ask for it:
        #: they carry a client's request, and the Host's own calls do not.
        self._context_bounds_queue=_accepts_keyword(request_context,'bounded')
        self.usage = DriverUsage()
        self._model_fingerprint: str | None = None
        import threading
        #: Per thread, because panel seats and population operations share one
        #: driver; a fact read after a call must be that call's.
        self._last = threading.local()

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

    def observe_retries(self, ledger, *, ref: str = "driver") -> None:
        """Record this driver's retries in ``ledger``; the first ledger given is kept.

        A metered driver already records in its own budget's ledger. An
        unmetered one is told where by whoever meters it
        (:meth:`multivac_rsi.agent._MeteredLLM`), so a recovered 502 still shows in
        the run's records instead of vanishing into a successful call.
        """
        if self._retry_ledger is None and ledger is not None:
            self._retry_ledger = ledger
            self._retry_ref = str(ref or "driver")

    def _scrub(self, text: str) -> str:
        """Remove the real credential value, wherever it appears."""
        return text.replace(self._api_key, "[REDACTED]") if self._api_key else text

    def _note_retry(self, path: str, attempt: int, *, status: int | None, reason: str,
                    delay_s: float | None, retry_after: float | None, outcome: str) -> None:
        """One retry decision, as a log line and (when there is one) a ledger entry.

        Only the operation path, a status integer and an exception *class name*
        are recorded -- never an exception message or URL -- and the line is
        scrubbed of the real key value besides.
        """
        attempts = self.spec.retry_attempts
        data = {"category": "transient", "retryable": True, "status_code": status,
                "reason": self._scrub(reason), "operation": path, "attempt": attempt,
                "attempts": attempts, "delay_s": delay_s, "retry_after_s": retry_after,
                "outcome": outcome}
        line = (f"agent driver {path} attempt {attempt}/{attempts} failed transiently "
                f"({data['reason']}); " + (f"retrying in {delay_s:.1f}s" if outcome == "retrying"
                                          else f"not retried: {outcome}"))
        _log.warning("%s", self._scrub(line))
        if self._retry_ledger is not None:
            from multivac_rsi.budget import LedgerKind
            try:
                self._retry_ledger.record(LedgerKind.PROVIDER_ERROR, ref=self._retry_ref, charged=False,
                                          note="driver retry: " + outcome, data=data)
            except Exception:  # noqa: BLE001 - evidence must not turn a retry into a failure
                _log.exception("agent driver could not record a retry in the ledger")

    def _retry_delay(self, attempt: int, error: BaseException) -> tuple[float | None, float | None]:
        """``(delay, retry_after)``; delay ``None`` when Retry-After exceeds the cap."""
        spec = self.spec
        backoff = min(spec.retry_max_delay_s, spec.retry_base_delay_s * (2 ** (attempt - 1)))
        stated = retry_after_s(error)
        if stated is None:
            return backoff, None
        if stated > spec.retry_max_delay_s:
            return None, stated
        return max(backoff, stated), stated

    def _request(self, path: str, payload: bytes | None = None) -> dict:
        """One logical request, resent on a transient failure.

        Retry sits *outside* the request budget: each attempt is its own
        ``BudgetedDriverRequests.execute`` with its own reservation identity.
        A failed attempt was dispatched, so execute leaves its reservation
        ``uncertain`` at the full bound -- a gateway 502 does not prove the
        upstream billed nothing -- and the next attempt must be admitted
        afresh. That way no attempt is ever sent without a reservation of its
        own (budget cannot be bypassed by retrying inside one charge), no
        identity is reserved or dispatched twice, and an exhausted budget stops
        the retries. A retry the budget refuses re-raises the original error.

        Only failures from :func:`transient_failure` are resent: 429/5xx
        statuses, and connect/send-phase transport errors. A failure after a
        response started (read timeout, reset mid-body, a malformed 200) is
        never resent, since the provider may have generated -- and billed -- it.
        """
        attempt = 1
        last: BaseException | None = None
        while True:
            try:
                return self._request_once(path, payload)
            except Exception as error:
                from multivac_rsi.budget import TokenBudgetRejected
                if last is not None and isinstance(error, TokenBudgetRejected):
                    status, reason = transient_failure(last) or (None, type(last).__name__)
                    self._note_retry(path, attempt, status=status, reason=reason, delay_s=None,
                                     retry_after=None, outcome="budget refused the retry")
                    raise last from None
                transient = transient_failure(error)
                if transient is None:
                    raise
                status, reason = transient
                if attempt >= self.spec.retry_attempts:
                    if attempt > 1:
                        self._note_retry(path, attempt, status=status, reason=reason, delay_s=None,
                                         retry_after=None, outcome="attempts exhausted")
                    raise
                delay, stated = self._retry_delay(attempt, error)
                if delay is None:
                    self._note_retry(path, attempt, status=status, reason=reason, delay_s=None,
                                     retry_after=stated, outcome="Retry-After exceeds retry_max_delay_s")
                    raise
                self._note_retry(path, attempt, status=status, reason=reason, delay_s=delay,
                                 retry_after=stated, outcome="retrying")
                close = getattr(error, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:  # noqa: BLE001 - releasing the error body is best effort
                        pass
                last = error
            self._sleep(delay)
            attempt += 1

    def _request_once(self, path: str, payload: bytes | None = None) -> dict:
        if payload is not None and self._request_budget is not None:
            from multivac_rsi.driver_requests import openai_usage_tokens
            if path not in set(OPERATIONS.values()):
                raise ValueError('unsupported metered driver operation')
            with self._request_context():
                return self._request_budget.execute(operation=path, payload=payload,
                    token_bound=self._request_token_bound(path, payload),
                    send=lambda: self._send_request(path, payload),
                    usage=lambda response: openai_usage_tokens(response, protocol=self.spec.api_protocol),
                    reply=self._reply_facts)
        return self._send_request(path, payload)

    def _reply_facts(self, response: Mapping) -> dict:
        from multivac_rsi.driver_reply import reply_facts
        return reply_facts(response, protocol=self.spec.api_protocol)

    def _auth_headers(self) -> dict[str, str]:
        if not self._api_key:
            return {}
        headers = {"Authorization": f"Bearer {self._api_key}"}
        if self.spec.api_protocol == "messages":
            # Anthropic-style endpoints authenticate with x-api-key and a version.
            headers.update({"x-api-key": self._api_key, "anthropic-version": "2023-06-01"})
        return headers

    def forward_request(self, payload: bytes, *, request_id: str | None = None,
                        client: str | None = None, client_live=None) -> Mapping[str, object]:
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
        from multivac_rsi.driver_requests import openai_usage_tokens
        path = self.spec.operation
        with self._client_slot():
            return self._request_budget.execute(operation=path, payload=payload,
                token_bound=self._request_token_bound(path, payload), send=lambda: self._send_request(path, payload),
                usage=lambda response: openai_usage_tokens(response, protocol=self.spec.api_protocol),
                reply=self._reply_facts, request_id=request_id, client=client, client_live=client_live)

    def _client_slot(self):
        """The request context for a request a client is waiting on: bounded when it can be."""
        return self._request_context(bounded=True) if self._context_bounds_queue else self._request_context()

    def _prepared(self, payload: bytes) -> bytes:
        """The request as the bound transport sends it; it may add the declared output allowance."""
        if self._request_prepare is None:
            return payload
        prepared = self._request_prepare(self.spec.operation, payload)
        if not isinstance(prepared, bytes):
            raise ValueError('driver request preparation must return request bytes')
        return prepared

    def _send_request(self, path: str, payload: bytes | None = None,
                      *, timeout_s: float | None = None) -> dict:
        """``timeout_s`` overrides the spec's inference deadline for a pre-flight."""
        headers = {"Accept": "application/json"}
        if payload is not None:
            headers["Content-Type"] = "application/json"
        headers.update(self._auth_headers())
        req = Request(self.spec.normalized_base_url + path, data=payload, headers=headers,
                      method="POST" if payload is not None else "GET")
        deadline = self.spec.timeout_s if timeout_s is None else timeout_s
        try:
            with self._opener(req, timeout=deadline) as resp:  # type: ignore[call-arg]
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

    def stream_request(self, payload: bytes, *, reject_unresolved: bool = False,
                       request_id: str | None = None, client: str | None = None, client_live=None):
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
            with self._client_slot():
                yield from self._request_budget.execute_stream(operation=path,payload=payload,
                    token_bound=self._request_token_bound(path,payload),protocol=self.spec.api_protocol,
                    send=lambda:self._send_stream_request(path,payload),reject_unresolved=reject_unresolved,
                    request_id=request_id,client=client,client_live=client_live)
        return guarded_stream()

    def _send_stream_request(self, path: str, payload: bytes):
        from multivac_rsi.driver_requests import DriverUsageUnavailable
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
        from multivac_rsi.driver_reply import reply_facts, reply_text
        self._last.reply = None
        result = self.request_json(self.spec.operation, body)
        protocol = self.spec.api_protocol
        # Counts and stop reason, kept for the caller that has to say why an
        # answer was empty: on tasr26 the reply was finish_reason=length with
        # all 24384 completion tokens reported as reasoning, and nothing on
        # the run's record could say so.
        facts = reply_facts(result, protocol=protocol)
        facts["output_limit"] = body[self.spec.output_limit_parameter]
        if self.spec.reasoning_allowance:
            facts["reasoning_allowance"] = self.spec.reasoning_allowance
        self._last.reply = facts
        if protocol not in ("messages", "responses"):
            choices = result.get("choices") or []
            if not choices or not isinstance(choices[0], dict):
                raise RuntimeError("agent driver returned no choices")
        text = reply_text(result, protocol=protocol)
        if not isinstance(text, str):
            raise RuntimeError("agent driver returned no message content")
        return text

    def last_reply(self) -> dict[str, object] | None:
        """Counts and stop reason of this thread's last :meth:`complete`, never its text."""
        reply = getattr(self._last, "reply", None)
        return dict(reply) if reply is not None else None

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

    def probe(self, *, max_tokens: int = 1, timeout_s: float | None = None) -> DriverProbe:
        """Bill one minimal call, and report what that established.

        Nothing else in this platform asks a driver's credential whether it
        works before a run starts spending on it.  ``check()`` is entirely
        static by design, and the ``health_path`` that shows up in a run's
        ``check.log`` is the spec being *recorded*, not a probe that ran.  Runs
        have died on their first turn for this, at roughly ten GPU-hours each.

        One completion, ``max_tokens=1``, and no ``reasoning_allowance`` added:
        the question is whether the provider bills the call, not whether it
        produces text, so a reasoning model is not given a thinking budget it
        would charge for.  Billing is therefore read off the *shape* of the
        answer plus any usage it reports, never off the presence of text --
        ``complete()`` raises on an empty completion, and an empty completion
        is still a billed one.

        Deliberately not metered: there is no run and no budget yet, which is
        what a pre-flight is for.  The spend is still visible -- it lands in
        ``usage`` like any other request -- and it is one token.

        ``timeout_s`` defaults to :data:`PROBE_TIMEOUT_S` rather than the
        spec's inference deadline; see that constant.
        """
        spec = self.spec
        where = dict(base_url=spec.normalized_base_url, path=spec.operation, model=spec.model,
                     api_key_env=spec.api_key_env)
        if spec.api_key_env and not self._api_key:
            return DriverProbe(NOT_PROBED, **where, reason=(
                f"this driver names {spec.api_key_env} and no value for it reached this process, so a "
                "probe would send no Authorization header at all and the endpoint would refuse it as a "
                "wrong key rather than an absent one; the site profile's credential_files is what "
                f"exports {spec.api_key_env}"))
        messages = [{"role": "user", "content": "ping"}]
        limit = int(max_tokens)
        if spec.api_protocol == "responses":
            # Ask the way Codex asks: typed message items, and a limit no lower
            # than the Responses API floor. max_output_tokens=1 is refused 400
            # invalid_request_format by a gateway that bills Codex's own calls
            # on the same key (v02acc-b3-20261111a).
            messages = [{"type": "message", "role": "user",
                         "content": [{"type": "input_text", "text": "ping"}]}]
            limit = max(limit, RESPONSES_MIN_OUTPUT_TOKENS)
        field_name = "input" if spec.api_protocol == "responses" else "messages"
        body = {"model": spec.model, field_name: messages,
                spec.output_limit_parameter: limit}
        payload = json.dumps(body).encode("utf-8")
        self.usage.requests += 1
        try:
            result = self._send_request(spec.operation, payload,
                                        timeout_s=PROBE_TIMEOUT_S if timeout_s is None else timeout_s)
        except HTTPError as refusal:
            self.usage.failures += 1
            return self._refusal_reading(refusal, where)
        except (URLError, OSError, TimeoutError, socket.timeout) as unreachable:
            self.usage.failures += 1
            return DriverProbe(NOT_PROBED, **where, reason=(
                f"nothing answered at that endpoint ({type(unreachable).__name__}: {unreachable}), so "
                "the credential was never offered and is neither confirmed nor refused; this host may "
                "simply have no route to the gateway, which a worker reaching it through the driver "
                "proxy would not share"))
        except ValueError as malformed:
            self.usage.failures += 1
            return DriverProbe(COULD_NOT_BILL, **where, status=200, reason=(
                f"the endpoint answered 200 with a body this platform refuses to parse ({malformed}), so "
                "no call was established as billed"))
        return self._answer_reading(result, where)

    def _refusal_reading(self, refusal: HTTPError, where: dict) -> DriverProbe:
        """An HTTP refusal, read for everything that distinguishes its causes."""
        try:
            raw = refusal.read().decode("utf-8", errors="replace")
        except Exception:
            raw = ""
        try:
            parsed = json.loads(raw) if raw.strip() else None
        except ValueError:
            parsed = None
        code, kind, message = _error_body_fields(parsed)
        balance = _balance_in(parsed)
        if balance is None and isinstance(message, str):
            found = _BALANCE_IN_TEXT.search(message)
            balance = found.group(1) if found else None
        status = int(refusal.code)
        if status == 401:
            reason = ("a 401 has three readings and the status code separates none of them: the base_url "
                      "is not where this key lives, the key is spent, or the key is wrong. The body's "
                      "code/type above is what tells them apart -- compare it with the gateway the site "
                      f"profile binds, and with the file that exports {where['api_key_env'] or 'the key'}")
        elif status == 403:
            reason = ("the endpoint knows this key and declined to bill it" + (
                f"; it reports {balance} remaining" if balance is not None
                else "; the body states no remaining balance"))
        else:
            reason = (f"the endpoint answered {status} rather than accepting a completion, so this key "
                      "bills nothing here")
        text = (str(message) if message is not None else (raw.strip()[:400] or None))
        return DriverProbe(COULD_NOT_BILL, **where, status=status,
                           error_code=None if code is None else str(code),
                           error_type=None if kind is None else str(kind),
                           message=text, balance=balance, reason=reason)

    def _answer_reading(self, result: Mapping[str, object], where: dict) -> DriverProbe:
        """A 2xx answer: billed only if it is actually a completion for this protocol."""
        protocol_field = {"messages": "content", "responses": "output"}.get(
            self.spec.api_protocol, "choices")
        shaped = isinstance(result.get(protocol_field), list) and bool(result.get(protocol_field))
        reported = result.get("usage") if isinstance(result.get("usage"), dict) else {}
        prompt = int(reported.get("prompt_tokens") or reported.get("input_tokens") or 0)
        completion = int(reported.get("completion_tokens") or reported.get("output_tokens") or 0)
        self.usage.prompt_tokens += prompt
        self.usage.completion_tokens += completion
        usage = {"prompt_tokens": prompt, "completion_tokens": completion}
        if not (shaped or prompt or completion):
            # The clause this whole probe exists for. A listing answers 200 with
            # a ``data`` array and no usage, which says nothing about billing.
            code, kind, message = _error_body_fields(result)
            listing = isinstance(result.get("data"), list)
            return DriverProbe(COULD_NOT_BILL, **where, status=200, usage=usage,
                              error_code=None if code is None else str(code),
                              error_type=None if kind is None else str(kind),
                              message=None if message is None else str(message), reason=(
                "the endpoint answered 200 with " + ("a listing" if listing else "no completion") +
                f" rather than a {protocol_field} completion and reported no tokens, so nothing was "
                "billed; a 200 from a listing path is not evidence that this key can bill a call"))
        return DriverProbe(BILLED, **where, status=200, completion_shaped=shaped, usage=usage,
                           reason="the endpoint accepted and answered a completion for this key")

    def health(self) -> bool:
        """Whether a GET of ``spec.health_path`` returned JSON.  Not a credential check.

        **This has no production caller.**  ``grep -rn '.health()' src scripts
        tests`` finds one hit, in this module's own test.  The bool contract is
        kept as it is; what follows is what it means, which was never written
        down and is narrower than the name suggests.

        True says: something at ``base_url + health_path`` answered a GET with
        parseable JSON, and if that JSON looked like a model listing, the first
        id was recorded as a fingerprint.  That is all.

        True does **not** say the key can bill a call, and on the gateways this
        platform uses it routinely does not: ``/models`` answers 200 for a key
        that is refused on a completion in the same second.  A listing path may
        also not require a credential at all, so True can be returned for a key
        that is wrong, spent, or absent.  False is no clearer -- it merges "no
        route", "no such path" and "credential refused" into one bit, and a 401
        there has the same three readings it has anywhere else.

        Use :meth:`probe` for the question anyone actually has.  It bills one
        minimal completion and returns a :class:`DriverProbe` saying which of
        ``BILLED`` / ``COULD_NOT_BILL`` / ``NOT_PROBED`` happened, at which
        endpoint, with the refusing gateway's own code/type and any balance.
        """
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
    # Only a non-default policy is exported, so existing harness envs are unchanged.
    out.update({"RSI_AGENT_" + name.upper(): str(value)
                for name, value in spec.retry_settings().items()})
    if spec.image_input:
        # Read by every harness adapter that has an image-reading tool.
        out["RSI_AGENT_IMAGE_INPUT"] = "1"
    if spec.model:
        out.update({
            "OPENAI_MODEL": spec.model,
            "RSI_CODEX_MODEL": spec.model,
            "DSH_MODEL": spec.model,
            "RSI_OPENCODE_MODEL": spec.model,
            "RSI_PI_MODEL": spec.model,
        })
    return out


__all__ = ["BILLED", "COULD_NOT_BILL", "NOT_PROBED", "AgentDriver", "AgentDriverSpec",
           "DriverProbe", "DriverUsage", "OpenAICompatibleDriver", "driver_env"]
