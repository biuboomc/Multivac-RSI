"""Provider failure classification and secret-safe diagnostics."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Callable, TypeVar


_STATUS_RE = re.compile(r"\b(?:status(?:[_ ]code)?|http)\s*[:= ]\s*(\d{3})\b", re.I)
#: Three shapes :func:`multivac_rsi.redaction.shown` leaves on purpose and a
#: provider's text needs hidden: a ``Bearer`` or ``Basic`` credential wherever
#: it stands (``:`` included, ``abc:DEF...``), taken before ``shown`` runs --
#: its assignment rule reads ``authorization=Bearer <token>`` as a slot whose
#: value is the word ``Bearer`` and masked only that, leaving the token after
#: it, which is how the rule this replaced leaked too -- a URL's ``key=`` query parameter (``shown`` reads a bare lower-case
#: ``key`` as an ordinary keyword argument), and an ``sk-`` word of at least
#: eight more characters (the published shape wants twenty and a digit; an
#: error from a test double or a proxy may carry a shorter one). Each needs an
#: edge before it, so ``risk-adjusted``, ``Bearer of`` and ``sk-learn`` stay.
_SCHEME_TOKEN = re.compile(r"(?i)(?<![A-Za-z0-9_\-])((?:bearer|basic)[ \t]+)(?!\[REDACTED\])[A-Za-z0-9._~+/=:\-]{16,}")
_QUERY_KEY = re.compile(r"(?i)([?&]key=)(?!\[REDACTED\])[^&#\s\"'<>]{6,}")
_SHORT_SK = re.compile(r"(?<![A-Za-z0-9_\-])sk-[A-Za-z0-9_\-]{8,}")
#: A text longer than this is redacted by value whole, then only its last
#: this-many characters by name and shape: the caller keeps the end.
_WINDOW = 16_384


@dataclass(frozen=True)
class ProviderFailure:
    category: str
    retryable: bool
    status_code: int | None
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "retryable": self.retryable,
            "status_code": self.status_code,
            "message": self.message,
        }


T = TypeVar("T")


@dataclass(frozen=True)
class RetryReceipt:
    attempts: int
    failures: tuple[ProviderFailure, ...]


class ProviderRetryExhausted(RuntimeError):
    """An explicitly retryable provider operation exhausted its attempts."""

    def __init__(self, receipt: RetryReceipt, last_error: BaseException):
        super().__init__(str(last_error))
        self.receipt = receipt
        self.last_error = last_error


def retry_provider_call(
    operation: Callable[[], T],
    *,
    max_attempts: int = 3,
    base_delay_s: float = 1.0,
    max_delay_s: float = 30.0,
    sleeper: Callable[[float], None] = time.sleep,
    on_failure: Callable[[int, ProviderFailure], None] | None = None,
) -> tuple[T, RetryReceipt]:
    """Retry an explicitly idempotent provider operation.

    This helper never retries a non-retryable classification and never wraps a
    whole Agent turn. Callers own idempotency and may set ``base_delay_s=0`` in
    tests or for a provider with its own backoff.
    """
    limit = max(1, int(max_attempts))
    failures: list[ProviderFailure] = []
    for attempt in range(1, limit + 1):
        try:
            result = operation()
            return result, RetryReceipt(attempts=attempt, failures=tuple(failures))
        except Exception as exc:  # noqa: BLE001 - classify and preserve final error
            failure = classify_provider_error(exc)
            failures.append(failure)
            if on_failure is not None:
                on_failure(attempt, failure)
            if not failure.retryable or attempt >= limit:
                raise ProviderRetryExhausted(
                    RetryReceipt(attempts=attempt, failures=tuple(failures)), exc
                ) from exc
            delay = min(float(max_delay_s), float(base_delay_s) * (2 ** (attempt - 1)))
            if delay > 0:
                sleeper(delay)
    raise AssertionError("unreachable")


def redact_credentials(value: object, *, limit: int | None = None) -> str:
    """``value`` with each credential replaced where it stands, and nothing else cut.

    :func:`multivac_rsi.redaction.shown` -- the run's real secret values (the
    variables the launcher marked in ``RSI_CREDENTIAL_ENV_NAMES``, the ones
    plugins and the Driver declared, any whose name says it is one), private
    key blocks, credentials of a published shape, the value of a slot whose
    name says it holds one (``Authorization: Bearer ...``, ``x-api-key: ...``,
    ``"api_key": "..."``, ``password: ...``, ``?api_key=...``) and private
    addresses -- around :data:`_SCHEME_TOKEN` (before ``shown``, and after it
    for what its cut leaves), then :data:`_QUERY_KEY` and :data:`_SHORT_SK`.
    ``limit`` is ``shown``'s: the answer is at most that long.
    """
    from multivac_rsi import redaction

    def scheme(match):
        return match.group(1) + "[REDACTED]"
    text = _SCHEME_TOKEN.sub(scheme, str(value or ""))
    text = redaction.shown(text, limit=limit)
    text = _SCHEME_TOKEN.sub(scheme, text)
    text = _QUERY_KEY.sub(lambda match: match.group(1) + "[REDACTED]", text)
    return _SHORT_SK.sub("[REDACTED]", text)


def redact_provider_text(value: object) -> str:
    """The last 1200 characters of a provider's text, every credential removed (:func:`redact_credentials`).

    This is text the Agent is shown (a lease refusal's reason, a training or
    inference run's stderr tail, a layer's error). The rule it replaces matched
    ``Authorization: Bearer`` and left the token after it in place.
    """
    text = str(value or "")
    if len(text) > _WINDOW:
        from multivac_rsi import failure_text
        text = failure_text.redact(text, failure_text.secret_values())[-_WINDOW:]
    return redact_credentials(text)[-1200:]


def classify_provider_error(error: BaseException | str) -> ProviderFailure:
    """Classify an upstream failure without deciding whether to replay a turn.

    A complete Agent turn may already have mutated a workspace or submitted a
    lease, so this helper deliberately produces a receipt only. Retry policy
    remains owned by the controller that understands the operation boundary.
    """
    message = redact_provider_text(error)
    match = _STATUS_RE.search(message)
    status = int(match.group(1)) if match else None
    lower = message.lower()
    if status == 429 or any(x in lower for x in ("rate limit", "too many requests", "overloaded")):
        return ProviderFailure("rate_limited", True, status, message)
    if status in {408, 409} or any(
        x in lower for x in ("timeout", "timed out", "connection reset", "temporarily unavailable")
    ):
        return ProviderFailure("transient", True, status, message)
    if status is not None and 500 <= status <= 599:
        return ProviderFailure("upstream", True, status, message)
    if status in {400, 401, 403, 404, 422}:
        return ProviderFailure("request", False, status, message)
    return ProviderFailure("unknown", False, status, message)
