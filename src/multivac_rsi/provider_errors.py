"""Provider failure classification and secret-safe diagnostics."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Callable, TypeVar


_STATUS_RE = re.compile(r"\b(?:status(?:[_ ]code)?|http)\s*[:= ]\s*(\d{3})\b", re.I)
_SECRET_RE = re.compile(
    r"(?i)(?:sk-[A-Za-z0-9_-]{8,}|bearer\s+[A-Za-z0-9._~+/=-]+|"
    r"(?:api[_-]?key|token|authorization)\s*[:=]\s*[^\s,;]+)"
)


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


def redact_provider_text(value: object) -> str:
    """Return a bounded provider error string with common credentials removed."""
    text = str(value or "")
    text = _SECRET_RE.sub("[REDACTED]", text)
    return text[-1200:]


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
