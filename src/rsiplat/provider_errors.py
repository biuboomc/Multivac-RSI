"""Provider failure classification and secret-safe diagnostics."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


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
