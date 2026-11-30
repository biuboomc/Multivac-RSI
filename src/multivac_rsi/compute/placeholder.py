"""The finite placeholder that keeps a leased unit alive between commands.

A unit (a remote scheduler job, a sibling container, a Brainbox sandbox) runs nothing of
its own: the platform execs into it. Something has to keep its main process
alive in the meantime. That placeholder is always finite and ends by itself:

    N = lifetime + LIFETIME_MARGIN_S, lowered to placeholder_max_s if set

where ``lifetime`` is the lease's own maximum lifetime, which the backend
knows (``LeaseSpec.timeout_s``; a Brainbox sandbox's lifecycle).
``placeholder_max_s`` is an optional backend option -- a site profile sets it
under the same name, and ``site_profile.backend_site_options`` passes it to the
backend -- for a deployment that wants placeholders shorter still. With
neither a lifetime nor a cap there is nothing finite to sleep for, and the
placeholder is refused rather than left to run forever.

The margin exists because a lease's lifetime counts from READY, and the
placeholder starts earlier, when the container starts. Without a margin the
unit would end a little before the gateway's own deadline, under a session
that may still be collecting. With it, the gateway's deadline normally ends
the lease first and the placeholder is the backstop for a controller that is
no longer there to end it.

When the placeholder ends the unit exits 0. Nothing restarts it: scheduler jobs are
submitted without auto-restart and sibling containers carry no
restart policy. The gateway records a unit that exits on its own while its
lease is held as the lease expiring (``TIMEOUT``), not as an infrastructure
failure, for backends that declare ``Capabilities.bounded_placeholder``.
"""
from __future__ import annotations

from dataclasses import dataclass
import shlex

#: Added to a lease's lifetime so the gateway's deadline, not the placeholder,
#: normally ends the lease (see the module docstring).
LIFETIME_MARGIN_S = 600


@dataclass(frozen=True)
class PlaceholderBound:
    """How long a unit's placeholder may run; one per backend instance."""

    #: Optional further cap (backend option / site field ``placeholder_max_s``).
    max_s: int | None = None

    def __post_init__(self) -> None:
        if self.max_s is not None and (type(self.max_s) is not int or self.max_s < 1):
            raise ValueError(f"placeholder_max_s must be a positive whole number of seconds, got {self.max_s!r}")

    @classmethod
    def from_options(cls, max_s: int | None = None) -> "PlaceholderBound":
        return cls(max_s)

    def seconds(self, lifetime_s: int | float | None = None) -> int:
        """N for ``sleep N``: finite, from the lease's lifetime and the optional cap."""
        if lifetime_s is not None:
            if (isinstance(lifetime_s, bool) or not isinstance(lifetime_s, (int, float))
                    or not 0 < lifetime_s < float("inf")):
                raise ValueError(f"a lease lifetime must be a finite positive number of seconds, got {lifetime_s!r}")
            seconds = int(lifetime_s) + LIFETIME_MARGIN_S
            return seconds if self.max_s is None else min(seconds, self.max_s)
        if self.max_s is not None:
            return self.max_s
        raise ValueError("a placeholder needs a finite bound: the lease has no lifetime and no "
                         "placeholder_max_s is configured; refusing to keep a unit alive forever")

    def argv(self, lifetime_s: int | float | None = None) -> list[str]:
        return ["sleep", str(self.seconds(lifetime_s))]

    def shell(self, lifetime_s: int | float | None = None, *, marker: str = "") -> str:
        """A ``bash -lc`` body: print ``marker``, then become the finite sleep.

        ``exec`` makes the sleep the container's main process, so it receives
        the scheduler's stop signal directly and its exit status is the unit's.
        """
        sleep = "exec " + shlex.join(self.argv(lifetime_s))
        return f"echo {shlex.quote(marker)}; {sleep}" if marker else sleep


__all__ = ["LIFETIME_MARGIN_S", "PlaceholderBound"]
