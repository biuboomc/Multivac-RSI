"""The observation module's two errors.

:class:`ObservationError` is every broken contract: a declaration, a staged
file, a run's ``observation:`` section. :class:`CapabilityRefusal` is the one
the launch preflight raises when a role cannot receive a channel it must get;
its message is built only from validated identifiers (channel, role, engine,
model, protocol, modality), so the controller may print it where it withholds
every other exception's text.
"""
from __future__ import annotations

import re

#: What a model or engine name must look like to be repeated in a refusal.
#: Anything else is withheld, the way the controller withholds messages.
_SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,127}")


class ObservationError(ValueError):
    """An observation declaration, image, stage or run section that breaks its contract."""


def safe_name(value) -> str:
    """``value`` when it is a plain identifier, else a placeholder that says it was withheld."""
    text = str(value or "")
    return text if _SAFE_NAME.fullmatch(text) else "<name withheld>"


class CapabilityRefusal(ObservationError):
    """A role's required channel, or its driver requests, cannot reach the model.

    ``public_message`` is safe to print: every name in it passed
    :func:`safe_name` and the rest is fixed text.
    """

    def __init__(self, message: str, *, role: str, engine: str, model: str, channel: str = "",
                 modality: str = "", feature: str = ""):
        super().__init__(message)
        self.public_message = message
        self.role, self.engine, self.model = role, engine, model
        self.channel, self.modality, self.feature = channel, modality, feature
