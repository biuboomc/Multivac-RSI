"""The concrete text of a failure, kept for the operator, with every real secret removed.

A failed launch or run used to say only "configuration or run startup failed"
plus frame names, because an exception message can carry a credential. That
cost real diagnoses: AIME26 run b's controller.log said nothing about the one
fact that mattered -- which credential was missing -- although the plugin's
own message named it and nothing else.

Two rules decide what is kept, and both must hold:

* **Who wrote the message.** Only an exception raised in the platform's own
  code or in a plugin's (a frame of ``multivac_rsi``, a ``multivac_rsi_*`` distribution
  or a task package's plugin modules) has its text recorded. That is code
  whose messages are written to name a field, a plugin or a file -- and a
  message nobody vouches for (a third-party library's, or a hand-raised one
  from code outside those) stays withheld exactly as before.
* **Real secret values are removed.** Every value the controller holds as a
  secret -- environment variables the launcher marked as credentials, the ones
  plugins declare they require, and any whose *name* says it is one (``KEY``,
  ``TOKEN``, ``SECRET``, ``PASSWORD``, ...) -- is replaced by ``[REDACTED]``
  wherever it occurs. By value, never by prefix: a prefix rule both misses a
  renamed key and blanks innocent hex.
"""
from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping

#: Names of the controller's environment variables the launcher filled from
#: the site profile's credential files (names only, comma separated).
CREDENTIAL_NAMES_ENV = "RSI_CREDENTIAL_ENV_NAMES"
#: A variable whose name says it holds a secret.
SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSW|CREDENTIAL|AUTH|COOKIE|SESSION|PROXY", re.IGNORECASE)
#: Shorter values are not redacted: they would blank ordinary words.
MIN_SECRET_LENGTH = 6
#: The recorded text is at most this long.
TEXT_LIMIT = 2000
REDACTED = "[REDACTED]"

#: Variable names this process was told hold secrets (plugins' declared
#: environment, the Driver's key variable); see :func:`declare_secret_names`.
_DECLARED: set[str] = set()

#: Modules (by ``__name__``) whose messages may be recorded.
_PLATFORM_PREFIXES = ("multivac_rsi.", "multivac_rsi_")


def declare_secret_names(names: Iterable[str]) -> None:
    """Remember variable names whose values are secrets, for every later redaction in this process.

    The launch check and the run's startup call this with what plugins declare
    they read (``required_environment()``) and the Driver's ``api_key_env``, so
    a key under a name that does not look like one (``JUDGE_SK``) is still
    redacted by value.
    """
    _DECLARED.update(name for name in names if isinstance(name, str) and name)


def secret_values(environ: Mapping[str, str] | None = None, *, names: Iterable[str] = ()) -> set[str]:
    """Every value in ``environ`` that is a secret, by its variable's name."""
    environ = os.environ if environ is None else environ
    marked = {name.strip() for name in str(environ.get(CREDENTIAL_NAMES_ENV) or "").split(",") if name.strip()}
    marked.update(_DECLARED)
    marked.update(names)
    values = set()
    for name, value in environ.items():
        if name == CREDENTIAL_NAMES_ENV or not isinstance(value, str):
            continue
        if name in marked or SECRET_NAME.search(name):
            for candidate in (value, value.strip(), value.replace("\r", "").strip()):
                if len(candidate) >= MIN_SECRET_LENGTH:
                    values.add(candidate)
    return values


def redact(text: str, secrets: Iterable[str]) -> str:
    """Replace each real secret value (longest first) with ``[REDACTED]``."""
    for secret in sorted({item for item in secrets if isinstance(item, str) and len(item) >= MIN_SECRET_LENGTH},
                         key=len, reverse=True):
        text = text.replace(secret, REDACTED)
    return text


def _is_platform_module(module) -> bool:
    if not isinstance(module, str):
        return False
    from multivac_rsi.plugin_reference import MODULE_PREFIX as PACKAGE_PLUGIN_PREFIX
    return (module in ("multivac_rsi", "__main__") or module.startswith(_PLATFORM_PREFIXES)
            or module.startswith(PACKAGE_PLUGIN_PREFIX))


def raising_module(error: BaseException) -> str | None:
    """The module of the frame that raised ``error``, when it is platform or plugin code.

    The innermost traceback frame is where the ``raise`` ran (or where a
    built-in operation failed). ``__main__`` counts only when it is this
    package's controller (``python -m multivac_rsi.run_config``).
    """
    cursor, last = error.__traceback__, None
    while cursor is not None:
        last, cursor = cursor, cursor.tb_next
    if last is None:
        return None
    frame = last.tb_frame
    module = frame.f_globals.get("__name__")
    if module == "__main__":
        from multivac_rsi.run_config import _platform_module
        return _platform_module(frame)
    return module if _is_platform_module(module) else None


def failure_text(error: BaseException, *, environ: Mapping[str, str] | None = None,
                 secret_names: Iterable[str] = ()) -> dict:
    """``{"error": text, "error_raised_in": module}`` for an error the platform may report, else ``{}``.

    A :class:`~multivac_rsi.launch_readiness.LaunchRefusal` or an observation
    ``CapabilityRefusal`` is built from names only and is always kept; any
    other error is kept when platform or plugin code raised it. Either way the
    text is redacted by the controller's real secret values and bounded.
    """
    public = getattr(error, "public_message", None)
    module = raising_module(error)
    if not isinstance(public, str) and module is None:
        return {}
    text = public if isinstance(public, str) else str(error)
    if not text.strip():
        return {}
    text = redact(text, secret_values(environ, names=secret_names))
    if len(text) > TEXT_LIMIT:
        text = text[:TEXT_LIMIT] + "... [truncated]"
    out = {"error": text}
    if module is not None:
        out["error_raised_in"] = module
    return out


__all__ = ["CREDENTIAL_NAMES_ENV", "REDACTED", "declare_secret_names", "failure_text", "raising_module", "redact",
           "secret_values"]
