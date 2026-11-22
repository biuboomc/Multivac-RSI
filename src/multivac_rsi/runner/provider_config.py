"""One declared shape for the gateway configuration a harness writes.

Each CLI reads a file of its own design -- Codex a TOML profile, OpenCode and
Pi their own JSON -- and those shapes belong to them, not to us.  What was ours
and written once per engine is the part in between: which gateway setting each
value comes from, which values a run must supply before a turn can start, and
where the file lands.  An engine declares that here, so one run config means
one thing for every harness, and a model a run forgot to select is the same
error whichever harness it selected.

Not every engine writes such a file.  DSH hands the gateway to its SDK as call
arguments and a content-addressed patch, and Claude Code wires it through the
environment; both declare their settings and their requirements and no
document.  The credential is never a value in a document: a CLI is told the
name of the variable to read, because the worker's workspace and its artifacts
are collected and a key written into them would be collected with them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence


class _Omit:
    """A declared value the resolved settings leave absent."""

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "OMIT"


#: A key whose declared value is absent is left out of the document entirely,
#: so a CLI sees its own default rather than an empty string.
OMIT = _Omit()


@dataclass(frozen=True)
class Setting:
    """A document value taken from one declared gateway setting."""

    name: str
    #: Shapes the resolved value for a CLI that wants it another way, such as
    #: OpenCode's bare model id where the run config may carry ``provider/model``.
    via: Callable[[str], object] | None = None


@dataclass(frozen=True)
class Computed:
    """A document value derived from the resolved settings as a whole."""

    of: Callable[[Mapping[str, str]], object]


@dataclass(frozen=True)
class CredentialRef:
    """A reference to the credential's variable, never the credential.

    Each CLI spells it differently: Codex names the variable, OpenCode wants
    ``{env:NAME}`` and Pi ``$NAME``.  The style is declared so the difference
    between them is visible in one place instead of inferred from three files.
    """

    style: str = "name"

    def render(self, variable: str) -> str:
        if not variable:
            raise ValueError("a credential reference needs a declared api_key variable")
        if self.style == "name":
            return variable
        if self.style == "braced":
            return "{env:" + variable + "}"
        if self.style == "dollar":
            return "$" + variable
        raise ValueError(f"unknown credential reference style: {self.style!r}")


@dataclass(frozen=True)
class Table:
    """One TOML table: ``name`` empty is the top level, which comes first."""

    name: object
    entries: Mapping[str, object]


@dataclass(frozen=True)
class Document:
    """Where an engine's gateway configuration goes, and what it says."""

    format: str
    body: object
    #: The variable a ``CredentialRef`` in this document refers to.
    credential_variable: str = ""

    def render(self) -> str:
        if self.format == "json":
            import json

            return json.dumps(self.body, indent=2) + "\n"
        if self.format == "toml":
            return "".join(_toml_table(table) for table in self.body)
        raise ValueError(f"unknown gateway configuration format: {self.format!r}")


def resolve(body: object, settings: Mapping[str, str], *, credential_variable: str = "") -> object:
    """Render a declared body against resolved settings, dropping what is absent."""
    if body is OMIT:
        # A declaration may say so directly, where Codex names a model catalog
        # only when one exists.
        return OMIT
    if isinstance(body, Setting):
        value = str(settings.get(body.name) or "")
        if not value:
            return OMIT
        return body.via(value) if body.via is not None else value
    if isinstance(body, Computed):
        return body.of(settings)
    if isinstance(body, CredentialRef):
        return body.render(credential_variable)
    if isinstance(body, Mapping):
        out: dict[str, object] = {}
        for key, value in body.items():
            name = resolve(key, settings, credential_variable=credential_variable)
            rendered = resolve(value, settings, credential_variable=credential_variable)
            if name is OMIT or rendered is OMIT:
                continue
            if not isinstance(name, str) or not name:
                raise ValueError(f"a document key must render to a name, not {name!r}")
            out[name] = rendered
        return out
    if isinstance(body, (list, tuple)):
        rendered = [resolve(item, settings, credential_variable=credential_variable) for item in body]
        return [item for item in rendered if item is not OMIT]
    if isinstance(body, (str, int, float, bool)) or body is None:
        return body
    raise ValueError(f"a document cannot carry {type(body).__name__}")


def document(fmt: str, body: object, settings: Mapping[str, str], *,
             credential_variable: str = "") -> Document:
    """A declared body resolved into the document an engine writes."""
    if fmt == "toml":
        tables = tuple(
            Table(resolve(table.name, settings, credential_variable=credential_variable),
                  resolve(table.entries, settings, credential_variable=credential_variable))
            for table in body
        )
        return Document(format=fmt, body=tables, credential_variable=credential_variable)
    return Document(format=fmt,
                    body=resolve(body, settings, credential_variable=credential_variable),
                    credential_variable=credential_variable)


def _toml_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    raise ValueError(f"a TOML entry cannot carry {type(value).__name__}")


def _toml_table(table: Table) -> str:
    lines = []
    name = table.name
    if name is OMIT:
        return ""
    if name:
        if not isinstance(name, str):
            raise ValueError(f"a TOML table name must render to a name, not {name!r}")
        lines.append(f"[{name}]")
    for key, value in table.entries.items():
        lines.append(f"{key} = {_toml_value(value)}")
    return "\n".join(lines) + "\n\n" if lines else ""


def unconfigured(engine_id: str, setting: str, declared: Mapping[str, Sequence[str]]) -> str:
    """The one message every harness gives for a gateway a run left unset."""
    names = " or ".join(declared.get(setting, ()))
    where = f"set {names}" if names else "declare where it comes from"
    return (f"{engine_id} has no gateway {setting}: {where}, "
            "or select one in the run config's agent driver")


__all__ = ["OMIT", "Computed", "CredentialRef", "Document", "Setting", "Table",
           "document", "resolve", "unconfigured"]
