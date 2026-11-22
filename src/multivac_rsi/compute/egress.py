"""Egress through a declared proxy, for a compute unit or a container in one.

Units on some sites have no route to the internet of their own; a site may run
an HTTP/SOCKS proxy that they can reach. :class:`EgressProxy` is the one
declarative way to say "this unit / this container goes out through that
proxy": a run configuration names it (normally as a ``{site:...}`` value, so
the address lives only in the site profile), and the code that starts the
process asks it for the environment.

It is **off by default**: ``EgressProxy.from_config(None)`` is ``None`` and
nothing changes. When it is on, :meth:`EgressProxy.environment` sets
``HTTP_PROXY``, ``HTTPS_PROXY``, ``ALL_PROXY`` (and the lower-case spellings
many tools read instead) and a ``NO_PROXY`` that always keeps loopback and the
private and carrier-grade ranges direct, plus whatever the caller must keep
off the proxy -- the platform's model relay or proxy above all, so model
traffic never goes out through the egress proxy and a proxy reachable only on
an internal address is never asked to reach another internal address.

Who gets it is the caller's decision and should be narrow: a task evaluator
that needs a download in one container passes it to that container only. The
Agent's unit and the evaluator process get none unless their own configuration
declares it.
"""
from __future__ import annotations

from dataclasses import dataclass
import ipaddress
import re
from typing import Iterable, Mapping
from urllib.parse import urlsplit

SCHEMES = ("http", "https", "socks5", "socks5h")
#: Always direct: loopback, link-local, RFC 1918, carrier-grade NAT (cluster
#: and site addresses), and in-cluster names.
DEFAULT_NO_PROXY: tuple[str, ...] = (
    "localhost", "127.0.0.1", "::1", "169.254.0.0/16", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16",
    "100.64.0.0/10", ".svc", ".cluster.local", ".local")
#: Every variable :meth:`EgressProxy.environment` sets.
PROXY_VARIABLES: tuple[str, ...] = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
                                    "http_proxy", "https_proxy", "all_proxy", "no_proxy")
_ENTRY = re.compile(r"[A-Za-z0-9.:_\-/\[\]*]{1,253}\Z")


def _entry(value: object) -> str:
    if not isinstance(value, str) or not _ENTRY.fullmatch(value.strip()):
        raise ValueError("an egress no_proxy entry is a host name, address or CIDR range")
    return value.strip()


def host_of(url_or_host: str) -> str:
    """The host part of a URL (or the value itself when it is a bare host)."""
    text = str(url_or_host).strip()
    if "://" not in text:
        text = "//" + text
    host = urlsplit(text).hostname
    if not host:
        raise ValueError("no host in " + repr(str(url_or_host)[:80]))
    return host


@dataclass(frozen=True)
class EgressProxy:
    """One proxy a unit or container sends its outbound traffic through."""

    proxy: str
    no_proxy: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.proxy, str):
            raise ValueError("egress proxy must be a URL")
        parts = urlsplit(self.proxy.strip())
        try:
            port = parts.port
        except ValueError as error:
            raise ValueError("egress proxy port is invalid") from error
        if (parts.scheme not in SCHEMES or not parts.hostname or port is None or parts.path not in ("", "/")
                or parts.query or parts.fragment):
            raise ValueError("egress proxy is scheme://host:port with scheme " + "/".join(SCHEMES))
        if parts.username or parts.password:
            # A credential would land in every process environment and log.
            raise ValueError("egress proxy carries no credential")
        object.__setattr__(self, "proxy", parts.scheme + "://" + parts.netloc)
        object.__setattr__(self, "no_proxy", tuple(_entry(item) for item in self.no_proxy))

    @classmethod
    def from_config(cls, raw: object) -> "EgressProxy | None":
        """``None`` / absent / ``{"proxy": null}`` is off; else ``{"proxy": URL, "no_proxy": [...]}``."""
        if raw is None:
            return None
        if not isinstance(raw, Mapping) or set(raw) - {"proxy", "no_proxy"}:
            raise ValueError("egress takes proxy and no_proxy")
        if raw.get("proxy") in (None, ""):
            if raw.get("no_proxy"):
                raise ValueError("egress no_proxy without a proxy has nothing to bypass")
            return None
        entries = raw.get("no_proxy", ())
        if isinstance(entries, str) or not isinstance(entries, (list, tuple)):
            raise ValueError("egress no_proxy is a list")
        return cls(str(raw["proxy"]), tuple(entries))

    def bypass(self, extra: Iterable[str] = ()) -> tuple[str, ...]:
        """Everything kept direct, defaults first, without duplicates."""
        out: list[str] = []
        for value in (*DEFAULT_NO_PROXY, *self.no_proxy, *(host_of(item) for item in extra)):
            entry = _entry(value)
            if entry not in out:
                out.append(entry)
        return tuple(out)

    def environment(self, *, bypass: Iterable[str] = ()) -> dict[str, str]:
        """The proxy variables, upper and lower case; ``bypass`` adds hosts or URLs to keep direct."""
        skip = ",".join(self.bypass(bypass))
        return {"HTTP_PROXY": self.proxy, "HTTPS_PROXY": self.proxy, "ALL_PROXY": self.proxy,
                "http_proxy": self.proxy, "https_proxy": self.proxy, "all_proxy": self.proxy,
                "NO_PROXY": skip, "no_proxy": skip}

    def protocol(self) -> dict[str, object]:
        """What an evaluator fingerprint records: that egress is on and what stays direct, not the address."""
        return {"enabled": True, "scheme": urlsplit(self.proxy).scheme, "no_proxy": list(self.no_proxy)}

    def covers(self, host: str) -> bool:
        """Whether ``host`` is kept direct by the defaults or the declared entries (exact, suffix or CIDR)."""
        for entry in self.bypass():
            if entry == host or (entry.startswith(".") and host.endswith(entry)):
                return True
            if "/" in entry:
                try:
                    if ipaddress.ip_address(host) in ipaddress.ip_network(entry, strict=False):
                        return True
                except ValueError:
                    continue
        return False


def merge_environment(env: Mapping[str, str] | None, egress: "EgressProxy | None", *,
                      bypass: Iterable[str] = ()) -> dict[str, str]:
    """``env`` with the egress variables added; a caller's own proxy variable beside a declared egress is refused."""
    out = dict(env or {})
    if egress is None:
        return out
    clash = sorted(set(out) & set(PROXY_VARIABLES))
    if clash:
        raise ValueError("a container with declared egress sets its own " + ", ".join(clash))
    out.update(egress.environment(bypass=bypass))
    return out
