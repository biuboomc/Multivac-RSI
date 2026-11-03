"""Site profiles (``rsiplat.site.v1``): the values that differ per deployment.

A site profile names the control host, run and record directories, credential
files, the controller's network and temporary-directory environment, the rjob
deployment values and, optionally, the HTTP proxy a run may give its workers for
internet access (``egress_proxy``). The rjob backend has no default for any of the
``rjob_*`` fields; ``rjob_options`` is the only place they are turned into
backend options. ``values`` names the remaining site values example configs use,
such as the storage root, model gateway and image registries; a config names one
as ``{site:NAME}`` and ``bind_values`` fills it in. ``values.agent_runner_image``
is the one value the platform knows by name: this deployment's digest-pinned
agent-runner, which every example configuration names as
``{site:agent_runner_image}`` rather than writing a digest of its own. A site
profile is local to its deployment and is not committed.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Mapping
from urllib.parse import urlsplit

SITE_SCHEMA = "rsiplat.site.v1"
# Site field -> RjobRlaunchBackend option.
RJOB_FIELDS = {
    "rjob_charged_group": "charged_group",
    "rjob_image": "image",
    "rjob_ssh_gateway": "ssh_gateway",
    "rjob_ssh_namespace": "ssh_namespace",
    "rjob_ssh_cluster_user": "ssh_cluster_user",
    "rjob_gpfs_host_base": "gpfs_host_base",
    "rjob_gpfs_uri_base": "gpfs_uri_base",
}
# Optional site field -> option; absent means the feature is off.
OPTIONAL_RJOB_FIELDS = {
    "rjob_direct_ssh_port": "direct_ssh_port",  # the unit sshd port that direct ssh relays to
}
REQUIRED_FIELDS = ("control_host", "snapshots_root", "runs_root", "records_root", "python", "tmp_root")
SITE_FIELDS = {"schema_version", "description", "credential_files", "controller_profile", "no_proxy", "egress_proxy",
               "values", "storage", "operator_ssh", "web_public_base",
               *REQUIRED_FIELDS, *RJOB_FIELDS, *OPTIONAL_RJOB_FIELDS}
#: The agent-runner container image, digest-pinned. An outside deployment builds
#: its own and names it here once; no example configuration carries a digest.
AGENT_RUNNER_IMAGE_VALUE = "agent_runner_image"
VALUE_NAME = re.compile(r"[a-z][a-z0-9_]*")
VALUE_PLACEHOLDER = re.compile(r"\{site:([a-z][a-z0-9_]*)\}")


def load_site(path: str | Path) -> dict:
    site = json.loads(Path(path).read_text(encoding="utf-8"))
    if site.get("schema_version") != SITE_SCHEMA or not set(site) <= SITE_FIELDS:
        raise ValueError(f"site profile must be {SITE_SCHEMA} with known fields only")
    for name in REQUIRED_FIELDS:
        if not isinstance(site.get(name), str) or not site[name]:
            raise ValueError(f"site profile requires {name}")
    proxy = site.get("egress_proxy")
    if proxy is not None:
        parts = urlsplit(proxy) if isinstance(proxy, str) else None
        if parts is None or parts.scheme not in ("http", "https") or not parts.hostname or parts.path not in ("", "/"):
            raise ValueError("site egress_proxy must be an http(s)://host:port proxy URL")
    if "operator_ssh" in site and not (isinstance(site["operator_ssh"], str) and site["operator_ssh"]):
        raise ValueError("site operator_ssh must be the destination an operator's ssh reaches "
                         "this host by")
    base = site.get("web_public_base")
    if base is not None and not (isinstance(base, str) and "{port}" in base
                                 and urlsplit(base).scheme in ("http", "https")):
        raise ValueError("site web_public_base must be an http(s) URL template holding {port}")
    values = site.get("values", {})
    if not isinstance(values, dict) or not all(isinstance(name, str) and VALUE_NAME.fullmatch(name)
                                               and isinstance(value, str) and value for name, value in values.items()):
        raise ValueError("site values must map lower_snake_case names to nonempty strings")
    runner = values.get(AGENT_RUNNER_IMAGE_VALUE)
    if runner is not None and "@sha256:" not in runner:
        # A floating tag resolves to whatever the registry holds at lease time, so a run
        # would record an image nobody can replay it from.
        raise ValueError(f"site values.{AGENT_RUNNER_IMAGE_VALUE} must be digest-pinned "
                         "(<repository>@sha256:<digest>); a floating tag is refused")
    if "storage" in site:
        # Disk limits every run launched on this site gets (rsiplat.storage).
        from rsiplat.storage import parse_storage
        parse_storage(site["storage"])
    return site


def bind_values(text: str, site: Mapping) -> str:
    """Replace each ``{site:NAME}`` in JSON text with the site's ``values[NAME]``; a missing name is an error."""
    values = site.get("values") or {}

    def value(match):
        name = match.group(1)
        if name not in values:
            raise ValueError(f"{match.group(0)} needs the site profile's values.{name}")
        return json.dumps(values[name])[1:-1]

    return VALUE_PLACEHOLDER.sub(value, text)


def rjob_options(site: Mapping) -> dict:
    """Backend options for every rjob section; all ``rjob_*`` fields are required."""
    missing = [name for name in RJOB_FIELDS if not isinstance(site.get(name), str) or not site[name]]
    if missing:
        raise ValueError("site profile lacks rjob fields: " + ", ".join(missing))
    options = {option: site[name] for name, option in RJOB_FIELDS.items()}
    for name, option in OPTIONAL_RJOB_FIELDS.items():
        if site.get(name) is not None:
            options[option] = site[name]
    return options
