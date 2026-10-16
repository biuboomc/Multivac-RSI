"""Site profiles (``rsiplat.site.v1``): the values that differ per deployment.

A site profile names the control host, run and record directories, credential
files, the controller's network and temporary-directory environment, and the
rjob deployment values. The rjob backend has no default for any of the
``rjob_*`` fields; ``rjob_options`` is the only place they are turned into
backend options.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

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
SITE_FIELDS = {"schema_version", "description", "credential_files", "controller_profile", "no_proxy",
               *REQUIRED_FIELDS, *RJOB_FIELDS, *OPTIONAL_RJOB_FIELDS}


def load_site(path: str | Path) -> dict:
    site = json.loads(Path(path).read_text(encoding="utf-8"))
    if site.get("schema_version") != SITE_SCHEMA or not set(site) <= SITE_FIELDS:
        raise ValueError(f"site profile must be {SITE_SCHEMA} with known fields only")
    for name in REQUIRED_FIELDS:
        if not isinstance(site.get(name), str) or not site[name]:
            raise ValueError(f"site profile requires {name}")
    return site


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
