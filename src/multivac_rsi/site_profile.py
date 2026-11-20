"""Site profiles (``multivac_rsi.site.v1``): the values that differ per deployment.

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
``{site:agent_runner_image}`` rather than writing a digest of its own.

A site profile is local to its deployment and is not committed. It lives
*outside* every checkout, at ``$XDG_CONFIG_HOME/multivac-rsi/site.json`` (by default
``~/.config/multivac-rsi/site.json``), beside the credential files it names. One
profile per machine is the point: a checkout is disposable -- a fresh worktree, a
``git clean -xdf``, a frozen snapshot -- and the deployment it sits on is not, so
a profile kept inside a checkout becomes as many profiles as there are checkouts
and they drift. ``find_profiles`` is the one resolver; everything that needs a
profile without being handed one goes through it.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Mapping
from urllib.parse import urlsplit
from multivac_rsi import legacy_identifiers

SITE_SCHEMA = "multivac_rsi.site.v1"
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
    # A deployment whose quota groups are split by card count declares the
    # GPU side here. Absent, every lease goes to rjob_charged_group, which is
    # what every site did before this existed. A run needs both a 0-card
    # worker lease and a carded training or inference lease, and a quota group
    # that refuses 0-card jobs cannot serve the first -- which is why no GPU
    # run had ever started at the deployment this was written for.
    # The scheduler selector for the leases that are *not* carded. The
    # backend asks for a private machine of the charged group by default, and
    # a quota group that has none then matches no node at all: a 0-card worker
    # lease sat in Inqueue for its whole hour on
    # "0/1936 nodes are unavailable: 1936 task node selector does not match
    # node labels", and the run died of a provisioning timeout with a carded
    # deployment lease idling beside it. A deployment whose 0-card queue has
    # no private machines declares it here: "" sends no selector at all,
    # which is what a submission by hand does, and any other value is sent as
    # --private-machine=<value>. The carded side falls back to this when
    # rjob_gpu_private_machine is absent, as it always has.
    "rjob_private_machine": "private_machine",
    "rjob_gpu_charged_group": "gpu_charged_group",
    "rjob_gpu_namespace": "gpu_namespace",
    "rjob_gpu_private_machine": "gpu_private_machine",
    "rjob_gpu_ssh_namespace": "gpu_ssh_namespace",
    # An optional further cap, in seconds, on the finite sleep that keeps a
    # leased unit alive (multivac_rsi.compute.placeholder). Absent, the sleep is
    # bounded by the lease's own lifetime alone.
    "placeholder_max_s": "placeholder_max_s",
    # How long a unit may wait to be placed before the run ends with
    # stop placement_timeout (multivac_rsi.placement): seconds, or seconds per
    # lease role. It sits below a unit's and a run's own value.
    "placement_timeout_s": "site_placement_timeout_s",
}
REQUIRED_FIELDS = ("control_host", "snapshots_root", "runs_root", "records_root", "python", "tmp_root")
#: The profile's own fields a configuration may name as ``{site:NAME}``: the
#: required ones, and ``egress_proxy`` when the site declares it (``load_site``
#: validates it as an http(s) proxy URL). A ``values`` entry of the same name
#: would be the same fact kept twice, so loading refuses one.
PROFILE_VALUE_FIELDS = (*REQUIRED_FIELDS, "egress_proxy")
SITE_FIELDS = {"schema_version", "description", "credential_files", "controller_profile", "no_proxy", "egress_proxy",
               "driver_models",
               "values", "storage", "operator_ssh", "web_public_base",
               *REQUIRED_FIELDS, *RJOB_FIELDS, *OPTIONAL_RJOB_FIELDS}
#: The agent-runner container image, digest-pinned. An outside deployment builds
#: its own and names it here once; no example configuration carries a digest.
AGENT_RUNNER_IMAGE_VALUE = "agent_runner_image"
VALUE_NAME = re.compile(r"[a-z][a-z0-9_]*")
VALUE_PLACEHOLDER = re.compile(r"\{site:([a-z][a-z0-9_]*)\}")

# ------------------------------------------------------- where the profile is

#: The per-machine directory holding this deployment's own state: the profile
#: and the credential files it names. Outside every checkout on purpose.
CONFIG_DIR_NAME = "multivac-rsi"
#: The one profile a machine has.
PROFILE_FILE = "site.json"
#: An operator who has decided this machine holds no deployment values writes
#: this, so "none" is something the machine states rather than something a
#: caller infers from an absence.
NO_PROFILE_FILE = "no-site-profile"
#: Names profiles explicitly, ``os.pathsep``-separated. Set and empty means
#: "this machine has none, deliberately" -- what a clone in CI wants.
PROFILE_ENV = "MULTIVAC_RSI_SITE_PROFILE"
#: Where profiles used to live, inside the checkout. Still read, so the
#: checkouts that have one -- and the runs they launched -- keep working, and so
#: a leak check still searches for their values. Never the committed template,
#: which carries placeholder values on purpose.
LEGACY_DIR = "examples/sites"
TEMPLATE_NAME = "example.json"

#: What ``find_profiles`` concluded. ``UNKNOWN`` is the one a caller must not
#: treat as ``DECLARED_NONE``: nothing was found and nothing was said, so an
#: answer reached from it was reached by reading nothing.
FOUND = "found"
DECLARED_NONE = "declared-none"
UNKNOWN = "unknown"


def config_home(environ: Mapping | None = None) -> Path:
    """The per-machine multivac-rsi directory, honouring ``XDG_CONFIG_HOME``."""
    environ = os.environ if environ is None else environ
    return Path(environ.get("XDG_CONFIG_HOME") or "~/.config").expanduser() / CONFIG_DIR_NAME


def machine_profile(environ: Mapping | None = None) -> Path:
    """Where this machine's profile belongs, whether or not it is there."""
    return config_home(environ) / PROFILE_FILE


def legacy_profiles(root: str | Path) -> list[Path]:
    """The in-checkout profiles a checkout still carries, template excluded."""
    directory = Path(root) / LEGACY_DIR
    if not directory.is_dir():
        return []
    return [path for path in sorted(directory.glob("*.json")) if path.name != TEMPLATE_NAME]


def find_profiles(root: str | Path | None = None, *, environ: Mapping | None = None,
                  extra: tuple | list = ()) -> tuple[list[Path], str, list[Path]]:
    """``(profiles, state, searched)`` -- this machine's site profiles.

    Searched in order: ``PROFILE_ENV``, the per-machine profile, ``extra`` (a
    caller's own sources, such as a checkout's ``git config``), then ``root``'s
    legacy in-checkout copies. ``state`` is one of ``FOUND``, ``DECLARED_NONE``
    or ``UNKNOWN``, and the third is the whole point of returning it:

    * ``FOUND`` -- at least one profile to read.
    * ``DECLARED_NONE`` -- this machine says it has no site values. Either the
      per-machine directory does not exist at all, which is a clone on a machine
      that was never set up as a deployment, or it exists and holds
      ``NO_PROFILE_FILE``, which an operator wrote on purpose.
    * ``UNKNOWN`` -- the directory exists, so this machine *was* set up, but the
      profile is not in it and nothing says it should not be. The baseline went
      missing. A caller that would otherwise approve something must refuse.

    The discriminator between the last two is the per-machine directory, and it
    works because nothing a checkout does can create or remove it: ``git clean
    -xdf``, deleting ``examples/sites``, making a worktree and freezing a
    snapshot all leave it exactly as it was.
    """
    environ = os.environ if environ is None else environ
    searched: list[Path] = []
    named = environ.get(PROFILE_ENV)
    if named is not None:
        if not named.strip():
            return [], DECLARED_NONE, searched
        paths = [Path(part).expanduser() for part in named.split(os.pathsep) if part]
        searched += paths
        present = [path for path in paths if path.is_file()]
        # Named and not there is a mistake, not an absence.
        return present, (FOUND if present else UNKNOWN), searched
    # Nothing names a profile, so the machine's own is next. A profile still
    # under the old directory or the old variable is not "no profile": going on
    # would report "this machine has no site values" having read none of them.
    renamed = legacy_identifiers.renamed_settings(environ, variables=legacy_identifiers.SITE_PROFILE_VARIABLES)
    if renamed:
        raise legacy_identifiers.SettingRenamed("; ".join(renamed))
    home = config_home(environ)
    one = machine_profile(environ)
    searched.append(one)
    found = [one] if one.is_file() else []
    for path in extra:
        searched.append(Path(path))
        if Path(path).is_file():
            found.append(Path(path))
    if root is not None:
        for path in legacy_profiles(root):
            searched.append(path)
            found.append(path)
    if found:
        return found, FOUND, searched
    if (home / NO_PROFILE_FILE).exists() or not home.exists():
        return [], DECLARED_NONE, searched
    return [], UNKNOWN, searched


def where_to_put_one(environ: Mapping | None = None) -> str:
    """The sentence a caller prints when it has no profile to read."""
    return ("put this deployment's profile at %s (cp examples/sites/%s there and fill "
            "it in), name one with %s=/path/to/site.json, or -- on a machine that has no "
            "site values -- record that: touch %s"
            % (machine_profile(environ), TEMPLATE_NAME, PROFILE_ENV,
               config_home(environ) / NO_PROFILE_FILE))


def load_site(path: str | Path) -> dict:
    site = json.loads(Path(path).read_text(encoding="utf-8"))
    if legacy_identifiers.current(site.get("schema_version")) != SITE_SCHEMA or not set(site) <= SITE_FIELDS:
        # A run holds the code it was launched with (a ``git archive HEAD``
        # snapshot on PYTHONPATH), so a top-level field this checkout does not
        # know refuses the whole profile for every run still holding older
        # code. ``values`` is an open mapping and is where a new deployment
        # value goes; a top-level field is for the few that have to be
        # validated or required here, and adding one is a flag day.
        raise ValueError(f"site profile must be {SITE_SCHEMA} with known fields only "
                         f"(unknown: {', '.join(sorted(set(site) - SITE_FIELDS)) or 'none'}). "
                         "A deployment value that is only read through {site:NAME} belongs in "
                         "values, which takes any lower_snake_case name and needs no change here")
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
    # A proxy that routes by port wants "{port}" in the template; one that
    # serves a fixed path (an nginx location, say) has no port to substitute,
    # so a plain address is as valid as a template.
    if base is not None and not (isinstance(base, str) and base
                                 and urlsplit(base).scheme in ("http", "https")):
        raise ValueError("site web_public_base must be an http(s) address, holding {port} when "
                         "the proxy routes by port and a fixed path when it does not")
    values = site.get("values", {})
    if not isinstance(values, dict) or not all(isinstance(name, str) and VALUE_NAME.fullmatch(name)
                                               and isinstance(value, str) and value for name, value in values.items()):
        raise ValueError("site values must map lower_snake_case names to nonempty strings")
    shadowed = sorted(name for name in values if name in PROFILE_VALUE_FIELDS)
    if shadowed:
        # bind_values reads these from the profile's own fields, so a values entry
        # of the same name is a second place to keep one fact, and they drift.
        raise ValueError("site values may not redefine the profile's own fields: "
                         + ", ".join(shadowed))
    runner = values.get(AGENT_RUNNER_IMAGE_VALUE)
    if runner is not None and "@sha256:" not in runner:
        # A floating tag resolves to whatever the registry holds at lease time, so a run
        # would record an image nobody can replay it from.
        raise ValueError(f"site values.{AGENT_RUNNER_IMAGE_VALUE} must be digest-pinned "
                         "(<repository>@sha256:<digest>); a floating tag is refused")
    if "storage" in site:
        # Disk limits every run launched on this site gets (multivac_rsi.storage).
        from multivac_rsi.storage import parse_storage
        parse_storage(site["storage"])
    if "driver_models" in site:
        # What this deployment's gateway does to particular models -- a
        # site fact, never a platform one. launch_example copies it into each
        # run's observation.driver_models for the capability preflight.
        from multivac_rsi.observation import parse_driver_models
        parse_driver_models(site["driver_models"], "site driver_models")
    return site


def bind_values(text: str, site: Mapping) -> str:
    """Replace each ``{site:NAME}`` in JSON text with that site fact; a missing name is an error.

    A name is read from ``values``, or, failing that, from the profile's own
    fields in ``PROFILE_VALUE_FIELDS`` -- ``control_host``, the roots and
    ``egress_proxy`` are site facts already, and a configuration that needs one
    should not make the operator write it twice under a second name.
    ``load_site`` refuses a profile that defines both.
    """
    values = site.get("values") or {}

    def value(match):
        name = match.group(1)
        if name in values:
            found = values[name]
        elif name in PROFILE_VALUE_FIELDS and isinstance(site.get(name), str) and site[name]:
            found = site[name]
        else:
            raise ValueError(f"{match.group(0)} needs the site profile's values.{name}")
        return json.dumps(found)[1:-1]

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
