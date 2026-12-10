"""Site profiles (``multivac_rsi.site.v1``): the values that differ per deployment.

A site profile names the control host, run and record directories, credential
files, the controller's network and temporary-directory environment, optional
backend deployment values (via ``backends`` or registered deployment hooks)
and, optionally, the HTTP proxy a run may give its workers for internet access
(``egress_proxy``). ``values`` names the remaining site values example configs
use, such as the storage root, model gateway and image registries; a config
names one as ``{site:NAME}`` and ``bind_values`` fills it in.
``values.agent_runner_image`` is the one value the platform knows by name: this
deployment's digest-pinned agent-runner, which every example configuration names
as ``{site:agent_runner_image}`` rather than writing a digest of its own.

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
from typing import Any, Mapping
from urllib.parse import urlsplit
from multivac_rsi import legacy_identifiers

SITE_SCHEMA = "multivac_rsi.site.v1"

# Generic optional site fields -> backend option name; absent means the feature is off.
OPTIONAL_SITE_FIELDS = {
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
SITE_FIELDS = {
    "schema_version", "description", "credential_files", "controller_profile",
    "no_proxy", "egress_proxy", "driver_models", "values", "storage",
    "operator_ssh", "web_public_base", "backends",
    *REQUIRED_FIELDS, *OPTIONAL_SITE_FIELDS,
}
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
      operator set ``PROFILE_ENV=""``, or wrote ``NO_PROFILE_FILE`` inside a
      per-machine directory, or the directory does not exist yet (which on CI
      or a fresh laptop means no profile was written).
    * ``UNKNOWN`` -- the per-machine directory exists, contains neither
      ``PROFILE_FILE`` nor ``NO_PROFILE_FILE``, and ``PROFILE_ENV`` was not set.
      A site leak check refuses this as incomplete rather than passing.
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
    from multivac_rsi.compute.deployment_hooks import deployment_site_fields

    site = json.loads(Path(path).read_text(encoding="utf-8"))
    allowed_fields = SITE_FIELDS | deployment_site_fields()
    if legacy_identifiers.current(site.get("schema_version")) != SITE_SCHEMA or not set(site) <= allowed_fields:
        # A run holds the code it was launched with (a ``git archive HEAD``
        # snapshot on PYTHONPATH), so a top-level field this checkout does not
        # know refuses the whole profile for every run still holding older
        # code. ``values`` is an open mapping and is where a new deployment
        # value goes; a top-level field is for the few that have to be
        # validated or required here, and adding one is a flag day.
        raise ValueError(f"site profile must be {SITE_SCHEMA} with known fields only "
                         f"(unknown: {', '.join(sorted(set(site) - allowed_fields)) or 'none'}). "
                         "A deployment value that is only read through {site:NAME} belongs in "
                         "values, which takes any lower_snake_case name and needs no change here")
    for name in REQUIRED_FIELDS:
        if not isinstance(site.get(name), str) or not site[name]:
            raise ValueError(f"site profile requires {name}")
    if "backends" in site:
        backends = site["backends"]
        if not isinstance(backends, Mapping) or not all(
            isinstance(name, str) and name.strip() and isinstance(opts, Mapping)
            for name, opts in backends.items()
        ):
            raise ValueError("site backends must map non-empty backend names to option mappings")
    proxy = site.get("egress_proxy")
    if proxy is not None:
        parts = urlsplit(proxy) if isinstance(proxy, str) else None
        if parts is None or parts.scheme not in ("http", "https") or not parts.hostname or parts.path not in ("", "/"):
            raise ValueError("site egress_proxy must be an http(s)://host:port proxy URL")
    if "operator_ssh" in site and not (isinstance(site["operator_ssh"], str) and site["operator_ssh"]):
        raise ValueError("site operator_ssh must be the destination an operator's ssh reaches "
                         "this host by")
    base = site.get("web_public_base")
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
        raise ValueError("site values may not redefine the profile's own fields: "
                         + ", ".join(shadowed))
    runner = values.get(AGENT_RUNNER_IMAGE_VALUE)
    if runner is not None:
        from multivac_rsi.agent_cpu import is_digest_pinned_image
        if not is_digest_pinned_image(runner, allow_local_id=True):
            raise ValueError(f"site values.{AGENT_RUNNER_IMAGE_VALUE} must be digest-pinned "
                             "(<repository>@sha256:<digest> or local Docker Image ID sha256:<64hex>); "
                             "a floating tag is refused")
    if "storage" in site:
        from multivac_rsi.storage import parse_storage
        parse_storage(site["storage"])
    if "driver_models" in site:
        from multivac_rsi.observation import parse_driver_models
        parse_driver_models(site["driver_models"], "site driver_models")
    return site


def bind_values(text: str, site: Mapping) -> str:
    """Replace each ``{site:NAME}`` in JSON text with that site fact; a missing name is an error."""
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


def backend_site_options(backend_name: str, site: Mapping) -> dict[str, Any]:
    """Backend options for ``backend_name`` from a site profile.

    Combines generic :data:`OPTIONAL_SITE_FIELDS`, any registered deployment
    hook's ``site_options(site)``, and ``site.get("backends", {}).get(backend_name, {})``
    (with ``backends[backend_name]`` taking precedence over legacy top-level keys).
    """
    from multivac_rsi.compute.deployment_hooks import deployment_hook_for

    options: dict[str, Any] = {}
    for name, option in OPTIONAL_SITE_FIELDS.items():
        if site.get(name) is not None:
            options[option] = site[name]

    backends_section = site.get("backends")
    backend_override: Mapping[str, Any] = {}
    if isinstance(backends_section, Mapping):
        raw_override = backends_section.get(backend_name)
        if isinstance(raw_override, Mapping):
            backend_override = raw_override

    hook = deployment_hook_for(backend_name)
    if hook is not None:
        site_options_fn = getattr(hook, "site_options", None)
        if callable(site_options_fn):
            required_fields = getattr(hook, "site_fields", None) or {}
            has_legacy = all(isinstance(site.get(k), str) and site[k] for k in required_fields)
            if has_legacy or not backend_override:
                options.update(site_options_fn(site))
            else:
                opt_fields = getattr(hook, "optional_site_fields", None) or {}
                for field_name, opt_name in {**required_fields, **opt_fields}.items():
                    if site.get(field_name) is not None:
                        options[opt_name] = site[field_name]

    if backend_override:
        options.update(backend_override)
    return options
