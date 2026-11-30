"""Assembling a framework runtime image at launch: resolve once, build, never push.

``framework_images`` offers two ways to name the runtime a library runs in: a
prebuilt image named by its registry digest, and an image a human resolved and
built out of band with ``resolve`` / ``prepare``. Both require the version to be
written out, and a run that wants to follow a library's releases has to be
edited, re-resolved and re-pinned by hand.

This is the third way. A run configuration says ``latest`` and the platform
resolves it **once**, before it takes any lease, builds the image on the Docker
daemon the run's own compute backend drives, reads every version back out of
the built image, runs the configured functional smoke, and writes a receipt --
then the run proceeds exactly as a prebuilt run does, because what the receipt
holds by then is one concrete image and one concrete version per library.

Nothing is pushed. An image that was never pushed exists only on the daemon
that built it, so this path is scoped to the daemon the controller itself
drives: :func:`check_image_endpoints` refuses, before anything is built, a run
whose compute backend is not that daemon. ``docs/LOCAL_IMAGE_ASSEMBLY.md`` has
the design and ``docs/evidence/2026-11-19-remote-docker-daemon.json`` the
measurements behind that scope -- in short, a bind mount is resolved by the
daemon, so pointing the backend at another machine turns every host mount into
an empty directory without refusing the lease.

An assembled image can be **pushed** to this deployment's own private
repository, which is the only way a scheduler's lease can use it: a cluster
worker pulls by digest from a registry and cannot see a daemon's local images
at all (measured: an image built on one daemon does not exist on another). The
push is off unless an assemble block asks for it, build-without-push stays the
default, and the lease then names the image by the digest the registry gave
back -- never a tag, which can be moved.

Two downloads can happen on this path and neither is implicit:

* **pip resolution** reaches the site's index through the site's proxy. It is
  the one networked step, and it is what ``latest`` means.
* **the base image is never pulled.** It must already be on the daemon.
  Assembly refuses and names it otherwise, so every image byte that arrives on
  a machine arrived from a command a human ran.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Mapping, Sequence

from multivac_rsi.framework_images import (
    CONSTRAINT_LINE,
    DIGEST_IMAGE,
    DockerWheelResolver,
    PACKAGE_NAME,
    lock_wheelhouse,
    pins_from_pip_report,
    sha256_file,
    smoke_argv,
)
from multivac_rsi.launch_readiness import LaunchRefusal

#: Where a run keeps what it resolved and built. A chain shares one directory
#: (:func:`assembly_root`), because every generation runs the version the chain
#: resolved, not a version of its own.
ASSEMBLY_DIR = "framework_assembly"

#: What a package version may be asked for instead of a number.
LATEST = "latest"
#: Leave the base image's own version in place: the request becomes a
#: constraint rather than something to install, so a dependency resolution
#: cannot drag it forward. This is the knob for "the library's latest release
#: against the torch this base image ships".
KEEP = "keep"

#: ``source`` in a receipt entry this path writes: an image that stayed on the
#: daemon that built it, and one that was pushed to this deployment's own
#: repository and is named by the digest the registry answered with. A receipt
#: written before this field existed has none and is read as pushed, which is
#: what ``framework_images.prepare`` has always done.
SOURCE_LOCAL = "local_build_unpushed"
SOURCE_ASSEMBLED_PUSHED = "assembled_and_pushed"

LABEL_KEY = "multivac-rsi.assembly.key"
LABEL_LOCK = "multivac-rsi.assembly.lock"
LABEL_BASE = "multivac-rsi.assembly.base"
LABEL_RUN = "multivac-rsi.assembly.run"

#: Where the configured smoke's own files are mounted, read-only. The smoke
#: exercises the libraries the image ships; its script is the task's, so it is
#: mounted rather than baked into a layer.
SMOKE_MOUNT = "/opt/multivac-rsi/smoke"

#: An image this path built, identified the only way an unpushed image can be.
LOCAL_IMAGE_ID = re.compile(r"^sha256:[0-9a-f]{64}$")

#: What a lease image and a version become while a configuration is read but
#: not yet resolved -- a static check does arithmetic over leases and has no
#: resolution to work from. Neither is a usable value anywhere: the image
#: names nothing a daemon holds and the version matches no release, so a path
#: that skipped assembly fails loudly instead of running the base image.
PENDING_IMAGE = "multivac-rsi-pending-assembly"
PENDING_VERSION = "pending-assembly"

#: Estimated on-disk cost of installing a wheelhouse, as a multiple of the
#: wheels' own bytes (unpacking, plus pip's own copies).
DEFAULT_EXPANSION = 3.0
#: Free space that must remain after that cost, or the build is refused.
DEFAULT_MIN_FREE_GB = 20

_FILE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def snapshot_root() -> Path | None:
    """The code snapshot this process is running from, if it is running from one.

    A launch exports ``git archive HEAD`` and puts ``<snap>/src`` on
    PYTHONPATH, so the tree is two parents above this module. It is immutable
    for the run's lifetime, which is what makes a file inside it as safe to
    name as one beside the configuration.
    """
    root = Path(__file__).resolve().parents[2]
    return root if (root / "examples").is_dir() else None


def configured_file(value: object, *, root: Path, label: str) -> Path:
    """A file a configuration names, as a path this run is allowed to read.

    A relative path resolves against the configuration's own directory, as
    before. An absolute one is accepted only inside that directory or inside
    the code snapshot this run executes -- which is where ``{config_dir}``
    points once a launcher has expanded it.

    Why an absolute form has to be allowed at all: ``scripts/launch_example.py``
    writes the bound configuration into a staging directory beside the records
    and launches the controller there, so a path relative to "the
    configuration's directory" points at that staging directory and at nothing
    else. Measured: every assemble block with ``constraints`` or
    ``smoke.files`` was unlaunchable through the launcher. The launcher already
    expands ``{config_dir}`` in a fragment to the example's folder inside the
    snapshot, so naming the file that way is the existing mechanism; what was
    missing was permission to use it.
    """
    if not isinstance(value, str) or not value or ".." in PurePosixPath(value).parts:
        raise ValueError(label + " must be a path with no .. inside the configuration directory "
                         "or this run's code snapshot ({config_dir}/NAME)")
    path = (root / value).resolve()
    allowed = [root.resolve()]
    snapshot = snapshot_root()
    if snapshot is not None:
        allowed.append(snapshot)
    if path.is_symlink() or not path.is_file():
        raise ValueError(label + " is missing: " + value)
    if not any(path.is_relative_to(item) for item in allowed):
        raise ValueError(label + " is outside both the configuration's directory and this run's "
                         "code snapshot, and a configuration may not reach past them: " + value)
    return path
_ABSOLUTE = re.compile(r"/[A-Za-z0-9_./-]+")
_ROLE_SECTIONS = (("train", "training"), ("infer", "inference"))


# ----------------------------------------------------------------- the request
@dataclass(frozen=True)
class SmokeSpec:
    """A functional check the built image must pass before the run starts.

    A version probe reads metadata; it cannot tell that a kernel package was
    built against another torch ABI. This runs the configured command in the
    image, with the task's own files mounted read-only and optionally with
    cards, and the exit code decides.
    """

    command: tuple[str, ...]
    files: Mapping[str, Path]
    mounts: tuple[tuple[str, str], ...]
    env: Mapping[str, str]
    gpu: int
    network: str
    timeout_s: int
    on_cache_hit: str

    @classmethod
    def from_config(cls, raw: object, *, python: str, root: Path) -> "SmokeSpec":
        required = {"command"}
        optional = {"files", "mounts", "env", "gpu", "network", "timeout_s", "on_cache_hit"}
        if not isinstance(raw, Mapping) or not required <= set(raw) or set(raw) - (required | optional):
            raise ValueError("smoke requires a command and may set files, mounts, env, gpu, "
                             "network, timeout_s and on_cache_hit")
        command = smoke_argv(raw["command"], python)
        files = {}
        for name, value in dict(raw.get("files", {})).items():
            if not isinstance(name, str) or not _FILE_NAME.fullmatch(name):
                raise ValueError("a smoke file name must be a plain file name: " + repr(name))
            files[name] = configured_file(value, root=root, label="smoke file " + name)
        mounts = []
        for item in raw.get("mounts", []):
            if (not isinstance(item, Mapping) or set(item) - {"source", "target"} or {"source", "target"} - set(item)
                    or any(not isinstance(item[key], str) or not _ABSOLUTE.fullmatch(item[key])
                           or ".." in PurePosixPath(item[key]).parts for key in ("source", "target"))):
                raise ValueError("a smoke mount names an absolute source and an absolute target")
            if PurePosixPath(item["target"]) == PurePosixPath(SMOKE_MOUNT) or PurePosixPath(
                    SMOKE_MOUNT) in PurePosixPath(item["target"]).parents:
                raise ValueError("a smoke mount may not cover the smoke files at " + SMOKE_MOUNT)
            mounts.append((item["source"], item["target"]))
        environment = {}
        for name, value in dict(raw.get("env", {})).items():
            if (not isinstance(name, str) or not re.fullmatch(r"[A-Z][A-Z0-9_]*", name)
                    or not isinstance(value, str) or "\x00" in value):
                raise ValueError("smoke env names must be upper-case variables with string values")
            environment[name] = value
        gpu = raw.get("gpu", 0)
        if type(gpu) is not int or gpu < 0:
            raise ValueError("smoke gpu must be a whole number of cards")
        network = raw.get("network", "none")
        if network not in ("none", "bridge"):
            raise ValueError("smoke network must be none or bridge")
        timeout_s = raw.get("timeout_s", 300)
        if type(timeout_s) is not int or timeout_s < 1:
            raise ValueError("smoke timeout_s must be a positive whole number of seconds")
        on_cache_hit = raw.get("on_cache_hit", "always")
        if on_cache_hit not in ("always", "once"):
            raise ValueError("smoke on_cache_hit must be always or once")
        return cls(command, files, tuple(mounts), environment, gpu, network, timeout_s, on_cache_hit)

    def request(self) -> dict:
        """What identifies this smoke across machines: contents, not paths."""
        return {"command": list(self.command),
                "files": {name: sha256_file(path) for name, path in sorted(self.files.items())},
                "mounts": [list(pair) for pair in self.mounts],
                "env": dict(sorted(self.env.items())),
                "gpu": self.gpu, "network": self.network, "timeout_s": self.timeout_s}


#: How an assemble block may answer "where is latest asked". ``configured`` is
#: the reproducible one: the index is in the configuration, which in a tracked
#: file means ``{site:NAME}`` and nothing else, so two machines with the same
#: site profile resolve the same way. ``host`` is for getting started: the
#: platform asks this machine's own pip, and records the answer and the files
#: it came from. There is no default and no fall back between them -- what
#: "latest" means must not depend on where a run happens to start.
PYPI_SOURCES = ("configured", "host")

#: A repository reference: a host, an optional port, and a path. No tag and no
#: digest -- the tag is derived from the assembly key and the digest is what
#: the registry answers with.
REPOSITORY = re.compile(r"[a-z0-9][a-z0-9.-]*(?::[0-9]{1,5})?(?:/[a-z0-9]+(?:[._-][a-z0-9]+)*)+")


def utc_day() -> str:
    """Today, UTC, as a tag component. One call per push (see PushSpec.tag)."""
    import time
    return time.strftime("%Y%m%d", time.gmtime())


@dataclass(frozen=True)
class PypiSource:
    """Where this run asks what the latest release is.

    The configured form holds the index itself. A deployment's index is a site
    value, so in a tracked configuration it is written ``{site:NAME}`` and the
    ordinary placeholder binding fills it in -- the same path every other site
    value in a run configuration takes, and no field of its own in the site
    profile's schema. ``values`` holds strings, so the two plural ones are
    space-separated, which is what pip takes on its own command line.
    """

    mode: str
    index_url: str = ""
    extra_index_urls: tuple[str, ...] = ()
    trusted_hosts: tuple[str, ...] = ()

    def __post_init__(self):
        # Every construction goes through here, from_config and a direct one
        # alike, so PYPI_SOURCES is what decides the modes rather than a name
        # only the documentation and a test ever read.
        if self.mode not in PYPI_SOURCES:
            raise ValueError("a pypi source mode is one of " + ", ".join(PYPI_SOURCES))
        if (self.mode == "configured") != bool(self.index_url):
            raise ValueError("a configured pypi source carries the index, and host carries none")

    @classmethod
    def from_config(cls, raw: object) -> "PypiSource":
        if raw == "host":
            return cls("host")
        if not isinstance(raw, Mapping) or not {"index_url"} <= set(raw) or set(raw) - {
                "index_url", "extra_index_urls", "trusted_hosts"}:
            raise ValueError('pypi_source is either "host" or an object with index_url and '
                             "optionally extra_index_urls and trusted_hosts")
        index = raw["index_url"]
        if not isinstance(index, str) or not re.fullmatch(r"https?://[^\s]+", index):
            raise ValueError("pypi_source index_url must be an http(s) package index URL; in a "
                             "tracked configuration it is {site:NAME} and the site profile's "
                             "values hold the address")
        extra = raw.get("extra_index_urls", "")
        if not isinstance(extra, str) or any(not re.fullmatch(r"https?://[^\s]+", url)
                                             for url in extra.split()):
            raise ValueError("pypi_source extra_index_urls must be space-separated http(s) index "
                             "URLs in one string, as a site value holds it")
        hosts = raw.get("trusted_hosts", "")
        if not isinstance(hosts, str) or any(not re.fullmatch(r"[A-Za-z0-9.:-]+", host)
                                             for host in hosts.split()):
            raise ValueError("pypi_source trusted_hosts must be space-separated hostnames in one "
                             "string, as a site value holds it")
        return cls("configured", index, tuple(extra.split()), tuple(hosts.split()))

    def request(self) -> dict:
        """What a resume compares. The machine's own configuration is recorded
        in the receipt rather than here: a run never resolves twice, so a
        changed ``/etc/pip.conf`` is a fact about the first resolution and not
        a reason to refuse the second launch."""
        if self.mode == "host":
            return {"mode": "host"}
        return {"mode": self.mode, "index_url": self.index_url,
                "extra_index_urls": list(self.extra_index_urls),
                "trusted_hosts": list(self.trusted_hosts)}

    def options(self, environ: Mapping[str, str] | None = None) -> dict:
        """What the assembler needs: the index, and what bypasses the proxy."""
        if self.mode == "host":
            return host_pypi(environ)
        return {"mode": "configured", "index_url": self.index_url,
                "extra_index_urls": self.extra_index_urls,
                "trusted_hosts": self.trusted_hosts}


@dataclass(frozen=True)
class PushSpec:
    """Where an assembled image is pushed, so a scheduler's lease can pull it.

    The repository is a deployment fact and belongs in the site profile, named
    from a configuration as ``{site:NAME}``; ``scripts/site_leak_check.py`` is
    what keeps a literal one out of a tracked file.
    """

    repository: str

    @classmethod
    def from_config(cls, raw: object) -> "PushSpec":
        if not isinstance(raw, Mapping) or set(raw) != {"repository"}:
            raise ValueError("push names one repository and nothing else")
        repository = raw["repository"]
        if not isinstance(repository, str) or not REPOSITORY.fullmatch(repository):
            raise ValueError("push repository must be a plain repository reference "
                             "(host[:port]/path), with no tag and no digest")
        if "@" in repository or ":" in repository.rsplit("/", 1)[-1]:
            raise ValueError("push repository must carry no tag and no digest: the tag comes from "
                             "the assembly key and the digest comes from the registry")
        return cls(repository)

    def tag(self, spec: "AssembleImageSpec", key: str, day: str | None = None) -> str:
        """One tag per assembly key per day, and never a tag already in use.

        The key is the content (base image, interpreter, resolved lock,
        Dockerfile template, smoke), so two runs that resolved the same lock
        want the same tag; the date is there so a human reading the repository
        can see when it arrived. Nothing overwrites a tag that exists.

        ``day`` is passed in by a caller that has to use one tag throughout: a
        push started at 23:59:50 UTC and recorded after midnight would compute
        two different days, and the receipt would then name a tag the registry
        does not hold.
        """
        return "multivac-rsi-%s-%s-%s-%s" % (spec.role, spec.adapter, day or utc_day(), key[:12])


@dataclass(frozen=True)
class AssembleImageSpec:
    """One object-form ``lease.image``: what to build, not what was built."""

    role: str
    adapter: str
    base_image: str
    python: str
    version_package: str
    requested: Mapping[str, str]
    # Required, so it carries no default: a None here would reach the resolver
    # as an attribute error instead of a refusal, and a direct construction in
    # a test would silently skip the one thing this field exists to force.
    pypi_source: PypiSource
    constraints: Path | None = None
    remove_packages: tuple[str, ...] = ()
    smoke: SmokeSpec | None = None
    push: PushSpec | None = None
    fallback_image: str = ""
    expansion_factor: float = DEFAULT_EXPANSION
    min_free_gb: int = DEFAULT_MIN_FREE_GB
    remote_endpoint_paths_identical: bool = False

    @classmethod
    def from_config(cls, raw: object, *, role: str, adapter: str, root: Path) -> "AssembleImageSpec":
        required = {"base_image", "python", "version_package", "packages", "pypi_source"}
        optional = {"constraints", "remove_packages", "smoke", "push",
                    "fallback_image", "disk", "remote_endpoint_paths_identical"}
        if not isinstance(raw, Mapping) or not required <= set(raw) or set(raw) - (required | optional):
            missing = sorted(required - set(raw)) if isinstance(raw, Mapping) else []
            if missing == ["pypi_source"]:
                # The one field a first-time reader has to be told about, so the
                # refusal is the instruction rather than a list of field names.
                raise ValueError(
                    'an assemble block must say where "latest" is asked. Either '
                    'pypi_source: {"index_url": "{site:pypi_index_url}"} to resolve from the '
                    "index this deployment names -- put the address in the site profile's "
                    "values, which takes any lower_snake_case name and needs no schema change -- "
                    'or pypi_source: "host" to resolve from this machine\'s own pip '
                    "configuration, which is recorded in the receipt down to the file it came "
                    'from. There is no default: what "latest" means must not depend on where a '
                    "run happens to start")
            raise ValueError("an assemble block requires base_image, python, version_package, "
                             "packages and pypi_source, and may set constraints, "
                             "remove_packages, smoke, push, fallback_image, disk and "
                             "remote_endpoint_paths_identical")
        base = raw["base_image"]
        if not isinstance(base, str) or not DIGEST_IMAGE.fullmatch(base):
            raise ValueError("assemble base_image must be digest-pinned: latest applies to the "
                             "packages, never to the base image")
        python = raw["python"]
        if not isinstance(python, str) or not _ABSOLUTE.fullmatch(python):
            raise ValueError("assemble python must be an absolute interpreter path")
        packages = raw["packages"]
        if not isinstance(packages, Mapping) or not packages or any(
            not isinstance(name, str) or not PACKAGE_NAME.fullmatch(name)
            or not isinstance(value, str)
            or not (value in (LATEST, KEEP) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+!-]*", value))
            for name, value in packages.items()
        ):
            raise ValueError("each assemble package must ask for latest, keep, or an exact version")
        version_package = raw["version_package"]
        if not isinstance(version_package, str) or version_package not in packages:
            raise ValueError("assemble version_package must name one of the requested packages")
        remove = raw.get("remove_packages", [])
        if (not isinstance(remove, list) or len(set(remove)) != len(remove)
                or any(not isinstance(name, str) or not PACKAGE_NAME.fullmatch(name) or name in packages
                       for name in remove)):
            raise ValueError("assemble remove_packages must name distinct distributions outside packages")
        constraints = raw.get("constraints")
        if constraints is not None:
            constraints = configured_file(constraints, root=root, label="assemble constraints")
            kept = [line.strip() for line in constraints.read_text(encoding="utf-8").splitlines()]
            kept = [line for line in kept if line and not line.startswith("#")]
            if not kept or any(not CONSTRAINT_LINE.fullmatch(line) for line in kept):
                raise ValueError("every assemble constraints line must be a comment or one name "
                                 "and version specifier")
        smoke = (SmokeSpec.from_config(raw["smoke"], python=python, root=root)
                 if raw.get("smoke") is not None else None)
        push = PushSpec.from_config(raw["push"]) if raw.get("push") is not None else None
        pypi_source = PypiSource.from_config(raw["pypi_source"])
        fallback = raw.get("fallback_image", "")
        if fallback and (not isinstance(fallback, str) or not DIGEST_IMAGE.fullmatch(fallback)):
            raise ValueError("assemble fallback_image must be a digest-pinned image or absent: a "
                             "fallback is only ever the image the configuration names")
        disk = raw.get("disk", {})
        if not isinstance(disk, Mapping) or set(disk) - {"expansion_factor", "min_free_gb"}:
            raise ValueError("assemble disk may set expansion_factor and min_free_gb")
        expansion = disk.get("expansion_factor", DEFAULT_EXPANSION)
        if type(expansion) not in (int, float) or not 1.0 <= float(expansion) <= 20.0:
            raise ValueError("assemble disk expansion_factor must be between 1 and 20")
        min_free = disk.get("min_free_gb", DEFAULT_MIN_FREE_GB)
        if type(min_free) is not int or min_free < 1:
            # Zero would make the requirement zero for a small wheelhouse, and
            # "free >= 0" is a comparison that can never refuse: a gate that
            # cannot fire is worse than no gate, because the receipt says
            # checked.
            raise ValueError("assemble disk min_free_gb must be a whole number of gigabytes, at "
                             "least 1: keeping nothing free would make the check unable to refuse")
        identical = raw.get("remote_endpoint_paths_identical", False)
        if type(identical) is not bool:
            raise ValueError("assemble remote_endpoint_paths_identical must be boolean")
        return cls(role, adapter, base, python, version_package, dict(packages), pypi_source,
                   constraints, tuple(remove), smoke, push, fallback, float(expansion),
                   int(min_free), identical)

    # -- identity ------------------------------------------------------------
    def request(self) -> dict:
        """The request itself, with file contents in place of their paths.

        This is what a resume and a chain generation compare against: the same
        request means the recorded lock still answers it, and a changed one
        means the configuration asked for something else and the run is refused
        rather than quietly resolved again.
        """
        return {"role": self.role, "adapter": self.adapter, "base_image": self.base_image,
                "python": self.python, "version_package": self.version_package,
                "packages": dict(sorted(self.requested.items())),
                "constraints_sha256": sha256_file(self.constraints) if self.constraints else None,
                "remove_packages": sorted(self.remove_packages),
                "smoke": self.smoke.request() if self.smoke else None,
                "push": {"repository": self.push.repository} if self.push else None,
                "pypi_source": self.pypi_source.request(),
                "fallback_image": self.fallback_image}

    def request_sha256(self) -> str:
        import hashlib
        return hashlib.sha256(json.dumps(self.request(), sort_keys=True,
                                         separators=(",", ":")).encode("utf-8")).hexdigest()

    def latest_names(self) -> list[str]:
        return sorted(name for name, value in self.requested.items() if value == LATEST)

    def kept_names(self) -> list[str]:
        return sorted(name for name, value in self.requested.items() if value == KEEP)

    def pinned(self) -> dict[str, str]:
        return {name: value for name, value in sorted(self.requested.items())
                if value not in (LATEST, KEEP)}

    def key(self, lock_sha256: str) -> str:
        """The cache key: the base image, the interpreter and the resolved lock.

        It cannot be computed before resolution, so the cache spares the build
        and never the resolution. Two runs started an hour apart may resolve
        two different locks and so hold two images; the inventory
        (``framework_images cache --list``) is where that is visible.
        """
        import hashlib
        material = {"base_image": self.base_image, "python": self.python,
                    "lock_sha256": lock_sha256, "remove_packages": sorted(self.remove_packages),
                    "dockerfile": _DOCKERFILE_VERSION,
                    "smoke": self.smoke.request() if self.smoke else None}
        return hashlib.sha256(json.dumps(material, sort_keys=True,
                                         separators=(",", ":")).encode("utf-8")).hexdigest()

    def tag(self, key: str) -> str:
        return "multivac-rsi-assembled:%s-%s-%s" % (self.role, self.adapter, key[:12])


#: Bumped when the generated Dockerfile changes, so an image built by an older
#: template is not reused under a key that now means something else.
_DOCKERFILE_VERSION = 1


# ------------------------------------------------- reading one configuration
def _sections(config) -> list[tuple[str, str, dict]]:
    from multivac_rsi.config_snapshot import thaw_json
    out = []
    for role, name in _ROLE_SECTIONS:
        section = thaw_json(getattr(config, name))
        if section:
            out.append((role, name, section))
    return out


def _adapter_configs(section: Mapping) -> list[dict]:
    return [section["adapter_config"],
            *(item["adapter_config"] for item in section.get("alternative_adapters", []))]


def extract_image_assembly(config) -> dict[tuple[str, str], AssembleImageSpec]:
    """Every object-form ``lease.image`` in this configuration, by role and adapter.

    The configuration itself is left exactly as written: an assemble block is
    read where it stands, so a snapshot of the run configuration still says
    what the run asked for rather than what it got.
    """
    specs: dict[tuple[str, str], AssembleImageSpec] = {}
    if config.source_path is None:
        if has_image_assembly(config):
            raise ValueError("an assemble block names files relative to its configuration's "
                             "directory, and this configuration was not read from a file")
        return specs
    root = Path(config.source_path).parent
    for role, _name, section in _sections(config):
        for adapter_config in _adapter_configs(section):
            lease = adapter_config.get("lease")
            if not isinstance(lease, Mapping) or not isinstance(lease.get("image"), Mapping):
                continue
            raw = dict(lease["image"])
            if set(raw) != {"assemble"}:
                raise ValueError("an object-form lease.image holds exactly one key, assemble")
            adapter = adapter_config.get("adapter")
            if not isinstance(adapter, str) or not adapter:
                raise ValueError("an assembled lease image requires its adapter_config to select an adapter")
            if "version" in adapter_config or "dependencies" in adapter_config:
                raise ValueError("an assembled " + role + " adapter_config must not state version or "
                                 "dependencies: resolution fills them in, and two sources of the "
                                 "same versions drift")
            key = (role, adapter)
            if key in specs:
                raise ValueError("library is permitted twice for one role: " + adapter)
            specs[key] = AssembleImageSpec.from_config(raw["assemble"], role=role,
                                                       adapter=adapter, root=root)
    return specs


def has_image_assembly(config) -> bool:
    for _role, _name, section in _sections(config):
        for adapter_config in _adapter_configs(section):
            lease = adapter_config.get("lease")
            if isinstance(lease, Mapping) and isinstance(lease.get("image"), Mapping):
                return True
    return False


def pending_section(section: Mapping) -> dict:
    """A copy of one section whose assemble blocks read as pending values.

    A static check (``launch_readiness``) adds up the leases a configuration
    declares. It cannot resolve, and a lease needs an image string and a
    library needs a version, so the unresolved ones read as
    :data:`PENDING_IMAGE` and :data:`PENDING_VERSION`. Nothing keeps the copy:
    a launch resolves first and works from the resolved configuration.
    """
    from multivac_rsi.config_snapshot import thaw_json
    out = thaw_json(section) if not isinstance(section, dict) else json.loads(json.dumps(section))
    for adapter_config in _adapter_configs(out):
        lease = adapter_config.get("lease")
        if isinstance(lease, Mapping) and isinstance(lease.get("image"), Mapping):
            lease["image"] = PENDING_IMAGE
            adapter_config.setdefault("version", PENDING_VERSION)
            adapter_config.setdefault("dependencies", {})
    return out


# ----------------------------------------------------------------- the daemon
def docker_endpoint(argv: Sequence[str], environ: Mapping[str, str]) -> str:
    """The endpoint an argv prefix talks to, as the Docker CLI would resolve it."""
    argv = list(argv)
    for index, token in enumerate(argv):
        if token in ("-H", "--host") and index + 1 < len(argv):
            return argv[index + 1]
        if token.startswith("--host="):
            return token.split("=", 1)[1]
    return environ.get("DOCKER_HOST") or "unix:///var/run/docker.sock"


def endpoint_is_local(endpoint: str) -> bool:
    """A unix socket is on this machine; every other transport is not."""
    return endpoint.startswith("unix://") or endpoint.startswith("/")


def run_docker_argv(config, environ: Mapping[str, str] | None = None) -> tuple[str, ...]:
    """The Docker argv prefix this run's compute backend drives, from its options."""
    from multivac_rsi.config_snapshot import thaw_json
    environ = os.environ if environ is None else environ
    options = thaw_json(config.backend_options) or {}
    argv = options.get("docker_bin")
    if argv is not None:
        if (isinstance(argv, str) or not isinstance(argv, (list, tuple)) or not argv
                or any(not isinstance(part, str) or not part for part in argv)):
            raise ValueError("compute options docker_bin must be a nonempty argv list")
        return tuple(argv)
    from multivac_rsi.compute.backends.docker import detect_docker_argv
    return tuple(detect_docker_argv())


# ------------------------------------------------------- the pre-launch check
def _local_backends(config, factories: Mapping | None) -> set[str]:
    """Backend names that run containers on a Docker daemon this host drives.

    The builtin ``docker`` backend is one. A run may select its own compute
    factory, and only that factory knows whether it runs images on a daemon
    endpoint, so it says so with ``runs_images_on_docker_endpoint``.
    """
    names = {"docker"}
    selected = dict(factories or {})
    if not selected and config.compute_plugins:
        from multivac_rsi.run_config import _selected_entries
        for entry in _selected_entries("multivac_rsi.backends", config.compute_plugins, config.package):
            selected[entry.name] = entry.load()
    if not factories and config.backend not in selected:
        from multivac_rsi.compute.backends import _REGISTRY, _discovered_entry_points, builtin_backends
        if config.backend not in builtin_backends():
            if config.backend in _REGISTRY:
                selected[config.backend] = _REGISTRY[config.backend]
            else:
                entry = _discovered_entry_points().get(config.backend)
                if entry is not None:
                    selected[config.backend] = entry.load()
    for name, factory in selected.items():
        if getattr(factory, "runs_images_on_docker_endpoint", False) is True:
            names.add(name)
    return names


def unpushed_receipt_entries(receipt: Mapping) -> list[dict]:
    images = receipt.get("images") if isinstance(receipt, Mapping) else None
    return [dict(item) for item in (images or [])
            if isinstance(item, Mapping) and item.get("source") == SOURCE_LOCAL]


def declared_image_endpoints(providers) -> dict[str, list[str]]:
    """``{endpoint: [who runs images there]}`` from every provider's hook.

    A run has one compute backend of its own, which this module can read. A
    plugin may select a device for itself -- an evaluation plugin's
    ``container_compute``, a task setup's own factory -- and only the plugin
    knows it, so it says so with ``declared_image_endpoints()``, the way it
    declares the environment variables it reads. A plugin that declares
    nothing is checked no further, which is a hole stated rather than closed:
    see ``docs/LOCAL_IMAGE_ASSEMBLY.md``.
    """
    from multivac_rsi.launch_readiness import declaration_hook
    out: dict[str, list[str]] = {}
    for label, provider in providers or ():
        hook = declaration_hook(label, provider, "declared_image_endpoints")
        if hook is None:
            continue
        endpoints = hook()
        if isinstance(endpoints, (str, bytes)) or not isinstance(endpoints, (list, tuple, set)):
            raise TypeError(label + ": declared_image_endpoints() must return endpoint strings")
        for endpoint in endpoints:
            if not isinstance(endpoint, str) or not endpoint.strip():
                raise TypeError(label + ": declared_image_endpoints() returned something that is "
                                "not a Docker endpoint")
            out.setdefault(endpoint, [])
            if label not in out[endpoint]:
                out[endpoint].append(label)
    return out


def check_image_endpoints(config, *, factories: Mapping | None = None,
                          environ: Mapping[str, str] | None = None, providers=()) -> dict:
    """Refuse a run whose unpushed images could not be where its work runs.

    Reads the configuration only, so it runs before anything is resolved or
    built, and so a pre-launch check reports it without touching a daemon. The
    daemon's own identity is compared separately, once a receipt exists
    (:func:`verify_unpushed_daemon`), and that too is before any lease.
    """
    from multivac_rsi.config_snapshot import thaw_json
    environ = os.environ if environ is None else environ
    specs = extract_image_assembly(config)
    recorded = unpushed_receipt_entries(thaw_json(config.framework_images) or {})
    if not specs and not recorded:
        return {}
    # An image this run will push is in a registry by the time a lease wants
    # it, so it says nothing about which backend may run the lease. Only the
    # ones that stay on the daemon that built them do.
    staying = {key: spec for key, spec in specs.items() if spec.push is None}
    pushing = sorted("%s/%s" % key for key, spec in specs.items() if spec.push is not None)
    unpushed = sorted({"%s/%s" % key for key in staying}
                      | {"%s/%s" % (item.get("role"), item.get("adapter")) for item in recorded})
    options = thaw_json(config.backend_options) or {}
    argv = options.get("docker_bin") or ()
    if isinstance(argv, str):
        raise LaunchRefusal("compute options docker_bin must be an argv list, not one string")
    endpoint = docker_endpoint(list(argv), environ)
    if not unpushed:
        return {"pushed_images": pushing, "backend": config.backend,
                "build_docker_endpoint": endpoint, "unpushed_images": []}
    allowed = _local_backends(config, factories)
    if config.backend not in allowed:
        raise LaunchRefusal(
            "this run assembles or carries images that were built locally and never pushed ("
            + ", ".join(unpushed) + "), and its compute backend " + repr(config.backend)
            + " does not run containers on a Docker daemon this host drives (it would have to pull "
              "them from a registry). Either give those assemble blocks a push repository, name "
              "already pushed images by digest, or select a backend among "
            + ", ".join(sorted(allowed)))
    identical = [key for key, spec in staying.items() if spec.remote_endpoint_paths_identical]
    if not endpoint_is_local(endpoint) and len(identical) != len(staying):
        raise LaunchRefusal(
            "this run's Docker endpoint " + endpoint + " is not a socket on this machine, and a "
            "bind mount is resolved by the daemon: every host mount this run passes would become "
            "an empty directory there while the lease still reported itself healthy (measured in "
            "docs/evidence/2026-11-19-remote-docker-daemon.json). Build on the daemon this host "
            "drives, or state remote_endpoint_paths_identical in every assemble block if the "
            "paths really are the same on both machines")
    declared = declared_image_endpoints(providers)
    elsewhere = sorted(name for name in declared if name != endpoint)
    if elsewhere:
        raise LaunchRefusal(
            "this run carries images that were built locally and never pushed ("
            + ", ".join(unpushed) + "), and " + "; ".join(
                "%s runs images on %s" % (", ".join(declared[name]), name) for name in elsewhere)
            + ", which is not the daemon they were built on (" + endpoint + "). An unpushed image "
              "exists only on the daemon that built it")
    return {"unpushed_images": unpushed, "pushed_images": pushing, "backend": config.backend,
            "docker_endpoint": endpoint,
            "declared_endpoints": {name: sorted(declared[name]) for name in sorted(declared)},
            "remote_endpoint_paths_identical": bool(identical) and not endpoint_is_local(endpoint)}


def verify_unpushed_daemon(receipt: Mapping, *, docker_command: Sequence[str],
                           run=subprocess.run, environ: Mapping[str, str] | None = None) -> dict:
    """Refuse when an unpushed image is not on the daemon this run will use.

    The endpoint check reads configuration, which cannot tell one daemon from
    another behind the same socket path: a resumed run moved to another machine
    and a reinstalled daemon both keep the endpoint and lose the image. The
    daemon's own id is what distinguishes them, so it is read here and compared
    to what the receipt recorded -- still before the first lease.
    """
    entries = unpushed_receipt_entries(receipt)
    if not entries:
        return {}
    environ = os.environ if environ is None else environ
    actual = _daemon_facts(list(docker_command), run)
    mismatched = sorted("%s/%s" % (item.get("role"), item.get("adapter")) for item in entries
                        if item.get("daemon_id") != actual["id"])
    if mismatched:
        raise ValueError(
            "the images " + ", ".join(mismatched) + " were built on another Docker daemon and "
            "never pushed, so they do not exist on the one this run would use (the receipt names "
            "daemon " + str(entries[0].get("daemon_id")) + " and this endpoint answers "
            + actual["id"] + "). Assemble them again on this daemon, or name pushed images by digest")
    return {"daemon_id": actual["id"], "verified": sorted(
        "%s/%s" % (item.get("role"), item.get("adapter")) for item in entries)}


def _daemon_facts(docker_command: list[str], run) -> dict:
    result = run([*docker_command, "info", "--format", "{{.ID}}|{{.DockerRootDir}}|{{.ServerVersion}}"],
                 text=True, capture_output=True, check=False, timeout=120)
    if result.returncode:
        raise RuntimeError("the Docker daemon could not be reached to identify it: "
                           + (result.stderr + "\n" + result.stdout)[-800:])
    parts = (result.stdout or "").strip().split("|")
    if len(parts) != 3 or not parts[0]:
        raise RuntimeError("the Docker daemon did not report an id")
    return {"id": parts[0], "data_root": parts[1], "server_version": parts[2]}


# ------------------------------------------------------------- the assembling
class LocalImageAssembler(DockerWheelResolver):
    """Resolve against a pinned base, build offline, keep the image local.

    ``DockerImageBuilder.prepare`` pushes and then identifies the image by the
    registry digest it got back. Nothing is pushed here, so the image's own
    config digest is its identity, and the build is a few lines of its own
    rather than a flag on ``prepare``: a tag with no registry in it would not
    pass ``FrameworkImageSpec``, and should not.
    """

    def __init__(self, *args, index: Mapping | None = None, **kwargs):
        """``index`` is decided by :func:`assemble_run_images` from the run's
        ``pypi_source`` -- the site profile, or this machine's own pip. It is
        not a configuration entry of its own: a caller that builds its own
        assembler and passes one is a test seam, and a run cannot reach it."""
        super().__init__(*args, **kwargs)
        self._index = dict(index or {})

    def daemon(self) -> dict:
        return _daemon_facts(list(self._docker_command), self._run)

    def index_record(self) -> dict:
        """Where this assembler was told to resolve from, for the receipt."""
        found = dict(self._index or {})
        return {"mode": found.get("mode", "configured"), "index_url": found.get("index_url"),
                "sources": dict(found.get("sources") or {}),
                "extra_index_urls": list(found.get("extra_index_urls") or ()),
                "trusted_hosts": list(found.get("trusted_hosts") or ()),
                "config_files": list(found.get("config_files") or ()),
                # What each of those files said, so a receipt can be compared
                # with a machine later: a path alone does not say that.
                "config_file_sha256": dict(found.get("config_file_sha256") or {}),
                "env_vars": list(found.get("env_vars") or ()),
                "proxied_egress": self._proxy is not None,
                "no_proxy": list(self._no_proxy)}

    def _proxy_hint(self) -> str:
        """What to say when a resolution failed and the proxy is the likely reason.

        Never a refusal: an index that does need the proxy is perfectly normal.
        It turns a sixty-second timeout against a proxy address into a sentence
        naming the host that was not excluded.
        """
        from urllib.parse import urlsplit
        if self._proxy is None:
            return ""
        hosts = []
        for url in (self._index or {}).get("extra_index_urls", ()):
            hosts.append(urlsplit(url).hostname)
        hosts.append(urlsplit((self._index or {}).get("index_url") or "").hostname)
        skip = tuple(self._no_proxy) + ("localhost", "127.0.0.1")
        missed = []
        for host in [name for name in hosts if name]:
            covered = any(entry == "*" or entry == host
                          or (entry.startswith(".") and host.endswith(entry))
                          or host.endswith("." + entry.lstrip("."))
                          for entry in skip)
            if not covered and host not in missed:
                missed.append(host)
        if not missed:
            return ""
        return (" -- this run resolves through an egress proxy and " + ", ".join(missed)
                + " is not in its no_proxy, so the request went to the proxy. If that index is "
                  "reachable directly, add it to the site profile's no_proxy (or use "
                  "pypi_source: host, which takes this machine's own no_proxy)")

    def probe_versions(self, image: str, python: str, packages: Mapping[str, str]) -> None:
        """Read every version back out of the image and refuse a difference."""
        self._probe(image, python, dict(packages), {})

    def present(self, image: str) -> bool:
        result = self._run([*self._docker_command, "image", "inspect", image, "--format", "{{.Id}}"],
                           text=True, capture_output=True, check=False, timeout=120)
        return result.returncode == 0

    def image_id(self, reference: str) -> str:
        found = self._command((*self._docker_command, "image", "inspect", reference,
                               "--format", "{{.Id}}"))
        if not LOCAL_IMAGE_ID.fullmatch(found):
            raise RuntimeError("the built image has no config digest to identify it by")
        return found

    def cached(self, key: str) -> str | None:
        """The image already on this daemon for one assembly key, if any."""
        found = self._command((*self._docker_command, "image", "ls", "--filter",
                               "label=" + LABEL_KEY + "=" + key, "--format", "{{.ID}}", "--no-trunc"))
        ids = sorted({line.strip() for line in found.splitlines() if line.strip()})
        if not ids:
            return None
        if len(ids) > 1:
            raise RuntimeError("two images on this daemon carry one assembly key: " + ", ".join(ids))
        if not LOCAL_IMAGE_ID.fullmatch(ids[0]):
            raise RuntimeError("a labelled image has no config digest to identify it by")
        return ids[0]

    def base_versions(self, base: str, python: str, names: Sequence[str]) -> dict[str, str | None]:
        """What the base image already has installed, for the kept packages."""
        if not names:
            return {}
        program = ("import json\n"
                   "import importlib.metadata as m\n"
                   "out = {}\n"
                   "for name in " + repr(list(names)) + ":\n"
                   "    try:\n"
                   "        out[name] = m.version(name)\n"
                   "    except Exception:\n"
                   "        out[name] = None\n"
                   "print(json.dumps(out))\n")
        return json.loads(self._command((*self._docker_command, "run", "--rm", "--network=none",
                                         "--entrypoint", python, base, "-c", program)))

    def resolve_requested(self, spec: AssembleImageSpec, output: Path) -> dict:
        """Turn one request into a hash-complete lock and a wheelhouse.

        This is the networked step and the only one. ``latest`` is asked of the
        site's index here and nowhere else; after this the run holds versions.
        """
        index = self._index_environment()
        if output.exists() and any(output.iterdir()):
            raise ValueError("assembly output directory is not empty: " + str(output))
        output.mkdir(parents=True, exist_ok=True)
        (output / "wheels").mkdir()
        kept = spec.kept_names()
        present = self.base_versions(spec.base_image, spec.python, kept)
        absent = sorted(name for name in kept if not present.get(name))
        if absent:
            raise ValueError("keep was asked for packages the base image does not install: "
                             + ", ".join(absent) + " -- ask for a version or latest instead")
        lines = ["# versions the base image already installs, held by keep"]
        lines += ["%s==%s" % (name, present[name]) for name in kept]
        if spec.constraints is not None:
            lines.append("# the configuration's own constraints")
            lines += [line.strip() for line in spec.constraints.read_text(encoding="utf-8").splitlines()
                      if line.strip()]
        (output / "constraints.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        requested = [*spec.latest_names(),
                     *("%s==%s" % item for item in spec.pinned().items())]
        if not requested:
            raise ValueError("an assemble block that keeps every package has nothing to install")
        user = ("--user", "%d:%d" % (os.getuid(), os.getgid())) if hasattr(os, "getuid") else ()
        prefix = (*self._docker_command, "run", "--rm", *user, *self._egress(), *index,
                  "-e", "PIP_DEFAULT_TIMEOUT=60", "-e", "PIP_DISABLE_PIP_VERSION_CHECK=1",
                  "-e", "HOME=/w", "-v", str(output) + ":/w",
                  "--entrypoint", spec.python, spec.base_image)
        try:
            self._command((*prefix, "-m", "pip", "install", "--dry-run", "--no-input",
                           "-c", "/w/constraints.txt", "--report", "/w/report.json", *requested))
        except RuntimeError as error:
            raise RuntimeError(str(error) + self._proxy_hint()) from None
        pins = pins_from_pip_report(output / "report.json", output / "pins.txt")
        self._command((*prefix, "-m", "pip", "wheel", "--no-deps", "--wheel-dir", "/w/wheels",
                       "-r", "/w/pins.txt"))
        locked = lock_wheelhouse(output / "wheels", output / "requirements.lock")
        if locked != pins:
            raise RuntimeError("resolved wheelhouse differs from the pip dry-run install set")
        resolved = {name: pins[name] if name in pins else present[name]
                    for name in sorted(spec.requested)}
        missing = sorted(name for name, version in resolved.items() if not version)
        if missing:
            raise RuntimeError("the resolution did not produce a version for " + ", ".join(missing))
        report = {"base_image": spec.base_image, "python": spec.python,
                  "requested_packages": dict(sorted(spec.requested.items())),
                  "resolved_packages": resolved, "install_set": pins,
                  "kept_from_base": {name: present[name] for name in kept},
                  "proxied_egress": self._proxy is not None,
                  "constraints_sha256": sha256_file(output / "constraints.txt"),
                  "pypi_source": self.index_record(),
                  "lock_sha256": sha256_file(output / "requirements.lock")}
        (output / "resolution.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                                                encoding="utf-8")
        return report

    def _index_environment(self) -> tuple[str, ...]:
        """Where pip resolves from. A site fact, like the proxy beside it."""
        index = (self._index or {}).get("index_url")
        if not index:
            raise ValueError("this assembler was given no package index to resolve from; an "
                             "assemble block's pypi_source is what decides one")
        # The base image may ship its own /etc/pip.conf with an extra index of
        # its own, and pip would merge it in -- so the resolution would partly
        # come from an index no pypi_source ever named. pypi_source is the one
        # answer to "where is latest asked", so every other source is switched
        # off rather than merged with.
        out = ["-e", "PIP_CONFIG_FILE=" + os.devnull, "-e", "PIP_INDEX_URL=" + index]
        extra = (self._index or {}).get("extra_index_urls") or ()
        if extra:
            out += ["-e", "PIP_EXTRA_INDEX_URL=" + " ".join(extra)]
        trusted = (self._index or {}).get("trusted_hosts") or ()
        if trusted:
            out += ["-e", "PIP_TRUSTED_HOST=" + " ".join(trusted)]
        return tuple(out)

    def free_bytes(self, data_root: str) -> int | None:
        """Free bytes on the daemon's data directory, or None if unreadable.

        ``statvfs`` is the cheap answer and ``docker system df`` is not: with
        164 images on the measured host it took over two minutes, which has no
        place on a launch path. The directory belongs to the daemon's machine,
        so a non-local endpoint has nothing here to read and the gate says so
        rather than guessing.
        """
        try:
            stats = os.statvfs(data_root)
        except OSError:
            return None
        return stats.f_bavail * stats.f_frsize

    def check_disk(self, spec: AssembleImageSpec, wheelhouse: Path, data_root: str) -> dict:
        wheels = sum(item.stat().st_size for item in wheelhouse.iterdir() if item.is_file())
        required = int(wheels * spec.expansion_factor) + spec.min_free_gb * (1024 ** 3)
        free = self.free_bytes(data_root)
        if free is None:
            return {"checked": False, "reason": "the daemon's data directory is not readable here",
                    "required_bytes": required}
        if free < required:
            raise ValueError(
                "the Docker data directory %s has %.1f GiB free and this build needs about %.1f GiB "
                "(%.1f GiB of wheels at %.1fx expansion, keeping %d GiB free). Refused before "
                "building: free space or move the daemon, nothing is deleted here"
                % (data_root, free / 1024 ** 3, required / 1024 ** 3, wheels / 1024 ** 3,
                   spec.expansion_factor, spec.min_free_gb))
        # How close this build came to the gate, so a receipt says whether the
        # check was ever near its limit rather than only that it passed. A
        # build that passed with room to spare is not evidence that a tight
        # disk would have been refused.
        return {"checked": True, "free_bytes": free, "required_bytes": required,
                "wheelhouse_bytes": wheels, "data_root": data_root,
                "headroom": round(free / required, 2) if required else None}

    def build(self, spec: AssembleImageSpec, output: Path, key: str, lock_sha256: str,
              run_id: str) -> str:
        """Build offline from the resolved wheelhouse and return the image id."""
        import tempfile
        # Every label value is interpolated into a generated Dockerfile, so it
        # is held to plain characters rather than quoted and hoped for.
        run_id = re.sub(r"[^A-Za-z0-9._-]", "-", str(run_id))[:64] or "unknown"
        with tempfile.TemporaryDirectory(prefix="multivac-rsi-assemble-") as temporary:
            context = Path(temporary)
            shutil.copy2(output / "requirements.lock", context / "requirements.lock")
            shutil.copytree(output / "wheels", context / "wheels")
            uninstall = (f"RUN {spec.python} -m pip uninstall -y {' '.join(spec.remove_packages)}\n"
                         if spec.remove_packages else "")
            dockerfile = (
                f"FROM {spec.base_image}\n"
                f"LABEL {LABEL_KEY}={key}\n"
                f"LABEL {LABEL_LOCK}={lock_sha256}\n"
                f'LABEL {LABEL_BASE}="{spec.base_image}"\n'
                f'LABEL {LABEL_RUN}="{run_id}"\n'
                "COPY wheels /opt/multivac-rsi/wheels\n"
                "COPY requirements.lock /opt/multivac-rsi/requirements.lock\n"
                + uninstall
                + f"RUN {spec.python} -m pip install --no-index --find-links=/opt/multivac-rsi/wheels "
                  "--require-hashes -r /opt/multivac-rsi/requirements.lock\n"
            )
            (context / "Dockerfile").write_text(dockerfile, encoding="utf-8")
            self._command((*self._docker_command, "build", "--network=none", "--pull=false",
                           "-t", spec.tag(key), str(context)))
        return self.image_id(spec.tag(key))

    def tag_exists(self, reference: str) -> bool:
        """Whether the registry already holds this tag. A registry read, no pull."""
        result = self._run([*self._docker_command, "manifest", "inspect", reference],
                           text=True, capture_output=True, check=False, timeout=300)
        return result.returncode == 0

    def remote_digest(self, reference: str) -> str:
        """The digest the registry holds for a reference, read back after a pull."""
        repository = reference.rsplit(":", 1)[0]
        digests = json.loads(self._command((*self._docker_command, "image", "inspect", reference,
                                            "--format", "{{json .RepoDigests}}")))
        matches = [value for value in digests
                   if isinstance(value, str) and value.startswith(repository + "@")]
        if len(matches) != 1 or not DIGEST_IMAGE.fullmatch(matches[0]):
            raise RuntimeError("the image has no single immutable registry digest under "
                               + repository + "; refusing to name it by tag")
        return matches[0]

    def assembly_key_of(self, reference: str) -> str:
        """The assembly key an image was labelled with, or an empty string."""
        found = self._command((*self._docker_command, "image", "inspect", reference, "--format",
                               "{{index .Config.Labels \"" + LABEL_KEY + "\"}}")).strip()
        return "" if found in ("", "<no value>") else found

    def push(self, spec: AssembleImageSpec, image: str, key: str,
             packages: Mapping[str, str] | None = None) -> dict:
        """Push one built image and read the digest the registry gave it back.

        The digest is what a lease names: a tag is a pointer somebody can move,
        and a run that recorded a tag could not be replayed from its record.
        The pushed digest is probed again before it is accepted, because what
        was verified so far is the local image and what a worker will pull is
        whatever the registry now holds under that digest.
        """
        # One day for the whole push: the tag that is checked, pushed and
        # recorded has to be the same string, even across midnight UTC.
        tag = spec.push.tag(spec, key, utc_day())
        reference = spec.push.repository + ":" + tag
        if self.tag_exists(reference):
            # The same assembly key on the same day: a layered run, or several
            # child runs started within a minute of each other, reach this with
            # a lock identical to the one already in the registry. Refusing
            # meant everything after the first could not start, and this
            # platform is judged on whether a run can finish. So the tag is
            # accepted when it is demonstrably the same content -- pulled, its
            # assembly key read off the image, and probed like a fresh push --
            # and refused when it is not. Nothing here ever moves a tag.
            self._command((*self._docker_command, "pull", reference), timeout_s=3600)
            found = self.remote_digest(reference)
            carried = self.assembly_key_of(reference)
            if carried != key:
                raise ValueError(
                    "the registry already holds " + reference + " and it is not this build: it "
                    "carries assembly key " + (carried or "none") + ", not " + key + ". Nothing "
                    "here moves a tag that exists -- name that digest in the configuration (a "
                    "prebuilt image), or let tomorrow's date give this build a tag of its own")
            if packages:
                self.probe_versions(found, spec.python, packages)
            return {"repository": spec.push.repository, "tag": tag, "reference": reference,
                    "digest": found, "reused_existing_tag": True}
        self._command((*self._docker_command, "tag", image, reference))
        self._command((*self._docker_command, "push", reference), timeout_s=3600)
        digests = json.loads(self._command((*self._docker_command, "image", "inspect", reference,
                                            "--format", "{{json .RepoDigests}}")))
        matches = [value for value in digests
                   if isinstance(value, str) and value.startswith(spec.push.repository + "@")]
        if len(matches) != 1 or not DIGEST_IMAGE.fullmatch(matches[0]):
            raise RuntimeError("the pushed image has no single immutable registry digest under "
                               + spec.push.repository + "; refusing to name it by tag")
        return {"repository": spec.push.repository, "tag": tag, "reference": reference,
                "digest": matches[0], "reused_existing_tag": False}

    def smoke(self, image: str, smoke: SmokeSpec, staging: Path) -> None:
        """Run the configured functional check in the built image."""
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
        for name, source in smoke.files.items():
            shutil.copy2(source, staging / name)
            (staging / name).chmod(0o644)
        staging.chmod(0o755)
        gpus = ("--gpus", str(smoke.gpu)) if smoke.gpu > 0 else ()
        mounts = ["-v", str(staging) + ":" + SMOKE_MOUNT + ":ro"]
        for source, target in smoke.mounts:
            if not Path(source).exists():
                # The measured failure this whole path is scoped around: a bind
                # whose source is not there becomes an empty directory, and the
                # smoke would pass or fail for the wrong reason.
                raise ValueError("the smoke mount source " + source + " is not there, and a bind "
                                 "mount that is not there becomes an empty directory instead of "
                                 "an error")
            mounts += ["-v", source + ":" + target + ":ro"]
        environment = []
        for name, value in sorted(smoke.env.items()):
            environment += ["-e", name + "=" + value]
        self._command((*self._docker_command, "run", "--rm", "--network=" + smoke.network,
                       *gpus, *mounts, *environment, "--entrypoint", smoke.command[0], image,
                       *smoke.command[1:]), timeout_s=smoke.timeout_s)


# ----------------------------------------------------------------- the launch
def assembly_root(config) -> Path:
    """Where this run keeps what it resolved; a chain generation shares the chain's.

    A self-iteration chain runs its generations in ``<root>/generations/genN``,
    and every generation must run the version the chain resolved once, so a
    generation reads and writes the chain root's directory. A child run is
    given its parent's receipt instead (``framework_images``), which is the
    same rule stated in configuration.
    """
    from multivac_rsi.self_iteration import GENERATIONS_DIR
    run_dir = Path(config.run_dir)
    if run_dir.parent.name == GENERATIONS_DIR:
        run_dir = run_dir.parent.parent
    return run_dir / ASSEMBLY_DIR


def parse_pip_configuration(listed: str, debugged: str, environ: Mapping[str, str]) -> dict:
    """What pip said it resolves from, and which of its files said so.

    Separated from running pip so it can be read and tested as what it is: the
    merged answer comes from ``pip config list``, the provenance from
    ``pip config debug``, and the proxy exclusions from the environment of the
    machine whose pip this is.
    """
    import shlex

    values = {}
    for line in listed.splitlines():
        if "=" not in line:
            continue
        name, _, raw = line.partition("=")
        raw = raw.strip()
        try:
            values[name.strip()] = shlex.split(raw)[0] if raw else ""
        except ValueError:
            values[name.strip()] = raw.strip("'\"")
    # pip's own precedence: an environment variable beats a configuration file,
    # and ``pip config list`` reports both (``:env:.index-url`` next to
    # ``global.index-url``). Reading only the file would record an index pip
    # would not have used -- measured on this host with PIP_INDEX_URL set.
    def merged(option):
        for key in (":env:." + option, "global." + option):
            if values.get(key):
                return values[key], ("environment" if key.startswith(":env:") else "file")
        return "", None

    index, index_from = merged("index-url")
    extra, extra_from = merged("extra-index-url")
    trusted, trusted_from = merged("trusted-host")
    if not index:
        raise ValueError("pypi_source is host, and this machine's pip configuration names no "
                         "index-url. Either configure one for this machine's pip, or name the "
                         "index in the assemble block as pypi_source: "
                         '{"index_url": "{site:pypi_index_url}"}')
    files, variables, current, section = [], [], None, None
    for line in debugged.splitlines():
        if re.match(r"\S", line):
            section = line.strip().rstrip(":")
            current = None
            continue
        match = re.match(r"\s+(\S+), exists: (True|False)\s*$", line)
        if match:
            current = match.group(1) if match.group(2) == "True" else None
            continue
        if section == "env_var":
            name = re.match(r"\s+([A-Z_][A-Z0-9_]*)\s*[=:]", line)
            if name and name.group(1) not in variables:
                variables.append(name.group(1))
            continue
        if current and re.match(r"\s+global\.(index-url|extra-index-url|trusted-host):", line):
            if current not in files:
                files.append(current)
    if not files and not variables:
        # The receipt's promise is which file on which machine answered. An
        # index with no recorded provenance would be exactly the implicit
        # "whatever this shell happens to export" that this mode exists to
        # replace, so it is refused rather than recorded as coming from nowhere.
        raise ValueError("pypi_source is host, and this machine's pip names an index that comes "
                         "from neither a configuration file nor a PIP_* environment variable, so "
                         "the receipt could not say where latest was asked. Put the index in a "
                         "pip configuration file, or name it in the assemble block")
    skip = environ.get("no_proxy") or environ.get("NO_PROXY") or ""
    return {"mode": "host", "index_url": index,
            # One entry per option, because an environment variable can win for
            # one of them and a file for another: PIP_EXTRA_INDEX_URL set while
            # the index itself comes from /etc/pip.conf is an ordinary thing to
            # find on a machine, and a single "index_from" said nothing about it.
            "sources": {"index_url": index_from, "extra_index_urls": extra_from,
                        "trusted_hosts": trusted_from},
            "extra_index_urls": tuple(extra.split()),
            "trusted_hosts": tuple(trusted.split()),
            # The machine says what bypasses its proxy, and in this mode the
            # index comes from the same machine. An internal mirror reached
            # through an egress proxy times out (measured, 2026-11-19), and
            # guessing from trusted-host would be wrong for an index that does
            # need the proxy -- so this is read rather than inferred.
            "no_proxy": tuple(part.strip() for part in skip.split(",") if part.strip()),
            # Names only. A PIP_* value can be the index itself, which is
            # recorded above as index_url, and no other value of theirs belongs
            # in a receipt.
            "env_vars": tuple(variables),
            "config_files": tuple(files)}


def host_pypi(environ: Mapping[str, str] | None = None) -> dict:
    """Ask this machine's own pip what index it uses (``pypi_source: host``).

    Asked of pip rather than read out of a configuration file by hand: pip
    merges several files and the environment, and the question is what it would
    actually use. Nothing falls back to this -- a run reaches it only by saying
    ``pypi_source: host``, and the receipt records the answer and the files it
    came from, which is the whole difference from an implicit fall back.
    """
    environ = os.environ if environ is None else environ

    def pip(*arguments):
        # Asked in the same environment the answer is recorded for: pip's
        # precedence puts PIP_* above every configuration file, so running it
        # with a different environment would report an index it would not use.
        result = subprocess.run([sys.executable, "-m", "pip", *arguments],
                                capture_output=True, text=True, timeout=120,
                                env=dict(environ))
        if result.returncode:
            raise ValueError("pypi_source is host, and this machine's pip could not be asked what "
                             "index it uses: " + (result.stderr or result.stdout)[-400:])
        return result.stdout

    found = parse_pip_configuration(pip("config", "list"), pip("config", "debug"), environ)
    # The paths come from pip; the contents are read here, because
    # parse_pip_configuration is pure and a receipt that names a file without
    # saying what it held cannot be compared with the machine afterwards.
    import hashlib

    digests = {}
    for name in found["config_files"]:
        try:
            digests[name] = hashlib.sha256(Path(name).read_bytes()).hexdigest()
        except OSError:
            digests[name] = None
    return {**found, "config_file_sha256": digests}


def _load_site(site, config, environ=None):
    """The site profile, for the egress proxy and its exclusions, or nothing.

    The index no longer comes from here -- a configured one is in the
    configuration and ``host`` asks the machine -- so a machine with no profile
    can assemble. What a profile still answers is whether there is an egress
    proxy and what bypasses it.

    ``find_profiles`` reads ``MULTIVAC_RSI_SITE_PROFILE`` first, which is how a run
    launched against a profile other than this machine's default gets that
    profile here too; ``scripts/launch_example.py`` sets it from its own
    ``--site``. Without it a controller re-discovered the machine's default and
    could resolve through the proxy of a different deployment than the one it
    was launched against.

    A profile that is there but will not load is refused, not skipped. Skipping
    it meant the proxy quietly became "none" and the resolution went direct:
    a fall back nobody asked for, in the one place this design has none.
    """
    if site is not None:
        return site
    from multivac_rsi.site_profile import find_profiles, load_site
    environ = os.environ if environ is None else environ
    candidates, _state, _searched = find_profiles(Path(__file__).resolve().parents[2],
                                                  environ=environ)
    for candidate in candidates:
        try:
            return load_site(candidate)
        except (OSError, ValueError) as reason:
            raise ValueError("this run's site profile %s could not be read, and assembling will "
                             "not resolve without knowing whether this deployment has an egress "
                             "proxy: %s" % (candidate, reason)) from None
    return {}


def _pypi_source(specs: Mapping) -> PypiSource | None:
    """The one source this run resolves from.

    One run builds one assembler, and two assemble blocks that disagreed about
    where "latest" comes from would be two answers to the same question, so a
    run that mixes them is refused rather than resolved twice.
    """
    found = {spec.pypi_source for spec in specs.values()}
    if len(found) > 1:
        raise ValueError("this run's assemble blocks disagree about where latest is asked ("
                         + ", ".join(sorted(source.mode + ":" + (source.index_url or "this machine")
                                            for source in found))
                         + "); one run resolves from one source")
    return next(iter(found)) if found else None


def _rewrite(section: dict, role: str, receipts: Mapping[tuple[str, str], Mapping]) -> dict:
    for adapter_config in _adapter_configs(section):
        key = (role, adapter_config.get("adapter"))
        item = receipts.get(key)
        if item is None:
            continue
        packages = dict(item["packages"])
        version_package = item["version_package"]
        adapter_config["lease"] = {**adapter_config["lease"], "image": item["image"]}
        adapter_config["version"] = packages[version_package]
        adapter_config["dependencies"] = {name: value for name, value in sorted(packages.items())
                                          if name != version_package}
        adapter_config["python"] = item["python"]
    return section


def assemble_run_images(config, *, site=None, assembler=None, environ=None, factories=None):
    """Resolve, build and receipt every assembled image, before any lease.

    Returns ``(configuration, assembly)``: a configuration in which every
    assembled ``lease.image`` is one concrete image and every library carries
    the versions that were resolved, and the record of how it got there. A
    configuration with no assemble block comes back untouched.
    """
    from dataclasses import replace
    from multivac_rsi.config_snapshot import thaw_json
    environ = os.environ if environ is None else environ
    specs = extract_image_assembly(config)
    if not specs:
        return config, {}
    check_image_endpoints(config, factories=factories, environ=environ)
    root = assembly_root(config)
    recorded = _recorded_receipts(root, specs)
    docker_command = run_docker_argv(config, environ)
    if assembler is None:
        source = _pypi_source(specs)
        loaded = _load_site(site, config, environ)
        index = source.options(environ)
        # In host mode the index and the proxy exclusions are one answer from
        # one machine; a configured index pairs with the profile's no_proxy.
        skip = (tuple(index.get("no_proxy") or ()) if source.mode == "host"
                else tuple(loaded.get("no_proxy") or ()))
        assembler = LocalImageAssembler(docker_command=docker_command,
                                        proxy=loaded.get("egress_proxy"),
                                        no_proxy=skip, index=index)
    daemon = assembler.daemon()
    endpoint = docker_endpoint(list(docker_command), environ)
    root.mkdir(parents=True, exist_ok=True)
    prior = thaw_json(config.framework_images) or {}
    receipts: dict[tuple[str, str], dict] = {}
    for key in sorted(specs):
        receipts[key] = _one_image(specs[key], assembler=assembler, daemon=daemon, root=root,
                                   recorded=recorded.get(key), run_id=Path(config.run_dir).name,
                                   endpoint=endpoint)
        # Written as each one finishes: a run of two libraries that failed on
        # the second would otherwise resolve the first all over again, and its
        # output directory is not empty any more.
        _write_receipt(root, receipts, prior)
    receipt = _receipt(receipts, prior)
    sections = {}
    for role, name, section in _sections(config):
        sections[name] = _rewrite(section, role, receipts)
    resolved = replace(config, framework_images=receipt, **sections)
    return resolved, {"receipt": receipt, "daemon": daemon,
                      "root": str(root), "images": {"%s/%s" % key: receipts[key]["image"]
                                                    for key in sorted(receipts)}}


def _receipt(receipts: Mapping, prior: Mapping) -> dict:
    """What this run probed, plus the entries a receipt it was given already held."""
    out = {"schema_version": 1, "images": [receipts[key] for key in sorted(receipts)]}
    for item in prior.get("images", []):
        if (item.get("role"), item.get("adapter")) not in receipts:
            out["images"].append(dict(item))
    return out


def _write_receipt(root: Path, receipts: Mapping, prior: Mapping) -> None:
    """Whole or not at all: a receipt torn by a kill or a full disk made every later launch of the run fail."""
    from multivac_rsi.loop_patch import atomic_write
    atomic_write(root / "receipt.json", json.dumps(_receipt(receipts, prior), indent=2, sort_keys=True) + "\n")


def _recorded_receipts(root: Path, specs: Mapping) -> dict[tuple[str, str], dict]:
    """What a previous launch in this directory resolved, if the request is the same."""
    path = root / "receipt.json"
    if not path.is_file():
        return {}
    body = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for item in body.get("images", []) if isinstance(body, Mapping) else []:
        key = (item.get("role"), item.get("adapter"))
        if key not in specs:
            continue
        if item.get("assembly_request_sha256") != specs[key].request_sha256():
            raise ValueError(
                "this run directory already resolved %s/%s from a different assemble block, and a "
                "resumed run or a later generation must run the version the run resolved. Start a "
                "new run to resolve again" % key)
        out[key] = dict(item)
    return out


def _resolution_dir(root: Path, spec: AssembleImageSpec) -> Path:
    """A directory no earlier attempt wrote into.

    A resolution that failed halfway leaves its wheels and its constraints
    behind. Nothing here removes them -- they are evidence, and removal is a
    human decision on this path (``cache_inventory``) -- so the next attempt
    resolves beside them instead of over them.
    """
    base = "%s.%s" % (spec.role, spec.adapter)
    for attempt in range(1, 21):
        candidate = root / (base if attempt == 1 else "%s.%d" % (base, attempt))
        if not candidate.exists() or not any(candidate.iterdir()):
            return candidate
    raise ValueError("twenty resolutions of %s have been attempted in %s and every one left "
                     "something behind; look at them before launching again" % (base, root))


def _one_image(spec: AssembleImageSpec, *, assembler, daemon, root: Path, recorded, run_id: str,
               endpoint: str) -> dict:
    if recorded is not None:
        # The request has not changed, so the version this run uses is the one
        # already resolved. The image is still probed, because a receipt says
        # what was built and not what the daemon holds now.
        if recorded.get("source") == SOURCE_ASSEMBLED_PUSHED:
            # A pushed image is in the registry under a digest; what this run
            # has to be sure of is that the digest still answers with the
            # versions the receipt recorded, which is a probe and not a build.
            assembler.probe_versions(recorded["image"], spec.python, recorded["packages"])
            item = dict(recorded)
            item.update({"build": "recorded", "smoke": "recorded"})
            return item
        image = recorded["image"]
        if not assembler.present(image):
            cached = assembler.cached(recorded["assembly_key"])
            if cached is None:
                raise ValueError(
                    "the image %s/%s this run already resolved is not on this daemon any more, and "
                    "nothing is rebuilt under a recorded receipt. Start a new run" % (spec.role, spec.adapter))
            image = cached
        assembler.probe_versions(image, spec.python, recorded["packages"])
        item = dict(recorded)
        item.update({"image": image, "daemon_id": daemon["id"], "docker_endpoint": endpoint,
                     "build": "recorded", "smoke": "recorded"})
        return item
    if not assembler.present(spec.base_image):
        raise ValueError(
            "the base image %s is not on this Docker daemon, and assembly never pulls one: every "
            "image byte on a machine should arrive from a command a human ran. Pull it first, then "
            "launch" % spec.base_image)
    output = _resolution_dir(root, spec)
    report = assembler.resolve_requested(spec, output)
    lock_sha256 = report["lock_sha256"]
    key = spec.key(lock_sha256)
    packages = dict(report["resolved_packages"])
    cached = assembler.cached(key)
    disk = {"checked": False, "reason": "an image for this lock was already on the daemon"}
    if cached is None:
        disk = assembler.check_disk(spec, output / "wheels", daemon["data_root"])
        image = assembler.build(spec, output, key, lock_sha256, run_id)
        build = "built"
    else:
        image, build = cached, "cache_hit"
    assembler.probe_versions(image, spec.python, packages)
    smoked = "none"
    if spec.smoke is not None:
        if build == "cache_hit" and spec.smoke.on_cache_hit == "once":
            smoked = "skipped_on_cache_hit"
        else:
            assembler.smoke(image, spec.smoke, output / "smoke")
            smoked = "ran"
    # Pushed last, after the image has been probed and smoked: what reaches the
    # registry is the image this run accepted, not a candidate for it.
    pushed = None
    lease_image, source = image, SOURCE_LOCAL
    if spec.push is not None:
        pushed = assembler.push(spec, image, key, packages)
        assembler.probe_versions(pushed["digest"], spec.python, packages)
        pushed["readback_probe"] = "ok"
        lease_image, source = pushed["digest"], SOURCE_ASSEMBLED_PUSHED
    return {"role": spec.role, "adapter": spec.adapter, "image": lease_image, "source": source,
            "local_image_id": image, "pushed": pushed,
            "base_image": spec.base_image, "python": spec.python,
            "version_package": spec.version_package, "packages": packages,
            "requested_packages": dict(sorted(spec.requested.items())),
            "removed_packages": list(spec.remove_packages),
            "smoke_command": list(spec.smoke.command) if spec.smoke else [],
            "version_commands": {},
            "requirements_sha256": lock_sha256, "lock_sha256": lock_sha256,
            # The whole resolution, not only the versions that were asked for:
            # what "latest" became is the install set, and a receipt that named
            # only the requested packages would leave the eight other pins it
            # chose readable solely in the run directory's lock file.
            "install_set": dict(report["install_set"]),
            "kept_from_base": dict(report["kept_from_base"]),
            "constraints_sha256": report["constraints_sha256"],
            "proxied_egress": report["proxied_egress"],
            "pypi_source": report["pypi_source"],
            "assembly_key": key, "assembly_request_sha256": spec.request_sha256(),
            "daemon_id": daemon["id"], "docker_endpoint": endpoint,
            "build": build, "smoke": smoked, "disk": disk,
            "resolution_dir": output.name,
            "assembly_outcome": "assembled"}


# ------------------------------------------------------------- the inventory
def cache_inventory(docker_command: Sequence[str], *, runs_root: Path | None = None,
                    run=subprocess.run) -> dict:
    """Every assembled image on one daemon, and what still refers to it.

    Lists; never removes. What is safe to remove is a judgement about runs a
    human may still want to replay, so the last column is whether any run
    directory still names the image, and the decision stays with the person
    reading it.
    """
    docker_command = list(docker_command)
    listed = run([*docker_command, "image", "ls", "--filter", "label=" + LABEL_KEY,
                  "--format", "{{json .}}", "--no-trunc"],
                 text=True, capture_output=True, check=False, timeout=300)
    if listed.returncode:
        raise RuntimeError("the Docker daemon could not list images: "
                           + (listed.stderr + "\n" + listed.stdout)[-800:])
    rows = [json.loads(line) for line in (listed.stdout or "").splitlines() if line.strip()]
    used = _images_in_containers(docker_command, run)
    referenced = _images_in_runs(runs_root) if runs_root is not None else None
    images = []
    for row in rows:
        identifier = row.get("ID") or ""
        labels = _labels(docker_command, identifier, run) if identifier else {}
        images.append({
            "tag": row.get("Repository", "") + ":" + row.get("Tag", ""),
            "image": identifier, "size": row.get("Size"), "created": row.get("CreatedAt"),
            "assembly_key": labels.get(LABEL_KEY), "lock_sha256": labels.get(LABEL_LOCK),
            "base_image": labels.get(LABEL_BASE), "built_by_run": labels.get(LABEL_RUN),
            "used_by_container": identifier in used,
            "named_by_a_run": None if referenced is None else identifier in referenced,
            "pushed_as": None if referenced is None else referenced.get(identifier),
        })
    facts = _daemon_facts(docker_command, run)
    free = None
    try:
        stats = os.statvfs(facts["data_root"])
        free = stats.f_bavail * stats.f_frsize
    except OSError:
        free = None
    return {"daemon_id": facts["id"], "data_root": facts["data_root"], "free_bytes": free,
            "images": sorted(images, key=lambda item: item["image"]),
            "removal_is_a_human_decision": True}


def _labels(docker_command: list[str], image: str, run) -> dict:
    result = run([*docker_command, "image", "inspect", image, "--format", "{{json .Config.Labels}}"],
                 text=True, capture_output=True, check=False, timeout=120)
    if result.returncode:
        return {}
    body = json.loads((result.stdout or "null").strip() or "null")
    return body if isinstance(body, dict) else {}


def _images_in_containers(docker_command: list[str], run) -> set[str]:
    result = run([*docker_command, "ps", "-a", "--format", "{{.Image}}"],
                 text=True, capture_output=True, check=False, timeout=120)
    if result.returncode:
        return set()
    return {line.strip() for line in (result.stdout or "").splitlines() if line.strip()}


def _images_in_runs(runs_root: Path) -> dict[str, str | None]:
    """``{local image id: the digest it was pushed as, or None}`` over run receipts.

    A pushed image's local copy is the one case where a human can see that
    removing it loses nothing: the bytes are in the registry under a digest a
    run can still be replayed from.
    """
    found: dict[str, str | None] = {}
    for path in sorted(Path(runs_root).glob("*/" + ASSEMBLY_DIR + "/receipt.json")):
        try:
            body = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for item in body.get("images", []) if isinstance(body, Mapping) else []:
            if not isinstance(item, Mapping):
                continue
            pushed = item.get("pushed") if isinstance(item.get("pushed"), Mapping) else None
            local = item.get("local_image_id") if isinstance(item.get("local_image_id"), str) else None
            if local is None and isinstance(item.get("image"), str):
                local = item["image"]
            if local is None:
                continue
            digest = pushed.get("digest") if pushed else None
            if found.get(local) is None:
                found[local] = digest
    return found


__all__ = ["ASSEMBLY_DIR", "AssembleImageSpec", "KEEP", "LABEL_KEY", "LATEST",
           "LocalImageAssembler", "PENDING_IMAGE", "PENDING_VERSION", "PYPI_SOURCES", "PushSpec",
           "REPOSITORY", "PypiSource", "host_pypi", "parse_pip_configuration",
           "SMOKE_MOUNT", "SOURCE_ASSEMBLED_PUSHED", "SOURCE_LOCAL", "SmokeSpec",
           "assemble_run_images", "assembly_root",
           "cache_inventory", "check_image_endpoints", "docker_endpoint", "endpoint_is_local",
           "extract_image_assembly", "has_image_assembly", "pending_section", "run_docker_argv",
           "unpushed_receipt_entries", "verify_unpushed_daemon"]
