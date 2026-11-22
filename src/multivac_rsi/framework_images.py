"""Host-side preparation of immutable framework runtime images.

The framework name is data: the kernel neither installs a named library nor
chooses a training, inference, or evaluation framework for a task.
"""

from __future__ import annotations

import hashlib
from email.parser import Parser
import json
import os
import re
import shutil
import subprocess
import tempfile
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Sequence


_DIGEST_IMAGE = re.compile(r"^[^\s@]+@sha256:[0-9a-f]{64}$")
_PACKAGE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_TAG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]*$")
_LOCK_LINE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*==[A-Za-z0-9][A-Za-z0-9_.+!-]*(?:[ \t]+--hash=sha256:[0-9a-f]{64})+$")
#: An image that was built here and never pushed has no registry digest to be
#: named by; its own config digest is what identifies it (``multivac_rsi.image_assembly``).
_LOCAL_IMAGE = re.compile(r"^sha256:[0-9a-f]{64}$")
#: ``source`` in a receipt entry, by how the image was obtained. A receipt
#: written before this field existed has none and is read as pushed, which is
#: what ``prepare`` has always done.
SOURCE_PUSHED = "built_and_pushed"
SOURCE_PREBUILT = "prebuilt_verified"
SOURCE_LOCAL_BUILD = "local_build_unpushed"


def _smoke_command(raw: object, python: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if (not isinstance(raw, list) or not raw
            or any(not isinstance(part, str) or not part or "\x00" in part for part in raw)):
        raise ValueError("smoke_command must be an argv list using the configured interpreter")
    # An image with an interpreter smokes through it, so that the smoke and the
    # version probe agree on what they are exercising. An image with none --
    # every version read by command -- smokes through any absolute program, by
    # the same rule those commands follow.
    if raw[0] != python and not (python == "" and re.fullmatch(r"/[A-Za-z0-9_./-]+", raw[0])):
        raise ValueError("smoke_command must be an argv list using the configured interpreter")
    return tuple(raw)


#: Public names for the shapes a configuration is validated against. The
#: assembling path (``multivac_rsi.image_assembly``) checks the same ones, and a
#: second copy of a regular expression is a second thing to keep in step.
DIGEST_IMAGE = _DIGEST_IMAGE
PACKAGE_NAME = _PACKAGE


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def lock_wheelhouse(wheelhouse: Path, output: Path) -> dict[str, str]:
    """Write a hash-complete lock for an already resolved wheel set."""
    if not wheelhouse.is_dir() or not any(wheelhouse.iterdir()):
        raise ValueError("wheelhouse is missing or empty")
    entries: dict[str, tuple[str, set[str]]] = {}
    for wheel in sorted(wheelhouse.iterdir()):
        if wheel.is_symlink() or not wheel.is_file() or wheel.suffix != ".whl":
            raise ValueError("wheelhouse must contain regular wheel files only")
        with zipfile.ZipFile(wheel) as archive:
            metadata_names = [name for name in archive.namelist()
                              if name.endswith(".dist-info/METADATA") and name.count("/") == 1]
            if len(metadata_names) != 1:
                raise ValueError("wheel has no unique distribution metadata: " + wheel.name)
            metadata = Parser().parsestr(archive.read(metadata_names[0]).decode("utf-8"))
        name, version = metadata.get("Name"), metadata.get("Version")
        if not isinstance(name, str) or not _PACKAGE.fullmatch(name) or not isinstance(version, str) or not version:
            raise ValueError("wheel distribution identity is invalid")
        key = re.sub(r"[-_.]+", "-", name).lower()
        prior = entries.get(key)
        if prior and prior[0] != version:
            raise ValueError("wheelhouse contains two versions of one distribution")
        hashes = prior[1] if prior else set()
        hashes.add(_sha256(wheel))
        entries[key] = (version, hashes)
    lines = [f"{name}=={version} " + " ".join(f"--hash=sha256:{value}" for value in sorted(hashes))
             for name, (version, hashes) in sorted(entries.items())]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {name: version for name, (version, _) in entries.items()}


def pins_from_pip_report(report: Path, output: Path) -> dict[str, str]:
    """Extract exact install set after pip resolved against a pinned base image."""
    body = json.loads(report.read_text(encoding="utf-8"))
    items = body.get("install") if isinstance(body, Mapping) else None
    if not isinstance(items, list) or not items:
        raise ValueError("pip dry-run report has no install set")
    packages: dict[str, str] = {}
    for item in items:
        metadata = item.get("metadata") if isinstance(item, Mapping) else None
        name, version = (metadata.get("name"), metadata.get("version")) if isinstance(metadata, Mapping) else (None, None)
        if not isinstance(name, str) or not _PACKAGE.fullmatch(name) or not isinstance(version, str) or not version:
            raise ValueError("pip report package identity is invalid")
        key = re.sub(r"[-_.]+", "-", name).lower()
        if key in packages and packages[key] != version:
            raise ValueError("pip report contains conflicting distribution versions")
        packages[key] = version
    output.write_text("".join(f"{name}=={version}\n" for name, version in sorted(packages.items())), encoding="utf-8")
    return packages


#: A package whose version ``importlib.metadata`` cannot read, and the command
#: that prints it instead. ``prepare`` runs it inside the image and compares
#: the output to the configured pin, exactly as it does for a pip version.
#:
#: Without this the receipt could only identify a library by a pip
#: distribution version, and three catalogued rows have no such version to
#: read: promptfoo is an npm tool, ollama's server ships as a tar.zst beside a
#: pip client that versions separately, and the tgi row states the general
#: form of that split. An image could be built and smoke-tested and still not
#: be receivable, which is not a property of the image.
def _version_commands(raw, packages):
    """``{package: argv}`` for the packages whose version is read by command."""
    if raw is None:
        return {}
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError("version_commands must map package names to argv lists")
    out = {}
    for name, argv in raw.items():
        if not isinstance(name, str) or name not in packages:
            raise ValueError("version_commands may only name a configured package: " + repr(name))
        if (not isinstance(argv, (list, tuple)) or not argv
                or any(not isinstance(token, str) or not token for token in argv)):
            raise ValueError("the version command for " + name + " must be a nonempty argv list")
        if not re.fullmatch(r"/[A-Za-z0-9_./-]+", argv[0]):
            # The same rule the interpreter path follows: an absolute program,
            # so the version read does not depend on the image's PATH.
            raise ValueError("the version command for " + name
                             + " must start with an absolute program path")
        out[name] = tuple(argv)
    return out


def _interpreter(raw: Mapping[str, object]) -> tuple[str, bool]:
    """``(python, required)``. An image need not carry Python at all.

    Every version pin is read back out of the built image before ``prepare``
    accepts it, and until the probe learned to run a command that reading was
    ``importlib.metadata``, so the spec required an interpreter. With every
    package's version read by command, there is nothing for an interpreter to
    do: the promptfoo image is a Node image and ``command -v python3`` in it
    answers nothing. Declaring one anyway would put a path in the receipt that
    does not exist, which is worse than leaving it out.
    """
    commands = raw.get("version_commands")
    covered = set(commands) if isinstance(commands, Mapping) else set()
    packages = raw.get("packages")
    named = set(packages) if isinstance(packages, Mapping) else set()
    required = not (named and named <= covered)
    python = raw.get("python", "")
    if not isinstance(python, str) or (python and not re.fullmatch(r"/[A-Za-z0-9_./-]+", python)):
        raise ValueError("framework python must be an absolute interpreter path")
    if required and not python:
        raise ValueError("framework python is required unless every package's version is read "
                         "by a command: " + ", ".join(sorted(named - covered)) + " would be read "
                         "with importlib.metadata")
    return python, required


@dataclass(frozen=True)
class FrameworkImageSpec:
    role: str
    adapter: str
    base_image: str
    tag: str
    requirements: Path
    wheelhouse: Path
    python: str
    version_package: str
    packages: Mapping[str, str]
    remove_packages: tuple[str, ...] = ()
    smoke_command: tuple[str, ...] = ()
    #: Packages whose version is read by running a command in the image
    #: instead of by ``importlib.metadata``; see :func:`_version_commands`.
    version_commands: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    @classmethod
    def from_config(cls, raw: Mapping[str, object], *, root: Path) -> "FrameworkImageSpec":
        required = {"role", "adapter", "base_image", "tag", "requirements", "wheelhouse", "version_package", "packages"}
        if not isinstance(raw, Mapping) or not required <= set(raw) or set(raw) - (
                required | {"python", "remove_packages", "smoke_command", "version_commands"}):
            raise ValueError("framework image configuration fields are incomplete or unknown")
        python, _needs_python = _interpreter(raw)
        role, adapter, base, tag = (raw[key] for key in ("role", "adapter", "base_image", "tag"))
        if role not in {"train", "infer", "heval"} or not isinstance(adapter, str) or not _PACKAGE.fullmatch(adapter):
            raise ValueError("framework image role or adapter is invalid")
        if not isinstance(base, str) or not _DIGEST_IMAGE.fullmatch(base):
            raise ValueError("framework base image must be digest-pinned")
        if (not isinstance(tag, str) or not _TAG.fullmatch(tag) or "@" in tag
                or "/" not in tag or ":" not in tag.rsplit("/", 1)[-1]):
            raise ValueError("framework output tag is invalid")
        packages = raw["packages"]
        if not isinstance(packages, Mapping) or not packages or any(
            not isinstance(name, str) or not _PACKAGE.fullmatch(name)
            or not isinstance(version, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+!-]*", version)
            for name, version in packages.items()
        ):
            raise ValueError("framework packages must have explicit distribution versions")
        version_package = raw["version_package"]
        if not isinstance(version_package, str) or version_package not in packages:
            raise ValueError("version_package must name a probed distribution")
        remove = raw.get("remove_packages", [])
        if (not isinstance(remove, list) or len(set(remove)) != len(remove)
                or any(not isinstance(name, str) or not _PACKAGE.fullmatch(name) or name in packages for name in remove)):
            raise ValueError("remove_packages must name distinct distributions outside packages")
        paths = []
        for key in ("requirements", "wheelhouse"):
            value = raw[key]
            if not isinstance(value, str) or not value or Path(value).is_absolute():
                raise ValueError(key + " must be a relative path inside the configuration directory")
            path = (root / value).resolve()
            if not path.is_relative_to(root.resolve()) or path.is_symlink():
                raise ValueError(key + " escapes the configuration directory")
            paths.append(path)
        requirements, wheelhouse = paths
        if not requirements.is_file() or not wheelhouse.is_dir():
            raise ValueError("requirements file or wheelhouse is missing")
        if any(item.is_symlink() or not item.is_file() or item.suffix != ".whl" for item in wheelhouse.iterdir()):
            raise ValueError("wheelhouse must contain regular wheel files only")
        if not any(wheelhouse.iterdir()):
            raise ValueError("wheelhouse is empty")
        lock = requirements.read_text(encoding="utf-8")
        if not lock.strip() or any(not _LOCK_LINE.fullmatch(line.strip()) for line in lock.splitlines()):
            raise ValueError("every requirements line must pin a version and sha256 wheel hash")
        return cls(role, adapter, base, tag, requirements, wheelhouse, python, version_package,
                   dict(packages), tuple(remove), _smoke_command(raw.get("smoke_command"), python),
                   _version_commands(raw.get("version_commands"), packages))


@dataclass(frozen=True)
class ExistingFrameworkImageSpec:
    role: str
    adapter: str
    image: str
    python: str
    version_package: str
    packages: Mapping[str, str]
    smoke_command: tuple[str, ...] = ()
    version_commands: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    @classmethod
    def from_config(cls, raw: Mapping[str, object]) -> "ExistingFrameworkImageSpec":
        required = {"kind", "role", "adapter", "image", "version_package", "packages"}
        if not required <= set(raw) or set(raw) - (
                required | {"python", "smoke_command", "version_commands"}) or raw["kind"] != "prebuilt":
            raise ValueError("prebuilt framework image configuration fields are invalid")
        python, _needs_python = _interpreter(raw)
        role, adapter, image = (raw[key] for key in ("role", "adapter", "image"))
        packages = raw["packages"]
        if (role not in {"train", "infer", "heval"} or not isinstance(adapter, str) or not _PACKAGE.fullmatch(adapter)
                or not isinstance(image, str) or not _DIGEST_IMAGE.fullmatch(image)
                or not isinstance(packages, Mapping) or not packages
                or any(not isinstance(name, str) or not _PACKAGE.fullmatch(name) or not isinstance(version, str)
                       or not version for name, version in packages.items())
                or raw["version_package"] not in packages):
            raise ValueError("prebuilt framework image identity or package pins are invalid")
        return cls(role, adapter, image, python, raw["version_package"], dict(packages),
                   _smoke_command(raw.get("smoke_command"), python),
                   _version_commands(raw.get("version_commands"), packages))


_CONSTRAINT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*(?:==|<=|>=|<|>|!=|~=)[A-Za-z0-9][A-Za-z0-9_.+!*-]*$")
CONSTRAINT_LINE = _CONSTRAINT


@dataclass(frozen=True)
class WheelResolutionSpec:
    base_image: str
    python: str
    packages: Mapping[str, str]
    index_url: str
    trusted_hosts: tuple[str, ...]
    output_dir: Path
    #: Further indexes to resolve from, for a distribution PyPI has only one
    #: build of -- torch's CUDA wheel where an evaluation harness wants its CPU one.
    extra_index_urls: tuple[str, ...] = ()
    #: A pip constraints file, for holding a dependency back from a release that
    #: breaks the library asking for it.
    constraints: Path | None = None

    @classmethod
    def from_config(cls, raw: Mapping[str, object], *, root: Path) -> "WheelResolutionSpec":
        required = {"base_image", "python", "packages", "index_url", "output_dir"}
        optional = {"trusted_hosts", "extra_index_urls", "constraints"}
        if not isinstance(raw, Mapping) or not required <= set(raw) or set(raw) - (required | optional):
            raise ValueError("wheel resolution configuration fields are incomplete or unknown")
        base, python, packages, index_url = (raw[key] for key in ("base_image", "python", "packages", "index_url"))
        if not isinstance(base, str) or not _DIGEST_IMAGE.fullmatch(base):
            raise ValueError("wheel resolution base image must be digest-pinned")
        if not isinstance(python, str) or not re.fullmatch(r"/[A-Za-z0-9_./-]+", python):
            raise ValueError("wheel resolution python must be an absolute interpreter path")
        if (not isinstance(packages, Mapping) or not packages
                or any(not isinstance(name, str) or not _PACKAGE.fullmatch(name)
                       or not isinstance(version, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+!-]*", version)
                       for name, version in packages.items())):
            raise ValueError("wheel resolution packages must be explicit versions")
        if not isinstance(index_url, str) or not re.fullmatch(r"https?://[^\s]+", index_url):
            raise ValueError("wheel resolution index_url must be HTTP(S)")
        trusted = raw.get("trusted_hosts", [])
        if not isinstance(trusted, list) or any(not isinstance(host, str) or not re.fullmatch(r"[A-Za-z0-9.-]+", host) for host in trusted):
            raise ValueError("wheel resolution trusted_hosts must be hostnames")
        output = raw["output_dir"]
        if not isinstance(output, str) or not output or Path(output).is_absolute():
            raise ValueError("wheel resolution output_dir must be relative to the configuration")
        path = (root / output).resolve()
        if not path.is_relative_to(root.resolve()) or path.is_symlink():
            raise ValueError("wheel resolution output_dir escapes the configuration directory")
        extra = raw.get("extra_index_urls", [])
        if (not isinstance(extra, list) or len(set(extra)) != len(extra)
                or any(not isinstance(url, str) or not re.fullmatch(r"https?://[^\s]+", url) for url in extra)):
            raise ValueError("wheel resolution extra_index_urls must be distinct HTTP(S) index URLs")
        constraints = raw.get("constraints")
        if constraints is not None:
            if not isinstance(constraints, str) or not constraints or Path(constraints).is_absolute():
                raise ValueError("constraints must be a relative path inside the configuration directory")
            constraints = (root / constraints).resolve()
            if not constraints.is_relative_to(root.resolve()) or constraints.is_symlink() or not constraints.is_file():
                raise ValueError("constraints file is missing or escapes the configuration directory")
            lines = [line.strip() for line in constraints.read_text(encoding="utf-8").splitlines()]
            kept = [line for line in lines if line and not line.startswith("#")]
            if not kept or any(not _CONSTRAINT.fullmatch(line) for line in kept):
                raise ValueError("every constraints line must be a comment or one name and version specifier")
        return cls(base, python, dict(packages), index_url, tuple(trusted), path,
                   tuple(extra), constraints)


class DockerImageBuilder:
    """Build offline, push, then probe the exact registry digest before use."""

    def __init__(self, run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
                 docker_command: Sequence[str] = ("docker",)):
        if not docker_command or any(not isinstance(part, str) or not part for part in docker_command):
            raise ValueError("docker command must be a nonempty argv prefix")
        self._run = run
        self._docker_command = tuple(docker_command)

    def _command(self, argv: Sequence[str], *, timeout_s: int = 3600) -> str:
        result = self._run(list(argv), text=True, capture_output=True, check=False, timeout=timeout_s)
        if result.returncode:
            raise RuntimeError("image operation failed: " + " ".join(argv[:3]) + ": "
                               + (result.stderr + "\n" + result.stdout)[-1500:])
        return result.stdout.strip()

    def _probe(self, image: str, python: str, packages: Mapping[str, str],
               version_commands: Mapping[str, tuple[str, ...]] | None = None) -> None:
        """Read every configured version back out of the image and compare.

        Most are pip distributions and are read in one interpreter call. A
        package named in ``version_commands`` is read by running that command
        instead, because it has no pip distribution to read -- an npm tool, or
        a server binary shipped beside a client that versions separately. The
        command's whole trimmed output is the version, so a command that
        prints anything else fails the comparison rather than passing with a
        version buried in a banner.
        """
        version_commands = dict(version_commands or {})
        by_pip = [name for name in packages if name not in version_commands]
        actual: dict[str, str] = {}
        if by_pip:
            probe = ("import json,importlib.metadata as m; "
                     "print(json.dumps({name:m.version(name) for name in " + repr(by_pip) + "}))")
            actual.update(json.loads(self._command(
                (*self._docker_command, "run", "--rm", "--network=none",
                 "--entrypoint", python, image, "-c", probe))))
        for name, argv in version_commands.items():
            actual[name] = self._command(
                (*self._docker_command, "run", "--rm", "--network=none",
                 "--entrypoint", argv[0], image, *argv[1:])).strip()
        if actual != dict(packages):
            differing = sorted(name for name in packages if actual.get(name) != packages[name])
            raise RuntimeError("image dependency versions differ from configured packages: "
                               + ", ".join("%s is %r and %r was configured"
                                           % (name, actual.get(name), packages[name])
                                           for name in differing))

    def _smoke(self, image: str, command: tuple[str, ...]) -> None:
        if command:
            self._command((*self._docker_command, "run", "--rm", "--network=none",
                           "--entrypoint", command[0], image, *command[1:]), timeout_s=300)

    def prepare(self, spec: FrameworkImageSpec) -> dict[str, object]:
        with tempfile.TemporaryDirectory(prefix="multivac-rsi-framework-") as temporary:
            context = Path(temporary)
            shutil.copy2(spec.requirements, context / "requirements.lock")
            shutil.copytree(spec.wheelhouse, context / "wheels")
            uninstall = (f"RUN {spec.python} -m pip uninstall -y {' '.join(spec.remove_packages)}\n"
                         if spec.remove_packages else "")
            header = (
                f"FROM {spec.base_image}\n"
                "COPY wheels /opt/multivac-rsi/wheels\n"
                "COPY requirements.lock /opt/multivac-rsi/requirements.lock\n"
            )
            install = (
                f"RUN {spec.python} -m pip install --no-index --find-links=/opt/multivac-rsi/wheels "
                "--require-hashes -r /opt/multivac-rsi/requirements.lock\n"
            )
            (context / "Dockerfile").write_text(header + uninstall + install, encoding="utf-8")
            docker = self._docker_command
            self._command((*docker, "build", "--network=none", "--pull=false", "-t", spec.tag, str(context)))
            self._probe(spec.tag, spec.python, spec.packages, spec.version_commands)
            self._smoke(spec.tag, spec.smoke_command)
            self._command((*docker, "push", spec.tag))
            digests = json.loads(self._command((*docker, "image", "inspect", spec.tag,
                                                "--format", "{{json .RepoDigests}}")))
            repository = spec.tag.rsplit(":", 1)[0]
            matches = [value for value in digests if isinstance(value, str) and value.startswith(repository + "@")]
            if len(matches) != 1 or not _DIGEST_IMAGE.fullmatch(matches[0]):
                raise RuntimeError("pushed image has no immutable registry digest")
            digest = matches[0]
            self._probe(digest, spec.python, spec.packages, spec.version_commands)
            self._smoke(digest, spec.smoke_command)
            wheels = {item.name: _sha256(item) for item in sorted(spec.wheelhouse.iterdir())}
            return {"role": spec.role, "adapter": spec.adapter, "image": digest,
                    "source": SOURCE_PUSHED,
                    "base_image": spec.base_image, "python": spec.python,
                    "version_package": spec.version_package,
                    "packages": dict(spec.packages), "requirements_sha256": _sha256(spec.requirements),
                    "removed_packages": list(spec.remove_packages),
                    "smoke_command": list(spec.smoke_command),
                    # How each version was read, so a reader of the receipt can
                    # tell a pip distribution's version from a command's output.
                    "version_commands": {name: list(argv)
                                         for name, argv in sorted(spec.version_commands.items())},
                    "wheel_sha256": wheels}

    def verify_existing(self, spec: ExistingFrameworkImageSpec) -> dict[str, object]:
        self._probe(spec.image, spec.python, spec.packages, spec.version_commands)
        self._smoke(spec.image, spec.smoke_command)
        return {"role": spec.role, "adapter": spec.adapter, "image": spec.image,
                "python": spec.python, "version_package": spec.version_package,
                "packages": dict(spec.packages), "smoke_command": list(spec.smoke_command),
                "version_commands": {name: list(argv)
                                     for name, argv in sorted(spec.version_commands.items())},
                "source": SOURCE_PREBUILT}


class DockerWheelResolver(DockerImageBuilder):
    """Resolve against a pinned base, then produce an offline hash-locked set.

    Resolution is the one step that needs the network, and at a site whose hosts
    reach the internet only through a proxy it needs that proxy -- there was no
    way to give it one, so `resolve` could not run at such a site at all. The
    proxy comes from the site profile rather than the configuration, because it
    is a deployment fact and configurations carry no site values. An index that
    is reachable without the proxy belongs in the site's ``no_proxy``.
    """

    def __init__(self, *args, proxy: str | None = None, no_proxy: Sequence[str] = (), **kwargs):
        super().__init__(*args, **kwargs)
        if proxy is not None and (not isinstance(proxy, str) or not proxy.strip()):
            raise ValueError("wheel resolution proxy must be a proxy URL or None")
        if any(not isinstance(host, str) or not host.strip() or "," in host for host in no_proxy):
            raise ValueError("wheel resolution no_proxy must be hostnames or addresses")
        self._proxy = proxy
        self._no_proxy = tuple(no_proxy)

    def _egress(self) -> tuple[str, ...]:
        if self._proxy is None:
            return ()
        skip = ",".join(("localhost", "127.0.0.1", *self._no_proxy))
        return ("-e", "HTTPS_PROXY=" + self._proxy, "-e", "HTTP_PROXY=" + self._proxy,
                "-e", "NO_PROXY=" + skip, "-e", "no_proxy=" + skip)

    def resolve(self, spec: WheelResolutionSpec) -> dict[str, object]:
        output = spec.output_dir
        if output.exists() and any(output.iterdir()):
            raise ValueError("wheel resolution output_dir must be empty")
        output.mkdir(parents=True, exist_ok=True)
        (output / "wheels").mkdir()
        user = ("--user", f"{os.getuid()}:{os.getgid()}") if hasattr(os, "getuid") else ()
        extra = ("-e", "PIP_EXTRA_INDEX_URL=" + " ".join(spec.extra_index_urls)) if spec.extra_index_urls else ()
        prefix = (*self._docker_command, "run", "--rm", *user, *self._egress(), *extra,
                  "-e", "PIP_INDEX_URL=" + spec.index_url,
                  "-e", "PIP_TRUSTED_HOST=" + " ".join(spec.trusted_hosts),
                  "-e", "PIP_DEFAULT_TIMEOUT=60", "-e", "PIP_DISABLE_PIP_VERSION_CHECK=1",
                  "-e", "HOME=/w", "-v", str(output) + ":/w",
                  "--entrypoint", spec.python, spec.base_image)
        requested = [f"{name}=={version}" for name, version in sorted(spec.packages.items())]
        held = ()
        if spec.constraints is not None:
            # Inside the mount, so the container sees it without a second volume.
            shutil.copyfile(spec.constraints, output / "constraints.txt")
            held = ("-c", "/w/constraints.txt")
        self._command((*prefix, "-m", "pip", "install", "--dry-run", "--no-input",
                       *held, "--report", "/w/report.json", *requested))
        pins = pins_from_pip_report(output / "report.json", output / "pins.txt")
        self._command((*prefix, "-m", "pip", "wheel", "--no-deps", "--wheel-dir", "/w/wheels",
                       "-r", "/w/pins.txt"))
        locked = lock_wheelhouse(output / "wheels", output / "requirements.lock")
        if locked != pins:
            raise RuntimeError("resolved wheelhouse differs from pip dry-run install set")
        result = {"base_image": spec.base_image, "python": spec.python,
                  "requested_packages": dict(spec.packages), "resolved_packages": pins,
                  "proxied_egress": self._proxy is not None,
                  "extra_index_urls": list(spec.extra_index_urls),
                  "constraints_sha256": _sha256(output / "constraints.txt") if spec.constraints else None,
                  "requirements_sha256": _sha256(output / "requirements.lock")}
        (output / "resolution.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return result


#: The same file hash and the same smoke-argv rule the assembling path needs.
sha256_file = _sha256
smoke_argv = _smoke_command


def config_text(path: Path, site: Path | None = None) -> str:
    """A configuration's text, with ``{site:NAME}`` bound when a site is given.

    An image configuration names a registry, which differs per deployment, so it
    names it the way examples/ does and a site profile fills it in.
    """
    text = Path(path).read_text(encoding="utf-8")
    if site is None:
        return text
    from multivac_rsi.site_profile import bind_values, load_site
    return bind_values(text, load_site(site))


def prepare_from_config(path: Path, output: Path, *, builder: DockerImageBuilder | None = None,
                        site: Path | None = None) -> dict[str, object]:
    config = json.loads(config_text(path, site))
    if not isinstance(config, dict) or set(config) != {"schema_version", "images"} or config["schema_version"] != 1:
        raise ValueError("framework image configuration schema_version must be 1")
    images = config["images"]
    if not isinstance(images, list) or not images:
        raise ValueError("framework images must be a nonempty list")
    specs = [ExistingFrameworkImageSpec.from_config(item) if isinstance(item, Mapping) and item.get("kind") == "prebuilt"
             else FrameworkImageSpec.from_config(item, root=path.parent) for item in images]
    identities = [(spec.role, spec.adapter) for spec in specs]
    if len(set(identities)) != len(identities):
        raise ValueError("duplicate role and adapter image selection")
    configuration_sha256 = _sha256(path)
    if output.exists():
        prior = json.loads(output.read_text(encoding="utf-8"))
        if not isinstance(prior, Mapping) or prior.get("configuration_sha256") != configuration_sha256:
            raise ValueError("prepared output belongs to a different image configuration")
    builder = builder or DockerImageBuilder()
    receipts = [builder.verify_existing(spec) if isinstance(spec, ExistingFrameworkImageSpec) else builder.prepare(spec)
                for spec in specs]
    result = {"schema_version": 1, "configuration_sha256": configuration_sha256,
              "builder_sha256": _sha256(Path(__file__)), "images": receipts}
    temporary = output.with_name(output.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return result


def verify_run_images(receipt: Mapping[str, object], *, training: Mapping[str, object],
                      inference: Mapping[str, object], evaluation: object) -> None:
    """Reject a run whose selected adapter image differs from its probed image."""
    if (not isinstance(receipt, Mapping) or not {"schema_version", "images"} <= set(receipt)
            or set(receipt) - {"schema_version", "images", "configuration_sha256", "builder_sha256"}
            or receipt["schema_version"] != 1):
        raise ValueError("framework image receipt schema is invalid")
    images = receipt["images"]
    if not isinstance(images, list):
        raise ValueError("framework image receipt must contain images")
    selected = {}
    for item in images:
        if not isinstance(item, Mapping) or any(key not in item for key in ("role", "adapter", "image", "packages", "version_package")):
            raise ValueError("framework image receipt entry is incomplete")
        key = (item["role"], item["adapter"])
        # A pushed image is named by the registry digest it was pushed to; one
        # that was built here and never pushed has no registry digest at all
        # (measured: RepoDigests is empty), so its config digest -- which the
        # daemon accepts as an image reference -- is its identity.
        identity = _LOCAL_IMAGE if item.get("source") == SOURCE_LOCAL_BUILD else _DIGEST_IMAGE
        if key in selected or not isinstance(item["image"], str) or not identity.fullmatch(item["image"]):
            raise ValueError("framework image receipt identity is invalid or duplicated")
        if (not isinstance(item["packages"], Mapping) or not isinstance(item["version_package"], str)
                or item["version_package"] not in item["packages"]):
            raise ValueError("framework image receipt package identity is invalid")
        selected[key] = item

    used = set()
    for role, launch in (("train", training), ("infer", inference)):
        if not launch:
            continue
        # A run may permit several libraries for one role. Every permitted
        # library is checked against its own prepared image, so a result can
        # never be produced by a library whose runtime this run did not probe.
        for adapter_config in [launch["adapter_config"],
                               *(item["adapter_config"] for item in launch.get("alternative_adapters", ()))]:
            key = (role, adapter_config["adapter"])
            if key not in selected:
                continue
            item = selected[key]
            if adapter_config["lease"]["image"] != item["image"]:
                raise ValueError("configured " + role + " image differs from prepared framework image")
            if adapter_config.get("python") != item["python"]:
                raise ValueError("configured " + role + " interpreter differs from prepared framework image")
            declared = dict(adapter_config.get("dependencies", {}))
            if "version" in adapter_config:
                declared[item["version_package"]] = adapter_config["version"]
            if any(declared.get(name) != version for name, version in item["packages"].items()):
                raise ValueError("configured " + role + " dependency versions differ from prepared image")
            used.add(key)

    if evaluation is not None:
        for target in evaluation.targets:
            key = ("heval", target.adapter)
            if key not in selected:
                continue
            item = selected[key]
            if target.evaluator_runtime.get("image") != item["image"]:
                raise ValueError("configured evaluator image differs from prepared framework image")
            if target.evaluator_runtime.get("python") != item["python"]:
                raise ValueError("configured evaluator interpreter differs from prepared framework image")
            execution = target.evaluator_runtime.get("execution")
            if not isinstance(execution, Mapping) or not isinstance(execution.get("lease"), Mapping):
                raise ValueError("prepared evaluator requires configured compute execution")
            if execution["lease"].get("image") != item["image"] or execution.get("python") != item["python"]:
                raise ValueError("evaluator compute execution differs from prepared framework image")
            version = target.evaluator_runtime.get("version")
            if version is not None and version != item["packages"].get(item["version_package"]):
                raise ValueError("configured evaluator version differs from prepared image")
            used.add(key)
    if set(selected) != used:
        raise ValueError("prepared framework image has no matching selected adapter in this run")


def main() -> None:
    import argparse
    import shlex
    parser = argparse.ArgumentParser(description="Prepare configured framework images offline")
    commands = parser.add_subparsers(dest="command", required=True)
    lock = commands.add_parser("lock", help="hash every wheel in a resolved wheelhouse")
    lock.add_argument("wheelhouse", type=Path)
    lock.add_argument("output", type=Path)
    report = commands.add_parser("report", help="extract pinned install set from a pip dry-run JSON report")
    report.add_argument("report", type=Path)
    report.add_argument("output", type=Path)
    resolve = commands.add_parser("resolve", help="resolve selected packages against a pinned base and build a locked wheelhouse")
    resolve.add_argument("config", type=Path)
    resolve.add_argument("--docker-command", default="docker")
    resolve.add_argument("--site", type=Path, help="site profile that fills in {site:NAME}")
    cache = commands.add_parser("cache", help="list the assembled images on one daemon; never removes one")
    cache.add_argument("--docker-command", default="docker", help="Docker argv prefix, for example 'sudo -n docker'")
    cache.add_argument("--runs-root", type=Path, help="run directories to check for receipts still naming an image")
    cache.add_argument("--removal-script", type=Path,
                       help="write the removal commands for the unreferenced images to this file; "
                            "nothing is run and nothing is removed")
    prepare = commands.add_parser("prepare", help="build, push and probe configured images")
    prepare.add_argument("config", type=Path)
    prepare.add_argument("output", type=Path)
    prepare.add_argument("--docker-command", default="docker", help="Docker argv prefix, for example 'sudo -n docker'")
    prepare.add_argument("--site", type=Path, help="site profile that fills in {site:NAME}")
    args = parser.parse_args()
    if args.command == "lock":
        lock_wheelhouse(args.wheelhouse, args.output)
    elif args.command == "report":
        pins_from_pip_report(args.report, args.output)
    elif args.command == "cache":
        from multivac_rsi.image_assembly import cache_inventory
        inventory = cache_inventory(shlex.split(args.docker_command), runs_root=args.runs_root)
        print(json.dumps(inventory, indent=2, sort_keys=True))
        if args.removal_script is not None:
            # The platform removes nothing: what is safe to remove is a
            # judgement about runs somebody may still want to replay, so this
            # is a file a person reads and runs, or does not.
            # Two kinds are safe to offer: one that no run names at all, and
            # one whose bytes are in a registry under a digest, so the local
            # image is a copy. Still only offered: nothing here removes
            # anything.
            spare = [item for item in inventory["images"]
                     if not item["used_by_container"]
                     and (item["named_by_a_run"] is False or item.get("pushed_as"))]
            lines = ["#!/bin/sh",
                     "# Written by multivac_rsi framework_images cache; nothing here has been run.",
                     "# Every image below is an assembled image with no container using it and no",
                     "# run directory naming it. Read it before you run it.",
                     "set -eu"]
            lines += ["%s image rm %s  # %s %s" % (args.docker_command, item["image"],
                                                   item["tag"], item["size"]) for item in spare]
            args.removal_script.write_text("\n".join(lines) + "\n", encoding="utf-8")
    elif args.command == "resolve":
        raw = json.loads(config_text(args.config, args.site))
        spec = WheelResolutionSpec.from_config(raw, root=args.config.parent)
        proxy, skip = None, ()
        if args.site is not None:
            from multivac_rsi.site_profile import load_site
            site = load_site(args.site)
            proxy, skip = site.get("egress_proxy"), tuple(site.get("no_proxy") or ())
        resolver = DockerWheelResolver(docker_command=shlex.split(args.docker_command),
                                       proxy=proxy, no_proxy=skip)
        print(json.dumps(resolver.resolve(spec), indent=2, sort_keys=True))
    else:
        prepare_from_config(args.config, args.output, site=args.site,
                            builder=DockerImageBuilder(docker_command=shlex.split(args.docker_command)))


if __name__ == "__main__":
    main()
