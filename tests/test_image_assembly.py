"""Assembling a framework image at launch: build locally, never push.

No test here reaches a Docker daemon or a package index. The daemon is a
scripted ``run`` (``DockerImageBuilder`` takes one), so what is asserted is the
argv the platform would send and the decisions it makes from the answers.
"""
from __future__ import annotations

import json
import os
import subprocess
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from collections.abc import Mapping

from multivac_rsi.framework_images import SOURCE_LOCAL_BUILD, verify_run_images
from multivac_rsi.image_assembly import (
    ASSEMBLY_DIR,
    PYPI_SOURCES,
    PushSpec,
    PypiSource,
    parse_pip_configuration,
    SOURCE_ASSEMBLED_PUSHED,
    AssembleImageSpec,
    LocalImageAssembler,
    PENDING_IMAGE,
    PENDING_VERSION,
    SMOKE_MOUNT,
    assemble_run_images,
    assembly_root,
    cache_inventory,
    check_image_endpoints,
    docker_endpoint,
    extract_image_assembly,
    has_image_assembly,
    pending_section,
    verify_unpushed_daemon,
)
from multivac_rsi.launch_readiness import LaunchRefusal

BASE = "registry.example/base@sha256:" + "a" * 64
BUILT = "sha256:" + "b" * 64
OTHER_BUILT = "sha256:" + "c" * 64
DAEMON = "1b1b1b1b-0000-4000-8000-000000000001"
REPOSITORY = "registry.example/project/images"
INDEX = "http://index.example/simple/"
PUSHED_DIGEST = REPOSITORY + "@sha256:" + "9" * 64


# --------------------------------------------------------------- the fixtures
@dataclass(frozen=True)
class FakeConfig:
    """Only what the assembling path reads off a run configuration."""

    run_dir: Path
    source_path: Path
    training: dict = field(default_factory=dict)
    inference: dict = field(default_factory=dict)
    framework_images: dict = field(default_factory=dict)
    backend: str = "docker"
    backend_options: dict = field(default_factory=dict)
    compute_plugins: tuple = ()
    package: Path = Path(".")


def assemble_block(**overrides) -> dict:
    block = {"base_image": BASE, "python": "/usr/bin/python3", "version_package": "demo",
             "packages": {"demo": "latest", "torch": "keep"},
             "pypi_source": {"index_url": INDEX}}
    block.update(overrides)
    return block


def training_section(block=None, adapter="trl", **lease) -> dict:
    image = {"assemble": block} if block is not None else "registry.example/x@sha256:" + "d" * 64
    config = {"adapter": adapter, "python": "/usr/bin/python3",
              "lease": {"image": image, "gpu": 0, "cpu": 2, "mem_gb": 8, **lease}}
    return {"adapter_config": config, "alternative_adapters": []}


def make_config(tmp_path, **overrides) -> FakeConfig:
    (tmp_path / "run").mkdir(exist_ok=True)
    return FakeConfig(run_dir=tmp_path / "run", source_path=tmp_path / "run.json", **overrides)


#: A fixed timestamp for every wheel these tests write. zipfile stores the
#: current time by default, so the same wheel written in two different seconds
#: has two different sha256 values -- and the lock hash, and therefore the
#: assembly key and the push tag, are computed from exactly that. Two wheels
#: built either side of a second boundary then looked like two different
#: builds, which made any test comparing keys across calls fail only sometimes
#: (measured: the tag tests, in roughly one randomized run in twelve).
WHEEL_TIME = (2026, 1, 1, 0, 0, 0)


def write_wheel(directory: Path, name: str, version: str) -> Path:
    """A wheel with real distribution metadata, which is all the lock reads."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ("%s-%s-py3-none-any.whl" % (name, version))
    with zipfile.ZipFile(path, "w") as archive:
        for member, body in (("%s-%s.dist-info/METADATA" % (name, version),
                              "Metadata-Version: 2.1\nName: %s\nVersion: %s\n" % (name, version)),
                             ("%s/__init__.py" % name, "")):
            archive.writestr(zipfile.ZipInfo(member, date_time=WHEEL_TIME), body)
    return path


class ScriptedDaemon:
    """A Docker daemon that answers, and records every argv it was sent."""

    def __init__(self, *, data_root: Path, resolved=("demo", "1.4.0"), base_has=("torch", "2.9.1"),
                 cached=None, build_id=BUILT, probe=None, smoke_exit=0, present=(BASE,),
                 registry_tags=(), repo_digests=None, remote_key=None):
        self.registry_tags = set(registry_tags)
        #: The assembly key the registry's existing tag was built from, as the
        #: label on the pulled image. None means the tag carries no label.
        self.remote_key = remote_key
        self.repo_digests = [PUSHED_DIGEST] if repo_digests is None else list(repo_digests)
        self.pushed: list[str] = []
        self.data_root = data_root
        self.resolved = resolved
        self.base_has = base_has
        self.cached = cached
        self.build_id = build_id
        self.probe = probe
        self.smoke_exit = smoke_exit
        self.present = set(present)
        self.calls: list[list[str]] = []

    def __call__(self, argv, **kwargs):
        argv = list(argv)
        self.calls.append(argv)
        text = " ".join(argv)
        if "info" in argv and "--format" in argv:
            return self._ok("%s|%s|26.1.3" % (DAEMON, self.data_root))
        if argv[1] == "pull":
            self.present.add(argv[2])
            return self._ok("Status: Downloaded newer image for " + argv[2])
        if argv[1:3] == ["image", "inspect"]:
            reference = argv[3]
            if "RepoDigests" in text:
                return self._ok(json.dumps(self.repo_digests))
            if "multivac-rsi.assembly.key" in text:
                return self._ok(self.remote_key or "<no value>")
            if reference in self.present or reference == self.build_id:
                return self._ok(self.build_id if reference != BASE else "sha256:" + "f" * 64)
            if "{{json .Config.Labels}}" in text:
                return self._ok("null")
            return self._fail("No such image: " + reference)
        if argv[1:3] == ["manifest", "inspect"]:
            return (self._ok("{}") if argv[3] in self.registry_tags
                    else self._fail("manifest unknown"))
        if argv[1] == "tag":
            self.present.add(argv[3])
            return self._ok("")
        if argv[1] == "push":
            self.pushed.append(argv[2])
            return self._ok("latest: digest: " + PUSHED_DIGEST.split("@")[1])
        if argv[1:3] == ["image", "ls"]:
            return self._ok(self.cached or "")
        if argv[1] == "build":
            self.present.add(self.build_id)
            context = Path(argv[-1])
            assert (context / "Dockerfile").is_file()
            self.present.add([token for token in argv if token not in ("-t",)][-2])
            return self._ok("Successfully built")
        if argv[1] == "run":
            return self._run(argv, text)
        if argv[1] == "ps":
            return self._ok("")
        raise AssertionError("unscripted docker call: " + text)

    def _run(self, argv, text):
        if "importlib.metadata" in text and "pip" not in text:
            if "out = {}" in text:                          # the base image's own versions
                names = json.loads(text[text.index("[", text.index("for name in")):
                                        text.index("]", text.index("for name in")) + 1]
                                   .replace("'", '"'))
                return self._ok(json.dumps({name: (self.base_has[1] if name == self.base_has[0] else None)
                                            for name in names}))
            answer = self.probe
            if answer is None:
                answer = {self.resolved[0]: self.resolved[1], self.base_has[0]: self.base_has[1]}
            return self._ok(json.dumps(answer))
        if "pip" in argv and "install" in argv and "--dry-run" in argv:
            mount = self._mount(argv)
            (mount / "report.json").write_text(json.dumps(
                {"install": [{"metadata": {"name": self.resolved[0], "version": self.resolved[1]}}]}),
                encoding="utf-8")
            return self._ok("")
        if "pip" in argv and "wheel" in argv:
            write_wheel(self._mount(argv) / "wheels", self.resolved[0], self.resolved[1])
            return self._ok("")
        if SMOKE_MOUNT in text:
            return (self._ok("one step") if self.smoke_exit == 0
                    else self._fail("the smoke failed"))
        return self._ok("")

    @staticmethod
    def _mount(argv):
        for index, token in enumerate(argv):
            if token == "-v" and argv[index + 1].endswith(":/w"):
                return Path(argv[index + 1].split(":")[0])
        raise AssertionError("pip was run without the output mount")

    @staticmethod
    def _ok(stdout):
        return subprocess.CompletedProcess([], 0, stdout + "\n", "")

    @staticmethod
    def _fail(stderr):
        return subprocess.CompletedProcess([], 1, "", stderr)

    def argv_for(self, *needles):
        return [argv for argv in self.calls if all(needle in " ".join(argv) for needle in needles)]

    def subcommand(self, name):
        """Calls by what they ask the daemon to do.

        Not a substring of the whole argv: a temporary directory under a
        basetemp named after the test carries the test's own words, so
        "build" matches every argv that mentions the path.
        """
        return [argv for argv in self.calls if len(argv) > 1 and argv[1] == name]


def assembler_for(daemon) -> LocalImageAssembler:
    return LocalImageAssembler(run=daemon, docker_command=("docker",),
                               index={"index_url": "http://index.example/simple/"})


# -------------------------------------------------------- the request's shape
def test_an_assemble_block_asks_for_latest_keep_or_a_version(tmp_path):
    spec = AssembleImageSpec.from_config(
        assemble_block(packages={"demo": "latest", "torch": "keep", "peft": "0.21.2"}),
        role="train", adapter="trl", root=tmp_path)
    assert spec.latest_names() == ["demo"]
    assert spec.kept_names() == ["torch"]
    assert spec.pinned() == {"peft": "0.21.2"}


def test_the_base_image_must_be_digest_pinned(tmp_path):
    with pytest.raises(ValueError, match="base_image must be digest-pinned"):
        AssembleImageSpec.from_config(assemble_block(base_image="registry.example/base:latest"),
                                      role="train", adapter="trl", root=tmp_path)


def test_a_fallback_is_only_an_image_the_configuration_names(tmp_path):
    with pytest.raises(ValueError, match="fallback_image"):
        AssembleImageSpec.from_config(assemble_block(fallback_image="registry.example/old:latest"),
                                      role="train", adapter="trl", root=tmp_path)


def test_the_version_package_must_be_one_of_the_requested(tmp_path):
    with pytest.raises(ValueError, match="version_package"):
        AssembleImageSpec.from_config(assemble_block(version_package="absent"),
                                      role="train", adapter="trl", root=tmp_path)


def test_an_assembled_adapter_config_may_not_also_state_its_versions(tmp_path):
    section = training_section(assemble_block())
    section["adapter_config"]["version"] = "1.4.0"
    config = make_config(tmp_path, training=section)
    with pytest.raises(ValueError, match="must not state version or dependencies"):
        extract_image_assembly(config)


def test_the_request_identity_follows_the_files_it_names(tmp_path):
    constraints = tmp_path / "held.txt"
    constraints.write_text("torch==2.9.1\n", encoding="utf-8")
    first = AssembleImageSpec.from_config(assemble_block(constraints="held.txt"),
                                          role="train", adapter="trl", root=tmp_path)
    same = AssembleImageSpec.from_config(assemble_block(constraints="held.txt"),
                                         role="train", adapter="trl", root=tmp_path)
    assert first.request_sha256() == same.request_sha256()
    before = first.request_sha256()
    constraints.write_text("torch==2.9.0\n", encoding="utf-8")
    changed = AssembleImageSpec.from_config(assemble_block(constraints="held.txt"),
                                            role="train", adapter="trl", root=tmp_path)
    # The identity is the file's contents, so the same path with new contents
    # is a different request -- which is what refuses a resumed run.
    assert changed.request_sha256() != before


def test_a_smoke_mount_may_not_cover_the_smoke_files(tmp_path):
    with pytest.raises(ValueError, match="may not cover the smoke files"):
        AssembleImageSpec.from_config(
            assemble_block(smoke={"command": ["/usr/bin/python3", "-c", "pass"],
                                  "mounts": [{"source": "/data/tiny", "target": SMOKE_MOUNT}]}),
            role="train", adapter="trl", root=tmp_path)


# ------------------------------------------------------- the unresolved view
def test_a_static_check_reads_an_unresolved_section_as_pending(tmp_path):
    section = training_section(assemble_block())
    view = pending_section(section)
    assert view["adapter_config"]["lease"]["image"] == PENDING_IMAGE
    assert view["adapter_config"]["version"] == PENDING_VERSION
    # The configuration itself is untouched: a snapshot still says what was asked.
    assert isinstance(section["adapter_config"]["lease"]["image"], dict)


def test_a_resolved_section_is_left_alone(tmp_path):
    section = training_section(None)
    section["adapter_config"]["version"] = "1.4.0"
    assert pending_section(section) == section


def test_has_image_assembly_sees_an_alternative_adapter(tmp_path):
    section = training_section(None)
    section["alternative_adapters"] = [{"adapter_config": {
        "adapter": "ms_swift", "lease": {"image": {"assemble": assemble_block()}, "gpu": 0}}}]
    config = make_config(tmp_path, training=section)
    assert has_image_assembly(config) is True
    assert sorted(extract_image_assembly(config)) == [("train", "ms_swift")]


# ------------------------------------------------------- where it may be used
def test_a_scheduler_backend_cannot_use_an_unpushed_image(tmp_path):
    config = make_config(tmp_path, training=training_section(assemble_block()), backend="rjob")
    with pytest.raises(LaunchRefusal, match="does not run containers on a Docker daemon"):
        check_image_endpoints(config, environ={})


def test_the_local_daemon_is_accepted(tmp_path):
    config = make_config(tmp_path, training=training_section(assemble_block()))
    found = check_image_endpoints(config, environ={})
    assert found["unpushed_images"] == ["train/trl"]
    assert found["docker_endpoint"] == "unix:///var/run/docker.sock"


def test_a_remote_endpoint_is_refused_for_its_silent_mounts(tmp_path):
    config = make_config(tmp_path, training=training_section(assemble_block()),
                         backend_options={"docker_bin": ["docker", "-H", "tcp://other:2375"]})
    with pytest.raises(LaunchRefusal, match="resolved by the daemon"):
        check_image_endpoints(config, environ={})


def test_a_remote_endpoint_is_allowed_only_when_the_paths_are_declared_identical(tmp_path):
    config = make_config(
        tmp_path,
        training=training_section(assemble_block(remote_endpoint_paths_identical=True)),
        backend_options={"docker_bin": ["docker", "-H", "tcp://other:2375"]})
    found = check_image_endpoints(config, environ={})
    assert found["remote_endpoint_paths_identical"] is True


def test_a_plugin_that_runs_images_elsewhere_is_refused(tmp_path):
    class Evaluation:
        @staticmethod
        def declared_image_endpoints():
            return ["ssh://worker/var/run/docker.sock"]

    config = make_config(tmp_path, training=training_section(assemble_block()))
    with pytest.raises(LaunchRefusal, match="runs images on ssh://worker"):
        check_image_endpoints(config, environ={}, providers=[("evaluation plugin", Evaluation)])


def test_a_receipt_of_pushed_images_needs_no_endpoint(tmp_path):
    receipt = {"schema_version": 1, "images": [
        {"role": "train", "adapter": "trl", "image": "registry.example/x@sha256:" + "e" * 64,
         "source": "built_and_pushed", "packages": {"demo": "1.4.0"}, "version_package": "demo"}]}
    config = make_config(tmp_path, backend="rjob", framework_images=receipt)
    assert check_image_endpoints(config, environ={}) == {}


def test_the_endpoint_comes_from_the_argv_then_the_environment():
    assert docker_endpoint(["docker", "-H", "tcp://a:1"], {}) == "tcp://a:1"
    assert docker_endpoint(["docker", "--host=tcp://b:2"], {}) == "tcp://b:2"
    assert docker_endpoint(["docker"], {"DOCKER_HOST": "tcp://c:3"}) == "tcp://c:3"
    assert docker_endpoint(["docker"], {}) == "unix:///var/run/docker.sock"


# ------------------------------------------------------------ the assembling
def test_a_run_resolves_builds_and_receipts_once(tmp_path):
    daemon = ScriptedDaemon(data_root=tmp_path)
    config = make_config(tmp_path, training=training_section(assemble_block()))
    resolved, assembly = assemble_run_images(config, assembler=assembler_for(daemon), environ={})
    adapter_config = resolved.training["adapter_config"]
    assert adapter_config["lease"]["image"] == BUILT
    assert adapter_config["version"] == "1.4.0"
    assert adapter_config["dependencies"] == {"torch": "2.9.1"}
    item, = resolved.framework_images["images"]
    assert item["source"] == SOURCE_LOCAL_BUILD
    assert item["image"] == BUILT and item["daemon_id"] == DAEMON
    assert item["requested_packages"] == {"demo": "latest", "torch": "keep"}
    assert item["build"] == "built"
    # The resolved configuration is what a prebuilt run would have held.
    verify_run_images(resolved.framework_images, training=resolved.training,
                      inference={}, evaluation=None)
    assert (assembly_root(config) / "receipt.json").is_file()
    assert (assembly_root(config) / "train.trl" / "requirements.lock").is_file()


def test_keep_holds_the_base_image_version_as_a_constraint(tmp_path):
    daemon = ScriptedDaemon(data_root=tmp_path)
    config = make_config(tmp_path, training=training_section(assemble_block()))
    assemble_run_images(config, assembler=assembler_for(daemon), environ={})
    constraints = (assembly_root(config) / "train.trl" / "constraints.txt").read_text(encoding="utf-8")
    assert "torch==2.9.1" in constraints
    dry_run, = daemon.argv_for("--dry-run")
    # The kept package is constrained, never requested: nothing may drag it forward.
    assert "demo" in dry_run and "torch==2.9.1" not in dry_run
    assert "-c" in dry_run and "/w/constraints.txt" in dry_run


def test_keep_refuses_a_package_the_base_image_does_not_install(tmp_path):
    daemon = ScriptedDaemon(data_root=tmp_path, base_has=("other", "1.0"))
    config = make_config(tmp_path, training=training_section(assemble_block()))
    with pytest.raises(ValueError, match="keep was asked for packages the base image does not"):
        assemble_run_images(config, assembler=assembler_for(daemon), environ={})


def test_the_base_image_is_never_pulled(tmp_path):
    daemon = ScriptedDaemon(data_root=tmp_path, present=())
    config = make_config(tmp_path, training=training_section(assemble_block()))
    with pytest.raises(ValueError, match="assembly never pulls"):
        assemble_run_images(config, assembler=assembler_for(daemon), environ={})
    assert not daemon.subcommand("pull")


def test_the_build_is_offline_and_labelled(tmp_path):
    daemon = ScriptedDaemon(data_root=tmp_path)
    config = make_config(tmp_path, training=training_section(assemble_block()))
    assemble_run_images(config, assembler=assembler_for(daemon), environ={})
    build, = daemon.subcommand("build")
    assert "--network=none" in build and "--pull=false" in build
    context = Path(build[-1])
    # The context is removed with the temporary directory; the tag carries the key.
    assert any(token.startswith("multivac-rsi-assembled:train-trl-") for token in build)


def test_an_image_for_the_same_lock_is_reused_and_still_probed(tmp_path):
    daemon = ScriptedDaemon(data_root=tmp_path, cached=OTHER_BUILT)
    config = make_config(tmp_path, training=training_section(assemble_block()))
    resolved, _ = assemble_run_images(config, assembler=assembler_for(daemon), environ={})
    item, = resolved.framework_images["images"]
    assert item["image"] == OTHER_BUILT and item["build"] == "cache_hit"
    assert not daemon.subcommand("build")
    assert daemon.argv_for("importlib.metadata")        # probed anyway


def test_a_smoke_that_fails_refuses_the_launch(tmp_path):
    source = tmp_path / "one_step.py"
    source.write_text("raise SystemExit(1)\n", encoding="utf-8")
    block = assemble_block(smoke={"command": ["/usr/bin/python3", SMOKE_MOUNT + "/one_step.py"],
                                  "files": {"one_step.py": "one_step.py"}, "timeout_s": 60})
    daemon = ScriptedDaemon(data_root=tmp_path, smoke_exit=1)
    config = make_config(tmp_path, training=training_section(block))
    with pytest.raises(RuntimeError, match="image operation failed"):
        assemble_run_images(config, assembler=assembler_for(daemon), environ={})


def test_a_smoke_runs_with_its_files_mounted_read_only(tmp_path):
    source = tmp_path / "one_step.py"
    source.write_text("print('one step')\n", encoding="utf-8")
    tiny = tmp_path / "tiny-model"
    tiny.mkdir()
    block = assemble_block(smoke={"command": ["/usr/bin/python3", SMOKE_MOUNT + "/one_step.py"],
                                  "files": {"one_step.py": "one_step.py"},
                                  "mounts": [{"source": str(tiny), "target": "/models/tiny"}],
                                  "env": {"HF_HUB_OFFLINE": "1"}, "gpu": 1, "timeout_s": 600})
    daemon = ScriptedDaemon(data_root=tmp_path)
    config = make_config(tmp_path, training=training_section(block))
    resolved, _ = assemble_run_images(config, assembler=assembler_for(daemon), environ={})
    smoke, = daemon.argv_for(SMOKE_MOUNT)
    assert SMOKE_MOUNT + ":ro" in " ".join(smoke)
    assert str(tiny) + ":/models/tiny:ro" in smoke
    assert "--gpus" in smoke and "HF_HUB_OFFLINE=1" in smoke
    assert resolved.framework_images["images"][0]["smoke"] == "ran"


def test_a_smoke_mount_that_is_not_there_is_an_error_not_an_empty_directory(tmp_path):
    source = tmp_path / "one_step.py"
    source.write_text("print('one step')\n", encoding="utf-8")
    block = assemble_block(smoke={"command": ["/usr/bin/python3", SMOKE_MOUNT + "/one_step.py"],
                                  "files": {"one_step.py": "one_step.py"},
                                  "mounts": [{"source": str(tmp_path / "absent"),
                                              "target": "/models/tiny"}]})
    daemon = ScriptedDaemon(data_root=tmp_path)
    config = make_config(tmp_path, training=training_section(block))
    with pytest.raises(ValueError, match="becomes an empty directory"):
        assemble_run_images(config, assembler=assembler_for(daemon), environ={})


def test_a_configuration_with_no_file_cannot_name_relative_files(tmp_path):
    config = FakeConfig(run_dir=tmp_path, source_path=None,
                        training=training_section(assemble_block()))
    with pytest.raises(ValueError, match="was not read from a file"):
        extract_image_assembly(config)


def test_a_second_library_is_resolved_alone_after_the_first_is_recorded(tmp_path):
    """A run of two libraries that failed on the second must not redo the first."""
    section = training_section(assemble_block())
    section["alternative_adapters"] = [{"adapter_config": {
        "adapter": "ms_swift", "python": "/usr/bin/python3",
        "lease": {"image": {"assemble": assemble_block()}, "gpu": 0}}}]
    config = make_config(tmp_path, training=section)

    class FailsOnTheSecond(ScriptedDaemon):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.resolutions = 0

        def __call__(self, argv, **kwargs):
            if "--dry-run" in list(argv):
                self.resolutions += 1
                if self.resolutions > 1:
                    return self._fail("the index said no")
            return super().__call__(argv, **kwargs)

    first = FailsOnTheSecond(data_root=tmp_path)
    with pytest.raises(RuntimeError):
        assemble_run_images(config, assembler=assembler_for(first), environ={})
    assert first.resolutions == 2
    second = ScriptedDaemon(data_root=tmp_path, present=(BASE, BUILT))
    resolved, _ = assemble_run_images(config, assembler=assembler_for(second), environ={})
    # Only the library that had not been recorded is resolved again.
    assert len(second.argv_for("--dry-run")) == 1
    assert len(resolved.framework_images["images"]) == 2


def test_a_cached_image_may_skip_only_a_smoke_that_says_once(tmp_path):
    source = tmp_path / "one_step.py"
    source.write_text("print('one step')\n", encoding="utf-8")
    smoke = {"command": ["/usr/bin/python3", SMOKE_MOUNT + "/one_step.py"],
             "files": {"one_step.py": "one_step.py"}, "on_cache_hit": "once"}
    daemon = ScriptedDaemon(data_root=tmp_path, cached=OTHER_BUILT)
    config = make_config(tmp_path, training=training_section(assemble_block(smoke=smoke)))
    resolved, _ = assemble_run_images(config, assembler=assembler_for(daemon), environ={})
    assert resolved.framework_images["images"][0]["smoke"] == "skipped_on_cache_hit"
    assert not daemon.argv_for(SMOKE_MOUNT)


# ------------------------------------------------- where the launch calls it
def _launch_with_fake_assembly(tmp_path, monkeypatch, *, fail=False):
    """Drive a real launch whose assembly step is a recorder.

    What is pinned here is the launch's own order, so the two functions
    ``run_config`` calls are the seam: the assembling itself is what every
    other test in this file covers. The fake creates the directory a real
    assembly writes into, which is what makes "the loser assembled nothing"
    an observable fact rather than a hope.
    """
    from multivac_rsi import image_assembly, run_takeover
    from multivac_rsi.run_config import RunConfig, run_from_config
    from test_run_config import setup_config

    order: list[str] = []
    path, _raw = setup_config(tmp_path)
    monkeypatch.setattr("multivac_rsi.plugin_reference.metadata.entry_points", lambda: {})
    config = RunConfig.load(path)

    def assemble(given, **_kw):
        order.append("assemble")
        (Path(given.run_dir) / image_assembly.ASSEMBLY_DIR).mkdir(parents=True, exist_ok=True)
        if fail:
            raise ValueError("this assembly refused, in a test")
        # Stopping the launch here keeps the test to the ordering it is about.
        raise RuntimeError("stopped after assembling, in a test")

    monkeypatch.setattr(image_assembly, "has_image_assembly", lambda given: True)
    monkeypatch.setattr(image_assembly, "assemble_run_images", assemble)
    claim, beat = run_takeover.claim_ownership, run_takeover.start_heartbeat
    monkeypatch.setattr(run_takeover, "claim_ownership",
                        lambda run_dir, **kw: (order.append("claim"), claim(run_dir, **kw))[1])
    monkeypatch.setattr(run_takeover, "start_heartbeat",
                        lambda run_dir, **kw: (order.append("beat"), beat(run_dir, **kw))[1])
    return config, order, run_from_config


def test_the_setup_is_handed_the_resolved_configuration_and_not_the_placeholder(tmp_path, monkeypatch):
    """Research bindings are validated twice, and this is what the second one is for.

    The configured task setup keeps the configuration it is handed -- it copies
    ``training`` and ``framework_images`` onto itself and holds them for the
    whole run (``task_setups/configured.py``). Validated only before the claim,
    it would be holding the placeholder the operator wrote; validated again
    after assembling, it holds the image that was actually resolved. The first
    call still owns the refusal, which is why both exist, and
    ``tests/test_required_research_bindings.py`` pins that half: a setup that
    declares a service it was not given refuses before the run directory is
    created at all.
    """
    from dataclasses import replace
    from multivac_rsi import image_assembly
    from multivac_rsi.config_snapshot import thaw_json
    from multivac_rsi.run_config import RunConfig, run_from_config
    from multivac_rsi.task_setup import DefaultTaskSetup
    from test_run_config import setup_config

    seen = []
    path, raw = setup_config(tmp_path)
    raw["task_setup"] = {"plugin": "recording-lab", "options": {}}
    path.write_text(json.dumps(raw), encoding="utf-8")

    class Setup(DefaultTaskSetup):
        def validate_research_configuration(self, configuration):
            seen.append(thaw_json(configuration.framework_images) or {})

    class Entry:
        name = "recording-lab"

        def load(self):
            return Setup

    monkeypatch.setattr("multivac_rsi.plugin_reference.metadata.entry_points",
                        lambda: {"multivac_rsi.task_setups": [Entry()]})
    config = RunConfig.load(path)

    def assemble(given, **_kw):
        return replace(given, framework_images={"schema_version": 1, "images": [
            {"role": "training", "adapter": "trl", "image": "sha256:" + "a" * 64}]}), {}

    def stop(*_args, **_kw):
        # A fixed stopping point past both validations and before the backend,
        # so what this test reports is the number of validations and not
        # whichever later step the launch happened to reach.
        raise RuntimeError("stopped before the backend, in a test")

    monkeypatch.setattr(image_assembly, "has_image_assembly", lambda given: True)
    monkeypatch.setattr(image_assembly, "assemble_run_images", assemble)
    monkeypatch.setattr("multivac_rsi.compute.resolver.ComputeBackendResolver.create", stop)
    with pytest.raises(RuntimeError, match="stopped before the backend"):
        run_from_config(config)
    assert len(seen) == 2, "validated once before the claim and once after assembling"
    assert seen[0] == {}, "the first call sees what the operator wrote"
    assert seen[1]["images"][0]["image"].startswith("sha256:"), (
        "the second call sees the image assembling resolved -- without it the "
        "setup would hold the placeholder for the rest of the run")


def test_assembling_happens_under_the_claim_and_the_first_beat(tmp_path, monkeypatch):
    """It writes into the run directory, so it may not run before the claim.

    A wheelhouse and a receipt went into the directory before this controller
    held it (the measured one: 70 MB of wheels for a 1.8 GB image), which also
    meant the controller that lost the claim had already written -- against the
    one promise that path makes, that the loser writes nothing at all. And
    assembling is minutes of work, so it has to be inside the beat: a held but
    unbeaten directory reads as a dead controller to anyone else on the host.
    """
    config, order, run_from_config = _launch_with_fake_assembly(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="stopped after assembling"):
        run_from_config(config)
    assert order == ["claim", "beat", "assemble"]


def test_a_failed_assembly_gives_the_directory_back(tmp_path, monkeypatch):
    """Failing now happens while holding the claim, so it must end like any
    other failure under it: the beat stopped and the claim given back, never a
    held directory with nobody beating for it -- which is the state no later
    controller and no operator can resolve.

    What it does *not* leave is ``control/runtime_failure.json``. That report is
    written only when a Host exists (``run_config.py``, the ``finally``'s
    ``if failed and host is not None``), and the Host is created well after
    this point, so no failure between the claim and the Host writes one --
    backend creation and package preparation included. That gate is not this
    branch's and widening it belongs with the teardown work; it is recorded
    here so the next reader does not take its absence for a regression.
    """
    from multivac_rsi import run_takeover

    config, order, run_from_config = _launch_with_fake_assembly(tmp_path, monkeypatch, fail=True)
    with pytest.raises(ValueError, match="this assembly refused"):
        run_from_config(config)
    assert order == ["claim", "beat", "assemble"]
    # Given back, and demonstrably takeable: the next controller is not refused
    # by a record whose process has gone.
    assert run_takeover.owner_verdict(config.run_dir)["reason"] == "released"
    assert run_takeover.claim_ownership(config.run_dir)["pid"] == os.getpid()
    assert not (config.run_dir / "control" / "runtime_failure.json").exists(), (
        "if this starts existing, the report gate has changed and this test's "
        "second half is the place to say so")


def test_the_controller_that_loses_the_claim_assembles_nothing(tmp_path, monkeypatch):
    """Two launches on one directory: the loser must leave no trace at all."""
    from multivac_rsi.run_takeover import OwnershipRefused, claim_ownership

    config, order, run_from_config = _launch_with_fake_assembly(tmp_path, monkeypatch)
    (config.run_dir / "control").mkdir(parents=True, exist_ok=True)
    claim_ownership(config.run_dir)          # somebody else got there first
    with pytest.raises(OwnershipRefused):
        run_from_config(config)
    assert order == ["claim"], "the loser got no further than the claim"
    assert not (config.run_dir / ASSEMBLY_DIR).exists()


# --------------------------------------------------------------- the one lock
def test_a_second_launch_in_the_same_directory_does_not_resolve_again(tmp_path):
    first = ScriptedDaemon(data_root=tmp_path)
    config = make_config(tmp_path, training=training_section(assemble_block()))
    assemble_run_images(config, assembler=assembler_for(first), environ={})
    second = ScriptedDaemon(data_root=tmp_path, present=(BASE, BUILT))
    resolved, _ = assemble_run_images(config, assembler=assembler_for(second), environ={})
    assert not second.argv_for("--dry-run")
    assert resolved.framework_images["images"][0]["build"] == "recorded"
    assert resolved.training["adapter_config"]["version"] == "1.4.0"


def test_a_changed_request_refuses_rather_than_resolving_again(tmp_path):
    daemon = ScriptedDaemon(data_root=tmp_path)
    config = make_config(tmp_path, training=training_section(assemble_block()))
    assemble_run_images(config, assembler=assembler_for(daemon), environ={})
    changed = make_config(tmp_path, training=training_section(
        assemble_block(packages={"demo": "latest", "torch": "keep", "peft": "0.21.2"})))
    with pytest.raises(ValueError, match="already resolved .* from a different assemble block"):
        assemble_run_images(changed, assembler=assembler_for(ScriptedDaemon(data_root=tmp_path)),
                            environ={})


def test_a_chain_generation_shares_the_chain_s_directory(tmp_path):
    from multivac_rsi.self_iteration import GENERATIONS_DIR
    generation = tmp_path / "run" / GENERATIONS_DIR / "gen3"
    generation.mkdir(parents=True)
    config = FakeConfig(run_dir=generation, source_path=tmp_path / "run.json")
    assert assembly_root(config) == tmp_path / "run" / ASSEMBLY_DIR


# ------------------------------------------------------------------ the disk
def test_the_disk_gate_refuses_before_building(tmp_path, monkeypatch):
    daemon = ScriptedDaemon(data_root=tmp_path)
    assembler = assembler_for(daemon)
    monkeypatch.setattr(assembler, "free_bytes", lambda root: 1024 * 1024)
    config = make_config(tmp_path, training=training_section(assemble_block()))
    with pytest.raises(ValueError, match="Refused before building"):
        assemble_run_images(config, assembler=assembler, environ={})
    assert not daemon.subcommand("build")


def test_an_unreadable_data_directory_is_reported_rather_than_guessed(tmp_path, monkeypatch):
    daemon = ScriptedDaemon(data_root=tmp_path)
    assembler = assembler_for(daemon)
    monkeypatch.setattr(assembler, "free_bytes", lambda root: None)
    config = make_config(tmp_path, training=training_section(assemble_block()))
    resolved, _ = assemble_run_images(config, assembler=assembler, environ={})
    assert resolved.framework_images["images"][0]["disk"]["checked"] is False


# ---------------------------------------------------------------- the daemon
def test_an_image_built_on_another_daemon_is_refused_before_any_lease():
    receipt = {"schema_version": 1, "images": [
        {"role": "train", "adapter": "trl", "image": BUILT, "source": SOURCE_LOCAL_BUILD,
         "daemon_id": "another-daemon", "packages": {"demo": "1.4.0"}, "version_package": "demo"}]}
    daemon = ScriptedDaemon(data_root=Path("/tmp"))
    with pytest.raises(ValueError, match="built on another Docker daemon"):
        verify_unpushed_daemon(receipt, docker_command=("docker",), run=daemon)


def test_the_same_daemon_passes():
    receipt = {"schema_version": 1, "images": [
        {"role": "train", "adapter": "trl", "image": BUILT, "source": SOURCE_LOCAL_BUILD,
         "daemon_id": DAEMON, "packages": {"demo": "1.4.0"}, "version_package": "demo"}]}
    daemon = ScriptedDaemon(data_root=Path("/tmp"))
    assert verify_unpushed_daemon(receipt, docker_command=("docker",), run=daemon) == {
        "daemon_id": DAEMON, "verified": ["train/trl"]}


def test_a_receipt_may_name_an_unpushed_image_by_its_config_digest():
    receipt = {"schema_version": 1, "images": [
        {"role": "train", "adapter": "trl", "image": BUILT, "source": SOURCE_LOCAL_BUILD,
         "python": "/usr/bin/python3", "packages": {"demo": "1.4.0"}, "version_package": "demo"}]}
    training = {"adapter_config": {"adapter": "trl", "python": "/usr/bin/python3",
                                   "version": "1.4.0", "lease": {"image": BUILT}}}
    verify_run_images(receipt, training=training, inference={}, evaluation=None)


def test_a_pushed_receipt_still_needs_a_registry_digest():
    receipt = {"schema_version": 1, "images": [
        {"role": "train", "adapter": "trl", "image": BUILT, "source": "built_and_pushed",
         "python": "/usr/bin/python3", "packages": {"demo": "1.4.0"}, "version_package": "demo"}]}
    with pytest.raises(ValueError, match="receipt identity is invalid"):
        verify_run_images(receipt, training={}, inference={}, evaluation=None)


# ------------------------------------------------------------- the inventory
def test_the_inventory_lists_and_removes_nothing(tmp_path):
    runs = tmp_path / "runs"
    (runs / "run-a" / ASSEMBLY_DIR).mkdir(parents=True)
    (runs / "run-a" / ASSEMBLY_DIR / "receipt.json").write_text(
        json.dumps({"images": [{"image": BUILT}]}), encoding="utf-8")

    def daemon(argv, **kwargs):
        text = " ".join(argv)
        if "info" in argv:
            return subprocess.CompletedProcess([], 0, "%s|%s|26.1.3\n" % (DAEMON, tmp_path), "")
        if argv[1:3] == ["image", "ls"]:
            return subprocess.CompletedProcess([], 0, json.dumps(
                {"ID": BUILT, "Repository": "multivac-rsi-assembled", "Tag": "train-trl-abc",
                 "Size": "2.1GB", "CreatedAt": "2026-11-19 10:00:00 +0800"}) + "\n", "")
        if argv[1:3] == ["image", "inspect"]:
            return subprocess.CompletedProcess([], 0, json.dumps(
                {"multivac-rsi.assembly.key": "abc", "multivac-rsi.assembly.lock": "def"}) + "\n", "")
        if argv[1] == "ps":
            return subprocess.CompletedProcess([], 0, "\n", "")
        raise AssertionError("unscripted: " + text)

    inventory = cache_inventory(("docker",), runs_root=runs, run=daemon)
    row, = inventory["images"]
    assert row["image"] == BUILT and row["named_by_a_run"] is True
    assert row["used_by_container"] is False
    assert inventory["removal_is_a_human_decision"] is True


# ------------------------------------------------------------------ the push
def push_block(**overrides) -> dict:
    return assemble_block(push={"repository": REPOSITORY}, **overrides)


def test_a_push_repository_carries_no_tag_and_no_digest():
    assert PushSpec.from_config({"repository": REPOSITORY}).repository == REPOSITORY
    for bad in (REPOSITORY + ":a-tag", REPOSITORY + "@sha256:" + "9" * 64, "no-slash"):
        with pytest.raises(ValueError, match="repository"):
            PushSpec.from_config({"repository": bad})
    with pytest.raises(ValueError, match="one repository and nothing else"):
        PushSpec.from_config({"repository": REPOSITORY, "tag": "mine"})


def test_push_is_off_unless_the_block_asks_for_it(tmp_path):
    daemon = ScriptedDaemon(data_root=tmp_path)
    config = make_config(tmp_path, training=training_section(assemble_block()))
    resolved, _ = assemble_run_images(config, assembler=assembler_for(daemon), environ={})
    assert resolved.framework_images["images"][0]["source"] == SOURCE_LOCAL_BUILD
    assert daemon.pushed == []


def test_a_pushed_image_is_named_by_the_digest_the_registry_answered_with(tmp_path):
    daemon = ScriptedDaemon(data_root=tmp_path)
    config = make_config(tmp_path, training=training_section(push_block()))
    resolved, _ = assemble_run_images(config, assembler=assembler_for(daemon), environ={})
    item, = resolved.framework_images["images"]
    assert item["source"] == SOURCE_ASSEMBLED_PUSHED
    assert item["image"] == PUSHED_DIGEST            # the lease pulls this
    assert item["local_image_id"] == BUILT           # and this is what was built
    assert item["pushed"]["digest"] == PUSHED_DIGEST
    assert item["pushed"]["readback_probe"] == "ok"
    assert item["pushed"]["repository"] == REPOSITORY
    assert resolved.training["adapter_config"]["lease"]["image"] == PUSHED_DIGEST
    # A digest-named image is what a prebuilt run holds, so the same check passes.
    verify_run_images(resolved.framework_images, training=resolved.training,
                      inference={}, evaluation=None)


def test_the_tag_carries_the_assembly_key_and_the_day(tmp_path):
    import time
    daemon = ScriptedDaemon(data_root=tmp_path)
    config = make_config(tmp_path, training=training_section(push_block()))
    resolved, _ = assemble_run_images(config, assembler=assembler_for(daemon), environ={})
    item, = resolved.framework_images["images"]
    tag = item["pushed"]["tag"]
    assert tag.startswith("multivac-rsi-train-trl-" + time.strftime("%Y%m%d", time.gmtime()))
    assert tag.endswith(item["assembly_key"][:12])
    assert daemon.pushed == [REPOSITORY + ":" + tag]


def test_a_tag_holding_this_very_build_is_reused_rather_than_refused(tmp_path):
    """A layered run, or several child runs within a minute, reach this.

    Same assembly key, same day: the tag in the registry is this build. It is
    pulled, its own assembly key read off the image and probed like a fresh
    push, and then reused. Refusing meant every run after the first could not
    start, which on a platform judged by whether a run can finish is worse
    than the duplicate push it prevented. Nothing here moves a tag.
    """
    first = ScriptedDaemon(data_root=tmp_path)
    config = make_config(tmp_path, training=training_section(push_block()))
    resolved, _ = assemble_run_images(config, assembler=assembler_for(first), environ={})
    item = resolved.framework_images["images"][0]
    taken = REPOSITORY + ":" + item["pushed"]["tag"]
    assert item["pushed"]["reused_existing_tag"] is False

    (tmp_path / "second").mkdir(parents=True, exist_ok=True)
    elsewhere = make_config(tmp_path / "second", training=training_section(push_block()))
    second = ScriptedDaemon(data_root=tmp_path, registry_tags=(taken,),
                            remote_key=item["assembly_key"])
    again, _ = assemble_run_images(elsewhere, assembler=assembler_for(second), environ={})
    reused = again.framework_images["images"][0]
    assert reused["pushed"]["reused_existing_tag"] is True
    assert reused["pushed"]["digest"] == item["pushed"]["digest"]
    assert reused["image"] == item["pushed"]["digest"]
    # Reused, not re-pushed, and pulled and probed before it was accepted.
    assert second.pushed == []
    assert second.subcommand("pull"), "the existing tag was accepted without being pulled"
    assert reused["pushed"]["readback_probe"] == "ok"


def test_a_tag_that_is_somebody_else_s_is_still_refused(tmp_path):
    """Twelve hex characters of an assembly key can collide, and a repository
    is shared: a tag whose image was built from different inputs is not this
    build, so it is refused instead of named in a lease."""
    first = ScriptedDaemon(data_root=tmp_path)
    config = make_config(tmp_path, training=training_section(push_block()))
    resolved, _ = assemble_run_images(config, assembler=assembler_for(first), environ={})
    taken = REPOSITORY + ":" + resolved.framework_images["images"][0]["pushed"]["tag"]
    (tmp_path / "second").mkdir(parents=True, exist_ok=True)
    elsewhere = make_config(tmp_path / "second", training=training_section(push_block()))
    second = ScriptedDaemon(data_root=tmp_path, registry_tags=(taken,), remote_key="d" * 64)
    with pytest.raises(ValueError, match="it is not this build"):
        assemble_run_images(elsewhere, assembler=assembler_for(second), environ={})
    assert second.pushed == []

    # And a tag carrying no key at all is not this build either.
    (tmp_path / "third").mkdir(parents=True, exist_ok=True)
    third_config = make_config(tmp_path / "third", training=training_section(push_block()))
    third = ScriptedDaemon(data_root=tmp_path, registry_tags=(taken,), remote_key=None)
    with pytest.raises(ValueError, match="carries assembly key none"):
        assemble_run_images(third_config, assembler=assembler_for(third), environ={})


def test_the_push_happens_after_the_probe_and_the_smoke(tmp_path):
    source = tmp_path / "one_step.py"
    source.write_text("print('one step')\n", encoding="utf-8")
    block = push_block(smoke={"command": ["/usr/bin/python3", SMOKE_MOUNT + "/one_step.py"],
                              "files": {"one_step.py": "one_step.py"}})
    daemon = ScriptedDaemon(data_root=tmp_path)
    config = make_config(tmp_path, training=training_section(block))
    assemble_run_images(config, assembler=assembler_for(daemon), environ={})
    order = [index for index, argv in enumerate(daemon.calls)]
    smoke = max(index for index, argv in enumerate(daemon.calls) if SMOKE_MOUNT in " ".join(argv))
    pushed = min(index for index, argv in enumerate(daemon.calls) if argv[1] == "push")
    probe = min(index for index, argv in enumerate(daemon.calls)
                if "importlib.metadata" in " ".join(argv) and "out = {}" not in " ".join(argv))
    assert probe < smoke < pushed, order[:0] or (probe, smoke, pushed)


def test_a_smoke_that_fails_is_never_pushed(tmp_path):
    source = tmp_path / "one_step.py"
    source.write_text("raise SystemExit(1)\n", encoding="utf-8")
    block = push_block(smoke={"command": ["/usr/bin/python3", SMOKE_MOUNT + "/one_step.py"],
                              "files": {"one_step.py": "one_step.py"}})
    daemon = ScriptedDaemon(data_root=tmp_path, smoke_exit=1)
    config = make_config(tmp_path, training=training_section(block))
    with pytest.raises(RuntimeError, match="image operation failed"):
        assemble_run_images(config, assembler=assembler_for(daemon), environ={})
    assert daemon.pushed == []


def test_a_push_with_no_digest_to_read_back_is_refused(tmp_path):
    daemon = ScriptedDaemon(data_root=tmp_path, repo_digests=[])
    config = make_config(tmp_path, training=training_section(push_block()))
    with pytest.raises(RuntimeError, match="no single immutable registry digest"):
        assemble_run_images(config, assembler=assembler_for(daemon), environ={})


def test_a_digest_under_another_repository_is_not_the_one_that_was_pushed(tmp_path):
    daemon = ScriptedDaemon(data_root=tmp_path,
                            repo_digests=["registry.example/someone/else@sha256:" + "8" * 64])
    config = make_config(tmp_path, training=training_section(push_block()))
    with pytest.raises(RuntimeError, match="no single immutable registry digest"):
        assemble_run_images(config, assembler=assembler_for(daemon), environ={})


def test_a_recorded_pushed_image_is_probed_and_never_pushed_again(tmp_path):
    first = ScriptedDaemon(data_root=tmp_path)
    config = make_config(tmp_path, training=training_section(push_block()))
    assemble_run_images(config, assembler=assembler_for(first), environ={})
    second = ScriptedDaemon(data_root=tmp_path, present=())
    resolved, _ = assemble_run_images(config, assembler=assembler_for(second), environ={})
    assert second.pushed == [] and not second.subcommand("build")
    assert not second.argv_for("--dry-run")
    assert resolved.framework_images["images"][0]["image"] == PUSHED_DIGEST
    # The digest is probed, because a receipt says what was pushed and not what
    # the registry answers with now.
    assert second.argv_for("importlib.metadata")


# --------------------------------------------------- the pushed path and GPUs
def test_a_scheduler_backend_may_use_an_image_this_run_will_push(tmp_path):
    config = make_config(tmp_path, training=training_section(push_block()), backend="rjob")
    found = check_image_endpoints(config, environ={})
    assert found["pushed_images"] == ["train/trl"] and found["unpushed_images"] == []


def test_one_unpushed_image_still_binds_the_whole_run_to_its_daemon(tmp_path):
    section = training_section(push_block())
    section["alternative_adapters"] = [{"adapter_config": {
        "adapter": "ms_swift", "python": "/usr/bin/python3",
        "lease": {"image": {"assemble": assemble_block()}, "gpu": 0}}}]
    config = make_config(tmp_path, training=section, backend="rjob")
    with pytest.raises(LaunchRefusal, match="train/ms_swift"):
        check_image_endpoints(config, environ={})


def test_the_refusal_offers_a_push_repository_as_the_way_out(tmp_path):
    config = make_config(tmp_path, training=training_section(assemble_block()), backend="rjob")
    with pytest.raises(LaunchRefusal, match="give those assemble blocks a push repository"):
        check_image_endpoints(config, environ={})


def test_the_inventory_marks_a_local_copy_whose_bytes_are_in_a_registry(tmp_path):
    runs = tmp_path / "runs"
    (runs / "run-a" / ASSEMBLY_DIR).mkdir(parents=True)
    (runs / "run-a" / ASSEMBLY_DIR / "receipt.json").write_text(json.dumps(
        {"images": [{"image": PUSHED_DIGEST, "local_image_id": BUILT,
                     "pushed": {"digest": PUSHED_DIGEST}}]}), encoding="utf-8")

    def daemon(argv, **kwargs):
        if "info" in argv:
            return subprocess.CompletedProcess([], 0, "%s|%s|26.1.3\n" % (DAEMON, tmp_path), "")
        if argv[1:3] == ["image", "ls"]:
            return subprocess.CompletedProcess([], 0, json.dumps(
                {"ID": BUILT, "Repository": "multivac-rsi-assembled", "Tag": "train-trl-abc",
                 "Size": "2.1GB", "CreatedAt": "2026-11-19 10:00:00 +0800"}) + "\n", "")
        if argv[1:3] == ["image", "inspect"]:
            return subprocess.CompletedProcess([], 0, json.dumps(
                {"multivac-rsi.assembly.key": "abc"}) + "\n", "")
        if argv[1] == "ps":
            return subprocess.CompletedProcess([], 0, "\n", "")
        raise AssertionError("unscripted: " + " ".join(argv))

    inventory = cache_inventory(("docker",), runs_root=runs, run=daemon)
    row, = inventory["images"]
    assert row["pushed_as"] == PUSHED_DIGEST and row["named_by_a_run"] is True


# --------------------------------------------------- where latest comes from
PIP_LIST = """global.timeout='60'
global.index-url='http://mirror.example/simple/'
global.extra-index-url='http://extra.example/simple'
global.trusted-host='mirror.example extra.example'
"""

PIP_DEBUG = """env_var:
env:
global:
  /etc/xdg/pip/pip.conf, exists: False
  /etc/pip.conf, exists: True
    global.timeout: 60
    global.index-url: http://mirror.example/simple/
    global.extra-index-url: http://extra.example/simple
    global.trusted-host: mirror.example extra.example
site:
  /usr/pip.conf, exists: False
user:
  /home/someone/.config/pip/pip.conf, exists: False
"""


def test_a_block_that_does_not_say_where_latest_is_asked_is_refused(tmp_path):
    """There is no default, and the refusal is the instruction."""
    block = assemble_block()
    del block["pypi_source"]
    with pytest.raises(ValueError) as refusal:
        AssembleImageSpec.from_config(block, role="train", adapter="trl", root=tmp_path)
    message = str(refusal.value)
    # Both ways out, and where the address goes, named to a first-time reader.
    assert "{site:pypi_index_url}" in message
    assert '"host"' in message
    assert "values" in message
    assert PYPI_SOURCES == ("configured", "host")


def test_an_index_that_is_not_an_index_is_refused(tmp_path):
    for bad in ["whatever", {}, {"index_url": "mirror.example"}, {"index_url": INDEX, "x": 1}]:
        with pytest.raises(ValueError, match="pypi_source"):
            AssembleImageSpec.from_config(assemble_block(pypi_source=bad),
                                          role="train", adapter="trl", root=tmp_path)


def test_the_plural_keys_are_space_separated_strings_as_a_site_value_holds_them():
    """``values`` holds strings, and pip takes a space-separated list already."""
    source = PypiSource.from_config({"index_url": INDEX,
                                     "extra_index_urls": "http://a.example/s http://b.example/s",
                                     "trusted_hosts": "a.example b.example:8080"})
    assert source.extra_index_urls == ("http://a.example/s", "http://b.example/s")
    assert source.trusted_hosts == ("a.example", "b.example:8080")
    # A JSON list is the format this deliberately does not invent.
    with pytest.raises(ValueError, match="space-separated"):
        PypiSource.from_config({"index_url": INDEX, "extra_index_urls": ["http://a.example/s"]})


def test_the_address_arrives_through_the_ordinary_site_value_binding(tmp_path):
    """No read function of its own: the index is a ``{site:NAME}`` like any other.

    This is the whole configuration path -- what a launch binds before it ever
    reaches the assembling code -- so the site profile needs no field for it and
    a run holding older code is not refused by its presence.
    """
    from multivac_rsi.site_profile import bind_values

    site = {"values": {"pypi_index_url": INDEX,
                       "pypi_extra_index_urls": "http://a.example/s http://b.example/s",
                       "pypi_trusted_hosts": "index.example a.example"}}
    written = {"index_url": "{site:pypi_index_url}",
               "extra_index_urls": "{site:pypi_extra_index_urls}",
               "trusted_hosts": "{site:pypi_trusted_hosts}"}
    bound = json.loads(bind_values(json.dumps(assemble_block(pypi_source=written)), site))
    spec = AssembleImageSpec.from_config(bound, role="train", adapter="trl", root=tmp_path)
    assert spec.pypi_source == PypiSource("configured", INDEX,
                                          ("http://a.example/s", "http://b.example/s"),
                                          ("index.example", "a.example"))


def test_a_missing_site_value_is_refused_by_the_binding_and_names_it():
    from multivac_rsi.site_profile import bind_values

    with pytest.raises(ValueError, match=r"values.pypi_index_url"):
        bind_values(json.dumps({"index_url": "{site:pypi_index_url}"}), {"values": {}})


def test_the_receipt_records_the_whole_resolution_not_only_the_versions(tmp_path):
    """What ``latest`` became includes the pins nobody asked for by name."""
    daemon = ScriptedDaemon(data_root=tmp_path, resolved=("demo", "1.4.0"))
    config = make_config(tmp_path, training=training_section(assemble_block()))
    resolved, assembly = assemble_run_images(config, assembler=assembler_for(daemon), environ={})
    item, = resolved.framework_images["images"]
    # The requested packages and their answers.
    assert item["requested_packages"] == {"demo": "latest", "torch": "keep"}
    assert item["packages"] == {"demo": "1.4.0", "torch": "2.9.1"}
    # And everything else the resolver chose, held by the base image, or
    # constraining the answer -- so the receipt alone says what was installed.
    assert item["install_set"] == {"demo": "1.4.0"}
    assert item["kept_from_base"] == {"torch": "2.9.1"}
    assert len(item["constraints_sha256"]) == 64
    assert item["proxied_egress"] is False
    assert item["lock_sha256"]
    # The lock itself stays on disk, named by the receipt and hashed in it.
    lock = Path(assembly["root"]) / item["resolution_dir"] / "requirements.lock"
    assert lock.is_file()


def _launcher():
    """scripts/launch_example.py, loaded the way tests/test_launch_example.py loads it."""
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("launch_example", root / "scripts/launch_example.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("fragment", ["training_trl_assembled", "training_trl_assembled_pushed"])
def test_a_shipped_assemble_fragment_survives_the_launcher_s_own_path(tmp_path, fragment):
    """The published fragments have to work where a launch actually puts them.

    This drives the launcher's own derivation -- site binding, {config_dir}
    expansion, the merge patch -- and then loads the configuration from a
    staging directory beside the records, which is where
    ``scripts/launch_example.py`` writes it and runs the controller. The
    earlier version of this test called ``from_config`` directly and so
    asserted nothing about either step; both of the things it was named for
    were broken in the real path while it passed:

    * a merge patch does not drop the base example's ``version``, and an
      assembled adapter_config may not state one, so the merged configuration
      was refused;
    * relative file paths resolved against that staging directory, so every
      block with ``constraints`` or ``smoke.files`` was unlaunchable.
    """
    launcher = _launcher()
    root = Path(__file__).resolve().parents[1]
    site = json.loads((root / "examples/sites/example.json").read_text(encoding="utf-8"))
    site = {**site, "runs_root": str(tmp_path / "runs"), "records_root": str(tmp_path / "records"),
            "snapshots_root": str(tmp_path / "snapshots"), "tmp_root": str(tmp_path / "tmp")}
    derived = launcher.derive_launch(site, root, "aisle_color_001_self_weights", "r-frag",
                                     patches=[fragment])
    # Written where the launcher writes it: beside the records, not beside the
    # example, and the controller is started there.
    staging = tmp_path / "records" / ".checking-r-frag"
    staging.mkdir(parents=True)
    (staging / "launch.json").write_text(json.dumps(derived, indent=2) + "\n", encoding="utf-8")

    from multivac_rsi.run_config import RunConfig

    config = RunConfig.load(staging / "launch.json")
    specs = extract_image_assembly(config)
    (key, spec), = specs.items()
    assert key == ("train", "trl")
    # The constraints file and the smoke file were both read, from the snapshot.
    assert spec.constraints is not None and spec.constraints.is_file()
    assert spec.smoke is not None and spec.smoke.files
    for source in spec.smoke.files.values():
        assert source.is_file()
    # And the request hashes their contents, so the receipt does not depend on
    # the files still being there afterwards.
    assert spec.request_sha256()
    if fragment.endswith("_pushed"):
        assert spec.push is not None


def test_the_launcher_hands_the_controller_the_profile_it_was_given(tmp_path, monkeypatch):
    """Otherwise the controller re-discovers its machine's own profile.

    A run launched with --site against another deployment's profile would
    resolve framework packages through that other deployment's egress proxy.
    """
    from multivac_rsi.site_profile import PROFILE_ENV

    # The controller inherits the launcher's environment, so a machine that names
    # its profile with this variable would fail the last assertion for no fault of
    # the launcher's.
    monkeypatch.delenv(PROFILE_ENV, raising=False)
    launcher = _launcher()
    root = Path(__file__).resolve().parents[1]
    site = {"records_root": str(tmp_path), "tmp_root": str(tmp_path / "tmp"), "no_proxy": []}
    profile = tmp_path / "somewhere" / "site.json"
    profile.parent.mkdir()
    profile.write_text("{}", encoding="utf-8")
    assert launcher.controller_env(site, root, "r-1", profile)[PROFILE_ENV] == str(profile)
    # Not set when no profile was named, so nothing claims one that was not used.
    assert PROFILE_ENV not in launcher.controller_env({**site}, root, "r-2")


def test_a_gate_that_could_never_refuse_is_refused_instead(tmp_path):
    """min_free_gb: 0 with a small wheelhouse makes "free >= 0" the whole check."""
    with pytest.raises(ValueError, match="at least 1"):
        AssembleImageSpec.from_config(assemble_block(disk={"min_free_gb": 0}),
                                      role="train", adapter="trl", root=tmp_path)


def test_the_two_modes_are_decided_by_the_named_constant():
    """PYPI_SOURCES is what rejects a third mode, not just documentation."""
    for mode in PYPI_SOURCES:
        PypiSource(mode, INDEX if mode == "configured" else "")
    # "site" was the earlier spelling and is not a mode any more.
    with pytest.raises(ValueError, match="one of configured, host"):
        PypiSource("site", INDEX)
    # And the two forms cannot be mixed up: configured carries the index, host none.
    with pytest.raises(ValueError, match="configured pypi source carries the index"):
        PypiSource("configured")
    with pytest.raises(ValueError, match="configured pypi source carries the index"):
        PypiSource("host", INDEX)


def test_a_required_field_has_no_default_to_skip(tmp_path):
    """Constructed directly, a spec cannot be built without its pypi source."""
    with pytest.raises(TypeError, match="pypi_source"):
        AssembleImageSpec(role="train", adapter="trl", base_image=BASE,
                          python="/usr/bin/python3", version_package="demo",
                          requested={"demo": "latest"})


def test_the_base_images_own_pip_configuration_is_switched_off(tmp_path):
    """A base image's /etc/pip.conf could add an index nobody named."""
    daemon = ScriptedDaemon(data_root=tmp_path)
    config = make_config(tmp_path, training=training_section(assemble_block()))
    assemble_run_images(config, assembler=assembler_for(daemon), environ={})
    resolving = [argv for argv in daemon.calls if "--dry-run" in argv]
    assert resolving, "nothing resolved"
    for argv in resolving:
        assert "PIP_CONFIG_FILE=/dev/null" in argv
        assert "PIP_INDEX_URL=" + INDEX in argv


def test_the_push_records_the_tag_it_actually_pushed(tmp_path, monkeypatch):
    """A push that crosses midnight UTC must not record tomorrow's tag.

    The day was computed afresh on every call, so a push started at 23:59:50
    and recorded after midnight named a tag the registry does not hold.
    """
    import multivac_rsi.image_assembly as module

    days = iter(["20261119", "20261120", "20261120", "20261120"])
    monkeypatch.setattr(module, "utc_day", lambda: next(days))
    daemon = ScriptedDaemon(data_root=tmp_path)
    block = assemble_block(push={"repository": REPOSITORY})
    config = make_config(tmp_path, training=training_section(block))
    resolved, _ = assemble_run_images(config, assembler=assembler_for(daemon), environ={})
    pushed = resolved.framework_images["images"][0]["pushed"]
    assert pushed["tag"].endswith("-20261119-" + pushed["tag"].rsplit("-", 1)[1])
    assert pushed["reference"] == REPOSITORY + ":" + pushed["tag"]
    assert daemon.pushed == [pushed["reference"]]


def test_the_receipt_says_how_close_the_disk_gate_came(tmp_path):
    """Passing is not the same as having been tested near the limit."""
    daemon = ScriptedDaemon(data_root=tmp_path)
    config = make_config(tmp_path, training=training_section(assemble_block()))
    resolved, _ = assemble_run_images(config, assembler=assembler_for(daemon), environ={})
    disk = resolved.framework_images["images"][0]["disk"]
    assert disk["checked"] is True
    assert disk["headroom"] == round(disk["free_bytes"] / disk["required_bytes"], 2)


def test_the_source_is_part_of_what_a_resume_compares(tmp_path):
    def spec(**overrides):
        return AssembleImageSpec.from_config(assemble_block(**overrides), role="train",
                                             adapter="trl", root=tmp_path)

    configured = spec()
    assert configured.request_sha256() != spec(pypi_source="host").request_sha256()
    # Another index is another answer to "what is the latest release".
    assert configured.request_sha256() != spec(
        pypi_source={"index_url": "http://other.example/simple/"}).request_sha256()
    # The machine's own configuration is recorded, not compared: a run resolves
    # once, so a changed /etc/pip.conf is not a reason to refuse a resume.
    assert spec(pypi_source="host").pypi_source.request() == {"mode": "host"}


def test_one_run_resolves_from_one_source(tmp_path):
    section = training_section(assemble_block())
    section["alternative_adapters"] = [{"adapter_config": {
        "adapter": "ms_swift", "python": "/usr/bin/python3",
        "lease": {"image": {"assemble": assemble_block(pypi_source="host")}, "gpu": 0}}}]
    config = make_config(tmp_path, training=section)
    with pytest.raises(ValueError, match="disagree about where latest is asked"):
        assemble_run_images(config, environ={})


def test_two_configured_indexes_in_one_run_are_refused_too(tmp_path):
    section = training_section(assemble_block())
    section["alternative_adapters"] = [{"adapter_config": {
        "adapter": "ms_swift", "python": "/usr/bin/python3",
        "lease": {"image": {"assemble": assemble_block(
            pypi_source={"index_url": "http://other.example/simple/"})}, "gpu": 0}}}]
    config = make_config(tmp_path, training=section)
    with pytest.raises(ValueError, match="disagree about where latest is asked"):
        assemble_run_images(config, environ={})


def test_an_assembler_handed_no_index_says_so(tmp_path):
    """The injected-assembler seam: a caller that builds its own must give it one."""
    daemon = ScriptedDaemon(data_root=tmp_path)
    assembler = LocalImageAssembler(run=daemon, docker_command=("docker",), index={})
    config = make_config(tmp_path, training=training_section(assemble_block()))
    with pytest.raises(ValueError, match="no package index to resolve from"):
        assemble_run_images(config, assembler=assembler, environ={})


def test_the_profile_named_in_the_environment_is_the_one_read(tmp_path):
    """MULTIVAC_RSI_SITE_PROFILE is how a --site launch reaches the controller.

    Without it the controller re-discovered its own machine's default profile,
    so a run launched against another deployment's profile could resolve
    through that other deployment's proxy.
    """
    from multivac_rsi.image_assembly import _load_site
    from multivac_rsi.site_profile import PROFILE_ENV

    profile = tmp_path / "named" / "site.json"
    profile.parent.mkdir()
    profile.write_text(json.dumps({
        "schema_version": "multivac_rsi.site.v1", "control_host": "controller.invalid",
        "snapshots_root": "/srv/s", "runs_root": "/srv/r", "records_root": "/srv/rec",
        "python": "/usr/bin/python3", "tmp_root": "/tmp",
        "egress_proxy": "http://proxy.invalid:3128", "no_proxy": ["10.0.0.2"]}),
        encoding="utf-8")
    loaded = _load_site(None, None, {PROFILE_ENV: str(profile)})
    assert loaded["egress_proxy"] == "http://proxy.invalid:3128"
    assert list(loaded["no_proxy"]) == ["10.0.0.2"]


def test_a_profile_that_will_not_load_is_refused_not_skipped(tmp_path):
    """Skipping it made the proxy quietly "none" and resolved direct."""
    from multivac_rsi.image_assembly import _load_site
    from multivac_rsi.site_profile import PROFILE_ENV

    broken = tmp_path / "broken.json"
    broken.write_text('{"schema_version": "multivac_rsi.site.v1", "surprise": 1}', encoding="utf-8")
    with pytest.raises(ValueError, match="could not be read"):
        _load_site(None, None, {PROFILE_ENV: str(broken)})


def test_no_site_profile_is_needed_for_a_configured_index(tmp_path):
    """Nothing here reads a profile for the index any more.

    A profile is still where an egress proxy comes from, so a deployment that
    has one keeps it; a machine without one resolves directly instead of being
    refused, which is what the old site mode did.
    """
    from multivac_rsi.image_assembly import _load_site

    spec = AssembleImageSpec.from_config(assemble_block(), role="train", adapter="trl",
                                         root=tmp_path)
    assert spec.pypi_source.options({}) == {"mode": "configured", "index_url": INDEX,
                                            "extra_index_urls": (), "trusted_hosts": ()}
    assert _load_site({}, None) == {}


def test_the_machine_s_pip_is_read_rather_than_inferred():
    found = parse_pip_configuration(PIP_LIST, PIP_DEBUG,
                                    {"no_proxy": "localhost,.example,10.0.0.0/8"})
    assert found["mode"] == "host"
    assert found["index_url"] == "http://mirror.example/simple/"
    assert found["extra_index_urls"] == ("http://extra.example/simple",)
    assert found["trusted_hosts"] == ("mirror.example", "extra.example")
    # Which file said so, so a receipt can record it.
    assert found["config_files"] == ("/etc/pip.conf",)
    # The machine's own proxy exclusions, not a guess from trusted-host.
    assert found["no_proxy"] == ("localhost", ".example", "10.0.0.0/8")


def test_an_environment_variable_beats_the_file_and_is_recorded_as_such():
    """pip puts PIP_* above every configuration file, so the receipt must too.

    Measured on this host: with PIP_INDEX_URL exported, ``pip config list``
    reports ``:env:.index-url`` next to ``global.index-url``. Reading only the
    file would record an index pip would not have used.
    """
    listed = (":env:.index-url='http://from-the-environment.example/simple/'\n"
              + PIP_LIST)
    debugged = PIP_DEBUG.replace("env_var:\n", "env_var:\n  PIP_INDEX_URL='x'\n")
    found = parse_pip_configuration(listed, debugged, {})
    assert found["index_url"] == "http://from-the-environment.example/simple/"
    assert found["sources"]["index_url"] == "environment"
    # Per option: this machine's extra index still comes from the file.
    assert found["sources"]["extra_index_urls"] == "file"
    # Names only: a PIP_* value can be the index itself, which is recorded as
    # index_url, and no other value of theirs belongs in a receipt.
    assert found["env_vars"] == ("PIP_INDEX_URL",)
    assert found["config_files"] == ("/etc/pip.conf",)


def test_an_index_from_nowhere_is_refused_rather_than_recorded():
    """The receipt's promise is which file -- or variable -- answered."""
    listed = "global.index-url='http://nowhere.example/simple/'\n"
    debugged = "env_var:\nenv:\nglobal:\nsite:\nuser:\n"
    with pytest.raises(ValueError, match="neither a configuration file nor a PIP_"):
        parse_pip_configuration(listed, debugged, {})


def test_the_file_sourced_index_says_it_came_from_a_file():
    found = parse_pip_configuration(PIP_LIST, PIP_DEBUG, {})
    assert found["sources"] == {"index_url": "file", "extra_index_urls": "file",
                                "trusted_hosts": "file"}
    assert found["env_vars"] == ()


def test_a_machine_whose_pip_names_no_index_is_refused():
    with pytest.raises(ValueError, match="names no index-url"):
        parse_pip_configuration("global.timeout='60'\n", PIP_DEBUG, {})


def test_the_receipt_records_where_latest_came_from(tmp_path):
    daemon = ScriptedDaemon(data_root=tmp_path)
    config = make_config(tmp_path, training=training_section(assemble_block()))
    resolved, _ = assemble_run_images(config, assembler=assembler_for(daemon), environ={})
    source = resolved.framework_images["images"][0]["pypi_source"]
    assert source["mode"] == "configured"
    assert source["index_url"] == "http://index.example/simple/"
    assert source["proxied_egress"] is False


def test_a_proxied_index_that_is_not_excluded_says_so_when_it_fails(tmp_path):
    """The measured first attempt: an internal mirror reached through the proxy."""

    class NoIndex(ScriptedDaemon):
        def _run(self, argv, text):
            if "--dry-run" in argv:
                return self._fail("ReadTimeoutError: proxy 10.0.0.1:3128 timed out")
            return super()._run(argv, text)

    daemon = NoIndex(data_root=tmp_path)
    assembler = LocalImageAssembler(run=daemon, docker_command=("docker",),
                                    proxy="http://proxy.example:3128", no_proxy=("other.example",),
                                    index={"index_url": "http://mirror.inside/simple/"})
    config = make_config(tmp_path, training=training_section(assemble_block()))
    with pytest.raises(RuntimeError, match="mirror.inside is not in its no_proxy"):
        assemble_run_images(config, assembler=assembler, environ={})


def test_an_index_that_is_excluded_gets_no_such_hint(tmp_path):
    class NoIndex(ScriptedDaemon):
        def _run(self, argv, text):
            if "--dry-run" in argv:
                return self._fail("ERROR: no matching distribution")
            return super()._run(argv, text)

    daemon = NoIndex(data_root=tmp_path)
    assembler = LocalImageAssembler(run=daemon, docker_command=("docker",),
                                    proxy="http://proxy.example:3128",
                                    no_proxy=(".inside",),
                                    index={"index_url": "http://mirror.inside/simple/"})
    config = make_config(tmp_path, training=training_section(assemble_block()))
    with pytest.raises(RuntimeError) as raised:
        assemble_run_images(config, assembler=assembler, environ={})
    assert "no_proxy" not in str(raised.value)
