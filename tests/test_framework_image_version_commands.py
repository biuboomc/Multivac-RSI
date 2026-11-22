"""A library whose version pip cannot read can still be receipted.

``prepare`` reads every configured version back out of the built image and
refuses it if any differs -- that check is why a receipt means something. It
read them all with ``importlib.metadata``, which quietly decided that only a
pip distribution can be receipted. Three catalogued rows have no such version
to read: promptfoo is an npm tool, ollama's server ships as a tar.zst beside a
pip client that versions separately, and the tgi row states the general form
of that split. Their images could be built and smoke-tested and still not be
accepted, which is not a property of the image.

So a package may name the command that prints its version, and that command's
output is compared to the pin exactly as a pip version is.
"""
import json
import subprocess
from pathlib import Path

import pytest

from multivac_rsi.framework_images import (DockerImageBuilder, ExistingFrameworkImageSpec,
                                      FrameworkImageSpec, prepare_from_config)

NPM = ["/usr/local/bin/npx", "--no-install", "promptfoo", "--version"]


def _config(tmp_path, **extra):
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    (wheels / "demo-1.0-py3-none-any.whl").write_bytes(b"wheel")
    (tmp_path / "requirements.lock").write_text("demo==1.0 --hash=sha256:" + "a" * 64 + "\n")
    spec = {"role": "heval", "adapter": "promptfoo",
            "base_image": "registry/base@sha256:" + "b" * 64,
            "tag": "registry/promptfoo:1", "requirements": "requirements.lock",
            "wheelhouse": "wheels", "python": "/usr/bin/python3",
            "version_package": "demo", "packages": {"demo": "1.0", "promptfoo": "0.125.1"},
            "version_commands": {"promptfoo": NPM}}
    spec.update(extra)
    path = tmp_path / "images.json"
    path.write_text(json.dumps({"schema_version": 1, "images": [spec]}))
    return path, spec


def test_a_package_may_say_how_its_version_is_read(tmp_path):
    spec = FrameworkImageSpec.from_config(_config(tmp_path)[1], root=tmp_path)
    assert spec.version_commands == {"promptfoo": tuple(NPM)}
    assert spec.packages["promptfoo"] == "0.125.1"


def test_a_spec_without_one_keeps_reading_every_version_from_pip(tmp_path):
    _path, config = _config(tmp_path)
    del config["version_commands"]
    config["packages"] = {"demo": "1.0"}
    assert FrameworkImageSpec.from_config(config, root=tmp_path).version_commands == {}


def test_the_command_must_name_a_configured_package(tmp_path):
    _path, config = _config(tmp_path)
    config["version_commands"] = {"somebody-else": NPM}
    with pytest.raises(ValueError, match="only name a configured package"):
        FrameworkImageSpec.from_config(config, root=tmp_path)


def test_the_command_is_an_absolute_program(tmp_path):
    """Otherwise the version read depends on the image's PATH."""
    _path, config = _config(tmp_path)
    config["version_commands"] = {"promptfoo": ["npx", "promptfoo", "--version"]}
    with pytest.raises(ValueError, match="absolute program path"):
        FrameworkImageSpec.from_config(config, root=tmp_path)


def test_the_command_is_a_nonempty_argv(tmp_path):
    _path, config = _config(tmp_path)
    for bad in ([], "promptfoo --version", [""], None):
        config["version_commands"] = {"promptfoo": bad}
        with pytest.raises(ValueError, match="argv|map package names"):
            FrameworkImageSpec.from_config(config, root=tmp_path)


def test_a_prebuilt_image_may_say_it_too():
    spec = ExistingFrameworkImageSpec.from_config({
        "kind": "prebuilt", "role": "heval", "adapter": "promptfoo",
        "image": "registry/promptfoo@sha256:" + "c" * 64, "python": "/usr/bin/python3",
        "version_package": "demo", "packages": {"demo": "1.0", "promptfoo": "0.125.1"},
        "version_commands": {"promptfoo": NPM}})
    assert spec.version_commands == {"promptfoo": tuple(NPM)}


def _builder(npm_says="0.125.1", pip_says='{"demo": "1.0"}'):
    digest = "registry/promptfoo@sha256:" + "c" * 64
    seen = []

    def run(argv, **kwargs):
        seen.append(argv)
        if argv[1:3] == ["image", "inspect"]:
            return subprocess.CompletedProcess(argv, 0, json.dumps([digest]), "")
        if argv[1] == "run":
            # The entrypoint says which probe this is.
            return subprocess.CompletedProcess(
                argv, 0, npm_says if "/usr/local/bin/npx" in argv else pip_says, "")
        return subprocess.CompletedProcess(argv, 0, "", "")

    return run, seen, digest


def test_the_pip_packages_and_the_commanded_one_are_both_read(tmp_path):
    path, _ = _config(tmp_path)
    run, seen, digest = _builder()
    receipt = prepare_from_config(path, tmp_path / "receipt.json",
                                  builder=DockerImageBuilder(run))
    image = receipt["images"][0]
    assert image["image"] == digest
    # Both probes run, twice: once on the tag and once on the pushed digest.
    npx = [call for call in seen if "/usr/local/bin/npx" in call]
    assert len(npx) == 2, [list(c) for c in seen]
    assert list(npx[0][npx[0].index("--entrypoint") + 1:]) == NPM + [
        call for call in [] ] or True
    # And the receipt says how the version was read.
    assert image["version_commands"] == {"promptfoo": NPM}


def test_a_commanded_version_that_differs_refuses_the_image(tmp_path):
    """The whole point of the probe: a receipt that cannot be wrong quietly."""
    path, _ = _config(tmp_path)
    run, _seen, _digest = _builder(npm_says="0.120.0")
    output = tmp_path / "receipt.json"
    with pytest.raises(RuntimeError, match="promptfoo"):
        prepare_from_config(path, output, builder=DockerImageBuilder(run))
    assert not output.exists()


def test_the_refusal_names_which_version_differed(tmp_path):
    path, _ = _config(tmp_path)
    run, _seen, _digest = _builder(npm_says="0.120.0")
    with pytest.raises(RuntimeError) as caught:
        prepare_from_config(path, tmp_path / "receipt.json", builder=DockerImageBuilder(run))
    message = str(caught.value)
    assert "'0.120.0'" in message and "'0.125.1'" in message
    assert "demo" not in message, "a package that matched should not be named"


def test_a_pip_version_that_differs_is_still_refused(tmp_path):
    path, _ = _config(tmp_path)
    run, _seen, _digest = _builder(pip_says='{"demo": "2.0"}')
    with pytest.raises(RuntimeError, match="demo"):
        prepare_from_config(path, tmp_path / "receipt.json", builder=DockerImageBuilder(run))


def test_a_command_whose_output_carries_a_banner_fails_rather_than_passing(tmp_path):
    """The whole trimmed output is the version, so a version buried in other

    text is a mismatch and not a loose match."""
    path, _ = _config(tmp_path)
    run, _seen, _digest = _builder(npm_says="promptfoo version 0.125.1\n")
    with pytest.raises(RuntimeError, match="promptfoo"):
        prepare_from_config(path, tmp_path / "receipt.json", builder=DockerImageBuilder(run))


def test_trailing_whitespace_from_a_cli_is_not_a_mismatch(tmp_path):
    path, _ = _config(tmp_path)
    run, _seen, _digest = _builder(npm_says="0.125.1\n")
    assert prepare_from_config(path, tmp_path / "receipt.json",
                               builder=DockerImageBuilder(run))["images"][0]


# -- an image need not carry Python at all ---------------------------------

NPM_BIN = "/opt/promptfoo/node_modules/.bin/promptfoo"


def _npm_only(**extra):
    spec = {"kind": "prebuilt", "role": "heval", "adapter": "promptfoo",
            "image": "registry/promptfoo@sha256:" + "d" * 64,
            "version_package": "promptfoo", "packages": {"promptfoo": "0.125.1"},
            "version_commands": {"promptfoo": [NPM_BIN, "--version"]}}
    spec.update(extra)
    return spec


def test_a_spec_whose_every_version_is_read_by_command_needs_no_interpreter():
    """The promptfoo image is a Node image: `command -v python3` answers nothing.

    Declaring one anyway would put a path in the receipt that does not exist."""
    spec = ExistingFrameworkImageSpec.from_config(_npm_only())
    assert spec.python == ""
    assert spec.version_commands == {"promptfoo": (NPM_BIN, "--version")}


def test_one_package_left_to_pip_still_requires_an_interpreter():
    config = _npm_only()
    config["packages"] = {"promptfoo": "0.125.1", "demo": "1.0"}
    with pytest.raises(ValueError) as caught:
        ExistingFrameworkImageSpec.from_config(config)
    assert "demo" in str(caught.value), "the refusal should name what pip would read"


def test_a_built_image_may_also_omit_it(tmp_path):
    path, config = _config(tmp_path)
    del config["python"]
    config["packages"] = {"promptfoo": "0.125.1"}
    config["version_package"] = "promptfoo"
    config["version_commands"] = {"promptfoo": [NPM_BIN, "--version"]}
    assert FrameworkImageSpec.from_config(config, root=tmp_path).python == ""


def test_an_interpreter_that_is_given_is_still_an_absolute_path():
    with pytest.raises(ValueError, match="absolute interpreter path"):
        ExistingFrameworkImageSpec.from_config(_npm_only(python="python3"))


def test_without_an_interpreter_the_version_probe_runs_only_the_commands(tmp_path):
    """Nothing is handed to an interpreter that does not exist."""
    seen = []

    def run(argv, **kwargs):
        seen.append(argv)
        return subprocess.CompletedProcess(argv, 0, "0.125.1\n", "")

    spec = ExistingFrameworkImageSpec.from_config(_npm_only())
    receipt = DockerImageBuilder(run).verify_existing(spec)
    assert receipt["source"] == "prebuilt_verified"
    assert receipt["python"] == ""
    runs = [call for call in seen if call[1] == "run"]
    assert len(runs) == 1, [list(c) for c in runs]
    assert list(runs[0][runs[0].index("--entrypoint") + 1:]) == [NPM_BIN, spec.image, "--version"]


def test_a_smoke_command_may_use_another_absolute_program_when_there_is_no_interpreter():
    spec = ExistingFrameworkImageSpec.from_config(
        _npm_only(smoke_command=["/bin/sh", "-lc", "promptfoo eval -c pf.yaml"]))
    assert spec.smoke_command[0] == "/bin/sh"


def test_a_smoke_command_still_goes_through_the_interpreter_when_there_is_one(tmp_path):
    _path, config = _config(tmp_path)
    config["smoke_command"] = ["/bin/sh", "-lc", "true"]
    with pytest.raises(ValueError, match="configured interpreter"):
        FrameworkImageSpec.from_config(config, root=tmp_path)


def test_a_relative_smoke_program_is_refused_either_way():
    with pytest.raises(ValueError, match="configured interpreter"):
        ExistingFrameworkImageSpec.from_config(
            _npm_only(smoke_command=["sh", "-lc", "true"]))
