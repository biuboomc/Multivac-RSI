import json
import subprocess
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from multivac_rsi.framework_images import (DockerImageBuilder, DockerWheelResolver, FrameworkImageSpec,
                                      WheelResolutionSpec, lock_wheelhouse, prepare_from_config, verify_run_images)


def _config(tmp_path):
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    (wheels / "demo-1.0-py3-none-any.whl").write_bytes(b"wheel")
    (tmp_path / "requirements.lock").write_text("demo==1.0 --hash=sha256:" + "a" * 64 + "\n")
    spec = {"role": "train", "adapter": "custom_train", "base_image": "registry/base@sha256:" + "b" * 64,
            "tag": "registry/custom-train:1", "requirements": "requirements.lock", "wheelhouse": "wheels",
            "python": "/usr/bin/python3", "version_package": "demo", "packages": {"demo": "1.0"}}
    path = tmp_path / "images.json"
    path.write_text(json.dumps({"schema_version": 1, "images": [spec]}))
    return path, spec


def test_offline_image_build_publishes_and_probes_digest(tmp_path):
    path, _ = _config(tmp_path)
    calls = []
    digest = "registry/custom-train@sha256:" + "c" * 64

    def run(argv, **kwargs):
        calls.append(argv)
        if argv[1] == "build":
            dockerfile = (tmp_path_context := __import__("pathlib").Path(argv[-1])) / "Dockerfile"
            body = dockerfile.read_text()
            assert "--network=none" in argv
            assert "--require-hashes" in body and "--no-index" in body
            assert body.startswith("FROM registry/base@sha256:")
        output = json.dumps([digest]) if argv[1:3] == ["image", "inspect"] else '{"demo": "1.0"}' if argv[1] == "run" else ""
        return subprocess.CompletedProcess(argv, 0, output, "")

    receipt = prepare_from_config(path, tmp_path / "receipt.json", builder=DockerImageBuilder(run))
    assert receipt["images"][0]["image"] == digest
    assert [call[1] for call in calls] == ["build", "run", "push", "image", "run"]
    assert calls[-1][6] == digest


def test_image_build_rejects_unpinned_base_and_unsafe_wheelhouse(tmp_path):
    path, config = _config(tmp_path)
    config["base_image"] = "registry/base:latest"
    with pytest.raises(ValueError, match="digest-pinned"):
        FrameworkImageSpec.from_config(config, root=tmp_path)
    config["base_image"] = "registry/base@sha256:" + "b" * 64
    (tmp_path / "wheels" / "setup.py").write_text("print('unsafe')")
    with pytest.raises(ValueError, match="wheelhouse"):
        FrameworkImageSpec.from_config(config, root=tmp_path)


def test_image_build_does_not_publish_receipt_on_version_mismatch(tmp_path):
    path, _ = _config(tmp_path)
    output = tmp_path / "receipt.json"

    def run(argv, **kwargs):
        value = json.dumps(["registry/custom-train@sha256:" + "c" * 64]) if argv[1:3] == ["image", "inspect"] else '{"demo": "2.0"}'
        return subprocess.CompletedProcess(argv, 0, value, "")

    with pytest.raises(RuntimeError, match="dependency versions differ"):
        prepare_from_config(path, output, builder=DockerImageBuilder(run))
    assert not output.exists()


def test_image_build_rejects_broken_framework_cli(tmp_path):
    path, config = _config(tmp_path)
    config["smoke_command"] = ["/usr/bin/python3", "-m", "demo", "--help"]
    path.write_text(json.dumps({"schema_version": 1, "images": [config]}))
    output = tmp_path / "receipt.json"
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        if argv[1:3] == ["image", "inspect"]:
            return subprocess.CompletedProcess(argv, 0, json.dumps(["registry/custom-train@sha256:" + "c" * 64]), "")
        if argv[1] == "run" and "importlib.metadata" in argv[-1]:
            return subprocess.CompletedProcess(argv, 0, '{"demo": "1.0"}', "")
        if argv[1] == "run":
            return subprocess.CompletedProcess(argv, 1, "", "broken CLI")
        return subprocess.CompletedProcess(argv, 0, "", "")

    with pytest.raises(RuntimeError, match="broken CLI"):
        prepare_from_config(path, output, builder=DockerImageBuilder(run))
    assert not output.exists()
    assert not any(call[1] == "push" for call in calls)


def test_prepared_image_must_match_selected_adapter_and_runtime():
    digest = "registry/custom-train@sha256:" + "c" * 64
    receipt = {"schema_version": 1, "images": [{"role": "train", "adapter": "custom_train",
               "image": digest, "python": "/usr/bin/python3", "version_package": "demo", "packages": {"demo": "1.0"}}]}
    launch = {"adapter_config": {"adapter": "custom_train", "version": "1.0", "python": "/usr/bin/python3", "lease": {"image": digest}}}
    verify_run_images(receipt, training=launch, inference={}, evaluation=None)
    launch["adapter_config"]["lease"]["image"] = "registry/other@sha256:" + "d" * 64
    with pytest.raises(ValueError, match="differs"):
        verify_run_images(receipt, training=launch, inference={}, evaluation=None)
    launch["adapter_config"]["lease"]["image"] = digest
    launch["adapter_config"]["version"] = "2.0"
    with pytest.raises(ValueError, match="versions differ"):
        verify_run_images(receipt, training=launch, inference={}, evaluation=None)


def test_wheel_lock_uses_distribution_metadata_and_rejects_version_collision(tmp_path):
    wheels = tmp_path / "wheels"
    wheels.mkdir()
    first = wheels / "demo_pkg-1.0-py3-none-any.whl"
    with zipfile.ZipFile(first, "w") as archive:
        archive.writestr("demo_pkg-1.0.dist-info/METADATA", "Name: demo-pkg\nVersion: 1.0\n")
    lock = tmp_path / "requirements.lock"
    assert lock_wheelhouse(wheels, lock) == {"demo-pkg": "1.0"}
    assert lock.read_text().startswith("demo-pkg==1.0 --hash=sha256:")
    second = wheels / "demo_pkg-2.0-py3-none-any.whl"
    with zipfile.ZipFile(second, "w") as archive:
        archive.writestr("demo_pkg-2.0.dist-info/METADATA", "Name: demo-pkg\nVersion: 2.0\n")
    with pytest.raises(ValueError, match="two versions"):
        lock_wheelhouse(wheels, lock)


def test_prebuilt_image_is_probed_without_build_or_push(tmp_path):
    digest = "registry/vllm@sha256:" + "e" * 64
    path = tmp_path / "images.json"
    path.write_text(json.dumps({"schema_version": 1, "images": [{"kind": "prebuilt", "role": "infer",
        "adapter": "vllm_batch", "image": digest, "python": "/usr/bin/python3",
        "version_package": "vllm", "packages": {"vllm": "0.16.0"}}]}))
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, '{"vllm": "0.16.0"}', "")

    result = prepare_from_config(path, tmp_path / "receipt.json", builder=DockerImageBuilder(run))
    assert result["images"][0]["source"] == "prebuilt_verified"
    assert len(calls) == 1 and calls[0][1] == "run" and digest in calls[0]
    original_receipt = (tmp_path / "receipt.json").read_bytes()
    raw = json.loads(path.read_text())
    raw["images"][0]["packages"]["vllm"] = "0.17.0"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="different image configuration"):
        prepare_from_config(path, tmp_path / "receipt.json", builder=DockerImageBuilder(run))
    assert (tmp_path / "receipt.json").read_bytes() == original_receipt


def test_first_three_framework_receipt_binds_by_role_adapter_and_digest():
    receipt = {
        "schema_version": 1,
        "images": [
            {
                "role": "train",
                "adapter": "llamafactory",
                "image": "registry.example/project-gpu/account_images@sha256:" + "a" * 64,
                "python": "/usr/bin/python3",
                "packages": {
                    "llamafactory": "0.9.3",
                    "peft": "0.15.2",
                    "torch": "2.10.0+cu130",
                    "transformers": "4.52.4",
                },
                "version_package": "llamafactory",
            },
            {
                "role": "infer",
                "adapter": "vllm_batch",
                "image": "registry.example/project-gpu/account_images@sha256:" + "b" * 64,
                "python": "/usr/bin/python3",
                "packages": {"vllm": "0.16.0rc2.dev502+gade81f17f.cu130"},
                "version_package": "vllm",
            },
            {
                "role": "heval",
                "adapter": "lm_eval_harness",
                "image": "registry.example/project-gpu/account_images@sha256:" + "c" * 64,
                "python": "/usr/bin/python3",
                "packages": {"lm-eval": "0.4.13", "torch": "2.10.0+cu130", "transformers": "5.2.0"},
                "version_package": "lm-eval",
            },
        ],
    }
    images = {(entry["role"], entry["adapter"]): entry for entry in receipt["images"]}
    train = images["train", "llamafactory"]
    infer = images["infer", "vllm_batch"]
    evaluate = images["heval", "lm_eval_harness"]
    training = {"adapter_config": {"adapter": "llamafactory", "version": "0.9.3",
        "python": train["python"],
        "dependencies": {name: version for name, version in train["packages"].items() if name != "llamafactory"},
        "lease": {"image": train["image"]}}}
    inference = {"adapter_config": {"adapter": "vllm_batch", "version": infer["packages"]["vllm"],
        "python": infer["python"],
        "lease": {"image": infer["image"]}}}
    evaluation = SimpleNamespace(targets=[SimpleNamespace(adapter="lm_eval_harness",
        evaluator_runtime={"image": evaluate["image"], "python": evaluate["python"], "version": "0.4.13",
                           "execution": {"lease": {"image": evaluate["image"]}, "python": evaluate["python"]}})])
    verify_run_images(receipt, training=training, inference=inference, evaluation=evaluation)
    evaluation.targets[0].evaluator_runtime["version"] = "0.4.12"
    with pytest.raises(ValueError, match="evaluator version differs"):
        verify_run_images(receipt, training=training, inference=inference, evaluation=evaluation)
    evaluation.targets[0].evaluator_runtime["version"] = "0.4.13"
    evaluation.targets[0].evaluator_runtime["execution"]["lease"]["image"] = "registry/other@sha256:" + "d" * 64
    with pytest.raises(ValueError, match="compute execution differs"):
        verify_run_images(receipt, training=training, inference=inference, evaluation=evaluation)


def test_configured_resolution_produces_offline_hash_lock(tmp_path):
    output = tmp_path / "resolved"
    spec = WheelResolutionSpec.from_config({"base_image": "registry/base@sha256:" + "a" * 64,
        "python": "/usr/bin/python3", "packages": {"demo": "1.0"},
        "index_url": "https://packages.example/simple", "output_dir": "resolved"}, root=tmp_path)
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        if "--dry-run" in argv:
            (output / "report.json").write_text(json.dumps({"install": [{"metadata": {"name": "demo", "version": "1.0"}}]}))
        else:
            wheel = output / "wheels" / "demo-1.0-py3-none-any.whl"
            with zipfile.ZipFile(wheel, "w") as archive:
                archive.writestr("demo-1.0.dist-info/METADATA", "Name: demo\nVersion: 1.0\n")
        return subprocess.CompletedProcess(argv, 0, "", "")

    result = DockerWheelResolver(run).resolve(spec)
    assert result["resolved_packages"] == {"demo": "1.0"}
    assert "demo==1.0 --hash=sha256:" in (output / "requirements.lock").read_text()
    assert len(calls) == 2 and "--dry-run" in calls[0] and "--no-deps" in calls[1]
    with pytest.raises(ValueError, match="must be empty"):
        DockerWheelResolver(run).resolve(spec)


def test_resolution_reaches_its_index_through_the_site_proxy(tmp_path):
    """A site whose hosts only reach the internet through a proxy could not
    resolve a wheel set at all: the one networked step had no way to be given
    one, and a container here times out without it."""
    output = tmp_path / "resolved"
    spec = WheelResolutionSpec.from_config({"base_image": "registry/base@sha256:" + "a" * 64,
        "python": "/usr/bin/python3", "packages": {"demo": "1.0"},
        "index_url": "https://packages.example/simple", "output_dir": "resolved"}, root=tmp_path)
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        if "--dry-run" in argv:
            (output / "report.json").write_text(json.dumps({"install": [{"metadata": {"name": "demo", "version": "1.0"}}]}))
        else:
            with zipfile.ZipFile(output / "wheels" / "demo-1.0-py3-none-any.whl", "w") as archive:
                archive.writestr("demo-1.0.dist-info/METADATA", "Name: demo\nVersion: 1.0\n")
        return subprocess.CompletedProcess(argv, 0, "", "")

    result = DockerWheelResolver(run, proxy="http://10.0.0.10:17890",
                                 no_proxy=("mirror.internal",)).resolve(spec)
    assert result["proxied_egress"] is True
    for argv in calls:
        assert "HTTPS_PROXY=http://10.0.0.10:17890" in argv and "HTTP_PROXY=http://10.0.0.10:17890" in argv
        assert "NO_PROXY=localhost,127.0.0.1,mirror.internal" in argv

    plain = tmp_path / "plain"
    bare = WheelResolutionSpec.from_config({"base_image": "registry/base@sha256:" + "a" * 64,
        "python": "/usr/bin/python3", "packages": {"demo": "1.0"},
        "index_url": "https://packages.example/simple", "output_dir": "plain"}, root=tmp_path)
    calls.clear()
    output = plain
    assert DockerWheelResolver(run).resolve(bare)["proxied_egress"] is False
    assert not [part for argv in calls for part in argv if "PROXY" in part]


def test_a_resolution_proxy_has_to_look_like_one():
    for bad in ({"proxy": ""}, {"no_proxy": ("a,b",)}, {"no_proxy": ("",)}):
        with pytest.raises(ValueError, match="wheel resolution"):
            DockerWheelResolver(**bad)


def test_resolution_may_name_a_second_index_and_hold_a_dependency_back(tmp_path):
    """Two of the first three libraries needed one of these. ragas installs and
    cannot import, because pip takes a langchain-community release that removed
    what ragas asks for; guidellm resolves torch's CUDA wheel for a harness that
    will never see a GPU."""
    output = tmp_path / "resolved"
    (tmp_path / "hold.txt").write_text("# ragas 0.4.3 breaks on 0.4.x\nlangchain-community<0.4\n",
                                       encoding="utf-8")
    spec = WheelResolutionSpec.from_config({"base_image": "registry/base@sha256:" + "a" * 64,
        "python": "/usr/bin/python3", "packages": {"demo": "1.0"},
        "index_url": "https://packages.example/simple", "output_dir": "resolved",
        "extra_index_urls": ["https://wheels.example/cpu"], "constraints": "hold.txt"}, root=tmp_path)
    assert spec.extra_index_urls == ("https://wheels.example/cpu",)
    assert spec.constraints == (tmp_path / "hold.txt").resolve()
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        if "--dry-run" in argv:
            (output / "report.json").write_text(json.dumps({"install": [{"metadata": {"name": "demo", "version": "1.0"}}]}))
        else:
            with zipfile.ZipFile(output / "wheels" / "demo-1.0-py3-none-any.whl", "w") as archive:
                archive.writestr("demo-1.0.dist-info/METADATA", "Name: demo\nVersion: 1.0\n")
        return subprocess.CompletedProcess(argv, 0, "", "")

    result = DockerWheelResolver(run).resolve(spec)
    assert result["extra_index_urls"] == ["https://wheels.example/cpu"]
    assert len(result["constraints_sha256"]) == 64
    # The extra index reaches both steps, because the pinned download needs it too.
    for argv in calls:
        assert "PIP_EXTRA_INDEX_URL=https://wheels.example/cpu" in argv
    # The constraints reach resolution, where they decide something.
    dry, pinned = calls
    assert dry[dry.index("-c") + 1] == "/w/constraints.txt"
    assert "-c" not in pinned, "nothing is resolved from the pinned set, so nothing to constrain"
    assert (output / "constraints.txt").read_text(encoding="utf-8").endswith("langchain-community<0.4\n")


def test_a_constraint_has_to_be_a_constraint(tmp_path):
    for body, expected in (("", "comment or one name"),
                           ("# only a comment\n", "comment or one name"),
                           ("langchain-community\n", "comment or one name"),
                           ("rm -rf /\n", "comment or one name")):
        (tmp_path / "hold.txt").write_text(body, encoding="utf-8")
        with pytest.raises(ValueError, match=expected):
            WheelResolutionSpec.from_config({"base_image": "registry/base@sha256:" + "a" * 64,
                "python": "/usr/bin/python3", "packages": {"demo": "1.0"},
                "index_url": "https://packages.example/simple", "output_dir": "resolved",
                "constraints": "hold.txt"}, root=tmp_path)
    with pytest.raises(ValueError, match="escapes the configuration directory"):
        WheelResolutionSpec.from_config({"base_image": "registry/base@sha256:" + "a" * 64,
            "python": "/usr/bin/python3", "packages": {"demo": "1.0"},
            "index_url": "https://packages.example/simple", "output_dir": "resolved",
            "constraints": "../outside.txt"}, root=tmp_path)
    with pytest.raises(ValueError, match="extra_index_urls"):
        WheelResolutionSpec.from_config({"base_image": "registry/base@sha256:" + "a" * 64,
            "python": "/usr/bin/python3", "packages": {"demo": "1.0"},
            "index_url": "https://packages.example/simple", "output_dir": "resolved",
            "extra_index_urls": ["not-a-url"]}, root=tmp_path)
