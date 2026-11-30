"""RFC 6902/6901 overlay patches, side-effect-free --check-only, and portable docker example."""
from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.test_launch_example import ROOT, SITE, _staged_launch, launcher, site as bound_site

# ---------------------------------------------------------------------------
# 1. Pure-stdlib RFC 6902 JSON Patch + RFC 6901 JSON Pointer
# ---------------------------------------------------------------------------


def test_rfc6901_pointer_unescaping_and_validation():
    from multivac_rsi.json_patch import JsonPatchError, parse_pointer, unescape_pointer_token

    assert unescape_pointer_token("a~1b") == "a/b"
    assert unescape_pointer_token("m~0n") == "m~n"
    # ~1 MUST be unescaped before ~0 so ~01 becomes ~1, not /.
    assert unescape_pointer_token("~01") == "~1"
    assert unescape_pointer_token("~10") == "/0"

    assert parse_pointer("") == ()
    assert parse_pointer("/") == ("",)
    assert parse_pointer("/a~1b/~01/c") == ("a/b", "~1", "c")

    for bad_token in ("~", "foo~", "~2", "a~x", "~~0"):
        with pytest.raises(JsonPatchError):
            unescape_pointer_token(bad_token)

    for bad_pointer in ("a/b", "foo", "/a/~2"):
        with pytest.raises(JsonPatchError):
            parse_pointer(bad_pointer)


def test_rfc6902_all_six_ops_and_nested_array_index():
    from multivac_rsi.json_patch import JsonPatchError, apply_json_patch

    doc = {
        "a": "foo",
        "arr": [10, 20],
        "nested": {"keep": 1},
        "task_setup": {
            "options": {
                "evaluation": {
                    "options": {
                        "base_patch": [
                            {"compute": {"options": {"placeholder_max_s": 600, "keep_opt": "x"}}},
                            {"agent": {"harness": "dsh"}},
                        ]
                    }
                }
            }
        },
    }
    snapshot = copy.deepcopy(doc)
    ops = [
        {"op": "test", "path": "/a", "value": "foo"},
        {"op": "replace", "path": "/a", "value": "bar"},
        {"op": "add", "path": "/arr/-", "value": 30},
        {"op": "add", "path": "/arr/1", "value": 15},
        {"op": "remove", "path": "/arr/0"},
        {"op": "copy", "from": "/nested", "path": "/copied"},
        {"op": "move", "from": "/copied/keep", "path": "/moved_keep"},
        {
            "op": "replace",
            "path": "/task_setup/options/evaluation/options/base_patch/0/compute/options/placeholder_max_s",
            "value": 3600,
        },
    ]
    out = apply_json_patch(doc, ops)
    # Input document is never mutated.
    assert doc == snapshot
    assert out["a"] == "bar"
    assert out["arr"] == [15, 20, 30]
    assert out["moved_keep"] == 1
    assert out["copied"] == {}
    bp = out["task_setup"]["options"]["evaluation"]["options"]["base_patch"]
    assert bp[0] == {"compute": {"options": {"placeholder_max_s": 3600, "keep_opt": "x"}}}
    assert bp[1] == {"agent": {"harness": "dsh"}}

    # Move into own descendant must be refused.
    with pytest.raises(JsonPatchError):
        apply_json_patch({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/c"}])
    with pytest.raises(JsonPatchError):
        apply_json_patch({"a": 1}, [{"op": "move", "from": "", "path": "/a"}])


def test_rfc6902_array_index_and_bool_int_strictness_and_atomicity():
    from multivac_rsi.json_patch import JsonPatchError, apply_json_patch

    # Leading-zero and invalid indices rejected.
    for bad_idx in ("01", "00", "-1", "+0", "abc"):
        with pytest.raises(JsonPatchError):
            apply_json_patch({"arr": [1, 2]}, [{"op": "replace", "path": f"/arr/{bad_idx}", "value": 9}])

    # '-' only valid for add/append, never replace/remove/test.
    for bad_op in ("replace", "remove", "test"):
        op = {"op": bad_op, "path": "/arr/-"}
        if bad_op != "remove":
            op["value"] = 9
        with pytest.raises(JsonPatchError):
            apply_json_patch({"arr": [1, 2]}, [op])

    # test op distinguishes 1 vs True and 0 vs False.
    assert apply_json_patch({"n": 1, "b": False}, [{"op": "test", "path": "/n", "value": 1}]) == {
        "n": 1,
        "b": False,
    }
    for lhs, rhs in ((1, True), (True, 1), (0, False), (False, 0), ([1], [True]), ({"x": 0}, {"x": False})):
        with pytest.raises(JsonPatchError):
            apply_json_patch({"v": lhs}, [{"op": "test", "path": "/v", "value": rhs}])

    # Atomic rollback on mid-patch failure: original untouched and error raised.
    doc = {"x": 1, "y": [10, 20]}
    with pytest.raises(JsonPatchError):
        apply_json_patch(
            doc,
            [
                {"op": "replace", "path": "/x", "value": 99},
                {"op": "add", "path": "/y/-", "value": 30},
                {"op": "test", "path": "/x", "value": 1},
            ],
        )
    assert doc == {"x": 1, "y": [10, 20]}


def test_parse_and_apply_set_overrides():
    from multivac_rsi.json_patch import JsonPatchError, apply_set_overrides, expand_strings, parse_set_override

    assert parse_set_override("/a/b=42") == ("/a/b", 42)
    assert parse_set_override("/a/b=true") == ("/a/b", True)
    assert parse_set_override("/a/b=\"hello\"") == ("/a/b", "hello")
    assert parse_set_override("/a/b=hello=world", raw_string=True) == ("/a/b", "hello=world")
    assert parse_set_override("/a/b=123", raw_string=True) == ("/a/b", "123")

    for bad_spec in ("/a/b", "a/b=1", "=1", "/a/~2=1", "/a/b=not_json"):
        with pytest.raises(JsonPatchError):
            parse_set_override(bad_spec)
    with pytest.raises(JsonPatchError):
        parse_set_override("=raw", raw_string=True)

    doc = {"a": {"b": 1}, "arr": [10, 20]}
    out = apply_set_overrides(doc, [("/a/b", 2), ("/a/new", "hi"), ("/arr/0", 99), ("/arr/-", 30)])
    assert doc == {"a": {"b": 1}, "arr": [10, 20]}
    assert out == {"a": {"b": 2, "new": "hi"}, "arr": [99, 20, 30]}

    # Fail-closed on missing parent or out-of-range index.
    with pytest.raises(JsonPatchError):
        apply_set_overrides(doc, [("/missing/k", 1)])
    with pytest.raises(JsonPatchError):
        apply_set_overrides(doc, [("/arr/5", 1)])

    # expand_strings transforms string leaves recursively without mutating source.
    src = {"k": "v-{X}", "list": ["a-{X}", 1, {"nested": "b-{X}"}]}
    expanded = expand_strings(src, lambda s: s.replace("{X}", "ok"))
    assert src["k"] == "v-{X}"
    assert expanded == {"k": "v-ok", "list": ["a-ok", 1, {"nested": "b-ok"}]}


# ---------------------------------------------------------------------------
# 2. launch_example.py overlay CLI integration, provenance & stdin exclusion
# ---------------------------------------------------------------------------


def test_launch_example_overlays_preserve_provenance_and_hide_expanded_secrets(tmp_path, monkeypatch):
    module = launcher()
    started = []
    profile = _staged_launch(module, monkeypatch, tmp_path, started=started)
    profile["values"]["secret_gateway"] = "https://internal-secret-gw.example.invalid/v1"

    patch_file = tmp_path / "overlay.json"
    patch_ops = [
        {"op": "replace", "path": "/agent/driver/base_url", "value": "{site:secret_gateway}"},
        {
            "op": "add",
            "path": "/task_setup/options/evaluation/options/base_patch/2/compute/options/placeholder_max_s",
            "value": 1800,
        },
    ]
    patch_bytes = (json.dumps(patch_ops) + "\n").encode("utf-8")
    patch_file.write_bytes(patch_bytes)
    expected_sha = hashlib.sha256(patch_bytes).hexdigest()

    rc = module.main(
        [
            "--site",
            str(SITE),
            "accept_01_tasr26_layer2_deepseek_dsh",
            "run-overlay",
            "--no-probe-driver",
            "--json-patch",
            str(patch_file),
            "--set",
            "/agent/timeout_s=3600",
            "--set-str",
            "/agent/env/CUSTOM_GATEWAY={site:secret_gateway}",
        ]
    )
    assert rc == 0
    assert len(started) == 1

    launch_dir = Path(profile["records_root"]) / "run-overlay"
    launch_cfg = json.loads((launch_dir / "launch.json").read_text(encoding="utf-8"))
    assert launch_cfg["agent"]["timeout_s"] == 3600
    assert launch_cfg["agent"]["driver"]["base_url"] == "https://internal-secret-gw.example.invalid/v1"
    assert launch_cfg["agent"]["env"]["CUSTOM_GATEWAY"] == "https://internal-secret-gw.example.invalid/v1"
    bp = launch_cfg["task_setup"]["options"]["evaluation"]["options"]["base_patch"]
    # Sibling base_patch entries remain intact.
    assert len(bp) == 3
    assert bp[0]["agent"]["harness"] == "dsh"
    assert bp[1]["agent"]["session_id"] == "acc01-tasr26-dsh-lower"
    assert bp[2]["compute"]["options"]["placeholder_max_s"] == 1800
    assert bp[2]["compute"]["options"]["charged_group"] == profile["values"]["cpu_charged_group"]

    inputs_raw = (launch_dir / "launch_inputs.json").read_text(encoding="utf-8")
    inputs = json.loads(inputs_raw)
    assert inputs["example"] == "accept_01_tasr26_layer2_deepseek_dsh"
    assert inputs["json_patches"] == [{"source": str(patch_file), "sha256": expected_sha, "op_count": 2}]
    assert inputs["sets"] == ["/agent/timeout_s=3600"]
    assert inputs["set_strs"] == ["/agent/env/CUSTOM_GATEWAY={site:secret_gateway}"]
    # Expanded site secret MUST NOT appear in launch_inputs.json.
    assert "internal-secret-gw.example.invalid" not in inputs_raw


def test_launch_example_without_overlays_keeps_launch_inputs_backwards_compat(tmp_path, monkeypatch):
    module = launcher()
    profile = _staged_launch(module, monkeypatch, tmp_path, started=[])
    assert (
        module.main(
            [
                "--site",
                str(SITE),
                "epfl_lut6_synthesis_configured",
                "run-plain",
                "--no-probe-driver",
            ]
        )
        == 0
    )
    inputs = json.loads((Path(profile["records_root"]) / "run-plain/launch_inputs.json").read_text(encoding="utf-8"))
    assert "json_patches" not in inputs
    assert "sets" not in inputs
    assert "set_strs" not in inputs


def test_launch_example_stdin_mutual_exclusion_and_single_json_patch_stdin(tmp_path, monkeypatch):
    module = launcher()
    profile = _staged_launch(module, monkeypatch, tmp_path, started=[])
    caller = tmp_path / "cfg.json"
    caller.write_text((ROOT / "examples/run_configs/epfl_lut6_synthesis_configured.json").read_text(encoding="utf-8"))

    # --config - AND --json-patch - refused.
    monkeypatch.setattr(module.sys, "stdin", io.StringIO("{}"))
    with pytest.raises(SystemExit) as exc1:
        module.main(["--site", str(SITE), "--config", "-", "run-x", "--json-patch", "-"])
    assert exc1.value.code == 2

    # Duplicate --json-patch - refused.
    with pytest.raises(SystemExit) as exc2:
        module.main(["--site", str(SITE), "epfl_lut6_synthesis_configured", "run-x", "--json-patch", "-", "--json-patch", "-"])
    assert exc2.value.code == 2

    # Single --json-patch - works cleanly.
    patch_ops = [{"op": "replace", "path": "/agent/timeout_s", "value": 1234}]
    monkeypatch.setattr(module.sys, "stdin", io.StringIO(json.dumps(patch_ops)))
    assert (
        module.main(
            [
                "--site",
                str(SITE),
                "--config",
                str(caller),
                "run-patch-stdin",
                "--no-probe-driver",
                "--json-patch",
                "-",
            ]
        )
        == 0
    )
    launch_cfg = json.loads((Path(profile["records_root"]) / "run-patch-stdin/launch.json").read_text(encoding="utf-8"))
    assert launch_cfg["agent"]["timeout_s"] == 1234


# ---------------------------------------------------------------------------
# 3. Strictly side-effect-free --check-only (F66) + portable library_arc_docker.json
# ---------------------------------------------------------------------------


def _minimal_core_site(tmp_path: Path) -> Path:
    site_path = tmp_path / "core-site.json"
    site_path.write_text(
        json.dumps(
            {
                "schema_version": "multivac_rsi.site.v1",
                "control_host": "127.0.0.1",
                "snapshots_root": str(tmp_path / "snapshots"),
                "runs_root": str(tmp_path / "runs"),
                "records_root": str(tmp_path / "records"),
                "python": sys.executable,
                "tmp_root": str(tmp_path / "site_tmp"),
            }
        ),
        encoding="utf-8",
    )
    return site_path


def test_library_arc_docker_is_portable_and_passes_standalone_check(tmp_path):
    from multivac_rsi.run_config import RunConfig

    docker_cfg = ROOT / "examples/run_configs/library_arc_docker.json"
    assert docker_cfg.is_file()
    text = docker_cfg.read_text(encoding="utf-8")
    assert "{site:" not in text
    assert "placeholder_max_s" not in text

    raw = json.loads(text)
    assert raw["compute"] == {"backend": "docker", "options": {"workspace_root": "{run_dir}"}}

    # Standalone RunConfig check works without any site profile.
    local_copy = tmp_path / "library_arc_docker.json"
    raw_copy = {**raw, "package": str((docker_cfg.parent / raw["package"]).resolve()), "run_dir": str(tmp_path / "run")}
    local_copy.write_text(json.dumps(raw_copy), encoding="utf-8")
    RunConfig.load(local_copy).check()


def test_check_only_is_strictly_side_effect_free_with_minimal_core_site(tmp_path):
    site_path = _minimal_core_site(tmp_path)
    before_status = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout

    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/launch_example.py"),
            "--site",
            str(site_path),
            "library_arc_docker",
            "chk-docker-01",
            "--check-only",
            "--allow-uncommitted",
        ],
        cwd=str(ROOT),
        env={**os.environ, "RSI_DRIVER_KEY": "check-only-dummy-key"},
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    summary = json.loads([ln for ln in proc.stdout.splitlines() if ln.startswith("{")][-1])
    assert summary["check_ok"] is True
    assert summary["recorded"] is False
    assert summary["example"] == "library_arc_docker"
    assert summary["snapshot"] == str(ROOT)

    # Zero writes to any of the four site roots.
    for root_name in ("snapshots", "runs", "records", "site_tmp"):
        assert not (tmp_path / root_name).exists(), f"{root_name} should not exist after --check-only"

    # Zero writes to REPO.
    after_status = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert after_status == before_status


def test_derive_launch_rejects_root_replace_to_non_object(tmp_path):
    mod = launcher()
    site = {
        "runs_root": str(tmp_path / "runs"),
        "records_root": str(tmp_path / "records"),
        "snapshots_root": str(tmp_path / "snapshots"),
        "tmp_root": str(tmp_path / "tmp"),
        "python": sys.executable,
    }
    with pytest.raises(ValueError, match="must be a JSON object"):
        mod.derive_launch(
            site,
            ROOT,
            "library_arc_docker",
            "bad-root-01",
            json_patches=[[{"op": "replace", "path": "", "value": [1, 2, 3]}]],
        )
