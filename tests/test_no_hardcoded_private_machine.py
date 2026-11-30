"""No tracked example run config hardcodes private_machine: "group"."""
from __future__ import annotations

import json
from pathlib import Path

from multivac_rsi.placement import apply_placement
from test_launch_example import launcher, site

ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = ROOT / "examples/run_configs"


def _walk_private_machine(value, path=""):
    if isinstance(value, dict):
        for key, item in value.items():
            child_path = f"{path}/{key}" if path else key
            if key == "private_machine":
                yield child_path, item
            else:
                yield from _walk_private_machine(item, child_path)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _walk_private_machine(item, f"{path}[{index}]")


def test_no_example_run_config_hardcodes_private_machine_group():
    offenders = []
    for path in sorted(CONFIGS_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for field_path, value in _walk_private_machine(data):
            if value == "group" or not (isinstance(value, str) and value.startswith("{site:")):
                offenders.append(f"{path.name}:{field_path}={value!r}")
    assert not offenders, "Hardcoded private_machine found:\n" + "\n".join(offenders)


def test_omitting_private_machine_lets_site_rjob_private_machine_bind(tmp_path):
    profile = {**site(tmp_path), "rjob_private_machine": "no"}
    mod = launcher()

    # Layered OSWorld config: top-level compute and inline lower compute both bind site.rjob_private_machine.
    osworld = mod.derive_launch(profile, ROOT, "accept_05_osworld_layer2_weights_qwen27b_dsh", "run-osw")
    assert osworld["compute"]["options"]["private_machine"] == "no"
    lower_eval = osworld["task_setup"]["options"]["evaluation"]["options"]["base_config"]["compute"]["options"]
    assert lower_eval["private_machine"] == "no"

    # Layered MuBench config: top-level compute binds site.rjob_private_machine.
    mubench = mod.derive_launch(profile, ROOT, "accept_19_mubench_layer2_minicpmo45_deepseek_dsh", "run-mub")
    assert mubench["compute"]["options"]["private_machine"] == "no"

    # WildClawBench weights: compute binds site.rjob_private_machine, container_compute keeps its site field.
    wild = mod.derive_launch(profile, ROOT, "wildclawbench_openclaw_weights_27b", "run-wcb")
    assert wild["compute"]["options"]["private_machine"] == "no"
    container_pm = wild["task_setup"]["options"]["evaluation"]["options"]["container_compute"]["options"][
        "private_machine"
    ]
    assert container_pm == profile["values"]["container_device_private_machine"]


def test_placement_without_private_machine_does_not_inject_group():
    raw = {
        "schema_version": "multivac_rsi.run_config.v1",
        "placement": {"charged_group": "pool-a", "namespace": "ns-a"},
        "compute": {"backend": "rjob", "options": {}},
    }
    placed = apply_placement(raw)
    assert "private_machine" not in placed["placement"]
    assert "private_machine" not in placed["compute"]["options"]
