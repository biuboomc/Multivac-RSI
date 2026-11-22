"""Step 7 compatibility: every shipped loop block still parses to the structure it did before.

The digests below were computed from base commit 4f945375 (before step 1 of
loop-defined layers), each by that commit's own parser
(``loop_structure.parse_declared_loop``, which ``RunConfig`` uses at load).
Layered configurations are held to their declaration digests in
tests/test_layer_stack.py; this covers every ``loop`` block of every
``examples/run_configs/*.json``, wherever in the file it sits. A ``base_patch``
entry is an overlay, not a declaration, and is not parsed on its own.

``session_positions`` (mixed mode, v02/d4-mixed-mode) is a run-level key that
``RunConfig`` pops before parsing, like ``driver``. Its one example,
val_epfl6_rsihub_mixed.json, came from that lane; its digest is from this
parser, and the d4 lane's own parser gives the same structure for it.
"""
from __future__ import annotations

import json
from pathlib import Path

from multivac_rsi.loop_patch import digest
from multivac_rsi.loop_structure import parse_declared_loop

ROOT = Path(__file__).resolve().parents[1]
DROP = ("rounds", "driver", "reference_timeout_s", "deadline", "selection", "session_positions")

LOOP_DIGESTS = {
    "epfl_lut6_synthesis_loop_l0_configured.json#.loop": "77e59e372ddd",
    "val_epfl6_flashrsi.json#.loop": "e9c5bcc6a6a7",
    "val_epfl6_gepa.json#.loop": "94e5d02ef1db",
    "val_epfl6_panel.json#.loop": "e5fdd7ffb023",
    "val_epfl6_rsihub.json#.loop": "5a307aa17092",
    "val_epfl6_rsihub_mixed.json#.loop": "d584e900090f",
    "val_epfl6_rsihub_probe.json#.loop": "27083fc60959",
    "val_tasr26_flashrsi.json#.loop": "e312c465da85",
    "val_tasr26_rsihub.json#.loop": "69198efa2b96",
}


def shipped_loops() -> dict:
    out = {}

    def walk(value, path, name):
        if isinstance(value, dict):
            for key, item in value.items():
                here = path + "." + key
                if key == "base_patch":
                    continue
                if key == "loop" and isinstance(item, dict) and item:
                    declared = {k: v for k, v in item.items() if k not in DROP}
                    out[name + "#" + here] = digest(parse_declared_loop(declared)).split(":")[1][:12]
                walk(item, here, name)
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, f"{path}[{index}]", name)

    for path in sorted((ROOT / "examples/run_configs").glob("*.json")):
        walk(json.loads(path.read_text(encoding="utf-8")), "", path.name)
    return out


def test_every_shipped_loop_block_parses_to_the_structure_it_did_before():
    assert shipped_loops() == LOOP_DIGESTS


def test_the_check_only_sweep_names_every_example_config():
    import importlib.util
    spec = importlib.util.spec_from_file_location("check_examples", ROOT / "scripts/check_examples.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    names = module.example_names(ROOT)
    assert names == sorted(path.stem for path in (ROOT / "examples/run_configs").glob("*.json"))
    assert module.command("val_epfl6_gepa", "sweep-x")[-3:] == ["val_epfl6_gepa", "sweep-x", "--check-only"]
