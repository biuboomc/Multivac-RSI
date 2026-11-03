"""Generate the config that makes a layer an operation instead of a mechanism.

``loop_structure.py`` has always said that layering is not a special mechanism
but this same structure applied to another kind of object, with ``newloop`` as
the operation and ``depth`` as the count. This config is one kind of layer: a
whole algorithmic cycle nested inside another, both walked by one runner in one
process. The other kind -- a stack of Agent runs, one process per layer -- is
``rsiplat.loop_operations.layer``, which declares itself the same way and is
registered in the same group. It is a separate object because its nested cycle
is walked by another Agent in another process, not because the platform needs
two mechanisms.

This config is the designed path instead. The whole ``rsihub.hill_climb``
cycle -- the same six operators, character for character -- becomes the
``newloop`` of one operation at the upper cycle's change fill, so there is one
more agent layer above it and nothing new in the platform to make that work.
The upper cycle observes what the lower one left behind (``absorb.credit`` over
the archive) and the layer operation **covers** the upper change and experiment
fills, because the lower loop is what does the changing and the experimenting
one level up. ``depth`` is 2, the lower steps are named
``round/N/change/0/round/N/<position>/K``, and the runner needs no branch that
knows the word layer.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "rsihub_hill_climb.json"
TARGET = HERE / "rsihub_hill_climb_layered.json"

config = json.loads(SOURCE.read_text(encoding="utf-8"))

config["algorithm"] = dict(config["algorithm"])
config["algorithm"]["id"] = "rsihub.hill_climb.layered"
config["algorithm"]["why"] = (
    "the same recipe one layer down. The whole hill_climb cycle is the newloop "
    "of a single operation in an upper cycle, which is what loop_structure says "
    "layering is. Nothing in the platform is "
    "layer-specific: the operation is declared, resolved, called, checked and "
    "credited through the one operation contract, and a nested cycle is a lap."
)

# Two rounds and no held-out split: this run exists to show that a layer is an
# operation, not to measure an algorithm.
config["rounds"] = 2
config["final_split"] = None

lower = {
    "schema_version": "rsiplat.loop_structure.v1",
    "note": "the whole rsihub.hill_climb cycle, unchanged, as the newloop of one "
            "operation above it.",
    "positions": config["loop"]["positions"],
}

config["loop"] = {
    "schema_version": "rsiplat.loop_structure.v1",
    "note": "an upper cycle of one lap per round. Its change fill holds one "
            "operation whose newloop is the entire hill_climb cycle, and that "
            "operation covers the upper change and experiment fills because the "
            "lower loop is what changes and what experiments one level up. The "
            "upper observe fill reads what the lower loop left in the archive. "
            "depth is 2; two nestings would be three layers.",
    "positions": {
        "observe": [
            {"name": "upper_observe",
             "plugin": "reflect_credit = package:library:absorb.credit",
             "outputs": ["reflect"],
             "options": {}}
        ],
        "change": [
            {"name": "lower_loop",
             "newloop": lower,
             "outputs": ["candidate", "gate"],
             "covers": {"change": ["candidate"], "experiment": ["gate"]},
             "options": {}}
        ],
    },
}

TARGET.write_text(json.dumps(config, indent=2, sort_keys=False) + "\n",
                  encoding="utf-8")
print("wrote", TARGET.name, TARGET.stat().st_size, "bytes")
