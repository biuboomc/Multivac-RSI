"""Generate the control config that tests RSIHUB_STAGE_POSITIONS literally.

Same algorithm, same task, same operators as rsihub_hill_climb.json. The one
difference is the loop: instead of naming positions, it names RSIHub's stages
and lets the platform's own ``loop_structure.from_stages`` place them through
``RSIHUB_STAGE_POSITIONS``. So nothing here hand-places anything -- whatever
happens is the table's placement, not a configuration choice.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "rsihub_hill_climb.json"
TARGET = HERE / "rsihub_hill_climb_table_positions.json"

config = json.loads(SOURCE.read_text(encoding="utf-8"))

config["algorithm"] = dict(config["algorithm"])
config["algorithm"]["id"] = "rsihub.hill_climb.table_positions"
config["algorithm"]["why"] = (
    "the same recipe as rsihub.hill_climb, placed by the platform's own "
    "RSIHUB_STAGE_POSITIONS instead of by hand. docs/IMPROVEMENT_LOOP_STEPS.md "
    "presents that table as evidence that three blocks suffice; it has never "
    "been executed. This config executes it. If the table is right, this run "
    "and rsihub.hill_climb should behave the same way."
)

# Three rounds and no held-out split: this run exists to show where the steps
# land and what evidence reaches the mutation, not to measure an algorithm.
config["rounds"] = 3
config["final_split"] = None

# The operations are character for character the ones rsihub_hill_climb.json
# uses, re-keyed from position names to RSIHub stage names.
by_position = config["loop"]["positions"]
observe = {op["name"]: op for op in by_position["observe"]}
absorb = {op["name"]: op for op in by_position["experiment->observe"]}
stages = {
    "select": [observe["select"]],
    "rollout": [observe["rollout"]],
    "analyze": [observe["analyze"]],
    "mutate": list(by_position["change"]),
    "gate": [absorb["gate"]],
    "record": [absorb["record"]],
}
config["loop"] = {
    "schema_version": "rsiplat.loop_structure.v1",
    "note": "stage-named, so rsiplat.loop_structure.from_stages decides every "
            "position through RSIHUB_STAGE_POSITIONS. Nothing is hand-placed.",
    "stages": stages,
}

TARGET.write_text(json.dumps(config, indent=2, sort_keys=False) + "\n",
                  encoding="utf-8")
print("wrote", TARGET.name, TARGET.stat().st_size, "bytes")
print("stages:", list(stages))
