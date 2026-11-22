"""Generate the control config that tests RSIHUB_STAGE_POSITIONS literally.

Same algorithm, same task, same operators as rsihub_hill_climb.json. The one
difference is the loop: instead of naming positions, it names RSIHub's stages
and lets the platform's own ``loop_structure.from_stages`` place them through
``RSIHUB_STAGE_POSITIONS``. So nothing here hand-places anything -- whatever
happens is the table's placement, not a configuration choice.

The nine stage names reach four of the six positions, and the stage vocabulary
has no word for the other two, so a stage-named loop declares those beside the
stages in the position vocabulary. They are carried over from
``rsihub_hill_climb.json`` rather than rewritten, which keeps the two arms
saying the same thing about the same recipe -- and keeps this config free of a
placement decision, which is the whole point of it.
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
# The non-list declarations -- observe->change, change->experiment and
# experiment -- are statements about the recipe, not about a position naming
# convention, so they come over unchanged.
unspoken = {name: row for name, row in by_position.items()
            if not isinstance(row, list)}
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
    "schema_version": "multivac_rsi.loop_structure.v1",
    "note": "stage-named, so multivac_rsi.loop_structure.from_stages decides every "
            "position the nine stages reach, through RSIHUB_STAGE_POSITIONS. "
            "Nothing is hand-placed. The two positions no stage name reaches "
            "are declared in the position vocabulary beside the stages, with "
            "the reasons rsihub_hill_climb.json gives, because the stage "
            "vocabulary has no word for either.",
    "stages": stages,
    "positions": unspoken,
}

TARGET.write_text(json.dumps(config, indent=2, sort_keys=False) + "\n",
                  encoding="utf-8")
print("wrote", TARGET.name, TARGET.stat().st_size, "bytes")
print("stages:", list(stages))
print("declared beside them:", list(unspoken))
