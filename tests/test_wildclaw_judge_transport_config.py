"""The shipped WildClaw run configs give the task checker its own judge transport."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_shipped_wildclaw_configs_give_the_checker_its_own_compatible_judge_transport():
    for name in ("self_openclaw_wildclawbench_smoke", "self_openclaw_wildclawbench_full",
                 "self_outer_openclaw_wildclawbench_smoke", "self_outer_openclaw_wildclawbench_full"):
        config = json.loads((ROOT / "examples/run_configs" / (name + ".json")).read_text(encoding="utf-8"))
        options = config["task_setup"]["options"]["evaluation"]["options"]
        agent, judge = options["driver_transport"], options["judge_driver_transport"]
        # The agent's bound is untouched; only the judge transport admits the graders' shapes.
        assert set(agent["options"]) == {"max_output_tokens"}, name
        assert judge["options"]["accept_output_alias"] and judge["options"]["admit_response_format"], name
        assert {k: v for k, v in judge.items() if k != "options"} == {k: v for k, v in agent.items() if k != "options"}
