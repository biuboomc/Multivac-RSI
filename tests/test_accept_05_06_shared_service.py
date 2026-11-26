"""Acceptance rows 5 and 6: one model service for the whole stack.

The platform half of this is :mod:`multivac_rsi.managed_driver` and the
``served_driver`` field; nothing in it turns on unless a configuration asks,
because the operator wanted sharing to be an option rather than the behaviour.
These four configurations are the ones that ask, so the asking is pinned here:
a run that silently kept its own service would hold a second card for the whole
evaluation and still pass every other test in this repository.

Read as raw JSON, with no site profile and no binding, so this says what the
shipped file declares rather than what one machine resolves it to.
"""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
CONFIGS = ROOT / "examples/run_configs"

#: The four that share, and the ceiling each hands its lower run.
#:
#: Why 2 and not 1, measured rather than reasoned (the arms disagree, which is
#: what makes the measurement one):
#:
#: * ``self_osworld_weights_27b`` carved to ``max_concurrent_gpus=1`` and
#:   holding its own service is refused -- "a training lease (trl) needs 1 GPU
#:   while the managed Driver service 'managed-vllm' (1 GPU) is held, so 2 at
#:   once". Served from above, the same carve passes: the held service is the
#:   card sharing gives back, and the check says so in those words.
#: * ``self_osworld_harness_27b`` yields no ``gpu`` finding at any ceiling,
#:   either way. Its evaluation's target service is requested by the adapter
#:   while the run is going, so it is not in the declared set the check reads,
#:   and no ceiling for it can be certified before the launch.
#:
#: So 1 is a number the check cannot stand behind for either row, and the
#: gateway enforces it mid-run. 2 covers one declared holder plus the one
#: target service a round serves, and is tighter than the 3 and 4 shipped
#: before this.
SHARING = {
    "accept_05_osworld_layer2_weights_qwen27b_dsh.json": 2,
    "smoke_accept_05_osworld_layer2_weights_qwen27b_dsh.json": 2,
    "accept_06_osworld_layer2_harness_qwen27b_dsh.json": 2,
    "smoke_accept_06_osworld_layer2_harness_qwen27b_dsh.json": 2,
}


def _config(name):
    return json.loads((CONFIGS / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", sorted(SHARING))
def test_the_two_acceptance_stacks_ask_for_one_shared_service(name):
    """Without the declaration the lower run starts a service of its own."""
    raw = _config(name)
    service = raw["driver_service"]
    assert service.get("shared_with_lower_layers") is True, (
        name + " does not ask for sharing, so its lower run holds a second card")
    # The run still configures the service it will hold: sharing hands an
    # endpoint down, it does not move where the service is declared.
    assert service["options"].get("model_source"), name


@pytest.mark.parametrize("name", sorted(SHARING))
def test_the_ceiling_each_stack_hands_its_lower_run(name):
    """The carve, which is the lower run's ceiling at the gateway."""
    raw = _config(name)
    evaluation = raw["task_setup"]["options"]["evaluation"]
    assert evaluation["plugin"] == "layer", name
    budget = evaluation["options"]["budget"]
    assert budget["max_concurrent_gpus"] == SHARING[name], name
    # The parent's own ceiling is untouched by this: one card for the service
    # it holds, which is the card the runs below it now use.
    assert budget["max_gpu_per_lease"] == 1, name


def test_a_shared_service_is_not_the_default():
    """The operator asked for an option, so the other stacks must not have it."""
    asking = []
    for path in sorted(CONFIGS.glob("*.json")):
        service = json.loads(path.read_text(encoding="utf-8")).get("driver_service") or {}
        if service.get("shared_with_lower_layers"):
            asking.append(path.name)
    assert asking == sorted(SHARING), "sharing is opt-in; these are the configurations that opted in"
