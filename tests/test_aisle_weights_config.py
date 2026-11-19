"""The AISLE weights run trains under the conditions its candidates are measured under.

A weights run compares a LoRA adapter with the pristine base under one fixed
harness, so what it trains on and what it is scored on have to come from the
same serving conditions. These assertions pin that, because nothing in the
training path does: the recipe reaches TRL as a flat SFTConfig document and TRL
truncates a row longer than ``max_length`` rather than refusing it, so a
training length under the evaluation's own output allowance would quietly cut
the thinking the evaluation rewards.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "examples/run_configs/aisle_color_001_self_weights.json"
PROTOCOL = ROOT / "examples/task_packages/aisle_color_001_openloop/agent_protocol_weights.md"

#: What an evaluated session may produce, and the context it is served at.
OUTPUT_ALLOWANCE = 32768
CONTEXT = 131072
#: What the training length allows the prompt, on top of that output allowance.
PROMPT_ALLOWANCE = 8192
#: Tuning that cannot change what a candidate is measured on.
TUNABLE = ["/gradient_accumulation_steps", "/learning_rate", "/lora_alpha",
           "/num_train_epochs", "/per_device_train_batch_size"]


def load():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def test_the_evaluation_serves_one_context_and_one_output_allowance():
    config = load()
    driver = config["driver_service"]["options"]
    evaluation = config["task_setup"]["options"]["evaluation"]["options"]
    session = evaluation["session"]["environment"]
    assert driver["context"] == CONTEXT and driver["output_allowance"] == OUTPUT_ALLOWANCE
    assert session["RSI_DSH_CONTEXT_WINDOW"] == str(CONTEXT)
    assert session["RSI_MAX_TOKENS"] == str(OUTPUT_ALLOWANCE)
    assert evaluation["candidate_transport"]["options"]["max_output_tokens"] == OUTPUT_ALLOWANCE
    served = evaluation["candidate_service"]["server_args"]
    assert served[served.index("--max-model-len") + 1] == str(CONTEXT)


def test_training_covers_every_reply_the_evaluation_allows():
    recipe = load()["training"]["recipe"]
    # TRL truncates at max_length, so a length below prompt + output allowance
    # cuts a reply mid-thought instead of refusing the row that carries it.
    assert recipe["max_length"] == PROMPT_ALLOWANCE + OUTPUT_ALLOWANCE
    assert recipe["max_length"] > OUTPUT_ALLOWANCE
    assert recipe["max_length"] <= CONTEXT


def test_the_training_length_is_an_alignment_and_not_a_knob():
    training = load()["training"]
    # Both of these fail late when raised: after the data is written, after the
    # lease is held and after the base has been copied into it.
    assert "/max_length" not in training["mutable_fields"]
    assert "/lora_r" not in training["mutable_fields"]
    assert sorted(training["mutable_fields"]) == TUNABLE


def test_both_arms_think_and_neither_of_them_overrides_the_sampling():
    config = load()
    evaluation = config["task_setup"]["options"]["evaluation"]["options"]
    for served in (config["driver_service"]["options"]["server_args"],
                   evaluation["candidate_service"]["server_args"]):
        assert json.loads(served[served.index("--default-chat-template-kwargs") + 1]) == {
            "enable_thinking": True}
        assert served[served.index("--reasoning-parser") + 1] == "qwen3"
        # Sampling is the model's own generation config on both sides; an
        # override on one of them would decode the data the Agent generates
        # and the replies it is scored on differently.
        assert not [item for item in served
                    if item.startswith("--override-generation-config")
                    or item in ("--temperature", "--top-p", "--top-k", "--seed")]


def test_the_agent_is_told_to_keep_the_thinking_and_to_drop_what_is_too_long():
    text = PROTOCOL.read_text(encoding="utf-8")
    assert "<think>" in text and "reasoning_content" in text
    assert str(PROMPT_ALLOWANCE + OUTPUT_ALLOWANCE) in text
    assert "dropped, not" in text and "--rationale" in text
