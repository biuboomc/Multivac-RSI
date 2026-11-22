"""What the two Qwen3.8-27B self-iteration AIME runs must keep saying.

Both configurations gate on AIME 2025 and hold AIME 2026 out, which is a
property of the pair -- the package's gate split, the datasets the evaluation
binds, the final target, the arm order the held-out gain depends on, and what
the Agent is told. Each of those has already been wrong once, and none of them
is checked by the launch check, which reads neither the brief nor the arm order.
"""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "examples/task_packages/rsibench_aime_self27b"
#: Every one of the 64 layers, the 48 linear-attention ones included; measured
#: on the real 27B before it was adopted across the three self-iteration runs.
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"]
CONFIGS = ("rsibench_aime26_weights_27b_self", "rsibench_aime26_harness_27b_self")


def load(name):
    return json.loads((ROOT / "examples/run_configs" / (name + ".json")).read_text(encoding="utf-8"))


def spec():
    return json.loads((PACKAGE / "task_spec.json").read_text(encoding="utf-8"))["extra"]


def evaluation():
    return json.loads((PACKAGE / "evaluation.json").read_text(encoding="utf-8"))


def test_the_package_gates_on_2025_and_names_2026_as_its_held_out_split():
    extra = spec()
    assert extra["full_split"] == "full_30_2025" and extra["held_out_split"] == "full_30_2026"
    assert extra["target_model"] == "Qwen3.8-27B"
    assert [target["id"] for target in evaluation()["targets"]] == ["full_30_2025"]


@pytest.mark.parametrize("name", CONFIGS)
def test_each_run_binds_both_splits_and_measures_the_held_out_one(name):
    options = load(name)["task_setup"]["options"]
    assert load(name)["package"].endswith("rsibench_aime_self27b")
    datasets = options["evaluation"]["options"]["datasets"]
    assert set(datasets) == {"full_30_2025", "full_30_2026"}
    assert all(len(spec["sha256"]) == 64 for spec in datasets.values())
    # Neither dataset may be written into a tracked file; both are site paths.
    assert all(spec["path"].startswith("{site:") for spec in datasets.values())
    final = options["final"]
    assert final["target"]["split"] == "full_30_2026"
    # The second held-out measurement the formal-run rule asks for of the reference.
    assert final["report_targets"]["repeat"]["split"] == "full_30_2026"
    scope = final["report"]["scope"]
    assert "full_30_2025" in scope and "full_30_2026" in scope and "pre-training" in scope


@pytest.mark.parametrize("name", CONFIGS)
def test_the_gain_baseline_arm_is_measured_before_the_arms_compared_with_it(name):
    """A held-out gain is a difference against a reference measured in the same session.

    The final protocol and each report target score ``final.candidates`` in the
    order the configuration lists them, and a split's baseline receipt is written
    when its reference is scored. With ``selected`` first, the held-out
    measurement of the selected arm carried no ``accuracy_gain`` at all while the
    repeat of it did -- two measurements of one thing that could not be compared.
    """
    options = load(name)["task_setup"]["options"]
    candidates = options["final"]["candidates"]
    baseline_id = (options["evaluation"]["options"].get("reference_id")
                   or evaluation()["baseline"]["reference_id"])
    assert baseline_id in candidates
    assert candidates.index(baseline_id) < candidates.index("selected")


@pytest.mark.parametrize("name", CONFIGS)
def test_the_agent_is_told_which_year_it_is_scored_on(name):
    """``package_brief`` is false in both runs, so the opening brief is delivered
    only because the brief list names it; without it the Agent reads a protocol
    that never says the gate and its practice set are the same 30 problems."""
    agent = load(name)["task_setup"]["options"]["agent"]
    assert agent["package_brief"] is False
    assert agent["brief"][0] == "package:opening_brief.md"
    for entry in agent["brief"]:
        assert (PACKAGE / entry.split("package:", 1)[1]).is_file()
    goal = agent["inventory"]["goal"]
    assert "2025" in goal and "2026" in goal and "held-out" in goal


def test_the_weights_run_trains_every_layer_and_the_agent_cannot_change_that():
    training = load("rsibench_aime26_weights_27b_self")["training"]
    assert training["recipe"]["lora_target_modules"] == LORA_TARGETS
    assert "/lora_target_modules" not in training["mutable_fields"]
    # fla on torch 2.10 needs the compatibility shim's cache manager, which the
    # training lease only installs when the adapter configuration asks for it.
    assert training["adapter_config"]["triton_cache_manager"] == "same_directory"


def test_both_briefs_describe_the_gate_as_the_practice_year():
    protocol = (PACKAGE / "agent_protocol.md").read_text(encoding="utf-8")
    harness = (PACKAGE / "agent_protocol_harness.md").read_text(encoding="utf-8")
    opening = (PACKAGE / "opening_brief.md").read_text(encoding="utf-8")
    for text in (protocol, harness, opening):
        assert "2025" in text and "2026" in text
    # The sentence the earlier brief got wrong: it said the evaluation was 2026
    # and the practice problems a different year's.
    assert "a different year's problems, so these" not in protocol
    assert "the same problems the" in protocol
    assert ",".join(LORA_TARGETS) in protocol.replace("`", "")


#: What the Qwen3.8-27B card gives for thinking mode, which is the mode this
#: target runs in: the chat template turns thinking on whenever the request does
#: not say otherwise, and the proxy never says otherwise.
OFFICIAL_THINKING_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
#: Per call. The card's own agentic-harness evaluations use this; 4096 cut a
#: model whose reasoning effort defaults to xhigh off mid-thought.
OFFICIAL_MAX_TOKENS = 32768
#: Below the card's native 262,144. Requests are prompt plus at most
#: OFFICIAL_MAX_TOKENS, so a larger window buys nothing.
SERVED_CONTEXT = 131072


@pytest.mark.parametrize("name", CONFIGS)
def test_each_run_asks_for_the_output_length_and_window_the_card_expects(name):
    options = load(name)["task_setup"]["options"]["evaluation"]["options"]
    proxy, agent = options["proxy"], options["agent"]["kwargs"]
    assert proxy["fixed"]["max_tokens"] == OFFICIAL_MAX_TOKENS
    assert agent["llm_call_kwargs"]["max_tokens"] == OFFICIAL_MAX_TOKENS
    assert proxy["max_context"] == SERVED_CONTEXT
    # The proxy allows min(max_prompt, max_context - max_tokens); a max_prompt
    # left behind would cap the prompt well below the window that is served.
    assert proxy["max_prompt"] == SERVED_CONTEXT - OFFICIAL_MAX_TOKENS
    # And what the agent believes about the model has to be the same numbers,
    # or it trims its own history against the wrong budget.
    assert agent["model_info"]["max_input_tokens"] == proxy["max_prompt"]
    assert agent["model_info"]["max_output_tokens"] == OFFICIAL_MAX_TOKENS


@pytest.mark.parametrize("name", CONFIGS)
def test_the_sampling_is_the_cards_thinking_mode_and_nothing_else(name):
    """presence_penalty 1.5 is the card's *instruct* value; thinking mode is 0."""
    fixed = load(name)["task_setup"]["options"]["evaluation"]["options"]["proxy"]["fixed"]
    assert {key: fixed[key] for key in OFFICIAL_THINKING_SAMPLING} == OFFICIAL_THINKING_SAMPLING
    # The proxy requires exactly this key set, so an added penalty would be
    # refused at startup rather than ignored.
    assert set(fixed) == {"max_tokens", *OFFICIAL_THINKING_SAMPLING}


def test_the_harness_candidate_may_use_the_whole_output_length():
    """A ceiling left at 4096 would let the configured arm think and refuse the candidate the same."""
    options = load("rsibench_aime26_harness_27b_self")["task_setup"]["options"]
    assert options["evaluation"]["options"]["harness"]["sampling_bounds"]["max_tokens"] == [512, OFFICIAL_MAX_TOKENS]
    assert options["agent"]["inventory"]["sampling_bounds"]["max_tokens"] == [512, OFFICIAL_MAX_TOKENS]


def test_the_agents_own_inference_tool_is_not_the_narrower_one():
    """Self-distilled data from 4096-truncated traces would teach reasoning that stops mid-thought."""
    adapter = load("rsibench_aime26_weights_27b_self")["inference"]["adapter_config"]
    assert adapter["sampling"]["max_tokens"] == OFFICIAL_MAX_TOKENS
    assert adapter["engine_args"]["max_model_len"] >= OFFICIAL_MAX_TOKENS + 8192


@pytest.mark.parametrize("name", CONFIGS)
def test_the_timeouts_hold_the_longer_calls(name):
    """Measured on one card: 49.6 tokens/s, so one 32768-token call is about 661 s."""
    options = load(name)["task_setup"]["options"]["evaluation"]["options"]
    # The agent timeout (Harbor's, 3000 s, in the package) must be the one that
    # fires: a proxy that gives up first turns a slow call into an upstream
    # error instead of the scored AgentTimeoutError.
    assert options["proxy"]["timeout_s"] >= 3000
    # ceil(n_attempts * 30 problems / n_concurrent) waves, each capped by that
    # agent timeout, plus the serve start and the base copy.
    waves = -(-options["n_attempts"] * 30 // options["n_concurrent"])
    assert options["execution_timeout_s"] >= waves * 3000


def test_training_accepts_every_token_the_generation_may_produce():
    """4096 trained the model on traces cut mid-thought -- the behaviour evaluation scores 0.

    TRL reads the recipe as its own SFTConfig and this adapter never measures a
    row, so ``max_length`` is a truncation, not a filter: a self-distilled
    episode longer than it lost its ending, which is the part that answers. The
    ceiling is the batch window the same episodes were generated in, so nothing
    the model was allowed to produce is cut when it is trained on. The ceiling
    itself costs no memory -- the cost follows the longest record in a batch --
    which is why raising it is not the measurement that is still outstanding.
    """
    weights = load("rsibench_aime26_weights_27b_self")
    recipe, engine = weights["training"]["recipe"], weights["inference"]["adapter_config"]["engine_args"]
    assert recipe["max_length"] >= engine["max_model_len"]
    assert recipe["max_length"] >= OFFICIAL_MAX_TOKENS
    # An alignment constant, not a knob: the Agent cannot move it away from the
    # window its own data was generated in.
    assert "/max_length" not in weights["training"]["mutable_fields"]


def test_the_agents_generation_samples_exactly_as_the_evaluation_does():
    """Data sampled differently from the evaluation trains for a different model."""
    weights = load("rsibench_aime26_weights_27b_self")
    batch = dict(weights["inference"]["adapter_config"]["sampling"])
    fixed = weights["task_setup"]["options"]["evaluation"]["options"]["proxy"]["fixed"]
    # n is how many completions come back per item, not a sampling difference.
    batch.pop("n", None)
    assert batch == dict(fixed)


def test_the_protocol_states_the_length_the_drop_rule_and_where_the_thinking_goes():
    """The data is the Agent's own, so these three can only be said in the protocol.

    The Driver runs ``--reasoning-parser qwen3``: the Agent's own completions
    arrive with the thinking moved into ``reasoning_content`` and stripped from
    ``content``, so a target built from what it reads teaches the model not to
    think -- while the evaluation always has thinking on.
    """
    weights = load("rsibench_aime26_weights_27b_self")
    protocol = (PACKAGE / "agent_protocol.md").read_text(encoding="utf-8")
    infer = (PACKAGE / "agent_infer.md").read_text(encoding="utf-8")
    assert str(weights["training"]["recipe"]["max_length"]) in protocol
    assert str(OFFICIAL_MAX_TOKENS) in protocol and str(OFFICIAL_MAX_TOKENS) in infer
    assert "DROP" in protocol and "--rationale" in protocol
    assert "reasoning_content" in protocol
    assert "enable_thinking" in protocol and "enable_thinking" in infer
    # The stale ceilings the two documents carried, which is what made a 4096
    # training length look deliberate.
    assert "4096" not in infer
    assert "4096 " not in protocol
    assert "--reasoning-parser" in json.dumps(weights["driver_service"]["options"]["server_args"])


def test_the_weights_run_declares_the_measured_prompt_headroom():
    """The bound replaced a written decline, and its numbers are measured ones.

    The sample is the 15 training datasets the Agents of five finished AIME26
    weights runs actually submitted -- 18314 records, each a whole packed
    episode -- measured with this run's own target checkpoint and chat template
    through the platform's own filter code (the ``Measure`` class of
    ``multivac_rsi.training.LENGTH_FILTER_SOURCE``): prompt p50 689, p90 1128, p99
    2237, max 4898, longest whole record 4995. 16384 is 3.3x that maximum.

    Both halves of the floor are pinned here because neither is checkable
    anywhere else: the platform cannot confirm a headroom covers the prompts
    the evaluation really sends -- the filter's dropped count is the only
    evidence after the fact -- and a headroom nobody measured reads exactly
    like one somebody did. So the note's provenance is pinned with the number.
    """
    from multivac_rsi.training import evaluation_training_bound

    weights = load("rsibench_aime26_weights_27b_self")
    evaluation = weights["task_setup"]["options"]["evaluation"]
    assert "sequence_length_floor" not in weights["training"], (
        "the decline was a placeholder for this measurement, not a second way to say it")

    block = evaluation["training_sequence_bound"]
    bound = evaluation_training_bound(evaluation)
    assert bound["prompt_headroom_tokens"] == 16384
    # The cap is not declared here: the platform reads the field harbor itself
    # enforces, so there is no second copy of it to go stale.
    assert "output_cap_tokens" not in block
    assert bound["output_cap_tokens"] == OFFICIAL_MAX_TOKENS
    assert bound["output_cap_from"].startswith("proxy.fixed.max_tokens")
    assert bound["floor"] == 16384 + OFFICIAL_MAX_TOKENS
    assert weights["training"]["recipe"]["max_length"] == bound["floor"]

    # What the numbers were computed under, as values of this evaluation: the
    # prompt of a record carries the replies of its earlier turns, so it grows
    # with the completion allowance and the headroom cannot be carried across a
    # change to it. The platform refuses the run when one of these has moved.
    options = evaluation["options"]
    assert block["assumes"] == {
        "proxy.fixed.max_tokens": options["proxy"]["fixed"]["max_tokens"],
        "agent.kwargs.model_info.max_input_tokens":
            options["agent"]["kwargs"]["model_info"]["max_input_tokens"],
        "agent.kwargs.max_turns": options["agent"]["kwargs"]["max_turns"]}

    note = block["note"]
    for traceable in ("18314", "4898", "v02gpu-c2-aime26-20261113c", "-20261117a",
                      "LENGTH_FILTER_SOURCE"):
        assert traceable in note, traceable
    # The projection that sized the margin is an envelope, not a prediction, and
    # the note has to say so with the measurement that shows it: of 50383
    # assistant messages in the same datasets none lies in 3900-4096, so those
    # replies were not written against the old allowance and multiplying them by
    # the ratio the allowance grew by projects a tail nobody has observed.
    for envelope in ("50383", "3900-4096", "envelope"):
        assert envelope in note, envelope
    # And what the sample does not cover, so its size does not read as coverage:
    # every one of the five runs served 4096, which is the one dimension the
    # extrapolation turns on.
    for uncovered in ("volume, not coverage", "driver"):
        assert uncovered in note, uncovered

    # 0.0, so a record past the floor fails the job loudly on the first one and
    # the receipt carries the real distribution. A threshold above zero would
    # license real dropping on the strength of that projected tail, and one
    # number cannot both buy margin for the headroom and permit the loss -- the
    # distribution under the new allowance has been measured by nobody, and
    # 2026-11-19 points an unmeasured distribution at the loud failure.
    assert weights["training"]["adapter_config"]["max_dropped_fraction"] == 0.0
