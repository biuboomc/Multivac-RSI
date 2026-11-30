"""Task behaviour lives in example configs; the site profile binds only the deployment."""
import importlib.util
import json
import re
from pathlib import Path

import pytest

from multivac_rsi_runtime_rjob.deployment import RJOB_FIELDS

ROOT = Path(__file__).resolve().parents[1]
FIVE_TASKS = ("rsibench_gpqa", "godel_gpqa_drop", "posttrain_aime2025", "ai4ai_dpo", "aar_sycophancy")
CPU_SOLVER_TASKS = ("roadef2020_rte_maintenance", "epfl_lut6_synthesis", "roadef2026_segment_routing",
                    "miplib2017_primal", "iea37_wind_layout") + tuple(
    sorted(p.name for p in (ROOT / "examples/task_packages").glob("fewshots_p0*")))
#: The run configs whose numbers are published, and which therefore require the
#: Agent's own native trace: a run we draw conclusions from without the
#: trajectory behind them is not a passed run, and under ``required`` it fails
#: at session end rather than completing quietly. Smoke and example configs
#: stay ``optional`` on purpose. The four AISLE task packages have eight run
#: configs between them (docs/AISLE_UPSTREAM_FIDELITY.md), AIME26 has its
#: weights variant, its harness variant and the layer stack the single-layer
#: run is published against, and CUA contributes the two full WildClawBench
#: templates -- its OSWorld configs are smoke-only, so none of them is here.
CONCLUSION_BEARING = frozenset(
    [f"{task}_configured" for task in FIVE_TASKS]
    + [f"aisle_color_{name}_{variant}" for name in ("001", "4targets", "safety")
       for variant in ("openloop_configured", "self_harness")]
    + ["aisle_pka_estimation_static_configured", "aisle_pka_estimation_self_harness",
       "rsibench_aime26_configured", "rsibench_aime26_harness_configured", "layered_aime26",
       "self_openclaw_wildclawbench_full", "self_outer_openclaw_wildclawbench_full",
       "robocasa365_harness_configured", "lm_eval_group_score"])
EXAMPLES = ([f"{task}_configured" for task in FIVE_TASKS] + ["self_weights_gpqa", "self_weights_gpqa_chain", "self_adapter_gpqa_chain",
             "self_harness_gpqa",
             "self_osworld_harness_smoke", "self_outer_osworld_harness_smoke",
             "self_openclaw_wildclawbench_smoke", "self_outer_openclaw_wildclawbench_smoke",
             "self_openclaw_wildclawbench_full", "self_outer_openclaw_wildclawbench_full"]
            + [f"{task}_configured" for task in CPU_SOLVER_TASKS])


def launcher():
    spec = importlib.util.spec_from_file_location("launch_example", ROOT / "scripts/launch_example.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rjob_sections(value):
    if isinstance(value, dict):
        if value.get("backend") == "rjob":
            yield value
        for item in value.values():
            yield from rjob_sections(item)
    elif isinstance(value, list):
        for item in value:
            yield from rjob_sections(item)


SITE = ROOT / "examples/sites/example.json"
def wrapper_of(argv):
    """The launch wrapper out of an issued argv: all of it before the python it execs.

    Read this way rather than sliced by a count. The profile used to be a
    positional argument of the wrapper and is now inside the script text, so
    the wrapper is four elements in one shape and five in the other -- and a
    test that took a fixed number measured the wrong command in whichever
    shape it was not written for, which is how the first version of this
    passed for the wrong reason. ``-m`` is the controller command's own second
    element, and the element before it is the python that runs it.
    """
    return argv[:argv.index("-m") - 1]


def site(tmp_path):
    profile = json.loads(SITE.read_text(encoding="utf-8"))
    values = {**profile["values"], "container_engine": "docker", "container_proxy_host": profile["control_host"],
              "wildclawbench_root": str(tmp_path / "wildclawbench"),
              "wildclawbench_openclaw_image": "wildclawbench@sha256:" + "0" * 64}
    return {**profile, "values": values, "runs_root": str(tmp_path / "runs"), "records_root": str(tmp_path / "records")}


@pytest.mark.parametrize("example", EXAMPLES)
def test_site_binding_fills_every_placeholder_without_changing_task_settings(tmp_path, example):
    module = launcher()
    profile = module.load_site(SITE)
    raw = json.loads(module.bind_values((ROOT / "examples/run_configs" / f"{example}.json").read_text(encoding="utf-8"),
                                        profile))
    config = module.derive_launch(site(tmp_path), ROOT, example, "run-x")
    text = json.dumps(config)
    assert "REPLACE_WITH_CONTROL_HOST" not in text and "NEW_RUN_ID" not in text and "{config_dir}" not in text
    assert config["run_dir"] == str(tmp_path / "runs/run-x") and config["agent"]["session_id"] == "run-x"
    assert config["agent"]["worker"]["runtime_source_root"] == str(ROOT)
    assert config["agent"]["worker"]["gate"]["advertise_host"] == profile["control_host"]
    assert config["agent"]["driver_transport"]["advertise_host"] == profile["control_host"]
    # Every rjob section, including task-setup evaluator compute, gets the site's deployment values.
    sections = list(rjob_sections(config))
    assert len(sections) == len(list(rjob_sections(raw))) >= 1
    for section in sections:
        for name, option in RJOB_FIELDS.items():
            assert section["options"][option] == profile[name]
    # Driver, retries, transport bounds and evidence come from the task config,
    # except the placeholders binding is there to fill in.
    for field in ("driver", "evidence", "timeout_s"):
        assert config["agent"][field] == raw["agent"][field]
    for name, value in raw["agent"]["env"].items():
        bound = config["agent"]["env"][name]
        if "REPLACE_WITH_" in value:
            assert "REPLACE_WITH_" not in bound, name
        else:
            assert bound == value, name
    assert config["agent"]["driver_transport"]["options"] == raw["agent"]["driver_transport"]["options"]


@pytest.mark.parametrize("example", EXAMPLES)
def test_examples_carry_the_validated_agent_runtime(example):
    agent = json.loads((ROOT / "examples/run_configs" / f"{example}.json").read_text(encoding="utf-8"))["agent"]
    assert agent["driver_transport"]["kind"] == "budgeted_proxy"
    # A config whose numbers are published insists on the Agent's own
    # trajectory: a run without that evidence is not a passed run, and under
    # ``required`` it fails at session end. Smoke and example configs keep it
    # best-effort, which 6afdbfd5 made visible either way.
    assert agent["evidence"]["native_trace"] == (
        "required" if example in CONCLUSION_BEARING else "optional")
    # The checkpoint is a separate policy and only the five formal
    # reproductions insist on it: only the DSH engine declares
    # ``native_checkpoint_export``, so ``required`` is refused before the
    # session starts on any other engine.
    assert agent["evidence"]["native_checkpoint"] == (
        "required" if example in {f"{task}_configured" for task in FIVE_TASKS} else "optional")
    assert int(agent["env"]["RSI_DRIVER_RETRIES"]) > 0
    # An example may give its Agent the web, because some tasks are about what is
    # published now, but never by naming a proxy: that is the site's own value.
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        if name in agent["env"]:
            assert agent["env"][name] == "REPLACE_WITH_EGRESS_PROXY", name
            assert "REPLACE_WITH_CONTROL_HOST" in agent["env"]["NO_PROXY"], "the gate is not proxied"


def test_existing_run_directory_is_refused(tmp_path):
    module = launcher()
    profile = site(tmp_path)
    (tmp_path / "runs/run-x").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        module.derive_launch(profile, ROOT, EXAMPLES[0], "run-x")


@pytest.mark.parametrize("proxy", ["socks5://h:1", "http://", "10.0.0.10:17890", "http://h:1/path", 17890])
def test_site_egress_proxy_must_be_an_http_proxy_url(tmp_path, proxy):
    module = launcher()
    path = tmp_path / "site.json"
    path.write_text(json.dumps({**site(tmp_path), "egress_proxy": proxy}), encoding="utf-8")
    with pytest.raises(ValueError, match="egress_proxy"):
        module.load_site(path)


def test_site_values_fill_their_placeholders_and_must_exist(tmp_path):
    module = launcher()
    profile = site(tmp_path)
    config = module.derive_launch(profile, ROOT, "iea37_wind_layout_configured", "run-v")
    values = profile["values"]
    assert config["agent"]["driver"]["base_url"] == values["llm_gateway"]
    assert config["agent"]["worker"]["image"].startswith(values["user_images"] + "@sha256:")
    assert config["task_setup"]["options"]["sources"]["data"]["path"] == values["rsi_root"] + "/source/sources/iea37_wind_layout"
    assert "{site:" not in json.dumps(config)
    profile["values"] = {name: value for name, value in values.items() if name != "llm_gateway"}
    with pytest.raises(ValueError, match="needs the site profile's values.llm_gateway"):
        module.derive_launch(profile, ROOT, "iea37_wind_layout_configured", "run-w")
    path = tmp_path / "site.json"
    path.write_text(json.dumps({**profile, "values": {"Bad-Name": "x"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="site values"):
        module.load_site(path)


def test_committed_examples_carry_no_site_values():
    # Hosts, storage paths and registries come from the local site profile, never from a committed example.
    literal = re.compile(r"\b\d{1,3}(\.\d{1,3}){3}\b|^/mnt/|^/home/|registry\.|\.pjlab\.")
    for path in [*(ROOT / "examples/run_configs").glob("*.json"), *(ROOT / "examples/config_fragments").glob("*.json")]:
        def strings(value):
            if isinstance(value, dict):
                for item in value.values():
                    yield from strings(item)
            elif isinstance(value, list):
                for item in value:
                    yield from strings(item)
            elif isinstance(value, str):
                yield value
        local = ("127.0.0.1", "0.0.0.0")
        found = [s for s in strings(json.loads(path.read_text(encoding="utf-8")))
                 if literal.search(s.replace(local[0], "").replace(local[1], ""))]
        assert not found, (path.name, found[:3])


def test_site_profile_rejects_unknown_fields(tmp_path):
    module = launcher()
    path = tmp_path / "site.json"
    path.write_text(json.dumps({**site(tmp_path), "driver_model": "x"}), encoding="utf-8")
    with pytest.raises(ValueError, match="known fields"):
        module.load_site(path)


@pytest.mark.parametrize("field", sorted(RJOB_FIELDS))
def test_rjob_examples_require_every_site_rjob_field(tmp_path, field):
    module = launcher()
    profile = site(tmp_path)
    profile.pop(field)
    with pytest.raises(ValueError, match=f"lacks rjob fields: {field}"):
        module.derive_launch(profile, ROOT, EXAMPLES[0], "run-x")


def test_credentials_reach_the_controller_environment_only(tmp_path):
    module = launcher()
    key = tmp_path / "key"
    key.write_text("sk-private\n", encoding="utf-8")
    profile = {**site(tmp_path), "tmp_root": str(tmp_path / "tmp"), "credential_files": {"RSI_DRIVER_KEY": str(key)}}
    env = module.controller_env(profile, ROOT, "run-x")
    assert env["RSI_DRIVER_KEY"] == "sk-private"
    assert env["TMPDIR"] == str(tmp_path / "tmp/rsi-run-x") and profile["no_proxy"][0] in env["no_proxy"]
    config = module.derive_launch(profile, ROOT, EXAMPLES[0], "run-x")
    assert "sk-private" not in json.dumps(config)


def test_self_iteration_launch_resolves_generation_inputs_and_parent(tmp_path):
    module = launcher()
    from multivac_rsi.run_config import RunConfig

    config = module.derive_launch(site(tmp_path), ROOT, "self_harness_gpqa", "gen0")
    iteration = config["self_iteration"]
    assert iteration["initial"]["harness"] == str(ROOT / "examples/self_iteration/gpqa_harness_gen0")
    assert "parent" not in iteration
    openclaw = module.derive_launch(site(tmp_path), ROOT, "self_openclaw_wildclawbench_smoke", "openclaw-gen0")
    assert openclaw["self_iteration"]["subject"] == "harness"
    assert openclaw["self_iteration"]["initial"]["harness"] == {
        "path": str(ROOT / "examples/self_iteration/wildclawbench_openclaw_gen0"),
        "scope": "target_agent", "runtime": "openclaw",
    }
    assert openclaw["task_setup"]["options"]["baseline_before_agent"] is True
    from multivac_rsi.run_config import RunConfig
    openclaw_path = tmp_path / "openclaw-launch.json"
    openclaw_path.write_text(json.dumps(openclaw), encoding="utf-8")
    parsed_openclaw = RunConfig.load(openclaw_path)
    parsed_harness = parsed_openclaw.self_iteration["state"]["generation"]["harness"]
    assert parsed_harness["scope"] == "target_agent" and parsed_harness["runtime"] == "openclaw"
    parsed_openclaw.check()
    # The harness generation is driven by the external Driver; sessions reach it through the Host proxy.
    assert "driver_service" not in config
    assert config["task_setup"]["options"]["evaluation"]["options"]["driver_transport"]["advertise_host"] == \
        site(tmp_path)["control_host"]
    inner = module.derive_launch(site(tmp_path), ROOT, "self_osworld_harness_smoke", "osworld-inner")
    assert inner["self_iteration"]["initial"]["harness"] == {
        "path": str(ROOT / "examples/self_iteration/osworld_target_gen0"),
        "scope": "target_agent", "runtime": "osworld",
    }
    inner_path = tmp_path / "osworld-inner-launch.json"
    inner_path.write_text(json.dumps(inner), encoding="utf-8")
    parsed_inner = RunConfig.load(inner_path)
    assert parsed_inner.self_iteration["state"]["generation"]["harness"]["scope"] == "target_agent"
    assert parsed_inner.self_iteration["state"]["generation"]["harness"]["runtime"] == "osworld"
    parsed_inner.check()
    outer = module.derive_launch(site(tmp_path), ROOT, "self_outer_osworld_harness_smoke", "osworld-outer")
    assert outer["self_iteration"]["initial"]["harness"] == {
        "path": str(ROOT / "examples/self_iteration/osworld_outer_dsh_gen0"),
        "scope": "outer_rsi_agent", "runtime": "dsh",
    }
    outer_path = tmp_path / "osworld-outer-launch.json"
    outer_path.write_text(json.dumps(outer), encoding="utf-8")
    parsed_outer = RunConfig.load(outer_path)
    assert parsed_outer.self_iteration["state"]["generation"]["harness"]["scope"] == "outer_rsi_agent"
    assert parsed_outer.task_setup_options["evaluation"]["options"]["inner_seed_source"] == "inner_seed_harness"
    parsed_outer.check()
    outer = module.derive_launch(site(tmp_path), ROOT, "self_outer_openclaw_wildclawbench_smoke", "outer-gen0")
    assert outer["self_iteration"]["initial"]["harness"] == {
        "path": str(ROOT / "examples/self_iteration/wildclawbench_outer_dsh_gen0"),
        "scope": "outer_rsi_agent", "runtime": "dsh",
    }
    outer_path = tmp_path / "outer-launch.json"
    outer_path.write_text(json.dumps(outer), encoding="utf-8")
    parsed_outer = RunConfig.load(outer_path)
    assert parsed_outer.self_iteration["state"]["generation"]["harness"]["scope"] == "outer_rsi_agent"
    parsed_outer.check()
    options = outer["task_setup"]["options"]["evaluation"]["options"]
    assert options["inner_seed_source"] == "inner_seed_harness"
    parsed_options = parsed_outer.task_setup_options["evaluation"]["options"]
    assert parsed_options["outer_driver"]["model"] == "deepseek-v4.1-flash"
    full = module.derive_launch(site(tmp_path), ROOT, "self_openclaw_wildclawbench_full", "openclaw-full")
    full_options = full["task_setup"]["options"]["evaluation"]["options"]
    assert full_options["task_profile"] == full_options["split"] == "all_tasks_v1"
    full_outer = module.derive_launch(site(tmp_path), ROOT, "self_outer_openclaw_wildclawbench_full", "outer-full")
    assert full_outer["task_setup"]["options"]["evaluation"]["options"]["task_profile"] == "all_tasks_v1"
    assert full_outer["self_iteration"]["promotion"]["mode"] == "after_final"
    weights = module.derive_launch(site(tmp_path), ROOT, "self_weights_gpqa_chain", "w0")
    assert weights["driver_service"]["options"]["runtime_source_root"] == str(ROOT / "examples/run_configs/../..")
    assert weights["self_iteration"]["promotion"]["mode"] == "always"
    with pytest.raises(ValueError, match="no promotion decision"):
        module.derive_launch(site(tmp_path), ROOT, "self_harness_gpqa", "gen1", "gen0")
    decided = tmp_path / "runs/gen0/control/self_iteration"
    decided.mkdir(parents=True)
    (decided / "promotion.json").write_text("{}")
    child = module.derive_launch(site(tmp_path), ROOT, "self_weights_gpqa", "gen1", "gen0")
    assert child["self_iteration"]["parent"] == str(tmp_path / "runs/gen0")
    with pytest.raises(ValueError, match="requires an example with a self_iteration"):
        module.derive_launch(site(tmp_path), ROOT, EXAMPLES[0], "other", "gen0")


def test_layered_example_binds_the_base_task_and_reloads_itself_per_layer(tmp_path):
    from multivac_rsi.config_snapshot import thaw_json
    from multivac_rsi.run_config import RunConfig
    from multivac_rsi.task_evaluations.layer import LayerEvaluation
    module = launcher()
    config = module.derive_launch(site(tmp_path), ROOT, "layered_gpqa", "run-x")
    text = json.dumps(config)
    assert "REPLACE_WITH_CONTROL_HOST" not in text and "NEW_RUN_ID" not in text and "{config_dir}" not in text
    path = tmp_path / "launch.json"
    path.write_text(json.dumps(config))
    top = RunConfig.load(path)
    options = thaw_json(top.task_setup_options)["evaluation"]["options"]
    base = options["base_config"]
    # The base task keeps its own placeholders; its run binds them.
    assert "{run_dir}" in json.dumps(base["compute"]) and base["package"].endswith("rsibench_gpqa_diamond")
    assert base["training"] and Path(base["agent"]["harness_profile"]).is_dir()
    assert len(options["layers"]) == 3 and options["propagate_up"] is True
    host = type("Host", (), {})()
    for index in (3, 2, 1):
        plugin = LayerEvaluation(**options)
        assert plugin.index == index
        host.run_config = RunConfig.load(path, overlay=[{"run_dir": str(tmp_path / f"L{index}")}])
        source, patches, harness, is_layer = plugin._lower(host)
        assert harness.is_dir() and is_layer is (index > 1)
        # The lower run gets its own platform binding (ChildRunService refuses these in patches).
        assert not any(key in patch for patch in patches for key in ("run_dir", "child_control"))
        if not is_layer:
            assert source is options["base_config"] or source == options["base_config"]
            loaded = tmp_path / "base.json"
            loaded.write_text(json.dumps(source))
            base_run = RunConfig.load(loaded, overlay=[*patches, {"run_dir": str(tmp_path / "L0")}])
            base_run.check()
            # The access preset file and the round policy both reach the base task.
            overrides = thaw_json(base_run.task_setup_options)["overrides"]
            assert overrides["stop"]["max_attempts"] == 20 and overrides["service_only_roles"] == ["train"]
            assert base_run.inference and base_run.framework_images
            break
        lower = RunConfig.load(source, overlay=patches)
        lower.check()
        options = thaw_json(lower.task_setup_options)["evaluation"]["options"]
        assert len(options["layers"]) == index - 1
    for section in rjob_sections(config):
        assert section["options"]["charged_group"]


def test_base_config_must_name_an_example(tmp_path):
    module = launcher()
    config = {"task_setup": {"options": {"evaluation": {"options": {"base_config": "/etc/passwd"}}}}}
    with pytest.raises(ValueError, match="example run config"):
        module._bind_children(config, site(tmp_path), ROOT, "run-x", ROOT / "examples/run_configs")


def test_a_base_patch_file_reaches_the_lower_layer_bound(tmp_path):
    """A patch named by a path used to reach the compute backend unbound.

    The layer plugin reads such a file while the controller runs from the
    snapshot, which has no site profile in it, so binding has to happen here.
    """
    module = launcher()
    config = module.derive_launch(site(tmp_path), ROOT, "layered_gpqa", "run-b")
    patches = config["task_setup"]["options"]["evaluation"]["options"]["base_patch"]
    assert patches and all(isinstance(patch, dict) for patch in patches), \
        "a base_patch file must be read and bound at launch, not left as a path"
    assert "{site:" not in json.dumps(config), \
        "a bound configuration carries no site placeholder, in a patch or anywhere else"
    # Two of the fragments this example names carry {site:user_images} and
    # {site:rsi_root}; the profile's own values must stand in their place.
    values = json.loads(SITE.read_text(encoding="utf-8"))["values"]
    bound = json.dumps(patches)
    assert values["user_images"] in bound and values["rsi_root"] in bound


def test_a_base_patch_file_must_name_an_example(tmp_path):
    module = launcher()
    config = {"task_setup": {"options": {"evaluation": {"options": {"base_patch": ["/etc/passwd"]}}}}}
    with pytest.raises(ValueError, match="base_patch file"):
        module._bind_children(config, site(tmp_path), ROOT, "run-x", ROOT / "examples/run_configs")


def test_an_inline_base_patch_is_left_as_it_is(tmp_path):
    module = launcher()
    inline = {"agent": {"env": {"RSI_DRIVER_RETRIES": "60"}}}
    config = {"task_setup": {"options": {"evaluation": {"options": {"base_patch": [inline]}}}}}
    module._bind_children(config, site(tmp_path), ROOT, "run-x", ROOT / "examples/run_configs")
    assert config["task_setup"]["options"]["evaluation"]["options"]["base_patch"] == [inline]


def test_fragments_patch_the_bound_example_in_order(tmp_path):
    from multivac_rsi.config_snapshot import thaw_json
    from multivac_rsi.run_config import RunConfig
    module = launcher()
    config = module.derive_launch(site(tmp_path), ROOT, "layered_gpqa_base", "run-p",
                                  patches=["framework_images_vllm_minicpm", "inference_vllm_minicpm",
                                           "gpqa_access_open_setup", "agent_without_harness_profile",
                                           "gpqa_access_smoke_setup"])
    assert "harness_profile" not in config["agent"] and config["inference"]["training_outputs"] is True
    path = tmp_path / "launch.json"
    path.write_text(json.dumps(config))
    loaded = RunConfig.load(path)
    loaded.check()
    options = thaw_json(loaded.task_setup_options)
    assert options["agent"]["brief"][-1] == "package:agent_protocol_access_smoke.md"
    assert options["overrides"]["service_only_roles"] == [] and options["overrides"]["stop"]["mode"] == "agent_decides"
    assert options["evaluation"]["options"]["candidate_source"] == "agent"
    with pytest.raises(ValueError, match="unknown config fragment"):
        module.derive_launch(site(tmp_path), ROOT, "layered_gpqa_base", "run-q", patches=["nope"])


def test_single_layer_aime_is_the_l0_of_the_layered_stack(tmp_path):
    from multivac_rsi.child_runs import merge_overlay
    from multivac_rsi.run_config import RunConfig
    layered = json.loads((ROOT / "examples/run_configs/layered_aime26.json").read_text(encoding="utf-8"))
    options = layered["task_setup"]["options"]["evaluation"]["options"]
    # The layer plugin hands its lower run base_patch plus the carved budget; the fragment is exactly that.
    lower = merge_overlay(options["base_patch"][0], {"task_setup": {"options": {"overrides": {"budget": options["budget"]}}}})
    single_layer = ("agent_aime_l0_deepseek", "aime26_stop_attempts_5_20")
    fragment = {}
    for name in single_layer:
        fragment = merge_overlay(fragment, json.loads(
            (ROOT / "examples/config_fragments" / (name + ".json")).read_text(encoding="utf-8")))
    assert fragment == lower
    config = launcher().derive_launch(site(tmp_path), ROOT, Path(options["base_config"]).stem, "run-s",
                                      patches=["agent_aime_l0_deepseek", "aime26_stop_attempts_5_20"])
    harness = Path(config["agent"]["harness_profile"])
    assert harness.resolve() == (ROOT / "examples/multilayer/aime_l0/harness").resolve() and harness.is_dir()
    path = tmp_path / "launch.json"
    path.write_text(json.dumps(config))
    RunConfig.load(path).check()


@pytest.mark.parametrize("agent, score_names, stack_names, harness", [
    ("agent_claude_code", ["agent_model_claude_opus5", "aime26_stop_score_06"],
     ["agent_model_claude_opus5", "layered_aime26_opus5_setup"], "claude-code"),
    ("agent_codex", ["agent_driver_gpt6_sol", "aime26_stop_score_08"],
     ["agent_driver_gpt6_sol_model_only", "layered_aime26_gpt6_setup"], "codex")])
def test_aime_model_runs_share_one_l0_with_a_score_stop(tmp_path, agent, score_names, stack_names, harness):
    """The model and the stop are separate fragments now; together they are the
    run that one bundled fragment used to be."""
    from multivac_rsi.child_runs import apply_overlays, merge_overlay
    from multivac_rsi.run_config import RunConfig

    def fragment(name):
        return json.loads((ROOT / "examples/config_fragments" / f"{name}.json").read_text(encoding="utf-8"))
    score = apply_overlays({}, [fragment(name) for name in score_names])
    stack = apply_overlays({}, [fragment(name) for name in stack_names])
    layered = json.loads((ROOT / "examples/run_configs/layered_aime26.json").read_text(encoding="utf-8"))
    lower = stack["task_setup"]["options"]["evaluation"]["options"]
    # The L0 takes the single-layer patches in the same order; the layer plugin carves its budget.
    assert lower["base_patch"][:2] == [layered["task_setup"]["options"]["evaluation"]["options"]["base_patch"][0],
                                       fragment(agent)]
    # The third patch is the top layer's own model and stop. Compare it applied,
    # not as an object: a patch carrying a null cannot be reconstructed by
    # merging, because RFC 7396 removes the key rather than recording it.
    assert apply_overlays({}, [lower["base_patch"][2]]) == merge_overlay(
        score, {"task_setup": {"options": {"overrides": {"budget": None}}}})
    assert lower["budget"] == score["task_setup"]["options"]["overrides"]["budget"]
    assert stack["agent"]["driver"] == score["agent"]["driver"]
    module = launcher()
    single = module.derive_launch(site(tmp_path), ROOT, "rsibench_aime26_configured", "run-s",
                                  patches=["agent_aime_l0_deepseek", "aime26_stop_attempts_5_20",
                                           agent, *score_names])
    top = module.derive_launch(site(tmp_path), ROOT, "layered_aime26", "run-l",
                               patches=[agent, *stack_names])
    options = top["task_setup"]["options"]["evaluation"]["options"]
    base = apply_overlays(options["base_config"], [*options["base_patch"],
                          {"task_setup": {"options": {"overrides": {"budget": options["budget"]}}}}])
    assert {**base, "run_dir": None} == {**single, "run_dir": None}
    assert base["agent"]["harness"] == top["agent"]["harness"] == harness
    stop = score["task_setup"]["options"]["overrides"]["stop"]
    assert base["task_setup"]["options"]["overrides"]["stop"] == {k: v for k, v in stop.items() if v is not None}
    for name, config in (("single", single), ("top", top), ("base", base)):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(config))
        RunConfig.load(path).check()


def test_fragments_bind_site_values_and_need_the_fields_they_name(tmp_path):
    module = launcher()
    profile = site(tmp_path)
    config = module.derive_launch(profile, ROOT, "rsibench_aime26_configured", "run-w",
                                  patches=["agent_claude_code", "agent_web_access"])
    env = config["agent"]["env"]
    assert env["HTTPS_PROXY"] == env["http_proxy"] == profile["egress_proxy"]
    # The driver proxy and the agent gate on the control host stay direct.
    assert env["NO_PROXY"].split(",") == env["no_proxy"].split(",") == ["localhost", "127.0.0.1", profile["control_host"]]
    assert json.loads(env["RSI_HARNESS_SETTINGS"])["permissions"]["deny"] == ["WebSearch"]
    assert "REPLACE_WITH" not in json.dumps(config)
    profile.pop("egress_proxy")
    with pytest.raises(ValueError, match="needs the site profile's egress_proxy"):
        module.derive_launch(profile, ROOT, "rsibench_aime26_configured", "run-v", patches=["agent_web_access"])


def test_a_site_may_record_how_an_operator_reaches_it(tmp_path):
    """The console prints a tunnel command, and nothing in the running process
    knows what to put in it: the address a session arrived on is the server's
    own, and behind a gateway it cannot be dialled back. Only the deployment
    knows the name an operator's ssh config reaches it by."""
    module = launcher()
    path = tmp_path / "site.json"
    path.write_text(json.dumps({**site(tmp_path), "operator_ssh": "operator@gateway.example.org"}),
                    encoding="utf-8")
    assert module.load_site(path)["operator_ssh"] == "operator@gateway.example.org"
    # It is optional, but an empty one would print a command ending in nothing.
    path.write_text(json.dumps({**site(tmp_path), "operator_ssh": ""}), encoding="utf-8")
    with pytest.raises(ValueError):
        module.load_site(path)


def test_a_site_may_record_where_a_browser_reaches_its_ports(tmp_path):
    """A template with no {port} in it would be an address for the wrong port."""
    module = launcher()
    path = tmp_path / "site.json"
    good = "https://console.example.org/workspace/w-1/jupyter/proxy/{port}/"
    path.write_text(json.dumps({**site(tmp_path), "web_public_base": good}), encoding="utf-8")
    assert module.load_site(path)["web_public_base"] == good
    # A proxy serving one fixed path has no port to substitute, so an address
    # without "{port}" is as valid as a template.
    fixed = "https://console.example.org/runs/"
    path.write_text(json.dumps({**site(tmp_path), "web_public_base": fixed}), encoding="utf-8")
    assert module.load_site(path)["web_public_base"] == fixed
    for bad in ("console.example.org/proxy/{port}/", "ftp://console.example.org/runs/", ""):
        path.write_text(json.dumps({**site(tmp_path), "web_public_base": bad}), encoding="utf-8")
        with pytest.raises(ValueError):
            module.load_site(path)


def _staged_launch(module, monkeypatch, tmp_path, *, check_rc=0, started=None, uncommitted=None,
                   commands=None):
    """main() without a git archive, a plugin check or a controller.

    ``uncommitted``: ``None`` reports a clean checkout (the tests run in
    somebody's working tree, and a launch refuses one that differs from HEAD,
    so the default keeps a test measuring what it is about); a list reports
    those paths; ``False`` leaves the real reading in place, for a test that
    wants it.
    """
    # No storage section: a tmp_path runs root is never above a deployment's floor.
    profile = {name: value for name, value in site(tmp_path).items() if name != "storage"}
    (tmp_path / "runs").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(module, "load_site", lambda path: profile)
    monkeypatch.setattr(module, "snapshot", lambda given: (ROOT, "0000000"))
    if uncommitted is not False:
        monkeypatch.setattr(module, "uncommitted_paths", lambda: list(uncommitted or []),
                            raising=False)
    # The profile this launch was given is passed down now (MULTIVAC_RSI_SITE_PROFILE),
    # so the stub takes it too.
    monkeypatch.setattr(module, "controller_env", lambda given, snap, run_id, profile=None: {})

    class _Checked:
        returncode = check_rc

    class _Started:
        pid = 4242

    real_run = module.subprocess.run

    def check(argv, **kwargs):
        # Only the controller's own check is stubbed. The launcher runs other
        # commands through subprocess.run -- git, chmod -- and a stub that
        # answered those too would make a test of them a test of itself.
        if "--check-plugins" not in list(argv):
            return real_run(argv, **kwargs)
        if commands is not None:
            commands.append(list(argv))
        Path(kwargs["cwd"], "check.log")  # the caller opened it; the check writes nothing here
        return _Checked()

    real_popen = module.subprocess.Popen

    def popen(*args, **kwargs):
        # Likewise: ``git archive`` goes through Popen too, and these two
        # attributes are the real subprocess module's, so a stub that answered
        # everything would stub the launcher's other commands as well.
        argv = list(args[0] if args else kwargs.get("args") or [])
        if "multivac_rsi.run_config" not in argv:
            return real_popen(*args, **kwargs)
        if started is not None:
            started.append(kwargs)
        return _Started()

    monkeypatch.setattr(module.subprocess, "run", check)
    monkeypatch.setattr(module.subprocess, "Popen", popen)
    return profile


@pytest.mark.parametrize("check_rc,argv,code", [(0, ["--check-only"], 0), (1, [], 1), (1, ["--check-only"], 1)])
def test_a_check_that_does_not_launch_leaves_the_run_id_free(tmp_path, monkeypatch, check_rc, argv, code):
    """A pre-check used to claim the record directory before deciding anything.

    --check-only and every failed check consumed the run id: the console's own
    offer -- check, ask, then launch the same id -- was refused by its second
    step, and a configuration that failed its check could only be retried under
    a new name.
    """
    module = launcher()
    profile = _staged_launch(module, monkeypatch, tmp_path, check_rc=check_rc)
    assert module.main(["--site", str(SITE), "epfl_lut6_synthesis_configured", "run-chk"] + argv) == code
    records = Path(profile["records_root"])
    assert not (records / "run-chk").exists()
    # Not even the staging directory: no trace at all.
    assert not records.exists() or list(records.iterdir()) == []


def test_a_summary_that_kept_nothing_names_no_file_that_is_not_there(tmp_path, monkeypatch, capsys):
    """``launch`` named a launch.json that only a recorded run has.

    The same summary says ``recorded: false``, and the test above measures that
    the directory it named is not there -- not even the staging directory -- so
    a console or a script that followed that path found nothing, and a reader
    had to know which of the summary's keys to distrust. The other summary that
    keeps nothing, ``configuration_failure``, already omits it.
    """
    module = launcher()
    profile = _staged_launch(module, monkeypatch, tmp_path)
    assert module.main(["--site", str(SITE), "epfl_lut6_synthesis_configured", "run-kept-nothing",
                        "--check-only"]) == 0
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["recorded"] is False
    assert "launch" not in summary, summary.get("launch")
    # Measured rather than assumed: the path it would have named is not there.
    assert not (Path(profile["records_root"]) / "run-kept-nothing").exists()
    # And every path this summary does name is one a reader can open.
    assert Path(summary["snapshot"]).is_dir()


def test_a_recorded_launch_names_its_launch_file_and_the_file_is_there(tmp_path, monkeypatch, capsys):
    """The other half: the key is not gone, it moved to where it is true."""
    module = launcher()
    _staged_launch(module, monkeypatch, tmp_path, started=[])
    assert module.main(["--site", str(SITE), "epfl_lut6_synthesis_configured", "run-kept-it"]) == 0
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["recorded"] is True
    assert Path(summary["launch"]).is_file()


def test_a_real_launch_records_the_run_and_still_refuses_a_second_one(tmp_path, monkeypatch):
    module = launcher()
    started: list = []
    profile = _staged_launch(module, monkeypatch, tmp_path, started=started)
    assert module.main(["--site", str(SITE), "epfl_lut6_synthesis_configured", "run-go"]) == 0
    launch_dir = Path(profile["records_root"]) / "run-go"
    assert len(started) == 1
    for name in ("launch.json", "launch_inputs.json", "check.log", "controller.json", "controller.log"):
        assert (launch_dir / name).is_file(), name
    assert json.loads((launch_dir / "launch.json").read_text(encoding="utf-8"))["run_dir"].endswith("run-go")
    # The record directory is the claim, so the name cannot be taken twice.
    with pytest.raises(SystemExit, match="already exists"):
        module.main(["--site", str(SITE), "epfl_lut6_synthesis_configured", "run-go"])


def test_a_reused_snapshot_must_still_be_the_commit_it_names(tmp_path, monkeypatch):
    """A snapshot was reused on its name alone; existence was the whole check.

    platform-snapshot-4e3e3479 had an src/multivac_rsi.egg-info written into it by
    hand as a workaround, so every later launch at that commit would have run a
    tree that is not the commit it reports, and said nothing about it.
    """
    import subprocess
    module = launcher()
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True)

    git("init", "-q")
    git("config", "user.email", "test@example.invalid")
    git("config", "user.name", "test")
    (repo / "src").mkdir()
    (repo / "src/multivac_rsi.py").write_text("x = 1\n", encoding="utf-8")
    git("add", "src/multivac_rsi.py")
    git("-c", "commit.gpgsign=false", "commit", "-qm", "one")
    commit = git("rev-parse", "--short", "HEAD").stdout.strip()
    monkeypatch.setattr(module, "REPO", repo)
    profile = {"snapshots_root": str(tmp_path / "snapshots")}

    target, named = module.snapshot(profile)
    assert named == commit and (target / "src/multivac_rsi.py").is_file()
    assert module.snapshot(profile) == (target, commit)  # an intact snapshot is reused

    subprocess.run(["chmod", "-R", "u+w", str(target)], check=True)
    (target / "src/multivac_rsi.egg-info").mkdir()
    (target / "src/multivac_rsi.egg-info/entry_points.txt").write_text("[g]\n", encoding="utf-8")
    with pytest.raises(SystemExit) as refused:
        module.snapshot(profile)
    assert "src/multivac_rsi.egg-info/entry_points.txt" in str(refused.value)
    assert "1 added" in str(refused.value) and commit in str(refused.value)

    (target / "src/multivac_rsi.egg-info/entry_points.txt").unlink()
    (target / "src/multivac_rsi.egg-info").rmdir()
    (target / "src/multivac_rsi.py").write_text("x = 2\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="1 edited"):
        module.snapshot(profile)
    (target / "src/multivac_rsi.py").unlink()
    with pytest.raises(SystemExit, match="1 missing"):
        module.snapshot(profile)


def _repo_with_a_pyproject(tmp_path, name="snapfixture"):
    """A git repo whose commit declares a distribution, so a snapshot generates one."""
    import subprocess
    repo = tmp_path / "repo"
    (repo / "src/snapfx").mkdir(parents=True)

    def git(*args):
        return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True)

    git("init", "-q")
    git("config", "user.email", "test@example.invalid")
    git("config", "user.name", "test")
    (repo / "src/snapfx/__init__.py").write_text("", encoding="utf-8")
    (repo / "pyproject.toml").write_text(
        f'[project]\nname = "{name}"\nversion = "0.3.0"\n'
        '[project.entry-points."snapfx.task_setups"]\nconfigured = "snapfx:Configured"\n'
        '[tool.setuptools.packages.find]\nwhere = ["src"]\n', encoding="utf-8")
    git("add", "pyproject.toml", "src/snapfx/__init__.py")
    git("-c", "commit.gpgsign=false", "commit", "-qm", "one")
    return repo, git("rev-parse", "--short", "HEAD").stdout.strip()


def test_a_fresh_snapshot_carries_the_metadata_its_own_commit_generates(tmp_path, monkeypatch):
    """A git archive is not a runnable tree, and this is the missing piece.

    ``src/<name>.egg-info`` is build output and git-ignored, so ``git archive``
    writes none and ``importlib.metadata`` finds no distribution in the tree
    the controller is mounted on: every plugin group a configuration selects
    from resolves to nothing. Of the snapshots under the deployment's snapshots
    root exactly one carried that metadata, written in by hand, and every run
    that succeeded recently ran off that one tree. Generating it from the
    commit's own ``pyproject.toml`` is what makes a fresh snapshot launchable
    without reopening that hole -- the bytes can be recomputed, so they can be
    checked, which is the whole difference.
    """
    from multivac_rsi import snapshot_metadata
    module = launcher()
    repo, commit = _repo_with_a_pyproject(tmp_path)
    monkeypatch.setattr(module, "REPO", repo)
    profile = {"snapshots_root": str(tmp_path / "snapshots")}

    target, named = module.snapshot(profile)
    assert named == commit
    assert snapshot_metadata.differences(target) == []
    assert (target / "src/snapfixture.egg-info/entry_points.txt").read_text(encoding="utf-8") == (
        "[snapfx.task_setups]\nconfigured = snapfx:Configured\n")
    # Read-only, like every other file in it, and the generated metadata is not
    # committed anywhere -- it is not in the repository it was archived from.
    assert not (repo / "src/snapfixture.egg-info").exists()
    assert module.snapshot(profile) == (target, commit)  # reuse verifies and adds nothing


def test_generated_metadata_is_verified_rather_than_trusted(tmp_path, monkeypatch):
    """Edited metadata is refused; extra files beside it are refused as additions.

    This is the line between generated and hand-written. The generated paths
    are allowed because their bytes are recomputed from the snapshot's own
    ``pyproject.toml``; anything that does not match that is reported, so the
    hand-doctored snapshot stays refused and metadata that has drifted from the
    source beside it is now caught as well.
    """
    import subprocess
    module = launcher()
    repo, commit = _repo_with_a_pyproject(tmp_path)
    monkeypatch.setattr(module, "REPO", repo)
    profile = {"snapshots_root": str(tmp_path / "snapshots")}
    target, _ = module.snapshot(profile)
    entries = target / "src/snapfixture.egg-info/entry_points.txt"

    subprocess.run(["chmod", "-R", "u+w", str(target)], check=True)
    entries.write_text(entries.read_text(encoding="utf-8") + "sneaked = snapfx:Other\n", encoding="utf-8")
    with pytest.raises(SystemExit) as refused:
        module.snapshot(profile)
    assert "no longer what pyproject.toml generates" in str(refused.value)
    assert "src/snapfixture.egg-info/entry_points.txt" in str(refused.value)

    module.write_metadata(target)  # back to the generated bytes
    (target / "src/snapfixture.egg-info/SOURCES.txt").write_text("src/snapfx/__init__.py\n", encoding="utf-8")
    with pytest.raises(SystemExit) as refused:
        module.snapshot(profile)
    assert "1 added" in str(refused.value) and "SOURCES.txt" in str(refused.value)


def test_a_snapshot_archived_before_this_is_completed_rather_than_refused(tmp_path, monkeypatch):
    """Three hundred and sixty-five snapshots have no metadata; they still launch.

    Refusing them would have moved the blocker rather than removed it: the
    validation runs start from a snapshot that was archived before this
    existed. Completing one adds only what its own commit generates, and only
    after ``verify_snapshot`` has proven every archived path byte-for-byte.
    """
    import subprocess
    from multivac_rsi import snapshot_metadata
    module = launcher()
    repo, commit = _repo_with_a_pyproject(tmp_path)
    monkeypatch.setattr(module, "REPO", repo)
    profile = {"snapshots_root": str(tmp_path / "snapshots")}
    target, _ = module.snapshot(profile)

    subprocess.run(["chmod", "-R", "u+w", str(target)], check=True)
    for path in list(snapshot_metadata.generated_files(target)):
        (target / path).unlink()
    (target / "src/snapfixture.egg-info").rmdir()
    subprocess.run(["chmod", "-R", "a-w", str(target)], check=True)

    assert module.snapshot(profile) == (target, commit)
    assert snapshot_metadata.differences(target) == []
    # Read-only again afterwards, as a snapshot is -- the generated files included.
    for path in list(snapshot_metadata.generated_files(target)) + ["src/snapfx/__init__.py"]:
        assert (target / path).stat().st_mode & 0o222 == 0, path


def test_a_missing_site_value_is_a_configuration_failure_in_the_usual_summary(tmp_path, monkeypatch,
                                                                              capsys):
    """It ended in a raw traceback; a console could show only its last lines."""
    module = launcher()
    profile = _staged_launch(module, monkeypatch, tmp_path)
    profile["values"] = {name: value for name, value in profile["values"].items()
                         if name != "user_images"}
    assert module.main(["--site", str(SITE), "epfl_lut6_synthesis_configured", "run-cfg"]) == 1
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["check_ok"] is False and summary["recorded"] is False
    assert summary["failure_stage"] == "configuration_error"
    assert summary["missing"] == "values.user_images"
    assert summary["placeholder"] == "{site:user_images}"
    assert not (Path(profile["records_root"]) / "run-cfg").exists()


# ------------------------------------------------- the snapshot is written atomically
def test_an_archive_that_fails_leaves_nothing_at_the_snapshots_own_name(tmp_path, monkeypatch,
                                                                        capsys):
    """A dropped shell used to refuse that commit for ever, with no way back.

    The tree was extracted at the snapshot's own name, so losing the session
    mid-archive -- SIGHUP reaches python and the ``tar`` it pipes into -- left a
    partial tree there (measured: 2159 of 3402 paths), and every later launch
    at that commit was refused by ``verify_snapshot``. The only way out was to
    move the directory aside by hand, which on a shared volume nobody may do
    for somebody else. Now the tree is built in a sibling directory and renamed
    in, so a failure leaves the name free and the next launch archives afresh.
    """
    module = launcher()
    repo, commit = _repo_with_a_pyproject(tmp_path)
    monkeypatch.setattr(module, "REPO", repo)
    root = tmp_path / "snapshots"
    profile = {"snapshots_root": str(root)}

    calls = []
    generate = module.write_metadata

    def fail_once(target):
        calls.append(target)
        if len(calls) == 1:
            raise OSError("no space left on device")
        return generate(target)

    monkeypatch.setattr(module, "write_metadata", fail_once)
    with pytest.raises(OSError, match="no space"):
        module.snapshot(profile)
    assert not (root / f"platform-snapshot-{commit}").exists()
    assert [path.name for path in root.iterdir()] == []

    # And the commit is still launchable, which is the whole point.
    target, named = module.snapshot(profile)
    assert named == commit and (target / "pyproject.toml").is_file()
    assert [path.name for path in root.iterdir()] == [target.name]


def test_the_archive_says_how_far_it_has_got_and_keeps_stdout_clean(tmp_path, monkeypatch, capsys):
    """Ten minutes of silence on the shared volume looked exactly like a hang."""
    module = launcher()
    repo, commit = _repo_with_a_pyproject(tmp_path)
    monkeypatch.setattr(module, "REPO", repo)
    module.snapshot({"snapshots_root": str(tmp_path / "snapshots")})
    out, err = capsys.readouterr()
    assert f"archiving {commit}" in err
    assert re.search(rf"archived {re.escape(commit)}: \d+ paths", err)
    # stdout is one JSON summary a caller parses; progress may never go there.
    assert out == ""


def test_an_interrupted_snapshot_is_named_as_one_rather_than_as_an_edited_tree(tmp_path, monkeypatch):
    """The operator who met this was told to find out what had edited their tree.

    What had happened was that their own session dropped during the archive.
    The refusal is the same -- a partial tree is not the commit it names, and
    nothing here deletes another operator's directory -- but it has to say
    which of the two it is, because the two have different remedies.
    """
    import subprocess
    module = launcher()
    repo, commit = _repo_with_a_pyproject(tmp_path)
    monkeypatch.setattr(module, "REPO", repo)
    profile = {"snapshots_root": str(tmp_path / "snapshots")}
    target, _ = module.snapshot(profile)

    subprocess.run(["chmod", "-R", "u+w", str(target)], check=True)
    # Not pyproject.toml: the generated metadata is declared from it, so
    # removing it would turn the egg-info files into additions and this would
    # be a different refusal.
    (target / "src/snapfx/__init__.py").unlink()
    subprocess.run(["chmod", "-R", "a-w", str(target)], check=True)
    with pytest.raises(SystemExit) as refused:
        module.snapshot(profile)
    text = str(refused.value)
    assert "incomplete archive" in text and "src/snapfx/__init__.py" in text
    assert "edited" not in text
    # The generated metadata is computed from the packages that are there, so
    # an absent source makes it differ too. That is a consequence of the
    # interruption, and saying so is the difference between a diagnosis and a
    # second mystery.
    assert "follows from the absent sources" in text
    assert f"mv {target} {target}.incomplete" in text
    assert target.is_dir()  # named, never removed

    # An edit is still an edit: adding a file is not an interrupted archive.
    subprocess.run(["chmod", "-R", "u+w", str(target)], check=True)
    (target / "src/snapfx/__init__.py").write_text("", encoding="utf-8")
    (target / "sneaked.py").write_text("", encoding="utf-8")
    subprocess.run(["chmod", "-R", "a-w", str(target)], check=True)
    with pytest.raises(SystemExit) as refused:
        module.snapshot(profile)
    assert "is not a git archive" in str(refused.value) and "1 added" in str(refused.value)


def test_a_run_id_already_taken_is_refused_before_the_tree_is_archived(tmp_path, monkeypatch):
    """Minutes of extraction for an answer one stat gives.

    A launch archives some 3400 paths to the site's snapshots root before it
    looks at whether the run id is free -- on the shared volume that was
    measured as more than ten minutes with no output, after which the launch
    said the name was taken.
    """
    module = launcher()
    archived = []
    profile = _staged_launch(module, monkeypatch, tmp_path)
    monkeypatch.setattr(module, "snapshot", lambda given: archived.append(given) or (ROOT, "0000000"))

    (Path(profile["records_root"]) / "taken-a").mkdir(parents=True)
    with pytest.raises(SystemExit, match="a launch record of that run id already exists"):
        module.main(["--site", str(SITE), "epfl_lut6_synthesis_configured", "taken-a"])
    assert archived == []

    (Path(profile["runs_root"]) / "taken-b").mkdir(parents=True)
    with pytest.raises(SystemExit, match="a run directory of that run id already exists"):
        module.main(["--site", str(SITE), "epfl_lut6_synthesis_configured", "taken-b"])
    assert archived == []


# ------------------------------------------- an uncommitted edit is not in the run
def test_a_checkout_that_differs_from_head_is_listed_and_refused(tmp_path, monkeypatch):
    """A snapshot is an archive of HEAD, so an uncommitted edit is not in the run.

    Nothing said so. The launch reported the commit it had archived and started
    a controller on it, and an operator who had just changed a plugin, an
    example or a fragment got a run of the code without their change -- which
    reads as the change having had no effect. The checkout here is a real dirty
    repository rather than a stub, so what this measures is a launch over one.
    """
    module = launcher()
    archived = []
    _staged_launch(module, monkeypatch, tmp_path, uncommitted=False)
    monkeypatch.setattr(module, "snapshot", lambda given: archived.append(given) or (ROOT, "0000000"))
    repo, _commit = _repo_with_a_pyproject(tmp_path)
    monkeypatch.setattr(module, "REPO", repo)
    (repo / "examples").mkdir()
    (repo / "examples/edited.json").write_text("{}", encoding="utf-8")  # written, never added

    with pytest.raises(SystemExit) as refused:
        module.main(["--site", str(SITE), "epfl_lut6_synthesis_configured", "dirty-a"])
    text = str(refused.value)
    assert "examples/edited.json" in text and "--allow-uncommitted" in text
    # Refused before the tree is archived: the archive would be of the wrong tree.
    assert archived == []


def test_a_launch_waved_through_records_what_it_was_launched_over(tmp_path, monkeypatch, capsys):
    """The waiver is legitimate; leaving no trace of it is not."""
    module = launcher()
    profile = _staged_launch(module, monkeypatch, tmp_path, uncommitted=False)
    repo, _commit = _repo_with_a_pyproject(tmp_path)
    monkeypatch.setattr(module, "REPO", repo)
    (repo / "examples").mkdir()
    (repo / "examples/edited.json").write_text("{}", encoding="utf-8")

    assert module.main(["--site", str(SITE), "epfl_lut6_synthesis_configured", "dirty-b",
                        "--allow-uncommitted"]) == 0
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["uncommitted_allowed"] is True
    assert summary["uncommitted_paths"] == ["examples/edited.json"]
    inputs = json.loads((Path(profile["records_root"]) / "dirty-b/launch_inputs.json")
                        .read_text(encoding="utf-8"))
    assert inputs["uncommitted_allowed"] is True
    assert inputs["uncommitted_paths"] == ["examples/edited.json"]
    # A clean launch says nothing about it, so the key means what it says.
    (repo / "examples/edited.json").unlink()
    assert module.main(["--site", str(SITE), "epfl_lut6_synthesis_configured", "clean-b"]) == 0
    clean = json.loads((Path(profile["records_root"]) / "clean-b/launch_inputs.json")
                       .read_text(encoding="utf-8"))
    assert "uncommitted_paths" not in clean and "uncommitted_allowed" not in clean


def test_what_counts_as_uncommitted_is_what_git_status_names(tmp_path, monkeypatch):
    """Tracked edits, staged ones, untracked files; renames once; never ignored build output."""
    import subprocess
    module = launcher()
    repo, _commit = _repo_with_a_pyproject(tmp_path)
    monkeypatch.setattr(module, "REPO", repo)
    assert module.uncommitted_paths() == []

    def git(*args):
        return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True)

    (repo / ".gitignore").write_text("build-output/\n", encoding="utf-8")
    git("add", ".gitignore")
    git("-c", "commit.gpgsign=false", "commit", "-qm", "ignore")
    (repo / "pyproject.toml").write_text(
        (repo / "pyproject.toml").read_text(encoding="utf-8") + "\n", encoding="utf-8")  # tracked edit
    (repo / "untracked.py").write_text("", encoding="utf-8")                              # never added
    (repo / "staged.py").write_text("", encoding="utf-8")
    git("add", "staged.py")                                                                # staged
    git("mv", "src/snapfx/__init__.py", "src/snapfx/start.py")                             # renamed
    (repo / "build-output").mkdir()
    (repo / "build-output/generated.txt").write_text("", encoding="utf-8")                 # ignored

    assert module.uncommitted_paths() == ["pyproject.toml", "src/snapfx/start.py",
                                          "staged.py", "untracked.py"]


# --------------------------------------- the site's controller environment script
def test_a_failing_controller_environment_script_stops_the_launch(tmp_path, monkeypatch):
    """`source "$1" >/dev/null 2>&1 || true` discarded the failure and its reason.

    The controller then started with a half-applied environment -- no proxy, no
    PATH, a module not loaded -- which surfaces later as a model request that
    cannot route or a binary that is not found, far from its cause.

    Two failures, and they are not the same. A script that *returns* a failing
    status -- which is what one ending in a command that failed does -- is the
    one `|| true` discarded. A script that calls `exit` already ended the
    sourcing shell, so the launch did stop, but with a bare code and nothing
    said about where it came from.

    The wrapper is taken from the argv the launch actually passes, then run
    with a trivial program in place of the controller, so what is measured is
    the command a launch issues rather than a reconstruction of it.
    """
    import subprocess
    module = launcher()
    issued: list = []
    profile = _staged_launch(module, monkeypatch, tmp_path, commands=issued)
    script = tmp_path / "controller-profile.sh"
    profile["controller_profile"] = str(script)
    script.write_text("echo banner-on-stdout\necho detail-on-stderr >&2\nfalse\n", encoding="utf-8")

    assert module.main(["--site", str(SITE), "epfl_lut6_synthesis_configured", "prof-a",
                        "--check-only"]) == 0
    argv = issued[0]
    assert argv[0] == "bash" and argv[3] == "_"
    # The path is in the script text, not a positional argument: that is what
    # keeps the script being sourced from changing what the refusal names.
    assert str(script) in argv[2]
    # The wrapper is everything before the controller command it wraps, so
    # this measures whatever shape the launch issues rather than a count.
    wrapper = wrapper_of(argv)

    def run(*program):
        return subprocess.run(wrapper + list(program), capture_output=True, text=True)

    done = run("printf", "the-controller-ran")
    # The behaviour first, and in this order: with the failing status
    # discarded, the wrapper handed over to the controller regardless.
    assert "the-controller-ran" not in done.stdout      # exec never reached
    assert done.returncode == module.CONTROLLER_PROFILE_FAILED
    assert str(script) in done.stderr and "exit 1" in done.stderr
    assert "detail-on-stderr" in done.stderr            # the script's own reason is kept
    assert "banner-on-stdout" not in done.stdout        # its banner still is not

    # A script that calls exit ends the wrapper itself, so the code is its own
    # -- but it no longer does that without saying which file it was.
    script.write_text("echo detail-on-stderr >&2\nexit 3\n", encoding="utf-8")
    done = run("printf", "the-controller-ran")
    assert done.returncode == 3 and "the-controller-ran" not in done.stdout
    assert str(script) in done.stderr and "exit 3" in done.stderr

    # A script that succeeds still hands over, and still says nothing.
    script.write_text("echo banner-on-stdout\nexport PROVED_SOURCED=yes\n", encoding="utf-8")
    done = run("sh", "-c", 'printf "%s" "$PROVED_SOURCED"')
    assert done.returncode == 0 and done.stdout == "yes" and done.stderr == ""


@pytest.mark.parametrize("assignment", ["P=/opt/toolchain", "said=1", "__rsi_rc=0", "rc=0"])
def test_the_sourced_script_cannot_change_what_the_refusal_says(tmp_path, monkeypatch, assignment):
    """It runs in this very shell, so every name the wrapper used was its to take.

    The first version of this wrapper held the profile path in `P` and marked
    "already reported" in `said`. A site script containing `P=/opt/toolchain`
    therefore made the refusal name the wrong file, and one containing
    `said=1` brought back exactly the silence this was written to end: a bare
    exit code and not one word about where it came from. Measured, both of
    them, before this changed.
    """
    import subprocess
    module = launcher()
    issued: list = []
    profile = _staged_launch(module, monkeypatch, tmp_path, commands=issued)
    script = tmp_path / "unfriendly-profile.sh"
    profile["controller_profile"] = str(script)
    script.write_text("%s\nexit 5\n" % assignment, encoding="utf-8")

    assert module.main(["--site", str(SITE), "epfl_lut6_synthesis_configured", "clash-a",
                        "--check-only"]) == 0
    wrapper = wrapper_of(issued[0])
    done = subprocess.run(wrapper + ["printf", "the-controller-ran"],
                          capture_output=True, text=True)
    assert "the-controller-ran" not in done.stdout       # it still stops the launch
    assert done.returncode == 5                          # with the script's own code
    # And it still says which file, with the script's own status, whatever the
    # script assigned.
    assert str(script) in done.stderr and "exit 5" in done.stderr
    assert "/opt/toolchain" not in done.stderr


def test_a_profile_path_with_a_quote_is_refused_rather_than_mis_sourced(tmp_path, monkeypatch):
    """The path is literal text in the wrapper, so a quote in it would end the quoting.

    Refusing is the honest answer; the alternative is a wrapper whose own
    syntax depends on the content of a site value. The refusal names no value.
    """
    module = launcher()
    profile = _staged_launch(module, monkeypatch, tmp_path)
    profile["controller_profile"] = str(tmp_path / "it's-here.sh")
    with pytest.raises(SystemExit) as refused:
        module.main(["--site", str(SITE), "epfl_lut6_synthesis_configured", "quote-a",
                     "--check-only"])
    assert "contains a quote character" in str(refused.value)
    assert "it's-here.sh" not in str(refused.value)


def test_a_check_that_died_in_the_site_script_says_so_rather_than_naming_the_configuration(
        tmp_path, monkeypatch, capsys):
    """97 is not a configuration finding: the check never ran."""
    module = launcher()
    _staged_launch(module, monkeypatch, tmp_path, check_rc=module.CONTROLLER_PROFILE_FAILED)
    assert module.main(["--site", str(SITE), "epfl_lut6_synthesis_configured", "prof-b"]) == 1
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["check_ok"] is False and summary["failure_stage"] == "controller_profile"
