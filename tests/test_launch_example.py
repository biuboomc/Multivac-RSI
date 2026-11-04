"""Task behaviour lives in example configs; the site profile binds only the deployment."""
import importlib.util
import json
import re
from pathlib import Path

import pytest

from rsiplat.site_profile import RJOB_FIELDS

ROOT = Path(__file__).resolve().parents[1]
FIVE_TASKS = ("rsibench_gpqa", "godel_gpqa_drop", "posttrain_aime2025", "ai4ai_dpo", "aar_sycophancy")
CPU_SOLVER_TASKS = ("roadef2020_rte_maintenance", "epfl_lut6_synthesis", "roadef2026_segment_routing",
                    "miplib2017_primal", "iea37_wind_layout") + tuple(
    sorted(p.name for p in (ROOT / "examples/task_packages").glob("fewshots_p0*")))
EXAMPLES = ([f"{task}_configured" for task in FIVE_TASKS] + ["self_weights_gpqa", "self_weights_gpqa_chain", "self_harness_gpqa",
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
    assert agent["evidence"]["native_checkpoint"] == "required"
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
    from rsiplat.run_config import RunConfig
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
    from rsiplat.config_snapshot import thaw_json
    from rsiplat.run_config import RunConfig
    from rsiplat.task_evaluations.layer import LayerEvaluation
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
    from rsiplat.config_snapshot import thaw_json
    from rsiplat.run_config import RunConfig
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
    from rsiplat.child_runs import merge_overlay
    from rsiplat.run_config import RunConfig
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
    from rsiplat.child_runs import apply_overlays, merge_overlay
    from rsiplat.run_config import RunConfig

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
    assert json.loads(env["RSI_CLAUDE_CODE_SETTINGS"])["permissions"]["deny"] == ["WebSearch"]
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
    for bad in ("console.example.org/proxy/{port}/", "https://console.example.org/proxy/", ""):
        path.write_text(json.dumps({**site(tmp_path), "web_public_base": bad}), encoding="utf-8")
        with pytest.raises(ValueError):
            module.load_site(path)
