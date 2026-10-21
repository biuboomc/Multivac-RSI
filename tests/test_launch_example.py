"""Task behaviour lives in example configs; the site profile binds only the deployment."""
import importlib.util
import json
from pathlib import Path

import pytest

from rsiplat.site_profile import RJOB_FIELDS

ROOT = Path(__file__).resolve().parents[1]
FIVE_TASKS = ("rsibench_gpqa", "godel_gpqa_drop", "posttrain_aime2025", "ai4ai_dpo", "aar_sycophancy")
EXAMPLES = [f"{task}_configured" for task in FIVE_TASKS] + ["self_weights_gpqa", "self_weights_gpqa_chain", "self_harness_gpqa"]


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


def site(tmp_path):
    profile = json.loads((ROOT / "examples/sites/pjlab_h_cluster.json").read_text(encoding="utf-8"))
    return {**profile, "runs_root": str(tmp_path / "runs"), "records_root": str(tmp_path / "records")}


@pytest.mark.parametrize("example", EXAMPLES)
def test_site_binding_fills_every_placeholder_without_changing_task_settings(tmp_path, example):
    module = launcher()
    profile = module.load_site(ROOT / "examples/sites/pjlab_h_cluster.json")
    raw = json.loads((ROOT / "examples/run_configs" / f"{example}.json").read_text(encoding="utf-8"))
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
    # Driver, retries, transport bounds and evidence come from the task config.
    for field in ("driver", "env", "evidence", "timeout_s"):
        assert config["agent"][field] == raw["agent"][field]
    assert config["agent"]["driver_transport"]["options"] == raw["agent"]["driver_transport"]["options"]


@pytest.mark.parametrize("example", EXAMPLES)
def test_examples_carry_the_validated_agent_runtime(example):
    agent = json.loads((ROOT / "examples/run_configs" / f"{example}.json").read_text(encoding="utf-8"))["agent"]
    assert agent["driver_transport"]["kind"] == "budgeted_proxy"
    assert agent["evidence"]["native_checkpoint"] == "required"
    assert "HTTP_PROXY" not in agent["env"] and "HTTPS_PROXY" not in agent["env"]
    assert int(agent["env"]["RSI_DRIVER_RETRIES"]) > 0


def test_existing_run_directory_is_refused(tmp_path):
    module = launcher()
    profile = site(tmp_path)
    (tmp_path / "runs/run-x").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        module.derive_launch(profile, ROOT, EXAMPLES[0], "run-x")


@pytest.mark.parametrize("proxy", ["socks5://h:1", "http://", "198.51.100.11:17890", "http://h:1/path", 17890])
def test_site_egress_proxy_must_be_an_http_proxy_url(tmp_path, proxy):
    module = launcher()
    path = tmp_path / "site.json"
    path.write_text(json.dumps({**site(tmp_path), "egress_proxy": proxy}), encoding="utf-8")
    with pytest.raises(ValueError, match="egress_proxy"):
        module.load_site(path)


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
    assert env["TMPDIR"] == str(tmp_path / "tmp/rsi-run-x") and "203.0.113.10" in env["no_proxy"]
    config = module.derive_launch(profile, ROOT, EXAMPLES[0], "run-x")
    assert "sk-private" not in json.dumps(config)


def test_self_iteration_launch_resolves_generation_inputs_and_parent(tmp_path):
    module = launcher()
    config = module.derive_launch(site(tmp_path), ROOT, "self_harness_gpqa", "gen0")
    iteration = config["self_iteration"]
    assert iteration["initial"]["harness"] == str(ROOT / "examples/self_iteration/gpqa_harness_gen0")
    assert "parent" not in iteration
    # The harness generation is driven by the external Driver; sessions reach it through the Host proxy.
    assert "driver_service" not in config
    assert config["task_setup"]["options"]["evaluation"]["options"]["driver_transport"]["advertise_host"] == \
        site(tmp_path)["control_host"]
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
        module._bind_children(config, site(tmp_path), ROOT, "run-x")


def test_fragments_patch_the_bound_example_in_order(tmp_path):
    from rsiplat.config_snapshot import thaw_json
    from rsiplat.run_config import RunConfig
    module = launcher()
    config = module.derive_launch(site(tmp_path), ROOT, "layered_gpqa_base", "run-p",
                                  patches=["gpqa_access_open", "gpqa_access_smoke"])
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
