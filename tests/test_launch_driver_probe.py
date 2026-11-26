"""A launch pre-flights the driver credential before it can spend anything.

Nothing in this release line verified that a run's driver key could bill a
model call before the run started spending. ``run_config.check`` -- what
``--check-only`` runs -- is entirely static, ``AgentDriver.health()`` had no
production caller, and the ``health_path`` in a run's ``check.log`` is the
driver spec being *recorded* rather than evidence that anything probed it. Runs
died on their first turn for this at roughly ten GPU-hours each.

These tests drive ``scripts/launch_example.py`` against a gateway on a loopback
port, so the pre-flight's refusal is a real HTTP refusal with a real body. No
real key, endpoint or site value appears anywhere in this file.
"""
from __future__ import annotations

import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = "epfl_lut6_synthesis_configured"
SITE = ROOT / "examples/sites/example.json"

#: A key that exists only here.
PROBE_KEY = "test-only-not-a-credential"
#: The variable the shipped examples name for the driver credential.
KEY_ENV = "RSI_DRIVER_KEY"

BILLS = (200, {"choices": [{"message": {"content": "ok"}}],
               "usage": {"prompt_tokens": 3, "completion_tokens": 1}})
OUT_OF_QUOTA = (403, {"error": {"message": "insufficient user quota", "type": "new_api_error",
                                "code": "insufficient_user_quota", "user_quota": 0.0}})


class _Gateway:
    """A model gateway on a loopback port, answering one way for completions."""

    def __init__(self, completion):
        self.completion = completion
        self.sent: list[str] = []
        #: The request bodies, so a test can read which model was billed here
        #: rather than only which model the report says was billed.
        self.asked: list[dict] = []
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                try:
                    gateway.asked.append(json.loads(body or b"{}"))
                except json.JSONDecodeError:
                    gateway.asked.append({})
                status, payload = gateway.completion
                raw = json.dumps(payload).encode("utf-8")
                gateway.sent.append(self.path)
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.worker = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *args):
        self.server.shutdown()
        self.server.server_close()
        self.worker.join(timeout=10)
        return False

    @property
    def base_url(self) -> str:
        host, port = self.server.server_address[:2]
        return f"http://{host}:{port}/v1"


def launcher():
    spec = importlib.util.spec_from_file_location("launch_example", ROOT / "scripts/launch_example.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _staged(module, monkeypatch, tmp_path, *, gateway_url, key=PROBE_KEY, started=None):
    """main() with no git archive, no plugin check and no controller.

    The site profile's ``llm_gateway`` is pointed at the loopback gateway, so
    the ``{site:llm_gateway}`` the example binds is the endpoint the pre-flight
    reaches. ``controller_env`` returns exactly the mapping the controller
    would get, which is where the pre-flight takes the key from -- one
    resolution path for both, so a launch cannot probe a different credential
    than it runs with.
    """
    profile = json.loads(SITE.read_text(encoding="utf-8"))
    values = {**profile["values"], "llm_gateway": gateway_url, "container_engine": "docker",
              "container_proxy_host": profile["control_host"]}
    profile = {name: value for name, value in profile.items() if name != "storage"}
    profile.update(values=values, runs_root=str(tmp_path / "runs"),
                   records_root=str(tmp_path / "records"))
    (tmp_path / "runs").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(module, "load_site", lambda path: profile)
    monkeypatch.setattr(module, "snapshot", lambda given: (ROOT, "0000000"))
    def _env(given, snap, run_id, profile=None):
        # The launch hands on the profile it was itself given, so the controller
        # reads the same one; a stub that quietly accepts anything is how a
        # changed call site goes unnoticed, so this one insists on it.
        assert profile, "the launch passes the site profile it was given"
        return dict({KEY_ENV: key} if key else {})

    monkeypatch.setattr(module, "controller_env", _env)

    class _Checked:
        returncode = 0

    class _Started:
        pid = 4242

    real_run, real_popen = module.subprocess.run, module.subprocess.Popen

    def run(argv, **kwargs):
        # Only the controller's own check is stubbed. The launcher runs git
        # through these same two attributes (it reads the commit and whether
        # the checkout differs from it), and a stub that answered everything
        # would stand in for those readings as well.
        return _Checked() if "--check-plugins" in list(argv) else real_run(argv, **kwargs)

    def popen(*args, **kwargs):
        argv = list(args[0] if args else kwargs.get("args") or [])
        if "multivac_rsi.run_config" not in argv:
            return real_popen(*args, **kwargs)
        if started is not None:
            started.append(kwargs)
        return _Started()

    monkeypatch.setattr(module, "uncommitted_paths", lambda: [], raising=False)
    monkeypatch.setattr(module.subprocess, "run", run)
    monkeypatch.setattr(module.subprocess, "Popen", popen)
    return profile


def _run(module, capsys, run_id, *extra):
    code = module.main(["--site", str(SITE), EXAMPLE, run_id, *extra])
    return code, json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def test_a_key_that_cannot_bill_refuses_the_launch_and_leaves_the_run_id_free(tmp_path, monkeypatch,
                                                                             capsys):
    """The gap this closes. The run id survives, exactly as a failed check leaves it."""
    module = launcher()
    started: list = []
    with _Gateway(OUT_OF_QUOTA) as gateway:
        profile = _staged(module, monkeypatch, tmp_path, gateway_url=gateway.base_url,
                          started=started)
        code, summary = _run(module, capsys, "run-noquota")
        assert gateway.sent == ["/v1/chat/completions"]
    assert code == 1
    assert started == []  # no controller, so no worker lease and no GPU
    reading = summary["driver_probe"]
    assert reading["outcome"] == "could_not_bill" and reading["billed"] is False
    assert reading["status"] == 403 and reading["error_code"] == "insufficient_user_quota"
    assert reading["balance"] == "0.0"
    assert reading["base_url"] == gateway.base_url and reading["api_key_env"] == KEY_ENV
    records = Path(profile["records_root"])
    assert not (records / "run-noquota").exists() and list(records.iterdir()) == []
    assert PROBE_KEY not in json.dumps(summary)


def test_a_key_that_bills_is_let_through_and_the_reading_is_reported(tmp_path, monkeypatch, capsys):
    module = launcher()
    started: list = []
    with _Gateway(BILLS) as gateway:
        profile = _staged(module, monkeypatch, tmp_path, gateway_url=gateway.base_url,
                          started=started)
        code, summary = _run(module, capsys, "run-ok")
        assert gateway.sent == ["/v1/chat/completions"]
    assert code == 0 and len(started) == 1
    assert summary["driver_probe"]["outcome"] == "billed"
    assert summary["driver_probe"]["usage"] == {"prompt_tokens": 3, "completion_tokens": 1}
    assert (Path(profile["records_root"]) / "run-ok" / "controller.json").is_file()


def test_no_probe_driver_sends_nothing_and_launches_anyway(tmp_path, monkeypatch, capsys):
    """Opting out is one flag, and opting out really does contact nothing."""
    module = launcher()
    started: list = []
    with _Gateway(OUT_OF_QUOTA) as gateway:
        _staged(module, monkeypatch, tmp_path, gateway_url=gateway.base_url, started=started)
        code, summary = _run(module, capsys, "run-skip", "--no-probe-driver")
        assert gateway.sent == []
    assert code == 0 and len(started) == 1 and "driver_probe" not in summary


def test_check_only_never_contacts_the_gateway(tmp_path, monkeypatch, capsys):
    """``check()`` stays offline-safe: a check is not a launch and spends nothing."""
    module = launcher()
    with _Gateway(OUT_OF_QUOTA) as gateway:
        _staged(module, monkeypatch, tmp_path, gateway_url=gateway.base_url)
        code, summary = _run(module, capsys, "run-check", "--check-only")
        assert gateway.sent == []
    assert code == 0 and "driver_probe" not in summary


def test_a_launch_with_no_key_in_the_controller_env_is_not_probed_and_still_starts(tmp_path,
                                                                                  monkeypatch,
                                                                                  capsys):
    """Three outcomes, not two. "Nothing established" is neither a pass nor a bar.

    This is the offline path: no credential reached the process, so nothing is
    sent anywhere and the launch is not blocked on a reading nobody could take.
    """
    module = launcher()
    started: list = []
    with _Gateway(OUT_OF_QUOTA) as gateway:
        _staged(module, monkeypatch, tmp_path, gateway_url=gateway.base_url, key=None,
                started=started)
        code, summary = _run(module, capsys, "run-nokey")
        assert gateway.sent == []
    assert code == 0 and len(started) == 1
    reading = summary["driver_probe"]
    assert reading["outcome"] == "not_probed" and reading["billed"] is False
    assert KEY_ENV in reading["reason"] and "credential_files" in reading["reason"]


def test_the_default_is_one_line_and_both_flags_work_either_way(tmp_path, monkeypatch, capsys):
    """Whichever default ships, the other spelling must still be available.

    A default nobody can flip without editing argparse in two places is how a
    pre-flight ends up either mandatory or dead.
    """
    module = launcher()
    assert isinstance(module.PROBE_DRIVER_BY_DEFAULT, bool)
    started: list = []
    with _Gateway(OUT_OF_QUOTA) as gateway:
        _staged(module, monkeypatch, tmp_path, gateway_url=gateway.base_url, started=started)
        monkeypatch.setattr(module, "PROBE_DRIVER_BY_DEFAULT", not module.PROBE_DRIVER_BY_DEFAULT)
        flag = "--no-probe-driver" if module.PROBE_DRIVER_BY_DEFAULT else "--probe-driver"
        # The flag opposite to the flipped default still decides, both ways.
        code, summary = _run(module, capsys, "run-flip", flag)
        probed_with_flag = gateway.sent == ["/v1/chat/completions"]
    assert probed_with_flag is (flag == "--probe-driver")
    assert ("driver_probe" in summary) is (flag == "--probe-driver")
    assert code == (1 if flag == "--probe-driver" else 0)


@pytest.mark.parametrize("declared", [None, {}])
def test_a_configuration_with_no_driver_has_nothing_to_pre_flight(declared):
    """``probe_driver`` answers for a config that names no driver at all."""
    module = launcher()
    config = {"agent": {} if declared is None else {"driver": declared}}
    reading = module.probe_driver(config, {KEY_ENV: PROBE_KEY})
    assert reading.outcome == "not_probed" and reading.billed is False
    assert "no agent.driver" in reading.reason


def test_a_managed_driver_is_not_probed_before_the_run_deploys_it():
    """A ``driver_service`` run has no endpoint yet; its placeholder is never sent anything.

    The AISLE and self-weights examples declare ``http://managed-driver.invalid/v1``
    and let the run bind the served model. The pre-flight used to send a
    completion there; the egress proxy answered 502, which reads as
    could_not_bill, so every managed launch needed --no-probe-driver.
    """
    module = launcher()
    with _Gateway(OUT_OF_QUOTA) as gateway:
        config = {"driver_service": {"plugin": "managed-vllm"},
                  "agent": {"driver": {"kind": "local_serve", "base_url": gateway.base_url,
                                       "model": "served-model", "api_protocol": "chat_completions"}}}
        reading = module.probe_driver(config, {KEY_ENV: PROBE_KEY})
        assert gateway.sent == []
    assert reading.outcome == "not_probed" and reading.billed is False
    assert "driver_service" in reading.reason and "managed-vllm" in reading.reason


def test_an_evaluation_that_serves_its_own_target_is_not_probed():
    """The target an evaluation serves per round has no endpoint before the round.

    Measured, which is why this exists: ``smoke_accept_06`` was refused at
    launch because the pre-flight sent a completion to
    ``http://osworld-target.invalid/v1`` and the egress proxy answered 502 --
    could_not_bill, and the launcher refuses on that. That endpoint is bound by
    the evaluation when it leases a card and serves the target for a round, the
    same way a ``driver_service`` endpoint is bound by the run, and
    ``probe_driver`` already declines to dial a ``driver_service`` for exactly
    that reason.
    """
    module = launcher()
    with _Gateway(OUT_OF_QUOTA) as gateway:
        config = {"agent": {"driver": {"kind": "openai_compatible", "base_url": gateway.base_url,
                                       "model": "m", "api_protocol": "chat_completions",
                                       "api_key_env": KEY_ENV}},
                  "task_setup": {"options": {"evaluation": {"plugin": "osworld_harness", "options": {
                      "serve": {"image": "an-image", "gpu": 1},
                      "driver": {"kind": "local_serve",
                                 "base_url": "http://osworld-target.invalid/v1",
                                 "model": "osworld-target", "api_protocol": "chat_completions"}}}}}}
        readings = module.probe_drivers(config, {KEY_ENV: PROBE_KEY})
        asked = [body.get("model") for body in gateway.asked]
    by_place = {reading["at"]: reading for reading in readings}
    served = by_place["task_setup.options.evaluation.options.driver"]
    assert served["outcome"] == "not_probed" and served["billed"] is False
    assert "serves its own target" in served["reason"]
    # The point of the test, not a detail of it: one dial happened and it was
    # the Agent's. Reading gateway.sent here proved nothing -- it holds request
    # paths, not bodies, and a .invalid host cannot reach this gateway in any
    # case, so "the served model is not among them" held whether or not the
    # site was skipped.
    assert asked == ["m"], asked
    # And the run's own driver is still probed, so this skips one site and not the pass.
    assert by_place["agent.driver"]["outcome"] != "not_probed"


def test_an_evaluation_whose_target_is_a_real_endpoint_is_probed():
    """``serve`` beside a driver is not on its own a reason to skip the dial.

    The skip exists because the ``driver`` beside a ``serve`` names a
    placeholder the evaluation binds when it leases a card -- ``*.invalid``,
    the convention a managed Driver's endpoint uses. A configuration that
    serves its own target per round *and* points that driver at an endpoint
    that resolves is a different thing: the pre-flight can tell whether the key
    bills there, and skipping it reports a confident NOT_PROBED for a model
    nobody tried.

    Measured 2026-11-26 over 526 example, package, plugin and test JSON files:
    three sites put a non-empty ``driver`` beside a ``serve``, and all three
    name ``*.invalid`` (``osworld-target`` twice, ``wildclaw-target`` once), so
    this shape is not in the tree today. It is held here because the property
    the skip argues from is maintained by three task-package adapters rather
    than by the platform, and because the failure mode is silent: the
    pre-flight does not run and the reading gives a plausible reason for it.
    """
    module = launcher()
    with _Gateway(BILLS) as gateway:
        config = {"agent": {"driver": {"kind": "openai_compatible", "base_url": gateway.base_url,
                                       "model": "m", "api_protocol": "chat_completions",
                                       "api_key_env": KEY_ENV}},
                  "task_setup": {"options": {"evaluation": {"plugin": "osworld_harness", "options": {
                      "serve": {"image": "an-image", "gpu": 1},
                      "driver": {"kind": "openai_compatible", "base_url": gateway.base_url,
                                 "model": "a-real-target", "api_protocol": "chat_completions",
                                 "api_key_env": KEY_ENV}}}}}}
        readings = module.probe_drivers(config, {KEY_ENV: PROBE_KEY})
        asked = [body.get("model") for body in gateway.asked]
    by_place = {reading["at"]: reading for reading in readings}
    served = by_place["task_setup.options.evaluation.options.driver"]
    assert served["outcome"] != "not_probed", served
    # Behaviour, not only the reading: the endpoint that resolves was dialled.
    assert "a-real-target" in asked, asked


def test_the_trails_it_skips_are_spelled_the_way_driver_sites_spells_them():
    """Two walkers over one document: a skip that misspells a trail skips nothing.

    ``served_per_round_sites`` returns trails and the probe loop matches them
    against ``driver_sites``, so the two spellings have to agree -- including
    through a list index and through an inlined lower configuration, which is
    how a layered run's own lower evaluation appears once the launcher has
    bound it.
    """
    module = launcher()
    inner = {"serve": {"gpu": 1},
             "driver": {"kind": "local_serve", "base_url": "http://x.invalid/v1", "model": "t"}}
    config = {"task_setup": {"options": {"evaluation": {"options": {
        "base_config": {"task_setup": {"options": {"evaluation": {"options": inner}}}},
        "base_patch": [{"task_setup": {"options": {"evaluation": {"options": dict(inner)}}}}]}}}}}
    skipped = module.served_per_round_sites(config)
    named = [where for where, _ in module.driver_sites(config)]
    assert skipped, "nothing recognised as served per round"
    assert set(skipped) <= set(named), (
        "these trails match no driver site, so matching them skips nothing: %r"
        % sorted(set(skipped) - set(named)))
    assert any("base_config" in where for where in skipped)
    assert any("base_patch[0]" in where for where in skipped)


def test_a_self_iteration_driver_is_probed_at_the_generation_it_resolves(tmp_path):
    """``{self_driver_base_url}``/``{self_driver_model}`` are bound by the run, not the launcher.

    The pre-flight used to send the literal placeholder, so every self-iteration
    example (OSWorld, WildClawBench, ...) was refused as could_not_bill with
    "unknown url type" before any request left the host.
    """
    module = launcher()
    harness = ROOT / "examples/self_iteration/osworld_target_gen0"
    with _Gateway(BILLS) as gateway:
        config = {
            "agent": {"driver": {"kind": "openai_compatible", "base_url": "{self_driver_base_url}",
                                 "model": "{self_driver_model}", "api_key_env": KEY_ENV,
                                 "api_protocol": "chat_completions"}},
            "self_iteration": {"subject": "harness", "initial": {
                "driver": {"base_url": gateway.base_url, "model": "probe-model"},
                "harness": {"path": str(harness), "scope": "target_agent", "runtime": "osworld"}}},
        }
        reading = module.probe_driver(config, {KEY_ENV: PROBE_KEY}, tmp_path)
        assert gateway.sent == ["/v1/chat/completions"]
    assert reading.outcome == "billed" and reading.billed is True
    assert reading.to_dict()["model"] == "probe-model"


# ------------------------------------------- every service, not only the Agent's
def test_every_model_service_the_configuration_names_is_pre_flighted(tmp_path):
    """One of several very different endpoints was being read as all of them.

    `probe_driver` said so itself: "a run whose layers name different endpoints
    or key variables is pre-flighted on one of them". A lower layer's driver, a
    loop operation's and an evaluation's judge or monitor were first tried by
    the run, after the cards were leased.
    """
    module = launcher()
    with _Gateway(BILLS) as good, _Gateway(OUT_OF_QUOTA) as bad:
        agent_driver = {"base_url": good.base_url, "model": "agent-model", "api_key_env": KEY_ENV}
        config = {
            "agent": {"driver": dict(agent_driver),
                      # Not a service: no endpoint, and it must not be probed.
                      "driver_transport": {"kind": "budgeted_proxy", "bounds_plugin": "x"}},
            "loop": {"driver": dict(agent_driver)},            # the same service, named twice
            "task_setup": {"options": {"evaluation": {"options": {
                "judge_driver": {"base_url": bad.base_url, "model": "judge-model",
                                 "api_key_env": KEY_ENV, "api_protocol": "responses",
                                 "output_limit_parameter": "max_output_tokens"},
                # A spec that cannot be read is nothing established, not a pass.
                "outer_driver": {"model": "outer-model", "api_protocol": "responses"},
                "base_patch": [{"agent": {"driver": {"base_url": good.base_url,
                                                     "model": "lower-layer-model",
                                                     "api_key_env": KEY_ENV}}}]}}}},
        }
        readings = module.probe_drivers(config, {KEY_ENV: PROBE_KEY})
        # Proven at the gateways, not only in the report: one call per service.
        assert len(good.sent) == 2 and len(bad.sent) == 1

    where = [reading["at"] for reading in readings]
    assert where == ["agent.driver",
                     "task_setup.options.evaluation.options.judge_driver",
                     "task_setup.options.evaluation.options.outer_driver",
                     "task_setup.options.evaluation.options.base_patch[0].agent.driver"]
    by_place = {reading["at"]: reading for reading in readings}

    top = by_place["agent.driver"]
    assert top["outcome"] == "billed" and top["model"] == "agent-model"
    assert top["api_protocol"] == "chat_completions"
    # The same service named elsewhere is that reading, not another call.
    assert top["also_at"] == ["loop.driver"]

    judge = by_place["task_setup.options.evaluation.options.judge_driver"]
    assert judge["outcome"] == "could_not_bill" and judge["model"] == "judge-model"
    assert judge["api_protocol"] == "responses" and judge["status"] == 403

    lower = by_place["task_setup.options.evaluation.options.base_patch[0].agent.driver"]
    assert lower["outcome"] == "billed" and lower["model"] == "lower-layer-model"

    outer = by_place["task_setup.options.evaluation.options.outer_driver"]
    assert outer["outcome"] == "not_probed" and "not a readable driver spec" in outer["reason"]
    assert outer["model"] == "outer-model"


def test_a_layers_lower_agent_is_probed_on_the_model_its_patch_gives_it(tmp_path):
    """The reading for a layer was the base config's model, not the patched one.

    A lower Agent's driver is a patch over another configuration -- one key,
    `model`, in the shipped `val_tasr26_double_dsh` -- so `driver_sites` found
    two sections and neither was the lower Agent's driver: the patch, which is
    not a readable spec, and the base config's own driver, which is the model
    *before* the patch. That one billed, so the pre-flight said a model works
    while the model the lower layer will use was never tried.
    """
    module = launcher()
    with _Gateway(BILLS) as gateway:
        config = {
            "agent": {"driver": {"base_url": gateway.base_url, "model": "upper-model",
                                 "api_key_env": KEY_ENV}},
            "task_setup": {"options": {"evaluation": {"plugin": "layer", "options": {
                "base_config": {"agent": {"driver": {"base_url": gateway.base_url,
                                                     "model": "base-model",
                                                     "api_key_env": KEY_ENV}}},
                "base_patch": [{"agent": {"driver": {"model": "lower-model"}}}],
            }}}},
        }
        readings = module.probe_drivers(config, {KEY_ENV: PROBE_KEY})
        # At the wire, not only in the report: the patched model was billed.
        billed = [asked.get("model") for asked in gateway.asked]

    assert "lower-model" in billed, billed
    by_place = {reading["at"]: reading for reading in readings}
    lower = by_place[module.LOWER_RUN_TRAIL]
    assert lower["outcome"] == "billed" and lower["model"] == "lower-model"

    # The patch itself is still reported, and now says what it is.
    patch = by_place["task_setup.options.evaluation.options.base_patch[0].agent.driver"]
    assert patch["outcome"] == "not_probed"
    assert "leaves out base_url, api_key_env" in patch["reason"]
    assert module.LOWER_RUN_TRAIL in patch["reason"]

    # And the base config's own driver keeps its own reading: it is a real
    # service, it just is not the lower Agent's.
    base = by_place["task_setup.options.evaluation.options.base_config.agent.driver"]
    assert base["outcome"] == "billed" and base["model"] == "base-model"
    assert sorted(billed) == ["base-model", "lower-model", "upper-model"], billed


def test_a_layer_whose_lower_run_cannot_be_resolved_adds_no_reading(tmp_path):
    """A lower run nobody can read is the configuration check's to refuse.

    `lower_run_preview` raises in the plugin's own wording for a `base_config`
    that is not an absolute path or is not there, and that wording belongs to
    the check. A pre-flight that cannot see the lower run has nothing to add,
    so it adds nothing rather than a reading that says nothing.
    """
    module = launcher()
    with _Gateway(BILLS) as gateway:
        config = {
            "agent": {"driver": {"base_url": gateway.base_url, "model": "upper-model",
                                 "api_key_env": KEY_ENV}},
            "task_setup": {"options": {"evaluation": {"plugin": "layer", "options": {
                "base_config": "relative/not/absolute.json",
            }}}},
        }
        readings = module.probe_drivers(config, {KEY_ENV: PROBE_KEY})
    assert [reading["at"] for reading in readings] == ["agent.driver"]
    assert module.lower_run_sites(config) == []


def test_a_service_other_than_the_agents_that_cannot_bill_stops_the_launch(tmp_path, monkeypatch,
                                                                           capsys):
    """The Agent's key billing a call said nothing about the judge's.

    The shipped example is launched through `--config` with one service added,
    so the refusal travels the whole path a launch does: bound configuration,
    pre-flight, refusal, and the run id still free afterwards.
    """
    module = launcher()
    with _Gateway(BILLS) as good, _Gateway(OUT_OF_QUOTA) as bad:
        profile = _staged(module, monkeypatch, tmp_path, gateway_url=good.base_url)
        raw = json.loads((ROOT / "examples/run_configs" / f"{EXAMPLE}.json")
                         .read_text(encoding="utf-8"))
        options = raw["task_setup"]["options"]["evaluation"]["options"]
        options["judge_driver"] = {"base_url": bad.base_url, "model": "judge-model",
                                   "api_key_env": KEY_ENV}
        path = tmp_path / "with-a-judge.json"
        path.write_text(json.dumps(raw), encoding="utf-8")
        code = module.main(["--site", str(SITE), "--config", str(path), "judge-a"])
        summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])

    assert code == 1
    assert summary["driver_probe_refused"] == [
        "task_setup.options.evaluation.options.judge_driver"]
    assert summary["driver_probe"]["outcome"] == "billed"   # the Agent's own key was fine
    places = {reading["at"]: reading["outcome"] for reading in summary["driver_probes"]}
    assert places["task_setup.options.evaluation.options.judge_driver"] == "could_not_bill"
    # A refusal leaves the run id free, exactly as a failed check does.
    assert not (Path(profile["records_root"]) / "judge-a").exists()


# ------------------------------- the universe of services, anchored on the files
#: Sections in the shipped examples that look like a model service and are not
#: one, named here rather than excluded by a rule. One, and only one: an
#: adapter smoke fixture whose deployment is ``kind: static`` with a ``-mock``
#: model name and no credential variable, and which is answered by guidellm's
#: own mock server. It bills nothing.
#:
#: ``examples/adapter_smoke/guidellm.json``'s deployment was the other
#: candidate and is not one: it names a model and no endpoint at all, so the
#: shape below never sees it. The assertion at the end of the test is what
#: established that -- an exception for a section that is not there would rot
#: into a licence for whatever turns up at that trail later.
NOT_SERVICES = {
    ("examples/adapter_smoke/genai_perf.json", "evaluation.candidate.deployment"),
}


def _service_shaped(node, trail=""):
    """Every dict in a configuration that looks like a model service, and where.

    Shape, not key name -- which is the point: the pre-flight matches by name,
    so the only way to know the names are enough is to look for the shape and
    see where it turns up.
    """
    found = []
    if isinstance(node, dict):
        if isinstance(node.get("model"), str) and any(
                isinstance(node.get(field), str)
                for field in ("base_url", "api_key_env", "api_protocol")):
            found.append((trail, node))
        for key, item in node.items():
            found.extend(_service_shaped(item, f"{trail}.{key}" if trail else str(key)))
    elif isinstance(node, list):
        for index, item in enumerate(node):
            found.extend(_service_shaped(item, f"{trail}[{index}]"))
    return found


def test_every_service_shaped_section_in_the_examples_is_one_this_matches():
    """The pre-flight matches by key name; nothing held that to the files.

    `driver_sites` said "measured over the 89 shipped run configs, that is the
    whole universe of them", and it was not:
    `task_setup.options.evaluation.options.policy_model` in
    `godel_gpqa_drop_configured.json` carries `base_url`, `model` and
    `api_key_env` and bills calls, and the name matched nothing -- so that
    launch passed its pre-flight, leased its cards, and met the refusal on the
    evaluation's first row, which is the exact failure the pre-flight exists to
    end.

    So the universe is taken from the producer -- every file under
    `examples/` -- by shape, and each one has to sit at a key the launcher's
    own predicate matches. A new key name is then a red test rather than a
    silent gap.
    """
    module = launcher()
    files = sorted(ROOT.joinpath("examples").rglob("*.json"))
    assert len(files) > 300, "the examples were not scanned: %d files" % len(files)

    missed, checked = [], 0
    for path in files:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        # What the pre-flight would actually find in this file, from the
        # launcher's own walk rather than a second copy of its rule.
        matched = {trail for trail, _ in module.driver_sites(raw)}
        for trail, _section in _service_shaped(raw):
            checked += 1
            where = (str(path.relative_to(ROOT)), trail)
            if where in NOT_SERVICES:
                continue
            if trail not in matched:
                missed.append(where)
    assert checked > 100, "the shape predicate found almost nothing: %d" % checked
    assert missed == [], missed
    # And the named exceptions are really there, so the list cannot rot into a
    # licence for whatever turns up next.
    for path, trail in sorted(NOT_SERVICES):
        raw = json.loads(ROOT.joinpath(path).read_text(encoding="utf-8"))
        assert trail in {found for found, _ in _service_shaped(raw)}, (path, trail)


def test_a_service_section_that_is_not_a_driver_is_probed_on_the_fields_a_driver_has(tmp_path):
    """`policy_model` is a plugin's options section with an endpoint inside it.

    Thirteen keys, five of which a driver spec knows. Handed over whole it
    would be `not_probed` for being unreadable, which is the silence this is
    meant to end; a section spelled `driver` still gets no such latitude,
    because there an unknown field is a configuration error.
    """
    module = launcher()
    with _Gateway(OUT_OF_QUOTA) as bad:
        config = {"task_setup": {"options": {"evaluation": {"options": {"policy_model": {
            "base_url": bad.base_url, "model": "policy-model", "api_key_env": KEY_ENV,
            "output_limit_parameter": "max_tokens", "timeout_s": 60,
            # The plugin's own settings, which a driver spec has never heard of.
            "max_calls_per_row": 2, "budget_scope": "evaluation", "temperature": 0.0,
            "transport_retries": 3, "blocked_prompts": "none", "max_run_tokens": 10,
        }}}}}}
        readings = module.probe_drivers(config, {KEY_ENV: PROBE_KEY})
        assert len(bad.sent) == 1, "the service was not probed at all"

    by_place = {reading["at"]: reading for reading in readings}
    probed = by_place["task_setup.options.evaluation.options.policy_model"]
    assert probed["outcome"] == "could_not_bill" and probed["model"] == "policy-model"
    assert probed["status"] == 403

    # A section spelled driver keeps the strict reading.
    strict = module.probe_drivers(
        {"loop": {"driver": {"base_url": "http://x.invalid/v1", "model": "m",
                             "max_calls_per_row": 2}}}, {})
    reading = {item["at"]: item for item in strict}["loop.driver"]
    assert reading["outcome"] == "not_probed"
    assert "not a readable driver spec" in reading["reason"]
