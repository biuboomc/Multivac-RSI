"""The served target answers only the Host that started it.

``multivac_rsi.serve.DEFAULT_VLLM_BIND_HOST`` is ``0.0.0.0`` and nothing in
``multivac_rsi.serve`` has ever passed ``--api-key``, so an OSWorld target was a
vLLM on a routable cluster address that asked for no credential: anyone who
could reach it could spend our cards and query the candidate adapter. Found by
review of the Harbor lane, which serves the same way; the harness and weights
evaluators share ``served_target``, so both arms of the matrix were open.

Loopback is not an option here. The two consumers are this controller's own
readiness poll and the Host-owned metered proxy, both on the control host,
while the server runs on a GPU worker -- the desktop unit never reaches the
server at all, only the proxy. So the server gets a key instead, generated per
round, carried in the launch environment (never in a command line, which the
gateway records verbatim), and removed when the lease is released.

These tests hold that, and one thing more: that the server is *checked* to
refuse an anonymous request. The key reaches vLLM through ``VLLM_API_KEY``, and
a build that did not read that variable would serve unauthenticated while every
authorized request still worked -- an invisible failure. One anonymous request
per round makes it visible.
"""
import importlib
import json
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest


def _module(name):
    return importlib.import_module(
        "examples.task_packages.osworld_harness.adapters." + name)


serving = _module("target_serving")
CONTEXT = 4096


def settings(**fields):
    base = {"image": "registry.example/vllm@sha256:" + "a" * 64, "context": CONTEXT,
            "served_model": "osworld-target", "gpu": 1}
    return serving.ServeSettings(**{**base, **fields})


def full_checkpoint(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text('{"model_type":"qwen3_5"}', encoding="utf-8")
    (path / "model-00001-of-00001.safetensors").write_bytes(b"weights")
    return path


# ------------------------------------------- what a configuration may not do
def test_a_configuration_cannot_route_the_key_through_the_command_line():
    """``environment`` becomes ``env K=V`` in argv, and argv is ledgered verbatim."""
    with pytest.raises(ValueError, match="may not travel in a command line"):
        settings(environment={"VLLM_API_KEY": "sk-whatever"})


def test_a_configuration_cannot_put_a_key_in_the_servers_arguments():
    with pytest.raises(ValueError, match="the API key"):
        settings(server_args=["--api-key", "sk-whatever"])


def test_a_configuration_still_cannot_move_the_bind_address():
    """Already true through the platform's RESERVED_SERVER_ARGS; held here too."""
    with pytest.raises(ValueError, match="the address"):
        settings(server_args=["--host", "127.0.0.1"])


# ----------------------------------------------------- the two small helpers
def test_an_authorized_request_carries_the_key_as_a_bearer_token():
    request = serving.authorized("http://t.invalid/v1/models", "osw-abc")
    assert request.get_header("Authorization") == "Bearer osw-abc"
    assert request.full_url == "http://t.invalid/v1/models"


class Opener:
    """Answers or refuses, as a server with or without a key would."""

    def __init__(self, *, code=None, payload=None, error=None):
        self.code, self.payload, self.error = code, payload, error
        self.seen = []

    def open(self, request, timeout=None):
        self.seen.append(request.get_header("Authorization"))
        if self.error is not None:
            raise self.error
        if self.code is not None:
            raise urllib.error.HTTPError(request.full_url, self.code, "no", None, None)
        import io

        return io.BytesIO(json.dumps(self.payload).encode("utf-8"))


@pytest.mark.parametrize("code", [401, 403])
def test_a_server_that_refuses_an_anonymous_request_passes_the_check(code):
    assert serving.refuses_anonymous(Opener(code=code), "http://t.invalid/v1/models") is True


def test_a_server_that_answers_an_anonymous_request_fails_the_check():
    opener = Opener(payload={"data": []})
    assert serving.refuses_anonymous(opener, "http://t.invalid/v1/models") is False
    assert opener.seen == [None], "the check must ask without a key"


@pytest.mark.parametrize("code", [404, 500])
def test_some_other_status_is_not_a_refusal(code):
    """A 500 says nothing about whether a key is required."""
    assert serving.refuses_anonymous(Opener(code=code), "http://t.invalid/v1/models") is False


def test_an_unreachable_server_is_not_a_refusal():
    assert serving.refuses_anonymous(Opener(error=OSError("no route")),
                                     "http://t.invalid/v1/models") is False


# ------------------------------------------------------------- a whole round
class Compute:
    def __init__(self, events=None):
        self.released = []
        #: One ordered log shared with the Host, so a test can assert that one
        #: operation happened before another instead of reading the source and
        #: asserting that one string appears before another -- which passes
        #: whichever order the operations actually run in.
        self.events = events if events is not None else []

    def connect_exec(self, lease, argv, timeout_s=None):
        if argv[:2] == ["python3", "-c"] and "socket" in argv[2]:
            return SimpleNamespace(exit_code=0, timed_out=False, stdout="10.0.0.7\n")
        return SimpleNamespace(exit_code=0, timed_out=False, stdout=json.dumps({"ok": True}))

    def put(self, lease, source, target):
        self.events.append(("put", str(target)))

    def wait(self, lease, state, timeout_s):
        """``wait_compute_ready`` asks for READY; the round now waits itself."""
        return "READY"

    def release(self, lease):
        self.released.append(lease)


class Host:
    """Enough Host to run ``served_target`` without a card."""

    def __init__(self):
        self.events = []
        self.compute = Compute(self.events)
        self.launched = []
        self.journal = []

    def host_compute(self):
        return self.compute

    def request_deploy(self, generation, **options):
        return "lease-1"

    def launch_model_service(self, lease, *, weight_dir, public_host, argv, port,
                             environment=None):
        self.launched.append({"argv": list(argv), "environment": dict(environment or {}),
                              "port": port, "public_host": public_host})
        self.events.append(("launch", str(port)))
        return "http://%s:%d" % (public_host, port)

    def serve_process_alive(self, lease, *, port):
        return True

    def trajectory_journal(self):
        return SimpleNamespace(append=lambda event, **fields: self.journal.append((event, fields)))


def ready_payload(name=None):
    return {"data": [{"id": name or "osworld-target", "max_model_len": CONTEXT}]}


def served(tmp_path, monkeypatch, *, anonymous_code=401, payload=None):
    """Run ``served_target`` against a fake lease and a fake HTTP opener."""
    host = Host()
    seen = []

    class RoundOpener:
        def open(self, request, timeout=None):
            header = request.get_header("Authorization")
            seen.append(header)
            if header is None:
                raise urllib.error.HTTPError(request.full_url, anonymous_code, "no", None, None)
            import io

            return io.BytesIO(json.dumps(payload or ready_payload()).encode("utf-8"))

    monkeypatch.setattr(serving.urllib.request, "build_opener", lambda *a, **k: RoundOpener())
    monkeypatch.delenv(serving.TARGET_KEY_ENV, raising=False)
    return host, seen


def test_the_server_is_started_with_a_key_that_is_in_no_argument(tmp_path, monkeypatch):
    host, _ = served(tmp_path, monkeypatch)
    with serving.served_target(host, settings(), full_checkpoint(tmp_path / "base")) as (url, facts):
        assert url == "http://10.0.0.7:8000/v1"
        launch = host.launched[0]
        key = launch["environment"][serving.TARGET_KEY_SERVER_ENV]
        assert key and key.startswith("osw-")
        for argument in launch["argv"]:
            assert key not in argument, "the key reached the command line: %r" % argument
        # And the Host-side variable the proxy will read holds the same key.
        import os

        assert os.environ[serving.TARGET_KEY_ENV] == key


def test_the_round_asks_the_server_with_the_key_and_then_without_it(tmp_path, monkeypatch):
    host, seen = served(tmp_path, monkeypatch)
    with serving.served_target(host, settings(), full_checkpoint(tmp_path / "base")):
        pass
    assert seen[0] is not None and seen[0].startswith("Bearer osw-")
    assert seen[-1] is None, "the round never checked that a key is required"


def test_a_server_that_answers_without_a_key_fails_the_round(tmp_path, monkeypatch):
    """The whole point: an open server costs the cards, so the round is refused."""
    host, _ = served(tmp_path, monkeypatch, anonymous_code=None)

    class OpenOpener:
        def open(self, request, timeout=None):
            import io

            return io.BytesIO(json.dumps(ready_payload()).encode("utf-8"))

    monkeypatch.setattr(serving.urllib.request, "build_opener", lambda *a, **k: OpenOpener())
    with pytest.raises(RuntimeError, match="answered a request carrying no key"):
        with serving.served_target(host, settings(), full_checkpoint(tmp_path / "base")):
            pass
    assert host.compute.released == ["lease-1"], "the card outlived the refusal"


def test_the_key_does_not_outlive_the_lease(tmp_path, monkeypatch):
    import os

    host, _ = served(tmp_path, monkeypatch)
    with serving.served_target(host, settings(), full_checkpoint(tmp_path / "base")):
        assert serving.TARGET_KEY_ENV in os.environ
    assert serving.TARGET_KEY_ENV not in os.environ
    assert host.compute.released == ["lease-1"]


def test_the_receipt_says_the_target_was_authenticated_and_names_no_value(tmp_path, monkeypatch):
    import os

    host, _ = served(tmp_path, monkeypatch)
    with serving.served_target(host, settings(), full_checkpoint(tmp_path / "base")) as (_, facts):
        key = os.environ[serving.TARGET_KEY_ENV]
        assert facts["api_key_env"] == serving.TARGET_KEY_ENV
        assert key not in json.dumps(facts), "a receipt carries the key itself"


def test_the_key_is_declared_so_the_platform_redacts_it_by_value(tmp_path, monkeypatch):
    """``failure_text`` redacts by real value, keyed on declared variable names."""
    from multivac_rsi import failure_text

    host, _ = served(tmp_path, monkeypatch)
    with serving.served_target(host, settings(), full_checkpoint(tmp_path / "base")):
        import os

        key = os.environ[serving.TARGET_KEY_ENV]
        assert key in failure_text.secret_values(os.environ)
        assert failure_text.redact("tried " + key, failure_text.secret_values(os.environ)) \
            == "tried [REDACTED]"


# ------------------------------------------------- what the consumer is told
def built_spec(monkeypatch, **endpoint_args):
    """The driver spec ``session_endpoint`` hands the budgeted proxy."""
    import contextlib

    import multivac_rsi.driver_transport as transport_module

    captured = {}

    @contextlib.contextmanager
    def fake(host, spec, transport, *, purpose=None, **options):
        captured["spec"] = spec
        yield SimpleNamespace(base_url="http://proxy.invalid/v1", api_key="proxy-key",
                              model=spec.model, scope_id="scope-1", operation="op",
                              delivery="tcp", bridge_root=None)

    monkeypatch.setattr(transport_module, "budgeted_endpoint", fake)
    driver = {"kind": "openai_compatible", "base_url": "http://configured.invalid/v1",
              "model": "osworld-target", "timeout_s": 60, "api_key_env": "SOME_HOST_CREDENTIAL"}
    with serving.session_endpoint(object(), driver, {"kind": "budgeted_proxy"},
                                  purpose="osworld_weights", **endpoint_args) as endpoint:
        captured["endpoint"] = endpoint
    return captured


def test_a_lease_served_target_is_reached_with_that_servers_own_key(monkeypatch):
    """Not with a Host credential, whatever a configuration happens to name."""
    captured = built_spec(monkeypatch, base_url="http://10.0.0.7:8000/v1")
    assert captured["spec"].api_key_env == serving.TARGET_KEY_ENV
    assert captured["spec"].base_url == "http://10.0.0.7:8000/v1"
    # The unit is handed the proxy's own key, never the server's.
    assert captured["endpoint"].api_key == "proxy-key"


def test_an_external_target_keeps_the_credential_its_configuration_names(monkeypatch):
    """Only a target this round served is reached with this round's key."""
    captured = built_spec(monkeypatch)
    assert captured["spec"].api_key_env == "SOME_HOST_CREDENTIAL"


# ------------------------------------------------- the card is always released
def test_a_card_that_never_becomes_ready_is_still_released(tmp_path, monkeypatch):
    """The lease id has to exist before anything can fail.

    ``request_deploy`` used to wait inside itself, so a queue timeout, a
    terminal placement or an interrupt during the wait raised before the id
    was assigned -- and a job placed afterwards held a card nobody could
    release for its whole execution timeout, 8 h in this configuration.
    """
    import multivac_rsi.compute.readiness as readiness

    host, _ = served(tmp_path, monkeypatch)

    def never(compute, lease, deadline_s):
        raise readiness.ResourceReadinessError("configured resource readiness deadline exceeded")

    monkeypatch.setattr(readiness, "wait_compute_ready", never)
    with pytest.raises(readiness.ResourceReadinessError):
        with serving.served_target(host, settings(), full_checkpoint(tmp_path / "base")):
            pass
    assert host.compute.released == ["lease-1"], "the card outlived the failed wait"


def test_the_round_waits_for_the_card_itself(tmp_path, monkeypatch):
    """Not inside request_deploy: the wait has to be where finally can see it."""
    import multivac_rsi.compute.readiness as readiness

    host, _ = served(tmp_path, monkeypatch)
    seen = []
    real = readiness.wait_compute_ready
    monkeypatch.setattr(readiness, "wait_compute_ready",
                        lambda compute, lease, deadline_s: seen.append((lease, deadline_s))
                        or real(compute, lease, deadline_s))
    with serving.served_target(host, settings(), full_checkpoint(tmp_path / "base")):
        pass
    assert seen == [("lease-1", settings().queue_timeout_s)]


def test_a_server_listing_the_wrong_target_is_reported_as_that_and_not_as_silence(tmp_path, monkeypatch):
    """A mismatch costs the whole ready_timeout_s, so it must at least say what it was.

    ``endpoint_serves`` raised ValueError and the readiness loop caught
    ValueError, so a configuration whose served name or context disagreed with
    the server polled for the full ready_timeout_s -- 7200 s of eight cards in
    the 27B configurations -- and then reported that the server "did not become
    ready". It had answered every time.
    """
    monkeypatch.setattr(serving, "POLL_S", 0)
    host, _ = served(tmp_path, monkeypatch,
                     payload={"data": [{"id": "some-other-model", "max_model_len": CONTEXT}]})
    with pytest.raises(RuntimeError) as error:
        with serving.served_target(host, settings(ready_timeout_s=1),
                                   full_checkpoint(tmp_path / "base")):
            pass
    message = str(error.value)
    assert "never listed the target this evaluation asked for" in message
    assert "osworld-target" in message, 'what it wanted'
    assert "some-other-model" in message, 'what the server had'
    assert not isinstance(error.value, TimeoutError)


def test_a_context_that_disagrees_is_the_same_kind_of_mismatch(tmp_path, monkeypatch):
    """The served name can match while the window does not, which is still the wrong target."""
    monkeypatch.setattr(serving, "POLL_S", 0)
    host, _ = served(tmp_path, monkeypatch,
                     payload={"data": [{"id": "osworld-target", "max_model_len": CONTEXT // 2}]})
    with pytest.raises(RuntimeError) as error:
        with serving.served_target(host, settings(ready_timeout_s=1),
                                   full_checkpoint(tmp_path / "base")):
            pass
    assert str(CONTEXT) in str(error.value) and str(CONTEXT // 2) in str(error.value)


def test_a_target_that_appears_late_is_still_waited_for(tmp_path, monkeypatch):
    """The retry is the point: a LoRA can register a moment after the base does."""
    monkeypatch.setattr(serving, "POLL_S", 0)
    host = Host()
    answers = [{"data": [{"id": "osworld-target", "max_model_len": CONTEXT // 2}]},
               {"data": [{"id": "osworld-target", "max_model_len": CONTEXT}]}]

    class LateOpener:
        def open(self, request, timeout=None):
            import io

            if request.get_header("Authorization") is None:
                raise urllib.error.HTTPError(request.full_url, 401, "no", None, None)
            body = answers[0] if len(answers) > 1 else answers[0]
            if len(answers) > 1:
                answers.pop(0)
            return io.BytesIO(json.dumps(body).encode("utf-8"))

    monkeypatch.setattr(serving.urllib.request, "build_opener", lambda *a, **k: LateOpener())
    monkeypatch.delenv(serving.TARGET_KEY_ENV, raising=False)
    with serving.served_target(host, settings(ready_timeout_s=30),
                               full_checkpoint(tmp_path / "base")) as (url, _):
        assert url.endswith("/v1")


def test_the_listing_in_a_failure_is_bounded(tmp_path, monkeypatch):
    """A server with hundreds of models must not put all of them in one message."""
    rows = [{"id": "m%d" % index, "max_model_len": CONTEXT} for index in range(50)]
    assert len(serving.served_models({"data": rows})) == 8
    assert serving.served_models("not a listing") == []
