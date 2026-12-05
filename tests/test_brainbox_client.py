"""Brainbox management client against a recorded fake transport."""
import json
from urllib.parse import parse_qs, urlsplit

import pytest
from multivac_rsi_evals_harbor import harbor_environments
from multivac_rsi_evals_harbor.sandboxes.brainbox import (SYSTEM_PORT, BrainboxClient, BrainboxError, BrainboxHTTPError,
                                        environment_spec, redact, resolve_credential, sdk_domain)

CREDENTIAL = "ak-0123456789:sk-abcdefghijkl"


class FakeBrainbox:
    def __init__(self, environments=(), states=("pending", "running")):
        self.environments = [dict(item) for item in environments]
        self.states = list(states)
        self.calls = []

    def __call__(self, method, url, headers, data, timeout):
        parts = urlsplit(url)
        query = parse_qs(parts.query)
        path = parts.path.split("/v1", 1)[1]
        body = json.loads(data) if data else None
        self.calls.append((method, path, query, body, dict(headers)))
        if method == "GET" and path == "/sandbox-environments":
            return 200, json.dumps({"items": self.environments, "pagination": {"hasNextPage": False}}).encode()
        if method == "POST" and path == "/sandbox-environments":
            created = {"id": "env-new", **body}
            self.environments.append(created)
            return 201, json.dumps(created).encode()
        if method == "POST" and path == "/sandboxes":
            return 202, json.dumps({"id": "sbx-1", "name": body["name"]}).encode()
        if method == "GET" and path == "/sandboxes/sbx-1":
            state = self.states.pop(0) if len(self.states) > 1 else self.states[0]
            return 200, json.dumps({"id": "sbx-1", "status": {"state": state}, "accessToken": "sat-secret"}).encode()
        if method == "POST" and path == "/sandboxes/sbx-1/stop":
            return 204, b""
        return 403, f"denied for {CREDENTIAL}".encode()


def client(fake):
    return BrainboxClient(api_base="https://box.example/brainbox", project="proj-a", credential=CREDENTIAL,
                          transport=fake)


def spec(**overrides):
    values = {"cpu": "2", "memory": "4Gi", "lifecycle_minutes": 120, "name_prefix": "harbor"}
    values.update(overrides)
    return environment_spec("registry.example/img@sha256:" + "a" * 64, **values)


def test_template_name_follows_its_immutable_fields_and_keeps_the_system_port():
    first, same, other = spec(), spec(), spec(cpu="4")
    assert first["name"] == same["name"] != other["name"]
    assert first["name"].startswith("harbor-")
    assert first["ports"][0]["containerPort"] == SYSTEM_PORT
    # Finite: bounded by the lifecycle (120 min) plus the margin.
    assert first["entrypoint"] == ["sleep", str(120 * 60 + 600)]
    with pytest.raises(ValueError):
        spec(lifecycle_minutes=2)


def test_every_request_is_project_scoped_and_sends_the_credential_header():
    fake = FakeBrainbox()
    client(fake).list_environments(keyword="x")
    method, path, query, _, headers = fake.calls[0]
    assert (method, path, query["project"]) == ("GET", "/sandbox-environments", ["proj-a"])
    assert headers["OPEN-SANDBOX-API-KEY"] == CREDENTIAL


def test_matching_template_is_reused_and_a_different_one_is_refused():
    wanted = spec()
    fake = FakeBrainbox([{"id": "env-1", **wanted}])
    environment, created = client(fake).ensure_environment(wanted)
    assert (environment["id"], created) == ("env-1", False)
    assert not any(call[0] == "POST" for call in fake.calls)
    changed = dict(wanted, resources={"cpu": "8", "memory": "4Gi"})
    with pytest.raises(BrainboxError, match="different immutable fields"):
        client(FakeBrainbox([{"id": "env-1", **changed}])).ensure_environment(wanted)


def test_missing_template_is_created():
    fake = FakeBrainbox()
    environment, created = client(fake).ensure_environment(spec())
    assert (environment["id"], created) == ("env-new", True)


def test_wait_running_polls_until_running_and_strips_the_access_token():
    fake = FakeBrainbox(states=("pending", "pending", "running"))
    info = client(fake).wait_running("sbx-1", timeout_s=60, sleep=lambda _: None)
    assert info["accessToken"] == "<redacted>"
    with pytest.raises(BrainboxError, match="failed"):
        client(FakeBrainbox(states=("failed",))).wait_running("sbx-1", timeout_s=60, sleep=lambda _: None)


def test_http_errors_never_echo_the_credential():
    with pytest.raises(BrainboxHTTPError) as caught:
        client(FakeBrainbox()).delete_sandbox("sbx-1")
    assert caught.value.status == 403
    assert "0123456789" not in str(caught.value) and "abcdefghijkl" not in str(caught.value)


def test_credential_comes_only_from_the_configured_variable_names():
    env = {"MY_AK": "ak", "MY_SK": "sk", "COMBINED": "a:b"}
    assert resolve_credential("COMBINED", environ=env) == "a:b"
    assert resolve_credential(None, "MY_AK", "MY_SK", environ=env) == "ak:sk"
    with pytest.raises(BrainboxError, match="UNSET"):
        resolve_credential("UNSET", environ=env)


def test_sdk_domain_and_redaction():
    assert sdk_domain("https://box.example/brainbox") == "https://box.example/brainbox"
    assert sdk_domain("https://box.example/brainbox/v1/") == "https://box.example/brainbox"
    assert redact({"a": [{"access_token": "x"}], "b": 1}) == {"a": [{"access_token": "<redacted>"}], "b": 1}


def test_registered_names_become_import_paths_and_others_pass_through():
    assert "brainbox" in harbor_environments.available()
    assert harbor_environments.harbor_environment_config({"type": "brainbox", "kwargs": {"project": "p"}}) == {
        "import_path": "multivac_rsi_evals_harbor.harbor_environments.brainbox:BrainboxEnvironment", "kwargs": {"project": "p"}}
    assert harbor_environments.harbor_environment_config({"type": "docker"}) == {"type": "docker", "kwargs": {}}
    with pytest.raises(ValueError):
        harbor_environments.harbor_environment_config({"type": "docker", "image": "x"})


def test_credentials_with_control_characters_are_refused_without_echoing_them():
    with pytest.raises(ValueError) as caught:
        BrainboxClient(api_base="https://box.example", project="p", credential="ak-0123456789\r:sk-abcdefghijkl")
    assert "0123456789" not in str(caught.value) and "CRLF" in str(caught.value)


def test_transport_failures_are_scrubbed_and_not_chained():
    def leaking(method, url, headers, data, timeout):
        raise ValueError("Invalid header value %r" % headers["OPEN-SANDBOX-API-KEY"])
    with pytest.raises(BrainboxError) as caught:
        client(leaking).list_environments()
    assert "0123456789" not in str(caught.value) and "abcdefghijkl" not in str(caught.value)
    assert caught.value.__cause__ is None and caught.value.__suppress_context__
