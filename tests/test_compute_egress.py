"""The declared egress proxy: off by default, explicit when on, never in front of the model relay."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from multivac_rsi.compute.containers import LeaseContainers
from multivac_rsi.compute.egress import DEFAULT_NO_PROXY, PROXY_VARIABLES, EgressProxy, host_of, merge_environment

ROOT = Path(__file__).resolve().parents[1]
PROXY = "http://192.0.2.10:3128"  # TEST-NET-1, never a real site address


def test_egress_is_off_unless_declared():
    assert EgressProxy.from_config(None) is None
    assert EgressProxy.from_config({"proxy": None}) is None
    assert EgressProxy.from_config({"proxy": ""}) is None
    assert merge_environment({"A": "1"}, None) == {"A": "1"}


def test_a_declared_proxy_sets_every_variable_and_keeps_internal_traffic_direct():
    egress = EgressProxy.from_config({"proxy": PROXY, "no_proxy": ["mirror.internal"]})
    env = egress.environment(bypass=("http://control.test:41000/v1", "127.0.0.1"))
    assert set(env) == set(PROXY_VARIABLES)
    assert env["HTTPS_PROXY"] == env["http_proxy"] == env["ALL_PROXY"] == PROXY
    skip = env["NO_PROXY"].split(",")
    assert env["no_proxy"] == env["NO_PROXY"]
    assert skip[:len(DEFAULT_NO_PROXY)] == list(DEFAULT_NO_PROXY)
    assert "mirror.internal" in skip and "control.test" in skip and skip.count("127.0.0.1") == 1
    # The site's own carrier-grade and private ranges never go through the proxy.
    assert egress.covers("100.64.0.1") and egress.covers("10.0.0.2") and egress.covers("localhost")
    assert not egress.covers("huggingface.co")


@pytest.mark.parametrize("raw", [
    {"proxy": "ftp://192.0.2.10:21"}, {"proxy": "http://192.0.2.10"}, {"proxy": "http://user:pw@192.0.2.10:1"},
    {"proxy": "http://192.0.2.10:1/path"}, {"proxy": PROXY, "no_proxy": "a,b"}, {"proxy": PROXY, "no_proxy": ["a b"]},
    {"proxy": PROXY, "extra": 1}, {"no_proxy": ["x"]}, "http://192.0.2.10:1"])
def test_a_malformed_declaration_is_refused(raw):
    with pytest.raises(ValueError):
        EgressProxy.from_config(raw)


def test_the_fingerprint_description_leaves_the_address_out():
    described = json.dumps(EgressProxy(PROXY, ("x.test",)).protocol())
    assert "192.0.2.10" not in described and "3128" not in described and "x.test" in described


def test_a_container_that_sets_its_own_proxy_beside_a_declared_one_is_refused():
    with pytest.raises(ValueError, match="sets its own"):
        merge_environment({"https_proxy": "http://other:1"}, EgressProxy(PROXY))
    assert host_of("http://h.test:1/v1") == "h.test" and host_of("h.test") == "h.test"


def test_only_the_container_that_declares_egress_gets_it():
    calls = []
    boxes = LeaseContainers(lambda capability_id, **arguments: calls.append(arguments) or
                            {"exit_code": 0, "stdout": "", "stderr": ""})
    boxes.start("with", "img", cpus=1, mem_gb=1, env={"A": "1"}, egress=EgressProxy(PROXY),
                egress_bypass=("http://relay.test:9/v1",))
    boxes.start("without", "img", cpus=1, mem_gb=1, env={"A": "1"})
    with_egress, without = calls
    assert with_egress["env"]["A"] == "1" and with_egress["env"]["HTTPS_PROXY"] == PROXY
    assert "relay.test" in with_egress["env"]["NO_PROXY"].split(",")
    assert without["env"] == {"A": "1"}


def test_the_cua_fragment_names_the_proxy_only_as_a_site_value():
    fragment = json.loads((ROOT / "examples/config_fragments/cua_egress_proxy.json").read_text(encoding="utf-8"))
    options = fragment["task_setup"]["options"]["evaluation"]["options"]
    assert options == {"egress": {"proxy": "{site:egress_proxy}"}}
    # The Agent's own unit is not a dimension this fragment touches.
    assert set(fragment) == {"task_setup"}
