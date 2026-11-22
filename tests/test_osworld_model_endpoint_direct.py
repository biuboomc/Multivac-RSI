"""The model's traffic never leaves through the egress proxy the tasks' downloads need.

Fourteen of these forty tasks download their setup files, so the loop container
has to be given the site's proxy (measured 2026-11-19: with none, each of them
hangs for its setup bound and the gate round is invalid). That proxy exists for
the downloads and for nothing else. The model endpoint is the measurement
itself, and a shared HTTP hop in front of it changes the latency, the failure
modes and -- when the endpoint is a managed server on a lease -- whether the
request arrives at all.

``EgressProxy`` keeps loopback and every private and carrier-grade range direct
by default, which is where a managed server on this cluster is, and the loop
adds the endpoint to the bypass list. These tests assert the *result* of that,
because "it is probably covered" is how a round of timeouts gets configured.

Every address here is a documentation address (RFC 5737) or an unassigned one:
no deployment's proxy or gateway belongs in a tracked file.
"""
import importlib
import inspect

import pytest

from multivac_rsi.compute.egress import EgressProxy


def _module(name):
    package = "examples.task_packages.osworld_harness.adapters"
    return importlib.import_module(package + "." + name)


runner = _module("runner")


PROXY = EgressProxy("http://100.64.0.11:3128", ("203.0.113.9",))


def test_no_egress_means_nothing_to_check():
    """Without a proxy there is no hop to keep the model off."""
    assert runner.assert_model_endpoint_direct(None, "http://203.0.113.11:8000/v1") == "203.0.113.11"


def test_a_managed_server_on_the_cluster_is_direct_by_default():
    """A lease address is carrier-grade NAT, which the defaults always keep direct."""
    assert runner.assert_model_endpoint_direct(PROXY, "http://100.64.0.12:8000/v1") == "100.64.0.12"


def test_loopback_is_direct():
    """A shared_file endpoint is a relay on the loop's own loopback."""
    assert runner.assert_model_endpoint_direct(PROXY, "http://127.0.0.1:18080/v1") == "127.0.0.1"


def test_a_public_endpoint_with_no_bypass_is_refused():
    with pytest.raises(ValueError, match="is not kept off that proxy"):
        runner.assert_model_endpoint_direct(PROXY, "https://api.example.com/v1")


def test_the_same_endpoint_is_accepted_when_the_caller_keeps_it_direct():
    """This is what ``loop`` does: the endpoint's own URL goes into the bypass list."""
    assert runner.assert_model_endpoint_direct(
        PROXY, "https://api.example.com/v1", bypass=("https://api.example.com/v1",)) == "api.example.com"


def test_a_declared_no_proxy_entry_also_satisfies_it():
    """The configuration can say it, rather than relying on the caller."""
    proxy = EgressProxy("http://100.64.0.11:3128", ("api.example.com",))
    assert runner.assert_model_endpoint_direct(proxy, "https://api.example.com/v1") == "api.example.com"


def test_the_refusal_names_the_host_and_what_to_do():
    with pytest.raises(ValueError) as error:
        runner.assert_model_endpoint_direct(PROXY, "https://api.example.com/v1")
    message = str(error.value)
    assert "api.example.com" in message
    assert "egress no_proxy" in message
    # Never the address of the site's proxy.
    assert "100.64.0.11" not in message
    assert "3128" not in message


def test_the_check_does_not_widen_the_proxys_own_bypass_list():
    """A caller's bypass is for that one call; the declared configuration is unchanged."""
    runner.assert_model_endpoint_direct(PROXY, "https://api.example.com/v1",
                                        bypass=("https://api.example.com/v1",))
    assert PROXY.no_proxy == ("203.0.113.9",)
    assert not PROXY.covers("api.example.com")


def test_the_loop_container_checks_before_it_drives_anything():
    """Not a convention: the one place that starts the container calls it."""
    source = inspect.getsource(runner.OsWorldUnitRunner.loop)
    assert "assert_model_endpoint_direct(settings.egress" in source
    # With the same bypass list the container's NO_PROXY is built from, and the
    # URL the loop will actually open rather than the endpoint as configured.
    assert "bypass=bypass)" in source
    assert "self._model(endpoint)[" in source
    # Before the lease, so a misconfigured endpoint costs no container.
    assert source.index("assert_model_endpoint_direct") < source.index("self.containers.lease")
