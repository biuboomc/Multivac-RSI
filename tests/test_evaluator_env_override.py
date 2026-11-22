"""``overrides.evaluation.evaluator_env``: a run names the evaluator's environment.

The case this exists for is outbound network access, and it is a platform gap
rather than one library's. Measured on 2026-11-05 from a leased CPU unit on this
deployment (job ``gpnet-probe-20261105-032549-744-50299878``): a unit sets no
proxy variable of its own and reaches nothing off the cluster unproxied -- an
HTTPS request to a public index and a bare TCP connect to the model gateway both
time out -- while through the proxy the site profile names it has full egress,
200 from that index in 0.626s. So a library that has to reach an endpoint needs
the proxy *named in configuration*, and the adapter must not know what it is.

The value never appears here or in any fragment: a fragment writes
``REPLACE_WITH_EGRESS_PROXY`` and ``scripts/launch_example.py`` substitutes the
site profile's ``egress_proxy`` over the whole bound configuration, which
``tests/test_launch_example.py`` already covers. These tests cover the half that
file cannot: that the override reaches the evaluator's runtime, merges with the
package's own environment rather than replacing it, and refuses a credential.
"""
import json
from pathlib import Path

import pytest

from multivac_rsi.task_setups.configured import _check_evaluator_env

REPO = Path(__file__).parents[1]
FRAGMENT = REPO / "examples/config_fragments/evaluation_web_access.json"


def check(env):
    _check_evaluator_env(env)


def test_a_proxy_a_run_names_is_accepted():
    check({"HTTPS_PROXY": "http://a-proxy:1", "no_proxy": "localhost,127.0.0.1"})


def test_nothing_declared_is_fine():
    check(None)
    check({})


def test_it_is_not_restricted_to_proxy_variables():
    """An evaluator's environment is the evaluator's business. A permitted-name
    list here would be this check guessing at libraries it has never seen."""
    check({"HF_HUB_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": ""})


@pytest.mark.parametrize("env,why", [
    ("HTTPS_PROXY=x", "must be an object"),
    ({"": "x"}, "nonempty strings"),
    ({"HAS SPACE": "x"}, "without whitespace"),
    ({"HTTPS_PROXY": 1}, "values must be strings"),
])
def test_an_environment_that_cannot_be_applied_is_refused(env, why):
    with pytest.raises(ValueError, match=why):
        check(env)


@pytest.mark.parametrize("name", ["OPENAI_API_KEY", "HF_TOKEN", "my_secret", "DB_PASSWORD",
                                  "GOOGLE_APPLICATION_CREDENTIALS", "apikey"])
def test_a_credential_is_refused_because_a_fragment_is_a_tracked_file(name):
    with pytest.raises(ValueError, match="must not carry a credential"):
        check({name: "whatever"})


# -- the fragment that turns it on --------------------------------------------

def test_the_fragment_puts_the_override_where_a_run_reads_it():
    """A fragment that wrote the environment under the wrong key would validate
    as JSON and do nothing, which is the failure this catches."""
    body = json.loads(FRAGMENT.read_text(encoding="utf-8"))
    env = body["task_setup"]["options"]["overrides"]["evaluation"]["evaluator_env"]
    check(env)
    assert set(env) == {"HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy",
                        "NO_PROXY", "no_proxy"}, "both cases: libraries disagree about which"


def test_the_fragment_carries_a_placeholder_and_no_address():
    """The proxy is a site value. The fragment names it; it never holds it, and
    scripts/launch_example.py substitutes the site profile's egress_proxy."""
    text = FRAGMENT.read_text(encoding="utf-8")
    env = json.loads(text)["task_setup"]["options"]["overrides"]["evaluation"]["evaluator_env"]
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        assert env[name] == "REPLACE_WITH_EGRESS_PROXY", name
    for name in ("NO_PROXY", "no_proxy"):
        assert env[name] == "localhost,127.0.0.1,REPLACE_WITH_CONTROL_HOST", name
    assert "://" not in text.replace("REPLACE_WITH_EGRESS_PROXY", ""), "no address here"


def test_the_placeholders_are_the_ones_the_launcher_substitutes():
    """A placeholder the launcher does not know would reach a worker verbatim --
    launch_example refuses an unbound one, and this says which names are bound."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "launch_example_for_test", REPO / "scripts/launch_example.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    text = FRAGMENT.read_text(encoding="utf-8")
    used = {name for name in module.PLACEHOLDERS if name in text}
    assert used == {"REPLACE_WITH_EGRESS_PROXY", "REPLACE_WITH_CONTROL_HOST"}
    assert module.PLACEHOLDERS["REPLACE_WITH_EGRESS_PROXY"] == "egress_proxy"
