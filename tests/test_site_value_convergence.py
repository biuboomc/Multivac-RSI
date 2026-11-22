"""A site fact has one name.

The OpenClaw/WildClawBench and OSWorld packages arrived carrying their own site
values for facts this platform already had a way to say: the control host, a
source root, the container engine.  These tests hold the convergence -- the
retired names stay retired, and the profile's own fields bind directly.
"""
import json
import re
import subprocess
from pathlib import Path

import pytest

from multivac_rsi.site_profile import PROFILE_VALUE_FIELDS, bind_values, load_site

ROOT = Path(__file__).resolve().parents[1]

# Each of these said a thing the platform could already say.
RETIRED = {
    "container_proxy_host": "the profile's own control_host",
    "osworld_root": "{site:rsi_root}/source/sources/osworld",
    "wildclawbench_root": "{site:rsi_root}/source/sources/wildclawbench",
    "container_engine": 'the adapters\' own "docker" default',
    "cua_egress_proxy": "the profile's own egress_proxy",
}

SELF_HARNESS_CONFIGS = sorted(
    list((ROOT / "examples/run_configs").glob("self_*osworld*.json"))
    + list((ROOT / "examples/run_configs").glob("self_*wildclaw*.json"))
)


def tracked_site_names() -> set[str]:
    out = subprocess.run(
        ["git", "grep", "-oh", "{site:[a-z0-9_]*}", "--", "examples", "src", "docs"],
        cwd=ROOT, capture_output=True, text=True, check=False).stdout
    return set(re.findall(r"\{site:([a-z0-9_]+)\}", out))


@pytest.mark.parametrize("name", sorted(RETIRED))
def test_a_retired_site_value_stays_retired(name):
    """Nothing tracked asks for a name the platform can already answer."""
    assert name not in tracked_site_names(), (
        f"{{site:{name}}} is back; say it with {RETIRED[name]} instead")


def test_the_example_profile_does_not_define_the_retired_names():
    values = json.loads((ROOT / "examples/sites/example.json").read_text(encoding="utf-8"))["values"]
    assert not (set(values) & set(RETIRED))


def test_a_placeholder_reads_the_profiles_own_required_field():
    site = {"control_host": "10.0.0.10", "values": {"rsi_root": "/srv/rsi"}}
    bound = bind_values('{"host": "{site:control_host}", "root": "{site:rsi_root}"}', site)
    assert json.loads(bound) == {"host": "10.0.0.10", "root": "/srv/rsi"}


def test_an_unknown_name_is_still_an_error():
    with pytest.raises(ValueError, match="values.nowhere"):
        bind_values('{"x": "{site:nowhere}"}', {"control_host": "h", "values": {}})


def test_a_profile_may_not_keep_one_fact_under_two_names(tmp_path):
    """values.control_host would be a second place to edit, so loading refuses it."""
    profile = json.loads((ROOT / "examples/sites/example.json").read_text(encoding="utf-8"))
    profile["values"]["control_host"] = "10.0.0.99"
    path = tmp_path / "site.json"
    path.write_text(json.dumps(profile), encoding="utf-8")
    with pytest.raises(ValueError, match="may not redefine"):
        load_site(path)


def test_the_example_profile_still_loads():
    load_site(ROOT / "examples/sites/example.json")


@pytest.mark.parametrize("path", SELF_HARNESS_CONFIGS, ids=lambda p: p.name)
def test_a_self_harness_config_binds_against_the_example_profile(path):
    site = json.loads((ROOT / "examples/sites/example.json").read_text(encoding="utf-8"))
    json.loads(bind_values(path.read_text(encoding="utf-8"), site))


@pytest.mark.parametrize("path", SELF_HARNESS_CONFIGS, ids=lambda p: p.name)
def test_a_self_harness_config_needs_only_deployment_facts_of_its_own(path):
    """Everything it asks of a site is a shared fact, bar the three it cannot share.

    OSWorld's provider, VM disk and two images and the OpenClaw image are facts
    no other package has; every other placeholder is one the platform already keeps.
    """
    its_own = {"osworld_provider", "osworld_vm_path", "osworld_docker_image", "osworld_env_image",
               "wildclawbench_openclaw_image"}
    shared = set(json.loads((ROOT / "examples/sites/example.json").read_text(encoding="utf-8"))["values"])
    shared = (shared - its_own) | set(PROFILE_VALUE_FIELDS)
    asked = set(re.findall(r"\{site:([a-z0-9_]+)\}", path.read_text(encoding="utf-8")))
    assert asked - its_own <= shared


def test_the_egress_proxy_binds_from_the_profiles_own_field():
    """One proxy fact: {site:egress_proxy} reads the validated top-level field."""
    site = {"control_host": "10.0.0.10", "egress_proxy": "http://10.0.0.10:17890", "values": {}}
    assert bind_values('{"proxy": "{site:egress_proxy}"}', site) == '{"proxy": "http://10.0.0.10:17890"}'
    with pytest.raises(ValueError, match="values.egress_proxy"):
        bind_values('{"proxy": "{site:egress_proxy}"}', {"control_host": "h", "values": {}})


def test_values_egress_proxy_would_be_a_second_copy_and_is_refused(tmp_path):
    profile = json.loads((ROOT / "examples/sites/example.json").read_text(encoding="utf-8"))
    profile["values"]["egress_proxy"] = profile["egress_proxy"]
    path = tmp_path / "site.json"
    path.write_text(json.dumps(profile), encoding="utf-8")
    with pytest.raises(ValueError, match="egress_proxy"):
        load_site(path)


def test_the_cua_egress_fragment_binds_to_the_example_profiles_proxy():
    site = load_site(ROOT / "examples/sites/example.json")
    fragment = (ROOT / "examples/config_fragments/cua_egress_proxy.json").read_text(encoding="utf-8")
    bound = json.loads(bind_values(fragment, site))
    assert bound["task_setup"]["options"]["evaluation"]["options"]["egress"]["proxy"] == site["egress_proxy"]
