"""The agent-runner reference is a site value, not a digest in every example.

An outside deployment builds its own agent-runner. Before this, every example
configuration wrote ``{site:registry}/rsiplat-agent-runner@sha256:<this
cluster's digest>``: the registry came from the site profile but the digest did
not, so the reference named an image only this cluster holds, and
``RSI_AGENT_RUNNER_IMAGE`` could not help because a configuration that names an
image always wins. Pointing the platform elsewhere meant editing every example.

Now the examples write ``{site:agent_runner_image}`` and the digest lives in the
site profile beside the registry it belongs with; a configuration may also leave
the image out and let ``RSI_AGENT_RUNNER_IMAGE`` supply it. Digest pinning is
still compulsory in both places.
"""
import json
from pathlib import Path

import pytest

from rsiplat.agent_cpu import assert_image_digest_pinned, resolve_agent_runner_image
from rsiplat.run_config import RunConfig
from rsiplat.site_profile import AGENT_RUNNER_IMAGE_VALUE, bind_values, load_site
from site_examples import SITE, example
from test_run_config import setup_config, worker_settings

ROOT = Path(__file__).resolve().parents[1]
#: The shared runner, as an example wrote it before this change.
RUNNER_BY_DIGEST = "rsiplat-agent-runner@sha256:"
OUTSIDE_IMAGE = "registry.outside.test/mine/agent-runner@sha256:" + "b" * 64
AN_EXAMPLE = ROOT / "examples/run_configs/rsibench_gpqa_configured.json"
#: Fields that pin a build of the runner other than the deployment's default, on
#: purpose, and are therefore not the site value's business. godel_gpqa_drop runs
#: its worker and inference leases on the recovered Agent image sha256:64cc602c,
#: recorded in examples/task_packages/ai4ai_dpo_preference_alignment/
#: development_records/AGENT_IMAGE.md; naming the site value there would change
#: which image that task leases. A field not listed here must use the site value,
#: so a new configuration cannot quietly grow a digest of its own.
DELIBERATE_PINS = {
    "godel_gpqa_drop_configured.json": {"task_setup.options.overrides.lease_images.worker",
                                        "task_setup.options.overrides.lease_images.infer"},
}


def template() -> dict:
    """A fresh copy of the committed template site profile."""
    return json.loads(json.dumps(SITE))


def compute_worker(tmp_path, **worker) -> Path:
    """A run configuration whose Agent runs on a Compute worker."""
    path, raw = setup_config(tmp_path)
    settings = worker_settings()
    settings.pop("image")
    settings.update(worker)
    raw["agent"].update(transport="compute_worker", worker=settings)
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def test_a_configuration_naming_no_image_says_what_to_set_and_where(tmp_path, monkeypatch):
    """No image and no environment is a deployment nobody has configured yet.

    The refusal has to carry both places it can be set, because the platform
    cannot guess which the operator meant, and it must not reach for this
    cluster's registry.
    """
    monkeypatch.delenv("RSI_AGENT_RUNNER_IMAGE", raising=False)
    with pytest.raises(ValueError) as refused:
        RunConfig.load(compute_worker(tmp_path))
    message = str(refused.value)
    assert "image is required" in message
    for named in (AGENT_RUNNER_IMAGE_VALUE, "examples/sites/example.json",
                  "RSI_AGENT_RUNNER_IMAGE", "@sha256:", "agent.worker.image"):
        assert named in message, f"the refusal never says {named!r}: {message}"
    assert not (tmp_path / "run").exists()


def test_operator_environment_supplies_an_image_the_configuration_leaves_out(tmp_path, monkeypatch):
    """One deployment-wide setting serves a configuration that names no image.

    The resolved reference is written back, so the run records the image it
    leased rather than the fact that it asked the environment.
    """
    monkeypatch.setenv("RSI_AGENT_RUNNER_IMAGE", OUTSIDE_IMAGE)
    config = RunConfig.load(compute_worker(tmp_path))
    assert config.worker["image"] == OUTSIDE_IMAGE
    assert config.to_dict()["agent"]["worker"]["image"] == OUTSIDE_IMAGE


def test_an_image_from_the_environment_is_pinned_like_any_other(tmp_path, monkeypatch):
    monkeypatch.setenv("RSI_AGENT_RUNNER_IMAGE", "registry.outside.test/mine/agent-runner:latest")
    with pytest.raises(ValueError, match="@sha256"):
        RunConfig.load(compute_worker(tmp_path))


def test_an_explicit_image_keeps_precedence_over_the_environment(tmp_path, monkeypatch):
    """A bound ``{site:agent_runner_image}`` is the deployment's own choice.

    A stale variable in an operator's shell must not replace the digest a run
    records, so the environment stays the fallback it is documented to be.
    """
    monkeypatch.setenv("RSI_AGENT_RUNNER_IMAGE", OUTSIDE_IMAGE)
    chosen = "registry.chosen.test/agent@sha256:" + "c" * 64
    assert resolve_agent_runner_image(chosen) == chosen
    assert RunConfig.load(compute_worker(tmp_path, image=chosen)).worker["image"] == chosen


def test_the_site_value_fills_the_placeholder_the_examples_write():
    """``{site:agent_runner_image}`` resolves to whatever the profile holds."""
    profile = template()
    assert AGENT_RUNNER_IMAGE_VALUE in profile["values"], "the template must document the field"
    pinned = profile["values"][AGENT_RUNNER_IMAGE_VALUE]
    assert example(AN_EXAMPLE)["agent"]["worker"]["image"] == assert_image_digest_pinned(pinned)
    mine = {**profile, "values": {**profile["values"], AGENT_RUNNER_IMAGE_VALUE: OUTSIDE_IMAGE}}
    bound = json.loads(bind_values(AN_EXAMPLE.read_text(encoding="utf-8"), mine))
    assert bound["agent"]["worker"]["image"] == OUTSIDE_IMAGE


def test_a_profile_that_leaves_the_name_out_says_which_value_is_missing():
    profile = template()
    profile["values"].pop(AGENT_RUNNER_IMAGE_VALUE)
    with pytest.raises(ValueError, match=f"values.{AGENT_RUNNER_IMAGE_VALUE}"):
        bind_values(AN_EXAMPLE.read_text(encoding="utf-8"), profile)


def test_a_site_profile_must_pin_its_agent_runner_by_digest(tmp_path):
    profile, path = template(), tmp_path / "site.json"
    profile["values"][AGENT_RUNNER_IMAGE_VALUE] = "registry.outside.test/mine/agent-runner:latest"
    path.write_text(json.dumps(profile), encoding="utf-8")
    with pytest.raises(ValueError, match=f"values.{AGENT_RUNNER_IMAGE_VALUE} must be digest-pinned"):
        load_site(path)
    profile["values"][AGENT_RUNNER_IMAGE_VALUE] = OUTSIDE_IMAGE
    path.write_text(json.dumps(profile), encoding="utf-8")
    assert load_site(path)["values"][AGENT_RUNNER_IMAGE_VALUE] == OUTSIDE_IMAGE


def test_an_unbound_placeholder_is_refused_by_name():
    """A configuration that never met a site profile fails at load, not at lease.

    The backend reads the braces as a registry host and the controller only sees
    a lease reach FAILED, so the cause has to be named here.
    """
    with pytest.raises(ValueError, match=r"unbound site placeholder \{site:agent_runner_image\}"):
        assert_image_digest_pinned("{site:agent_runner_image}")


def _worker_images(raw):
    """Every field of a run configuration that names the Agent's own worker image."""
    worker = (raw.get("agent") or {}).get("worker") or {}
    if isinstance(worker.get("image"), str):
        yield "agent.worker.image", worker["image"]
    overrides = ((raw.get("task_setup") or {}).get("options") or {}).get("overrides") or {}
    for role, image in (overrides.get("lease_images") or {}).items():
        if isinstance(image, str):
            yield f"task_setup.options.overrides.lease_images.{role}", image


@pytest.mark.parametrize("path", sorted((ROOT / "examples/run_configs").glob("*.json")),
                         ids=lambda p: p.stem)
def test_no_run_configuration_pins_the_shared_runner_by_digest(path):
    """A run configuration names the runner through the site value, never by digest.

    A harness fragment still pins its own image -- choosing an engine chooses an
    image that has it -- but a run configuration's default runner belongs to the
    deployment, and a deployment says which one in one place.
    """
    allowed = DELIBERATE_PINS.get(path.name, frozenset())
    for where, image in _worker_images(json.loads(path.read_text(encoding="utf-8"))):
        if where in allowed:
            continue
        assert RUNNER_BY_DIGEST not in image, (
            f"{path.name} pins the shared agent-runner at {where}; write "
            f"{{site:{AGENT_RUNNER_IMAGE_VALUE}}} so one site value serves every example")
