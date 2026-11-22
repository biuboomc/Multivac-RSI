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
import re
import subprocess
from pathlib import Path

import pytest

from multivac_rsi.agent_cpu import assert_image_digest_pinned, resolve_agent_runner_image
from multivac_rsi.child_runs import merge_overlay
from multivac_rsi.run_config import RunConfig
from multivac_rsi.legacy_identifiers import NEW_DISTRIBUTION, OLD_PACKAGE
from multivac_rsi.site_profile import AGENT_RUNNER_IMAGE_VALUE, bind_values, load_site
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


#: What each agent-runner build holds on PATH, from running it:
#: ``docker run --rm --entrypoint sh <build> -c 'command -v claude codex dsh
#: opencode pi'`` (``THE_RUNNER`` measured 2026-11-15 against the digest pulled
#: back from the registry, ``PREVIOUS_RUNNER`` 2026-11-05, the others
#: 2026-11-03). The image's ``sh`` is dash, whose ``command -v`` answers for the
#: first name only, so the 2026-11-15 measurement asked once per name.
#: ``THE_RUNNER`` is the one build a deployment now names.
#:
#: ``PREVIOUS_RUNNER`` was the one runner until 2026-11-15. The build changed for
#: Claude Code 2.1.306 and a wheel whose declared-api-limits bound charges
#: ``image_tokens_per_image`` (image observations, pKa acceptance); the engine
#: set is the same, so nothing that could start on it stops starting here.
#:
#: The two earlier builds stay recorded because each says something the survivor
#: cannot. ``RETIRED_RUNNER`` is the one with no ``claude``, which is what
#: epfl6-layered-20261102b turned on. ``DERIVED_RUNNER`` had claude but only as a
#: layer applied *after* the image was built -- ``Dockerfile.claude-code`` on top
#: of ``Dockerfile.tools`` on top of ``:full`` -- so no single Dockerfile in this
#: repository produced it and ``docker build --target full`` could not reproduce
#: it. ``PREVIOUS_RUNNER`` was the first build whose claude comes from the main
#: Dockerfile; the tools layer (ssh, ssh-keygen, rsync) is still derived, because
#: that one needs apt and the main build takes no network.
THE_RUNNER = "14705c4c120e808751b17cf536ffd26a4820f9dec5969ee526e295b303ac2e89"
PREVIOUS_RUNNER = "f94bbcf9a7da1fc4bd5e02a66a7b75ee943b0414632555d4555a3506c34a9592"
DERIVED_RUNNER = "5e94acc836c0456755b190b38d53084f863417d9874a96a374ef673dd3023339"
RETIRED_RUNNER = "e3b81a222dca57aa3665b09eaac5cc3a4938cc697c21ac74d8ab078c84dc1e5d"
RUNNER_BUILDS = {
    THE_RUNNER: frozenset({"claude", "codex", "dsh", "opencode", "pi"}),
    PREVIOUS_RUNNER: frozenset({"claude", "codex", "dsh", "opencode", "pi"}),
    DERIVED_RUNNER: frozenset({"claude", "codex", "dsh", "opencode", "pi"}),
    RETIRED_RUNNER: frozenset({"codex", "dsh", "opencode", "pi"}),
}
#: A task's own solver image, measured the same way. A configuration may select a
#: harness on one of these instead of on the runner, because the image carries the
#: task's solver toolchain as well as a harness -- and only some of them were built
#: with Claude Code. Pairing claude-code with one of the five that hold no
#: ``claude`` is the incident again on an image no site value can correct.
SOLVER_BUILDS = {
    "04fe9040bf36dadd62c79124128d21c078c2d2c4e006f7481ff403cf126ec465":
        frozenset({"claude", "codex", "dsh", "opencode", "pi"}),
    "1cad8bbee04ba52722fd6487fd7eb6516103ae4c4a6dd7bee65f32fe9b849f29":
        frozenset({"claude", "codex", "dsh", "opencode", "pi"}),
    "572877613a339efe1eb96581bb5ddabed213ee08bfe779c95512df9141bbf9e7":
        frozenset({"claude", "codex", "dsh", "opencode", "pi"}),
    "67594caf9cbc24ea25dc7ada3023e83962543b12c29c0ceb1e7b0b087ce61af9":
        frozenset({"claude", "codex", "dsh", "opencode", "pi"}),
    "85a8832f11766df3cf68b87b95b3f2e45ea50155d176314ade1a53d4687a24f7":
        frozenset({"claude", "codex", "dsh", "opencode", "pi"}),
    "f6f412e55f5303381fe4f9e3f1f70cf642afaca6d8dce57c7305d10fc3025723":
        frozenset({"claude", "codex", "dsh", "opencode", "pi"}),
    "198805eb11b77d7532504560302616f6d52d0a9e203e473ed0699ddd50ba5dd0":
        frozenset({"codex", "dsh", "opencode", "pi"}),
    "5c87537bbfd7269435cb17114f92d2f3351a584fb29ed1c75b6f4081415c1de6":
        frozenset({"codex", "dsh", "opencode", "pi"}),
    "b245b6953478428bd503a29185f9c2b11859ea640705a85f634079b4d7ca8b7a":
        frozenset({"codex", "dsh", "opencode", "pi"}),
    "bd8a57fda3c465af9b59c3eba185fb3179d86f6119bd92062e33769b315b7679":
        frozenset({"codex", "dsh", "opencode", "pi"}),
    "f42a10a8c8d635ac26aca20ed8d41d8b6a4ba529b7ba7e8a1489f25daf648ee8":
        frozenset({"codex", "dsh", "opencode", "pi"}),
}
#: The site value as an example writes it, before a profile binds it.
RUNNER_PLACEHOLDER = "{site:" + AGENT_RUNNER_IMAGE_VALUE + "}"
#: The Agent image ``godel_gpqa_drop`` leases, named in ``DELIBERATE_PINS`` above. It is recorded
#: here and not in ``RUNNER_BUILDS`` because no probe ever read its PATH: ``RUNNER_BUILDS`` says
#: what a build holds, and an entry there with a guessed harness set would be a claim nobody made.
RECOVERED_RUNNER = "64cc602c2b0df474d3595c369e4b5f47ea7fdbbe2ea4761ae9e3a3b7ba0e650a"
#: The repository that holds the runner today. The distribution was renamed and the image was not,
#: so this is the old name, composed from the one module allowed to spell it rather than written
#: out again here -- a second copy could drift from the registry without anything noticing.
RUNNER_REPOSITORY = OLD_PACKAGE + "-agent-runner"
#: The repository each recorded digest was pushed to. One entry per digest rather than one name for
#: all of them, because the batch that rebuilds the runner under this distribution's new name adds
#: its new digest under the new repository, and these entries stay for every configuration that
#: still names a build made before it.
RUNNER_REPOSITORIES = {
    THE_RUNNER: RUNNER_REPOSITORY,
    PREVIOUS_RUNNER: RUNNER_REPOSITORY,
    DERIVED_RUNNER: RUNNER_REPOSITORY,
    RETIRED_RUNNER: RUNNER_REPOSITORY,
    RECOVERED_RUNNER: RUNNER_REPOSITORY,
}
#: References that name no image: a page's worked example, the empty digest an example site file
#: carries for an outside deployment to replace, and a digest invented so that a test can watch
#: the runner refuse it. Pinned with the file, so an invented digest cannot spread from here.
NOT_AN_IMAGE = {
    ("docs/AGENT_RUNNER_IMAGE.md", "a398b660725806ccd42a6d3b9c7cf9d2967d1d5f8b7f02654b1b8c9026ae8677"),
    ("examples/sites/example.json", "0" * 64),
    ("tests/test_env_nail_delivery.py", "deadbeef"),
}
#: Runner references that are deliberately somebody else's -- a fixture standing for the image an
#: outside deployment builds, which lives in their registry and not ours. Enumerated with their
#: counts rather than matched away, so a reference to our runner cannot pass as a stranger.
OUTSIDE_RUNNERS = {
    ("tests/test_portable_agent_runner_image.py", "agent-runner"): 1,
    ("tests/test_script_ops.py", "agent-runner"): 2,
}
#: A reference to a runner image, in any of the shapes one is written in.
RUNNER_REFERENCE = re.compile(r"([A-Za-z0-9_.\-]*agent-runner)@sha256:([0-9a-fA-F]*)")
#: Whether a repository name is ours: it carries this distribution's name, old spelling or new.
#: Both, so that a reference the rename rewrote is read and refused instead of passed over.
OUR_RUNNER = re.compile(r"^(?:%s|%s)-agent-runner$"
                        % (re.escape(OLD_PACKAGE), re.escape(NEW_DISTRIBUTION)))
#: Records of what was true when they were written, and the page whose job is to show both names.
RUNNER_HISTORY = ("docs/evidence/", "docs/progress/", "docs/development_records/",
                  "docs/superpowers/", "artifacts/")
#: Measured when this was written. Floors, so the guard cannot pass by reading nothing.
RUNNER_REFERENCES, RUNNER_PAIRS = 68, 49


def engine_binaries(harness: str) -> frozenset:
    """The binaries, any one of which starts the engine ``harness`` selects."""
    from multivac_rsi.harness_engine import harness_engines
    engine = harness_engines().get(harness)
    assert engine is not None, f"{harness!r} is not a registered harness engine"
    return frozenset(engine.binary_candidates)


def recorded_binaries(image: str) -> frozenset | None:
    """What ``image`` is recorded to hold, or ``None`` for a build nobody measured.

    ``{site:agent_runner_image}`` is credited with the one runner build: that
    placeholder is how an example says "whatever this deployment's runner is", and
    :func:`test_the_runner_a_profile_names_is_a_build_that_was_measured` is what
    holds a profile to a build somebody ran.
    """
    if image == RUNNER_PLACEHOLDER:
        return RUNNER_BUILDS[THE_RUNNER]
    digest = image.rsplit("@sha256:", 1)[-1] if "@sha256:" in image else ""
    return SOLVER_BUILDS.get(digest) or RUNNER_BUILDS.get(digest)


def can_run(image: str, harness: str) -> bool:
    """Whether ``image`` is recorded to hold a binary that starts ``harness``."""
    candidates = engine_binaries(harness)
    if not candidates:
        return True  # an in-process SDK engine needs nothing on PATH
    recorded = recorded_binaries(image)
    return bool(recorded and candidates & recorded)


def site_profiles() -> list[Path]:
    """This deployment's own profiles: every site file but the committed template.

    Resolved rather than globbed, because the profile lives outside the checkout:
    one per machine, plus whatever leftover copies a checkout still carries.
    """
    from multivac_rsi.site_profile import find_profiles
    return list(find_profiles(ROOT)[0])


def test_one_runner_build_holds_a_binary_for_every_engine_the_platform_ships():
    """One agent-runner is only enough if it can start every engine in the registry.

    Two builds existed because the older one had no ``claude``, so selecting
    claude-code meant pinning a second digest by hand in fifteen places -- and
    getting it wrong once. Collapsing them rests on the surviving build being a
    superset, which is a fact about that image and the registry together: a sixth
    shipped engine whose binary the runner does not hold would reopen exactly the
    gap, so the two are compared here instead of assumed to have stayed in step.
    """
    from multivac_rsi.harness_engine import BUILTIN_ENGINES
    held = RUNNER_BUILDS[THE_RUNNER]
    for harness in BUILTIN_ENGINES:
        candidates = engine_binaries(harness)
        assert not candidates or candidates & held, (
            f"the agent-runner holds none of {sorted(candidates)}, so a configuration that "
            f"selects the shipped engine {harness!r} cannot start it; either the runner build "
            f"gains the binary or {harness!r} needs an image of its own")


def test_the_retired_runner_is_why_the_site_value_had_to_move():
    """The incident as data: the old default could not run claude-code.

    Kept as a check rather than a comment so the two builds cannot later be
    described as interchangeable. Everything the retired build held the surviving
    one holds too, which is what made collapsing them safe rather than a trade.
    """
    assert "claude" not in RUNNER_BUILDS[RETIRED_RUNNER]
    assert engine_binaries("claude-code") & RUNNER_BUILDS[THE_RUNNER]
    assert RUNNER_BUILDS[RETIRED_RUNNER] < RUNNER_BUILDS[THE_RUNNER], "the kept build is a superset"


def test_the_main_runner_build_vendors_claude_beside_the_other_engines():
    """The one runner's claude comes from the main Dockerfile, not a derived image.

    Collapsing onto a build that had claude only as a later layer left the gap
    half closed: one image answered every harness, but no Dockerfile here
    produced that image, so ``--target full`` still made a runner that could not
    start claude-code and the next rebuild would have reopened the incident.
    What makes the collapse reproducible is that :full vendors ``claude`` in the
    same lane as the other four, which is a fact about the file -- checked here,
    rather than left to whoever next rebuilds the image.
    """
    text = (ROOT / "docker/agent-runner/Dockerfile").read_text(encoding="utf-8")
    assert "FROM base AS full" in text, "the multi-harness target was renamed"
    full = text.split("FROM base AS full", 1)[1]
    for binary in ("claude", "codex", "opencode", "node", "pi"):
        assert f"vendor/bin/{binary}" in full, f":full no longer vendors {binary!r}"
    assert 'test -n "${CLAUDE_CODE_VERSION}"' in full, (
        "the version assertion is `grep -F \"${CLAUDE_CODE_VERSION}\"`, which an unset build "
        "arg satisfies against any output; the build must require the version be stated")
    assert "/opt/harness/bin/claude --version" in full, (
        ":full copies claude without checking which build it got")


def test_a_configuration_that_selects_claude_code_lands_on_an_image_holding_claude():
    """Inheriting the deployment's runner is safe for claude-code now, and was not.

    Selecting a harness and leaving the image to the site value is the shape that
    failed: while a profile named the retired build it resolved to an agent-runner
    with no ``claude``, every turn returned "claude-code engine is not installed",
    and fifteen hand-pinned digests were the workaround. With one runner the
    inheritance is correct on its own, for this engine and for every other.
    """
    from multivac_rsi.harness_engine import BUILTIN_ENGINES
    unbound = json.loads(AN_EXAMPLE.read_text(encoding="utf-8"))
    composed = merge_overlay(unbound, {"agent": {"harness": "claude-code"}})
    image = composed["agent"]["worker"]["image"]
    assert image == RUNNER_PLACEHOLDER, "the example must leave the image to the deployment"
    assert can_run(image, "claude-code"), (
        "a configuration that selects claude-code and inherits the deployment's runner "
        "resolves to an image that holds no claude")
    for harness in BUILTIN_ENGINES:
        assert can_run(image, harness), f"the one runner cannot start {harness!r}"


@pytest.mark.parametrize("profile", site_profiles(), ids=lambda p: p.stem)
def test_the_runner_a_profile_names_is_a_build_that_was_measured(profile: Path):
    """A deployment's own profile must name a runner whose contents are known.

    The examples say ``{site:agent_runner_image}`` and the digest lives in the
    profile, so this is the one place a profile can be held to a build somebody
    ran. A deployment that builds its own runner records what it holds in
    RUNNER_BUILDS; pointing the value at an unmeasured digest is how a
    configuration quietly gets an image that cannot start the harness it selects.
    """
    named = load_site(profile).get("values", {}).get(AGENT_RUNNER_IMAGE_VALUE)
    if named is None:
        pytest.skip("this profile names no agent-runner")
    digest = named.rsplit("@sha256:", 1)[-1]
    assert digest in RUNNER_BUILDS, (
        f"{profile.name} names an agent-runner @sha256:{digest[:12]} that no entry in "
        "RUNNER_BUILDS records; run the image and record what it holds")
    assert digest == THE_RUNNER, (
        f"{profile.name} names an earlier runner @sha256:{digest[:12]}; the one "
        f"build is @sha256:{THE_RUNNER[:12]}")


def _harness_blocks(obj, path: str = ""):
    """Every agent block that selects a harness, base_patch blocks included."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key == "agent" and isinstance(value, dict) and value.get("harness"):
                yield path + "agent", value
            yield from _harness_blocks(value, f"{path}{key}.")
    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            yield from _harness_blocks(value, f"{path}{index}.")


@pytest.mark.parametrize("path", sorted((ROOT / "examples/run_configs").glob("*.json")),
                         ids=lambda p: p.stem)
def test_a_run_configuration_selects_a_harness_only_on_an_image_that_can_run_it(path: Path):
    """The fragment rule reaches into a run configuration's base_patch too.

    ``test_no_run_configuration_pins_the_shared_runner_by_digest`` reads
    ``agent.worker.image`` and ``lease_images`` only, which is how fifteen
    hand-pinned digests sat in ``task_setup.options.evaluation.options.base_patch``
    without any test seeing them. A layer's agent block chooses a harness exactly
    as a fragment does, so it answers for its image the same way; naming none is
    allowed here and nowhere else, because a run configuration may leave the image
    to ``RSI_AGENT_RUNNER_IMAGE``.
    """
    for where, agent in _harness_blocks(json.loads(path.read_text(encoding="utf-8"))):
        image = (agent.get("worker") or {}).get("image")
        if not image:
            continue  # the documented environment fallback
        assert can_run(image, agent["harness"]), (
            f"{path.name} selects harness {agent['harness']!r} at {where} on an image recorded "
            f"to hold none of {sorted(engine_binaries(agent['harness']))}")


def runner_references():
    """Every (file, line, repository, digest) a tracked text file spells for a runner image."""
    listing = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True, text=True)
    if listing.returncode:
        pytest.skip("not a git checkout: the tracked files cannot be listed")
    for relative in sorted(filter(None, listing.stdout.split("\0"))):
        if relative.startswith(RUNNER_HISTORY) or "/development_records/" in relative:
            continue
        if relative == "docs/RELEASE_NOTES.md":
            continue
        path = ROOT / relative
        if path.is_symlink() or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for number, line in enumerate(text.split("\n"), 1):
            for repository, digest in RUNNER_REFERENCE.findall(line):
                yield relative, number, repository, digest.lower()


def test_every_runner_reference_names_the_repository_that_holds_its_digest():
    """A digest is half a reference; the repository name in front of it is the other half.

    ``recorded_binaries`` looks a digest up on its own, which is the right question for
    "what does this image hold" and blind to "is there such an image at all". So renaming
    the repository beside a digest leaves every harness check passing while the reference
    names nothing, and the first thing a reader would see is a lease failing to pull. The
    one-cut rename rewrote sixty-eight of these before this test existed.

    The pair is checked here, and the universe enumerated with it: a guard that matched
    only the spellings it expects would pass over the one spelling it exists to catch.
    """
    assert set(RUNNER_REPOSITORIES) >= set(RUNNER_BUILDS), (
        "a recorded build whose repository nobody wrote down: %s"
        % sorted(set(RUNNER_BUILDS) - set(RUNNER_REPOSITORIES)))
    known = set(RUNNER_REPOSITORIES.values())
    wrong, strangers, ours, pairs = [], {}, 0, 0
    for relative, number, repository, digest in runner_references():
        if not OUR_RUNNER.match(repository):
            strangers[(relative, repository)] = strangers.get((relative, repository), 0) + 1
            continue
        ours += 1
        if (relative, digest) in NOT_AN_IMAGE:
            continue
        if not digest:
            if repository not in known:
                wrong.append("%s:%d names the repository %r, which holds no recorded build"
                             % (relative, number, repository))
            continue
        pairs += 1
        holding = {d: where for d, where in RUNNER_REPOSITORIES.items() if d.startswith(digest)}
        if len(holding) != 1:
            wrong.append("%s:%d pins @sha256:%s, which %s recorded build" % (
                relative, number, digest[:12],
                "matches more than one" if holding else "is not a"))
        elif next(iter(holding.values())) != repository:
            wrong.append(
                "%s:%d names %s@sha256:%s, but that build was pushed to %s. A digest resolves only "
                "inside its own repository, so this names no image: rebuild it under the new name, "
                "measure the new digest and record it -- renaming the string renames nothing."
                % (relative, number, repository, digest[:12], next(iter(holding.values()))))
    assert not wrong, "\n".join(wrong[:20])
    assert strangers == OUTSIDE_RUNNERS, (
        "a runner reference this test has not heard of: %s. If it is ours, spell the repository the "
        "way RUNNER_REPOSITORIES does; if it belongs to an outside deployment, record it there."
        % sorted(set(strangers) ^ set(OUTSIDE_RUNNERS)))
    assert ours >= RUNNER_REFERENCES and pairs >= RUNNER_PAIRS, (
        "references read: %d of %d, %d of %d of them carrying a digest to pair. Lower these on "
        "purpose if a reference really went away." % (ours, RUNNER_REFERENCES, pairs, RUNNER_PAIRS))
