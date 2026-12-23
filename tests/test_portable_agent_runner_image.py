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
#: ``FIRST_RENAMED_RUNNER`` was built on 2026-11-22 from trunk ``c5030408`` -- the first build whose
#: wheel, commands and import are the renamed distribution -- and measured in the image as
#: *pulled back* from the registry, not in the one left on the build host: five engines
#: (claude 2.1.306, codex-cli 0.154.0, opencode 1.18.31, pi 0.85.1, and dsh, whose
#: ``--version`` refuses without ``DSH_HOME`` and so proves only that it runs), the agent
#: command gate passing, every old command absent, and 297 of 297 ``.py`` files identical to
#: the wheel in the tree. Its inputs are recorded by content rather than by a commit, because
#: ``vendor/`` is untracked and a commit says nothing about it: Dockerfile 86add95d7296b3e7,
#: bwrap.codex-digest ca5934ceb9792cd0, entrypoint.sh 695600ac072af5c1, wheel 19048a234c1f08e6,
#: and the vendored binaries claude 520bc6c1f40af466bd03, codex 3188814c35471432d412,
#: node 8a22a371fd85aecf5411, opencode f9dab32248695e9ebd56, pi 2d640333392c9e8d9290,
#: bwrap 01fb705f067bd5365b63.
#:
#: ``THE_RUNNER`` was built on 2026-11-23 from trunk ``4a1beb91``, the acceptance-fix trunk,
#: because fix-g changed runner-side code again (``runner/cli_glue.py``, ``runner/own_loop.py``)
#: and the tracked wheel was rebuilt with it. Built offline with no proxy argument in 275
#: seconds under a 2 GiB cap whose sampled peak was 47 MiB. Pulled back *by digest* and
#: measured on that copy: 5 engines (claude, codex, dsh, opencode, pi), the agent command
#: gate passing, every old command absent, and 299 of 299 ``.py`` files identical to the wheel
#: this commit tracks, compared file by file rather than through RECORD, which pip rewrites on
#: install.
#:
#: ``PRE_ACCEPTANCE_RUNNER`` was built the same day from ``59d4c1f1`` and pushed; its
#: registration sat on a branch that was deliberately not merged, because fix-g was already
#: going to change the runner again. tasr26's package fetch ran on it, and the two runners'
#: installed OS packages were measured byte-identical (87 packages, ``dpkg -l``), which is why
#: packages fetched on one are the set the other resolves to.
#:
#: ``PRE_AUDIT_FIX_RUNNER`` preceded both, built from trunk ``df7153c5`` because the worker
#: side of the runner changed there (``runner/live_stream.py``, ``runner/dsh_live_events.py``,
#: ``runner/engines.py``, and the wheel rebuilt in the same commit). Built the same way --
#: ``--no-cache``, ``--target full``, no network and no proxy argument -- in 208 seconds, and
#: measured in a copy pulled back from the registry *by digest*: five engines (claude, codex,
#: dsh, opencode, pi), the agent command gate passing, every old command absent, the old
#: distribution name no longer importable, and 297 of 297 ``.py`` files identical to the
#: wheel in the tree, compared file by file rather than through RECORD, which pip rewrites
#: on install. Which copy that was is the whole of it, and the first pass got it wrong: it
#: pulled by *tag* and compared the wheel against the image left on the build host, then
#: wrote both down as one measurement of the pulled copy. A by-tag pull attaches evidence to
#: a name that can be moved, not to the digest, and a local image is not a round trip; the
#: line above is the re-measurement against the digest itself, which is why it stands.
#: Its inputs by content:
#: Dockerfile 86add95d7296b3e7, bwrap.codex-digest ca5934ceb9792cd0, entrypoint.sh
#: 695600ac072af5c1, wheel 0b98a3de8dfa95d8, and the same vendored binaries as above, which
#: is why only the wheel hash moved. The push echoed a digest, the pull echoed the same one,
#: ``RepoDigests`` held the same one, and the image that came back had the id that was built.
#:
#: ``PRE_RENAME_RUNNER`` is the build ``FIRST_RENAMED_RUNNER`` replaced. It was the one a site
#: value could still name during a rebuild: see ``SUPERSEDED_RUNNERS``, which that window is
#: now closed in.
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
#: Dockerfile; the tools layer (ssh, ssh-keygen, rsync) is applied on top of it by
#: ``Dockerfile.tools``, which needs packages the main build cannot fetch because it takes no
#: network -- so that recipe now also installs them from a directory, and the layer can be
#: applied where apt cannot run at all.
#:
#: ``THE_RUNNER`` was built on 2026-11-23 from trunk ``bd98d840`` by applying that layer to
#: ``PRE_TOOLS_RUNNER``, offline, in 21 seconds under a 2 GiB cap whose sampled peak was
#: 7 MiB. Measured in a copy pulled back *by digest*, with every local name for the content
#: removed first so the pull was a round trip: five engines, the agent command present, every
#: old command absent, the old distribution not importable, and ``ssh``, ``ssh-keygen`` and
#: ``rsync`` all on PATH. Its difference from the build below it is exactly the twelve
#: archives that were installed -- nothing lost, no version moved, and an identical
#: ``pip list`` -- which is the check that a layer added what it says and nothing else.
#:
#: Why it had to exist. The four builds from the rename onwards carry no ssh, no ssh-keygen
#: and no rsync: measured, one by one, on ``PRE_TOOLS_RUNNER``, ``PRE_ACCEPTANCE_RUNNER``,
#: ``PRE_AUDIT_FIX_RUNNER`` and ``FIRST_RENAMED_RUNNER`` -- 87 installed packages each and
#: none of the three tools. The layer was simply not applied after the rename. That is not
#: cosmetic: ``multivac-rsi ssh`` and ``multivac-rsi layer ssh`` exec ssh directly, and a
#: two-layer run tells its upper Agent in writing that it may reach a lease that way. An
#: Agent that takes the protocol at its word got "No such file or directory", and nothing
#: before that point said the tool was missing -- which is exactly how the layer came to be
#: dropped without anybody noticing. ``RUNNER_TOOLS`` below is the test that replaces
#: noticing.
THE_RUNNER = "8ef0683566a6a47aba1a41cc3f84844da00369d490bce7f83af4a1738b0762e6"
#: The build ``THE_RUNNER`` is that layer applied to. It was pushed, a site value named it,
#: and seven task images were built on it -- the six CPU solver images and the first rebuild
#: of tasr26 -- so all of those inherited the gap. It is recorded rather than dropped because
#: a pushed build left out of ``RUNNER_BUILDS`` stops being refused as something a value may
#: name, and this is the one build nothing should go back to.
PRE_TOOLS_RUNNER = "14dcbbea846a6ccb29b88ecad3a1931e29ba91710a68298040be7ea29dc5ec57"
#: The build before this one, from trunk ``59d4c1f1``. It was pushed and tasr26's package
#: fetch ran on it, so it is recorded even though no site value ever named it: a pushed build
#: left out of ``RUNNER_BUILDS`` is not refused as something a value may name.
PRE_ACCEPTANCE_RUNNER = "6e8b2374c3f5dbe36484ce628d45c6fb3047d4d34b537b67ea48ef0744deda90"
#: And the build before that, from ``df7153c5``, which a site value did name.
PRE_AUDIT_FIX_RUNNER = "7c6423d2f3b99fb7146fa09e0783a267cad4c12bd2a4e87bf9bdfeb2820a6747"
FIRST_RENAMED_RUNNER = "63dddabefe550fb69906c30984a2fd7d41d2b99d8eae80d80de6ca7098d41d9e"
PRE_RENAME_RUNNER = "14705c4c120e808751b17cf536ffd26a4820f9dec5969ee526e295b303ac2e89"
PREVIOUS_RUNNER = "f94bbcf9a7da1fc4bd5e02a66a7b75ee943b0414632555d4555a3506c34a9592"
DERIVED_RUNNER = "5e94acc836c0456755b190b38d53084f863417d9874a96a374ef673dd3023339"
RETIRED_RUNNER = "e3b81a222dca57aa3665b09eaac5cc3a4938cc697c21ac74d8ab078c84dc1e5d"
RUNNER_BUILDS = {
    THE_RUNNER: frozenset({"claude", "codex", "dsh", "opencode", "pi"}),
    PRE_TOOLS_RUNNER: frozenset({"claude", "codex", "dsh", "opencode", "pi"}),
    PRE_ACCEPTANCE_RUNNER: frozenset({"claude", "codex", "dsh", "opencode", "pi"}),
    PRE_AUDIT_FIX_RUNNER: frozenset({"claude", "codex", "dsh", "opencode", "pi"}),
    FIRST_RENAMED_RUNNER: frozenset({"claude", "codex", "dsh", "opencode", "pi"}),
    PRE_RENAME_RUNNER: frozenset({"claude", "codex", "dsh", "opencode", "pi"}),
    PREVIOUS_RUNNER: frozenset({"claude", "codex", "dsh", "opencode", "pi"}),
    DERIVED_RUNNER: frozenset({"claude", "codex", "dsh", "opencode", "pi"}),
    RETIRED_RUNNER: frozenset({"codex", "dsh", "opencode", "pi"}),
}
#: The three clients ``multivac-rsi ssh`` and ``multivac-rsi layer ssh`` exec. Named here so
#: that a build's tools are a recorded property like its engines, rather than something an
#: Agent discovers by failing.
TOOLS = frozenset({"ssh", "ssh-keygen", "rsync"})
#: Which recorded build holds them. Measured by running each image with no network, one build
#: at a time, on 2026-11-23. ``None`` means nobody has measured that build: four of these are
#: not on any host this was run from, and pulling them to fill a row no rule is strict about
#: would cost about eleven gigabytes. An unmeasured row is written as unmeasured for the same
#: reason ``RECOVERED_RUNNER`` is kept out of ``RUNNER_BUILDS``: a guessed entry is a claim
#: nobody made.
RUNNER_TOOLS = {
    THE_RUNNER: TOOLS,
    PRE_TOOLS_RUNNER: frozenset(),
    PRE_ACCEPTANCE_RUNNER: frozenset(),
    PRE_AUDIT_FIX_RUNNER: frozenset(),
    FIRST_RENAMED_RUNNER: frozenset(),
    PRE_RENAME_RUNNER: None,
    PREVIOUS_RUNNER: None,
    DERIVED_RUNNER: None,
    RETIRED_RUNNER: None,
}
#: A task's own solver image, measured the same way. A configuration may select a
#: harness on one of these instead of on the runner, because the image carries the
#: task's solver toolchain as well as a harness -- and only some of them were built
#: with Claude Code. Pairing claude-code with one of the five that hold no
#: ``claude`` is the incident again on an image no site value can correct.
SOLVER_BUILDS = {
    # Rebuilt on 2026-11-23 on the runner that carries the tools layer again, because the
    # images they replace were built on a runner that had lost it. Each was compared with the
    # image it replaces, package by package: identical installed-package counts, nothing lost,
    # and the one allowed substitution of the platform package's name. Engine sets measured by
    # running each image. tasr26 first, then the two AISLE task images.
    "ab032a8a22f0f34fad923ecd69123ec04f2324bb86e1e7ea4d89d3177bc9fd68":
        frozenset({"claude", "codex", "dsh", "opencode", "pi"}),
    "d44c82f19f7c7847cec4646f25cf349085262bf3ec70448dcb937e1ee32eda95":
        frozenset({"claude", "codex", "dsh", "opencode", "pi"}),
    "59295903c1b0e5c254371b6700b635d418dd77aab90ef4301a568971952c5560":
        frozenset({"claude", "codex", "dsh", "opencode", "pi"}),
    # The six solver images rebuilt on 2026-11-23 from ``THE_RUNNER``, so that each carries
    # the ``multivac-rsi`` command the Agent types as well as its own solver toolchain. The
    # six they replace are in ``SOLVER_REPLACEMENTS`` below, with the reference counts that
    # moved. Engine sets measured by running each image, one ``command -v`` per name because
    # the image's sh is dash and answers for the first name only.
    "0a0cf8550b3a17f866a61fb465826ca58697f91849132c3b7e24256eb78112ed":
        frozenset({"claude", "codex", "dsh", "opencode", "pi"}),
    "a14c34e57c7dea02fe4a7ea142dc4f5b8649d3030cc42d634b91f0264698a1fe":
        frozenset({"claude", "codex", "dsh", "opencode", "pi"}),
    "04b7a6e0c7bfa08f3572f72fd01311b8214a230463a8151fc22b0f0fe5b6ce78":
        frozenset({"claude", "codex", "dsh", "opencode", "pi"}),
    "f11dfdca504c9b753a10c22f7ceffab1e4ffec2175a3b25cfc93d5b9f356cb6b":
        frozenset({"claude", "codex", "dsh", "opencode", "pi"}),
    "25e800abdfbf5ca0d902a97f8019804461a615c45aba5c2dd008778604300dd9":
        frozenset({"claude", "codex", "dsh", "opencode", "pi"}),
    "a9f835a40d8af0e217c9a04570410933a6578fcca874269e6ba9823736b18071":
        frozenset({"claude", "codex", "dsh", "opencode", "pi"}),
    # The AISLE task images, recorded because an unrecorded digest makes ``can_run`` answer
    # False whatever the image holds. The conditional is the whole claim: no configuration here
    # selects a harness on one of them. All nine aisle configurations put the runner placeholder
    # at ``agent.worker.image``, which is the key ``can_run`` is asked about, while these digests
    # sit at the evaluation and lease-image keys, which it does not read. Measured on the trunk
    # that predates this registration, where neither of the first two digests appears at all:
    # the test passed. Recording them is precautionary, which is what both recipes' own comments
    # ask for -- record the digest if the image is ever also used for ``agent.worker.image``.
    # The first two are superseded as of 2026-11-23 and are listed below as well.
    "59ee3aace4eec469188ad4546c115c77ac103d69152f90de82fda7d56e818a0e":
        frozenset({"claude", "codex", "dsh", "opencode", "pi"}),
    "db0f60f7bc15ac485ee97ec1a9c37176c0ac5d8061ecbdf0427d63a09f44efda":
        frozenset({"claude", "codex", "dsh", "opencode", "pi"}),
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
#: Each rebuilt solver image, the image it replaced, and how many references under
#: ``examples/`` moved from the old digest to the new one.
#:
#: Pinned from both sides on purpose. A test that only asserted no old digest survives would
#: pass on a rewrite that deleted references instead of moving them; one that only asserted
#: the new digests appear would pass while an old digest still sat in a file nobody rewrote.
#: The count is what makes it an invariant rather than a spot check: these references belong
#: to runs, and a run that mixed one old image in with five new ones is the failure this is
#: here to prevent.
SOLVER_REPLACEMENTS = {
    "epfl6": ("5c87537bbfd7269435cb17114f92d2f3351a584fb29ed1c75b6f4081415c1de6",
              "0a0cf8550b3a17f866a61fb465826ca58697f91849132c3b7e24256eb78112ed", 34),
    "fsrec": ("572877613a339efe1eb96581bb5ddabed213ee08bfe779c95512df9141bbf9e7",
              "a14c34e57c7dea02fe4a7ea142dc4f5b8649d3030cc42d634b91f0264698a1fe", 36),
    "iea37": ("f42a10a8c8d635ac26aca20ed8d41d8b6a4ba529b7ba7e8a1489f25daf648ee8",
              "04b7a6e0c7bfa08f3572f72fd01311b8214a230463a8151fc22b0f0fe5b6ce78", 3),
    "mip17": ("198805eb11b77d7532504560302616f6d52d0a9e203e473ed0699ddd50ba5dd0",
              "f11dfdca504c9b753a10c22f7ceffab1e4ffec2175a3b25cfc93d5b9f356cb6b", 3),
    "rte20": ("b245b6953478428bd503a29185f9c2b11859ea640705a85f634079b4d7ca8b7a",
              "25e800abdfbf5ca0d902a97f8019804461a615c45aba5c2dd008778604300dd9", 3),
    # 31, not 25, since 2026-11-26: the official-scoring line reuses this same
    # solver image rather than building one of its own, and names it three times
    # each in roadef2026_segment_routing_official_configured.json and
    # smoke_tasr26_official.json (the Agent worker, the evaluator, and the worker
    # lease override). Before that, 25 since 2026-11-25, when the worst-instance
    # line did the same: three times in
    # roadef2026_segment_routing_worst_configured.json and once each in
    # accept_19_tasr26_layer3_deepseek_dsh.json and its smoke. Measured with
    # ``git grep -o <digest> -- examples | wc -l``, which is what this number means.
    "tasr26": ("a9f835a40d8af0e217c9a04570410933a6578fcca874269e6ba9823736b18071",
               "ab032a8a22f0f34fad923ecd69123ec04f2324bb86e1e7ea4d89d3177bc9fd68", 31),
}
#: Every solver digest that has ever been superseded, including the ones replaced twice. The
#: table above holds one predecessor per task, which is what the counts are measured against;
#: this holds all of them, because a digest that stopped being current does not stop being
#: wrong to name. tasr26 has two: the image built before the rebuilds, and the rebuild that
#: was made on the runner without the tools layer. The two AISLE images are here for the same
#: reason and were nearly missed, because they are not in ``SOLVER_REPLACEMENTS`` -- that table
#: is keyed by the tasks whose digests appear in example configurations, and these two are
#: reached through a site value instead. Neither is named under ``examples/``; they are recorded
#: so that a reference added later cannot name a retired image and pass.
SUPERSEDED_SOLVERS_EVER = frozenset({
    "5c87537bbfd7269435cb17114f92d2f3351a584fb29ed1c75b6f4081415c1de6",  # epfl6
    "572877613a339efe1eb96581bb5ddabed213ee08bfe779c95512df9141bbf9e7",  # fsrec
    "f42a10a8c8d635ac26aca20ed8d41d8b6a4ba529b7ba7e8a1489f25daf648ee8",  # iea37
    "198805eb11b77d7532504560302616f6d52d0a9e203e473ed0699ddd50ba5dd0",  # mip17
    "b245b6953478428bd503a29185f9c2b11859ea640705a85f634079b4d7ca8b7a",  # rte20
    "bd8a57fda3c465af9b59c3eba185fb3179d86f6119bd92062e33769b315b7679",  # tasr26, first
    "a9f835a40d8af0e217c9a04570410933a6578fcca874269e6ba9823736b18071",  # tasr26, second
    "59ee3aace4eec469188ad4546c115c77ac103d69152f90de82fda7d56e818a0e",  # pKa
    "db0f60f7bc15ac485ee97ec1a9c37176c0ac5d8061ecbdf0427d63a09f44efda",  # safety
})
#: What this does NOT cover yet, written down because an unrecorded gap is the thing that let
#: the tools layer go missing in the first place. Five of the six CPU solver images --
#: epfl6, fsrec, iea37, mip17 and rte20 -- are still the builds made on the runner without
#: ssh, ssh-keygen or rsync. They are not in the acceptance set, so they were deliberately
#: left for after it; their digests are the current ones in ``SOLVER_REPLACEMENTS`` above.
#: An Agent leasing one of them cannot exec ssh, exactly as on the runner they came from.
STILL_BUILT_WITHOUT_THE_TOOLS = frozenset({
    "0a0cf8550b3a17f866a61fb465826ca58697f91849132c3b7e24256eb78112ed",  # epfl6
    "a14c34e57c7dea02fe4a7ea142dc4f5b8649d3030cc42d634b91f0264698a1fe",  # fsrec
    "04b7a6e0c7bfa08f3572f72fd01311b8214a230463a8151fc22b0f0fe5b6ce78",  # iea37
    "f11dfdca504c9b753a10c22f7ceffab1e4ffec2175a3b25cfc93d5b9f356cb6b",  # mip17
    "25e800abdfbf5ca0d902a97f8019804461a615c45aba5c2dd008778604300dd9",  # rte20
})
#: The images rebuilt on ``THE_RUNNER``, so that "holds the tools" and "does not" is a partition
#: of what this deployment built rather than two lists that can drift apart.
REBUILT_ON_THE_RUNNER = frozenset({
    "ab032a8a22f0f34fad923ecd69123ec04f2324bb86e1e7ea4d89d3177bc9fd68",  # tasr26
    "d44c82f19f7c7847cec4646f25cf349085262bf3ec70448dcb937e1ee32eda95",  # pKa
    "59295903c1b0e5c254371b6700b635d418dd77aab90ef4301a568971952c5560",  # safety
})
#: Which image each rebuild was compared with, package by package. Worth recording separately
#: because "the image it replaces" turned out to name two different things. tasr26 had already
#: been rebuilt once on the runner that had lost the tools, and that intermediate build is its
#: recorded predecessor; the comparison was made against the image from before the rename
#: instead -- the last one that still held the tools, and 141 packages against the
#: intermediate's 129. That is the stronger baseline, and it is not what the word "replaces"
#: points at, so reading the replacement table as the comparison's baseline would be wrong.
#:
#: Identified from the saved inventories afterwards rather than from the command line that
#: produced them: each baseline inventory is byte-identical to the one this image yields when
#: run. The two AISLE baselines have identical OS package lists, so they were told apart by
#: their pip lists, which differ.
COMPARED_AGAINST = {
    "ab032a8a22f0f34fad923ecd69123ec04f2324bb86e1e7ea4d89d3177bc9fd68":
        "bd8a57fda3c465af9b59c3eba185fb3179d86f6119bd92062e33769b315b7679",
    "d44c82f19f7c7847cec4646f25cf349085262bf3ec70448dcb937e1ee32eda95":
        "59ee3aace4eec469188ad4546c115c77ac103d69152f90de82fda7d56e818a0e",
    "59295903c1b0e5c254371b6700b635d418dd77aab90ef4301a568971952c5560":
        "db0f60f7bc15ac485ee97ec1a9c37176c0ac5d8061ecbdf0427d63a09f44efda",
}
#: What moved besides the platform package's name, as ``(package, from, to)``. Measured from the
#: inventories both images yield when run, not from the prose that reported them.
#:
#: There is deliberately no value meaning "not compared". A rebuild that was not compared cannot
#: be recorded here, and a digest recorded in ``REBUILT_ON_THE_RUNNER`` must have a row -- so the
#: comparison is a precondition of recording the build rather than a step that can be skipped.
#: An empty set is a real answer: compared, and nothing moved. The reason the rule is shaped that
#: way is the incident itself: the tools layer went missing between two builds and the comparison
#: that would have shown it was never made.
VERSIONS_THAT_MOVED = {
    # Security updates that landed between the two builds, rsync among them: both of these
    # builds hold rsync, at deb13u1 and deb13u2, so it belongs here as a version move and not as
    # something gained. It reads as an addition only against the intermediate build, which has no
    # rsync at all -- which is the baseline ``THE_COMPARISON_NOT_USED`` below records.
    "ab032a8a22f0f34fad923ecd69123ec04f2324bb86e1e7ea4d89d3177bc9fd68": frozenset({
        ("libc-bin", "2.41-12+deb13u4", "2.41-12+deb13u5"),
        ("libc-dev-bin", "2.41-12+deb13u4", "2.41-12+deb13u5"),
        ("libc6", "2.41-12+deb13u4", "2.41-12+deb13u5"),
        ("libc6-dev", "2.41-12+deb13u4", "2.41-12+deb13u5"),
        ("linux-libc-dev", "6.12.113-1", "6.12.117-1"),
        ("rsync", "3.5.0+ds1-0+deb13u1", "3.5.0+ds1-0+deb13u2"),
    }),
    "d44c82f19f7c7847cec4646f25cf349085262bf3ec70448dcb937e1ee32eda95": frozenset({
        ("rsync", "3.5.0+ds1-0+deb13u1", "3.5.0+ds1-0+deb13u2"),
    }),
    # cloudpickle is not named anywhere in the recipe. It arrives through
    # scikit-learn -> joblib -> cloudpickle>=3.0, asked of the image itself rather than inferred:
    # see ``RECIPES_PINNING_ONLY_DIRECT_PACKAGES`` below.
    "59295903c1b0e5c254371b6700b635d418dd77aab90ef4301a568971952c5560": frozenset({
        ("rsync", "3.5.0+ds1-0+deb13u1", "3.5.0+ds1-0+deb13u2"),
        ("cloudpickle", "3.1.2", "3.1.3"),
    }),
}
#: A check from a task's own needs list that could not be run as the list writes it. Recorded
#: against the image, so that rebuilding the image forces this to be re-read: the rule below
#: requires every digest here to still be the current one, and a rebuild makes it stale.
#:
#: An image that passed its checks with one of them weakened is not the same as an image that
#: passed them, and the difference is invisible by the time anybody reads a green line.
CHECKS_NOT_RUN_AS_WRITTEN = {
    "d44c82f19f7c7847cec4646f25cf349085262bf3ec70448dcb937e1ee32eda95": (
        "The needs list asks for a real 3570x2370 spectrum PNG from a task instance to be "
        "opened. No instance exists on the host this image was built on, so a synthetic PNG of "
        "the same dimensions was written and read back instead. That shows PIL encodes and "
        "decodes an image of that size; it does not show it reads the task's own spectra.",
    ),
}
#: Recipes that pin their direct packages and let the rest float, with the dependency that moved
#: because of it. The safety recipe pins numpy, scipy and scikit-learn exactly and names nothing
#: else; joblib, threadpoolctl and cloudpickle come in unpinned behind scikit-learn, and asking
#: the built image which distribution requires cloudpickle answers ``joblib: cloudpickle>=3.0``.
#: One of the three moved between two builds of the same recipe.
#:
#: This is recorded rather than fixed because the recipe is not what this batch is changing, and
#: a rebuild to pin a dependency is a rebuild that has to be compared like any other. The rule
#: below fails if the package becomes pinned, so the record cannot outlive the debt.
RECIPES_PINNING_ONLY_DIRECT_PACKAGES = {
    "docker/aisle_tasks/safety.Dockerfile": ("cloudpickle",),
}
#: The other half of the same comparison: which package names were there at all, and how many.
#: ``(lost, gained, count before, count after)``, read from the same inventories as the moves.
#:
#: This is here because a row of ``VERSIONS_THAT_MOVED`` can only say that a version changed. A
#: comparison in which a package appeared or vanished therefore renders as the empty set, which
#: reads as "compared, and nothing moved" -- and that is not a corner case, it is this incident's
#: own shape. Recording the counts beside the names is what makes "nothing moved" refutable: the
#: rule below requires ``before - len(lost) + len(gained) == after``, so a set left empty while
#: the count changed fails instead of passing quietly.
#:
#: These are operating-system packages. The platform package's own rename is a pip package and
#: shows up in the pip inventory, not in this one, which is why nothing is lost or gained here.
PACKAGES_THAT_CAME_AND_WENT = {
    "ab032a8a22f0f34fad923ecd69123ec04f2324bb86e1e7ea4d89d3177bc9fd68":
        (frozenset(), frozenset(), 141, 141),
    "d44c82f19f7c7847cec4646f25cf349085262bf3ec70448dcb937e1ee32eda95":
        (frozenset(), frozenset(), 99, 99),
    "59295903c1b0e5c254371b6700b635d418dd77aab90ef4301a568971952c5560":
        (frozenset(), frozenset(), 99, 99),
}
#: The comparison that was NOT the one used, kept as data because its shape is the whole argument
#: for recording the counts. tasr26's recorded predecessor is the intermediate build, the one made
#: on the runner that had lost the tools layer. Measured against it, the rebuild gains exactly the
#: twelve archives that layer installs and moves no version whatsoever -- so read through
#: ``VERSIONS_THAT_MOVED`` alone it is the empty set, and a whole missing layer renders as
#: "nothing changed". The control test below asks the rule about this measurement rather than
#: about a hypothetical one.
THE_COMPARISON_NOT_USED = (
    "a9f835a40d8af0e217c9a04570410933a6578fcca874269e6ba9823736b18071",
    frozenset(),
    frozenset({"libcbor0.10", "libcom-err2", "libedit2", "libfido2-1", "libgssapi-krb5-2",
               "libk5crypto3", "libkeyutils1", "libkrb5-3", "libkrb5support0", "libpopt0",
               "openssh-client", "rsync"}),
    129,
    141,
)
#: Tracked configurations whose name marks them as an acceptance or smoke run, as the walk below
#: reached them. A floor, not an exact count: the acceptance set is expected to grow, and a new
#: configuration should be checked by the rule rather than fail it. The floor is here so that a
#: filter which stops matching fails instead of passing by reading nothing.
ACCEPTANCE_CONFIGURATIONS = 31
#: What the walk below reached when those counts were measured. Exact, because the universe is
#: the point: a filter that stops matching must fail here rather than pass by reading nothing.
#: Change it on purpose, having looked at what appeared or went away. What appeared since 797:
#: the acceptance matrix's four TASR26 runs, their four smoke variants and the four Agent
#: fragments both reference -- twelve files, and the eight of them that name a task image name
#: the rebuilt one, which is the other count above.
# 809 is that trunk. This branch (colour-safety acceptance #9-#14) adds 20 files on
# top of it: nine formal run configurations (#9-#14 and the three stacks' lower
# runs), their nine smoke variants, the AISLE colour-safety package's
# improvement_objects.json, and the seed harness the three stacks' lower Agents
# read (examples/multilayer/color_safety_l0). Twenty-four files are this branch's
# own -- 4+9+9+1+1, the four shared Agent fragments included -- but those four are
# already in the 809 above: the TASR26 acceptance line adds the same four files,
# byte for byte, so the overlap is counted once and the sum is 809+20, not 809+24.
# Adding the two increments is the mistake this sentence exists to stop. None was
# removed, and none of the 20 names an image digest -- they name site values -- so
# the two direction counts below are unchanged by them.
#: Then 829 to 833 for the four OSWorld acceptance configurations -- accept_05, accept_06 and the smoke variant of each.
#: Then 833 to 834 for the six-task held-out profile this branch adds beside them.
#: Then 834 to 835 for the zero-card positive-control configuration on the practice split.
#: Then 835 to 845 for the WildClaw acceptance matrix on this branch, listed because the
#: number alone says nothing about what appeared: the shared lower weights run, the L0 harness
#: profile it reads, the four #15-#18 entries -- six -- and the four ``smoke_accept_*``
#: reductions of those entries, which live on the configuration branch only. So dropping the
#: two smoke commits at merge means 841 here, not 845.
#:
#: Ten, not the fourteen this branch wrote: the four acceptance Agent fragments are already in
#: the 835 above, because the TASR26 acceptance line added the same four files byte for byte and
#: three of this branch's commits replayed as empty onto this trunk. Adding this branch's own
#: increment to the trunk's total is the mistake the sentence above exists to stop, and it caught
#: me on 2026-11-25: the arithmetic said 849 and the walk said 845.
#:
#: 867, measured with ``git ls-files examples | wc -l`` in the merged tree and not
#: derived from either side's figure: the worst-instance TASR26 line adds a task
#: package and three run configurations on top of the pKa line's six files.
#: Re-measure the same way after any rebase -- this counts what the tree holds, so
#: it is a property of the merged tree and of no single branch, which is the
#: mistake the sentence above exists to stop.
#: 922 since this branch was rebased onto the official-scoring trunk on
#: 2026-11-26: 883 there plus this branch's 39 mu-Bench files, measured with
#: ``git ls-files examples`` on the merged tree and not by adding the two
#: sides' figures. Before that, 883 on that trunk alone (the official-scoring
#: roadef2026 package, 13 files, and its two run configs), and 868 since the
#: WildClawBench package gained one development record (01_OFFLINE_GRADING.md).
#: 915 after Batch 84 (905 + 4 files in fewshots_p006/p008 packages + 6 accept_fewshots_* run configs).
EXAMPLE_FILES_READ = 915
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
#: Where each recorded digest is written: the whole segment in front of ``@sha256:``, exactly as
#: a committed file writes it. A digest may be written more than one way and both be right --
#: ``RECOVERED_RUNNER`` is pinned bare in a task package and with the deployment's registry in
#: front of it in a run configuration -- so each digest keeps a set of them.
#:
#: Asked of the registry on 2026-11-22, one ``docker manifest inspect`` per digest per candidate
#: place, with a baseline arm for a digest known to be there: four of the five resolve in the
#: old-name repository, and ``PRE_RENAME_RUNNER`` does not -- it answers *not found* there and
#: resolves only in the deployment's user-images repository -- which is also where this
#: deployment's own site value points it, measured the same day by asking the registry for that
#: value's own reference. The entry that said otherwise had been true of nothing: this table and the
#: files agreed with each other, and nothing in either had ever asked where the digest was
#: pushed. That is the gap worth naming here -- the clause below compares files to this table
#: and never this table to a registry, so both can be wrong together and stay green.
#:
#: Not "the repository name": that is only what this segment looks like where a deployment may
#: keep one repository per image. This one may not. Measured on 2026-11-22, pushing a new
#: repository here is refused outright (``denied: requested access to the resource is denied``,
#: with no layer uploaded), so a build pinned as ``{site:user_images}:<name>-<tag>@sha256:...``,
#: with the image's name in the tag, is an ordinary way to write the same build -- and an outside
#: deployment is likelier to be in that position than not. When a build is pushed that way, its
#: segment is recorded here beside the others and nothing else has to change.
#: The repository both of these builds were pushed to, and the tag each carries there. A digest
#: resolves in a *repository*, so the repository alone is a complete reference and the site value
#: on this deployment is written that way; a tag is one name for the same manifest, and the pages
#: write that form. Both are recorded because both are written. Composed, never spelled out: the
#: old name comes from the one module allowed to say it, the new one from the distribution's name.
USER_IMAGES = "{site:user_images}"
RUNNER_TAG = (
    USER_IMAGES + ":" + NEW_DISTRIBUTION + "-agent-runner-full-claude-2.1.306-tools-bd98d840")
PRE_TOOLS_TAG = (
    USER_IMAGES + ":" + NEW_DISTRIBUTION + "-agent-runner-full-claude-2.1.306-4a1beb91")
PRE_ACCEPTANCE_TAG = (
    USER_IMAGES + ":" + NEW_DISTRIBUTION + "-agent-runner-full-claude-2.1.306-59d4c1f1")
PRE_AUDIT_FIX_TAG = (
    USER_IMAGES + ":" + NEW_DISTRIBUTION + "-agent-runner-full-claude-2.1.306-df7153c5")
FIRST_RENAMED_TAG = USER_IMAGES + ":" + NEW_DISTRIBUTION + "-agent-runner-full-claude-2.1.306-c5030408"
PRE_RENAME_TAG = USER_IMAGES + ":" + RUNNER_REPOSITORY + "-02fdd459"
WHERE_EACH_RUNNER_LIVES = {
    THE_RUNNER: frozenset({USER_IMAGES, RUNNER_TAG}),
    PRE_TOOLS_RUNNER: frozenset({USER_IMAGES, PRE_TOOLS_TAG}),
    PRE_ACCEPTANCE_RUNNER: frozenset({USER_IMAGES, PRE_ACCEPTANCE_TAG}),
    PRE_AUDIT_FIX_RUNNER: frozenset({USER_IMAGES, PRE_AUDIT_FIX_TAG}),
    FIRST_RENAMED_RUNNER: frozenset({USER_IMAGES, FIRST_RENAMED_TAG}),
    PRE_RENAME_RUNNER: frozenset({USER_IMAGES, PRE_RENAME_TAG}),
    PREVIOUS_RUNNER: frozenset({RUNNER_REPOSITORY}),
    DERIVED_RUNNER: frozenset({RUNNER_REPOSITORY}),
    RETIRED_RUNNER: frozenset({RUNNER_REPOSITORY}),
    RECOVERED_RUNNER: frozenset({RUNNER_REPOSITORY, "{site:registry}/" + RUNNER_REPOSITORY}),
}
#: How our runner may be written when no digest follows it: a page or a Dockerfile comment
#: showing the shape, with the digest left for the reader to fill in. A name on its own holds no
#: build -- that is what the digest is for -- so what this pins is that nobody rewrites the name
#: a reader copies into a pull. Enumerated whole, because no pattern tells a legal spelling from
#: a broken one: under the shape that puts the image's name in the tag, ``<name>-<tag>`` and
#: ``<name>-v2`` look alike, and the clause below cannot help here because there is no digest to
#: pair. A spelling that becomes legal is one line here; a typo is a failure.
#: The runner's repository under the name the distribution now carries. The image keeps the old
#: one until it is rebuilt under the new, so this is only how the pages write the shape.
NEW_RUNNER = NEW_DISTRIBUTION + "-agent-runner"
EMPTY_DIGEST_SEGMENTS = frozenset({
    RUNNER_REPOSITORY,                       # the repository alone, as a task package writes it
    "{site:registry}/" + RUNNER_REPOSITORY,  # this deployment's registry, bound at launch
    "YOUR_REGISTRY/" + NEW_RUNNER,           # the page's stand-in for an outside deployment's
    "{site:registry}/" + NEW_RUNNER,         # one repository per image, bound at launch
    USER_IMAGES + ":" + NEW_RUNNER,          # one repository, the image's name in the tag
    "/" + RUNNER_REPOSITORY,                 # what follows ``<registry>`` in a build comment
})
#: References that name no image: a page's worked example, the empty digest an example site file
#: carries for an outside deployment to replace, and a digest invented so that a test can watch
#: the runner refuse it. Pinned with the file, so an invented digest cannot spread from here.
NOT_AN_IMAGE = {
    ("docs/AGENT_RUNNER_IMAGE.md", "a398b660725806ccd42a6d3b9c7cf9d2967d1d5f8b7f02654b1b8c9026ae8677"),
    ("docs/zh/AGENT_RUNNER_IMAGE.md", "a398b660725806ccd42a6d3b9c7cf9d2967d1d5f8b7f02654b1b8c9026ae8677"),
    ("examples/sites/example.json", "0" * 64),
    ("tests/test_env_nail_delivery.py", "deadbeef"),
}
#: References measured to name a place that does not hold their digest. Enumerated with their
#: exact counts rather than excused by a rule: one more is a new mistake, one fewer is a fix, and
#: either way the number here has to move on purpose. Today there is one such pair -- the task
#: packages (and one page) write the repository name alone in front of the build that was pushed
#: to the user-images repository instead, so a lease that falls back to a package's
#: ``default_image`` fails when it pulls. Five paths fall back that way (``services.py`` train,
#: infer and env, ``verify.py``, and a script lease with no ``lease_images``), and none of them
#: goes through ``assert_image_digest_pinned``, so nothing refuses it early: it surfaces as a
#: lease turning FAILED. Rewriting these strings is a change of its own -- a package would have
#: to carry ``{site:agent_runner_image}`` and have it bound at load -- so they are recorded here
#: rather than quietly repointed at a digest whose place they also would not name.
#: Keyed by file and not only by count: with a bare total, one file losing a reference while
#: another gained one would leave both the total and the number of files unchanged, and an equal
#: exchange like that is exactly how a list of known-false things stops describing the tree.
REFERENCES_THAT_RESOLVE_NOWHERE = {
    (RUNNER_REPOSITORY, PRE_RENAME_RUNNER): {
        "docs/DIRECT_SSH.md": 1,
        "docs/zh/DIRECT_SSH.md": 1,
        "examples/task_packages/ai4ai_dpo_preference_alignment/task_spec.json": 3,
        "examples/task_packages/anthropic_aar_sycophancy/task_spec.json": 1,
        "examples/task_packages/epfl_lut6_synthesis/task_spec.json": 2,
        "examples/task_packages/fewshots_p001_kissing_number_11d/task_spec.json": 2,
        "examples/task_packages/fewshots_p002_matrix_multiplication_5x5/task_spec.json": 2,
        "examples/task_packages/fewshots_p003_ramsey_r46/task_spec.json": 2,
        "examples/task_packages/fewshots_p004_shannon_capacity_c7/task_spec.json": 2,
        "examples/task_packages/fewshots_p005_cap_set_8d/task_spec.json": 2,
        "examples/task_packages/fewshots_p006_labs_100/task_spec.json": 2,
        "examples/task_packages/fewshots_p007_thomson_problem/task_spec.json": 2,
        "examples/task_packages/fewshots_p008_aes_sbox_circuit/task_spec.json": 2,
        "examples/task_packages/fewshots_p009_job_shop_ta41/task_spec.json": 2,
        "examples/task_packages/fewshots_p010_mona_lisa_tsp/task_spec.json": 2,
        "examples/task_packages/iea37_wind_layout/task_spec.json": 2,
        "examples/task_packages/miplib2017_primal/task_spec.json": 2,
        "examples/task_packages/roadef2020_rte_maintenance/task_spec.json": 2,
        "examples/task_packages/roadef2026_segment_routing/task_spec.json": 2,
        # The worst-instance variant of the same benchmark, 2026-11-25: it writes the
        # repository name in front of the same digest in the same two places as the
        # package it was built from, so it inherits this pair rather than adding a
        # new kind of mistake. Registered, not excused by a rule.
        "examples/task_packages/roadef2026_segment_routing_worst/task_spec.json": 2,
        "examples/task_packages/rsi_layer/task_spec.json": 2,
        "examples/task_packages/rsibench_aime26_harbor/task_spec.json": 2,
        "examples/task_packages/rsibench_aime_self27b/task_spec.json": 2,
        "examples/task_packages/rsibench_gpqa_diamond/task_spec.json": 2,
    },
}
#: Builds a site value must not name any more. Phrased as what is superseded rather than as what
#: is allowed, because the allowed form cannot be written here: a deployment that builds its own
#: runner records it in ``RUNNER_BUILDS``, and an allow-list would make that deployment edit a
#: second list in this file for its own digest to be accepted. What this catches is the real
#: mistake -- a configuration left behind on a build that was replaced.
#:
#: Derived from ``THE_RUNNER`` rather than written out: every recorded build except the one
#: this checkout runs on. It was a hand-kept list until 2026-11-23, and the cost of that was
#: exactly what it looks like -- the next rebuild has to remember to move a digest from one
#: line to another, and a rebuild that forgets leaves the replaced build still acceptable.
#: Derived, a deployment that builds its own runner adds it to ``RUNNER_BUILDS``, points
#: ``THE_RUNNER`` at it, and everything else becomes superseded without a second edit.
#:
#: This admits nothing it did not admit before: the one profile this checkout enumerates
#: names ``THE_RUNNER``, so the window between a rebuild and the repointing of the site value
#: -- two steps by two different hands, the value in a git-ignored profile and this constant
#: in a tracked test -- is a window in which the *site* names a build this set now refuses.
#: On 2026-11-23 the two steps were taken in that order and the refusal was the measurement:
#: the clause below went red the moment the value moved and green when this entry was added.
SUPERSEDED_RUNNERS = frozenset(RUNNER_BUILDS) - {THE_RUNNER}
#: Runner references that are deliberately somebody else's -- a fixture standing for the image an
#: outside deployment builds, which lives in their registry and not ours. Enumerated with their
#: counts rather than matched away, so a reference to our runner cannot pass as a stranger.
OTHER_PEOPLES_RUNNERS = {
    ("tests/test_portable_agent_runner_image.py", "registry.outside.test/mine/agent-runner"): 1,
    ("tests/test_script_ops.py", "agent-runner"): 2,
}
#: A pinned image reference: everything that can be part of one, then its digest. The segment
#: is taken whole rather than as a repository name, because where the name lives inside it is
#: the deployment's choice (see WHERE_EACH_RUNNER_LIVES).
RUNNER_REFERENCE = re.compile(r"([A-Za-z0-9_.\-{}:/]+)@sha256:([0-9a-fA-F]*)")
#: Whether a segment names our runner: this distribution's name, old spelling or new, anywhere
#: in it -- in the repository under one shape, in the tag under the other. Both spellings, so a
#: reference the rename rewrote is read and refused instead of passed over.
OUR_RUNNER = re.compile("|".join(re.escape(name + "-agent-runner")
                                for name in (OLD_PACKAGE, NEW_DISTRIBUTION)))
#: What makes a reference a runner reference at all, ours or somebody else's. The enumeration
#: below rests on it, and it holds under both shapes: the name is in the segment either way.
RUNNER_FAMILY = "agent-runner"
#: Records of what was true when they were written, and the page whose job is to show both names.
RUNNER_HISTORY = ("docs/evidence/", "docs/progress/", "docs/development_records/",
                  "docs/superpowers/", "artifacts/")
#: How much of a digest has to be written before it identifies a build. Eight, because that is
#: the shortest form the pages and the fragments actually use (``@sha256:14705c4c``). Below it a
#: prefix matches by accident: a fixture writing ``@sha256:f`` to watch a refusal shares its one
#: character with a recorded build, and reading it as that build is how this scan -- which now
#: sees every pinned reference, not only the runner's -- first went wrong.
IDENTIFYING_DIGEST = 8
#: Measured when this was written, and reconciled one by one with the reading this replaced:
#: the same 68 references, not one more and not one fewer. Floors, so neither clause can pass
#: by reading nothing. The third counts the references the first clause reaches -- 47 writing a
#: digest in full and 2 writing the first eight characters of one.
RUNNER_REFERENCES, RUNNER_PAIRS, RECORDED_DIGESTS = 68, 49, 49
#: And the references that name our runner with no digest at all, which no pair can reach. They
#: were unguarded until 2026-11-22: the reading this replaced checked their name, and carrying
#: that check over was missed, so a name with anything appended to it passed while still counting
#: towards the floor above.
UNPINNED_REFERENCES = 16


def task_image_recipes() -> list:
    """Every tracked recipe that builds a task's own solver image.

    The partition below takes its universe from ``SOLVER_REPLACEMENTS``, which only knows images
    that have a predecessor on record. A task image built for the first time therefore has no
    predecessor, enters no partition, and would be classified by nothing -- the same shape as the
    two AISLE images that were nearly left out of ``SUPERSEDED_SOLVERS_EVER``. This is the
    producing side of the same question, anchored on what git has: eight recipes, and eight
    digests in the partition.
    """
    listing = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z",
                              "docker/cpu_tasks", "docker/aisle_tasks"],
                             capture_output=True, text=True, check=True)
    return sorted(name for name in filter(None, listing.stdout.split("\0"))
                  if "Dockerfile" in name.rsplit("/", 1)[-1])


def recipe_body(relative: str) -> str:
    """A recipe with its comment lines dropped, so documentation cannot be read as an instruction.

    The same three lines as ``body_of`` in :mod:`tests.test_dockerfile_build_arguments`, written
    again rather than imported, because importing one test module into another ties their
    collection together for the sake of three lines.
    """
    text = (ROOT / relative).read_text(encoding="utf-8")
    return "\n".join(line for line in text.split("\n") if not line.lstrip().startswith("#"))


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
    assert digest not in SUPERSEDED_RUNNERS, (
        f"{profile.name} names @sha256:{digest[:12]}, a build that was replaced. The one this "
        f"checkout records is @sha256:{THE_RUNNER[:12]}; a deployment that builds its own runner "
        "records that build in RUNNER_BUILDS and names it here. Naming a superseded build is a "
        "configuration left behind, which is how a run quietly gets an image missing an engine.")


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


def lower_run_agent(raw, path: Path):
    """A layered configuration's lower Agent, as the layer will build it, or None.

    The blocks :func:`_harness_blocks` yields are the ones the file writes, and
    a layered run's lower Agent is not one of them: it is a patch over another
    configuration, so the engine comes from one block and the image from
    another file. A block that chooses an engine and names no image is skipped
    here on purpose -- a run may leave the image to ``RSI_AGENT_RUNNER_IMAGE``
    -- and that is exactly the shape of a lower patch, which is how an Agent
    can end up on an image that cannot start it with every test passing.

    Resolved with the plugin's own ``lower_run_preview``, the same function the
    configuration check and the layer itself use. ``{config_dir}`` is expanded
    the way the launcher's binding expands it, because the plugin requires an
    absolute path.
    """
    evaluation = ((raw.get("task_setup") or {}).get("options") or {}).get("evaluation") or {}
    if not isinstance(evaluation, dict) or evaluation.get("plugin") != "layer":
        return None
    options = evaluation.get("options") if isinstance(evaluation.get("options"), dict) else {}
    if options.get("base_config") is None:
        return None
    from multivac_rsi.task_evaluations.layer import lower_run_preview

    def here(value):
        return value.replace("{config_dir}", str(path.parent)) if isinstance(value, str) else value

    patches = options.get("base_patch")
    patches = [patches] if isinstance(patches, (dict, str)) else list(patches or [])
    lower = lower_run_preview(here(options["base_config"]), [here(item) for item in patches] or None)
    return (lower.get("agent") or {}) if isinstance(lower, dict) else None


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
    raw = json.loads(path.read_text(encoding="utf-8"))
    blocks = list(_harness_blocks(raw))
    # And the layer's lower Agent, which is in none of those blocks whole.
    lower = lower_run_agent(raw, path)
    if lower and lower.get("harness"):
        blocks.append(("the layer's lower run: agent", lower))
    for where, agent in blocks:
        image = (agent.get("worker") or {}).get("image")
        if not image:
            continue  # the documented environment fallback
        assert can_run(image, agent["harness"]), (
            f"{path.name} selects harness {agent['harness']!r} at {where} on an image recorded "
            f"to hold none of {sorted(engine_binaries(agent['harness']))}")


def test_a_layers_lower_agent_is_read_on_the_image_it_will_actually_use(tmp_path):
    """The engine in one block and the image in another was invisible to this rule.

    Measured on the TASR26 acceptance configurations: the lower patch chose the
    engine and left the image to the base config, so `_harness_blocks` yielded
    the top-level Agent and nothing else, and run #4 -- Claude Code on both
    layers -- would have run its lower Agent on the task image that
    `SOLVER_BUILDS` records as holding codex, dsh, opencode and pi and no
    claude. That is the epfl6-layered-20261102b incident again: every turn
    answers "claude-code engine is not installed" and each stall is recorded as
    an ordinary pass.
    """
    task_image = ("{site:user_images}@sha256:"
                  "bd8a57fda3c465af9b59c3eba185fb3179d86f6119bd92062e33769b315b7679")
    assert "claude" not in (recorded_binaries(task_image) or set()), "the premise"

    base = tmp_path / "lower.json"
    base.write_text(json.dumps({"agent": {"worker": {"image": task_image}}}), encoding="utf-8")
    raw = {"agent": {"harness": "dsh", "worker": {"image": RUNNER_PLACEHOLDER}},
           "task_setup": {"options": {"evaluation": {"plugin": "layer", "options": {
               "base_config": "{config_dir}/lower.json",
               "base_patch": [{"agent": {"harness": "claude-code"}}]}}}}}
    path = tmp_path / "upper.json"
    path.write_text(json.dumps(raw), encoding="utf-8")

    # What the rule read before. It does reach the lower patch -- and then skips
    # it, because a block that names no image is taking the documented
    # environment fallback. That reading is right about a block somebody wrote
    # and wrong about this one: the image is not absent, it is in the other file.
    written = [(where, agent["harness"], (agent.get("worker") or {}).get("image"))
               for where, agent in _harness_blocks(raw)]
    assert written == [
        ("agent", "dsh", RUNNER_PLACEHOLDER),
        ("task_setup.options.evaluation.options.base_patch.0.agent", "claude-code", None)]
    assert can_run(RUNNER_PLACEHOLDER, "dsh")

    # What the layer will actually start: claude-code on an image without claude.
    lower = lower_run_agent(raw, path)
    assert lower["harness"] == "claude-code"
    assert lower["worker"]["image"] == task_image
    assert not can_run(lower["worker"]["image"], lower["harness"])
    with pytest.raises(AssertionError, match="the layer's lower run"):
        test_a_run_configuration_selects_a_harness_only_on_an_image_that_can_run_it(path)


def test_the_lower_run_clause_reads_the_layered_configurations_that_are_here():
    """The clause above is worth its comment only if real configurations reach it.

    The same fix on the platform side shipped idle once already: it handled
    ``base_config`` as a path, the launcher binds the lower run inline, so it
    took its early return on every real launch and said so in the receipt while
    the broken configuration passed. A reading that resolves nothing cannot
    fail, which is indistinguishable from a reading that is satisfied.

    A floor, not an exact count: 23 configurations resolve today and two
    branches are adding more (the TASR26 acceptance matrix's four, WildClawBench
    next), so an exact number here would turn their merge red for no defect.
    What the floor holds is that the clause is still reading the corpus, and
    ``errors`` holds that it reads it without excusing itself -- a resolution
    that raises would otherwise be as quiet as one that returns ``None``.
    """
    resolved, errors = [], []
    for path in sorted((ROOT / "examples/run_configs").glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        try:
            agent = lower_run_agent(raw, path)
        except Exception as problem:  # noqa: BLE001 -- the point is to name it
            errors.append(f"{path.name}: {type(problem).__name__}: {problem}")
            continue
        if agent and agent.get("harness"):
            resolved.append(path.name)
    assert not errors, errors
    assert len(resolved) >= 20, (
        f"only {len(resolved)} layered configurations resolved to a lower Agent "
        f"({resolved}); 23 did when this was written, so the clause has stopped reading them")


def runner_references():
    """Every (file, line, segment, digest) a tracked text file pins.

    The segment is whatever stands in front of ``@sha256:``, so this is every
    pinned image reference in the repository; which of them are runner
    references is the reading in the test below, not this scan's business.
    """
    listing = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True, text=True)
    if listing.returncode:
        pytest.skip("not a git checkout: the tracked files cannot be listed")
    for relative in sorted(filter(None, listing.stdout.split("\0"))):
        if relative.startswith(RUNNER_HISTORY) or "/development_records/" in relative:
            continue
        if relative in ("docs/RELEASE_NOTES.md", "docs/zh/RELEASE_NOTES.md"):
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


def test_every_runner_reference_names_a_place_that_holds_its_digest():
    """A digest is half a reference. The other half is everything written in front of it.

    ``recorded_binaries`` looks a digest up on its own -- the right question for "what does
    this image hold", and blind to "is there such an image at all". So moving a recorded
    digest to another name leaves every harness check passing while the reference names
    nothing, and the first thing a reader meets is a lease failing to pull. The one-cut
    rename did that to sixty-eight references before any of this existed.

    So the pair checked here is (the whole segment before ``@sha256:``, the digest), never
    (repository name, digest). Two clauses, each counted:

    * a reference whose digest is recorded must be written one of the ways recorded for that
      digest -- whatever its name happens to look like. This clause asks nothing about shape,
      and it is the one that catches a rename.
    * a reference that names our runner must carry a digest that is recorded at all. This
      clause catches a new pin nobody wrote down.
    * a reference that names our runner with no digest -- a page or a comment showing the shape --
      must be written one of the ways this runner is written. Nothing pairs it, so the name is all
      there is, and a reader pulls what the name says.

    And the references that are runner references but not ours are enumerated, so one of ours
    cannot pass as a stranger. What no clause sees: a reference that both misspells the name
    and pins a digest nobody recorded. The floors stand in for that until every ``@sha256:``
    reference in the repository is classified, which is a batch of its own.
    """
    assert set(WHERE_EACH_RUNNER_LIVES) >= set(RUNNER_BUILDS), (
        "a recorded build nobody wrote a place down for: %s"
        % sorted(set(RUNNER_BUILDS) - set(WHERE_EACH_RUNNER_LIVES)))
    moved, unrecorded, misspelt, strangers = [], [], [], {}
    nowhere = {}
    ours = pairs = reached = unpinned = 0
    for relative, number, segment, digest in runner_references():
        mine = bool(OUR_RUNNER.search(segment))
        if mine:
            ours += 1
        elif RUNNER_FAMILY in segment:
            strangers[(relative, segment)] = strangers.get((relative, segment), 0) + 1
        if not digest:
            if mine:
                unpinned += 1
                if segment not in EMPTY_DIGEST_SEGMENTS:
                    misspelt.append(
                        "%s:%d writes %s@sha256: with no digest, and that is not one of the ways "
                        "this runner is written (%s). Nothing was ever pushed under that name, so "
                        "a reader copying this line pulls nothing: fix the name, or register the "
                        "spelling if it is the right one."
                        % (relative, number, segment,
                           ", ".join(sorted(EMPTY_DIGEST_SEGMENTS))))
            continue
        if (relative, digest) in NOT_AN_IMAGE:
            continue
        if len(digest) < IDENTIFYING_DIGEST:
            continue  # ``@sha256:f`` identifies nothing; see IDENTIFYING_DIGEST
        matching = {recorded: places for recorded, places in WHERE_EACH_RUNNER_LIVES.items()
                    if recorded.startswith(digest)}
        if len(matching) == 1:
            reached += 1
            recorded, places = next(iter(matching.items()))
            if segment not in places and (segment, recorded) in REFERENCES_THAT_RESOLVE_NOWHERE:
                known = nowhere.setdefault((segment, recorded), {})
                known[relative] = known.get(relative, 0) + 1
            elif segment not in places:
                moved.append(
                    "%s:%d writes %s@sha256:%s, and that digest is recorded at %s. A digest "
                    "resolves only where it was pushed, so this names no image: either record "
                    "this way of writing it, or rebuild under the new name and measure the new "
                    "digest -- rewriting the name beside a digest moves nothing."
                    % (relative, number, segment, digest[:12], " or ".join(sorted(places))))
        if mine:
            pairs += 1
            if len(matching) != 1:
                unrecorded.append("%s:%d pins @sha256:%s, which %s recorded build"
                                  % (relative, number, digest[:12],
                                     "matches more than one" if matching else "is not a"))
    assert not moved, "a recorded digest written somewhere it does not live:\n" + "\n".join(moved[:20])
    assert not unrecorded, "our runner pinned to a digest nobody recorded:\n" + "\n".join(unrecorded[:20])
    assert not misspelt, ("our runner written under a name nothing was pushed under:\n"
                          + "\n".join(misspelt[:20]))
    assert nowhere == REFERENCES_THAT_RESOLVE_NOWHERE, (
        "the references known to name a place that does not hold their digest have changed, file "
        "by file.\nread:     %s\nrecorded: %s\nOne more is a new mistake; one fewer is a fix; the "
        "same number in a different file is a relocation -- either way, move it on purpose."
        % (sorted((pair, sorted(files.items())) for pair, files in nowhere.items()),
           sorted((pair, sorted(files.items()))
                  for pair, files in REFERENCES_THAT_RESOLVE_NOWHERE.items())))
    assert strangers == OTHER_PEOPLES_RUNNERS, (
        "a runner reference this test has not heard of: %s. If it is ours, spell the name the way "
        "legacy_identifiers does; if it belongs to an outside deployment, record it."
        % sorted(set(strangers) ^ set(OTHER_PEOPLES_RUNNERS)))
    assert ours >= RUNNER_REFERENCES and pairs >= RUNNER_PAIRS and reached >= RECORDED_DIGESTS, (
        "read %d of %d references to our runner, %d of %d of them with a digest to pair, and "
        "%d of %d references landing on a recorded digest. Lower these on purpose if a "
        "reference really went away."
        % (ours, RUNNER_REFERENCES, pairs, RUNNER_PAIRS, reached, RECORDED_DIGESTS))
    assert unpinned >= UNPINNED_REFERENCES, (
        "read %d of %d references naming our runner with no digest. Lower this on purpose if a "
        "page stopped showing the shape." % (unpinned, UNPINNED_REFERENCES))


def solver_reference_state(contents: dict) -> tuple:
    """Which files still name a superseded solver image, and how many references each rebuilt
    image has, given a mapping of path to text.

    Taking the contents as an argument rather than reading the tree is what lets the test below
    exercise this with shapes the repository cannot show while it is clean. A control that
    re-implemented the predicate instead of calling it would pass while this drifted.
    """
    left_behind, moved = {}, {}
    for task, (old_digest, new_digest, _expected) in SOLVER_REPLACEMENTS.items():
        stale = sorted(name for name, body in contents.items() if old_digest in body)
        if stale:
            left_behind[task] = stale
        moved[task] = sum(body.count(new_digest) for body in contents.values())
    return left_behind, moved


def test_every_reference_to_a_rebuilt_solver_image_moved_with_it():
    """All of a task's references or none of them: a run must not mix the two images.

    The six solver images were rebuilt because the ones they replace carry a harness but not the
    ``multivac-rsi`` command the Agent types. A configuration that still names an old digest would
    lease an image the Agent cannot start its own command in -- and because these digests are
    spread over run configurations, config fragments and algorithm packages, the half-moved state
    is the one that looks fine in a diff and fails in a run.

    Both directions are checked, and the file count with them, because each alone can pass while
    the repointing is wrong: see ``SOLVER_REPLACEMENTS``.
    """
    listing = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z", "examples"],
                             capture_output=True, text=True, check=True)
    files = sorted(filter(None, listing.stdout.split("\0")))
    assert len(files) == EXAMPLE_FILES_READ, (
        "%d tracked files under examples/, not the %d these counts were measured on: change the "
        "number on purpose, having looked at what appeared or went away"
        % (len(files), EXAMPLE_FILES_READ))

    contents = {}
    for relative in files:
        contents[relative] = (ROOT / relative).read_text(encoding="utf-8", errors="replace")

    left_behind, moved = solver_reference_state(contents)
    assert not left_behind, (
        "a file still names a superseded solver image, so a run would lease an image without the "
        "agent command: %r" % left_behind)
    short = {task: (count, SOLVER_REPLACEMENTS[task][2])
             for task, count in moved.items() if count != SOLVER_REPLACEMENTS[task][2]}
    assert not short, (
        "references to a rebuilt solver image do not add up to what moved, as "
        "{task: (found, measured)}: %r. A reference that was deleted rather than rewritten leaves "
        "no old digest behind, which is why this side is checked too." % short)


def test_both_sides_of_that_rule_can_still_fail():
    """The rule above passes on a clean tree, so neither half can be seen working there.

    A guard whose failing case has no instance is a guard nobody can tell is connected. Three
    shapes are put through the same function the rule uses, and they have to disagree: a reference
    left on the old digest, a reference deleted rather than rewritten -- which leaves no old digest
    behind and is the case the count exists for -- and the state the repository is meant to be in.
    """
    task, (old_digest, new_digest, expected) = sorted(SOLVER_REPLACEMENTS.items())[0]

    left, _moved = solver_reference_state({"examples/x.json": "image@sha256:" + old_digest})
    assert left == {task: ["examples/x.json"]}, left

    left, moved = solver_reference_state({"examples/x.json": "no image here at all"})
    assert left == {} and moved[task] == 0 and expected != 0, (left, moved[task], expected)

    whole = {"examples/x.json": ("image@sha256:" + new_digest + "\n") * expected}
    left, moved = solver_reference_state(whole)
    assert left == {} and moved[task] == expected, (left, moved[task])


def test_a_runner_a_site_value_may_name_carries_the_tools_its_agent_is_promised():
    """The one runner a deployment may point at must hold ssh, ssh-keygen and rsync.

    This is the test that replaces noticing. Four builds in a row were pushed without the tools
    layer and nothing failed until an Agent in a two-layer run tried to use what its own protocol
    document told it it had. Nothing compared those builds with the ones before them, because
    comparing package lists is not something anybody does unprompted.

    The set a site value may name is exactly ``{THE_RUNNER}``: every other recorded build is in
    ``SUPERSEDED_RUNNERS``, which
    :func:`test_the_runner_a_profile_names_is_a_build_that_was_measured` refuses. So pinning
    ``THE_RUNNER`` here pins every value that can be green, and does it without parsing a profile
    a second time.

    The universe is pinned too: a build added to ``RUNNER_BUILDS`` with no row here fails, so the
    next rebuild cannot skip the decision rather than make it.
    """
    assert set(RUNNER_TOOLS) == set(RUNNER_BUILDS), (
        "these builds are recorded with engines but not with tools: %r; and these with tools but "
        "not with engines: %r. Measure the build and write the row down."
        % (sorted(set(RUNNER_BUILDS) - set(RUNNER_TOOLS)),
           sorted(set(RUNNER_TOOLS) - set(RUNNER_BUILDS))))
    held = RUNNER_TOOLS[THE_RUNNER]
    assert held is not None, (
        "the current runner's tools were never measured. Run it and record them: a value may name "
        "this build, and an Agent is told it can exec ssh on it.")
    assert held == TOOLS, (
        "the current runner holds %r, not %r. `multivac-rsi ssh` and `multivac-rsi layer ssh` exec "
        "these directly, and a two-layer run's upper Agent is told in writing that it may: apply "
        "docker/agent-runner/Dockerfile.tools on top of the build before recording it."
        % (sorted(held), sorted(TOOLS)))


def test_that_rule_would_have_caught_the_build_it_exists_because_of():
    """The repository is green, so the rule above cannot be seen working on it.

    The arms disagree on purpose, and the first one is not hypothetical: it is the build that was
    actually shipped. ``PRE_TOOLS_RUNNER`` is recorded as holding no tools, so asking the rule's
    question about it is asking what the rule would have said at the time.
    """
    assert RUNNER_TOOLS[PRE_TOOLS_RUNNER] == frozenset()
    assert RUNNER_TOOLS[PRE_TOOLS_RUNNER] != TOOLS
    assert RUNNER_TOOLS[FIRST_RENAMED_RUNNER] != TOOLS
    assert RUNNER_TOOLS[THE_RUNNER] == TOOLS
    # An unmeasured build must not read as a passing one.
    assert RUNNER_TOOLS[PRE_RENAME_RUNNER] is None
    assert RUNNER_TOOLS[PRE_RENAME_RUNNER] != TOOLS


def test_no_example_names_a_solver_image_that_was_ever_superseded():
    """Every digest that stopped being current, not just each task's one predecessor.

    tasr26 has been rebuilt twice, so the table of replacements holds only its latest predecessor
    and a reference to the first one would pass that rule while naming an image with no agent
    command in it.
    """
    listing = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z", "examples"],
                             capture_output=True, text=True, check=True)
    files = sorted(filter(None, listing.stdout.split("\0")))
    assert len(files) == EXAMPLE_FILES_READ, (
        "%d tracked files under examples/, not the %d measured: change it on purpose"
        % (len(files), EXAMPLE_FILES_READ))
    offending = {}
    for relative in files:
        body = (ROOT / relative).read_text(encoding="utf-8", errors="replace")
        for digest in SUPERSEDED_SOLVERS_EVER:
            if digest in body:
                offending.setdefault(digest[:12], []).append(relative)
    assert not offending, (
        "a file names a solver image that was superseded: %r. Every reference to a task's image "
        "moves together, or a run mixes two of them." % offending)
    # And the superseded set must actually contain the predecessors the replacement table names,
    # so that growing one and forgetting the other cannot pass.
    named = {old for old, _new, _count in SOLVER_REPLACEMENTS.values()}
    assert named <= SUPERSEDED_SOLVERS_EVER, (
        "these predecessors are in SOLVER_REPLACEMENTS but not in SUPERSEDED_SOLVERS_EVER: %r"
        % sorted(d[:12] for d in named - SUPERSEDED_SOLVERS_EVER))


def test_every_image_built_here_says_whether_it_holds_the_tools():
    """Holding the tools and not holding them must cover every TASK image built here.

    Not every recorded image: of the images in :data:`SOLVER_BUILDS`, this covers the eight built
    from a recipe in this repository and leaves the rest, which this deployment leases rather than
    builds, to the rules about what a configuration may name.

    ``STILL_BUILT_WITHOUT_THE_TOOLS`` was declared by the commit that found the gap and read by
    nothing, which is the shape the gap itself had: a fact written down where no rule consults it.
    The partition is what gives it force. One side of the universe is computed from
    :data:`SOLVER_REPLACEMENTS`, so rebuilding one of the five moves a digest into it and fails
    here until the new digest is classified -- which is exactly the moment the classification is
    worth making, and exactly the moment nobody would think to. The other side is the count of
    recipes, because a replacement table cannot see a task image built for the first time.
    """
    built = frozenset(new for _old, new, _count in SOLVER_REPLACEMENTS.values())
    built |= REBUILT_ON_THE_RUNNER
    classified = REBUILT_ON_THE_RUNNER | STILL_BUILT_WITHOUT_THE_TOOLS
    assert classified == built, (
        "these images were built here and are not classified by whether they hold the tools: %r; "
        "and these are classified but are not images built here: %r. Measure the image and put "
        "its digest in one of the two sets."
        % (sorted(d[:12] for d in built - classified), sorted(d[:12] for d in classified - built)))
    overlap = REBUILT_ON_THE_RUNNER & STILL_BUILT_WITHOUT_THE_TOOLS
    assert not overlap, (
        "these digests are recorded as both carrying the tools and lacking them: %r"
        % sorted(d[:12] for d in overlap))
    recipes = task_image_recipes()
    assert len(classified) == len(recipes), (
        "%d task-image recipes are tracked and %d digests are classified. A recipe builds an "
        "image and an image is either carrying the tools or not, so these move together: %r"
        % (len(recipes), len(classified), [name.rsplit("/", 1)[-1] for name in recipes]))
    for digest in sorted(STILL_BUILT_WITHOUT_THE_TOOLS):
        assert digest in SOLVER_BUILDS, (
            "%s... is recorded as outstanding debt but is not a recorded image at all" % digest[:12])
        assert digest not in SUPERSEDED_SOLVERS_EVER, (
            "%s... is recorded as debt still to be rebuilt, and also as superseded. If it was "
            "rebuilt, the debt is paid and this entry goes; if not, it is not superseded."
            % digest[:12])


def test_every_rebuild_recorded_here_was_compared_with_a_named_image():
    """A rebuild is recorded together with what it was compared against and what moved.

    The baseline matters as much as the result. tasr26's baseline is not its recorded predecessor
    but the image from before the rename, and a reader who assumed otherwise would conclude the
    comparison was against 129 packages when it was against 141.
    """
    assert set(COMPARED_AGAINST) == REBUILT_ON_THE_RUNNER, (
        "rebuilt with no baseline recorded: %r; baseline recorded but not a rebuild here: %r"
        % (sorted(d[:12] for d in REBUILT_ON_THE_RUNNER - set(COMPARED_AGAINST)),
           sorted(d[:12] for d in set(COMPARED_AGAINST) - REBUILT_ON_THE_RUNNER)))
    assert set(VERSIONS_THAT_MOVED) == REBUILT_ON_THE_RUNNER, (
        "rebuilt with no comparison result recorded: %r; result recorded but not a rebuild "
        "here: %r. The comparison is a precondition of recording the build."
        % (sorted(d[:12] for d in REBUILT_ON_THE_RUNNER - set(VERSIONS_THAT_MOVED)),
           sorted(d[:12] for d in set(VERSIONS_THAT_MOVED) - REBUILT_ON_THE_RUNNER)))
    for new, baseline in sorted(COMPARED_AGAINST.items()):
        assert baseline in SUPERSEDED_SOLVERS_EVER, (
            "%s... was compared against %s..., which is not recorded as superseded. Either the "
            "baseline is still current -- in which case two images are -- or it is missing from "
            "SUPERSEDED_SOLVERS_EVER." % (new[:12], baseline[:12]))
        assert new not in SUPERSEDED_SOLVERS_EVER, (
            "%s... is recorded as a current rebuild and as superseded" % new[:12])
        assert new in SOLVER_BUILDS, (
            "%s... is recorded as a rebuild but not as an image" % new[:12])
    for digest, moved in sorted(VERSIONS_THAT_MOVED.items()):
        for row in sorted(moved):
            assert len(row) == 3, "%s...: %r is not (package, from, to)" % (digest[:12], row)
            package, came_from, went_to = row
            assert came_from != went_to, (
                "%s...: %s is recorded as moving from %s to the same version"
                % (digest[:12], package, came_from))


def test_a_check_that_could_not_be_run_as_written_is_recorded_against_a_current_image():
    """And goes stale the moment that image is rebuilt, which is when it must be re-read.

    A weakened check reads exactly like a passed one once the run is over. Tying the note to the
    digest means the next rebuild cannot inherit the exemption silently: it either runs the check
    as written and deletes this, or records it again against the new digest on purpose.
    """
    for digest, reasons in sorted(CHECKS_NOT_RUN_AS_WRITTEN.items()):
        assert digest in REBUILT_ON_THE_RUNNER, (
            "%s... has a weakened check recorded but is not one of the images built here"
            % digest[:12])
        assert digest not in SUPERSEDED_SOLVERS_EVER, (
            "%s... has a weakened check recorded and has since been superseded: run the check as "
            "written on the image that replaced it, or record it against that digest" % digest[:12])
        assert reasons, "%s... has an empty reason" % digest[:12]
        for reason in reasons:
            assert reason.strip(), "%s... has a blank reason" % digest[:12]


def test_the_unpinned_dependency_that_moved_is_still_unpinned_in_its_recipe():
    """The debt record cannot outlive the debt.

    If the recipe starts naming the package, this fails and the entry has to go. That is the
    point: a note saying "this recipe lets its dependencies float" is worth nothing once it is no
    longer true, and worse than nothing if somebody reads it as current.
    """
    moved_anywhere = {row[0] for rows in VERSIONS_THAT_MOVED.values() for row in rows}
    for relative, packages in sorted(RECIPES_PINNING_ONLY_DIRECT_PACKAGES.items()):
        recipe = ROOT / relative
        assert recipe.is_file(), "%s is recorded as a recipe and is not a file" % relative
        body = recipe_body(relative)
        assert packages, "%s is recorded with no package" % relative
        for package in packages:
            assert package not in body, (
                "%s now installs %s, so it no longer lets that dependency float: remove this "
                "entry. A comment naming the package does not count -- comments are stripped "
                "before this check, because explaining why a dependency is left unpinned is "
                "exactly what a reader of this record would add." % (relative, package))
            assert package in moved_anywhere, (
                "%s is recorded as the unpinned dependency that moved, but no rebuild records it "
                "moving. Record the move, or drop the claim." % package)


def test_a_comparison_that_moved_nothing_still_accounts_for_the_package_count():
    """A version move is not the only thing a rebuild can do, and the record has to say so.

    ``VERSIONS_THAT_MOVED`` can only express that a version changed. Left on its own it reports a
    comparison in which twelve packages appeared as the empty set, which is indistinguishable from
    a comparison in which nothing happened -- and "a layer silently stopped being installed" is
    precisely the first of those two. So the counts are recorded as well, and they have to add up.
    """
    assert set(PACKAGES_THAT_CAME_AND_WENT) == REBUILT_ON_THE_RUNNER, (
        "rebuilt with no package accounting: %r; accounted for but not a rebuild here: %r"
        % (sorted(d[:12] for d in REBUILT_ON_THE_RUNNER - set(PACKAGES_THAT_CAME_AND_WENT)),
           sorted(d[:12] for d in set(PACKAGES_THAT_CAME_AND_WENT) - REBUILT_ON_THE_RUNNER)))
    for digest, row in sorted(PACKAGES_THAT_CAME_AND_WENT.items()):
        lost, gained, before, after = row
        assert before - len(lost) + len(gained) == after, (
            "%s...: %d packages before, %d after, %d lost and %d gained -- that does not add up, "
            "so either a name is missing from one of the two sets or a count is wrong. A package "
            "that stopped being installed must appear in `lost`; it cannot be left implicit."
            % (digest[:12], before, after, len(lost), len(gained)))
        moved = {name for name, _came_from, _went_to in VERSIONS_THAT_MOVED[digest]}
        assert not (moved & lost), (
            "%s...: %r are recorded as moving version and as lost. A version moved means the "
            "package is in both images." % (digest[:12], sorted(moved & lost)))
        assert not (moved & gained), (
            "%s...: %r are recorded as moving version and as gained. A version moved means the "
            "package is in both images; a package that is only in the new one was gained."
            % (digest[:12], sorted(moved & gained)))


def test_the_comparison_that_was_not_used_is_why_the_count_is_recorded():
    """The arms disagree, and the one that fails is a measurement rather than an invention.

    This is the comparison against tasr26's recorded predecessor. It is the shape the rule above
    exists for: nothing moved, and twelve packages appeared.
    """
    digest, lost, gained, before, after = THE_COMPARISON_NOT_USED
    assert digest in SUPERSEDED_SOLVERS_EVER
    assert digest not in REBUILT_ON_THE_RUNNER
    # It is a predecessor on record, and it is not the baseline anything was compared against --
    # which is the fact the whole correction was about.
    assert digest in {old for old, _new, _count in SOLVER_REPLACEMENTS.values()}
    assert digest not in set(COMPARED_AGAINST.values())
    # Through the move table alone, this comparison and "nothing happened" are the same answer.
    assert not lost
    assert len(gained) == 12
    assert before != after
    assert before - len(lost) + len(gained) == after
    # And this is the falsifier: with the sets emptied, as the move table alone would leave them,
    # the arithmetic refuses the row instead of accepting it.
    assert before - 0 + 0 != after, (
        "the counts no longer distinguish this comparison from one in which nothing changed, "
        "which is the only reason they are recorded")


def test_no_acceptance_configuration_leases_an_image_that_still_lacks_the_tools():
    """The partition says a rebuild must be classified. It does not say where a known-bad one
    may be used.

    Five solver images are recorded as still built on the runner without ssh, ssh-keygen or
    rsync. They were left for after the acceptance set, which is only safe while the acceptance
    set does not reach them. That is true today and nothing says it has to stay true, so this
    says it.
    """
    listing = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z", "examples"],
                             capture_output=True, text=True, check=True)
    files = sorted(filter(None, listing.stdout.split("\0")))
    # The whole path, not the basename: a configuration can be marked as part of an acceptance
    # run by the directory holding it, and fourteen of these are. Matching the basename alone
    # read seventeen files where the count was measured over thirty-one, which the floor caught.
    acceptance = [name for name in files if "accept" in name or "smoke" in name]
    assert len(acceptance) >= ACCEPTANCE_CONFIGURATIONS, (
        "%d configurations look like acceptance or smoke runs, fewer than the %d this was "
        "measured against: a filter that stops matching must fail here rather than pass by "
        "reading nothing" % (len(acceptance), ACCEPTANCE_CONFIGURATIONS))
    offending = {}
    for relative in acceptance:
        body = (ROOT / relative).read_text(encoding="utf-8", errors="replace")
        for digest in STILL_BUILT_WITHOUT_THE_TOOLS:
            if digest in body:
                offending.setdefault(digest[:12], []).append(relative)
    assert not offending, (
        "an acceptance or smoke configuration leases an image that cannot exec ssh: %r. Either "
        "rebuild that image on the runner carrying the tools layer and move it out of "
        "STILL_BUILT_WITHOUT_THE_TOOLS, or take it out of the run." % offending)
