"""A split whose tasks download cannot be set up in a unit with no egress.

Measured on 2026-11-19 by the 0-card overhead probe: the third and fourth tasks
of the practice split each spent 1600 s and ended at task_setup_failed. Both
declare a ``download`` setup action, and these profiles are configured with no
egress, so the setup had nowhere to download from.

Counted from the task files afterwards: four of the ten practice tasks and ten
of the thirty held-out ones declare a download. Four of ten is above
``RoundValidity``'s error ceiling, so every gate round of a run configured this
way would be invalid and nothing could ever be promoted -- after paying the
setup bound four times a round for it. The profiles exclude tasks that need a
proxy, a fixed IP or a credentialed login; they never excluded this.

So it is refused at preparation, where the answer is already in the task files
and the configuration, rather than discovered an hour into a round.
"""
import importlib

import pytest


def _module(name):
    package = "examples.task_packages.osworld_harness.adapters"
    return importlib.import_module(package + "." + name)


runner = _module("runner")


def spec(task_id, *kinds):
    return runner.TaskSpec(category="os", task_id=task_id, task_path="examples/" + task_id + ".json",
                           sha256="a" * 64, setup_kinds=tuple(sorted(kinds)))


PROXY = {"proxy": "http://proxy.invalid:3128"}


def egress(value=PROXY):
    from multivac_rsi.compute.egress import EgressProxy

    return EgressProxy.from_config(value)


def test_the_download_tasks_are_named():
    tasks = [spec("t1", "launch"), spec("t2", "download", "open"), spec("t3", "download")]
    assert runner.tasks_needing_egress(tasks) == ("t2", "t3")


def test_a_split_that_needs_no_egress_is_fine_without_it():
    tasks = [spec("t1", "launch"), spec("t2", "execute")]
    assert runner.assert_egress_for_tasks(tasks, None, split="gate") == 0


def test_a_split_that_downloads_is_refused_without_egress():
    tasks = [spec("t%d" % index, "download") for index in range(4)]
    tasks += [spec("u%d" % index, "launch") for index in range(6)]
    with pytest.raises(ValueError, match="4 of 10 tasks whose upstream setup downloads"):
        runner.assert_egress_for_tasks(tasks, None, split="practice_n1_v1")


def test_the_same_split_is_accepted_with_egress():
    tasks = [spec("t1", "download"), spec("t2", "launch")]
    assert runner.assert_egress_for_tasks(tasks, egress(), split="gate") == 1


def test_the_refusal_says_what_to_do_about_it():
    with pytest.raises(ValueError, match="Configure egress"):
        runner.assert_egress_for_tasks([spec("t1", "download")], None, split="gate")


def test_a_tasks_setup_kinds_are_read_from_its_own_file(tmp_path):
    """Read at preparation from the pinned file, not declared in the profile."""
    import hashlib
    import json

    source = tmp_path / "osworld"
    directory = source / "evaluation_examples/examples/os"
    directory.mkdir(parents=True)
    body = json.dumps({"id": "t1", "instruction": "do the thing",
                       "config": [{"type": "download", "parameters": {}},
                                  {"type": "open", "parameters": {}},
                                  {"type": "download", "parameters": {}}],
                       "evaluator": {"func": "check"}}).encode("utf-8")
    (directory / "t1.json").write_bytes(body)
    entry = {"category": "os", "task_id": "t1",
             "task_path": "evaluation_examples/examples/os/t1.json",
             "sha256": hashlib.sha256(body).hexdigest()}
    task = runner.parse_task(source, entry)
    # Sorted and deduplicated: two downloads are one kind.
    assert task.setup_kinds == ("download", "open")
    assert runner.tasks_needing_egress([task]) == ("t1",)


def test_the_two_27b_profiles_are_the_ones_this_was_measured_on():
    """The counts in this file's own docstring, recomputed from the pinned files.

    The upstream tree is wherever this deployment staged it, so the path comes
    from the environment: no checkout file may carry a site path.
    """
    import json
    import os
    from pathlib import Path

    package = Path(__file__).resolve().parents[1] / "examples/task_packages/osworld_harness"
    staged = os.environ.get("RSI_OSWORLD_SOURCE")
    if not staged:
        pytest.skip("set RSI_OSWORLD_SOURCE to the staged upstream tree to recount")
    source = Path(staged)
    if not (source / "evaluation_examples").is_dir():
        pytest.skip("RSI_OSWORLD_SOURCE does not hold the upstream tree")
    counts = {}
    for name, split in (("profile_practice_n1_v1.json", "practice"),
                        ("profile_domains_n3_v1.json", "held_out")):
        profile = json.loads((package / "eval" / name).read_text(encoding="utf-8"))
        tasks = [runner.parse_task(source, entry) for entry in profile["selection"]]
        counts[split] = (len(runner.tasks_needing_egress(tasks)), len(tasks))
    assert counts == {"practice": (4, 10), "held_out": (10, 30)}


# --------------------- what the platform keeps direct, so a config need not say it
def test_the_defaults_keep_every_cluster_internal_destination_direct():
    """The four configs declare only the control host; this is why that is enough.

    A committed example may carry no literal address (tests/test_launch_example.py
    refuses one, and it cannot tell a standard range from a deployment's), so the
    ranges live in EgressProxy and the guarantee lives here. If a change to
    DEFAULT_NO_PROXY ever stopped covering one of these, model traffic and lease
    traffic would start going out through a shared HTTP proxy -- silently, and
    only on the deployment whose addresses fell out of the list.
    """
    proxy = egress()
    for host in ("127.0.0.1", "localhost",
                 # This cluster: 100.96.x is inside carrier-grade NAT, which is
                 # where every lease and the control host itself are.
                 "100.96.0.1", "100.127.255.254", "100.64.0.0",
                 "10.1.2.3", "172.16.0.9", "172.31.255.1", "192.168.1.1", "169.254.1.1"):
        assert proxy.covers(host), host
    for name in ("vllm.default.svc", "worker.cluster.local", "box.local"):
        assert proxy.covers(name), name


def test_a_public_destination_is_not_kept_direct():
    """Otherwise the proxy would be declared and never used, which is the other failure."""
    proxy = egress()
    for host in ("huggingface.co", "8.8.8.8", "203.0.113.9"):
        assert not proxy.covers(host), host


def test_the_two_27b_configs_declare_the_proxy_as_a_site_value_only():
    """No address in a tracked file, and nothing but the control host beside it."""
    import json
    from pathlib import Path

    for name in ("self_osworld_weights_27b.json", "self_osworld_harness_27b.json",
                 "self_osworld_harness_smoke.json", "self_outer_osworld_harness_smoke.json"):
        path = Path(__file__).resolve().parents[1] / "examples/run_configs" / name
        options = json.loads(path.read_text(encoding="utf-8"))["task_setup"]["options"]
        declared = options["evaluation"]["options"]["egress"]
        assert declared["proxy"] == "{site:egress_proxy}", name
        assert declared["no_proxy"] == ["{site:control_host}"], name
