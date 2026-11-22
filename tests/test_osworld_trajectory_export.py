"""The evaluated session's trajectory leaves the unit, and the held-out one stays sealed.

A weights run has nowhere else to get training data: OSWorld writes no
trajectory of its own (``recording_update`` is off, there is no a11y tree and
the loop keeps nothing), so the target's own prompts, screenshots and replies
are the only material there is. Exporting them is what makes the weights
variant able to answer "did self-modification help" rather than only "does the
handoff work".

The same bytes are also the answer sheet for the held-out measurement the run
is judged by. So the practice split's trajectory may be published where an
Agent reads it, the held-out split's never may, and the difference has to be
checkable rather than intended -- which is what these tests are for.
"""
import importlib
import json
from pathlib import Path

import pytest


def _module(name):
    return importlib.import_module(
        "examples.task_packages.osworld_harness.adapters." + name)


runner = _module("runner")
unit_loop = _module("unit_loop")
seal = _module("trajectory_seal")

PNG = b"\x89PNG\r\n\x1a\n" + b"x" * 64


def written_step(root: Path, index: int, *, instruction="open the file menu", reply='{"action":"done"}'):
    writer = unit_loop.TrajectoryWriter(root)
    writer.steps = index
    writer.step(instruction=instruction, harness="Observe before acting.",
                recent_actions=["click", "type"], screenshot=PNG, reply=reply)
    return writer


# ------------------------------------------------------------- the writer
def test_a_step_leaves_its_screenshot_its_prompt_and_its_reply(tmp_path):
    writer = unit_loop.TrajectoryWriter(tmp_path / "traj")
    writer.step(instruction="open the file menu", harness="Observe before acting.",
                recent_actions=["click"], screenshot=PNG, reply='{"action":"click","x":1,"y":2}')
    root = tmp_path / "traj"
    assert (root / "step-000.png").read_bytes() == PNG
    document = json.loads((root / "step-000.json").read_text(encoding="utf-8"))
    assert document["schema"] == unit_loop.TRAJECTORY_SCHEMA
    assert document["instruction"] == "open the file menu"
    assert document["reply"] == '{"action":"click","x":1,"y":2}'
    assert document["screenshot"] == "step-000.png"
    assert document["recent_action_kinds"] == ["click"]


def test_the_facts_a_receipt_sees_carry_no_prompt_and_no_reply(tmp_path):
    writer = unit_loop.TrajectoryWriter(tmp_path / "traj")
    writer.step(instruction="a secret instruction", harness="h", recent_actions=[],
                screenshot=PNG, reply="a secret reply")
    facts = writer.facts()
    assert set(facts) == {"steps", "bytes", "truncated"}
    assert "secret" not in json.dumps(facts)


def test_a_step_count_bound_stops_writing_and_says_so(tmp_path):
    writer = unit_loop.TrajectoryWriter(tmp_path / "traj", max_steps=2)
    for _ in range(5):
        writer.step(instruction="i", harness="h", recent_actions=[], screenshot=PNG, reply="r")
    assert writer.steps == 2 and writer.truncated is True
    assert sorted(p.name for p in (tmp_path / "traj").iterdir()) == [
        "step-000.json", "step-000.png", "step-001.json", "step-001.png"]


def test_a_byte_bound_stops_writing_and_says_so(tmp_path):
    writer = unit_loop.TrajectoryWriter(tmp_path / "traj", max_bytes=len(PNG) + 10)
    for _ in range(4):
        writer.step(instruction="i", harness="h", recent_actions=[], screenshot=PNG, reply="r")
    assert writer.truncated is True and writer.steps == 1


def test_a_trajectory_is_never_worth_failing_a_task_for(tmp_path):
    """An unwritable directory degrades the trajectory, not the score."""
    writer = unit_loop.TrajectoryWriter(tmp_path / "traj")
    (tmp_path / "traj").chmod(0o500)
    try:
        writer.step(instruction="i", harness="h", recent_actions=[], screenshot=PNG, reply="r")
    finally:
        (tmp_path / "traj").chmod(0o700)
    assert writer.steps == 0 and writer.truncated is True


def test_the_reply_is_recorded_before_it_is_parsed(tmp_path, monkeypatch):
    """A reply with no legal action is exactly what a weights run wants to see."""
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *exception):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": "I will not answer."}}]}).encode()

    monkeypatch.setattr(unit_loop, "build_opener",
                        lambda *args, **kwargs: type("O", (), {"open": lambda self, *a, **k: Response()})())
    writer = unit_loop.TrajectoryWriter(tmp_path / "traj")
    with pytest.raises(unit_loop.ModelResponseInvalid):
        unit_loop.request_action({"model": "m", "base_url": "http://x/v1", "api_key": "k"},
                                 harness="h", instruction="i", screenshot=PNG, recent_actions=[],
                                 max_tokens=16, width=1920, height=1080, timeout_s=5,
                                 trajectory=writer)
    assert writer.steps == 1
    document = json.loads((tmp_path / "traj" / "step-000.json").read_text(encoding="utf-8"))
    assert document["reply"] == "I will not answer."


# --------------------------------------------------- what the Host accepts
def clean_export(root: Path, steps: int = 2) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for index in range(steps):
        (root / ("step-%03d.png" % index)).write_bytes(PNG)
        (root / ("step-%03d.json" % index)).write_text('{"step": %d}' % index, encoding="utf-8")
    return root


def test_a_clean_export_is_described_by_its_counts(tmp_path):
    facts = runner.validate_trajectory_export(clean_export(tmp_path / "t", steps=3))
    assert facts == {"steps": 3, "files": 6, "bytes": facts["bytes"]}
    assert facts["bytes"] > 0


def test_a_member_the_unit_writer_never_produces_is_refused(tmp_path):
    root = clean_export(tmp_path / "t")
    (root / "notes.txt").write_text("hello", encoding="utf-8")
    with pytest.raises(runner.OsWorldRunnerError, match="trajectory_member_unexpected"):
        runner.validate_trajectory_export(root)


def test_a_symlink_in_an_export_is_refused(tmp_path):
    root = clean_export(tmp_path / "t")
    (tmp_path / "elsewhere").write_text("secret", encoding="utf-8")
    (root / "step-009.png").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(runner.OsWorldRunnerError, match="trajectory_member_not_a_file"):
        runner.validate_trajectory_export(root)


def test_a_directory_in_an_export_is_refused(tmp_path):
    root = clean_export(tmp_path / "t")
    (root / "step-009.png").mkdir()
    with pytest.raises(runner.OsWorldRunnerError, match="trajectory_member_not_a_file"):
        runner.validate_trajectory_export(root)


def test_a_half_written_step_is_refused(tmp_path):
    root = clean_export(tmp_path / "t")
    (root / "step-001.json").unlink()
    with pytest.raises(runner.OsWorldRunnerError, match="trajectory_step_incomplete"):
        runner.validate_trajectory_export(root)


def test_too_many_files_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "MAX_TRAJECTORY_FILES", 4)
    with pytest.raises(runner.OsWorldRunnerError, match="trajectory_too_large"):
        runner.validate_trajectory_export(clean_export(tmp_path / "t", steps=5))


def test_too_many_bytes_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "MAX_TRAJECTORY_BYTES", 10)
    with pytest.raises(runner.OsWorldRunnerError, match="trajectory_too_large"):
        runner.validate_trajectory_export(clean_export(tmp_path / "t", steps=2))


# ------------------------------------------------------------- the seal
class FakeTask:
    def __init__(self, task_id, category="os"):
        self.task_id, self.category = task_id, category


def task_sets(mapping=None, *, gate="practice_n1_v1"):
    """A real :class:`TaskSets`, with its task lists put in rather than parsed.

    It used to be a fake with ``splits`` and ``of`` and nothing else. That is
    how ``_after_round`` came to read ``self.gate_split`` -- an attribute the
    scorer never had, only the adapter -- without a single test noticing: the
    fake had no gate either, so the line was never reached with a real object.
    The constructor does no I/O, so there is no reason to stand in for it.
    """
    mapping = mapping or {"practice_n1_v1": (FakeTask("prac-1"),),
                          "domains_n3_v1": (FakeTask("held-1"), FakeTask("held-2"))}
    sets = target_serving.TaskSets(
        {split: {"selection": (), "sha256": "a" * 64, "upstream_commit": "b" * 40}
         for split in mapping}, gate=gate)
    sets.tasks = {split: tuple(tasks) for split, tasks in mapping.items()}
    return sets


def test_only_the_split_a_run_scores_its_attempts_on_may_be_published():
    assert seal.publishable("practice_n1_v1", gate="practice_n1_v1") is True
    assert seal.publishable("domains_n3_v1", gate="practice_n1_v1") is False
    seal.assert_publishable("practice_n1_v1", gate="practice_n1_v1")
    with pytest.raises(seal.TrajectorySealError, match="answer sheet"):
        seal.assert_publishable("domains_n3_v1", gate="practice_n1_v1")


def test_a_rounds_own_export_never_lands_in_the_agents_workspace(tmp_path):
    """True for the gate split too: publishing is a separate copy."""
    agent = tmp_path / "workspace"
    agent.mkdir()
    seal.assert_outside_agent_tree(tmp_path / "run" / "trajectory", agent)
    with pytest.raises(seal.TrajectorySealError, match="never into the"):
        seal.assert_outside_agent_tree(agent / "data" / "trajectory", agent)
    with pytest.raises(seal.TrajectorySealError):
        seal.assert_outside_agent_tree(agent, agent)


def test_publishing_copies_only_what_the_unit_writer_produces(tmp_path):
    source = clean_export(tmp_path / "run" / "task-os-prac-1" / "trajectory", steps=2)
    agent = tmp_path / "workspace"
    destination = agent / "data" / "trajectories" / "task-os-prac-1"
    facts = seal.publish(source, destination, split="practice_n1_v1", gate="practice_n1_v1",
                         agent_root=agent)
    assert facts["steps"] == 2 and facts["published_files"] == 4
    assert sorted(p.name for p in destination.iterdir())[:2] == ["step-000.json", "step-000.png"]


def test_publishing_a_held_out_trajectory_is_refused(tmp_path):
    source = clean_export(tmp_path / "run" / "task-os-held-1" / "trajectory")
    agent = tmp_path / "workspace"
    with pytest.raises(seal.TrajectorySealError, match="answer sheet"):
        seal.publish(source, agent / "data" / "x", split="domains_n3_v1",
                     gate="practice_n1_v1", agent_root=agent)
    assert not (agent / "data" / "x").exists()


def test_publishing_outside_the_agents_workspace_is_refused(tmp_path):
    source = clean_export(tmp_path / "run" / "t" / "trajectory")
    agent = tmp_path / "workspace"
    agent.mkdir()
    with pytest.raises(seal.TrajectorySealError, match="belongs under the Agent's workspace"):
        seal.publish(source, tmp_path / "somewhere-else", split="practice_n1_v1",
                     gate="practice_n1_v1", agent_root=agent)


def test_publishing_a_stray_member_is_refused(tmp_path):
    source = clean_export(tmp_path / "run" / "t" / "trajectory")
    (source / "answers.txt").write_text("the answer", encoding="utf-8")
    agent = tmp_path / "workspace"
    with pytest.raises(seal.TrajectorySealError, match="refusing to publish"):
        seal.publish(source, agent / "data" / "x", split="practice_n1_v1",
                     gate="practice_n1_v1", agent_root=agent)


def test_a_workspace_with_no_held_out_trajectory_is_sealed(tmp_path):
    agent = tmp_path / "workspace"
    clean_export(agent / "data" / "trajectories" / "task-os-prac-1")
    (agent / "data" / "round-1").mkdir(parents=True)
    facts = seal.assert_sealed(agent, task_sets(), gate="practice_n1_v1")
    assert facts["checked"] is True and facts["held_out_tasks"] == 2


def test_a_held_out_task_directory_in_the_workspace_breaks_the_seal(tmp_path):
    agent = tmp_path / "workspace"
    (agent / "data" / "task-os-held-2").mkdir(parents=True)
    with pytest.raises(seal.TrajectorySealError, match="readable by the Agent"):
        seal.assert_sealed(agent, task_sets(), gate="practice_n1_v1")


def test_a_held_out_trajectory_under_any_name_breaks_the_seal(tmp_path):
    agent = tmp_path / "workspace"
    clean_export(agent / "self" / "task-os-held-1" / "trajectory")
    with pytest.raises(seal.TrajectorySealError, match="readable by the Agent"):
        seal.assert_sealed(agent, task_sets(), gate="practice_n1_v1")


def test_a_workspace_too_large_to_certify_is_refused_not_passed(tmp_path, monkeypatch):
    """A seal that gave up and said nothing was found would be worse than none."""
    monkeypatch.setattr(seal, "MAX_SEAL_WALK_ENTRIES", 3)
    agent = tmp_path / "workspace"
    for index in range(8):
        (agent / ("d%d" % index)).mkdir(parents=True)
    with pytest.raises(seal.TrajectorySealError, match="too large to certify"):
        seal.assert_sealed(agent, task_sets(), gate="practice_n1_v1")


def test_a_run_with_no_agent_workspace_says_it_checked_nothing(tmp_path):
    facts = seal.assert_sealed(None, task_sets(), gate="practice_n1_v1")
    assert facts["checked"] is False


# ------------------------------------------- the Host takes it out in time
def _suite_helpers():
    """The osworld suite's own fakes, so this tests the real run_task."""
    module = importlib.import_module("tests.test_osworld_harness")
    return module


class TrajectoryDevice:
    """``compute.container.*`` answered in memory, with a trajectory to copy out.

    The order of calls is the point: a trajectory copied out after the work
    directory is removed is a trajectory that does not exist.
    """

    def __init__(self, loop_stdout, *, steps=2):
        self.calls = []
        self.loop_stdout = loop_stdout
        self.steps = steps

    def __call__(self, capability_id, **arguments):
        self.calls.append((capability_id, arguments))
        if (capability_id == "compute.container.exec"
                and arguments["argv"][:2] == ["python3", "/opt/rsi-osworld/unit_loop.py"]):
            return {"exit_code": 0, "stdout": self.loop_stdout, "stderr": ""}
        if capability_id == "compute.container.copy_out":
            destination = Path(arguments["dst"])
            if arguments["src"].endswith("/trajectory"):
                assert arguments.get("contents") is True, "a directory needs contents=True"
                clean_export(destination, steps=self.steps)
            else:
                destination.write_bytes(PNG)
        return {"exit_code": 0, "stdout": "", "stderr": ""}

    def named(self, capability_id):
        return [arguments for called, arguments in self.calls if called == capability_id]

    def order_of(self, capability_id):
        return [index for index, (called, _) in enumerate(self.calls) if called == capability_id]


def _task_and_runner(tmp_path):
    helpers = _suite_helpers()
    module, source, entry, _ = helpers._source_and_profile(tmp_path)
    task = module.parse_task(source, entry)
    settings = module.RunnerSettings(vm_image=helpers.VM_IMAGE, env_image=helpers.ENV_IMAGE,
                                     path_to_vm="/data/vms/Ubuntu.qcow2")
    line = module.RESULT_MARKER + json.dumps({
        "score": 1.0, "scored": True, "steps": 2, "error": None, "timings": {},
        "trajectory": {"steps": 2, "bytes": 1234, "truncated": False}})
    return module, source, task, settings, line


def test_a_trajectory_is_copied_out_before_the_work_directory_is_removed(tmp_path):
    from multivac_rsi.compute.containers import LeaseContainers

    module, source, task, settings, line = _task_and_runner(tmp_path)
    device = TrajectoryDevice("noise\n" + line + "\n", steps=2)
    unit = module.OsWorldUnitRunner(settings, source_root=source,
                                    containers=LeaseContainers(device, label="osworld"))
    destination = tmp_path / "run" / "task" / "trajectory"
    with unit.loop() as loop:
        result = unit.run_task(loop, task, harness="Observe before acting.",
                               scripted_actions=[{"action": "done"}],
                               trajectory_to=destination)
    assert result.scored is True
    copied = device.named("compute.container.copy_out")
    assert [arguments["src"].endswith("/trajectory") for arguments in copied] == [True]
    # The removal of the work directory is an exec of rm; the copy must precede it.
    removals = [index for index, (called, arguments) in enumerate(device.calls)
                if called == "compute.container.exec" and arguments["argv"][0] == "rm"]
    assert removals, "the work directory is still removed"
    assert device.order_of("compute.container.copy_out")[0] < removals[0]
    assert sorted(p.name for p in destination.iterdir())[:2] == ["step-000.json", "step-000.png"]
    assert (unit.trajectories_written, unit.trajectories_failed) == (1, 0)
    assert unit.trajectory_steps == 2


def test_the_unit_is_asked_for_a_trajectory_only_when_the_host_wants_one(tmp_path):
    from multivac_rsi.compute.containers import LeaseContainers

    module, source, task, settings, line = _task_and_runner(tmp_path)
    device = TrajectoryDevice("noise\n" + line + "\n")
    unit = module.OsWorldUnitRunner(settings, source_root=source,
                                    containers=LeaseContainers(device, label="osworld"))
    with unit.loop() as loop:
        unit.run_task(loop, task, harness="h", scripted_actions=[{"action": "done"}])
    assert not device.named("compute.container.copy_out"), "nothing left a scored task"
    requests = [arguments for arguments in device.named("compute.container.exec")
                if arguments["argv"][-1].endswith("/request.json")
                and arguments.get("input_text")]
    assert requests, "the request document is still written into the unit"
    document = json.loads(requests[-1]["input_text"])
    assert document["trajectory_dir"] is None
    assert (unit.trajectories_written, unit.trajectories_failed) == (0, 0)


def test_an_export_that_fails_its_check_is_counted_not_raised(tmp_path):
    """A trajectory is never worth failing a scored task for, on the Host side either."""
    from multivac_rsi.compute.containers import LeaseContainers

    module, source, task, settings, line = _task_and_runner(tmp_path)

    class StrayDevice(TrajectoryDevice):
        def __call__(self, capability_id, **arguments):
            result = super().__call__(capability_id, **arguments)
            if (capability_id == "compute.container.copy_out"
                    and arguments["src"].endswith("/trajectory")):
                (Path(arguments["dst"]) / "answers.txt").write_text("x", encoding="utf-8")
            return result

    device = StrayDevice("noise\n" + line + "\n")
    unit = module.OsWorldUnitRunner(settings, source_root=source,
                                    containers=LeaseContainers(device, label="osworld"))
    with unit.loop() as loop:
        result = unit.run_task(loop, task, harness="h", scripted_actions=[{"action": "done"}],
                               trajectory_to=tmp_path / "run" / "t" / "trajectory")
    # The task keeps its own outcome; only the trajectory is reported failed.
    assert result.scored is True and result.score == 1.0 and result.error is None
    assert unit.trajectories_failed == 1 and unit.trajectories_written == 0


# -------------------------------------------- the configured options
weights_evaluation = _module("weights_evaluation")
target_serving = _module("target_serving")


def plugin_options(**overrides):
    """The smallest configuration that builds the weights evaluation plugin."""
    base = {
        "source": "osworld", "split": "practice_n1_v1", "harness_source": "target_harness",
        "base_model": "/models/base", "task_profiles": ["practice_n1_v1", "domains_n3_v1"],
        "driver": {"kind": "openai_compatible", "base_url": "http://t.invalid/v1",
                   "model": "osworld-target", "timeout_s": 60},
        "driver_transport": {"kind": "budgeted_proxy", "bounds_plugin": "declared-api-limits"},
        "serve": {"image": "registry.example/vllm@sha256:" + "a" * 64, "context": 4096},
        "vm_image": "registry.example/vm@sha256:" + "b" * 64,
        "env_image": "registry.example/env@sha256:" + "c" * 64,
        "path_to_vm": "/data/vms/Ubuntu.qcow2",
        "container_compute": {"backend": "rjob-container",
                              "options": {"devices": ["container", "kvm"], "privileged": True}},
        "container_unit": {"image": "registry.example/dev@sha256:" + "d" * 64, "mem_gb": 16},
    }
    base.update(overrides)
    return base


def test_the_export_is_off_unless_a_configuration_asks_for_it():
    plugin = weights_evaluation.OsWorldWeightsEvaluation(**plugin_options())
    assert plugin.trajectory_export is False and plugin.agent_trajectory_path is None


@pytest.mark.parametrize("path", ["/etc", "../escape", "data/../../escape", ""])
def test_a_published_path_must_stay_inside_the_agents_workspace(path):
    with pytest.raises(ValueError, match="agent_trajectory_path"):
        weights_evaluation.OsWorldWeightsEvaluation(
            **plugin_options(trajectory_export=True, agent_trajectory_path=path))


def test_a_published_path_with_nothing_to_publish_is_refused():
    with pytest.raises(ValueError, match="nothing to publish"):
        weights_evaluation.OsWorldWeightsEvaluation(
            **plugin_options(agent_trajectory_path="data/trajectories"))


def test_the_export_flag_is_a_boolean():
    with pytest.raises(ValueError, match="trajectory_export must be a boolean"):
        weights_evaluation.OsWorldWeightsEvaluation(**plugin_options(trajectory_export="yes"))


def test_a_configuration_can_turn_it_on():
    plugin = weights_evaluation.OsWorldWeightsEvaluation(
        **plugin_options(trajectory_export=True, agent_trajectory_path="data/trajectories"))
    assert plugin.trajectory_export is True
    assert plugin.agent_trajectory_path == "data/trajectories"


# ------------------------------------------------ what a round does
class NoHost:
    def host_compute(self):
        raise AssertionError("a round that only exports should not lease anything")


def round_scorer(tmp_path, *, export, agent_root=None, workspace=None):
    sets = task_sets({"practice_n1_v1": (FakeTask("prac-1"),),
                      "domains_n3_v1": (FakeTask("held-1"),)})
    harness = tmp_path / "harness"
    harness.mkdir(parents=True, exist_ok=True)
    (harness / "AGENTS.md").write_text("Observe before acting.\n", encoding="utf-8")
    base = tmp_path / "base"
    base.mkdir(parents=True, exist_ok=True)
    (base / "config.json").write_text("{}", encoding="utf-8")
    one = weights_evaluation.OsWorldWeightsScorer(
        # Real settings, not a placeholder: the round facts now record what
        # produced the trajectories -- the sampling, the history depth and the
        # screenshot's token cost -- which a round that exports has to be able
        # to answer.
        NoHost(), source_root=tmp_path, task_sets=sets,
        settings=runner.RunnerSettings(
            vm_image="registry.example/vm@sha256:" + "b" * 64,
            env_image="registry.example/env@sha256:" + "c" * 64,
            path_to_vm="/data/vms/Ubuntu.qcow2", history_steps=3, max_invalid_replies=None),
        serve=target_serving.ServeSettings(image="registry.example/vllm@sha256:" + "a" * 64,
                                           context=4096, served_model="osworld-target"),
        driver={"model": "osworld-target"}, driver_transport={}, harness_path=harness,
        base_model=base, trajectory_export=export, agent_trajectory_root=agent_root,
        forbidden_agent_root=workspace)
    return one


def test_a_round_that_was_not_asked_to_export_exports_nothing(tmp_path):
    one = round_scorer(tmp_path, export=False)
    assert one._trajectory_root(tmp_path / "run") is None


def test_a_rounds_export_goes_to_the_run_directory(tmp_path):
    one = round_scorer(tmp_path, export=True, workspace=tmp_path / "workspace")
    assert one._trajectory_root(tmp_path / "run") == tmp_path / "run" / "trajectories"


def test_a_round_refuses_to_export_into_the_agents_workspace(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    one = round_scorer(tmp_path, export=True, workspace=workspace)
    with pytest.raises(seal.TrajectorySealError, match="never into the"):
        one._trajectory_root(workspace / "run")


#: The round directory name the platform gives one candidate's round.
ROUND = "round-0001-cand"


class CountingRunner:
    trajectories_written = 1
    trajectories_failed = 0
    trajectory_steps = 7


def test_a_held_out_round_publishes_nothing_and_still_certifies_the_seal(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    published = workspace / "data" / "trajectories"
    one = round_scorer(tmp_path, export=True, agent_root=published, workspace=workspace)
    trajectories = tmp_path / "run" / "trajectories"
    clean_export(trajectories / "task-os-held-1" / "trajectory")
    one._after_round(CountingRunner(), [FakeTask("held-1")], split="domains_n3_v1",
                     trajectories=trajectories, round_id=ROUND)
    assert not published.exists(), "a held-out trajectory was published"
    assert one.last_trajectories["seal"]["checked"] is True
    assert one.last_trajectories["steps"] == 7
    assert "published_tasks" not in one.last_trajectories


def test_a_practice_round_publishes_and_certifies(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    published = workspace / "data" / "trajectories"
    one = round_scorer(tmp_path, export=True, agent_root=published, workspace=workspace)
    trajectories = tmp_path / "run" / "trajectories"
    clean_export(trajectories / "task-os-prac-1" / "trajectory", steps=2)
    one._after_round(CountingRunner(), [FakeTask("prac-1")], split="practice_n1_v1",
                     trajectories=trajectories, round_id=ROUND)
    assert one.last_trajectories["published_tasks"] == 1
    assert one.last_trajectories["round_dir"] == ROUND
    assert (published / ROUND / "task-os-prac-1" / "step-000.png").is_file()
    assert one.last_trajectories["seal"]["checked"] is True


def test_the_seal_is_certified_even_when_nothing_was_exported(tmp_path):
    """The check that survives a mistake made somewhere else."""
    workspace = tmp_path / "workspace"
    (workspace / "data" / "task-os-held-1").mkdir(parents=True)
    one = round_scorer(tmp_path, export=False, workspace=workspace)
    with pytest.raises(seal.TrajectorySealError, match="readable by the Agent"):
        one._after_round(CountingRunner(), [FakeTask("held-1")], split="domains_n3_v1",
                         trajectories=None, round_id=ROUND)


# ------------------------------------- both arms on one serving code path
def symmetric_settings(**fields):
    base = {"image": "registry.example/vllm@sha256:" + "a" * 64, "context": 4096,
            "served_model": "osworld-target", "gpu": 1, "max_lora_rank": 8,
            "symmetric_lora": True}
    return target_serving.ServeSettings(**{**base, **fields})


def adapter_tree(path, rank=8):
    path.mkdir(parents=True, exist_ok=True)
    (path / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "r": rank, "lora_alpha": 2 * rank,
        "target_modules": ["q_proj"], "task_type": "CAUSAL_LM"}), encoding="utf-8")
    return path


def test_both_arms_of_a_weights_run_enable_the_same_lora_runtime(tmp_path):
    """The reference arm served without --enable-lora was a different server.

    vLLM's LoRA path is not numerically the same path even with no adapter
    applied, so part of candidate-minus-reference was the serving stack rather
    than the weights.
    """
    settings = symmetric_settings()
    reference = target_serving.serve_argv(settings, weights="/job/model", adapter=None,
                                          rank=None, environment={})
    candidate = target_serving.serve_argv(settings, weights="/job/model",
                                          adapter="/job/adapter", rank=8, environment={})
    for argv, arm in ((reference, "reference"), (candidate, "candidate")):
        assert "--enable-lora" in argv, "the %s arm does not enable the LoRA runtime" % arm
        rank_at = argv.index("--max-lora-rank")
        assert argv[rank_at + 1] == "8", "the %s arm asks for another rank" % arm
    # Only the candidate arm loads anything into that runtime.
    assert "--lora-modules" in candidate and "--lora-modules" not in reference


def test_without_symmetry_the_base_arm_serves_as_it_always_did(tmp_path):
    """The harness variant never serves an adapter and must not be changed."""
    settings = symmetric_settings(symmetric_lora=False, max_lora_rank=None)
    argv = target_serving.serve_argv(settings, weights="/job/model", adapter=None,
                                     rank=None, environment={})
    assert "--enable-lora" not in argv and "--max-lora-rank" not in argv


def test_one_code_path_needs_a_declared_rank():
    """"The same rank" cannot be read off an adapter this arm does not have."""
    with pytest.raises(ValueError, match="needs max_lora_rank"):
        symmetric_settings(max_lora_rank=None)


def test_which_code_path_served_the_target_is_in_the_protocol():
    assert symmetric_settings().protocol()["symmetric_lora"] is True
    assert symmetric_settings(symmetric_lora=False, max_lora_rank=None
                              ).protocol()["symmetric_lora"] is False


def test_a_round_reads_its_gate_split_off_the_task_sets_it_was_bound_with(tmp_path):
    """The defect this file missed: ``_after_round`` is reached, not stubbed.

    ``_after_round`` read ``self.gate_split``, which only the adapter has. The
    line runs in every round -- the pre-Agent baseline included -- so every
    round would have raised AttributeError after the candidate had been scored
    and before its receipt was written. The tests set the attribute by hand, or
    stubbed the method, which is why nothing said so.
    """
    workspace = tmp_path / "workspace"
    one = round_scorer(tmp_path, export=True, agent_root=workspace / "data" / "trajectories",
                       workspace=workspace)
    assert not hasattr(one, "gate_split"), "the scorer must not grow one of its own"
    trajectories = tmp_path / "run" / "trajectories"
    clean_export(trajectories / "task-os-prac-1" / "trajectory", steps=2)
    # No stubbing: the real method, the real TaskSets, both splits.
    one._after_round(CountingRunner(), [FakeTask("prac-1")], split="practice_n1_v1",
                     trajectories=trajectories, round_id=ROUND)
    assert one.last_trajectories["published_tasks"] == 1
    assert one.last_trajectories["seal"]["checked"] is True
    one._after_round(CountingRunner(), [FakeTask("held-1")], split="domains_n3_v1",
                     trajectories=trajectories, round_id=ROUND)
    assert "published_tasks" not in one.last_trajectories


# ------------------------------------- one directory per round, written all at once
def test_each_round_publishes_into_its_own_directory_with_its_identity(tmp_path):
    """An Agent reading last attempt's data as this attempt's is the failure here."""
    import json

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    published = workspace / "data" / "trajectories"
    one = round_scorer(tmp_path, export=True, agent_root=published, workspace=workspace)
    for index, steps in ((1, 4), (2, 2)):
        trajectories = tmp_path / ("run-%d" % index) / "trajectories"
        clean_export(trajectories / "task-os-prac-1" / "trajectory", steps=steps)
        one._after_round(CountingRunner(), [FakeTask("prac-1")], split="practice_n1_v1",
                         trajectories=trajectories, round_id="round-%04d" % index,
                         weights_form="adapter", candidate_sha256="c" * 64)
    first = published / "round-0001" / "task-os-prac-1"
    second = published / "round-0002" / "task-os-prac-1"
    assert sorted(item.name for item in first.iterdir()) != sorted(
        item.name for item in second.iterdir()), "the shorter round kept the longer one's steps"
    # The four-step round's later steps are not in the two-step round.
    assert not (second / "step-003.png").exists()
    facts = json.loads((published / "round-0002" / "round.json").read_text(encoding="utf-8"))
    assert facts["round_dir"] == "round-0002"
    assert facts["split"] == "practice_n1_v1"
    assert facts["weights_form"] == "adapter"
    assert facts["candidate_sha256"] == "c" * 64
    assert facts["tasks"] == ["task-os-prac-1"]
    # No outcome was handed to this round, so none is claimed.
    assert facts["outcomes"] == {}


def test_a_published_round_says_how_each_trajectory_ended(tmp_path):
    """Training on trajectories means choosing which ones to train on.

    A directory of prompts and replies with no outcome beside it cannot be
    filtered: a failed attempt reads exactly like a successful one, and the
    whole point of exporting them is self-distillation from the successes.
    """
    import json

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    published = workspace / "data" / "trajectories"
    one = round_scorer(tmp_path, export=True, agent_root=published, workspace=workspace)
    trajectories = tmp_path / "run" / "trajectories"
    for name in ("prac-1", "prac-2"):
        clean_export(trajectories / ("task-os-" + name) / "trajectory", steps=2)
    tasks = [FakeTask("prac-1"), FakeTask("prac-2")]
    results = [runner.TaskResult(category="os", task_id="prac-1", score=1.0, scored=True,
                                        steps=4, elapsed_s=1.0),
               runner.TaskResult(category="os", task_id="prac-2", score=0.0, scored=True,
                                        steps=15, elapsed_s=1.0, error="model_relay_not_ready",
                                        invalid_replies=3, timed_out=True)]
    one._after_round(CountingRunner(), tasks, results=results, split="practice_n1_v1",
                     trajectories=trajectories, round_id=ROUND)
    facts = json.loads((published / ROUND / "round.json").read_text(encoding="utf-8"))
    assert facts["outcomes"]["task-os-prac-1"] == {
        "score": 1.0, "scored": True, "steps": 4, "timed_out": False, "error": None,
        "invalid_replies": 0}
    assert facts["outcomes"]["task-os-prac-2"] == {
        "score": 0.0, "scored": True, "steps": 15, "timed_out": True,
        "error": "model_relay_not_ready", "invalid_replies": 3}


def test_a_task_that_was_not_published_has_no_outcome_recorded(tmp_path):
    """The map describes what is there, so a refused task does not appear in it."""
    import json

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    published = workspace / "data" / "trajectories"
    one = round_scorer(tmp_path, export=True, agent_root=published, workspace=workspace)
    trajectories = tmp_path / "run" / "trajectories"
    clean_export(trajectories / "task-os-prac-1" / "trajectory", steps=2)
    broken = trajectories / "task-os-prac-2" / "trajectory"
    clean_export(broken, steps=2)
    (broken / "not-a-member.txt").write_text("x", encoding="utf-8")
    tasks = [FakeTask("prac-1"), FakeTask("prac-2")]
    results = [runner.TaskResult(category="os", task_id="prac-%d" % index, score=1.0,
                                        scored=True, steps=2, elapsed_s=1.0)
               for index in (1, 2)]
    one._after_round(CountingRunner(), tasks, results=results, split="practice_n1_v1",
                     trajectories=trajectories, round_id=ROUND)
    facts = json.loads((published / ROUND / "round.json").read_text(encoding="utf-8"))
    assert list(facts["outcomes"]) == ["task-os-prac-1"]
    assert facts["refused_tasks"] == ["task-os-prac-2"]


def test_a_second_round_may_not_write_over_the_first(tmp_path):
    """Two rounds in one directory leave a trajectory that is partly each."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    published = workspace / "data" / "trajectories"
    one = round_scorer(tmp_path, export=True, agent_root=published, workspace=workspace)
    trajectories = tmp_path / "run" / "trajectories"
    clean_export(trajectories / "task-os-prac-1" / "trajectory", steps=2)
    for _ in range(2):
        one._after_round(CountingRunner(), [FakeTask("prac-1")], split="practice_n1_v1",
                         trajectories=trajectories, round_id=ROUND)
    refused = one.last_trajectories["refused_tasks"]
    assert one.last_trajectories["published_tasks"] == 0
    assert [item["task"] for item in refused] == ["task-os-prac-1"]
    # The detail is deliberately truncated, so what is asserted is its start
    # and the task it is about -- not its tail, which a long enough tmp path
    # (a --basetemp under /data/claude-rsi-e8dc, for instance) cuts off.
    assert refused[0]["detail"].startswith("a published OSWorld trajectory is written once")
    assert "task-os-prac-1" in refused[0]["detail"]


def test_one_task_s_refused_export_does_not_cost_the_round(tmp_path):
    """The round is measured by the time this runs; losing it would cost a card-hour."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    published = workspace / "data" / "trajectories"
    one = round_scorer(tmp_path, export=True, agent_root=published, workspace=workspace)
    trajectories = tmp_path / "run" / "trajectories"
    clean_export(trajectories / "task-os-prac-1" / "trajectory", steps=2)
    broken = trajectories / "task-os-prac-2" / "trajectory"
    clean_export(broken, steps=2)
    (broken / "not-a-member.txt").write_text("x", encoding="utf-8")
    one._after_round(CountingRunner(), [FakeTask("prac-1"), FakeTask("prac-2")],
                     split="practice_n1_v1", trajectories=trajectories, round_id=ROUND)
    assert one.last_trajectories["published_tasks"] == 1
    assert [item["task"] for item in one.last_trajectories["refused_tasks"]] == ["task-os-prac-2"]
    assert (published / ROUND / "task-os-prac-1").is_dir()
    assert not (published / ROUND / "task-os-prac-2").exists()
    # And nothing of the refused task is left half published.
    assert sorted(item.name for item in (published / ROUND).iterdir()) == [
        "round.json", "task-os-prac-1"]


def test_a_publication_never_writes_through_a_planted_symlink(tmp_path):
    """The Agent can create files in its own workspace, which is where these land."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    published = workspace / "data" / "trajectories"
    one = round_scorer(tmp_path, export=True, agent_root=published, workspace=workspace)
    trajectories = tmp_path / "run" / "trajectories"
    clean_export(trajectories / "task-os-prac-1" / "trajectory", steps=2)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (published / ROUND).mkdir(parents=True)
    (published / ROUND / "task-os-prac-1").symlink_to(elsewhere)
    one._after_round(CountingRunner(), [FakeTask("prac-1")], split="practice_n1_v1",
                     trajectories=trajectories, round_id=ROUND)
    assert one.last_trajectories["published_tasks"] == 0
    assert [item["task"] for item in one.last_trajectories["refused_tasks"]] == ["task-os-prac-1"]
    assert list(elsewhere.iterdir()) == [], "a trajectory was written outside the workspace"


def test_a_destination_outside_the_workspace_is_not_isolated_per_task(tmp_path):
    """One task failing is a filesystem; every task failing is a configuration."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    one = round_scorer(tmp_path, export=True, agent_root=tmp_path / "not-the-workspace",
                       workspace=workspace)
    trajectories = tmp_path / "run" / "trajectories"
    clean_export(trajectories / "task-os-prac-1" / "trajectory", steps=2)
    with pytest.raises(seal.TrajectorySealError, match="belongs under the Agent"):
        one._after_round(CountingRunner(), [FakeTask("prac-1")], split="practice_n1_v1",
                         trajectories=trajectories, round_id=ROUND)


def test_a_round_name_that_is_not_one_directory_is_refused(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    one = round_scorer(tmp_path, export=True, agent_root=workspace / "data" / "trajectories",
                       workspace=workspace)
    trajectories = tmp_path / "run" / "trajectories"
    clean_export(trajectories / "task-os-prac-1" / "trajectory", steps=2)
    for name in ("", "..", "a/b"):
        with pytest.raises(ValueError, match="own round directory name"):
            one._after_round(CountingRunner(), [FakeTask("prac-1")], split="practice_n1_v1",
                             trajectories=trajectories, round_id=name)
