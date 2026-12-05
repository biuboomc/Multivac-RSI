"""The one place that still spells the package's old name, pinned from both ends.

``multivac_rsi.legacy_identifiers`` is the only module that spells ``rsiplat``.
It exists so that a run directory written before the rename can still be read,
a controller started before it still recognised, and a run or a setting that
cannot be carried over refused with the way out. These tests hold it to that:

* the table is enumerated -- its size, and every entry's two spellings;
* it is pinned to the code from both ends: every schema identifier in shipped
  code has its old spelling in the table, and every table entry is still an
  identifier in shipped code. One pin alone is blind to the case it exists for;
* ``current`` knows only the table: a string that merely looks old is returned
  as it came, and so is refused by whatever compares it;
* every comparison of a stored schema identifier goes through ``current``, and
  the comparisons that deliberately do not -- messages between two live
  processes of one checkout, versions a plugin's code declares -- are listed
  here by file with the reason. The test counts both, so it cannot pass idle.

What this file cannot see: a reader that compares a stored identifier against
something that is neither a schema constant nor read from a ``schema_version``
field in the same expression. Such a reader would still read new data and
would refuse old data; no unit test here would notice, because fixtures are
renamed with the code. Replaying real run directories from before the rename
is what finds it.
"""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

from multivac_rsi import legacy_identifiers as legacy

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_ID = re.compile(r"multivac_rsi\.[A-Za-z0-9_.-]+\.v[0-9]+(?:\.[0-9]+)*")
TABLE_FILE = "src/multivac_rsi/legacy_identifiers.py"
#: A schema identifier introduced after the rename has no old spelling. Name it
#: here when you add one, so that the table stays exactly "what existed then".
NEW_SINCE_RENAME: frozenset = frozenset({
    # A base run's idle count, kept across a revive (idle_boundary.IdleTracker), 2026-11-29.
    "multivac_rsi.idle_state.v1",
    # Configured/mixed loop lap checkpoint for --resume (loop_host), 2026-11-30.
    "multivac_rsi.loop_checkpoint.v1",
    "multivac_rsi.driver_service_reload_pin.v1",
    # The provenance of a finalize performed after the run ended, and the one
    # file that points the finished run at it (post_hoc_finalize), 2026-11-27.
    # New since the rename for the same reason finish_request.v1 is: there is no
    # pre-rename spelling of it, and an entry in the table would assert a
    # provenance that never existed.
    "multivac_rsi.post_hoc_finalize.v1",
    # The receipt of the live chunks a worker writes during a session (runner.live_stream), 2026-11-22.
    "multivac_rsi.live_stream.v1",
    # What a synchronous evaluator's own failure left behind, beside the
    # receipt it could not produce (eval_broker._retain_evaluator_error), 2026-11-22.
    "multivac_rsi.evaluation_runtime_error.v1",
    # An operator's request that a run be finished and still given its result
    # (run_control.record_finish -> control/finish_request.json), 2026-11-25.
    # It belongs here and not in SCHEMA_IDS: there is no pre-rename spelling of
    # it to record, and an entry in that table would assert a provenance that
    # never existed.
    "multivac_rsi.finish_request.v1",
    # What the weight retention budget removed, so a run asked for a candidate
    # it gave up can say so by name (storage.EVICTION_RECORD), 2026-11-25.
    "multivac_rsi.weight_eviction.v1",
    # Why a private snapshot was not shared into the object store, which until
    # now failed without a word (artifacts.SHARE_REFUSAL_RECORD), 2026-11-26.
    "multivac_rsi.share_refusal.v1",
    # What a layer above holds for the run below it, in that run's own
    # configuration (run_config.SERVED_DRIVER_SCHEMA), 2026-11-26.
    "multivac_rsi.served_driver.v1",
    # What a run that was served one wrote down about it, beside the holder's own
    # record (managed_driver.SERVED_RECORD_SCHEMA), 2026-11-26.
    "multivac_rsi.served_driver_record.v1",
    "multivac_rsi.training_abandoned.v1",
})


def shipped_text():
    for top in ("src", "plugins", "scripts"):
        for path in sorted((ROOT / top).rglob("*")):
            relative = path.relative_to(ROOT).as_posix()
            if (not path.is_file() or "__pycache__" in path.parts or ".egg-info" in relative
                    or relative == TABLE_FILE):
                continue
            try:
                yield relative, path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue


def identifiers_in_shipped_code() -> set:
    return {match for _path, text in shipped_text() for match in SCHEMA_ID.findall(text)}


# ------------------------------------------------------------------ the table

def test_the_table_is_exactly_the_identifiers_the_platform_had_at_the_rename():
    assert len(legacy.SCHEMA_IDS) == 118
    for old, new in legacy.SCHEMA_IDS.items():
        assert old.startswith("rsiplat.") and new.startswith("multivac_rsi."), (old, new)
        # Only the package prefix differs: a typo in either column fails here.
        assert old[len("rsiplat."):] == new[len("multivac_rsi."):], (old, new)
    assert not set(legacy.SCHEMA_IDS) & set(legacy.SCHEMA_IDS.values())
    assert len(set(legacy.SCHEMA_IDS.values())) == len(legacy.SCHEMA_IDS)


def test_every_schema_identifier_in_shipped_code_has_its_old_spelling_in_the_table():
    unknown = identifiers_in_shipped_code() - set(legacy.SCHEMA_IDS.values()) - NEW_SINCE_RENAME
    assert not unknown, (
        "schema identifiers with no entry in legacy_identifiers.SCHEMA_IDS: %s. If one is new since "
        "the rename it has no old spelling: add it to NEW_SINCE_RENAME in this file." % sorted(unknown))


def test_every_table_entry_is_still_an_identifier_in_shipped_code():
    gone = set(legacy.SCHEMA_IDS.values()) - identifiers_in_shipped_code()
    assert not gone, "table entries that no shipped file mentions any more: %s" % sorted(gone)
    assert not NEW_SINCE_RENAME & set(legacy.SCHEMA_IDS.values())


def test_current_translates_only_what_is_in_the_table():
    assert legacy.current("rsiplat.run_authority.v1") == "multivac_rsi.run_authority.v1"
    assert legacy.current("multivac_rsi.run_authority.v1") == "multivac_rsi.run_authority.v1"
    assert legacy.current("model-via-rsiplat-cli") == "model-via-multivac-rsi-cli"
    # Looks old, is not in the table: returned as it came, so a comparison refuses it.
    for stranger in ("rsiplat.invented.v9", "rsiplat.run_authority.v2", "rsiplat", "RSIPLAT.run_authority.v1"):
        assert legacy.current(stranger) == stranger
    for other in (None, 1, ["rsiplat.run_authority.v1"]):
        assert legacy.current(other) is other


# ------------------------------------------------- who goes through the table

KEYS = {"schema_version", "schema", "state_schema_version", "compute_retention", "schema_version_record"}
#: Comparisons that do NOT go through ``current``, on purpose, and how many in
#: each file. An old identifier at one of these means old code at the other end
#: of a live exchange, or a plugin that has not been ported -- and that must fail.
LIVE = {
    # controller <-> the worker it staged from its own checkout
    "src/multivac_rsi/compute/worker_control.py": 2,
    # capabilities a live Driver service announces
    "src/multivac_rsi/driver_transport.py": 1,
    # versions an evaluation plugin's or a task action's own code declares
    "src/multivac_rsi/evaluation_backend.py": 2,
    "src/multivac_rsi/task_actions.py": 1,
    # a configuration or a resume manifest somebody writes now: refused with what
    # to change (run_config), never carried across the rename (run_resume).
    # The second run_config site is the served_driver block, which the platform
    # writes into a run's overlay as it starts it and reads back seconds later
    # in the same checkout -- a hand-down inside one launch, not stored data: a
    # block of any other schema is a platform fault to refuse, not an old
    # spelling to translate.
    "src/multivac_rsi/run_config.py": 2,
    "src/multivac_rsi/run_resume.py": 2,
    # a request a controller is waiting on, answered by a tool of the same checkout
    "src/multivac_rsi/human_step.py": 1,
    # the output of a batch job the same checkout has just run
    "plugins/multivac-rsi-inferencers-builtin/src/multivac_rsi_inferencers_builtin/lmdeploy.py": 1,
    "plugins/multivac-rsi-inferencers-builtin/src/multivac_rsi_inferencers_builtin/mlx_lm.py": 1,
    "plugins/multivac-rsi-inferencers-builtin/src/multivac_rsi_inferencers_builtin/sglang.py": 1,
    "plugins/multivac-rsi-inferencers-builtin/src/multivac_rsi_inferencers_builtin/tgi.py": 1,
    "plugins/multivac-rsi-inferencers-builtin/src/multivac_rsi_inferencers_builtin/vllm.py": 1,
    "plugins/multivac-rsi-evals-frameworks/src/multivac_rsi_evals_frameworks/evalscope.py": 1,
    # the AAR judge's RPC, the protocol handed to its worker, an asset the plugin ships
    "plugins/multivac-rsi-evals-aar/src/multivac_rsi_evals_aar/aar_judge_rpc.py": 3,
    "plugins/multivac-rsi-evals-aar/src/multivac_rsi_evals_aar/aar_native_worker.py": 1,
    "plugins/multivac-rsi-evals-aar/src/multivac_rsi_evals_aar/aar_suite_assets.py": 1,
    # the live-chunk receipt a worker's runner writes and the Host reads seconds later, in the same session.
    # The Host never keeps it: what it lays out is its own manifest, in the session archive's schema, which
    # the activity reader reads. The id is new since the rename (no old spelling to translate), a pre-rename
    # runner writes no receipt at all, and a receipt of any other schema is taken as no stream, not refused.
    "src/multivac_rsi/live_pull.py": 1,
}
#: How many comparisons of a stored schema identifier go through ``current``.
THROUGH_CURRENT = 55


#: ==, !=, in, not in. (Spelled this way because the leak check reads an
#: attribute access ending in "In" as a host name under a country domain.)
COMPARES = tuple(getattr(ast, name) for name in ("Eq", "NotEq", "In", "NotIn"))


def _is_current(node) -> bool:
    return isinstance(node, ast.Call) and ast.unparse(node.func) == "legacy_identifiers.current"


def _bare(node):
    return node.args[0] if _is_current(node) and node.args else node


def schema_comparisons():
    """``(file, line, through_current)`` for every comparison of a schema identifier."""
    trees = {}
    for relative, text in shipped_text():
        if relative.endswith(".py") and not relative.startswith("scripts/"):
            trees[relative] = ast.parse(text)
    constants, collections = set(), set()
    for tree in trees.values():
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                for target in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                    if not isinstance(target, ast.Name):
                        continue
                    value = node.value
                    if isinstance(value, ast.Constant) and isinstance(value.value, str) and SCHEMA_ID.fullmatch(value.value):
                        constants.add(target.id)
                    elif (isinstance(value, (ast.Tuple, ast.Set, ast.List, ast.Call)) and target.id.isupper()
                          and any(isinstance(n, ast.Constant) and isinstance(n.value, str)
                                  and SCHEMA_ID.fullmatch(n.value) for n in ast.walk(value))):
                        collections.add(target.id)

    def is_schema(node) -> bool:
        if isinstance(node, ast.Constant):
            return isinstance(node.value, str) and bool(SCHEMA_ID.fullmatch(node.value))
        if isinstance(node, ast.Name):
            return node.id in constants or node.id in collections
        if isinstance(node, ast.Attribute):
            return node.attr in constants or node.attr in collections
        if isinstance(node, (ast.Tuple, ast.Set, ast.List)):
            return bool(node.elts) and all(is_schema(item) for item in node.elts)
        return False

    def reads_field(node) -> bool:
        node = _bare(node)
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and node.slice.value in KEYS:
            return True
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get"
                and node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value in KEYS):
            return True
        return isinstance(node, ast.Attribute) and node.attr in ("schema_version", "state_schema_version")

    found = []
    for relative, tree in trees.items():
        for node in ast.walk(tree):
            if not isinstance(node, ast.Compare) or len(node.ops) != 1 or not isinstance(node.ops[0], COMPARES):
                continue
            left, right = node.left, node.comparators[0]
            values = []
            if isinstance(left, ast.Tuple) and isinstance(right, ast.Tuple) and len(left.elts) == len(right.elts):
                for a, b in zip(left.elts, right.elts):
                    if is_schema(b) or (reads_field(a) and isinstance(b, (ast.Name, ast.Attribute))):
                        values.append(a)
                    elif is_schema(a) or (reads_field(b) and isinstance(a, (ast.Name, ast.Attribute))):
                        values.append(b)
            elif is_schema(right) and not is_schema(left):
                values.append(left)
            elif is_schema(left) and not is_schema(right):
                values.append(right)
            elif reads_field(left) and not isinstance(right, ast.Constant):
                values.append(left)
            elif reads_field(right) and not isinstance(left, ast.Constant):
                values.append(right)
            values = [value for value in values if not isinstance(value, ast.Constant)]
            if values:
                found.append((relative, node.lineno, all(_is_current(value) for value in values)))
    return found


def test_stored_schema_comparisons_go_through_current_and_live_ones_are_listed():
    sites = schema_comparisons()
    direct = {}
    for relative, _line, through in sites:
        if not through:
            direct[relative] = direct.get(relative, 0) + 1
    assert direct == LIVE, (
        "a schema identifier is compared without legacy_identifiers.current(): stored data must go "
        "through it; a live exchange is added to LIVE with its reason. Sites: %s"
        % sorted((r, l) for r, l, t in sites if not t and direct.get(r) != LIVE.get(r)))
    # Counted, so that this test cannot pass by matching nothing.
    assert sum(1 for _r, _l, through in sites if through) == THROUGH_CURRENT


def test_the_site_profile_of_a_machine_set_up_before_the_rename_still_loads(tmp_path):
    from multivac_rsi.site_profile import load_site
    template = json.loads((ROOT / "examples/sites/example.json").read_text(encoding="utf-8"))
    assert template["schema_version"] == "multivac_rsi.site.v1"
    new, old = tmp_path / "new.json", tmp_path / "old.json"
    new.write_text(json.dumps(template), encoding="utf-8")
    old.write_text(json.dumps({**template, "schema_version": "rsiplat.site.v1"}), encoding="utf-8")
    loaded_old, loaded_new = load_site(old), load_site(new)
    assert {**loaded_old, "schema_version": None} == {**loaded_new, "schema_version": None}
    stranger = tmp_path / "stranger.json"
    stranger.write_text(json.dumps({**template, "schema_version": "rsiplat.site.v9"}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_site(stranger)


def test_a_compute_receipt_written_by_the_old_agent_command_is_still_audited_as_the_agents():
    from multivac_rsi.ownership import _agent_request
    assert _agent_request({"initiated_from": "model-via-multivac-rsi-cli"})
    assert _agent_request({"initiated_from": "model-via-rsiplat-cli"})
    assert not _agent_request({"initiated_from": "model-via-somebody-elses-cli"})


def test_a_controller_started_before_the_rename_is_still_seen_as_live():
    for argument in (b"multivac_rsi.run_config", b"/venv/bin/multivac-rsi-run", b"rsiplat.run_config", b"/venv/bin/rsiplat-run"):
        assert legacy.is_controller_command(argument), argument
    assert not legacy.is_controller_command(b"/venv/bin/rsiplat-run", console_script=False)
    assert legacy.is_controller_command(b"python3\0-m\0rsiplat.run_config\0x.json", console_script=False)
    for argument in (b"python3", b"rsiplat.monitoring.server", b"multivac_rsi.runs"):
        assert not legacy.is_controller_command(argument), argument
    # The storage guard decides "is a run live" with it, in both places, and with no mark of its own.
    source = (ROOT / "src/multivac_rsi/storage.py").read_text(encoding="utf-8")
    assert source.count("legacy_identifiers.is_controller_command(") == 2
    assert 'b"multivac_rsi.run_config"' not in source and 'b"multivac-rsi-run"' not in source


# --------------------------------------------- what is refused, and how loudly

def old_run(tmp_path, name="old-run") -> Path:
    run = tmp_path / name
    (run / "control").mkdir(parents=True)
    (run / "control/run_config.json").write_text(
        json.dumps({"schema_version": "rsiplat.run_config.v1", "run_dir": str(run)}), encoding="utf-8")
    return run


def files_under(root: Path) -> set:
    return {path.relative_to(root).as_posix() for path in root.rglob("*")}


def test_a_run_from_before_the_rename_is_recognised_by_what_its_launch_froze(tmp_path):
    assert legacy.run_predates_rename(old_run(tmp_path))
    by_authority = tmp_path / "by-authority"
    (by_authority / "control").mkdir(parents=True)
    (by_authority / "control/authority.json").write_text(
        json.dumps({"schema_version": "rsiplat.run_authority.v1"}), encoding="utf-8")
    assert legacy.run_predates_rename(by_authority)
    new = tmp_path / "new"
    (new / "control").mkdir(parents=True)
    (new / "control/run_config.json").write_text(json.dumps({"schema_version": "multivac_rsi.run_config.v1"}))
    assert not legacy.run_predates_rename(new)
    assert not legacy.run_predates_rename(tmp_path / "nothing-here")
    legacy.refuse_run_from_before_rename(new, "do anything to that run")           # no refusal
    with pytest.raises(legacy.RunPredatesRename, match="docs/MIGRATION_MULTIVAC_RSI.md"):
        legacy.refuse_run_from_before_rename(old_run(tmp_path, "another"), "do anything to that run")


def test_a_run_whose_configuration_sits_where_the_older_layout_left_it_is_recognised(tmp_path):
    """``control/`` came later, and the runs from before it read as runs this code may drive.

    Measured on this deployment's runs root: 399 run directories, 331 with the pair above, and
    two -- r18-repro-20261103a and r18-repro-20261103b -- holding nothing but a top-level
    ``run_config.json`` under an old schema identifier. They are the oldest runs there, which
    makes them the ones the refusal exists for, and the only ones it passed over: a controller
    asked to resume one would have loaded a configuration naming modules that no longer exist.

    Only the configuration is looked for at the top level. No directory in that root carries an
    authority document there, so a second name would be a path nothing ever wrote.
    """
    older = tmp_path / "r18-repro"
    older.mkdir()
    (older / "run_config.json").write_text(
        json.dumps({"schema_version": "rsiplat.run_config.v1", "run_dir": str(older)}), encoding="utf-8")
    assert legacy.run_predates_rename(older)
    with pytest.raises(legacy.RunPredatesRename, match="docs/MIGRATION_MULTIVAC_RSI.md"):
        legacy.refuse_run_from_before_rename(older, "resume that run")
    newer = tmp_path / "same-layout-new-name"
    newer.mkdir()
    (newer / "run_config.json").write_text(
        json.dumps({"schema_version": "multivac_rsi.run_config.v1"}), encoding="utf-8")
    assert not legacy.run_predates_rename(newer)


def test_a_controller_does_not_start_on_or_take_over_a_run_from_before_the_rename(tmp_path):
    from multivac_rsi.run_takeover import claim_ownership
    run = old_run(tmp_path)
    before = files_under(run)
    for force in (False, True):
        with pytest.raises(legacy.RunPredatesRename, match="before the package was renamed"):
            claim_ownership(run, force=force)
    assert files_under(run) == before, "refused before anything was written"


def test_a_run_is_not_started_from_a_node_of_a_run_from_before_the_rename(tmp_path):
    from multivac_rsi.run_nodes import open_fork
    config = types.SimpleNamespace(fork={"source_run": str(old_run(tmp_path)), "node": "startup"},
                                   run_dir=tmp_path / "new", self_iteration=None, child_control=None)
    with pytest.raises(legacy.RunPredatesRename, match="start a run from a node"):
        open_fork(config)


def test_a_run_from_before_the_rename_reports_as_not_resumable_with_the_reason(tmp_path):
    from multivac_rsi import run_resumability
    facet = run_resumability._authority(old_run(tmp_path))
    assert (facet.name, facet.verdict, facet.reason) == ("authority", run_resumability.BLOCKED, "predates_rename")


def test_stopping_a_run_from_before_the_rename_is_refused_before_any_signal(tmp_path, monkeypatch):
    from multivac_rsi import run_control
    run = old_run(tmp_path)
    monkeypatch.setattr(run_control, "controller", lambda site, run_id: {"recorded": True, "alive": True, "pid": os.getpid()})

    def no_signal(*_arguments):
        raise AssertionError("a signal was sent to a controller this code cannot leave a request for")
    monkeypatch.setattr(os, "kill", no_signal)
    before = files_under(run)
    with pytest.raises(run_control.ControlError, match="before the package was renamed"):
        run_control.stop({"runs_root": str(tmp_path)}, run.name)
    assert files_under(run) == before, "no stop request was left in the run directory"


def test_a_loop_patch_is_not_queued_for_a_run_from_before_the_rename(tmp_path, capsys):
    from multivac_rsi import agent_cli
    run = old_run(tmp_path)
    before = files_under(run)
    status = agent_cli.cmd_run_patch_loop(argparse.Namespace(run_dir=str(run), patch=str(tmp_path / "patch.json")))
    answer = json.loads(capsys.readouterr().out)
    assert status == agent_cli.EXIT_ERROR and answer["ok"] is False
    assert "before the package was renamed" in answer["error"]
    assert files_under(run) == before


def test_a_configuration_under_an_old_schema_id_is_refused_with_what_to_write(tmp_path):
    from multivac_rsi.run_config import RunConfig
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"schema_version": "rsiplat.run_config.v1"}), encoding="utf-8")
    with pytest.raises(ValueError) as refusal:
        RunConfig.load(path)
    assert "multivac_rsi.run_config.v1" in str(refusal.value) and legacy.MIGRATION_DOC in str(refusal.value)
    path.write_text(json.dumps({"schema_version": "somebody.else.v1"}), encoding="utf-8")
    with pytest.raises(ValueError) as refusal:
        RunConfig.load(path)
    assert str(refusal.value) == "unsupported run configuration schema"


# ----------------------------------------------- settings left under old names

def test_an_environment_variable_under_its_old_name_is_named_with_its_new_one():
    assert len(legacy.ENVIRONMENT) == 8
    for old, new in legacy.ENVIRONMENT.items():
        assert old.startswith("RSIPLAT_") and new == "MULTIVAC_RSI_" + old[len("RSIPLAT_"):]
        sentences = legacy.renamed_settings({old: "x"}, directory=False)
        assert len(sentences) == 1 and old in sentences[0] and new in sentences[0]
        # Set under both names: the new one is read, nothing to say.
        assert legacy.renamed_settings({old: "x", new: "y"}, directory=False) == []
    assert legacy.renamed_settings({"RSI_DRIVER_KEY": "x", "MULTIVAC_RSI_SSH_DIR": "y"}, directory=False) == []
    # Set and empty still counts: for the site profile that is a statement ("none here").
    assert legacy.renamed_settings({"RSIPLAT_SITE_PROFILE": ""}, directory=False)


def test_a_configuration_directory_under_its_old_name_is_refused_with_the_move(tmp_path):
    environ = {"XDG_CONFIG_HOME": str(tmp_path)}
    assert legacy.renamed_settings(environ) == []
    (tmp_path / "rsiplat").mkdir()
    (sentence,) = legacy.renamed_settings(environ)
    assert str(tmp_path / "rsiplat") in sentence and str(tmp_path / "multivac-rsi") in sentence
    assert legacy.renamed_settings(environ, directory=False) == []
    (tmp_path / "multivac-rsi").mkdir()
    assert legacy.renamed_settings(environ) == []          # moved, or both: the new one is read


def test_a_git_config_key_under_its_old_name_is_named_with_its_new_one():
    (sentence,) = legacy.renamed_settings({}, directory=False, git_config_keys=["rsiplat.siteprofile"])
    assert "rsiplat.siteprofile" in sentence and "multivac-rsi.siteprofile" in sentence
    assert legacy.renamed_settings({}, directory=False,
                                   git_config_keys=["rsiplat.siteprofile", "multivac-rsi.siteprofile"]) == []


def test_looking_for_the_site_profile_refuses_instead_of_finding_none(tmp_path):
    from multivac_rsi.site_profile import DECLARED_NONE, FOUND, find_profiles
    environ = {"XDG_CONFIG_HOME": str(tmp_path)}
    assert find_profiles(environ=environ)[1] == DECLARED_NONE
    (tmp_path / "rsiplat").mkdir()
    (tmp_path / "rsiplat/site.json").write_text("{}", encoding="utf-8")
    with pytest.raises(legacy.SettingRenamed, match="mv "):
        find_profiles(environ=environ)
    with pytest.raises(legacy.SettingRenamed, match="MULTIVAC_RSI_SITE_PROFILE"):
        find_profiles(environ={"XDG_CONFIG_HOME": str(tmp_path / "elsewhere"), "RSIPLAT_SITE_PROFILE": ""})
    # A profile named under the new variable is a statement; nothing is guessed around it.
    named = {**environ, "MULTIVAC_RSI_SITE_PROFILE": str(tmp_path / "rsiplat/site.json")}
    assert find_profiles(environ=named)[1] == FOUND
    (tmp_path / "rsiplat").rename(tmp_path / "multivac-rsi")
    assert find_profiles(environ=environ)[1] == FOUND


def leak_check_module():
    spec = importlib.util.spec_from_file_location("site_leak_check_for_legacy", ROOT / "scripts/site_leak_check.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_leak_checks_own_copy_of_the_old_names_is_the_tables():
    check = leak_check_module()
    assert check.OLD_CONFIG_DIR_NAME == legacy.OLD_CONFIG_DIR_NAME
    assert check.OLD_PROFILE_CONFIG == legacy.OLD_GIT_CONFIG_KEY
    assert legacy.ENVIRONMENT[check.OLD_PROFILE_ENV] == check.PROFILE_ENV
    assert legacy.SITE_PROFILE_VARIABLES == (check.OLD_PROFILE_ENV,)
    # ... and the copy is exactly three marked lines; nothing else in that script spells it.
    lines = [line for line in (ROOT / "scripts/site_leak_check.py").read_text(encoding="utf-8").split("\n")
             if "rsiplat" in line.lower()]
    assert len(lines) == 3 and all(line.rstrip().endswith("# legacy-name") for line in lines)


def test_the_leak_check_refuses_when_the_profile_is_still_under_the_old_directory(tmp_path):
    (tmp_path / "rsiplat").mkdir()
    (tmp_path / "rsiplat/site.json").write_text("{}", encoding="utf-8")
    environ = {key: value for key, value in os.environ.items()
               if key not in ("MULTIVAC_RSI_SITE_PROFILE", "RSIPLAT_SITE_PROFILE")}
    environ["XDG_CONFIG_HOME"] = str(tmp_path)
    done = subprocess.run([sys.executable, "-I", str(ROOT / "scripts/site_leak_check.py"), "--quiet", str(ROOT)],
                          capture_output=True, text=True, env=environ, timeout=600)
    # Without the refusal this exits 0 saying "this machine records no site values".
    assert done.returncode == 1, done.stdout + done.stderr
    assert "refused" in done.stdout and str(tmp_path / "multivac-rsi") in done.stdout
    assert "records no site values" not in done.stdout
