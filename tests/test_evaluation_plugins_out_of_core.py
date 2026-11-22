"""No evaluation is the platform's: the core distribution registers none and imports none.

Every evaluation -- GPQA, AIME, Harbor, AAR, solver-checker, the framework
adapters -- is a plugin in its own distribution. This repository carries them
as source under ``plugins/<dist>/``, but the platform may find them only the way
it finds a third party's: through entry points of installed distributions.
These tests hold that from four sides:

* the core's own metadata registers no scorer and no evaluation adapter;
* no module under ``src/multivac_rsi`` imports, or names as an importable reference,
  any plugin package (a static scan, so an import hidden in a function counts);
* every evaluation name a committed configuration selects still resolves;
* a plugin distribution outside this repository is discovered, loaded, recorded
  and shipped to a worker exactly like the ones this repository carries.
"""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from multivac_rsi import plugin_reference
from multivac_rsi.snapshot_metadata import package_roots, parse_tables, plugin_trees
from multivac_rsi.task_evaluation import ENTRY_POINT_GROUP, SELECTION, registered_roles, resolve_task_evaluation

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "src" / "multivac_rsi"


def _plugin_packages() -> set[str]:
    """Top-level packages of every plugin distribution: in this tree and installed."""
    packages = set()
    for tree in plugin_trees(ROOT):
        tables = parse_tables((tree / "pyproject.toml").read_text(encoding="utf-8"))
        for root in package_roots(tables):
            folder = tree / root
            if folder.is_dir():
                packages.update(entry.name for entry in folder.iterdir()
                                if entry.is_dir() and (entry / "__init__.py").is_file())
    for group in (ENTRY_POINT_GROUP, "multivac_rsi.evaluation_adapters"):
        for entry in plugin_reference.installed(group):
            packages.add(str(entry.value).partition(":")[0].partition(".")[0].strip())
    packages.discard("multivac_rsi")
    return packages


def test_this_tree_carries_its_evaluation_plugins_as_distributions():
    trees = plugin_trees(ROOT)
    assert len(trees) >= 2, trees
    for tree in trees:
        tables = parse_tables((tree / "pyproject.toml").read_text(encoding="utf-8"))
        assert tables[("project",)]["name"] == tree.name, tree


def test_the_core_distribution_registers_no_scorer_and_no_evaluation_adapter():
    tables = parse_tables((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    evaluations = tables.get(("project", "entry-points", ENTRY_POINT_GROUP), {})
    assert set(evaluations) == {"layer"}, sorted(evaluations)
    assert evaluations["layer"].endswith("[" + SELECTION + "]")
    assert ("project", "entry-points", "multivac_rsi.evaluation_adapters") not in tables
    roles = registered_roles()
    assert roles["layer"] == SELECTION
    assert len(roles) > 1, "no plugin distribution registers an evaluation; is the metadata generated?"


def _references(path: Path):
    """``(line, module)`` for every import, and every string that is a whole module reference."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            yield node.lineno, node.module
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value.strip()
            if re.fullmatch(r"[A-Za-z_][\w.]*(:[\w.]+)?", text) and ("." in text or ":" in text):
                yield node.lineno, text.partition(":")[0]


def test_no_core_module_imports_or_names_a_plugin_module():
    """A static scan rather than an import-time check: an import inside a
    function, or a ``module:attr`` string handed to ``import_module``, is a
    dependency on a plugin all the same. Prose that mentions a plugin module
    inside a sentence is not a reference and is not matched."""
    packages = _plugin_packages()
    assert packages, "found no plugin packages to check against"
    offending = []
    for path in sorted(CORE.rglob("*.py")):
        for line, module in _references(path):
            if module.partition(".")[0] in packages:
                offending.append("%s:%d %s" % (path.relative_to(ROOT), line, module))
    assert not offending, offending


def _selected_evaluations():
    """Every evaluation plugin name a committed configuration selects."""
    found: dict[str, set[str]] = {}

    def walk(node, where):
        if isinstance(node, dict):
            evaluation = node.get("evaluation")
            if isinstance(evaluation, dict) and isinstance(evaluation.get("plugin"), str):
                found.setdefault(evaluation["plugin"], set()).add(where)
            for key, value in node.items():
                if key == "evaluation_plugins" and isinstance(value, list):
                    for name in value:
                        if isinstance(name, str):
                            found.setdefault(name, set()).add(where)
                elif key == "plugins" and isinstance(value, dict):
                    for name in value.get(ENTRY_POINT_GROUP, ()) or ():
                        if isinstance(name, str):
                            found.setdefault(name, set()).add(where)
                walk(value, where)
        elif isinstance(node, list):
            for item in node:
                walk(item, where)

    for path in sorted((ROOT / "examples").rglob("*.json")):
        if "sites" in path.relative_to(ROOT).parts:
            continue
        try:
            walk(json.loads(path.read_text(encoding="utf-8")), str(path.relative_to(ROOT)))
        except ValueError:
            continue
    return found


def test_every_evaluation_name_a_committed_configuration_selects_still_resolves():
    """The move changed every module path and no name. A configuration names
    the plugin, so each name must still resolve -- through entry points of
    installed distributions, the only way the platform looks."""
    selected = _selected_evaluations()
    installed_names = {name for name in selected if "=" not in name}
    assert len(installed_names) >= 8, sorted(selected)
    unresolved = {}
    for name in sorted(installed_names):
        try:
            entry, _options = resolve_task_evaluation(name, {})
            assert entry.load() is not None
        except Exception as error:  # noqa: BLE001 -- report every name at once
            unresolved[name] = "%s (%s)" % (error, ", ".join(sorted(selected[name])[:2]))
    assert not unresolved, unresolved


THIRD_PARTY_PYPROJECT = """\
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "acme-multivac-rsi-evals"
version = "1.2.3"
dependencies = ["multivac-rsi"]

[project.entry-points."multivac_rsi.task_evaluations"]
acme-exact-match = "acme_evals.plugin:AcmeExactMatch [scorer]"

[project.entry-points."multivac_rsi.evaluation_adapters"]
acme_exact = "acme_evals.plugin:registration"

[tool.setuptools.packages.find]
where = ["src"]
"""

THIRD_PARTY_PLUGIN = '''\
"""A third party's evaluation plugin, shaped like any plugin distribution."""
from types import SimpleNamespace


class AcmeExactMatch:
    def __init__(self, **options):
        self.options = options

    def prepare(self, context):
        return {"adapter": "acme_exact"}

    def bind(self, context, registry, workspace):
        return None


class _Adapter:
    name = "acme_exact"

    def __init__(self, target):
        self.target = target

    def prepare(self, target, *, run_dir):
        return run_dir

    def score(self, candidate, target, *, run_dir):
        raise NotImplementedError

    def receipt(self):
        return None

    def project_feedback(self, receipt, *, policy):
        return {}


registration = SimpleNamespace(adapter=lambda target, runtime_context=None: _Adapter(target),
                               backend=lambda target, runtime_context=None: None)
'''

THIRD_PARTY_CHECK = '''\
import io, json, tarfile
from pathlib import Path
from multivac_rsi import plugin_reference
from multivac_rsi.agent_cpu import stage_platform_runtime
from multivac_rsi.evaluation_execution import runtime_source_identity
from multivac_rsi.evaluation_runtime import adapter_package, adapter_reference, default_evaluation_registry
from multivac_rsi.task_evaluation import evaluation_provenance, load_task_evaluation, registered_roles

out = {}
roles = registered_roles()
out["roles"] = {name: roles[name] for name in ("acme-exact-match", "layer")}
out["in_tree"] = sorted(set(roles) - {"acme-exact-match", "layer"})
plugin = load_task_evaluation("acme-exact-match", {"k": 1})
out["loaded"] = [type(plugin).__module__, plugin.options]
registry = default_evaluation_registry()
out["adapter_names"] = "acme_exact" in registry.names("evaluation")
out["adapter"] = type(registry.create("evaluation", "acme_exact", target={"adapter": "acme_exact"})).__module__
out["reference"] = adapter_reference("acme_exact")
out["package"] = adapter_package("acme_exact")
out["identity_differs"] = runtime_source_identity(["acme_evals"]) != runtime_source_identity()
out["provenance"] = evaluation_provenance("acme-exact-match")

class Compute:
    def put(self, lease, source, destination):
        self.archive = Path(source).read_bytes()
    def exec(self, lease, argv, timeout_s):
        from types import SimpleNamespace
        return SimpleNamespace(exit_code=0)

compute = Compute()
runtime = stage_platform_runtime(compute, "lease", Path(__import__("multivac_rsi").__file__).parents[2], ["acme_evals"])
with tarfile.open(fileobj=io.BytesIO(compute.archive)) as packed:
    names = packed.getnames()
out["staged"] = sorted(name for name in names if not name.startswith("src/multivac_rsi/"))
out["staged_core"] = "src/multivac_rsi/__init__.py" in names
out["pythonpath"] = runtime["PYTHONPATH"].endswith("/src")
print(json.dumps(out))
'''


def test_a_third_party_plugin_outside_this_repository_is_found_like_any_other(tmp_path):
    """The proof that no list of "our" plugins exists anywhere: a distribution
    this repository has never heard of, outside its tree, registers an
    evaluation and an evaluation adapter, and every reader -- role audit,
    loader, adapter registry, provenance, worker runtime staging -- treats it
    exactly as it treats the ones under ``plugins/``."""
    from multivac_rsi import snapshot_metadata

    dist = tmp_path / "elsewhere" / "acme-multivac-rsi-evals"
    package = dist / "src" / "acme_evals"
    package.mkdir(parents=True)
    (dist / "pyproject.toml").write_text(THIRD_PARTY_PYPROJECT, encoding="utf-8")
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "plugin.py").write_text(THIRD_PARTY_PLUGIN, encoding="utf-8")
    assert not dist.resolve().is_relative_to(ROOT)
    assert snapshot_metadata.write(dist), "the fixture distribution generated no metadata"

    env = {key: value for key, value in os.environ.items() if key not in {"PYTHONPATH", "PYTHONHOME"}}
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(dist / "src")])
    done = subprocess.run([sys.executable, "-c", textwrap.dedent(THIRD_PARTY_CHECK)], cwd=str(tmp_path),
                          env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-3000:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out["roles"] == {"acme-exact-match": "scorer", "layer": "selection"}
    assert out["in_tree"], "the in-tree plugins must be found beside the third party's"
    assert out["loaded"] == ["acme_evals.plugin", {"k": 1}]
    assert out["adapter_names"] is True and out["adapter"] == "acme_evals.plugin"
    assert out["reference"] == "acme_evals.plugin:registration" and out["package"] == "acme_evals"
    assert out["identity_differs"] is True
    provenance = out["provenance"]
    assert provenance["resolved"] is True and provenance["distribution"] == "acme-multivac-rsi-evals"
    assert provenance["version"] == "1.2.3" and provenance["package"] == "acme_evals"
    assert re.fullmatch(r"[0-9a-f]{64}", provenance["package_sha256"])
    assert out["staged"] == ["src/acme_evals/__init__.py", "src/acme_evals/plugin.py"]
    assert out["staged_core"] is True and out["pythonpath"] is True


@pytest.mark.parametrize("name", ["multivac_rsi_evals_x", "x"])
def test_a_runtime_package_list_never_names_multivac_rsi_or_repeats(name):
    from multivac_rsi.plugin_trees import runtime_packages
    assert runtime_packages([name]) == (name,)
    for bad in (["multivac_rsi"], [name, name], ["a.b"], "multivac_rsi_evals_x"):
        with pytest.raises(ValueError):
            runtime_packages(bad)
