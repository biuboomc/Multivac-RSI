"""All three research contracts take an adapter the task package carries.

The question this answers is how many libraries a configuration can actually
name in each contract, and the honest answer turned out to be "any", not "the
one that is compiled in" -- default_training_registry and
default_inference_registry supply built-ins, and a selected plugin of the same
kind is preferred over them by name. What was missing was a way to supply one
without releasing a distribution, which is what a package: reference is.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from multivac_rsi.evaluation_runtime import default_evaluation_registry
from multivac_rsi.plugin_reference import resolve

GROUP = "multivac_rsi.adapters"

TRAINER = '''
from multivac_rsi.training import TrainingCapabilities


class PackagedTrainer:
    """The smallest thing the training contract accepts."""

    def __init__(self, **configuration):
        self.configuration = configuration

    def capabilities(self):
        return TrainingCapabilities(name="packaged_trainer", algorithms=frozenset({"sft"}))

    def prepare(self, *args, **kwargs):
        raise NotImplementedError("a fixture never trains")

    def train(self, *args, **kwargs):
        raise NotImplementedError("a fixture never trains")


def create(configuration):
    return PackagedTrainer(**{k: v for k, v in configuration.items() if k != "adapter"})
'''

INFERENCER = '''
from multivac_rsi.inference import InferenceCapabilities


class PackagedInferencer:
    def __init__(self, **configuration):
        self.configuration = configuration

    def capabilities(self):
        return InferenceCapabilities(name="packaged_inferencer", input_types=frozenset({"queries"}))

    def run(self, *args, **kwargs):
        raise NotImplementedError("a fixture never infers")

    def project_outputs(self, *args, **kwargs):
        raise NotImplementedError("a fixture never infers")

    def project_artifact(self, *args, **kwargs):
        raise NotImplementedError("a fixture never infers")


def create(configuration):
    return PackagedInferencer(**{k: v for k, v in configuration.items() if k != "adapter"})
'''


@pytest.fixture(autouse=True)
def _forget_imported_packages():
    """Each test imports its own tmp_path copy; nothing may outlive the test,
    here or in another file that counts what this one loaded."""
    import sys

    from multivac_rsi import plugin_reference

    before = set(sys.modules)
    yield
    for name in set(sys.modules) - before:
        if name.startswith(plugin_reference.MODULE_PREFIX):
            del sys.modules[name]


@pytest.fixture
def package(tmp_path):
    root = tmp_path / "package"
    (root / "adapters").mkdir(parents=True)
    (root / "adapters/trainer.py").write_text(textwrap.dedent(TRAINER), encoding="utf-8")
    (root / "adapters/inferencer.py").write_text(textwrap.dedent(INFERENCER), encoding="utf-8")
    return root


def _registry(package, selections):
    registry = default_evaluation_registry()
    registry.load_entry_points(entries=resolve(GROUP, selections, package_root=package))
    return registry


def test_a_training_adapter_may_come_from_the_task_package(package):
    from multivac_rsi.training_launch import selected_training_adapter

    registry = _registry(package, ("training/packaged_trainer = package:adapters/trainer.py:create",))
    assert "packaged_trainer" in registry.names("training")
    adapter = selected_training_adapter({"adapter": "packaged_trainer", "required_algorithms": ["sft"]}, registry)
    assert adapter.capabilities().name == "packaged_trainer"


def test_an_inference_adapter_may_come_from_the_task_package(package):
    from multivac_rsi.inference_launch import selected_inference_adapter

    registry = _registry(package, ("inference/packaged_inferencer = package:adapters/inferencer.py:create",))
    assert "packaged_inferencer" in registry.names("inference")
    adapter = selected_inference_adapter({"adapter": "packaged_inferencer",
                                          "required_input_types": ["queries"]}, registry)
    assert adapter.capabilities().name == "packaged_inferencer"


def test_the_built_ins_are_still_there_when_nothing_is_selected(package):
    from multivac_rsi.inference_runtime import default_inference_registry
    from multivac_rsi.training_runtime import default_training_registry

    assert "vllm_batch" in default_inference_registry().names("inference")
    assert {"llamafactory", "python_method"} <= set(default_training_registry().names("training"))
    # And a selected plugin of the same name wins, so a library can be replaced.
    registry = _registry(package, ("inference/vllm_batch = package:adapters/inferencer.py:create",))
    assert registry.describe("inference", "vllm_batch").metadata["entry_point"].startswith("package:")


def test_an_adapter_that_misses_its_contract_is_refused(package, tmp_path):
    from multivac_rsi.training_launch import selected_training_adapter

    (package / "adapters/half.py").write_text(textwrap.dedent('''
        from multivac_rsi.training import TrainingCapabilities


        class Half:
            def capabilities(self):
                return TrainingCapabilities(name="half", algorithms=frozenset({"sft"}))

            def prepare(self, *args, **kwargs):
                raise NotImplementedError


        def create(configuration):
            return Half()
    '''), encoding="utf-8")
    registry = _registry(package, ("training/half = package:adapters/half.py:create",))
    with pytest.raises(TypeError, match="missing required methods"):
        selected_training_adapter({"adapter": "half"}, registry)
