"""An adapter registered from outside the platform keeps every platform check.

The risk in making adapters pluggable is that "pluggable" quietly becomes
"unchecked": a registry entry is a factory, and a factory may accept whatever it
likes. So these hold an externally registered adapter to the same refusals a
built-in gets, and hold the seven built-ins to the field sets their hand-written
factories used to carry.
"""
import json
import sys
import textwrap

import pytest

from rsiplat.adapter_plugins import (FIXED, GROUPS, adapter_factory, declared_fields,
                                     register_plugin)
from rsiplat.adapters import AdapterRegistry
from rsiplat.compute.lease import Role
from rsiplat.inference import InferenceCapabilities
from rsiplat.inference_runtime import default_inference_registry, inference_adapter_from_config
from rsiplat.training_runtime import default_training_registry, training_adapter_from_config

LEASE = {"image": "registry.example/x@sha256:" + "0" * 64, "timeout_s": 60,
         "gpu": 1, "cpu": 2, "mem_gb": 8, "disk_gb": 16}

#: The field sets the seven hand-written factories carried, so that losing one
#: fails here rather than becoming a field nothing checks.
BUILT_IN_FIELDS = {
    ("inference", "vllm_batch"): ("engine_args", "sampling", "dependencies", "python", "env",
                                  "chat", "triton_cache_manager"),
    ("inference", "sglang"): ("engine_args", "sampling", "dependencies", "python", "env",
                              "chat", "triton_cache_manager"),
    ("inference", "lmdeploy"): ("backend", "engine_args", "sampling", "dependencies", "python",
                                "env", "chat", "triton_cache_manager"),
    ("training", "llamafactory"): ("dependencies", "python", "command", "env"),
    ("training", "ms_swift"): ("dependencies", "python", "command", "env"),
    ("training", "python_method"): ("algorithm", "entrypoint", "output_subdir",
                                    "required_output_files", "nonempty_output_globs", "python",
                                    "dependencies", "env", "arguments", "input_paths",
                                    "output_path", "output_type"),
    ("training", "pinned_program"): ("algorithm", "program", "program_sha256", "arguments",
                                     "python", "dependencies", "env", "data_required_files",
                                     "required_output_files", "nonempty_output_globs",
                                     "documentation", "triton_cache_manager"),
}
UNVERSIONED = {("training", "python_method"), ("training", "pinned_program")}


OUTSIDE = '''
from rsiplat.compute.lease import Role
from rsiplat.inference import InferenceCapabilities


class OutsideAdapter:
    """An inference adapter that does not live in the platform package."""

    CONFIGURATION_FIELDS = ("sampling", "python")

    def __init__(self, lease, version, sampling=None, python="python3"):
        self.lease, self.version = lease, version
        self.sampling, self.python = dict(sampling or {}), python

    def capabilities(self):
        return InferenceCapabilities("outside", frozenset({"text"}))

    def run(self, candidate, items, *, service, artifacts):
        raise AssertionError("not reached in these tests")

    def project_outputs(self, result, *, artifacts):
        raise AssertionError("not reached in these tests")

    def project_artifact(self, outputs, *, artifacts):
        raise AssertionError("not reached in these tests")


class WrongName(OutsideAdapter):
    def capabilities(self):
        return InferenceCapabilities("something-else", frozenset({"text"}))


class ClaimsReserved(OutsideAdapter):
    CONFIGURATION_FIELDS = ("sampling", "lease")


def not_a_class(configuration):
    return OutsideAdapter(lease=None, version="1")
'''


@pytest.fixture
def outside(tmp_path, monkeypatch):
    """The outside adapter module, importable but not under src/rsiplat."""
    module = tmp_path / "outside_pack.py"
    module.write_text(textwrap.dedent(OUTSIDE), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in [key for key in sys.modules if key.startswith("outside_pack")]:
        del sys.modules[name]
    return module


def configuration(**extra):
    return {"adapter": "outside", "version": "1.0", "lease": dict(LEASE), **extra}


# -- the built-ins keep what their own factories carried ----------------------

@pytest.mark.parametrize("kind,name", sorted(BUILT_IN_FIELDS))
def test_a_built_in_adapter_declares_the_fields_its_factory_carried(kind, name):
    registry = default_inference_registry() if kind == "inference" else default_training_registry()
    assert name in registry.names(kind)
    adapter_class = None
    described = registry.describe(kind, name)
    assert described.metadata["adapter_class"].startswith("rsiplat.")
    module, _, attribute = described.metadata["adapter_class"].partition(":")
    adapter_class = getattr(__import__(module, fromlist=[attribute]), attribute)
    assert declared_fields(adapter_class, kind) == BUILT_IN_FIELDS[(kind, name)]
    assert (getattr(adapter_class, "CONFIGURATION_VERSIONED", True) is False) == (
        (kind, name) in UNVERSIONED)


@pytest.mark.parametrize("kind,name", sorted(BUILT_IN_FIELDS))
def test_a_built_in_adapter_refuses_an_undeclared_field(kind, name):
    registry = default_inference_registry() if kind == "inference" else default_training_registry()
    with pytest.raises(ValueError, match="unknown"):
        registry.create(kind, name, configuration={"adapter": name, "lease": dict(LEASE),
                                                   "zzz_not_a_field": 1})


@pytest.mark.parametrize("kind,name", sorted(BUILT_IN_FIELDS))
def test_no_adapter_takes_its_lease_role_from_configuration(kind, name):
    registry = default_inference_registry() if kind == "inference" else default_training_registry()
    with pytest.raises(ValueError, match="role is fixed"):
        registry.create(kind, name, configuration={"adapter": name,
                                                   "lease": {**LEASE, "role": "train"}})


def test_an_unversioned_adapter_still_refuses_a_version_field():
    registry = default_training_registry()
    for name in ("python_method", "pinned_program"):
        with pytest.raises(ValueError, match="unknown"):
            registry.create("training", name, configuration={"adapter": name,
                                                             "lease": dict(LEASE),
                                                             "version": "1.0"})


# -- an outside adapter gets the same treatment -------------------------------

def test_an_outside_adapter_is_named_by_the_configuration_and_resolved(outside):
    adapter = inference_adapter_from_config(
        configuration(plugin="outside = outside_pack:OutsideAdapter",
                      sampling={"temperature": 0}, required_input_types=["text"]))
    assert adapter.capabilities().name == "outside"
    assert type(adapter).__module__ == "outside_pack"
    # The role is the platform's, not the configuration's.
    assert adapter.lease.role is Role.INFER
    assert adapter.sampling == {"temperature": 0}


def test_an_outside_adapter_refuses_a_field_it_did_not_declare(outside):
    with pytest.raises(ValueError, match="unknown"):
        inference_adapter_from_config(
            configuration(plugin="outside = outside_pack:OutsideAdapter",
                          engine_args={"dtype": "bfloat16"}))


def test_an_outside_adapter_cannot_take_the_lease_role(outside):
    with pytest.raises(ValueError, match="role is fixed"):
        inference_adapter_from_config(
            {"adapter": "outside", "version": "1.0",
             "plugin": "outside = outside_pack:OutsideAdapter",
             "lease": {**LEASE, "role": "train"}})


def test_an_outside_adapter_must_name_a_class_not_a_factory(outside):
    with pytest.raises(TypeError, match="must name a class"):
        inference_adapter_from_config(
            configuration(plugin="outside = outside_pack:not_a_class"))


def test_an_outside_adapter_cannot_claim_a_field_the_platform_binds(outside):
    with pytest.raises(ValueError, match="cannot claim fields"):
        inference_adapter_from_config(
            configuration(plugin="outside = outside_pack:ClaimsReserved"))


def test_an_outside_adapter_is_held_to_its_capability_name(outside):
    with pytest.raises(ValueError, match="capability identity differs"):
        inference_adapter_from_config(
            configuration(plugin="outside = outside_pack:WrongName"))


def test_an_outside_adapter_is_held_to_the_contract_methods(outside, tmp_path):
    module = tmp_path / "thin_pack.py"
    module.write_text("class Thin:\n"
                      "    CONFIGURATION_FIELDS = ()\n"
                      "    def __init__(self, lease, version):\n"
                      "        self.lease, self.version = lease, version\n", encoding="utf-8")
    with pytest.raises(TypeError, match="missing required methods"):
        inference_adapter_from_config(
            {"adapter": "thin", "version": "1.0", "lease": dict(LEASE),
             "plugin": "thin = thin_pack:Thin"})


def test_a_plugin_cannot_be_given_a_name_the_platform_already_registers(outside):
    with pytest.raises(ValueError, match="already registered"):
        inference_adapter_from_config(
            {"adapter": "sglang", "version": "1.0", "lease": dict(LEASE),
             "plugin": "sglang = outside_pack:OutsideAdapter"})


def test_a_plugin_selection_must_name_the_configured_adapter(outside):
    with pytest.raises(ValueError, match="but the adapter is"):
        inference_adapter_from_config(
            configuration(plugin="other = outside_pack:OutsideAdapter"))


# -- the three plugin_reference forms -----------------------------------------

def test_an_installed_entry_point_form_resolves(outside, monkeypatch):
    """The bare-name form, without installing a distribution for a test.

    Patching plugin_reference.installed is how the other selection points are
    tested; it is the one place entry-point discovery happens.
    """
    import rsiplat.plugin_reference as reference

    class Entry:
        name, value, group = "outside", "outside_pack:OutsideAdapter", GROUPS["inference"]

        def load(self):
            import outside_pack
            return outside_pack.OutsideAdapter

    monkeypatch.setattr(reference, "installed",
                        lambda group: [Entry()] if group == GROUPS["inference"] else [])
    adapter = inference_adapter_from_config(configuration(plugin="outside"))
    assert adapter.capabilities().name == "outside"


def test_a_missing_installed_entry_point_says_which_group(monkeypatch):
    import rsiplat.plugin_reference as reference
    monkeypatch.setattr(reference, "installed", lambda group: [])
    with pytest.raises(ValueError, match="rsiplat.inferencers"):
        inference_adapter_from_config(configuration(plugin="nowhere"))


def test_the_task_package_form_loads_code_the_package_carries(tmp_path):
    package = tmp_path / "pkg"
    (package / "adapters").mkdir(parents=True)
    (package / "adapters" / "outside.py").write_text(textwrap.dedent(OUTSIDE), encoding="utf-8")
    adapter = inference_adapter_from_config(
        configuration(plugin="outside = package:adapters/outside.py:OutsideAdapter"),
        package_root=package)
    assert adapter.capabilities().name == "outside"


def test_the_task_package_form_is_refused_with_no_package(tmp_path):
    with pytest.raises(ValueError, match="not.* known where this selection is made"):
        inference_adapter_from_config(
            configuration(plugin="outside = package:adapters/outside.py:OutsideAdapter"))


def test_a_package_reference_cannot_leave_the_package(tmp_path):
    package = tmp_path / "pkg"
    package.mkdir()
    (tmp_path / "outside.py").write_text(textwrap.dedent(OUTSIDE), encoding="utf-8")
    with pytest.raises(ValueError, match="inside the task package"):
        inference_adapter_from_config(
            configuration(plugin="outside = package:../outside.py:OutsideAdapter"),
            package_root=package)


# -- declarations ------------------------------------------------------------

def test_a_declaration_must_be_a_sequence_of_distinct_names():
    class Text:
        CONFIGURATION_FIELDS = "sampling"

    class Twice:
        CONFIGURATION_FIELDS = ("sampling", "sampling")

    class Empty:
        CONFIGURATION_FIELDS = ("",)

    with pytest.raises(TypeError, match="sequence of field names"):
        declared_fields(Text, "inference")
    with pytest.raises(ValueError, match="one field twice"):
        declared_fields(Twice, "inference")
    with pytest.raises(ValueError, match="nonempty strings"):
        declared_fields(Empty, "inference")


def test_an_adapter_that_declares_nothing_accepts_only_the_fixed_fields():
    class Bare:
        CONFIGURATION_FIELDS = ()

    assert declared_fields(Bare, "inference") == ()
    factory = adapter_factory("inference", Bare, label="bare")
    with pytest.raises(ValueError, match="unknown"):
        factory({"adapter": "bare", "lease": dict(LEASE), "sampling": {}})


def test_the_two_groups_are_the_ones_a_distribution_publishes_into():
    assert GROUPS == {"inference": "rsiplat.inferencers", "training": "rsiplat.trainers"}
    assert "plugin" in FIXED["inference"] and "plugin" in FIXED["training"]
    assert "version" not in FIXED["inference"] and "version" not in FIXED["training"]


def test_an_unknown_kind_is_refused():
    with pytest.raises(KeyError):
        adapter_factory("serving", object, label="x")
    with pytest.raises(KeyError):
        register_plugin(AdapterRegistry(), "serving", "x = y:Z")
