"""Host assembly of explicitly configured training plugins."""
from collections.abc import Mapping
from rsiplat.adapter_plugins import apply_plugin, register_class
from rsiplat.adapters import AdapterRegistry
from rsiplat.config_snapshot import freeze_json, thaw_json
from rsiplat.training import TrainingCapabilities


def default_training_registry():
    """The training adapters the platform ships with.

    As with inference, these were four hand-written closures repeating one set of
    checks; they now share the single factory in :mod:`rsiplat.adapter_plugins`
    with any adapter a configuration registers from outside. ``python_method``
    and ``pinned_program`` declare ``CONFIGURATION_VERSIONED = False``, so a
    ``version`` field is still refused for them and still required for the rest.
    """
    from rsiplat.trainers.llamafactory import LlamaFactoryAdapter
    from rsiplat.trainers.ms_swift import MsSwiftAdapter
    from rsiplat.trainers.pinned_program import PinnedProgramAdapter
    from rsiplat.trainers.python_method import PythonMethodAdapter
    registry=AdapterRegistry()
    register_class(registry,'training','llamafactory',LlamaFactoryAdapter)
    register_class(registry,'training','ms_swift',MsSwiftAdapter)
    register_class(registry,'training','python_method',PythonMethodAdapter)
    register_class(registry,'training','pinned_program',PinnedProgramAdapter)
    return registry


def training_adapter_from_config(configuration,*,registry=None,package_root=None):
    if not isinstance(configuration,Mapping):raise ValueError('training configuration must be an object')
    registry=registry if registry is not None else default_training_registry()
    configured=thaw_json(freeze_json(configuration))
    # Where this adapter's code comes from, if the configuration says. Resolved
    # before create() so an outside adapter reaches every check below.
    apply_plugin(registry,'training',configured,package_root=package_root)
    adapter=registry.validate('training',registry.create('training',configured.get('adapter',''),configuration=configured))
    capabilities=adapter.capabilities()
    if not isinstance(capabilities,TrainingCapabilities) or capabilities.name!=configured.get('adapter'):
        raise ValueError('training capability identity differs from configuration')
    if capabilities.asynchronous or capabilities.resume_running:
        raise ValueError('this training adapter contract does not implement async or running restoration')
    required=configured.get('required_algorithms',[])
    if (not isinstance(required,list) or any(not isinstance(name,str) or not name for name in required)
            or len(set(required))!=len(required) or not set(required)<=capabilities.algorithms):
        raise ValueError('requested training algorithms are not supported')
    return adapter
