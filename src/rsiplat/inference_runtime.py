"""Explicit target inference factory selection; no Driver or scheduler choices."""
from collections.abc import Mapping
from rsiplat.adapter_plugins import apply_plugin, register_class
from rsiplat.adapters import AdapterRegistry
from rsiplat.config_snapshot import freeze_json, thaw_json
from rsiplat.inference import InferenceCapabilities


def default_inference_registry():
    """The inference adapters the platform ships with.

    Each of these was a hand-written closure that repeated the same field, lease
    and role checks and hard-coded its own accepted fields, which is why a new
    library could only be adapted by editing this function. They now go through
    the one factory in :mod:`rsiplat.adapter_plugins` that an externally
    registered adapter goes through, so there is no check a built-in gets and a
    plugin does not. A configuration adds its own adapter with ``plugin``.
    """
    from rsiplat.inferencers.lmdeploy import LmdeployBatchAdapter
    from rsiplat.inferencers.sglang import SglangBatchAdapter
    from rsiplat.inferencers.vllm import VllmBatchAdapter
    registry=AdapterRegistry()
    register_class(registry,'inference','vllm_batch',VllmBatchAdapter)
    register_class(registry,'inference','sglang',SglangBatchAdapter)
    register_class(registry,'inference','lmdeploy',LmdeployBatchAdapter)
    return registry


def inference_adapter_from_config(configuration,*,registry=None,package_root=None):
    if not isinstance(configuration,Mapping):raise ValueError('inference configuration must be an object')
    registry=registry if registry is not None else default_inference_registry()
    configured=thaw_json(freeze_json(configuration))
    # Where this adapter's code comes from, if the configuration says. Resolved
    # before create() so an outside adapter reaches every check below.
    apply_plugin(registry,'inference',configured,package_root=package_root)
    adapter=registry.validate('inference',registry.create('inference',configured.get('adapter',''),configuration=configured))
    caps=adapter.capabilities()
    if not isinstance(caps,InferenceCapabilities) or caps.name!=configured.get('adapter'):
        raise ValueError('inference capability identity differs')
    if caps.asynchronous or caps.serving:raise ValueError('batch inference contract does not implement async or serving')
    required=configured.get('required_input_types',[])
    if (not isinstance(required,list) or any(not isinstance(name,str) or not name for name in required)
            or len(set(required))!=len(required) or not set(required)<=caps.input_types):
        raise ValueError('requested inference input types are unsupported')
    return adapter
