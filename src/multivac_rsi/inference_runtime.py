"""Explicit target inference factory selection; no Driver or scheduler choices."""
from collections.abc import Mapping
from multivac_rsi.adapters import AdapterRegistry
from multivac_rsi.config_snapshot import freeze_json, thaw_json
from multivac_rsi.inference import InferenceCapabilities


def default_inference_registry():
    from multivac_rsi.inferencers.vllm import VllmBatchAdapter
    from multivac_rsi.compute.lease import LeaseSpec,Role
    registry=AdapterRegistry()
    def factory(configuration):
        allowed={'adapter','lease','version','engine_args','sampling','dependencies','python','env','chat','triton_cache_manager','required_input_types'}
        if set(configuration)-allowed:raise ValueError('unknown vLLM inference configuration fields')
        lease=configuration.get('lease')
        if not isinstance(lease,Mapping) or set(lease)-{'image','timeout_s','gpu','gpu_mem_gb','cpu','mem_gb','disk_gb'}:
            raise ValueError('inference role is fixed; lease contains only supported resource fields')
        kwargs={key:configuration[key] for key in ('engine_args','sampling','dependencies','python','env','chat','triton_cache_manager') if key in configuration}
        return VllmBatchAdapter(LeaseSpec(role=Role.INFER,**lease),configuration['version'],**kwargs)
    registry.register('inference','vllm_batch',factory)
    def sglang_factory(configuration):
        from multivac_rsi.inferencers.sglang import SglangBatchAdapter
        allowed={'adapter','lease','version','engine_args','sampling','dependencies','python','env','chat','triton_cache_manager','required_input_types'}
        if set(configuration)-allowed:raise ValueError('unknown SGLang inference configuration fields')
        lease=configuration.get('lease')
        if not isinstance(lease,Mapping) or set(lease)-{'image','timeout_s','gpu','gpu_mem_gb','cpu','mem_gb','disk_gb'}:
            raise ValueError('inference role is fixed; lease contains only supported resource fields')
        kwargs={key:configuration[key] for key in ('engine_args','sampling','dependencies','python','env','chat','triton_cache_manager') if key in configuration}
        return SglangBatchAdapter(LeaseSpec(role=Role.INFER,**lease),configuration['version'],**kwargs)
    registry.register('inference','sglang',sglang_factory)
    def lmdeploy_factory(configuration):
        from multivac_rsi.inferencers.lmdeploy import LmdeployBatchAdapter
        allowed={'adapter','lease','version','backend','engine_args','sampling','dependencies','python','env','chat','triton_cache_manager','required_input_types'}
        if set(configuration)-allowed:raise ValueError('unknown LMDeploy inference configuration fields')
        lease=configuration.get('lease')
        if not isinstance(lease,Mapping) or set(lease)-{'image','timeout_s','gpu','gpu_mem_gb','cpu','mem_gb','disk_gb'}:
            raise ValueError('inference role is fixed; lease contains only supported resource fields')
        kwargs={key:configuration[key] for key in ('backend','engine_args','sampling','dependencies','python','env','chat','triton_cache_manager') if key in configuration}
        return LmdeployBatchAdapter(LeaseSpec(role=Role.INFER,**lease),configuration['version'],**kwargs)
    registry.register('inference','lmdeploy',lmdeploy_factory)
    def mlx_lm_factory(configuration):
        from multivac_rsi.inferencers.mlx_lm import MlxLmBatchAdapter
        allowed={'adapter','lease','version','sampling','dependencies','python','env','chat','required_input_types'}
        if set(configuration)-allowed:raise ValueError('unknown MLX-LM inference configuration fields')
        lease=configuration.get('lease')
        if not isinstance(lease,Mapping) or set(lease)-{'image','timeout_s','gpu','gpu_mem_gb','cpu','mem_gb','disk_gb'}:
            raise ValueError('inference role is fixed; lease contains only supported resource fields')
        kwargs={key:configuration[key] for key in ('sampling','dependencies','python','env','chat') if key in configuration}
        return MlxLmBatchAdapter(LeaseSpec(role=Role.INFER,**lease),configuration['version'],**kwargs)
    # No engine_args: mlx-lm's load takes a path and a trust_remote_code the
    # adapter pins off, so there is no engine configuration to pass through.
    registry.register('inference','mlx_lm',mlx_lm_factory)

    def tgi_factory(configuration):
        from multivac_rsi.inferencers.tgi import TgiBatchAdapter
        allowed={'adapter','lease','version','sampling','dependencies','python','env','chat',
                 'launcher','launcher_args','server_env','port','ready_timeout_s','request_timeout_s',
                 'triton_cache_manager','required_input_types'}
        if set(configuration)-allowed:raise ValueError('unknown TGI inference configuration fields')
        lease=configuration.get('lease')
        if not isinstance(lease,Mapping) or set(lease)-{'image','timeout_s','gpu','gpu_mem_gb','cpu','mem_gb','disk_gb'}:
            raise ValueError('inference role is fixed; lease contains only supported resource fields')
        kwargs={key:configuration[key] for key in ('sampling','dependencies','python','env','chat',
                'launcher','launcher_args','server_env','port','ready_timeout_s','request_timeout_s',
                'triton_cache_manager')
                if key in configuration}
        return TgiBatchAdapter(LeaseSpec(role=Role.INFER,**lease),configuration['version'],**kwargs)
    # No engine_args: TGI takes its engine configuration as launcher flags, and
    # launcher_args is that passage -- with the three the contract binds refused.
    registry.register('inference','tgi',tgi_factory)
    return registry


def inference_adapter_from_config(configuration,*,registry=None):
    if not isinstance(configuration,Mapping):raise ValueError('inference configuration must be an object')
    registry=registry if registry is not None else default_inference_registry()
    configured=thaw_json(freeze_json(configuration))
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
