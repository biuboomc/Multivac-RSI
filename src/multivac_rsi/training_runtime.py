"""Host assembly of explicitly configured training plugins."""
from collections.abc import Mapping
from multivac_rsi.adapters import AdapterRegistry
from multivac_rsi.config_snapshot import freeze_json, thaw_json
from multivac_rsi.training import TrainingCapabilities


def default_training_registry():
    from multivac_rsi.trainers.llamafactory import LlamaFactoryAdapter
    from multivac_rsi.compute.lease import LeaseSpec, Role
    registry=AdapterRegistry()
    def factory(configuration):
        allowed={'adapter','lease','version','dependencies','python','command','env','required_algorithms'}
        if set(configuration)-allowed:raise ValueError('unknown LlamaFactory configuration fields')
        lease=configuration.get('lease')
        if not isinstance(lease,Mapping) or 'role' in lease:raise ValueError('training lease contains resource fields; role is fixed')
        kwargs={name:configuration[name] for name in ('dependencies','python','command','env') if name in configuration}
        return LlamaFactoryAdapter(LeaseSpec(role=Role.TRAIN,**lease),configuration['version'],**kwargs)
    registry.register('training','llamafactory',factory)
    def swift_factory(configuration):
        from multivac_rsi.trainers.ms_swift import MsSwiftAdapter
        allowed={'adapter','lease','version','dependencies','python','command','env','required_algorithms'}
        if set(configuration)-allowed:raise ValueError('unknown ms-swift configuration fields')
        lease=configuration.get('lease')
        if not isinstance(lease,Mapping) or 'role' in lease:raise ValueError('training lease contains resource fields; role is fixed')
        kwargs={name:configuration[name] for name in ('dependencies','python','command','env') if name in configuration}
        return MsSwiftAdapter(LeaseSpec(role=Role.TRAIN,**lease),configuration['version'],**kwargs)
    registry.register('training','ms_swift',swift_factory)
    def trl_factory(configuration):
        from multivac_rsi.trainers.trl import TrlSftAdapter
        allowed={'adapter','lease','version','dependencies','python','command','env','required_algorithms',
            'triton_cache_manager','max_dropped_fraction'}
        if set(configuration)-allowed:raise ValueError('unknown TRL configuration fields')
        lease=configuration.get('lease')
        if not isinstance(lease,Mapping) or 'role' in lease:raise ValueError('training lease contains resource fields; role is fixed')
        kwargs={name:configuration[name] for name in ('dependencies','python','command','env','triton_cache_manager','max_dropped_fraction') if name in configuration}
        return TrlSftAdapter(LeaseSpec(role=Role.TRAIN,**lease),configuration['version'],**kwargs)
    registry.register('training','trl',trl_factory)
    def method_factory(configuration):
        from multivac_rsi.trainers.python_method import PythonMethodAdapter
        allowed={'adapter','lease','algorithm','entrypoint','output_subdir','required_output_files',
            'nonempty_output_globs','python','dependencies','env','arguments','input_paths','output_path','output_type','required_algorithms'}
        if set(configuration)-allowed:raise ValueError('unknown Python method configuration fields')
        lease=configuration.get('lease')
        if not isinstance(lease,Mapping) or 'role' in lease:raise ValueError('method training lease role is fixed')
        kwargs={name:configuration[name] for name in allowed-{'adapter','lease','required_algorithms'} if name in configuration}
        return PythonMethodAdapter(lease=LeaseSpec(role=Role.TRAIN,**lease),**kwargs)
    registry.register('training','python_method',method_factory)
    def pinned_factory(configuration):
        from multivac_rsi.trainers.pinned_program import PinnedProgramAdapter
        allowed={'adapter','lease','algorithm','program','program_sha256','arguments','python','dependencies','env',
            'data_required_files','required_output_files','nonempty_output_globs','documentation','required_algorithms',
            'triton_cache_manager'}
        if set(configuration)-allowed:raise ValueError('unknown pinned program configuration fields')
        lease=configuration.get('lease')
        if not isinstance(lease,Mapping) or 'role' in lease:raise ValueError('pinned program training lease role is fixed')
        kwargs={name:configuration[name] for name in allowed-{'adapter','lease','required_algorithms'} if name in configuration}
        return PinnedProgramAdapter(lease=LeaseSpec(role=Role.TRAIN,**lease),**kwargs)
    registry.register('training','pinned_program',pinned_factory)
    return registry


def training_adapter_from_config(configuration,*,registry=None):
    if not isinstance(configuration,Mapping):raise ValueError('training configuration must be an object')
    registry=registry if registry is not None else default_training_registry()
    configured=thaw_json(freeze_json(configuration))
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
