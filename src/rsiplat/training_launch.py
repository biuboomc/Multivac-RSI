"""Training configuration assembled once before the Agent starts."""
from collections.abc import Mapping
from pathlib import Path
import re

from rsiplat.config_snapshot import thaw_json, freeze_json
from rsiplat.training import TrainingRecipePolicy
from rsiplat.training_runtime import training_adapter_from_config, default_training_registry
from rsiplat.training_action import FAILURE_FEEDBACK, TrainingAction
from rsiplat.workspace_inputs import workspace_relative
from rsiplat.operation_startup import startup_sources


def parse_training_launch(value,config_dir):
    allowed={'adapter_config','model','recipe','mutable_fields','data_roots','assets','max_parallel',
             'max_data_bytes','max_request_bytes','allow_model_evolution','max_manifest_bytes','max_terminal_bytes',
             'failure_feedback'}
    if not isinstance(value,Mapping) or set(value)-allowed:raise ValueError('unknown training launch fields')
    if not isinstance(value.get('adapter_config'),Mapping) or not isinstance(value['adapter_config'].get('adapter'),str):
        raise ValueError('training adapter_config must select an adapter')
    TrainingRecipePolicy(value.get('recipe'),value.get('mutable_fields',[]))
    result=thaw_json(freeze_json(value))
    def source(raw):
        if (not isinstance(raw,Mapping) or set(raw)!={'path','sha256'} or not isinstance(raw['path'],str)
                or not raw['path'].strip() or not isinstance(raw['sha256'],str) or not re.fullmatch(r'[a-f0-9]{64}',raw['sha256'])):
            raise ValueError('training asset requires a path and sha256')
        return {'path':str((Path(config_dir)/raw['path']).resolve()),'sha256':raw['sha256']}
    result['model']=source(value.get('model'))
    assets=value.get('assets',{})
    if not isinstance(assets,Mapping):raise ValueError('training assets must be an object')
    result['assets']={}
    for name,raw in assets.items():
        if not isinstance(name,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}',name) or name in {'model','data','recipe'}:
            raise ValueError('training asset name is invalid or reserved')
        result['assets'][name]=source(raw)
    roots=value.get('data_roots',['data'])
    if not isinstance(roots,(list,tuple)) or not roots or len(set(roots))!=len(roots):raise ValueError('training data_roots must be a distinct list')
    result['data_roots']=[str(workspace_relative(root)) for root in roots]
    for name,default in [('max_parallel',1),('max_data_bytes',268435456),('max_request_bytes',65536),('max_manifest_bytes',4194304),('max_terminal_bytes',8388608)]:
        amount=value.get(name,default)
        if type(amount) is not int or amount<1:raise ValueError('training limits must be positive integers')
        result[name]=amount
    evolution=value.get('allow_model_evolution',False)
    if type(evolution) is not bool:raise ValueError('allow_model_evolution must be boolean')
    result['allow_model_evolution']=evolution
    if 'failure_feedback' in value:
        if value['failure_feedback'] not in FAILURE_FEEDBACK:raise ValueError('training failure_feedback must be code or stderr_tail')
        result['failure_feedback']=value['failure_feedback']
    result['mutable_fields']=list(value.get('mutable_fields',[]))
    return result


def selected_training_adapter(configuration,registry):
    if configuration['adapter'] in registry.names('training'):
        return training_adapter_from_config(configuration,registry=registry)
    return training_adapter_from_config(configuration,registry=default_training_registry())


def bind_configured_training(host,configuration,registry,*,restore_running=False):
    adapter=selected_training_adapter(configuration['adapter_config'],registry)
    authority={'configuration':configuration,'run_authority_sha256':host.authority.fingerprint}
    refs,_,startup_sha=startup_sources(run_dir=host.run_dir,kind='training',authority=authority,
        sources={'model':configuration['model'],**{'asset.'+name:raw for name,raw in configuration['assets'].items()}},
        artifacts=host.artifacts,restore=host.resumed,max_bytes=configuration['max_manifest_bytes'])
    model=refs['model'];fixed={name:refs['asset.'+name] for name in configuration['assets']}
    broker=host.evaluation_session()
    if broker is None:raise ValueError('training requires a configured submission workspace')
    action=TrainingAction(adapter=adapter,service=host.agent_context().train,artifacts=host.artifacts,
        model=model,policy=TrainingRecipePolicy(configuration['recipe'],configuration['mutable_fields']),
        workroot=broker.workroot,run_dir=host.run_dir/'control/training',journal=host.trajectory_journal(),
        startup_authority=authority,restore_terminal=host.resumed and not restore_running,ledger=host.ledger,
        restore_running=restore_running,recovery_host=host if restore_running else None,
        fixed_inputs=fixed,failure_feedback=configuration.get('failure_feedback','code'),
        **{name:configuration[name] for name in ('data_roots','max_parallel','max_data_bytes','max_request_bytes','allow_model_evolution','max_manifest_bytes','max_terminal_bytes')})
    host.bind_training_action(action)
    action.bind_evaluator(broker)
    host.trajectory_journal().append('training_configured',recipe_policy_sha256=action.policy.sha256,
                                    startup_manifest_sha256=startup_sha,
                                    model_sha256=model.sha256,adapter=adapter.capabilities().name)
    return action
