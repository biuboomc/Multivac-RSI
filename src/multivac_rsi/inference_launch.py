"""Startup binding of inference environment, model catalog and input roots."""
from pathlib import Path
from collections.abc import Mapping
import re
from multivac_rsi.config_snapshot import thaw_json,freeze_json
from multivac_rsi.candidate import Candidate,CandidateKind
from multivac_rsi.candidate_catalog import CandidateCatalog
from multivac_rsi.inference_action import InferenceAction
from multivac_rsi.inference_runtime import inference_adapter_from_config,default_inference_registry
from multivac_rsi.workspace_inputs import workspace_relative
from multivac_rsi.operation_startup import has_retained_startup, startup_sources
from dataclasses import asdict


def parse_inference_launch(value,config_dir):
    allowed={'adapter_config','alternative_adapters','models','training_outputs','input_roots','max_items_bytes','max_request_bytes','max_result_bytes','max_parallel','max_manifest_bytes','max_terminal_bytes','failure_feedback'}
    if not isinstance(value,Mapping) or set(value)-allowed or not isinstance(value.get('adapter_config'),Mapping):
        raise ValueError('inference configuration fields are invalid')
    if not isinstance(value['adapter_config'].get('adapter'),str):
        raise ValueError('inference adapter_config must select an adapter')
    result=thaw_json(freeze_json(value));models=value.get('models',{})
    result['alternative_adapters']=_alternative_adapters(value)
    if not isinstance(models,Mapping):raise ValueError('inference models must be declared names')
    result['models']={}
    for name,model in models.items():
        if (not isinstance(name,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}',name)
                or not isinstance(model,Mapping) or set(model)!={'path','sha256'} or not isinstance(model['path'],str)
                or not model['path'].strip() or not isinstance(model['sha256'],str) or not re.fullmatch(r'[a-f0-9]{64}',model['sha256'])):
            raise ValueError('inference model declarations require safe names, paths and sha256')
        result['models'][name]={'path':str((Path(config_dir)/model['path']).resolve()),'sha256':model['sha256']}
    enabled=value.get('training_outputs',False)
    if type(enabled) is not bool or not (models or enabled):raise ValueError('inference must select authorized model sources')
    result['training_outputs']=enabled
    if value.get('failure_feedback','code') not in ('code','stderr_tail'):raise ValueError('inference failure_feedback must be code or stderr_tail')
    roots=value.get('input_roots',['queries'])
    if not isinstance(roots,(list,tuple)) or not roots:raise ValueError('inference input roots must be declared')
    result['input_roots']=[str(workspace_relative(root)) for root in roots]
    for name,default in [('max_items_bytes',1048576),('max_request_bytes',65536),('max_result_bytes',4194304),('max_parallel',1),('max_manifest_bytes',4194304),('max_terminal_bytes',8388608)]:
        amount=value.get(name,default)
        if type(amount) is not int or amount<1:raise ValueError('inference limits must be positive integers')
        result[name]=amount
    return result


def _alternative_adapters(value):
    """The further inference libraries this run permits, beyond adapter_config.

    Each entry is a complete adapter configuration -- its own lease image,
    interpreter and dependency pins -- so a run offers a choice only among
    libraries whose runtime was configured and (with framework_images) probed.
    """
    raw=value.get('alternative_adapters',[])
    if not isinstance(raw,(list,tuple)):
        raise ValueError('inference alternative_adapters must be a list of adapter selections')
    names=[value['adapter_config']['adapter']]
    result=[]
    for item in raw:
        if not isinstance(item,Mapping) or set(item)-{'adapter_config'}:
            raise ValueError('an inference alternative selects only an adapter_config')
        config=item.get('adapter_config')
        if not isinstance(config,Mapping) or not isinstance(config.get('adapter'),str) or not config['adapter'].strip():
            raise ValueError('each inference alternative adapter_config must select an adapter')
        if config['adapter'] in names:
            raise ValueError('inference library is permitted twice: '+config['adapter'])
        names.append(config['adapter'])
        result.append(thaw_json(freeze_json(item)))
    return result


def selected_inference_adapter(config,registry):
    selected=registry if config['adapter'] in registry.names('inference') else default_inference_registry()
    return inference_adapter_from_config(config,registry=selected)


def configured_inference_adapters(configuration,registry):
    """Every inference library this run permits, by adapter name."""
    adapters={}
    for config in [configuration['adapter_config'],
                   *(item['adapter_config'] for item in configuration.get('alternative_adapters',[]))]:
        adapter=selected_inference_adapter(config,registry)
        name=adapter.capabilities().name
        if name in adapters:raise ValueError('inference library is permitted twice: '+name)
        adapters[name]=adapter
    return adapters


def bind_configured_inference(host,configuration,registry,*,restore_running=False):
    adapters=configured_inference_adapters(configuration,registry)
    adapter=adapters[configuration['adapter_config']['adapter']]
    authority={'configuration':configuration,'run_authority_sha256':host.authority.fingerprint}
    restore_startup=bool(host.resumed and has_retained_startup(host.run_dir,'inference'))
    models={};startup_sha=None
    if configuration['models']:
        refs,payload,startup_sha=startup_sources(run_dir=host.run_dir,kind='inference',authority=authority,
            sources={'model.'+name:source for name,source in configuration['models'].items()},artifacts=host.artifacts,
            restore=restore_startup,max_bytes=configuration['max_manifest_bytes'],
            payload_factory=lambda refs:{'models':{name:Candidate.new(CandidateKind.WEIGHTS,[refs['model.'+name]]).to_dict()
                for name in configuration['models']}})
        if set(payload)!= {'models'} or set(payload['models'])!=set(configuration['models']):raise ValueError('retained model catalog differs')
        for name,raw in payload['models'].items():
            candidate=Candidate.from_dict(raw)
            if candidate.kind is not CandidateKind.WEIGHTS or [asdict(ref) for ref in candidate.artifacts]!=[asdict(refs['model.'+name])]:
                raise ValueError('retained model catalog artifacts differ')
            models[name]=candidate
    resolvers={};source_descriptions={}
    if configuration['training_outputs']:
        training=host.training_action()
        if training is None:raise ValueError('inference training model source requires configured training')
        resolvers['training']=training.candidate_for_job
        source_descriptions['training']='source_id is a completed owned training job_id returned by train.status or train.wait, not a candidate ID.'
    broker=host.evaluation_session()
    if broker is None:raise ValueError('inference requires the submission workspace')
    action=InferenceAction(adapter=adapter,adapters=adapters,service=host.agent_context().infer,artifacts=host.artifacts,
        catalog=CandidateCatalog(models,resolvers,source_descriptions),workroot=broker.workroot,run_dir=host.run_dir/'control/inference',
        startup_authority=authority,restore_terminal=restore_startup and not restore_running,ledger=host.ledger,
        restore_running=restore_running,recovery_host=host if restore_running else None,
        journal=host.trajectory_journal(),failure_feedback=configuration.get('failure_feedback','code'),**{name:configuration[name] for name in ('input_roots','max_items_bytes','max_request_bytes','max_result_bytes','max_parallel','max_manifest_bytes','max_terminal_bytes')})
    host.bind_inference_action(action)
    host.trajectory_journal().append('inference_configured',adapter=adapter.capabilities().name,startup_manifest_sha256=startup_sha,
        permitted_adapters=sorted(adapters),
        adapter_images={name:item.lease.image for name,item in sorted(adapters.items())})
    return action
