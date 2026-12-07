"""Training configuration assembled once before the Agent starts."""
from collections.abc import Mapping
from pathlib import Path
import re

from multivac_rsi.config_snapshot import thaw_json, freeze_json
from multivac_rsi.training import TrainingRecipePolicy
from multivac_rsi.training_runtime import training_adapter_from_config, default_training_registry
from multivac_rsi.training_action import FAILURE_FEEDBACK, TrainingAction
from multivac_rsi.heldout_guard import HeldOutGuard
from multivac_rsi.workspace_inputs import workspace_relative
from multivac_rsi.operation_startup import has_retained_startup, startup_sources


#: The one shape ``training.sequence_length_floor`` may take: a run saying in
#: writing that the evaluation's context bound does not apply to it, and why.
#: There is no form that supplies a number -- the bound belongs to the
#: evaluation, and a training block that could name its own would be naming the
#: thing it is measured against.
def parse_sequence_length_floor(value):
    """``{'applies': False, 'reason': str}``, or absent. Anything else refused."""
    if not isinstance(value,Mapping) or 'sequence_length_floor' not in value:
        return None
    body=value['sequence_length_floor']
    if (not isinstance(body,Mapping) or set(body)!={'applies','reason'}
            or body['applies'] is not False):
        raise ValueError("training.sequence_length_floor takes {'applies': false, 'reason': <why>}: "
                         'the only thing it can say is that this run does not need the bound')
    reason=body['reason']
    if not isinstance(reason,str) or not reason.strip():
        raise ValueError('training.sequence_length_floor needs a non-empty reason: a run declining '
                         'a check has to say why, in writing, where a reader will find it')
    # Not the Agent's to turn off. A mutable pointer into this would let the
    # subject switch off the check that bounds what it may train on, which is
    # the whole reason the bound exists.
    for pointer in value.get('mutable_fields') or ():
        if str(pointer).startswith('/sequence_length_floor'):
            raise ValueError('training.sequence_length_floor cannot be a mutable field: the Agent '
                             'would be able to switch off the bound on its own training length')
    return {'applies':False,'reason':reason.strip()}


def parse_training_launch(value,config_dir):
    allowed={'adapter_config','alternative_adapters','model','recipe','mutable_fields','data_roots','assets','max_parallel',
             'max_data_bytes','max_request_bytes','allow_model_evolution','max_manifest_bytes','max_terminal_bytes',
             'failure_feedback','sequence_length_floor'}
    if not isinstance(value,Mapping) or set(value)-allowed:raise ValueError('unknown training launch fields')
    if not isinstance(value.get('adapter_config'),Mapping) or not isinstance(value['adapter_config'].get('adapter'),str):
        raise ValueError('training adapter_config must select an adapter')
    TrainingRecipePolicy(value.get('recipe'),value.get('mutable_fields',[]))
    parse_sequence_length_floor(value)
    result=thaw_json(freeze_json(value))
    result['alternative_adapters']=_alternative_adapters(value)
    def source(raw,*,optional=False):
        if (optional and isinstance(raw,Mapping) and set(raw)=={'path','sha256'}
                and raw['path']=='' and raw['sha256']==''):
            # One run configuration serves every generation of a self-iteration
            # chain, and generation 0 has no parent artifact to name. An asset
            # whose path and digest are both empty is that absence stated, not
            # a half-written asset: nothing is transferred and no input is bound.
            return None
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
        asset=source(raw,optional=True)
        if asset is not None:
            result['assets'][name]=asset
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


def _alternative_adapters(value):
    """The further training libraries this run permits, beyond adapter_config.

    Each entry carries a complete adapter configuration -- its own lease image,
    interpreter and dependency pins -- so a run offers a choice only among
    libraries whose runtime was configured and (with framework_images) probed.

    An entry may also carry its own ``recipe`` and ``mutable_fields``, because
    two training libraries do not share a parameter vocabulary: one framework's
    ``stage`` and ``finetuning_type`` mean nothing to another's config schema, so one
    base recipe cannot be the startup authority for both. An entry that omits
    them inherits the run's top-level recipe policy.
    """
    raw=value.get('alternative_adapters',[])
    if not isinstance(raw,(list,tuple)):
        raise ValueError('training alternative_adapters must be a list of adapter selections')
    names=[value['adapter_config']['adapter']]
    result=[]
    for item in raw:
        if not isinstance(item,Mapping) or set(item)-{'adapter_config','recipe','mutable_fields'}:
            raise ValueError('a training alternative selects an adapter_config and may set recipe and mutable_fields')
        config=item.get('adapter_config')
        if not isinstance(config,Mapping) or not isinstance(config.get('adapter'),str) or not config['adapter'].strip():
            raise ValueError('each training alternative adapter_config must select an adapter')
        if config['adapter'] in names:
            raise ValueError('training library is permitted twice: '+config['adapter'])
        names.append(config['adapter'])
        # Checked here, at startup, exactly like the top-level recipe policy.
        TrainingRecipePolicy(item.get('recipe',value.get('recipe')),
                             item.get('mutable_fields',value.get('mutable_fields',[])))
        result.append(thaw_json(freeze_json(item)))
    return result


def _permitted_selections(configuration):
    """The run's adapter configurations, the configured default first."""
    return [configuration['adapter_config'],
            *(item['adapter_config'] for item in configuration.get('alternative_adapters',[]))]


def configured_training_policies(configuration):
    """Each permitted library's recipe policy, by adapter name.

    The startup authority over the recipe is per library, because the parameter
    vocabulary is the library's and not the platform's.
    """
    policies={configuration['adapter_config']['adapter']:
              TrainingRecipePolicy(configuration['recipe'],configuration['mutable_fields'])}
    for item in configuration.get('alternative_adapters',[]):
        policies[item['adapter_config']['adapter']]=TrainingRecipePolicy(
            item.get('recipe',configuration['recipe']),
            item.get('mutable_fields',configuration['mutable_fields']))
    return policies


def selected_training_adapter(configuration,registry):
    if configuration['adapter'] in registry.names('training'):
        return training_adapter_from_config(configuration,registry=registry)
    return training_adapter_from_config(configuration,registry=default_training_registry())


def configured_training_adapters(configuration,registry):
    """Every training library this run permits, by adapter name."""
    adapters={}
    for config in _permitted_selections(configuration):
        adapter=selected_training_adapter(config,registry)
        name=adapter.capabilities().name
        if name in adapters:raise ValueError('training library is permitted twice: '+name)
        adapters[name]=adapter
    return adapters


def bind_configured_training(host,configuration,registry,*,restore_running=False,
                             sequence_bound=None):
    adapters=configured_training_adapters(configuration,registry)
    policies=configured_training_policies(configuration)
    default=configuration['adapter_config']['adapter']
    adapter=adapters[default]
    authority={'configuration':configuration,'run_authority_sha256':host.authority.fingerprint}
    restore_startup=bool(host.resumed and has_retained_startup(host.run_dir,'training'))
    refs,_,startup_sha=startup_sources(run_dir=host.run_dir,kind='training',authority=authority,
        sources={'model':configuration['model'],**{'asset.'+name:raw for name,raw in configuration['assets'].items()}},
        artifacts=host.artifacts,restore=restore_startup,max_bytes=configuration['max_manifest_bytes'])
    model=refs['model'];fixed={name:refs['asset.'+name] for name in configuration['assets']}
    broker=host.evaluation_session()
    if broker is None:raise ValueError('training requires a configured submission workspace')
    action=TrainingAction(adapter=adapter,adapters=adapters,service=host.agent_context().train,artifacts=host.artifacts,
        model=model,policy=policies[default],policies=policies,
        workroot=broker.workroot,run_dir=host.run_dir/'control/training',journal=host.trajectory_journal(),
        startup_authority=authority,restore_terminal=restore_startup and not restore_running,ledger=host.ledger,
        restore_running=restore_running,recovery_host=host if restore_running else None,
        fixed_inputs=fixed,failure_feedback=configuration.get('failure_feedback','code'),
        held_out_guard=HeldOutGuard.load(host.run_dir),sequence_bound=sequence_bound,
        **{name:configuration[name] for name in ('data_roots','max_parallel','max_data_bytes','max_request_bytes','allow_model_evolution','max_manifest_bytes','max_terminal_bytes')})
    host.bind_training_action(action)
    action.bind_evaluator(broker)
    host.trajectory_journal().append('training_configured',recipe_policy_sha256=action.policy.sha256,
                                    startup_manifest_sha256=startup_sha,
                                    model_sha256=model.sha256,adapter=adapter.capabilities().name,
                                    permitted_adapters=sorted(adapters),
                                    recipe_policy_sha256_by_adapter={name:item.sha256 for name,item in sorted(policies.items())},
                                    adapter_images={name:item.lease.image for name,item in sorted(adapters.items())})
    return action
