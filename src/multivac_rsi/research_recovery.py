"""Read-only research preflight before a recreated Agent worker is allocated."""
import json
from pathlib import Path
from multivac_rsi.artifacts import ArtifactStore
from multivac_rsi.budget import Ledger,Budget,LedgerKind
from multivac_rsi.run_authority import RunAuthority,SCHEMA_VERSION
from multivac_rsi.spec import TaskSpec
from multivac_rsi.config_snapshot import thaw_json
from multivac_rsi.operation_startup import startup_sources
from multivac_rsi.operation_evidence import OperationEvidence
from multivac_rsi.training_action import TrainingAction
from multivac_rsi.training_launch import selected_training_adapter
from multivac_rsi.training import TrainingRecipePolicy
from multivac_rsi.inference_action import InferenceAction
from multivac_rsi.inference_launch import selected_inference_adapter
from multivac_rsi.candidate_catalog import CandidateCatalog
from multivac_rsi.candidate import Candidate
from multivac_rsi.evaluation_handoff import EvaluationHandoffs
from multivac_rsi.workspace_inputs import workspace_relative
from multivac_rsi import legacy_identifiers


def preflight_terminal_research(config,registry):
    return preflight_research(config,registry)


def preflight_research(config,registry,*,recover_running=False):
    """Verify original research evidence before constructing any compute backend."""
    if type(recover_running) is not bool:raise ValueError('recover_running must be boolean')
    if not (config.training or config.inference):return
    root=Path(config.run_dir)
    path=root/'control/authority.json'
    if path.is_symlink() or not path.is_file():raise ValueError('research recovery authority missing or linked')
    document=json.loads(path.read_text(encoding='utf-8'));authority=RunAuthority(document['configuration'])
    if legacy_identifiers.current(document.get('schema_version'))!=SCHEMA_VERSION or document.get('sha256')!=authority.fingerprint:
        raise ValueError('research recovery authority integrity differs')
    ledger_path=root/'ledger.jsonl'
    if ledger_path.is_symlink() or not ledger_path.is_file():raise ValueError('research recovery ledger missing or linked')
    ledger=Ledger(ledger_path,load_existing=True)
    if not any(entry.ref=='budget.start' for entry in ledger.of_kind(LedgerKind.NOTE)):
        raise ValueError('research recovery budget start is missing')
    task=TaskSpec.from_dict(authority.to_dict()['task_spec'])
    Budget.resume(task.budget,ledger)
    retention=None
    if recover_running:
        from multivac_rsi.compute.retention_journal import RetentionJournal
        retention_root=root/'control/compute_leases'
        if not retention_root.is_dir():raise ValueError('retained compute journal missing')
        settings=task.extra.get('compute_retention',{})
        if not isinstance(settings,dict) or set(settings)-{'max_checkpoint_bytes'}:
            raise ValueError('compute_retention accepts only max_checkpoint_bytes')
        retention=RetentionJournal(retention_root,ledger,{'run_authority_sha256':authority.fingerprint},
            max_checkpoint_bytes=settings.get('max_checkpoint_bytes',4194304))
    if not (root/'artifacts').is_dir():raise ValueError('retained research artifact store missing')
    artifacts=ArtifactStore(root/'artifacts');jobs={}
    if config.training:
        cfg=thaw_json(config.training);bound={'configuration':cfg,'run_authority_sha256':authority.fingerprint}
        refs,_,_=startup_sources(run_dir=root,kind='training',authority=bound,
            sources={'model':cfg['model'],**{'asset.'+name:value for name,value in cfg['assets'].items()}},
            artifacts=artifacts,restore=True,max_bytes=cfg['max_manifest_bytes'])
        evidence=OperationEvidence(kind='training',root=root/'control/training',authority=bound,
            max_bytes=cfg['max_manifest_bytes'],max_terminal_bytes=cfg['max_terminal_bytes'])
        from multivac_rsi.training_launch import configured_training_adapters, configured_training_policies
        adapters=configured_training_adapters(cfg,registry)
        policies=configured_training_policies(cfg)
        adapter=adapters[cfg['adapter_config']['adapter']]
        policy=policies[cfg['adapter_config']['adapter']]
        if recover_running:
            jobs,_=TrainingAction.prepare_running_restore(evidence=evidence,adapter=adapter,adapters=adapters,policy=policy,policies=policies,
                model=refs['model'],artifacts=artifacts,fixed_inputs={name:refs['asset.'+name] for name in cfg['assets']},
                data_roots=tuple(workspace_relative(value) for value in cfg['data_roots']),allow_model_evolution=cfg['allow_model_evolution'],
                ledger=ledger,retention_journal=retention)
        else:
            # The proof that this run gave some of these outputs up on purpose.
            # This preflight runs on every resume, before any backend is built,
            # and ``terminal`` is the only recovery mode a formal run may
            # select, so a resume that cannot say so dies right here: measured
            # FileNotFoundError on the first retained candidate the weight
            # retention budget released, naming neither the budget nor the row
            # that recorded it. The ledger is the run's own
            # (``training_action.released_outputs``), and only an output that is
            # not on disk is excused -- a digest or size that differs still
            # refuses (``operation_evidence._terminal_snapshot``).
            jobs=TrainingAction.validate_retained_snapshots(evidence.terminal_snapshots(artifacts=artifacts,ledger=ledger,
                given_up=TrainingAction.released_outputs(evidence.root)),
                adapter=adapter,adapters=adapters,policy=policy,policies=policies,allow_model_evolution=cfg['allow_model_evolution'])
        for entry in jobs.values():
            if entry['request'].get('base_job_id') is None and entry['plan'].metadata['requested_model_sha256']!=refs['model'].sha256:
                raise ValueError('retained training initial model differs')
        handoffs=EvaluationHandoffs(root=root/'control/training_handoffs',
            authority={'operation_authority_sha256':evidence.authority_sha256},artifacts=artifacts,journal=None,
            restore=True,ledger=ledger,max_bytes=cfg['max_manifest_bytes'],max_terminal_bytes=cfg['max_terminal_bytes'],
            given_up=TrainingAction.released_outputs(evidence.root))
        handoffs.validate_retained_sources(lambda payload:TrainingAction.validate_handoff_source(payload,jobs))
    if config.inference:
        cfg=thaw_json(config.inference);bound={'configuration':cfg,'run_authority_sha256':authority.fingerprint};models={}
        if cfg['models']:
            _,payload,_=startup_sources(run_dir=root,kind='inference',authority=bound,
                sources={'model.'+name:value for name,value in cfg['models'].items()},artifacts=artifacts,
                restore=True,max_bytes=cfg['max_manifest_bytes'])
            models={name:Candidate.from_dict(value) for name,value in payload['models'].items()}
        def completed(identifier):
            entry=jobs.get(identifier)
            if entry is None or entry['state']!='completed' or entry['candidate'] is None:
                raise ValueError('retained inference training source is not completed and owned')
            return entry['candidate']
        catalog=CandidateCatalog(models,{'training':completed} if cfg['training_outputs'] else {})
        from multivac_rsi.inference_launch import configured_inference_adapters
        infer_adapters=configured_inference_adapters(cfg,registry)
        adapter=infer_adapters[cfg['adapter_config']['adapter']]
        evidence=OperationEvidence(kind='inference',root=root/'control/inference',authority=bound,
            max_bytes=cfg['max_manifest_bytes'],max_terminal_bytes=cfg['max_terminal_bytes'])
        if recover_running:
            InferenceAction.prepare_running_restore(evidence=evidence,adapter=adapter,adapters=infer_adapters,catalog=catalog,artifacts=artifacts,
                input_roots=tuple(workspace_relative(value) for value in cfg['input_roots']),ledger=ledger,retention_journal=retention)
        else:
            # Same ledger, same reason as the training side above. An inference
            # product is not a weight set today (the budget counts
            # ``weight_sets.PRODUCT_DIRS`` only), so this is the gap closed
            # before it opens rather than a measured failure.
            for snapshot in evidence.terminal_snapshots(artifacts=artifacts,ledger=ledger,
                    given_up=TrainingAction.released_outputs(evidence.root)):
                InferenceAction.validate_retained_snapshot(snapshot,catalog=catalog,adapter=adapter,adapters=infer_adapters,artifacts=artifacts)
