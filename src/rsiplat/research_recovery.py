"""Read-only research preflight before a recreated Agent worker is allocated."""
import json
from pathlib import Path
from rsiplat.artifacts import ArtifactStore
from rsiplat.budget import Ledger,Budget,LedgerKind
from rsiplat.run_authority import RunAuthority,SCHEMA_VERSION
from rsiplat.spec import TaskSpec
from rsiplat.config_snapshot import thaw_json
from rsiplat.operation_startup import startup_sources
from rsiplat.operation_evidence import OperationEvidence
from rsiplat.training_action import TrainingAction
from rsiplat.training_launch import selected_training_adapter
from rsiplat.training import TrainingRecipePolicy
from rsiplat.inference_action import InferenceAction
from rsiplat.inference_launch import selected_inference_adapter
from rsiplat.candidate_catalog import CandidateCatalog
from rsiplat.candidate import Candidate
from rsiplat.evaluation_handoff import EvaluationHandoffs


def preflight_terminal_research(config,registry):
    if not (config.training or config.inference):return
    root=Path(config.run_dir)
    path=root/'control/authority.json'
    if path.is_symlink() or not path.is_file():raise ValueError('research recovery authority missing or linked')
    document=json.loads(path.read_text(encoding='utf-8'));authority=RunAuthority(document['configuration'])
    if document.get('schema_version')!=SCHEMA_VERSION or document.get('sha256')!=authority.fingerprint:
        raise ValueError('research recovery authority integrity differs')
    ledger_path=root/'ledger.jsonl'
    if ledger_path.is_symlink() or not ledger_path.is_file():raise ValueError('research recovery ledger missing or linked')
    ledger=Ledger(ledger_path,load_existing=True)
    if not any(entry.ref=='budget.start' for entry in ledger.of_kind(LedgerKind.NOTE)):
        raise ValueError('research recovery budget start is missing')
    Budget.resume(TaskSpec.from_dict(authority.to_dict()['task_spec']).budget,ledger)
    if not (root/'artifacts').is_dir():raise ValueError('retained research artifact store missing')
    artifacts=ArtifactStore(root/'artifacts');jobs={}
    if config.training:
        cfg=thaw_json(config.training);bound={'configuration':cfg,'run_authority_sha256':authority.fingerprint}
        refs,_,_=startup_sources(run_dir=root,kind='training',authority=bound,
            sources={'model':cfg['model'],**{'asset.'+name:value for name,value in cfg['assets'].items()}},
            artifacts=artifacts,restore=True,max_bytes=cfg['max_manifest_bytes'])
        evidence=OperationEvidence(kind='training',root=root/'control/training',authority=bound,
            max_bytes=cfg['max_manifest_bytes'],max_terminal_bytes=cfg['max_terminal_bytes'])
        jobs=TrainingAction.validate_retained_snapshots(evidence.terminal_snapshots(artifacts=artifacts,ledger=ledger),
            adapter=selected_training_adapter(cfg['adapter_config'],registry),
            policy=TrainingRecipePolicy(cfg['recipe'],cfg['mutable_fields']),allow_model_evolution=cfg['allow_model_evolution'])
        for entry in jobs.values():
            if entry['request'].get('base_job_id') is None and entry['plan'].metadata['requested_model_sha256']!=refs['model'].sha256:
                raise ValueError('retained training initial model differs')
        handoffs=EvaluationHandoffs(root=root/'control/training_handoffs',
            authority={'operation_authority_sha256':evidence.authority_sha256},artifacts=artifacts,journal=None,
            restore=True,ledger=ledger,max_bytes=cfg['max_manifest_bytes'],max_terminal_bytes=cfg['max_terminal_bytes'])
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
        adapter=selected_inference_adapter(cfg['adapter_config'],registry)
        evidence=OperationEvidence(kind='inference',root=root/'control/inference',authority=bound,
            max_bytes=cfg['max_manifest_bytes'],max_terminal_bytes=cfg['max_terminal_bytes'])
        for snapshot in evidence.terminal_snapshots(artifacts=artifacts,ledger=ledger):
            InferenceAction.validate_retained_snapshot(snapshot,catalog=catalog,adapter=adapter,artifacts=artifacts)
