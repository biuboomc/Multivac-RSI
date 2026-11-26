"""Private immutable operation inputs; recovery never reconstructs Agent intent."""
from collections.abc import Mapping
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import re
from multivac_rsi.candidate import ArtifactRef
from multivac_rsi.config_snapshot import freeze_json,thaw_json
from multivac_rsi import legacy_identifiers


def _encoded(value):
    return json.dumps(thaw_json(freeze_json(value)),sort_keys=True,separators=(',',':'),
                      ensure_ascii=False,allow_nan=False).encode('utf-8')


def _digest(value):return hashlib.sha256(_encoded(value)).hexdigest()


def _resolve_retained(artifacts,ref,given_up):
    """The retained reference's path, or ``None`` when the run released it.

    A retained reference has three states, not two. It resolves; or it is gone
    and nobody meant it to be, which is what this verification exists to catch;
    or the run gave it up on purpose and can prove it, which is a state to
    record rather than a seal to refuse.

    The third one is what the weight retention budget produces: it gives up the
    generations a run has moved past (:mod:`multivac_rsi.weight_sets`), and a
    thirty-round run at the default ceiling has released twenty-eight of them.
    Measured before this existed: any resume of such a run died on the first
    one, with ``KeyError: unknown artifact art-...`` and nothing naming the
    budget -- so the budget's own named refusal was unreachable and the run
    could not be rebuilt at all.

    ``given_up`` is the proof and the caller owns it, read from the run's own
    eviction ledger (:func:`multivac_rsi.storage.evicted_artifacts`, through
    ``training_action.TrainingAction.released_outputs``). Only "not on disk" is
    excused by it: a ``KeyError`` from a store that never resolved the id --
    which is every restored run, whose index starts empty -- and a
    ``FileNotFoundError`` from one that had. A ``ValueError`` is never excused;
    a digest that differs, a size that differs or a path that escaped the store
    is the tampering this check is for, and a run cannot license it by writing
    the id into its own ledger.

    A caller that passes no proof gets the old two states, which is right
    wherever the reference cannot have been released: the budget never gives up
    an unclaimed collection output or the newest unfinished job's inputs
    (:data:`multivac_rsi.weight_sets.PROTECTIONS`), so the restore of an
    interrupted job resolves them as before.
    """
    try:
        return artifacts.resolve(ref)
    except (KeyError,FileNotFoundError):
        if ref.id not in given_up:raise
        return None


class OperationEvidence:
    def __init__(self,*,kind,root,authority,max_bytes=4194304,max_terminal_bytes=8388608,reserved_files=()):
        if not isinstance(kind,str) or not kind:raise ValueError('operation kind is required')
        if not isinstance(authority,Mapping) or not authority:raise ValueError('operation startup authority is required')
        if any(type(value) is not int or value<1 for value in (max_bytes,max_terminal_bytes)):raise ValueError('operation evidence limits must be positive')
        self.kind=kind;self.root=Path(root).resolve(strict=True)
        self.authority_sha256=_digest(authority);self.max_bytes=max_bytes
        self.max_terminal_bytes=max_terminal_bytes
        # Registry-owned files that share the root; every other entry is an operation folder.
        self.reserved_files=frozenset(reserved_files)

    def _path(self,identifier):
        if not isinstance(identifier,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}',identifier):
            raise ValueError('operation manifest identity is invalid')
        folder=self.root/identifier
        if folder.is_symlink() or getattr(folder,'is_junction',lambda:False)():raise ValueError('operation manifest directory is linked')
        return folder/'manifest.json'

    def commit(self,identifier,binding,payload,inputs):
        if not isinstance(binding,str) or not re.fullmatch('[a-f0-9]{64}',binding):raise ValueError('operation binding must be sha256')
        if not isinstance(payload,Mapping) or not isinstance(inputs,Mapping) or not inputs:
            raise ValueError('operation payload and input references are required')
        if any(not isinstance(name,str) or not name or not isinstance(ref,ArtifactRef) for name,ref in inputs.items()):
            raise TypeError('operation inputs must be typed artifact references')
        body={'schema_version':'multivac_rsi.operation_manifest.v1','kind':self.kind,'request_id':identifier,
              'binding_sha256':binding,'authority_sha256':self.authority_sha256,'payload':payload,
              'inputs':{name:asdict(ref) for name,ref in inputs.items()}}
        sha=_digest(body);encoded=_encoded({'manifest':body,'manifest_sha256':sha})
        if len(encoded)>self.max_bytes:raise ValueError('operation manifest exceeds configured size limit')
        path=self._path(identifier);path.parent.mkdir(exist_ok=True)
        # Exclusive publication precedes execution. An interrupted/abandoned
        # publication is not permission to run the request again.
        with path.open('xb') as stream:
            stream.write(encoded);stream.flush();os.fsync(stream.fileno())
        return sha

    def control_directory_for(self,identifier):
        """Host-only canonical directory for evidence extensions."""
        return self._path(identifier).parent

    def validate_binding(self,identifier,*,expected_sha256):
        """Verify committed authority before admitting operation resources."""
        if not isinstance(expected_sha256,str) or not re.fullmatch('[a-f0-9]{64}',expected_sha256):
            raise ValueError('operation manifest expected identity is required')
        path=self._path(identifier)
        if path.is_symlink() or not path.is_file():raise ValueError('operation manifest missing or linked')
        with path.open('rb') as stream:raw=stream.read(self.max_bytes+1)
        if len(raw)>self.max_bytes:raise ValueError('operation manifest exceeds configured size limit')
        envelope=json.loads(raw)
        if not isinstance(envelope,dict) or set(envelope)!={'manifest','manifest_sha256'}:
            raise ValueError('operation manifest envelope differs')
        body=envelope['manifest']
        required={'schema_version','kind','request_id','binding_sha256','authority_sha256','payload','inputs'}
        if (not isinstance(body,dict) or set(body)!=required or legacy_identifiers.current(body['schema_version'])!='multivac_rsi.operation_manifest.v1'
            or body['kind']!=self.kind or body['request_id']!=identifier or body['authority_sha256']!=self.authority_sha256
            or envelope['manifest_sha256']!=expected_sha256 or _digest(body)!=expected_sha256
            or not isinstance(body['payload'],dict) or not isinstance(body['binding_sha256'],str)
            or not re.fullmatch('[a-f0-9]{64}',body['binding_sha256'])):
            raise ValueError('operation manifest identity or authority differs')
        if not isinstance(body['inputs'],dict) or not body['inputs']:raise ValueError('operation manifest inputs are missing')
        for raw_ref in body['inputs'].values():
            ref=ArtifactRef(**raw_ref)
            if (not isinstance(ref.sha256,str) or not re.fullmatch('[a-f0-9]{64}',ref.sha256)
                or type(ref.size_bytes) is not int or ref.size_bytes<0 or type(ref.is_dir) is not bool):
                raise ValueError('retained input reference differs')
        return thaw_json(freeze_json(body))

    def load(self,identifier,*,expected_sha256,artifacts,given_up=()):
        """The retained manifest, with its inputs verified against the store.

        ``given_up`` names artifact ids the caller can prove the run released
        on purpose (:func:`_resolve_retained`). A retained *input* reaches that
        state as readily as an output does: the parent generation a chained
        training job named, and the candidate a settled evaluation handoff
        carried, are both inputs that the weight retention budget gives up once
        the run has moved past them.
        """
        body=self.validate_binding(identifier,expected_sha256=expected_sha256)
        for raw_ref in body['inputs'].values():
            ref=ArtifactRef(**raw_ref)
            path=_resolve_retained(artifacts,ref,given_up)
            if path is not None and path.is_dir()!=ref.is_dir:raise ValueError('retained input type differs')
        return body

    def seal_terminal(self,identifier,manifest_sha256,result,outputs):
        if not isinstance(result,Mapping) or result.get('state') not in {'completed','failed'}:
            raise ValueError('only terminal operations can be sealed')
        if result.get('manifest_sha256')!=manifest_sha256 or result.get('job_id')!=identifier:
            raise ValueError('terminal operation identity differs')
        if any(not isinstance(ref,ArtifactRef) for ref in outputs):raise TypeError('terminal outputs must be typed references')
        if result['state']=='failed' and outputs:raise ValueError('failed operation cannot publish accepted outputs')
        body={'schema_version':'multivac_rsi.operation_terminal.v1','kind':self.kind,'request_id':identifier,
              'manifest_sha256':manifest_sha256,'result':result,'outputs':[asdict(ref) for ref in outputs]}
        sha=_digest(body);encoded=_encoded({'terminal':body,'terminal_sha256':sha})
        if len(encoded)>self.max_terminal_bytes:raise ValueError('operation terminal evidence exceeds configured size limit')
        path=self._path(identifier).with_name('terminal.json')
        with path.open('xb') as stream:
            stream.write(encoded);stream.flush();os.fsync(stream.fileno())
        return sha

    def terminal_snapshots(self,*,artifacts,ledger,identifiers=None,given_up=()):
        """Verify retained terminal operations before installing restored jobs.

        ``given_up`` names artifact ids the caller can prove the run released on
        purpose, from a record of its own; see ``_terminal_snapshot``.
        """
        inventory=self.state_inventory()
        selected=list(inventory) if identifiers is None else identifiers
        return [self._terminal_snapshot(identifier,inventory.get(identifier),artifacts=artifacts,
            ledger=ledger,allow_running=False,given_up=given_up) for identifier in selected]

    def sealed_snapshot(self,identifier,*,artifacts,ledger,given_up=()):
        """Read a valid terminal seal even when state publication was interrupted."""
        return self._terminal_snapshot(identifier,self.state_inventory().get(identifier),
            artifacts=artifacts,ledger=ledger,allow_running=True,given_up=given_up)

    def _terminal_snapshot(self,identifier,state,*,artifacts,ledger,allow_running,given_up=()):
        running=isinstance(state,dict) and state.get('state')=='running'
        if not isinstance(state,dict) or state.get('state') not in {'completed','failed'} and not (allow_running and running):
            raise ValueError('unfinished operation requires execution reattachment; do not redispatch')
        path=self._path(identifier).with_name('terminal.json')
        if path.is_symlink() or not path.is_file():raise ValueError('terminal operation evidence missing or linked')
        with path.open('rb') as stream:raw=stream.read(self.max_terminal_bytes+1)
        if len(raw)>self.max_terminal_bytes:raise ValueError('terminal operation evidence exceeds configured size limit')
        envelope=json.loads(raw)
        if not isinstance(envelope,dict) or set(envelope)!={'terminal','terminal_sha256'}:
            raise ValueError('terminal operation envelope differs')
        body=envelope['terminal'];sha=envelope['terminal_sha256']
        if (not isinstance(sha,str) or not re.fullmatch('[a-f0-9]{64}',sha)
            or not isinstance(body,dict) or set(body)!={'schema_version','kind','request_id','manifest_sha256','result','outputs'}
            or legacy_identifiers.current(body['schema_version'])!='multivac_rsi.operation_terminal.v1' or body['kind']!=self.kind
            or body['request_id']!=identifier or _digest(body)!=sha or not isinstance(body['result'],dict)):
            raise ValueError('terminal operation identity or state differs')
        result=body['result']
        if (result.get('state') not in {'completed','failed'} or result.get('job_id')!=identifier
            or result.get('manifest_sha256')!=body['manifest_sha256'] or 'terminal_sha256' in result
            or not running and (state.get('terminal_sha256')!=sha or result!={key:value for key,value in state.items() if key!='terminal_sha256'})
            or running and 'terminal_sha256' in state):
            raise ValueError('terminal operation identity or state differs')
        manifest=self.load(identifier,expected_sha256=body['manifest_sha256'],artifacts=artifacts,given_up=given_up)
        if state.get('manifest_sha256')!=body['manifest_sha256'] or state.get('job_id')!=identifier:
            raise ValueError('terminal operation manifest binding differs')
        if state.get('binding_sha256')!=manifest['binding_sha256'] or result.get('binding_sha256')!=manifest['binding_sha256']:
            raise ValueError('terminal operation input binding differs')
        if not isinstance(body['outputs'],list) or result['state']=='failed' and body['outputs']:
            raise ValueError('terminal operation output declarations differ')
        # A retained output has three states, not two. It resolves; or it is
        # gone and nobody meant it to be, which is what this check exists to
        # catch; or the run released it on purpose and can prove it, which is a
        # state the snapshot records rather than a seal it refuses.
        #
        # The third one is what the weight retention budget produces: it gives
        # up the generations a run has moved past (multivac_rsi.weight_sets),
        # and a thirty-round run at the default ceiling has released
        # twenty-eight of them. Measured before this: any resume of such a run
        # died here with ``KeyError: unknown artifact art-...``, because
        # restore_terminal re-resolves every retained job's outputs -- so the
        # budget's own named refusal was unreachable and the run could not
        # rebuild its training action at all.
        #
        # ``given_up`` is the proof, and the caller owns it: the budget's own
        # ledger (multivac_rsi.storage.evicted_artifacts). Only "not on disk"
        # is excused by it -- a KeyError from a store that never resolved the
        # id, a FileNotFoundError from one that had. A ValueError is never
        # excused: a digest that differs, a size that differs or a path that
        # escaped the store is the tampering this check is for, and a run
        # cannot license it by naming the id in its own ledger.
        released=[ref.id for ref in (ArtifactRef(**output) for output in body['outputs'])
                  if _resolve_retained(artifacts,ref,given_up) is None]
        self._verify_receipts(result,ledger)
        if result.get('resource_receipts') and 'compute_bindings' not in result:
            raise ValueError('resource receipts lack original operation compute bindings')
        if 'compute_bindings' in result:
            from multivac_rsi.operation_compute import OperationComputeBindings
            records=OperationComputeBindings(self,identifier,body['manifest_sha256']).load(result['compute_bindings'],ledger)
            leases={record['lease_id']:record['payload']['role'] for record in records if record['phase']=='lease_request'}
            if set(leases)!={receipt['lease'] for receipt in result['resource_receipts']}:
                raise ValueError('operation lease binding retains unresolved release receipts')
            if any(receipt['lease'] not in leases or leases[receipt['lease']]!=receipt['role'] for receipt in result['resource_receipts']):
                raise ValueError('terminal receipt differs from operation lease binding')
        # A list, not a tuple: ``operation_record.repair_terminal_state``
        # compares this snapshot with a ``freeze_json``/``thaw_json`` round trip
        # of itself, and a tuple comes back a list -- which made every sealed
        # repair refuse with "retained sealed operation changed before repair".
        return {'manifest':manifest,'terminal':body,'state':{**result,'terminal_sha256':sha},
                'retained_state':state,'outputs_given_up':released}

    def state_inventory(self):
        """Bounded read-only state enumeration; never interpret a folder as a job."""
        result={}
        for folder in sorted(self.root.iterdir()):
            if folder.name in self.reserved_files and folder.is_file() and not folder.is_symlink():continue
            if not folder.is_dir():raise ValueError('operation directory contains unexpected files')
            path=self._path(folder.name).with_name('state.json')
            if path.is_symlink() or not path.is_file():raise ValueError('operation state missing or linked')
            with path.open('rb') as stream:raw=stream.read(self.max_terminal_bytes+1)
            if len(raw)>self.max_terminal_bytes:raise ValueError('operation state exceeds configured size limit')
            state=json.loads(raw)
            if not isinstance(state,dict) or state.get('job_id')!=folder.name:
                raise ValueError('operation state identity differs')
            result[folder.name]=state
        return result

    def active_snapshot(self,identifier,*,artifacts):
        state=self.state_inventory().get(identifier)
        if state is None or state.get('state')!='running' or 'terminal_sha256' in state:
            raise ValueError('original operation is not an unfinished running request')
        if self._path(identifier).with_name('terminal.json').exists():raise ValueError('unfinished state conflicts with terminal publication')
        sha=state.get('manifest_sha256')
        manifest=self.load(identifier,expected_sha256=sha,artifacts=artifacts)
        if state.get('binding_sha256')!=manifest['binding_sha256']:raise ValueError('running operation input binding differs')
        return {'manifest':manifest,'state':state}

    def collection_snapshot(self,identifier,*,artifacts,ledger):
        """Verify retained output checkpoint; do not accept or replay execution."""
        from multivac_rsi.operation_compute import OperationComputeBindings
        active=self.active_snapshot(identifier,artifacts=artifacts)
        path=self.control_directory_for(identifier)/'collection.json'
        if path.is_symlink() or not path.is_file():raise ValueError('operation collection missing or linked')
        with path.open('rb') as stream:raw=stream.read(self.max_terminal_bytes+1)
        if len(raw)>self.max_terminal_bytes:raise ValueError('collection evidence exceeds configured size limit')
        envelope=json.loads(raw)
        body=envelope.get('collection') if isinstance(envelope,dict) else None
        if (not isinstance(envelope,dict) or set(envelope)!={'collection','collection_sha256'}
            or not isinstance(body,dict) or set(body)!={'schema_version','job_id','manifest_sha256',
                'binding_sha256','lease_id','request_id','compute_bindings','payload','outputs'}
            or legacy_identifiers.current(body['schema_version'])!='multivac_rsi.operation_collection.v1' or body['job_id']!=identifier
            or body['manifest_sha256']!=active['state']['manifest_sha256']
            or body['binding_sha256']!=active['manifest']['binding_sha256']
            or _digest(body)!=envelope['collection_sha256'] or not isinstance(body['payload'],dict)
            or not isinstance(body['outputs'],list)):
            raise ValueError('operation collection identity or digest differs')
        bindings=OperationComputeBindings(self,identifier,body['manifest_sha256'])
        records=bindings.load(body['compute_bindings'],ledger)
        leases=[row for row in records if row['phase']=='lease_request' and row['lease_id']==body['lease_id']]
        commands=[row for row in records if row['phase']=='execution_request' and row['lease_id']==body['lease_id']
            and row['request_id']==body['request_id']]
        if len(leases)!=1 or body['request_id'] is not None and len(commands)!=1:
            raise ValueError('collection lacks its original resource or command binding')
        # No ``given_up`` proof here, deliberately: a collection belongs to a
        # job that is still running, which has not recorded a candidate, so
        # nothing claims its output and the weight retention budget never gives
        # up an unclaimed set (``weight_sets.PROTECTIONS``: ``unclaimed``); once
        # the job has recorded one, ``unfinished_training`` protects every
        # artifact it names. Both halves are pinned by
        # ``test_a_running_jobs_collected_output_is_claimed_by_nothing_and_kept``.
        # If either protection is ever relaxed, this line is what turns red.
        for output in body['outputs']:artifacts.resolve(ArtifactRef(**output))
        return {'manifest':active['manifest'],'state':active['state'],'collection':body,
            'collection_sha256':envelope['collection_sha256'],'compute_records':records}

    @staticmethod
    def _verify_receipts(state,ledger):
        from multivac_rsi.budget import LedgerKind
        from multivac_rsi.compute.lease import LeaseReceipt,LeaseId,Role,LeaseState,Usage
        from multivac_rsi.service_receipts import ReceiptCapture
        import math
        receipts=state.get('resource_receipts',[])
        if not isinstance(receipts,list):raise ValueError('terminal resource receipts differ')
        records={entry.ref:entry for entry in ledger if entry.kind in {LedgerKind.LEASE,LedgerKind.INFRA_FAILURE}
            and set(entry.data)=={'queued_s','provisioning_s','usage'}}
        seen=set()
        capture=ReceiptCapture(None)
        for receipt in receipts:
            if not isinstance(receipt,dict) or receipt.get('lease') in seen:raise ValueError('terminal receipt identity differs')
            if (type(receipt.get('gpu_count')) is not int or receipt['gpu_count']<0
                or type(receipt.get('infra_failure')) is not bool
                or any(type(receipt.get(key)) not in (int,float) or not math.isfinite(receipt[key]) or receipt[key]<0
                       for key in ('held_s','queued_s','provisioning_s'))):raise ValueError('terminal receipt metadata differs')
            typed=LeaseReceipt(**{**receipt,'lease':LeaseId(receipt['lease']),'role':Role(receipt['role']),
                'final_state':LeaseState(receipt['final_state']),'usage':Usage(**receipt['usage'])})
            if not typed.final_state.terminal:raise ValueError('terminal receipt is not released')
            capture.record(typed)
            identifier=receipt.get('lease');seen.add(identifier);entry=records.get(identifier)
            if (entry is None or entry.wall_s!=receipt.get('held_s')
                or entry.gpu_s!=receipt.get('held_s',0)*receipt.get('gpu_count',0)
                or entry.charged!= (not receipt.get('infra_failure'))
                or entry.note!=f"role={receipt.get('role')} state={receipt.get('final_state')}"
                or entry.data!={'queued_s':receipt.get('queued_s'),'provisioning_s':receipt.get('provisioning_s'),'usage':receipt.get('usage')}):
                raise ValueError('terminal receipt lacks matching budget evidence')
        if state.get('usage')!=capture.project()['usage']:raise ValueError('terminal aggregate usage differs')
