"""Run-scoped asynchronous operations with stable identities and bounded waits."""
from concurrent.futures import ThreadPoolExecutor,TimeoutError as FutureTimeout,Future
from collections.abc import Mapping
import json
from pathlib import Path
import re
import threading
from multivac_rsi.config_snapshot import freeze_json,thaw_json
from multivac_rsi.controller_stop import close_pool
from multivac_rsi.task_actions import TaskActionError


OPERATION_ID_PATTERN = r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}'


def operation_submit_schema():
    """Public envelope; the JSON file at path has a separate adapter schema."""
    return {'type':'object','required':['path','request_id'],'additionalProperties':False,
        'properties':{
            'path':{'type':'string','minLength':1,
                'description':'Path to the request JSON file, relative to the submission workspace; not the data directory or inline JSON.'},
            'request_id':{'type':'string','minLength':1,'maxLength':128,
                'pattern':'^'+OPERATION_ID_PATTERN+'$',
                'description':'Stable identity for these exact inputs. Use letters, digits, underscore, dot or hyphen, starting with a letter or digit. Never put request JSON here.'}}}


def job_activity(entries):
    """``{"active", "finished"}`` over job entries, as the Agent's own view reads them.

    A ``running`` entry whose future has ended with an exception is the view's
    ``unresolved`` (its failure could not be stored): it has ended, and a count
    that kept it active would hold an idle session open for the rest of the run.
    """
    finished=0
    for entry in entries:
        future=entry.get('future')
        if entry.get('state') in {'completed','failed'}:finished+=1
        elif entry.get('state')=='running' and future is not None and future.done() and future.exception() is not None:
            finished+=1
    return {'active':len(entries)-finished,'finished':finished}


class OperationJobs:
    def __init__(self,*,kind,run_dir,journal,max_parallel=1,evidence=None,restore_directory=False):
        if type(restore_directory) is not bool:raise ValueError('operation directory restoration must be boolean')
        if type(max_parallel) is not int or max_parallel<1:raise ValueError('operation concurrency must be positive')
        self.kind=kind;self.root=Path(run_dir)
        if restore_directory:
            if not self.root.is_dir() or self.root.is_symlink():raise ValueError('retained operation directory is missing or linked')
        else:self.root.mkdir(parents=True,exist_ok=False)
        self.journal=journal;self._lock=threading.RLock();self._jobs={};self._closed=False
        self.evidence=evidence
        self._pool=ThreadPoolExecutor(max_workers=max_parallel,thread_name_prefix=kind)

    def _project(self,entry):
        result={'job_id':entry['id'],'state':entry['state'],'binding_sha256':entry['binding']}
        if entry.get('manifest_sha256') is not None:result['manifest_sha256']=entry['manifest_sha256']
        if entry.get('terminal_sha256') is not None:result['terminal_sha256']=entry['terminal_sha256']
        if entry['result'] is not None:result.update(thaw_json(entry['result']))
        if entry['state']=='failed':result['failure']={'code':'operation_failed','retryable':False}
        future=entry.get('future')
        if entry['state']=='running' and future is not None and future.done() and future.exception() is not None:
            result['state']='unresolved';result['failure']={'code':'evidence_unresolved','retryable':False}
        return result

    def _persist(self,entry):
        directory=self.root/entry['id'];directory.mkdir(exist_ok=True)
        if self.evidence is not None and entry['state'] in {'completed','failed'} and entry.get('terminal_sha256') is None:
            entry['terminal_sha256']=self.evidence.seal_terminal(entry['id'],entry['manifest_sha256'],self._project(entry),entry.get('outputs',()))
        temporary=directory/'state.tmp';temporary.write_text(json.dumps(self._project(entry),indent=2,allow_nan=False),encoding='utf-8')
        temporary.replace(directory/'state.json')

    def submit(self,identifier,binding,execute,*,failure_projection=None,evidence_payload=None,input_refs=None,output_refs=None):
        if not isinstance(identifier,str) or not re.fullmatch(OPERATION_ID_PATTERN,identifier):
            raise TaskActionError('operation identity is invalid; use request_id from submit_schema: 1-128 letters/digits/underscore/dot/hyphen, starting with a letter or digit')
        with self._lock:
            if self._closed:raise TaskActionError('operation service is closed')
            if identifier in self._jobs:
                existing=self._jobs[identifier]
                if existing['binding']!=binding:raise TaskActionError('operation identity already binds different inputs')
                return self._project(existing)
            entry={'id':identifier,'binding':binding,'state':'queued','result':None}
            if self.evidence is not None:
                entry['manifest_sha256']=self.evidence.commit(identifier,binding,evidence_payload,input_refs)
            self._persist(entry);self._jobs[identifier]=entry
            self.journal.append(self.kind+'_submitted',job_id=identifier,binding_sha256=binding,
                manifest_sha256=entry.get('manifest_sha256'),research_owner='agent')
            entry['future']=self._pool.submit(self._run,entry,execute,failure_projection,output_refs)
            return self._project(entry)

    @staticmethod
    def _result(output):
        if not isinstance(output,Mapping) or {'job_id','state','binding_sha256','manifest_sha256','terminal_sha256','failure','observation_timed_out'}.intersection(output):
            raise ValueError('operation result must be an object without reserved observation fields')
        return freeze_json(output)

    def activity(self):
        """How many of this service's jobs are still going, and how many have ended.

        Read by the gate for ``eval.status`` (``agent_jobs``), so the runner can
        tell an Agent that is waiting on its own job from one that has nothing
        left to wait for (``multivac_rsi.runner.own_loop.EmptyTurnBackoff``).
        """
        with self._lock:
            entries=list(self._jobs.values())
        return job_activity(entries)

    def manifest_identity(self,identifier):
        with self._lock:
            entry=self._jobs.get(identifier)
            if entry is None or entry.get('manifest_sha256') is None:raise ValueError('operation manifest is not registered')
            return entry['manifest_sha256']

    def resume_running(self,snapshot,execute,*,failure_projection=None,output_refs=None):
        """Install a validated original job; execute must be a collect-only closure."""
        state=snapshot['state'];manifest=snapshot['manifest'];identifier=state['job_id']
        if state.get('state')!='running' or manifest['request_id']!=identifier:
            raise ValueError('resumed operation identity differs')
        with self._lock:
            if self._closed or identifier in self._jobs:raise ValueError('resumed operation is already registered or closed')
            entry={'id':identifier,'binding':manifest['binding_sha256'],'manifest_sha256':state['manifest_sha256'],
                'state':'running','result':None}
            self._jobs[identifier]=entry
            self.journal.append(self.kind+'_execution_resumed',job_id=identifier,manifest_sha256=entry['manifest_sha256'],research_owner='agent')
            entry['future']=self._pool.submit(self._run,entry,execute,failure_projection,output_refs)
            return self._project(entry)

    def _run(self,entry,execute,failure_projection,output_refs):
        try:
            with self._lock:entry['state']='running';self._persist(entry)
            result=self._result(execute())
            outputs=tuple(output_refs()) if output_refs is not None else ()
            with self._lock:
                terminal={**entry,'result':result,'outputs':outputs,'state':'completed'}
                self._persist(terminal);entry.update(terminal)
        except Exception as error:
            projected=None
            if failure_projection is not None:
                try:projected=self._result(failure_projection())
                except Exception:pass
            with self._lock:
                terminal={**entry,'result':projected,'outputs':(),'state':'failed'}
                self._persist(terminal);entry.update(terminal)
                (self.root/entry['id']/'diagnostic.json').write_text(json.dumps({'error_type':type(error).__name__}),encoding='utf-8')
        projected=self._project(entry)
        self.journal.append(self.kind+'_finished',job_id=entry['id'],state=entry['state'],binding_sha256=entry['binding'],
            terminal_sha256=entry.get('terminal_sha256'),
            usage=projected.get('usage'),research_owner='agent')

    def observe(self,identifier,timeout=None):
        with self._lock:
            entry=self._jobs.get(identifier)
            if entry is None:raise TaskActionError('operation is not registered')
            future=entry['future']
        if timeout is not None:
            if type(timeout) not in (int,float) or not 0<timeout<=120:raise TaskActionError('observation timeout must be between zero and 120 seconds')
            try:future.result(timeout=timeout)
            except FutureTimeout:
                with self._lock:return {**self._project(entry),'observation_timed_out':True}
        with self._lock:return self._project(entry)

    def close(self):
        with self._lock:self._closed=True
        close_pool(self._pool)

    def restore_terminal(self,*,artifacts,ledger,validate_result,identifiers=None):
        if self.evidence is None:raise ValueError('restoration requires retained operation evidence')
        with self._lock:
            if self._jobs or self._closed:raise ValueError('restoration requires an empty active registry')
            restored={}
            for snapshot in self.evidence.terminal_snapshots(artifacts=artifacts,ledger=ledger,identifiers=identifiers):
                validate_result(snapshot)
                state=snapshot['state'];manifest=snapshot['manifest']
                public={key:value for key,value in state.items() if key not in
                    {'job_id','state','binding_sha256','manifest_sha256','terminal_sha256','failure'}}
                future=Future();future.set_result(None)
                restored[state['job_id']]={'id':state['job_id'],'state':state['state'],'binding':manifest['binding_sha256'],
                    'manifest_sha256':state['manifest_sha256'],'terminal_sha256':state['terminal_sha256'],
                    'result':freeze_json(public),'future':future}
            self._jobs=restored
            for entry in restored.values():self.journal.append(self.kind+'_restored',job_id=entry['id'],
                state=entry['state'],terminal_sha256=entry['terminal_sha256'],research_owner='agent')
