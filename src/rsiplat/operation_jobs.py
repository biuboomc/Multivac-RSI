"""Run-scoped asynchronous operations with stable identities and bounded waits."""
from concurrent.futures import ThreadPoolExecutor,TimeoutError as FutureTimeout
from collections.abc import Mapping
import json
from pathlib import Path
import re
import threading
from rsiplat.config_snapshot import freeze_json,thaw_json
from rsiplat.task_actions import TaskActionError


class OperationJobs:
    def __init__(self,*,kind,run_dir,journal,max_parallel=1,evidence=None):
        if type(max_parallel) is not int or max_parallel<1:raise ValueError('operation concurrency must be positive')
        self.kind=kind;self.root=Path(run_dir);self.root.mkdir(parents=True,exist_ok=False)
        self.journal=journal;self._lock=threading.RLock();self._jobs={};self._closed=False
        self.evidence=evidence
        self._pool=ThreadPoolExecutor(max_workers=max_parallel,thread_name_prefix=kind)

    def _project(self,entry):
        result={'job_id':entry['id'],'state':entry['state'],'binding_sha256':entry['binding']}
        if entry.get('manifest_sha256') is not None:result['manifest_sha256']=entry['manifest_sha256']
        if entry['result'] is not None:result.update(thaw_json(entry['result']))
        if entry['state']=='failed':result['failure']={'code':'operation_failed','retryable':False}
        return result

    def _persist(self,entry):
        directory=self.root/entry['id'];directory.mkdir(exist_ok=True)
        temporary=directory/'state.tmp';temporary.write_text(json.dumps(self._project(entry),indent=2,allow_nan=False),encoding='utf-8')
        temporary.replace(directory/'state.json')

    def submit(self,identifier,binding,execute,*,failure_projection=None,evidence_payload=None,input_refs=None):
        if not isinstance(identifier,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}',identifier):raise TaskActionError('operation identity is invalid')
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
            entry['future']=self._pool.submit(self._run,entry,execute,failure_projection)
            return self._project(entry)

    @staticmethod
    def _result(output):
        if not isinstance(output,Mapping) or {'job_id','state','binding_sha256','manifest_sha256','failure','observation_timed_out'}.intersection(output):
            raise ValueError('operation result must be an object without reserved observation fields')
        return freeze_json(output)

    def _run(self,entry,execute,failure_projection):
        try:
            with self._lock:entry['state']='running';self._persist(entry)
            result=self._result(execute())
            with self._lock:entry['result']=result;entry['state']='completed';self._persist(entry)
        except Exception as error:
            projected=None
            if failure_projection is not None:
                try:projected=self._result(failure_projection())
                except Exception:pass
            with self._lock:
                entry['result']=projected;entry['state']='failed';self._persist(entry)
                (self.root/entry['id']/'diagnostic.json').write_text(json.dumps({'error_type':type(error).__name__}),encoding='utf-8')
        projected=self._project(entry)
        self.journal.append(self.kind+'_finished',job_id=entry['id'],state=entry['state'],binding_sha256=entry['binding'],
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
        self._pool.shutdown(wait=True)
