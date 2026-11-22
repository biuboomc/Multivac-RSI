"""Worker-resident original process supervision independent of ML/scheduler.

The trusted backend supplies a boundary-enforcing launcher returning a Popen
with stdout/stderr pipes. pidfd pins only that original process; descendant
termination and isolation must be enforced by the trusted launcher/backend.
This class does not grant
permissions, attach resources, or expose a remote transport. Environment and
output live in worker memory; a lost supervisor remains unresolved.
"""
from dataclasses import dataclass,field
import os
import signal
import subprocess
import threading
import time
from multivac_rsi.compute.execution_admission import DurableExecutionAdmission
from multivac_rsi.compute.execution import ExecutionHandle,ExecutionObservation
from multivac_rsi.compute.backend import BackendObservationError
from multivac_rsi.compute.lease import ExecResult


@dataclass
class _Process:
    resource: str
    handle: ExecutionHandle
    process: subprocess.Popen
    started: float
    timeout_s: int
    pidfd: int | None=None
    state: str='running'
    result: ExecResult | None=None
    cancelling: bool=False
    failure: str | None=None
    lock: threading.RLock=field(default_factory=threading.RLock)


class WorkerExecutionSupervisor:
    def __init__(self,admission,*,launcher,max_output_bytes=8388608):
        if not isinstance(admission,DurableExecutionAdmission) or not callable(launcher):
            raise TypeError('worker supervisor requires admission and trusted launcher')
        if type(max_output_bytes) is not int or max_output_bytes<1:raise ValueError('worker output bound must be positive')
        if not hasattr(os,'pidfd_open') or not hasattr(signal,'pidfd_send_signal'):
            raise ValueError('worker supervision requires Linux pidfd process identity')
        self.admission,self.launcher=admission,launcher
        self.max_output_bytes=max_output_bytes
        self._entries={};self._threads=[];self._lock=threading.RLock()
        # Handles whose admission may be visible while begin has not yet registered the process.
        self._dispatching={}

    def begin(self,resource,request):
        def dispatch(resource,request,handle):
            process=self.launcher(resource,request)
            if not isinstance(process,subprocess.Popen) or process.stdout is None or process.stderr is None:
                raise BackendObservationError('trusted launcher did not return an observable process; original admission retained')
            try:pidfd=os.pidfd_open(process.pid)
            except ProcessLookupError:
                if process.poll() is None:raise BackendObservationError('original process identity unavailable')
                pidfd=None
            entry=_Process(resource,handle,process,time.monotonic(),request.timeout_s,pidfd)
            thread=threading.Thread(target=self._monitor,args=(entry,),daemon=True)
            with self._lock:self._entries[handle.id]=entry;self._threads.append(thread)
            thread.start()
        key=self.admission.handle_id(resource,request.request_id)
        with self._lock:
            count=self._dispatching.get(key,(0,))[0]
            self._dispatching[key]=(count+1,resource,request.sha256)
        try:return self.admission.begin(resource,request,dispatch)
        finally:
            with self._lock:
                count,*identity=self._dispatching[key]
                if count==1:del self._dispatching[key]
                else:self._dispatching[key]=(count-1,*identity)

    def lookup(self,resource,request_id):return self.admission.lookup(resource,request_id)

    def _entry(self,resource,handle):
        if not isinstance(handle,ExecutionHandle):raise TypeError('original execution handle is required')
        with self._lock:entry=self._entries.get(handle.id)
        if entry is None:raise BackendObservationError('original worker supervisor process unavailable; do not redispatch')
        if entry.resource!=resource or entry.handle!=handle:raise BackendObservationError('worker execution belongs to another resource or request')
        return entry

    def observe(self,resource,handle):
        if isinstance(handle,ExecutionHandle):
            with self._lock:
                dispatching=handle.id not in self._entries and self._dispatching.get(handle.id)
            if dispatching and dispatching[1:]==(resource,handle.request_sha256):
                return ExecutionObservation(handle,'pending')
        entry=self._entry(resource,handle)
        with entry.lock:
            if entry.failure is not None:raise BackendObservationError(entry.failure)
            return ExecutionObservation(handle,entry.state,entry.result)

    def cancel(self,resource,handle):
        entry=self._entry(resource,handle)
        with entry.lock:
            if entry.state in {'completed','failed','cancelled'}:return self.observe(resource,handle)
            # A reaped PID is never used to target a later unrelated process.
            # The monitor owns wait; polling here only corroborates the live child.
            if entry.process.poll() is None and entry.pidfd is not None:
                try:
                    signal.pidfd_send_signal(entry.pidfd,signal.SIGKILL)
                    entry.cancelling=True
                except ProcessLookupError:pass
            return self.observe(resource,handle)

    def _monitor(self,entry):
        buffers=[bytearray(),bytearray()];exceeded=[False,False];reader_errors=[]
        def drain(stream,index):
            try:
                while True:
                    chunk=stream.read(65536)
                    if not chunk:break
                    space=self.max_output_bytes-len(buffers[index])
                    buffers[index].extend(chunk[:max(0,space)])
                    if len(chunk)>space:exceeded[index]=True
            except Exception:reader_errors.append(True)
            finally:stream.close()
        readers=[threading.Thread(target=drain,args=(stream,index),daemon=True)
            for index,stream in enumerate((entry.process.stdout,entry.process.stderr))]
        for thread in readers:thread.start()
        timed_out=False
        try:
            try:entry.process.wait(timeout=entry.timeout_s)
            except subprocess.TimeoutExpired:
                timed_out=True
                with entry.lock:
                    if entry.process.poll() is None and entry.pidfd is not None:
                        try:signal.pidfd_send_signal(entry.pidfd,signal.SIGKILL)
                        except ProcessLookupError:pass
                entry.process.wait(timeout=10)
            for thread in readers:thread.join(timeout=1)
            with entry.lock:
                if any(thread.is_alive() for thread in readers) or reader_errors:
                    entry.failure='original command streams remain unresolved; do not redispatch'
                elif any(exceeded):entry.state='failed'
                elif entry.cancelling and entry.process.returncode==-signal.SIGKILL:entry.state='cancelled'
                else:
                    entry.result=ExecResult(entry.process.returncode,buffers[0].decode('utf-8',errors='replace'),
                        buffers[1].decode('utf-8',errors='replace'),time.monotonic()-entry.started,timed_out)
                    entry.state='completed'
        except Exception:
            with entry.lock:entry.failure='original command termination unresolved; do not redispatch'
        finally:
            with entry.lock:
                if entry.pidfd is not None:os.close(entry.pidfd);entry.pidfd=None

    def close(self):
        """Drain owned monitors; stopping a controller is not a command cancellation."""
        for thread in tuple(self._threads):thread.join()
