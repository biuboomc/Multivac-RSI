"""Per-operation compute receipts, independent of library output validation."""
from dataclasses import asdict, fields
import threading
from rsiplat.compute.lease import Usage


class ReceiptCapture:
    def __init__(self,compute):
        self._receipts={};self._lock=threading.RLock()
        self.compute=_CapturingCompute(compute,self)

    def record(self,receipt):
        with self._lock:
            prior=self._receipts.get(receipt.lease)
            if prior is not None and prior!=receipt:raise ValueError('released receipt identity changed')
            self._receipts[receipt.lease]=receipt

    def project(self):
        with self._lock:receipts=tuple(self._receipts.values())
        usage=None
        if receipts:
            usage={}
            for field in fields(Usage):
                values=[getattr(receipt.usage,field.name) for receipt in receipts]
                usage[field.name]=(None if any(value is None for value in values) else
                    max(values) if field.name.startswith('peak_') else sum(values))
        return {'usage':usage,'resource_receipts':[asdict(receipt) for receipt in receipts]}

    def note(self,journal,kind,identifier):
        with self._lock:receipts=tuple(self._receipts.values())
        for receipt in receipts:
            journal.append(kind+'_resource_released',job_id=identifier,lease_id=receipt.lease,
                role=receipt.role.value,final_state=receipt.final_state.value,usage=asdict(receipt.usage),
                held_s=receipt.held_s,queued_s=receipt.queued_s,provisioning_s=receipt.provisioning_s,
                gpu_count=receipt.gpu_count,infra_failure=receipt.infra_failure)


class _CapturingCompute:
    def __init__(self,compute,capture):self._compute,self._capture=compute,capture
    def __getattr__(self,name):return getattr(self._compute,name)
    def release(self,lease):
        receipt=self._compute.release(lease)
        self._capture.record(receipt)
        return receipt
