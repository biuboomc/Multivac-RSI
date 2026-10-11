"""Shared resource admission, without sharing private lease lookup tables."""
import threading


class ComputeAccountingGroup:
    def __init__(self, budget):
        self.budget = budget
        self.lock = threading.RLock()
        self.gateways = []

    def add(self, gateway):
        with self.lock:
            if gateway.budget is not self.budget:
                raise ValueError('execution scope must share the accounting Budget instance')
            self.gateways.append(gateway)

    def admit(self, gateway, record, spec):
        # Single-scope legacy overlap semantics remain in its own gateway.
        # Additional scopes never create another root resource allowance.
        if len(self.gateways) == 1:
            return
        active = [live for member in self.gateways for live in member._live.values()
                  if not live.rec.state.terminal or not live.accounted]
        limits = self.budget.spec
        held = sum(live.rec.spec.gpu for live in active)
        if spec.gpu > limits.max_gpu_per_lease or held + spec.gpu > limits.max_concurrent_gpus:
            gateway._reject(record, 'shared root GPU ceiling exceeded', 'resource_limit',
                            retryable=held > 0 and spec.gpu <= min(limits.max_gpu_per_lease, limits.max_concurrent_gpus))
        if len(active) >= limits.max_concurrent_leases:
            gateway._reject(record, 'shared root concurrent lease ceiling exceeded', 'quota', retryable=True)
        # Terminal lease receipts are charged once by the root Budget; pending
        # leases also occupy the finite root lease count before another submit.
        if self.budget.remaining().leases <= len(active):
            gateway._reject(record, 'shared root lease budget exhausted', 'budget')
        if spec.gpu > 0 and self.budget.remaining().gpu_s <= 0:
            gateway._reject(record, 'shared root GPU time budget exhausted', 'budget')
