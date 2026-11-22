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
        # Single-scope admission is enforced by PolicyGateway.
        # Additional scopes never create another root resource allowance.
        if len(self.gateways) == 1:
            return
        active = [live for member in self.gateways for live in member._live.values()
                  if not live.rec.state.terminal or not live.accounted]
        limits = self.budget.spec
        from multivac_rsi.compute.lease import Role

        # Evaluation keeps its own allowance here too, or the separation would
        # hold for one gateway and leak the moment a run has several.
        eval_cap = getattr(limits, 'max_concurrent_eval_gpus', None)
        if eval_cap is None:
            held = sum(live.rec.spec.gpu for live in active)
            ceiling = limits.max_concurrent_gpus
        elif spec.role is Role.HEVAL:
            held = sum(live.rec.spec.gpu for live in active if live.rec.spec.role is Role.HEVAL)
            ceiling = int(eval_cap)
        else:
            held = sum(live.rec.spec.gpu for live in active if live.rec.spec.role is not Role.HEVAL)
            ceiling = limits.max_concurrent_gpus
        if spec.gpu > limits.max_gpu_per_lease or held + spec.gpu > ceiling:
            gateway._reject(record, 'shared root GPU ceiling exceeded', 'resource_limit',
                            retryable=held > 0 and spec.gpu <= min(limits.max_gpu_per_lease, ceiling))
        if len(active) >= limits.max_concurrent_leases:
            gateway._reject(record, 'shared root concurrent lease ceiling exceeded', 'quota', retryable=True)
        # Terminal lease receipts are charged once by the root Budget; pending
        # leases also occupy the finite root lease count before another submit.
        if self.budget.remaining().leases <= len(active):
            gateway._reject(record, 'shared root lease budget exhausted', 'budget')
        if spec.gpu > 0 and self.budget.remaining().gpu_s <= 0:
            gateway._reject(record, 'shared root GPU time budget exhausted', 'budget')
