"""Bounded observations of one resource until a configured readiness deadline."""
import time
from multivac_rsi.compute.backend import BackendError, BackendObservationError


class ResourceReadinessError(BackendError):
    infrastructure = True


def wait_compute_ready(compute, handle, deadline_s):
    deadline = time.monotonic() + deadline_s
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ResourceReadinessError("configured resource readiness deadline exceeded")
        try:
            observed = compute.wait(handle, "READY", min(120, remaining))
        except BackendObservationError:
            sleep_s = min(2.0, max(0.0, deadline - time.monotonic()))
            if sleep_s > 0:
                time.sleep(sleep_s)
            continue
        except TimeoutError:
            sleep_s = min(0.05, max(0.0, deadline - time.monotonic()))
            if sleep_s > 0:
                time.sleep(sleep_s)
            continue
        if getattr(observed, "value", observed) != "READY":
            raise ResourceReadinessError("resource did not reach READY")
        return observed
