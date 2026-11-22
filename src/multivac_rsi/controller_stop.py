"""Process-wide operator stop shared by the controller's worker pools."""
import threading

_STOP = threading.Event()


def request_stop() -> None:
    _STOP.set()


def stop_requested() -> bool:
    return _STOP.is_set()


def close_pool(pool) -> None:
    """Drain a pool, unless an operator stopped the controller.

    After a stop, in-flight threads may be blocked on provider calls that
    never return. Queued work is cancelled and closing does not join them;
    the stop path aborts their leases and the controller exits without
    waiting for them.
    """
    stopping = _STOP.is_set()
    pool.shutdown(wait=not stopping, cancel_futures=stopping)
