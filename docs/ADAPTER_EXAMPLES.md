# Adapter examples (Phase 7)

Teach-quality pointers to reference shapes: a local CPU backend, a GPU fake
for gateway/scheduling tests, and declared-only backends for plan compilation.
The fake and declared-only backends are test doubles under `tests/`, not
production adapters.

## Local CPU — `LocalProcessBackend`

| | |
|---|---|
| Module | `src/multivac_rsi/compute/backends/local.py` |
| Role | Reference `ComputeBackend` that runs leases as local processes (no GPU, no Docker). |
| Used by | Default Host wiring, `examples/toy_primes/`, most unit tests. |
| Conformance | Included in `tests/conformance/test_backend_conformance.py` as `"local"`. |

```python
from pathlib import Path
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.host import Host

backend = LocalProcessBackend(Path("units"))
host = Host.create(task, backend, "runs/demo")
```

## GPU fake — `FakeGpuBackend`

| | |
|---|---|
| Module | `tests/fakes.py` |
| Role | In-memory backend with GPU caps, queueing, preemption, and sessions so PolicyGateway paths can be tested without hardware. |
| Used by | `tests/conftest.py` (`fake_backend` / `gpu_host`), backend conformance as `"fake-gpu"`. |

```python
from fakes import FakeGpuBackend  # under tests/

backend = FakeGpuBackend(queue_polls=0, max_gpu=8)
caps = backend.capabilities()
assert caps.name == "fake-gpu" and caps.max_gpu_per_lease == 8
```

There is no separate production `FakeGpuBackend` in `src/`; keep using the test
fake until a real GPU scheduler adapter lands.

## Declared-only backends (tests)

There are no placeholder scheduler classes in `src/`. Tests describe a
scheduler family that is not implemented with `tests/backend_doubles.py`:

```python
from backend_doubles import declared_only  # under tests/

slurm = declared_only("apptainer-slurm")
assert slurm.supports("lifecycle") is False  # declared, not runnable
```

Plan compilation (`compile_cycle_plan`) treats missing lifecycle as an explicit
refusal — never a silent downgrade to local unless `allow_fallback=True`.

## Platform checklist (agents / CI)

Beyond per-backend tests, call:

```python
from pathlib import Path
from multivac_rsi.conformance import assert_platform_conformance
from multivac_rsi.compute.backends.local import LocalProcessBackend
from multivac_rsi.host import Host

def host_factory(path: Path) -> Host:
    return Host.create(task, LocalProcessBackend(path / "units"), path / "run")

assert_platform_conformance(host_factory)
```

Pytest entrypoint: `tests/test_conformance_platform.py`.
