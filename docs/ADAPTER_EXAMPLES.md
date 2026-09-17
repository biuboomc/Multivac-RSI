# Adapter examples (Phase 7)

Teach-quality pointers to the three reference shapes Phase 7 asks for: a local
CPU backend, a GPU fake for gateway/scheduling tests, and a remote API stub.
These are **not** production adapters; they are the fixtures and stubs you
extend or swap in CI.

## Local CPU — `LocalProcessBackend`

| | |
|---|---|
| Module | `src/rsiplat/compute/backends/local.py` |
| Role | Reference `ComputeBackend` that runs leases as local processes (no GPU, no Docker). |
| Used by | Default Host wiring, `examples/toy_primes/`, most unit tests. |
| Conformance | Included in `tests/conformance/test_backend_conformance.py` as `"local"`. |

```python
from pathlib import Path
from rsiplat.compute.backends.local import LocalProcessBackend
from rsiplat.host import Host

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

## Remote API stub — `TrainingApiBackend` (and friends)

| | |
|---|---|
| Module | `src/rsiplat/compute/backends/stubs.py` |
| Class | `TrainingApiBackend` — Tinker-like remote training API (no container; TRAIN/INFER verbs). |
| Also | `RjobRlaunchBackend`, `ApptainerSlurmBackend`, `KubernetesBackend`, `HarborSandboxBackend` — scheduler-family stubs with honest `Capabilities` and `supports("lifecycle") is False`. |
| Design notes | `docs/PJLAB_ADAPTER_DESIGN.md` (rjob / sandbox mapping). |

```python
from rsiplat.compute.backends.stubs import TrainingApiBackend, RjobRlaunchBackend

api = TrainingApiBackend()
assert api.capabilities().name == "training-api"
assert api.supports("lifecycle") is False  # refuse until filled in

rjob = RjobRlaunchBackend()
assert rjob.supports("provision") is False
```

Plan compilation (`compile_cycle_plan`) treats missing lifecycle as an explicit
refusal — never a silent downgrade to local unless `allow_fallback=True`.

## Platform checklist (agents / CI)

Beyond per-backend tests, call:

```python
from pathlib import Path
from rsiplat.conformance import assert_platform_conformance
from rsiplat.compute.backends.local import LocalProcessBackend
from rsiplat.host import Host

def host_factory(path: Path) -> Host:
    return Host.create(task, LocalProcessBackend(path / "units"), path / "run")

assert_platform_conformance(host_factory)
```

Pytest entrypoint: `tests/test_conformance_platform.py`.
