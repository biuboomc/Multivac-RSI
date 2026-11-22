# Compute factories for trusted task plugins

`plugins.compute` explicitly selects installed `multivac_rsi.backends` factories for
one run. The same run-scoped resolver creates the driver backend and can be
injected into a trusted TaskSetup before asset preparation:

```python
class UserTaskSetup:
    def configure_compute(self, resolver):
        self.compute_resolver = resolver

    def prepare_package(self, package):
        self.eval_backend = self.compute_resolver.create(self.evaluator_compute)
        return package
```

`evaluator_compute` uses the same `{backend, options}` specification as the
top-level `compute`. It can select a distinct instance/environment of the user's
factory. Factories are loaded only when explicitly selected. `--check` discovers
selections without loading them. Unknown names, malformed specs and builtin
shadowing fail instead of choosing a fallback. Resolution does not register
factories globally, so another run cannot inherit a prior run's selection.

Evidence: `tests/test_compute_resolver.py` actually constructs two custom-selected
LocalProcessBackend instances, injects the resolver through configured startup
and checks factory isolation. Combined related tests35 passed on Windows.
This proves factory selection/injection, not remote physical-environment or
isolation conformance. Existing task plugins' private shared-workspace assumptions
and cross-Host cumulative budgets still need a public contract and real tests.
Installed live snapshots are not changed by this source improvement.
