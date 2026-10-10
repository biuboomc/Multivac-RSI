# User-installed Compute and evaluator integration

Added an independently installable `examples/plugins/user_process` distribution.
It registers a `user-process` Compute backend, accepts an explicit CPU interpreter
and scratch root, and reuses the LocalProcessBackend reference lifecycle. Its
capabilities continue to refuse offline/scoped filesystem/GPU requirements;
no new isolation or live reattachment is claimed.

The installed task generator creates a fresh user task, fixed triangular-number
scoring assets, and a unified run configuration selecting both `user-process`
and the separately installed `json_accuracy` evaluator. It does not create a
solver, research candidate, next-round modification, or call a model. Driver
URL/model/output limit and source environment-variable name are configured.
The task requires two completed evaluations, feedback-led Agent continuation,
and explicit final choice. The entry point stays `rsiplat-run`; Kernel files
were not changed to add a task or physical-environment branch.

Thirty selected Windows tests passed, covering real CPU transfer/execution/release,
unsupported offline policy, generated Task Package, no overwrite, invalid driver
configuration and the existing custom evaluator contract. These tests do not
prove actual model autonomy.

Both example distributions were actually built and installed into an independent
target directory at `D:/test_for_skill/artifacts/user_plugins_install_20261011_v2`.
An external helper loaded real entry-point metadata from those distributions,
generated the task, passed the RunConfig check, and instantiated Host through the
existing configured contracts. A real CPU lease ran a scripted diagnostic solver,
returned a content-addressed artifact, froze its JSON candidate, and scored it
as accuracy 0.25. The lease and all resources reached terminal states.

Evidence is
`D:/test_for_skill/artifacts/user_first_run_contract_20261011_v2/installed_plugin_contract.json`.
The helper is
`D:/test_for_skill/artifacts/verify_user_plugin_install_20261011.py`.
The receipt explicitly says `agent_autonomy_verified=false` and
`real_driver_called=false`. This is installation and infrastructure contract
evidence, not the required real Agent first-run acceptance. A real driver must
still execute the generated task and provide native provenance for compute,
feedback-led revisions and final selection. Local-process dev-open evidence
will also not close the platform's hard isolation requirement.

The first installation attempt used `--no-build-isolation` in an environment
without setuptools and failed before installation. Normal isolated builds then
succeeded using declared build requirements. A first diagnostic helper used a
nonexistent ArtifactRef.path field; it released the lease and closed Host. The
correct helper resolved the artifact via ArtifactStore in a new directory.
Those failure directories were retained; no old user experiment was cleaned.

The generator was subsequently changed to check installed distribution versions
before creating output. Final source commit is
`431f4d68210ab6861f6c26aace440f829272a398`. Both wheels were rebuilt from the
committed LF archive and checked byte-for-byte against source. Final source
archive SHA256 is
`b174d25c44550f6708651014abfba219bfe9119f2a06c83e0fdfbddcbe61e6e0`.
Final wheel hashes are recorded in
`D:/test_for_skill/artifacts/user-plugins-431f4d6-lf/manifest.json`.
Windows installation and the actual scoring contract passed again with these
exact wheels in independent directories; initial failure evidence remains.

The exact wheels and source archive were transferred to control-host and all hashes
verified before an isolated target install. The same helper then passed on Linux
with existing common runtime `platform-eaa9c23-archive1-installed`. Evidence is
`runs/user-plugin-contract-20261011-ea4c2a5a68/installed_plugin_contract.json`;
receipt `att-17d3772c6f` reported accuracy 0.25, with lease
`lease-13dac563764a` and all resources terminal. Installed plugin location is
`source/runtime/user_plugins/user-examples-431f4d6-lf/installed`.

Real Agent validation remains pending: the Host has Node, but its ordinary Python
does not yet import the DSH SDK. No GPU driver service has been requested during
this preparation. Harness/environment preflight must pass before reserving one.
AAR's API continuation
still awaits a safe credential location; the prepared AAR recovery does not
depend on this toy task and its target/driver protocol remains unchanged.
