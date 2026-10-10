# lm-eval configured dependency version checks

The native lm-eval adapter now accepts `evaluator_runtime.version` and
`dependencies` as exact distribution-version pins. Declared library and
dependency versions are checked using the scoring command's Python interpreter
and environment, without importing model code. Missing packages or different
versions fail before the scoring command. Versions are checked again before
writing a completed receipt, and verified values are included as
`metadata.dependency_versions`.

Example native runtime fields:

```json
{
  "python": "/host/evaluator-env/bin/python",
  "version": "0.4.9.2",
  "dependencies": {"transformers": "4.57.6", "huggingface-hub": "0.36.2"}
}
```

The selected interpreter must also be the configured command interpreter.
This check does not provision an image, install dependencies, establish code
content identity or prove environment isolation. Images, dependency manifests
and execution isolation remain the selected backend's responsibility. Older
configurations with no declared pins retain their behavior and must not be
reported as newly version-verified. Live AAR and AI4AI task snapshots are
unmodified by this change.

The backend factory now validates target shape and conflicting version pins
before creating its lifecycle executor. Local adapter, lifecycle and runtime
context selections passed with 18 indicators (exit zero). Tests use actual
Python distribution-metadata discovery in a controlled environment, reject a
wrong version before scoring, reject mutation during scoring without emitting
a receipt, and cover conflicting startup declarations. They do not replace
the prior actual lm-eval/ARC model smoke or constitute a new benchmark run.

## Real installed-environment preflight

Immutable runtime commit `457f31913ae6c8ccecbd42a28d0e4157cd255788` was installed
under `source/runtime/platform/platform-457f319-archive1-installed`, wheel
SHA256 `20e7a9cdbe2f84f837ecc76131a8683e65d1dd5980fd53a05d57de863d9ae40d`.
Run `lm-eval-version-preflight-20261011-b4a33596c2` used the pinned ROLL image
and versioned evaluator layers. Its same-interpreter checks observed lm_eval
0.4.9.2, Transformers 4.57.6 and Hugging Face Hub 0.36.2; an intentionally
wrong lm_eval version was rejected. No models were loaded, no provider calls
were made, and no benchmark was scored. The job requested zero GPUs.

Actual scheduler job `lm-version-0f9aa9437faa-90388097` in namespace
`ailab-project` was verified Succeeded. Querying only the requested name or
the default namespace returned no match; that was not treated as a failure or
a reason to resubmit. The retained JSON receipt reports `ok=true` and
`wrong_version_blocked=true`.
