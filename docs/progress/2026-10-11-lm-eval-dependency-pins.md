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
