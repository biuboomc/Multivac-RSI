# Gödel native trace export diagnosis

The configured Agent run `runs/godel-20261010-beb7cece41` completed three
frozen solver evaluations and selected `att-3d0e477159`. Its candidate metrics
were GPQA accuracy 0.96875 and DROP F1 0.78611328125, 0.9042671875 and
0.885990625, respectively; the baseline was 0.96875 and 0.8611453125. The
Agent selected the third candidate, not the highest-DROP second candidate.
The controller stopped with `evidence_capture_error`, so this run is not a
successful current-runtime acceptance.

The worker's native DSH session was preserved on disk. A read-only shape
inspection found 1,838 valid JSONL records in the compressed source when
splitting on byte LF. The pinned runtime exporter instead decoded UTF-8 and
used `str.splitlines()`. Unicode line separators inside a JSON string were
mistaken for record boundaries, producing the recorded `JSONDecodeError`.
The exporter and verifier now split JSONL on byte LF. The regression test
contains a literal U+2028 inside a record. Selected Linux native-trace tests
pass.

An operator retrospectively exported and validated all 1,838 records at
`operator_verification/native_trace_recovered_20261010.tar.gz`, with metadata
in `operator_verification/native_trace_recovery_20261010.json`. Both files
are restricted to the run owner. This recovery preserves evidence for audit;
it does not replace the failed runtime retention receipt or mark the run
successful. A new configured Agent run using the fixed exporter is required
to verify automatic required-trace retention and task finalization.
