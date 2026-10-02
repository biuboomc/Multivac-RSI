# Platform consolidation regression

The `repro/platform-consolidation` snapshot was archived to a unique temporary
directory on control-host and tested with:

```text
python -m pytest -q -rA
```

The command exited successfully. The full suite passed; four tests were
skipped because optional Docker or RSIBench-Data dependencies were not present
in the temporary control environment:

- Docker daemon unavailable;
- `rsibench-data-ref` absent;
- two tests requiring the external RSIBench-Data checkout.

The focused iteration, task-package, PostTrainBench and monitor tests also
passed. No rjob was submitted by this regression run and no remote directory
was removed.
