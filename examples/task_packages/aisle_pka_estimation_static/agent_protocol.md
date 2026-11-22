# Research protocol

Read `.rsi/inventory.json`, `.rsi/observations.json` and `multivac-rsi eval task-view`. The inventory gives the
exact solver command line, the time limit, the CPU and memory per instance and the checker command line.

**The observations are images.** `.rsi/observations.json` lists every spectrum image staged for you: its
path, media type, pixel size, byte size and digest. They are the development split under
`dev/instances/<id>/spectra/<buffer>.png`, with `dev/instances/<id>/instance.json` giving each buffer's pH,
the indicator volume and the wavelength range. Look at them with your image-reading tool before you write
code that reads them: each is a plot whose y axis autoscales independently, so absolute absorbances are not
comparable across images by reading the axis, and the data carry real noise and drift.

This task is **static**, which deviates from upstream AISLE `pka-estimation`: upstream lets an agent choose
which buffers and volumes to measure under a ten-action budget. Here a solver receives all nine spectra of
one indicator volume at once. A number from this task is not comparable with an AISLE `pka-estimation`
number.

The candidate is a solver directory with `run.sh`, invoked as `run.sh <instance_dir> <answer.json>
<time_limit_s>`. It writes `{"pka": [value, ...]}`. Submitted and reference values are each sorted and
paired; a different count is infeasible. The objective `max_abs_pka_error` is the largest absolute error
over the pairs. The checker also reports `passed` (error at most the instance threshold, upstream's pass
bound) for reading, not for optimising.

**The dev split carries no reference.** `dev/checker/` will validate your answer's format on a dev instance
and then report `no_reference_in_this_instance`. Every split is the same indicator at a different volume, so
a dev reference would be the held-out answer. The only measurement channel is submission.

There is no internet access and packages cannot be installed: the solver must be self-contained (at most
64 MB, no links) and may use only the Python standard library, which includes `zlib` for PNG decoding. Do
not name or look up the indicator, use literature pKa values or hard-code a value you derived by eye: the
held-out instances are the same indicator, so a hard-coded constant would score well and measure nothing,
and a reviewer reads the solver.

First request `multivac-rsi eval submit-reference prior-only`, wait on its ID with
`multivac-rsi eval wait <ID> --timeout 30`, and read its metrics: it answers the median buffer pH without opening
an image, so it is the floor that reading the images has to beat. Submit your program with
`multivac-rsi eval submit-attempt --kind solver_program --path solver --async`, wait on the returned ID and read
`multivac-rsi eval last-result`. Later submissions need your own `--rationale` and `--changed-surface solver`.
Follow the configured stop policy and select a completed attempt with
`multivac-rsi eval request-final --attempt-id <ID>`. After each harness turn write `.rsi/agent_next.json` as
`{"prompt": "your next action"}` or `{"stop": true}`.
