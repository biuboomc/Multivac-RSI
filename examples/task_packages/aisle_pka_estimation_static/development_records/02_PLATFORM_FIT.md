# Platform fit

## Why static, not closed loop

Upstream is closed loop: each `measure` action returns one spectrum image and the agent chooses the next
buffer and volume under a ten-action budget. The shipped `solver-checker` plugin invokes a solver once per
instance with files in and one answer out, so this packaging hands the solver all nine spectra of one volume
and removes the experimental-design half. Restoring it needs the same platform change the colour package
named (a budgeted, Host-side measurement service the solver calls during its run), not anything specific to
images.

## Why this is the first consumer of image observations

What the platform did not have before this package is a way for the **Agent** to be told "these files are
images, look at them". The solver-checker plugin already copied the dev split, PNGs included, into the
Agent's workspace; nothing said they were images, nothing bounded their size, and nothing checked that a
held-out spectrum could not be staged under a dev name. `observations.json` declares the dev spectra as one
image channel; at stage time the platform checks every matched file's signature, pixel size and byte size
against it, refuses a stage holding sealed bytes, and writes `.rsi/observations.json`, the index the Agent
reads.

## What is not verified

- No run has been made. Whether the configured harness and driver actually pass an image to the model is
  the acceptance question; see the design note's engine matrix. In particular the `declared-api-limits`
  driver bound admits inline images only on chat completions, and counts their bytes as input tokens.
- The reference solver here is `prior-only` (median buffer pH, no image read). Upstream's image-digitising
  method was read, not ported; a stdlib port is the natural second reference.
