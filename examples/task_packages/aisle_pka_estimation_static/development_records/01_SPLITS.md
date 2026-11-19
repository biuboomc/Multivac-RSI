# Splits: one indicator, five volumes

Read on 2026-11-14 from the upstream clone at `ff377f3b92966383d262c957740f797bec5a6add`,
`tasks/chemistry/pka-estimation/`, with `python3 -I` and plain file reads; no upstream code was run.

## What upstream ships

- `environment/lab/spectra/`: **45 PNG files**, `<buffer>_<volume>uL.png` for nine buffers (A2 A3 A4 B1 B5 B2
  B3 B4 B6, measured pH 2.06 to 10.60) at five indicator volumes (1-5 uL). All 45 are distinct by sha256.
  Each is 3570 x 2370 pixels, 8-bit RGBA, 149 064 to 180 049 bytes (7.28 MB in all).
- `environment/lab/config.json`: the buffer pH table, budget 10, volume range [1, 5], pKa range [0, 14].
- `tests/test_outputs.py`: **one** reference value and a 0.20 threshold. Upstream's README names the
  indicator; this package does not repeat the name or the value anywhere the Agent's runtime is installed
  from.

So there is **one unknown indicator**. Disjoint splits over different unknowns are not possible from this
source.

## What this package does instead

One instance is one volume, nine spectra each:

| split | instances | Agent-visible | reference in instance |
|---|---|---|---|
| dev | 1 uL, 2 uL | yes as images in the solver-program run, by the `dev_spectra` channel; **not** in the harness self-improvement run, which declines that channel and gives its Agent no image tool (see `03_AGENT_ROLE.md`) | **no** |
| validation (gate) | 4 uL, 5 uL | no | yes |
| test (final) | 3 uL | no | yes |

The splits are **disjoint as images** -- no spectrum is in two splits, and the run configuration seals the
validation and test instance folders so the platform refuses a stage that holds any of their bytes -- but
they are **identical as chemistry**. A held-out number answers "does this method read spectra it has not
seen, at a different signal level", never "does it generalise to another indicator". Upstream's own
calibration of its image-only reference method shows the volume matters: 1 uL gives error 0.228 (fail),
3 uL 0.155, 5 uL 0.036.

The known gameable surface follows directly: the Agent can derive the pKa from the dev images and hard-code
it. The protocol forbids it and trajectory review is the check; the score cannot tell.

## What a real split needs

Spectra of **other indicators** measured the same way (same buffers or a recorded pH per sample, same
wavelength range, same rendering), each with its own reference pKa from the same fitting procedure. Upstream
says the data are PSI-Bench `pka_sim_v1` replays; whether PSI-Bench holds further indicators in that format
was **not checked** (it would need a download, which was not made). Options, in order of preference:

1. Obtain further PSI-Bench pKa datasets (other indicators) with their operational ground truth; one
   indicator per split instance, so dev, validation and test differ in chemistry.
2. Measure further indicators on the same platform (wet lab; out of scope here).
3. Not acceptable: synthesising spectra or re-rendering one indicator's data as another. That would be
   fabricated data, and a solver tuned on it would be measured on our generator, not on spectra.
