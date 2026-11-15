# Source prepared, sentinels, spread (2026-11-15)

## 1. Exact preparation

    python3 -I examples/task_packages/aisle_color_4targets_openloop/prepare_source.py --repo <clone at ff377f3b> \
        --trees {site:rsi_root}/source/sources/aisle_color_openloop_multitarget/checker/model_trees.json \
        --out {site:rsi_root}/source/sources/aisle_color_4targets_openloop
    PYTHONPATH=src python3 -m rsiplat.task_evaluations.solver_checker references \
        --config examples/run_configs/aisle_color_4targets_openloop_configured.json \
        --source {site:rsi_root}/source/sources/aisle_color_4targets_openloop \
        --solver examples/task_packages/aisle_color_4targets_openloop/baseline --work <empty dir> > references.json
    PYTHONPATH=src python3 -m rsiplat.task_evaluations.solver_checker finalize \
        {site:rsi_root}/source/sources/aisle_color_4targets_openloop --references references.json

Fresh secret seed, in `sealed/selection.json` only. Re-running with `--seed <that seed>` reproduced the
source byte for byte.

| Item | Value |
|---|---|
| asset / dump | `a52a7bb3...24819` / `cb858ea29868b20f4a287925cefbb1ac907adf9d8a91ef588776d3a6d37ad742` |
| draws | 106 drawn, 50 rejected by the 5.0 CIEDE2000 separation rule, 56 kept (14 layouts) |
| splits | dev 3 layouts (upstream's + 2 drawn), validation 6, test 6 (24 target colours each) |
| `SHA256SUMS` digest (pinned in the run config) | `f3969f3c9e12c751fdcbaff1abd1f8e00fb7560b6f452892689c62ea9339da08` |

## 2. Sentinels on the prepared source (packaged checker; 120 = infeasible)

| Plan | dev (3 layouts) | validation (6) | test (6) |
|---|---|---|---|
| upstream `reference_plates.json`, everywhere | 22.46; **published layout 4/4 solved, reward 0.9975** | 25.04, 0/24 | 32.91, 0/24 |
| no-op: empty plan | **120, all infeasible** | 120 | 120 |
| no-op: one plate with an invalid recipe | **120, all infeasible** (plate rejected) | 120 | 120 |
| no-op: one all-water plate | 34.30, 0 solved | 32.13 | 27.56 |
| each drawn layout's own recipes as one plate (sealed witness) | 8/8 drawn solved | 0.004, **24/24**, reward 1.0 | 0.0035, **24/24**, reward 1.0 |
| `baseline/` (per-well linear-mixing prior, 20 plates) | 2.841; 2/12 | **2.6395**; 8/24, reward 0.307 | **3.6344**; 5/24, reward 0.182 |

Acceptance: upstream's reference plates solve the published layout with the stated oracle reward, and a
no-op fails (infeasible). Reference split means: dev `2.8409652224785336`, validation
`2.6395486130023937`, test `3.6343961668141347`.

## 3. Spread of one fixed method

`baseline/design.py --seed S --jitter J`, seeds 0-49:

| J (µL) | split | min | Q1 | median | Q3 | max | sd | solved / seed (of 24) | max solved |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | validation | 2.074 | 2.387 | 2.504 | 2.613 | 2.968 | 0.186 | 8.8 | 11 |
| 5 | test | 3.023 | 3.358 | 3.427 | 3.593 | 3.851 | 0.179 | 5.7 | 7 |
| 10 | validation | 1.967 | 2.389 | 2.573 | 2.714 | 3.108 | 0.252 | 8.2 | 12 |
| 10 | test | 2.937 | 3.287 | 3.479 | 3.615 | 3.813 | 0.225 | 5.9 | 9 |
| 20 | validation | 2.076 | 2.431 | 2.603 | 2.834 | 3.315 | 0.284 | 8.1 | 11 |
| 20 | test | 2.824 | 3.364 | 3.609 | 3.801 | 4.305 | 0.314 | 5.3 | 9 |

Reading:

- **Scale: one method's split mean has a seed sd of about 0.2-0.3 CIEDE2000**, smaller than color_001's
  multi-target 0.3-0.5 because each layout already averages four targets and twenty plates give each
  well twenty tries. A held-out improvement of at least **0.6** (two sd) is the bar; under 0.3 is noise.
- **Solved targets are the comparison with power on the count side**: the baseline method solved 5-9 of
  24 test targets per seed and never more than 9; 12 or more of 24 is outside it.
- As in the colour package, the splits differ in level by design (the baseline's test mean is about 1.0
  above its validation mean): a held-out gap is read against the baseline's own gap in the same run.
