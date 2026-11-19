# Equivalence proof and source (2026-11-19)

## 1. Equivalence proof

Loader: a private Python 3.12 venv holding upstream's simulator pins exactly
(`numpy==2.5.4 lightgbm==4.7.0 scikit-learn==1.9.1 joblib==1.6.0`), as for the colour package's
conversion (`aisle_color_001_openloop/development_records/06_SOURCE_PREPARED.md`). The clone is
`ff377f3b92966383d262c957740f797bec5a6add`, with a clean working tree.

    <venv>/bin/python -I examples/task_packages/aisle_color_4targets_closedloop/equivalence.py \
        --repo <clone> \
        --trees {site:rsi_root}/source/sources/aisle_color_4targets_openloop_practice/checker/model_trees.json \
        --walker {site:rsi_root}/source/sources/aisle_color_4targets_openloop_practice/checker/score.py \
        --out equivalence.json

| Item | Value |
|---|---|
| asset (LightGBM bundle) sha256 | `a52a7bb3c6af4f1807a285ef891ff7aff8021f1dd4df56af35fe9fc16ce24819` |
| dump sha256 (canonical, as recorded in the dump) | `cb858ea29868b20f4a287925cefbb1ac907adf9d8a91ef588776d3a6d37ad742` |
| dump file sha256 | `d93b5201c02cc4a4cd85afc390fcae3ba51e9a51a7cd27f94d182280fd0c0821` |
| walker (`checker/score.py`) sha256 | `e2352c51ba650b6fb9fb7498bb7ae48ba50ed4550f11278570ac97e54471ad51` |
| published observations | 102 recipes, largest Lab difference `8.5e-14` |
| 5 µL simplex lattice | 12341 recipes, `1.3e-13` |
| uniform integer compositions, seed 0 | 20000 recipes, `1.4e-13` |
| **largest difference overall** | **`1.4210854715202004e-13`** over 32443 recipes; tolerance `1e-9` |
| recipe tables digest | `89f7d45251054a58921e6cbbb98866987c833012b70e19d1b392944555e647ff` |

The open loop had checked only the 102 published observations. The service now runs the dump through
this walk, and that pair is bound to the bundle across the whole recipe simplex, not only where upstream
published a colour. No predicted colour is written to `equivalence.json`.

Since review (2026-11-19): `equivalence.py` refuses a clone that is not at the pinned commit or has a
dirty working tree, and fails on a missing, extra, short, NaN or infinite prediction. `prepare_source.py`
re-derives coverage instead of trusting the file: `upstream.commit` must equal `--commit`, the lattice
(step at most 10 µL) and the seeded uniform draw (at least 10000) are rebuilt and their recipe-table
digests compared, the published set must be exactly the clone's published recipes, and
`recipe_tables_sha256` and `max_abs_diff` must be the sets' own. The proof above passes these checks
unchanged. Both scripts set `sys.dont_write_bytecode`: the first proof run left
`checker/__pycache__/score.cpython-312.pyc` in the pinned open-loop source. It is not in that source's
`SHA256SUMS`, so the pin still holds; it is left in place and listed for cleanup.

## 2. Source

    python3 -I examples/task_packages/aisle_color_4targets_closedloop/prepare_source.py \
        --from {site:rsi_root}/source/sources/aisle_color_4targets_openloop_practice \
        --repo <clone> --equivalence equivalence.json \
        --out {site:rsi_root}/source/sources/aisle_color_4targets_closedloop

| Item | Value |
|---|---|
| open-loop source checked against its `SHA256SUMS` | 25 files, digest `bab4088c42ad54c6d66de3295174ad7659b24a9ca27de2847acf28fcdfbb9ab4` |
| layouts | 21: dev 3, practice 6, validation 6, test 6 (the open-loop ones, unchanged) |
| published layout `aisle-4t-d01` | its `input.json` equals upstream's `environment/input.json` byte for byte |
| instance folders audited | 21; each holds only `input.json` and `instance.json`, no recipe, plate or model |
| files | 63 |
| **`SHA256SUMS` digest (to pin in the run config)** | **`fa260595287ebfbfa5be56ff39fd0ee312fb39cf9ee634afde68b816c81232f9`** |

No reference values yet: the plugin's references step will write `references.json` and the source will
be pinned again then.
