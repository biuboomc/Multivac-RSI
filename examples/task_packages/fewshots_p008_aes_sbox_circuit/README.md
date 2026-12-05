# Few Shots p008: Smallest circuit for the AES S-box

Every gate saved in the AES S-box over `{AND, XOR, XNOR}` reduces hardware and bitsliced software cost. Metric: `gates` (min), scored as the verifier's own number. Shipped baseline: **106**; **current live record: 101 gates** (PR #31 `chunfeng11221/aes101-nist-interface-resub`, verified and staged in `current_record/certificate.json` and `solutions/`), target **`<= 100`** (`required_score` `100`), minimum margin `1` (absolute). Workflow follows upstream [`skills/take-a-shot/SKILL.md`](https://github.com/few-shots/few-shots/blob/main/skills/take-a-shot/SKILL.md) plus continuous multi-angle improvement (`baseline_harness/AGENTS.md` and `improvement_objects.json`).

Evaluation plugin: `solver-checker`. The candidate is `solver/` with entrypoint `run.sh`, writing `certificate.json`; the Host runs a frozen copy in a fresh offline `heval` lease, then a separate lease runs `verify/verify.py` unmodified (`checker/score.py`, aligned 100% with official `scripts/fslib.py` verdicts `breakthrough`/`below_epsilon`/`not_record`/`below_baseline`/`duplicate`, `required_score`, `canonical_hash` dedup, and `progress`) on the certificate that came back.

- Metric: `gates` (`objective`, minimize; invalid scores `10000`).
- Baseline: `solver/solve.py` prefers `solver/certificates/p008.json`, then `<instance>/current_record/certificate.json` (`101.0`, `fewshots_status: "duplicate"`), then `<instance>/baseline/certificate.json` (`106.0`).
- Instance staging: ALL 6 verified circuits (`106` in `baseline/certificate.json`, `105`..`101` + `mixed-core18-certificate.json` in `solutions/`, `101` in `current_record/certificate.json`), `known_shots.json`, cleaned `FEWSHOT.md` (HTML comments and invisible Unicode stripped; third-party ideas only), `record_chain.json`, `templates/SHOT.md`, `verify/verify.py`. Raw `shots/*/SHOT.md` and `shots/*/VERIFIED.md` are never copied.
- Deliverable: stage best verified certificate at `solver/certificates/p008.json` and filled shot metadata at `solver/shot/SHOT.md` matching `<instance>/templates/SHOT.md`.
- Budget: `900 s` per attempt on `2` CPUs, `8 GiB`; verifier timeout `180 s`; stop policy `agent_decides` (`min_attempts: 1`).
- Splits: `p008` (`dev`), `p008-f` (`validation`), `p008-t` (`test`).

## Prepare the source (once, outside any run)

Clone [few-shots/few-shots](https://github.com/few-shots/few-shots) locally (stages verified `solutions/`, `known_shots.json`, `current_record/certificate.json`, `record_chain.json`, `templates/SHOT.md`, and cleaned `FEWSHOT.md`, never raw `shots/*/SHOT.md` or `shots/*/VERIFIED.md`):

```
SRC=$RSI_ROOT/source/sources/fewshots_p008_aes_sbox_circuit_v3
python3.12 prepare_source.py --repo /var/tmp/few-shots --out $SRC   # needs Python 3.11+
python -m multivac_rsi_evals_solvers.solver_checker finalize $SRC --references $SRC/references.input.json
```

`finalize` prints the `SHA256SUMS` digest; record it in `task_setup.options.sources.data.files.SHA256SUMS` of the run config.

## Image and launch

Latest-framework layered configs (using `{site:agent_runner_image}` and `baseline_harness`):
- `examples/run_configs/accept_fewshots_p008_layer2_gpt_codex.json`
- `examples/run_configs/accept_fewshots_p008_layer2_deepseek_dsh.json`
- `examples/run_configs/accept_fewshots_p008_layer3_gpt_codex.json`

## Submitting a result upstream

Not done automatically by the run. Prepare `solver/certificates/p008.json` and `solver/shot/SHOT.md`; pushing a branch and opening a GitHub PR requires explicit user approval per `take-a-shot/SKILL.md`.
