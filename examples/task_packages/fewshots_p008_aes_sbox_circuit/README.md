# Few Shots p008: Smallest circuit for the AES S-box

Every gate saved in the AES S-box over `{AND, XOR, XNOR}` reduces hardware and bitsliced software cost. Metric: `gates` (min), scored as the verifier's own number. Shipped baseline: **106**; **current live record: 101 gates** (PR #31 `chunfeng11221/aes101-nist-interface-resub`, verified and staged in `current_record/certificate.json`), target **`<= 100`**. Workflow follows upstream [`skills/take-a-shot/SKILL.md`](https://github.com/few-shots/few-shots/blob/main/skills/take-a-shot/SKILL.md) plus continuous multi-angle improvement (`baseline_harness/AGENTS.md` and `improvement_objects.json`).

Evaluation plugin: `solver-checker`. The candidate is `solver/` with entrypoint `run.sh`, writing `certificate.json`; the Host runs a frozen copy in a fresh offline `heval` lease, then a separate lease runs `verify/verify.py` unmodified (`checker/score.py`) on the certificate that came back.

- Metric: `gates` (`objective`, minimize; invalid scores `10000`).
- Baseline: `solver/solve.py` prefers `solver/certificates/p008.json`, then `<instance>/current_record/certificate.json` (`101.0`), then `<instance>/baseline/certificate.json` (`106.0`).
- Deliverable: stage best verified certificate at `solver/certificates/p008.json` and filled shot metadata at `solver/shot/SHOT.md` matching `<instance>/templates/SHOT.md`.
- Budget: `900 s` per attempt on `2` CPUs, `8 GiB`; verifier timeout `180 s`; stop policy `agent_decides` (`min_attempts: 1`).
- Splits: `p008` (`dev`), `p008-f` (`validation`), `p008-t` (`test`).

## Prepare the source (once, outside any run)

Clone [few-shots/few-shots](https://github.com/few-shots/few-shots) locally (`prepare_source.py` stages only sanitized `record_chain.json`, `templates/SHOT.md`, and verifier-checked `current_record/certificate.json`, never `FEWSHOT.md` or `shots/*/SHOT.md`):

```
SRC=$RSI_ROOT/source/sources/fewshots_p008_aes_sbox_circuit_v2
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
