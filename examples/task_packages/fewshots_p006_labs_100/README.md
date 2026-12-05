# Few Shots p006: Low autocorrelation binary sequence of length 100

Low-autocorrelation binary sequences (LABS) are a standard hard benchmark from radar, sonar, and statistical physics. Metric: `energy` (min), scored as the verifier's own number. Current live record: **578** (`E == 2 (mod 4)` / `E ≡ 2 (mod 4)` for `n=100`, `required_score` `577`, next achievable step `<= 574`), minimum margin `1` (absolute). Workflow follows upstream [`skills/take-a-shot/SKILL.md`](https://github.com/few-shots/few-shots/blob/main/skills/take-a-shot/SKILL.md) plus continuous multi-angle improvement (`baseline_harness/AGENTS.md` and `improvement_objects.json`).

Evaluation plugin: `solver-checker`. The candidate is `solver/` with entrypoint `run.sh`, writing `certificate.json`; the Host runs a frozen copy in a fresh offline `heval` lease, then a separate lease runs `verify/verify.py` unmodified (`checker/score.py`, aligned 100% with official `scripts/fslib.py` verdicts `breakthrough`/`below_epsilon`/`not_record`/`below_baseline`/`duplicate`, `required_score`, `canonical_hash` dedup, `progress`, and `merit_factor`) on the certificate that came back.

- Metric: `energy` (`objective`, minimize; invalid scores `100000`).
- Baseline: `solver/solve.py` prefers `solver/certificates/p006.json`, then `<instance>/current_record/certificate.json`, then `<instance>/baseline/certificate.json` (`578.0`).
- Instance staging: `baseline/certificate.json`, `solutions/`, `known_shots.json`, cleaned `FEWSHOT.md` (HTML comments and invisible Unicode stripped; third-party ideas only), `record_chain.json`, `templates/SHOT.md`, `verify/verify.py`. Raw `shots/*/SHOT.md` and `shots/*/VERIFIED.md` are never copied.
- Deliverable: stage best verified certificate at `solver/certificates/p006.json` and filled shot metadata at `solver/shot/SHOT.md` matching `<instance>/templates/SHOT.md`.
- Budget: `900 s` per attempt on `2` CPUs, `8 GiB`; verifier timeout `180 s`; stop policy `agent_decides` (`min_attempts: 1`).
- Splits: `p006` (`dev`), `p006-f` (`validation`), `p006-t` (`test`).

## Prepare the source (once, outside any run)

Clone [few-shots/few-shots](https://github.com/few-shots/few-shots) locally (never staging raw `shots/*/SHOT.md` or `shots/*/VERIFIED.md`):

```
SRC=$RSI_ROOT/source/sources/fewshots_p006_labs_100_v3
python3.12 prepare_source.py --repo /var/tmp/few-shots --out $SRC   # needs Python 3.11+
python -m multivac_rsi_evals_solvers.solver_checker finalize $SRC --references $SRC/references.input.json
```

`finalize` prints the `SHA256SUMS` digest; record it in `task_setup.options.sources.data.files.SHA256SUMS` of the run config.

## Image and launch

Latest-framework layered configs (using `{site:agent_runner_image}` and `baseline_harness`):
- `examples/run_configs/accept_fewshots_p006_layer2_gpt_codex.json`
- `examples/run_configs/accept_fewshots_p006_layer2_deepseek_dsh.json`
- `examples/run_configs/accept_fewshots_p006_layer3_gpt_codex.json`

## Submitting a result upstream

Not done automatically by the run. Prepare `solver/certificates/p006.json` and `solver/shot/SHOT.md`; pushing a branch and opening a GitHub PR requires explicit user approval per `take-a-shot/SKILL.md`.
