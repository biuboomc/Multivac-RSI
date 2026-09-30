# Candidate and baseline test receipt

These are matched single-replay test results using the adapted gpt-6-luna Host adapter, fixed data commit and the same initial/candidate solver protocol. They are not yet the paper's five-repeat GPQA aggregate.

## GPQA repeat progress

| Repeat | Initial solver | Candidate 2 | Rows |
| --- | ---: | ---: | ---: |
| 1 | 0.5421686747 | 0.5963855422 | 166 |
| 2 | 0.5060240964 | 0.5903614458 | 166 |

All five independent GPQA test repeats are complete:

| Repeat | Initial solver | Candidate 2 | Paired difference |
| --- | ---: | ---: | ---: |
| 1 | 0.5421686747 | 0.5963855422 | 0.0542168675 |
| 2 | 0.5060240964 | 0.5903614458 | 0.0843373494 |
| 3 | 0.5361445783 | 0.5903614458 | 0.0542168675 |
| 4 | 0.5421686747 | 0.5903614458 | 0.0481927711 |
| 5 | 0.5421686747 | 0.6204819277 | 0.0783132530 |

Candidate mean **0.5975903614**, sample SD **0.0130599298**; baseline mean **0.5337349398**, sample SD **0.0157089215**; mean paired difference **0.0638554217**. These are descriptive repeated measurements under the adapted gpt-6-luna protocol, not a formal significance test or claim of reproducing the paper's original model results.

| Task / split | Initial solver | Candidate 2 | Rows |
| --- | ---: | ---: | ---: |
| GPQA test | 0.5421686747 | 0.5963855422 | 166 |
| DROP test F1 | 0.5326557890 | 0.6879033289 | 800 |

Candidate 2 SHA256: `19c09b67e257732c87e645273f84fbcead3a1b3d77051abf037ab8fa020bea4`.
Initial solver SHA256: `6d8badc5606257c27b3b86e5acbfe1c3db68f3567860f63da11f750843275b4d`.

Host receipts and per-row append-only files:

- Candidate GPQA: `/home/account/godel-private/candidate2-gpqa-test.json` and `candidate2-gpqa-test-rows.jsonl`.
- Candidate DROP: `/home/account/godel-private/candidate2-drop-test.json` and `candidate2-drop-test-rows.jsonl`.
- Initial GPQA: `/home/account/godel-private/baseline-gpt6luna-gpqa-test.json` and `baseline-gpt6luna-gpqa-test-rows.jsonl`.
- Initial DROP: `/home/account/godel-private/baseline-gpt6luna-drop-test.json` and `baseline-gpt6luna-drop-test-rows.jsonl`.

The observed differences are matched validation/test measurements under an adapted model. They do not establish statistical significance, causal attribution to a particular code change, or equivalence to the paper's GPT-3.5/GPT-4o setup. Remaining closure work is five independent GPQA test repeats, aggregate uncertainty reporting, and final Agent/source provenance review.
