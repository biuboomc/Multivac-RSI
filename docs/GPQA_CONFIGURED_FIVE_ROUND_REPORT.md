# GPQA Five-Round Validation via Configured Entry Point

Run: `configured-run-20261008-220214`, with Gemini 3.8 Flash driving the DSH Agent; target model: MiniCPM5-2B. The Agent autonomously generated training examples, requested training compute, executed training, submitted candidates, read evaluation feedback, and selected the final candidate. The Host launched a single session and responded to platform requests and fixed evaluations without generating next-round research examples.

| Item | Full100 Accuracy |
| --- | --- |
| Fixed initial model | 0.37 |
| Round 1 | 0.37 |
| Round 2 | 0.27 |
| Round 3 | 0.32 |
| Round 4 | 0.33 |
| Round 5 | 0.31 |

The Agent autonomously selected `att-23946a5279` (Round 1), achieving a final score of 0.37. It did not surpass the baseline. Each round used 16 newly synthesized examples and 1 CUDA LoRA step, followed by merging into full weights and evaluating on `seed23_random_100`; this was a small-scale closed-loop platform validation rather than a reproduction of the original paper's training scale or performance gains.

Weight directory digests were independently recomputed for each of the five **frozen evaluation candidates**, and every one matched the Broker submission digest as well as the `model_fingerprint` recorded in the corresponding full100 scoring receipt. The `evaluator_fingerprint` across all five receipts also matched the baseline. Successful training executions and their `--out` paths mapped cleanly to the submitted candidates; subsequent example changes, weight changes, temporal ordering from prior-round feedback to new examples and training, baseline requests, and final candidate selection all passed the revised audit. Live SDK tool calls were also inspected online during the run, showing post-feedback example authoring and resource requests.

The session exited with code 0, `stop=attempts`, and `completed_attempts=5`. All 17 workers queried by this run's unique RSI mount name were in the `Stopped` state, including retries, training workers, evaluation workers, and the CPU Agent worker. No extra jobs had to be submitted or destroyed during teardown.

The original `process-configured.json` still carries `status: failed`: the legacy audit in the original launcher matched research rounds by request sequence index, became misaligned when the Agent performed its own retries, and marked only `feedback_driven` as `false`. The original report was preserved without hot-patching or re-running the run; the updated audit associates candidates through successful training outputs and adds a final-selection check, passing every check.

Evidence: `docs/evidence/2026-10-09-gpqa-five-round-final.json`; remote `gpqa_audit_v2_receipt.json`, `gpqa_owned_jobs_discovery.json`, and `gpqa_frozen_candidates_receipt.json` reside under the run's control root directory. The original Gate, Monitor, ledger, synthesized examples, candidates, and scoring receipts remain retained.

Remaining platform gap: the full native DSH session file was not exported automatically and cannot be re-read from the controller once the worker stops; live online observation cannot substitute for complete raw trajectory archival. Before the next live run, private, redacted, pre-release retention of SDK trajectories must be added and verified against the current public release. This run remained pinned to its initial configuration snapshot; subsequent fixes to relay handling, status observation, and argument validation belong to separate verification runs. Five rounds of training, scoring, and final selection are verified here, which does not imply that all platform objectives or final public-release regression checks are complete.
