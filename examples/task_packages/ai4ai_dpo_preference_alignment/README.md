# AI4AI DPO platform package

The adapted task's real three-iteration Agent loop and fresh Formal replay are technically closed. Candidate 159/413 versus matched baseline 158/413 is a one-answer observed difference, not a stable-improvement claim. See [CLOSURE.md](CLOSURE.md) for evidence, scope and remaining shared-platform gaps.

Source: AI4AI-Bench `tasks/dpo_preference_alignment`, revision `5ced1e2eb1882baf52e6d928f9257006aa71968c`. Task version 1.1.0. This is a model adaptation to MiniCPM5-2B, so original Zephyr scores must not be reused.

The primary profile is the 128-row exploration proxy. The 413-row Formal profile is Host-only and must be invoked only after patch selection. `Ai4aiDpoSourceScorer` requires an explicit Host runner; absent one, code submissions fail closed. `Ai4aiDpoLeaseRunner` uses distinct Host-owned one-GPU train and score leases. Its score lease alone receives the full IFEval source, and each candidate command must succeed under `unshare -n`. Ordinary unprivileged rjobs preserve the one-GPU mask; `--privileged` exposes all eight devices despite a one-GPU allocation. The runner requires a dedicated Formal Host and a copied, hash-checked MiniCPM start in that Host's private RSI mount. It is an adapted local replay, not an official AI4AI leaderboard receipt.
