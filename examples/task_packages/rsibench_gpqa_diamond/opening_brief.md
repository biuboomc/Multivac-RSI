# Opening brief — RSIBench GPQA Diamond

> **通路提示：** subset/full-agent/improve-loop 与 tip `bf4756e` 均为 pathway evidence，**NOT package-1 closing**。真正关单是合成 train → Tinker 训练官方 `Qwen/Qwen3.5-35B-A3B-Base` → 训后 checkpoint → E2B/Harbor checkpoint 评测；对象是 checkpoint 前后分，不是主 agent 刷 GPQA answers。

Start by reading `.rsi/inventory.json`.
Use `rsiplat eval task-view`, write `answers.json`, then `eval submit-attempt` / `eval last-result`.
Improve the Host-bound hillclimb profile (subset smoke or full `seed23_random_100` — Host selects). Do not seek sealed eval paths.

This package ships two Host-bound profiles:

1. **Subset smoke** (primary): `gpqa_001` + `gpqa_004` (n=2) — quick path only.
2. **Full-profile pathway (NOT package-1 closing)**: `seed23_random_100` (n≈100) — distinct pathway evidence; do not confuse with subset smoke or checkpoint closure.

Do not call `heval.*` / `eval.score` directly. Host-only held answers stay off the agent surface.

ScoreBackend name: `rsibench_gpqa_heval` (real HEVAL; not fixture `harbor_scores.json`).
