# Fixed trainer — MiniCPM SFT smoke

入口：`train_minicpm_sft_smoke.py`

- **关单角色：** 固定 trainer（非 agent 自研配方交差）。
- **输入：** `--data` 合成 train JSONL；`--base` / `RSI_BASE_MODEL_SOURCE`（显式 MiniCPM，无平台默认）。
- **输出：** `--out` checkpoint 目录（candidate WEIGHTS）。
- **集群：** rjob TRAIN lease，gpu≤1，release=stop，仅平台 RSI remount（见 `docs/ADAPTER_CONTRACT.md`）。
- **镜像：** 需 `torch`+`transformers`（可选 `peft`）。示例 DEPLOY/TRAIN 镜像见 package README；经 `RSI_TRAIN_IMAGE` / `--image` 显式传入。
- **`--dry-run`：** 只写布局/BOUNDARY，**不是**关单证。
