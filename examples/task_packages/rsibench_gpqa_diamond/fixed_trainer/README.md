# Fixed trainer — MiniCPM SFT

入口：`train_minicpm_sft_smoke.py`

- **关单角色：** 固定 trainer（非 agent 自研配方交差）。
- **输入：** `--data` 合成 train JSONL；`--base` / `RSI_BASE_MODEL_SOURCE`（显式 MiniCPM，无平台默认）。
- **输出：** `--out` checkpoint 目录（candidate WEIGHTS）。
- **集群：** rjob TRAIN lease，gpu≤1，release=stop，仅平台 RSI remount（见 `docs/ADAPTER_CONTRACT.md`）。
- **正式配方：** `--epochs 1`，逐行训练全部数据，每行一个优化步；可配置多个完整epoch。省略调度参数也默认为一个epoch。仅显式 `--steps N` 进入历史smoke模式，不作为完整数据训练。
- **方法：** `--method lora`（默认，需peft）或 `--method full`；依赖失败直接退出，不静默切换方法。`--lr`和`--seed`显式可配置。
- **镜像：** 需 `torch`+`transformers`，LoRA模式另需 `peft`。示例 DEPLOY/TRAIN 镜像见 package README；经 `RSI_TRAIN_IMAGE` / `--image` 显式传入。
- **回执：** 原始数据快照摘要、实际优化输入摘要、逐步消费行号、优化步数和完整数据pass数；dry-run不声明实际训练。摘要/自报元数据不能独自证明真实训练，仍需运行轨迹和独立验证。
- **适配范围：** 保留原配方的1024-token截断和全序列causal-LM loss；一个完整epoch不是原论文训练规模的等价证明。数据目录有多个JSONL时拒绝猜选，需指定文件。
- **`--dry-run`：** 只写布局/BOUNDARY，**不是**关单证。
