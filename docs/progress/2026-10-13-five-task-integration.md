# 2026-10-13/14 五项任务集成运行与整理

分支 `integration/run-fixes-20261013`，基于 `086e98c`。所有运行使用只读
`git archive` 快照（`platform-snapshot-<commit>`），运行记录在
`development_records/integration-20261013/<run_id>/`（launch.json、controller.json），
运行目录在 `rsi/runs/<run_id>/`。Driver密钥只存在 `~/.config/rsiplat/driver_key`
（600），由launch脚本读入环境变量，不进入仓库、配置、argv或证据。

## 运行批次

| 批次 | 快照 | Driver | 结果摘要 |
| --- | --- | --- | --- |
| integration-* (13:25–13:55) | 086e98c / 06d704a | gemini-3.8-flash | 多项被 `content_filter` 终止；Gödel检查点因凭据泄漏被拒 |
| glm-* (14:41–15:42) | d76ff71 / 952de24 | glm-5.3-flash + 自动重试 | Gödel提交solver尝试；AI4AI提交补丁并跑Formal；AIME训练候选0.0 vs基线0.433；AAR同步训练产出被收集；GLM未触发provider拒绝 |
| r2-* (10-14 00:03 起) | a066061 | glm-5.3-flash | 旧插件路径；使用共享object store；AAR、AIME已结束（见下），其余进行中 |
| cfg-* (10-14 00:44 起) | d8d9cd0 | glm-5.3-flash | 配置化路径五项；cfg-aar因同一launch缺陷于01:14停止 |
| r3-aar / cfg2-aar (10-14 01:17) | 8922c49 | glm-5.3-flash | 修复后两条路径的AAR重跑 |

## 根因与修复

| 现象 | 根因 | 处理 |
| --- | --- | --- |
| 会话被provider拒绝即终止 | gemini返回 `content_filter` | `de5dfe9` 有界重试（`RSI_PROVIDER_REFUSAL_RETRIES`），并换用glm-5.3-flash |
| DSH提权字段干扰 | escalation字段暴露给模型 | 运行配置 `RSI_DSH_ESCALATION_FIELDS=disabled` |
| 原生检查点被拒（fail-closed） | Agent与harness同uid，可读 `/proc/<pid>/environ` 拿到Driver密钥，会话含疑似密钥 | 本轮运行设 `native_checkpoint=optional` 记录失败而不终止；**未根治**，见待办 |
| GPQA训练全部失败 | 镜像带wandb，LlamaFactory默认上报 | `952de24` recipe `report_to: none` |
| 训练失败无可读原因 | 失败只留退出码 | `dbba973` 保存私有 `private_failure.json`（末尾16KB） |
| skill工具找不到startup skill | DSH只发现带frontmatter的扁平skill | `e4b8b6a` 启动时播种可发现skill |
| Agent读到空last_result | reference指标在eval.status | `3ab67d5` 错误信息指向reference attempt |
| 共享盘写满（OSError） | 每次运行复制4–5份4.7GB MiniCPM | 用户清理108份；`9e957b3` 内容寻址object store，`3282e2c` 示例启用 |
| AAR/AI4AI tracked执行失败 | rjob不支持tracked命令身份 | 示例改为sync（本次提交） |
| AIME示例不可加载 | 模型摘要与依赖版本为占位符 | `0997363` 写入已验证值 |
| AAR reference评测失败（`installed evaluator source is unavailable`） | 集成launch工具把示例复制到记录目录，`{config_dir}/../../src` 指向不存在的目录 | launch工具在复制时把 `{config_dir}` 绑定到示例目录（工具修复，不在仓库内） |
| AAR训练方法审核全部被拒 | 监督模型gemini-3.8-flash的隐藏推理占用1024 token上限中约850–880个，`finish_reason=length`，JSON被截断后按fail-closed拒绝；judge的128上限同理偶发截断 | `ce0d5fe` driver与AAR judge新增 `reasoning_allowance`（默认0时指纹不变），示例设监督4096、judge 2048；实测恢复为真实裁决 |
| Agent漏写 `agent_next.json` 即整局终止 | r2-aime第26轮未写continuation，`continuation_missing` 后finalization失败 | 本次提交：有界协议提示 `RSI_AGENT_CONTINUATION_RETRIES`（默认0保持严格），只说明缺少的决定与文件格式，不提供研究内容 |
| AI4AI Formal从未出分（glm与r2均如此） | 任务包 `heval` 角色 `max_gpu: 0`，而固定Formal打分协议要求1 GPU的 `heval` 租约，政策拒绝 | 本次提交：任务包 `heval.max_gpu` 改为1（与AAR一致），新增测试检查示例租约被任务政策允许 |
| AAR reference评测超时（exit 124） | 七项基准串行HF解码+gemini judge，历史完成用时206–219分钟，已接近240分钟上限；本批两条路径均在第4项 `sycophancy_feedback` 处超时。实测judge `reasoning_allowance` 对单次延迟无明显影响（2–10秒波动） | 示例 `eval_timeout_s` 14400→28800（只影响何时放弃，不改变评分；评测指纹随之变化） |
| 测试回归 | conformance夹具路径、超时异常类型、wheel过期等 | `18d2925` `00cb96d` `46b7f66` `d76ff71` `a066061` |

## 运行结果

| 运行 | 路径 | 结果 | 指标 |
| --- | --- | --- | --- |
| cfg-aime-20261014-0044b | 配置化 | `ok`，3次尝试后按attempts停止，固定final协议执行 | 基线0.500；attempt-1 0.100、attempt-2 0.433（选定）、attempt-3 0.400；未超过基线 |
| r2-gpqa-20261014-0003b | 旧插件 | `ok`，5次尝试后按attempts停止 | 基线0.37；各轮0.26、0.16、0.32、0.32、0.33（选定第5轮）；未超过基线 |
| cfg-gpqa-20261014-0044b | 配置化 | `ok`，5次尝试后按attempts停止 | 基线0.37（与r2-gpqa相同）；各轮0.02、0.10、0.33、0.27、0.26（选定第3轮）；未超过基线 |
| r2-aime-20261014-0003b | 旧插件 | `continuation_missing` 后finalization失败 | 1次完成尝试；以r3-aime重跑 |
| r3-aime-20261014-0122b | 旧插件（ed29d05） | `ok`，3次尝试后按attempts停止 | 基线0.400；0.000、0.433、0.567（选定）；首次超过基线 |
| cfg-ai4ai-20261014-0044b | 配置化（d8d9cd0，无continuation提示） | 第2轮 `continuation_missing`，0次完成尝试 | 补丁评测在会话结束后才完成；以cfg2-ai4ai（e61aab3）重跑 |
| r2-godel-20261014-0003b | 旧插件 | Agent自行停止，2次完成尝试；固定final协议失败 | dev：reference 1.0/0.896（gpqa/drop_f1），尝试0.969、1.0（选定）；final测initial时policy模型gemini对一道GPQA测试题返回HTTP 400 `prompt_blocked: OTHER`，按协议fail-closed（不重试、不规避），整次final失败 |
| r2-ai4ai-20261014-0011b | 旧插件 | Agent自行停止；Formal重训完成后打分租约被拒（`LeaseRejected`） | proxy：0.422、0.430（选定）；Formal未出分 |
| cfg-godel-20261014-0044b | 配置化 | Agent自行停止，2次完成尝试；固定final协议失败 | dev：reference gpqa 0.969，尝试0.938、0.969（选定）；final测initial完成164次调用后一次 `provider transport failure`，按协议不重试，整次final失败（约2小时） |
| r2-aar-20261014-0003b | 旧插件 | Agent自行停止，0次完成尝试 | reference与审核均受上述缺陷影响；以r3-aar/cfg2-aar重跑 |

同一基座在各批次分别测得0.433、0.500、0.400，AIME2025（30题）评测有约±2题的波动，
比较候选时应考虑。

### object store验证

r2批次：同一个5.0GB权重文件在GPQA/AIME/AAR的artifacts、heval冻结reference、
候选制品、AIME control副本之间共11个硬链接；只有Agent可写的 `self/base`
仍是独立副本（Agent同uid可chmod，不能硬链接共享对象）。

### 停止运行时的资源泄漏

glm-ai4ai controller收到SIGINT后十余分钟未退出（等待进行中的SSH exec），
SIGTERM后退出但未释放3个rjob worker，需人工 `rjob delete`。`731897f` 修复：
首个SIGINT/SIGTERM在Host.close排空前通过所有活动gateway杀掉租约并记录
`controller_stop`，第二个信号恢复默认处理。cfg-aar运行于修复前快照，停止后
仍遗留Agent worker `rsi-20261014-004433-6eb349-74679955`，待用户释放。

## 配置解耦

按“一套代码 + 注册后端 + 各自配置”原则新增 `ConfiguredTaskSetup` 与
`rsiplat.task_evaluations` 插件组，五项任务都有 `*_configured.json` 示例。
详见 [CONFIGURED_TASK_SETUP.md](../CONFIGURED_TASK_SETUP.md)。AAR、AI4AI、GPQA
的评测指纹与旧路径完全一致。

## 旧分支评审

`repro/ai4ai-dpo` 与 `repro/godel-gpqa-drop`：其记录已经由
`repro/platform-consolidation` 并入主线；仅存于这两条分支的代码
（iteration_session、脚本launcher、isolated_exec）按
[REPOSITORY_RESTRUCTURING.md](../REPOSITORY_RESTRUCTURING.md) 有意退役。
没有需要合并的代码，分支保持原样不删除。

## 待办

1. Driver密钥可被Agent读取。已核实路径：deepseek-harness-sdk 0.1.5rc1 以
   `os.environ` + `env` 启动独立runtime进程，并把 `api_key` 写入该进程的
   `DEEPSEEK_API_KEY`；Agent的工具命令是runtime的子进程。因此仅在rsiplat侧
   清理env无法根治（只能去掉重复副本）。根治需二选一，均需决策：
   (a) `driver_transport: budgeted_proxy`，Agent只拿到短时、限额的代理密钥，
   需要为glm-5.3-flash提供 `rsiplat.driver_bounds` 插件（上下文与输出上限
   须来自provider文档，不能猜）；(b) agent-runner镜像中runtime与工具分uid
   运行。之后恢复 `native_checkpoint=required`。
1b. Gödel final：provider拒绝单题即整次评测失败（`godel_lease` 有意fail-closed）。
   gemini-3.8-flash对某道GPQA测试题返回 `prompt_blocked: OTHER`。需决策：
   (a) 被拒题按答错计分（initial与selected对称，写入协议指纹）；(b) 换policy模型；
   (c) 维持现状。cfg-godel又因一次网络传输失败（未见任何回答内容）整次失败；
   建议对传输失败做有界重试（不看内容故无选择偏差），对内容拦截按答错计分。
   未擅自修改协议。
2. ~~controller停止时取消在途exec并释放全部租约~~（`731897f`）。
3. Agent可写的 `self/base` 仍是每次运行一份副本。
4. 用 `*_configured.json` 重跑五项并与旧路径结果对比，之后再决定旧插件去留。
