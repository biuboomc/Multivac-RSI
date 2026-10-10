# 统一配置入口的原生续跑

2026-10-10。目标仍覆盖五任务真实自主闭环及平台全部验收；本次尚未启动真实研究Agent。

## 新接口

`rsiplat-run <原配置> --resume <恢复清单>`。恢复清单schema为`rsiplat.run_resume.v1`，mode必须显式为`native_checkpoint_new_worker`，checkpoint、workspace、runtime_source_root采用清单相对路径或绝对路径。该模式创建新runtime worker、恢复既有工作区与原生历史，不宣称重接旧进程。

预检比较原control/run_config、checkpoint/session/cwd、Host记录的workspace绑定、前Agent失败状态及仍在运行的原controller。task插件可通过restore_package校验版本。拒绝损坏/不匹配状态、已自主完成的Agent、无恢复能力的后端。每个精确checkpoint只有一次独占continuation claim，不自动重复请求。

```json
{
  "schema_version": "rsiplat.run_resume.v1",
  "mode": "native_checkpoint_new_worker",
  "checkpoint": "operator_recovery/native_checkpoint/native_checkpoint.tar.gz",
  "workspace": "rsi-<原工作区标识>",
  "runtime_source_root": "<包含src/rsiplat的不可变平台快照>"
}
```

主Host与任务定义通过原authority和累计账本resume；成功预检后新增独立control/resumes/<checkpoint摘要>目录，保留旧Agent report、trace和配置。Native续跑重复最后一次已经提交的原始text input，记录其seq和摘要；这是协议层重交付，不是新的Host研究指令。worker只重新stage保留的.rsi metadata，不复制初始研究源码到持久workspace。恢复输入不再次拼接初始opening brief。

Compute新增HOST-only prepare_workspace_restore，后端须声明retained_workspace_restore能力。Rjob适配器为下一个AGENT/WORKER lease一次性绑定既有目录；不chmod、复制或清理该目录，不提交任务前猜测恢复成功。AGENT不能调用Host恢复绑定，也不能选control等受保护目录。

恢复episode强制留存后继native checkpoint，并在Monitor声明agent_runtime_recreated/live_reattachment=false。stop/预算仍来自原authority。现有SDK文本/附件限制及检测凭据时拒绝原始checkpoint的策略保持不变。

## AI4AI绑定

新增restore_package/restore_agent/restore_worker：校验固定protocol与evaluator代码指纹、保留replay_source与stage，校验既有执行绑定，重接Broker完成记录并恢复Formal子Host账本。恢复不复制模型/数据/初始source，不主动评分或选择候选。新启动保存control/dpo_execution_binding.json。

旧AI4AI 94bacb2运行的evaluator代码指纹与后续可移植staging版本不同。不能据相同benchmark名或相同分数替换评测器；该历史运行必须解决原plugin snapshot兼容性后才能真实续跑。新hook不代表其旧pipeline已经恢复。

## 检查

配置续跑集成测试使用脚本transport与真实Host/Compute/Gate/Broker/命令evaluator：首段完成一次评测后模拟driver失败，续跑恢复23 tokens既有扣账、原绝对deadline及一条feedback，选择同一候选；scorer执行次数仍为1，原配置字节不变，重复claim不启动第三次Agent。该测试不证明真实LLM研究决策。

Windows恢复入口、workspace binding、配置、worker、AI4AI setup、checkpoint与预算选集104 passed，无skip/failure。另一次相邻Rjob/Gateway/worker/owned-loop选集102 passed、1 POSIX skipped。集合有重叠，非全仓通过声明。

实现59f008a85dab24cab0847a99d5f1afa11e889e28发布于 `source/runtime/platform/platform-59f008a-archive1-installed`，wheel SHA256 `802439436cb1633ce1af332cf182ee5b79e2503466f2ba041f447800d7f7aab1`。Linux同源选集 `native-continuation-contracts-20261010-feb4b37074` 全部通过（143个通过标记、无skip/failure）；无模型调用、无新lease，非全仓。配置续跑/workspace binding选集同步五分支各31 passed。非AI4AI分支保留原任务范围，不引入已删除的AI4AI setup；GPQA的通用启动与Compute resolver补齐至共享实现。

远端旧AI4AI实际只读预检 `operator_recovery/native_continuation_preflight_59f008a.json`：checkpoint/session/工作区/原配置及输入身份通过，minimum_seq3930、重交付input_seq3890，prompt摘要`8fd0c3eba22cd6138c44ab792813affe3b805279e0cb0649e0226754e7a27e9f`；task_version_ok=false，有限失败类别evaluator_version。没有Host构造、lease申请、模型请求或评测，也没有消耗其checkpoint续跑claim。

后续先核验远端实际版本差异，再接原固定evaluator snapshot或明示迁移；不得重置Formal预算或重评已有候选。AAR仍需处理凭据检测的原生状态迁移，Gödel第六题仍搁置。
