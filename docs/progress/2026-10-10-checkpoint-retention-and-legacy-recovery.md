# 原生 checkpoint 留存与旧实验恢复材料

2026-10-10。总目标保持五任务统一平台、自主研究循环及完整验收；本项未恢复真实 Agent 研究轮次。

## 公共实现

`AgentEvidenceSpec.native_checkpoint` 独立选择 disabled/optional/required，默认disabled兼容旧配置。DSH runtime stop 后导出精确原生 text-session 文件；校验身份、完整连续序号、终态和依赖，并拒绝凭据或凭据样式内容。原始字节不脱敏改写，归档与 sanitized native trace 分开。

worker transport 在 release 前通过 Compute.get 拉取并重新校验，Host私有目录0700/文件0600保存，Monitor仅记身份摘要与序号。local transport 采用相同验证。required失败使报告失败，optional留失败记录；审计轨迹的策略独立生效。安装到新profile使用独占创建，不覆盖已有session，不重建研究文件或重置预算。

Windows相邻Host/worker/trace/checkpoint/config/AAR/budget选集106 passed、1 POSIX skipped；测试包含凭据拒绝、序号缺口、未结束轮次、身份不一致、附件依赖、不覆盖现有文件、checkpoint在释放前留存及optional策略独立。

实现99f2a3633e763701d6c3920dac9f497bd2655277已发布 `source/runtime/platform/platform-99f2a36-archive1-installed`，wheel SHA256 `6f7946b2037f27586c60d95f541d26baabd7f2cae53102acf57293216d89f984`。未来GPQA/Gödel/AIME DSH worker示例显式要求checkpoint；旧运行冻结配置未修改。

## 实际原生往返

`dsh-checkpoint-probe-20261010-9de30b831a`：已有固定镜像、0 GPU、脚本loopback driver、零真实模型调用。原SDK停止后导出checkpoint，安装到新profile，再经agents.resume载入完整历史；新请求含第一轮工具反馈，第二轮真实bash工具完成。Host在release前留存并校验归档。

- 原生session SHA256：`f4a1ffa53c89d5497c949a8697b95411f3daf662de3fc466337f77466171b71c`。
- checkpoint archive SHA256：`2d637f752a2b31370e3cfa337063a4255b65f3e69b78b27f69439a019781b458`。
- 恢复minimum_seq21、restored_seq22，created_new_session=false。
- 独立查询scheduler，job `dsh-restore-diag-20261010-204001-9b2b74-2133145` 已Stopped。

这证明原生checkpoint导出/安装/恢复与Host留存，不证明原worker重接、完整工作区搬迁或真实研究闭环。

## 旧运行恢复采集

Host读取旧session目录遇到权限错误；首次0GPU采集器未映射旧workspace，FileNotFound不能证明原状态丢失。该后端声明不支持任意policy mount，显式额外ro_mounts被启动前拒绝，未绕过能力检查。

随后采用后端公开ensure_platform_rsi_dir + HOST-only DEPLOY重挂载现有工作区，固定采集器只读原生文件，不修改原研究材料。每次采集使用独立runs目录、零模型调用、零评测。

- AI4AI `ai4ai-20261010-1ce2c09a27`：`legacy-checkpoint-remount-20261010-93e39e9907`成功采集并校验原生session，minimum_seq3930，SHA256 `e6137393f5619e4b1278726dd92eeb44a6b27a19b097581eb4415ffe1b7207cf`。保护在原运行 `operator_recovery/native_checkpoint/`；不是从审计JSONL重建。
- AAR `aar-20261010-e6eccae5e6`：两次已结束重挂载采集确认export失败，最新 `legacy-checkpoint-remount-20261010-7a4527cef6` 的有限错误分类是credentials。表示原生内容触发凭据/凭据样式检查，不证明检测值一定是有效API密钥。没有输出检测值，也没有保存未经校验的原始checkpoint。原脱敏轨迹、baseline和方法材料保留。

按确切job名查询：首次collector、AAR两次remount、AI4AI remount均Stopped；被能力拒绝的额外mount请求没有提交job。公共代码已同步五任务分支，各checkpoint/trace/native restore选集40 passed、1 POSIX skipped；不把重复分支测试累加成独立覆盖数。

## 剩余工作

统一run-config续跑入口仍需将原工作区、原生checkpoint、原任务authority/预算、task服务重绑定和独立episode证据串联。AI4AI已有真实原始checkpoint；AAR需先处理有明确出处与策略的状态迁移，不能静默改写原生字节或把脱敏审计日志当原生状态。两任务仍没有Agent最终选择，Formal/训练闭环尚未关单。Gödel第六题继续按用户要求搁置。
