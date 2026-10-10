# DSH 原生持久会话恢复验证

2026-10-10。公共恢复工作继续；未恢复 AAR/AI4AI 的真实研究循环。

## 实现与契约

在 SDK 支持的 loader overlay 中禁用原 sdk-jsonrpc-server，加载平台的恢复专用 stdio 插件。插件只使用公开 persistence.stat、agents.resume、Agent.followup 和事件服务。它不调用 agents.create，不回放原工具操作，只接受绑定 session 的新文本输入。新 prompt 的模型、解码和 timeout 仍来自独立 driver 配置。

启动前校验 checkpoint 的路径归属、SHA256、session ID、最小历史序号，拒绝 symlink/损坏内容/已有恢复回执。运行时核验保存与恢复后的 canonical cwd 和历史序号，写入一次性 native_resume_receipt，证明执行了 agents.resume。运行中的会话、缺失会话、错误 cwd、错误 ID、短历史及图片输入明确拒绝；当前恢复 transport 仅支持文本 prompt。SDK profile/worker 镜像必须实际提供该原生服务，不能以 facade.resume 代替。

将 `.mjs` 插件同时加入 wheel package-data 和 worker runtime source archive；避免 Host 能读取模块、worker 却只收到 Python 文件。Node 协议与相邻 Python 选集75 passed，无 skip/failure；其中 Node 假服务测试不算原生 DSH 证明。

公共实现与 runtime staging 检查已同步五任务分支，各自 native restore/live session/runtime archive 选集26 passed，无 skip/failure。没有将重复分支测试累加为独立覆盖数量。

## 原生诊断

`dsh-native-restore-probe-20261010-0df3e3a706` 使用已有固定 Agent 镜像与 cd0e47c source snapshot。0 GPU，脚本 loopback driver，零外部模型请求，不属于研究验收。

1. 原 DSH SDK 进程执行第一轮真实 bash 工具并退出，保存原生 session.v3.jsonl.zstd。
2. 新 DSH SDK 进程加载其摘要绑定的原 checkpoint，经 agents.resume 恢复；回执 minimum_seq21、restored_seq22、created_new_session=false。
3. 第二轮 scripted driver 请求实际包含第一轮工具反馈和新 continuation，随后第二次 bash 工具完成。共4个脚本 driver HTTP请求，first_status/second_status 均ok。
4. stop 后保留2个轨迹文件、69条原生/SDK记录；archive SHA256 `c469b807116cd3bb04c5b95494bf17ecd9a488e396773135534635a8d45a0fcd`。报告记录 lease release。

通过按确切 job 名查询 scheduler，两个诊断 job（`dsh-restore-diag-20261010-202424-665dd8-64989297`、`dsh-restore-diag-20261010-202600-c12c39-61423478`）均为 Stopped，非仅依靠本地 release 标记。

首次 `dsh-native-restore-probe-20261010-dd06f5815b` 在成功完成第一轮后，探针缺失 Python zstandard 解压依赖，未进入恢复路径。改用平台已有 bounded libzstd 解码后成功；失败记录保留，不安装额外环境、不清理用户存储。

本诊断是**同一 worker 内两个 DSH runtime 进程之间**的原生会话恢复，未证明 worker 重接、跨机器搬迁或 AAR/AI4AI 完整运行恢复。已有 baseline/候选回执仍保存，尚未由 Agent 最终选择。

## 部署与下一步

真实诊断使用 `source/runtime/platform/platform-cd0e47c-archive1-installed` / 实现cd0e47c19eccba4ce27e8f5544041f73ad0b90fa，wheel SHA256 `8dc2680f6ffe527f9cc0441f7182fb8582a734235397947ae69e23ac87fdf094`。源码来自已提交 LF archive，未热改旧运行。

下一步在 lease 释放前留存受保护的原生 checkpoint，与统一 run-config 的恢复入口、原工作区恢复、独立 continuation 证据目录及累计预算串联。模型发起的研究决策和最终选择继续由 Agent 负责。不得把 normalized audit archive 自动当作可运行 checkpoint，亦不能隐式重置时间/次数/请求身份。
