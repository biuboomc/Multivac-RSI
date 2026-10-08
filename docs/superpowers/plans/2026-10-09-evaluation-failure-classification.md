# 评测失败分类与安全状态反馈

依据：AI4AI v3 的可信解释器启动失败在 Agent 侧只显示通用报错。Agent 无法从接口判断失败属于执行基础设施还是候选研究内容。目标计划 P1-A 要求后端统一生命周期及错误分类。

实施：共有 EvaluationStatus 增加可选的类型化 failure；kind 限制为 infrastructure/candidate/evaluator/provider/unknown，retryable 仅允许 bool。适配器用共有异常声明类别，桥接器持久化分类，未声明的异常保守标为 unknown。Broker 只投影白名单字段，不传递原始错误、路径、题目或 provider 文本；回执校验失败归 evaluator。所有旧后端缺少该字段时保持兼容。分类是信息，不会发起重试、改变 driver 或写下一轮研究方案。

验证：异步句柄上的各类失败、私有错误文本不泄漏、未分类异常、无效分类字段、损坏回执的分类及原句柄的超时行为。后续由 AI4AI 任务适配器显式标记 Compute BackendError 的基础设施来源；不能按任意 ValueError 猜测候选失败。

当前 v4 使用其固定快照；本改动不热安装。接口/fixture 检查不代替真实研究或所有第三方后端的分类支持验收。

状态：共有协议、持久化、Broker 白名单投影及旧后端兼容已实现；Windows/Linux 各 35 项相关检查通过。AI4AI 分支 `6d43faa` 已增加 Compute 异常的 infrastructure/false 映射，两端各 67 项相关检查通过；当前 v4 未安装该后续改动，新协议真实失败验证及其他任务适配器的映射仍需补充。
