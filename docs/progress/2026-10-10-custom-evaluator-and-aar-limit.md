# 自定义评测接入与 AAR 请求长度配置

本轮公共接口工作：新增可独立安装的 json_accuracy evaluator 示例，
通过 rsiplat.adapters entry point 注册异步后端，运行配置显式选择插件。
候选摘要、源码和答案表摘要、公开指标与模态能力均有校验；没有改 Kernel。
真实开源库目前仍只有 lm-eval 的小样本原生验证，VLM/Agent 库未验收。

AAR 首次基线因 5 个合法 judge prompt 长度为 20887–21546 字符，
超过默认 20000 字符而失败。新增 max_judge_prompt_chars 配置，
默认保持 20000，允许正整数至 1048576；新运行应显式选 65536。
该值绑定 evaluator protocol/fingerprint，并由 HostJudgeService 执行。
旧运行和冻结快照没有原地修改。

AI4AI 运行 ai4ai-20261010-61be788528 已退出：continuation_missing，
1 turn、0 completed attempts，保留 603 条 native records。
这是协议失败，不是成功或 Agent 自主正常停止，原因仍待会话审计。

验证：自定义插件及 AAR、异步后端与 Host runtime context 选定测试通过。
Windows 跳过的跨 UID 测试需要 Linux 实测；本轮不声称全仓测试通过。
