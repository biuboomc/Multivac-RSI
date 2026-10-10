# Inspect provider 依赖与失败分类跟进

首次真实模型运行 `inspect-tools-20261010-a0bb14bb70` 已终止失败，
句柄 `eval-7581ffa82cf34a24916667b7108a5197`。原始 backend_state 明确记录：
Inspect 0.3.278 的 OpenAI provider 要求 openai>=3.4.0，而 Host 回退到了
全局 openai 1.102.0；失败发生在 get_model 初始化，未完成模型调用。
原始 operator audit 中 model_calls_are_real 表示配置了真实 API 模式，
不能据该字段认定已发生真实调用，尤其不能用失败运行作为验收证据。

新的 operator helper 改为 provider_mode 和 model_call_success_verified：
成功必须关联原生日志中的模型身份、非零 token 用量和成功状态。
旧失败材料保持原样，避免改写历史。

依赖 v3 使用 inspect-ai[openai]==0.3.278，并保留全部 wheel 与 manifest。
构建句柄由上一阶段的 exec session 55740 持有；本阶段状态查询工具挂起，
尚未验证它的完成状态。不能把观察超时当作构建失败，不能重建同一目录。

仓库补充：provider dependency versions 进入 evaluator fingerprint，
执行前检查确切版本；CLI 输出 native_failure.json 类型化错误，
adapter 将缺少 provider SDK 等依赖问题归为 infrastructure，
不把 private provider traceback 作为 Agent 反馈。新增依赖漂移拒绝与
失败投影测试；因 shell 执行工具挂起，这些新改动尚未执行测试或提交。

下一阶段继续检查时，本地 Git、关闭 login 的 shell、显式 PowerShell、
PTY 执行路径仍均没有返回；读取 Codex app terminal 则明确报告本线程没有
附加 terminal session。这些查询不证明远端构建或任何实验已经停止。
原始依赖构建 exec session 55740 必须重新核对，不启动重复构建。

本阶段进一步补充启动前协议校验：必须声明库版本和目标模型，
dependency pins 必须是非空名称到版本字符串的映射；默认后端 factory
在创建异步 executor 前校验 trusted task/protocol。冻结配置通过 thaw_json
转换后计算摘要，不能因 MappingProxyType 等只读配置对象而改变协议。
这些变更及新增测试同样尚未验证。

执行通道恢复后的首个本地验证命令：

```powershell
uv run --with pytest --with inspect-ai==0.3.278 --with pip python -m pytest tests/test_inspect_ai_adapter.py tests/test_evaluation_runtime.py tests/test_evaluation_backend.py tests/test_eval_config.py tests/test_custom_evaluator_example.py tests/test_opening_brief.py -q -p no:cacheprovider
```

随后读取 git diff 并提交已验证改动；重新确认 provider v3 的 manifest
及构建终态，再部署修订版 snapshot。真实模型 smoke 仍须核对原生模型身份、
非零 token 用量、工具调用、候选与协议摘要，不能以 mock、启动或配置声明
替代。五任务正式验收、真实 VLM 接入、恢复/预算/隔离、递归 RSI 和外部用户
首次使用路径仍属于原工作目标，未被本次接口工作替代。

执行通道恢复后，选定验证命令已完成：35 passed，包括真实 Inspect 库的
mock 模型工具执行、子进程回执、依赖漂移和启动前校验。不是全仓验收。
v3 manifest 已读取：只有 inspect_ai 0.3.278，没有 openai；该版本没有
openai extra，所以 v3 的成功安装仍不是可用的 provider 环境。
v4 改为显式固定 inspect-ai==0.3.278 与 openai==3.4.0，并保留失败版本。

同次核对发现 AI4AI/AAR Agent 会话均因 NewAPI 余额不足而中断。
AI4AI 完成 att-000b1ea869 的 proxy fresh retrain 与 128 项评分，
IFEval strict accuracy 为 0.4296875；第二个候选的 lease 被 KILLED，
不能把它计作模型方法失败。尚无 Agent 最终选择或当前 Formal 成绩。
用户已明确回复余额已更新，后续继续使用原凭据和原生成上限。

真实 Inspect smoke `inspect-tools-20261010-0e392b22e6` 已完成：
原始 handle `eval-9558028753984e4ea20b7dbb6a305881`，1 个样本、
1 次 native tool message、match.accuracy=1.0、实际 221 tokens。
首次观察等待超时后，读取同一个完成 handle；没有重交或追加模型请求。
这不是研究 Agent 自主迭代或官方 benchmark 完成的证据。

AI4AI 第二候选故障已定位为退出清理顺序：TaskSetup 先关评测所需
lease，再由 Host 排空正在执行的评测。现改为先 Host.close，再
TaskSetup.close；失败驱动情况下仍完成已授权评测的回归测试通过。
新增通用 workspace-evaluation TaskSetup，保留用户配置的 adapter registry，
将评测绑定到 Compute 提供的 Agent workspace。相关选定测试共 43 项通过。
旧运行已终止；充值后新实验须使用独立目录，不冒充原会话续跑。
