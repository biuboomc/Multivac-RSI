# P0 权威配置冻结与控制面文件边界实施计划

**目标：**启动时冻结实际生效的任务权限、预算、评测目标和停止规则；恢复不能改变权威配置，Agent 文件传输不能访问控制面。

**依据：**`2026-10-08-platform-work-goals-and-plan.md` 的 P0-A。此项是总体目标的第一部分，不代表运行时隔离、TargetScope 或五任务复现已完成。

> 最新执行状态：本轮基础修补已实现并有组件验证，详见 `docs/PLATFORM_PROGRESS_2026-10-08.md`。用户已要求后续优先完成评测配置与 Agent 自主闭环，再做复现验证；本计划不再作为下一阶段的优先执行入口。下列原始检查项保留供之后逐项验收。

**约束：**无 benchmark/模型/集群特例；控制面记录不含凭据值；不把 Agent 可写投影当权威来源；不静默为旧运行伪造启动快照。沿用整合分支，保留已有文档变更。

## 1. 深度冻结 RunIntent

文件：`src/rsiplat/run_intent.py`、`src/rsiplat/config_snapshot.py`、`tests/test_run_intent.py`。

- [ ] 测试输入字典、对象内部嵌套结构和导出字典三种修改不能改变实际配置。
- [ ] 运行并确认失败源于当前浅冻结。
- [ ] 实现 JSON 配置的深冻结与独立导出；拒绝非 JSON 值、非有限数值和不合法键。
- [ ] 验证原任务包的投影、JSON 序列化仍正常。

接口：`freeze_json(value)` 返回不可变结构；`thaw_json(value)` 返回独立 JSON 值。`RunIntent.to_dict()/agent_projection()` 仍返回普通字典。

## 2. 持久权威快照与恢复校验

文件：`src/rsiplat/run_authority.py`、`src/rsiplat/host.py`、`tests/test_run_authority.py`。

- [ ] 测试相同配置恢复成功；修改预算/权限/评测规则失败，且原文件未被覆盖。
- [ ] 测试损坏、缺失或摘要不匹配的快照恢复失败；拒绝复用非空运行目录开始新运行。
- [ ] Host 创建前对任务作独立快照，在 `control/authority.json` 保存协议、完整配置和摘要。
- [ ] 恢复比较持久配置与请求配置；在写 task_spec、账本或工作区前拒绝冲突。
- [ ] 测试 Agent 可见投影不含私有配置，输入/导出修改不影响快照。

接口：`RunAuthority.from_configuration(task, run_intent=None)`；`RunAuthority.to_dict()`；`bind_run_authority(run_dir, authority, resume=False)`。Host 接受独立 `run_intent` 参数，完整控制配置不放入 Agent workspace。

## 3. 收窄控制面文件传输

文件：`src/rsiplat/host.py`、`src/rsiplat/compute/gateway.py`、`tests/test_run_authority.py`。

- [ ] 用实际 LocalProcessBackend 测试合法 workspace 文件可复制，`task_spec.json`、`control/authority.json` 和账本不能经 Agent put/get-out 访问。
- [ ] 测试目录整体传输也不能携带受保护子目录；拓宽 sandbox root 不能覆盖控制面拒绝范围。
- [ ] 将 Host 默认 Agent 路径范围从整个 run_dir 收窄；控制面私有路径执行显式拒绝。
- [ ] Host 固定协议执行保留访问权限。

边界：这些测试证明网关文件传输授权；LocalProcessBackend 无隔离，不能据此宣称任意 shell 已被隔离。

## 4. 验证与记录

- [ ] 运行 run-intent、authority、task-package、gateway、budget-resume 相关测试。
- [ ] 检查改动、执行摘要及总体计划状态，记录仍待处理的运行时隔离、操作范围与评测接入。

验证命令：使用可用 Python runtime，设置 `PYTHONPATH` 指向 `src` 和现有 pytest 依赖，执行 `python -m pytest -p no:cacheprovider tests/test_run_intent.py tests/test_run_authority.py tests/test_gateway_policy.py tests/test_task_package.py tests/test_budget_resume.py`。
