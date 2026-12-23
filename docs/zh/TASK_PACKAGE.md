# 任务配置包

供 Host 在不依赖隐式默认值的前提下绑定一次运行的单目录契约。

## 目录结构

```text
my_task/
  manifest.json          # required entry
  task_spec.json         # TaskSpec (roles stay Host-private)
  eval/profile.json      # EvalProfile(s) — Host-only gold/ACL
  opening_brief.md       # agent-visible brief
  targets.json           # TargetScope
  monitor_rules.json     # MonitorRuleSet override/extend
```

## 加载示例

```bash
python -c "from multivac_rsi.task_package import load_task_package; \
print(load_task_package('examples/task_packages/demo_control').agent.to_dict()['package_id'])"
```

## 红线约束

- Agent 暴露面：目标/预算摘要、允许的目标范围、任务简报（brief）、可读文件名、score_backend **名称**、TaskSpec 的 Agent 视图。
- Host 私有面：完整 EvalProfile、数据集路径、标准答案（gold）、密封划分（sealed splits）、后端实现、验证器产物、角色策略、密钥、Monitor 规则。
- 无隐式 GPQA / MiniCPM Host 默认值。Tier-2 内容不经过此路径。

详见：`docs/HEVAL_ISOLATION.md`。
