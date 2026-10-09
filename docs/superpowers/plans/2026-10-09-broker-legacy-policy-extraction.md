# 公共 Broker 的旧任务策略抽离

执行入口：完成当前AI4AI实跑/任务语义验收后、后续任务统一迁移时推进。本计划不改变正在运行的快照，也不把现有生产路径与旧路径混为一谈。

当前代码证据：`src/rsiplat/eval_broker.py` 直接导入GPQA投影，在task_view、weights收集/评分和last_result中检测GPQA profile；提交前的source scorer门禁按 `ai4ai_dpo` / `godel_host_eval` 名称判断。配置的external evaluator路径已先返回通用Target视图/反馈或进入异步backend，当前AI4AI真实回执的adapter为 `ai4ai_dpo_replay`，这些旧分支并非本轮方法选择。它们仍属于最终“Kernel无benchmark专用分支”验收的实际缺口。

1. 梳理每个分支的真实职责：公开视图/诊断投影、模型权重需要真实推理、源码需要Host scorer、候选路径传递、开发控制stub。对应隐私及真实性约束必须保留。
2. 由注册的任务/评测插件提供投影和候选协议；通用Broker只处理已协商的candidate kind、是否具备合法scorer/生命周期backend、冻结、句柄与数值反馈，不检测benchmark名称。
3. 明确区分生产权重/源码和答案/开发控制产物。新的未知任务名不能绕过源码执行门禁；weights不能因旁边有answers.json而获得推理结果。控制stub另以明确开发契约表达，不作为真实LLM训练或推理证据。
4. 当前TaskSetup+EvaluationBackend配置入口保持统一；旧直接profile调用通过明确兼容层/插件迁移，不能简单删除投影导致题干、选项、答案或私有诊断外泄。
5. 用GPQA投影和真实权重门禁、AI4AI源码门禁、通用未知任务、AIME final_model精确路径等现有语义回归覆盖迁移，并增加已协商插件可替换的行为证据。静态消除名字不是独立验收依据。
6. 公共代码在整合分支实现与测试，再同步任务分支；所有已经实跑的源码/回执保持原版本。迁移后的真实新运行才作为最终公共版本验证。

归属：平台共有的是候选/生命周期/投影契约和执行门禁；任务/评测插件承载视图、诊断与评分语义。不能把TaskSetup插件内的预算或方法选择重新搬回Host研究循环。
