# 配置训练库适配

状态：公共TrainingAdapter/TrainingPlan、注册装配及TrainService.run_plan已实现。
LlamaFactory首批SFT/DPO全参recipe可编译为同一计划。CPU协议检查使用显式
fixture命令/metadata，不代表实际LlamaFactory、MiniCPM或GPU已验收。

## 公共接口

`TrainingCapabilities`声明算法与生命周期能力；`TrainingAdapter`提供
`capabilities/prepare/train`。用户可通过AdapterRegistry的training类别注册自己的
factory，选择已安装entry point时仍需显式加载。公共服务不包含训练库命令或任务
名称。计划中冻结模型/数据/recipe等ArtifactRef、命令、环境、依赖、TRAIN资源、
元数据以及平台执行器摘要；计划sha256绑定完整执行请求。

`TrainService.run_plan`复用现有ComputeClient、Gateway、预算和ArtifactStore。
输入在申请前解析校验，worker在训练前后验证输入摘要，按配置解释器检查库版本，
运行一个命令并收集非空输出目录；返回TrainResult、候选来源和租约用量。框架
插件再验证自己的输出结构。观察超时/暂时观察失败等待同一资源至配置期限，
不自动申请替代资源。成功或失败均执行释放；释放失败不返回成功结果。

此接口当前是同步调用，尚未提供训练作业异步句柄、运行恢复或Agent CLI配置
装配。不宣称五项任务已迁移到新接口。fixed_recipe模式明确拒绝任意run_plan，
其现有固定命令入口保留；后续须根据任务允许的修改范围绑定插件入口，不能
靠调用新接口绕过已有模式约束。这不是旧Host循环或旧实验格式兼容。

## LlamaFactory配置与调用

下面是Host端Python装配示例；环境、版本及数据准备需填真实值，没有自动安装。

```python
from rsiplat.training_runtime import training_adapter_from_config

adapter = training_adapter_from_config({
    "adapter": "llamafactory",
    "version": "<实际安装的固定版本>",
    "lease": {
        "image": "registry.example/llamafactory@sha256:<真实镜像摘要>",
        "timeout_s": 7200, "gpu": 1, "cpu": 8, "mem_gb": 128, "disk_gb": 40
    },
    "python": "python3",
    "required_algorithms": ["sft", "dpo"]
})
plan = adapter.prepare(
    model=model_ref, data=dataset_ref,
    recipe={"stage": "sft", "finetuning_type": "full", "dataset": "train",
            "learning_rate": 1e-5, "max_steps": 10},
    artifacts=host.artifacts,
)
result = adapter.train(plan, service=host.agent_context().train,
                       artifacts=host.artifacts)
```

model_ref与dataset_ref是已授权、冻结的目录ArtifactRef；Agent不接收Host路径。
模型目录包含初始模型，数据目录按LlamaFactory格式提供dataset_info.json和
对应数据文件。recipe的dataset必须在冻结数据注册表中存在。具体SFT/DPO列
结构和MiniCPM兼容性仍需由选定库/模型版本实测，不由这份示例认证。

默认库命令是配置解释器的`-m llamafactory.cli train <recipe.json>`，与已检查的
官方CLI/JSON参数入口一致。库命令、版本和数据格式属于插件；镜像提供库依赖，
平台不把LlamaFactory安装进Kernel。依赖probe使用配置解释器与训练环境，训练
前后核验版本。角色固定为TRAIN，env经过Gateway校验，不能绕过策略注入变量。

model_name_or_path、dataset_dir、output_dir、do_train、overwrite_output_dir由
插件绑定，prepare拒绝用户recipe覆盖，train再次检查，不能手工改计划绕过。
其他科学参数仍传给库校验，后续Agent入口需按启动配置进一步限制可修改字段。
现在公共TrainingRecipePolicy可冻结base_recipe和mutable_fields。Host使用
prepare_training_request编译Agent提交的JSON pointer改动，不接收任意整份recipe
替换。字段权限按路径段比较，允许配置一个子树或某个叶字段；父字段替换不能
绕过叶字段权限，混合父/子替换请求会拒绝。缺省mutable_fields为空，即不可改。
计划记录policy摘要、改动及原始模型/数据摘要。示例：

```python
from rsiplat.training import TrainingRecipePolicy, prepare_training_request

policy = TrainingRecipePolicy(
    {"stage": "sft", "dataset": "train", "finetuning_type": "full", "learning_rate": 1e-5},
    ("/learning_rate",),
)
plan = prepare_training_request(
    adapter, policy=policy, changes={"/learning_rate": 2e-5},
    model=model_ref, data=dataset_ref, artifacts=host.artifacts,
)
```

字段名来自用户配置，不是Kernel的训练参数白名单。上述接口仍是Host端装配，
完整Agent入口、模型/数据的可修改范围和发布权限尚未落实，不据此宣称端到端
授权已经完成。同步training注册装配拒绝声明异步或运行恢复的插件，避免把尚未
实现的生命周期能力传给调用方。

当前只声明sft/dpo与finetuning_type=full；LoRA导出未实现，不能把adapter权重
当作完整模型。输出至少须有config.json和非空model*.safetensors或
pytorch_model*.bin；这只是结构检查，不替代推理加载验证。

## 与其余模块的关系

训练执行通过Agent身份的ComputeClient发起，因此沿用资源/预算/角色边界；
服务不调用rjob、不产生下一轮研究决策。候选记录模型来源、训练计划摘要、算法
和父候选，可交给后续推理/评测。Driver始终独立于训练目标。

接下来仍需：统一启动配置和Agent自主操作绑定、任务授权的recipe修改范围、
训练异步状态/恢复、Monitor完整训练回执、vLLM加载验证，以及三库真实组合和
五项固定评测协议验证。本地fixture结果不能替代这些验收。
