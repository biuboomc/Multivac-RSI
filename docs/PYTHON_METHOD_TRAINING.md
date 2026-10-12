# 可修改代码的训练方法插件

python_method是TrainingAdapter插件，适用于研究对象包括训练代码与辅助数据的
任务。公共TrainingAction仍负责冻结输入、配方字段权限、作业身份、预算、候选、
Monitor及恢复；方法插件不判断benchmark或ML库名称。

## 配置与输入

启动training.adapter_config选择python_method，声明algorithm、entrypoint、
TRAIN lease、python、dependencies、env、output_subdir，以及required_output_files
和nonempty_output_globs。顶层training声明初始model、recipe、mutable_fields、
data_roots和allow_model_evolution。资源入口可以用service_only_roles限制。

Agent通过原data_path字段选择允许根目录内的整个方法bundle：它可以包含修改后
的run.py、辅助数据和本地模块。入口必须是声明的相对文件，不能跳出bundle。
插件向Agent公开input_contract，不把方法范围缩成某个训练库的参数集合。

方法入口的默认参数为`--model`、`--recipe`、`--output`。启动配置可声明`arguments`
argv列表，例如`["--base","{model}","--out","{output}"]`，无需为不同方法再写执行器。
完整token支持`{model}`、`{recipe}`、`{output}`、`{bundle}`路径绑定；必须包含model和
output，recipe可省略但仍作为冻结输入保留。未知/部分绑定、空argv和非字符串拒绝。
参数进入能力描述、冻结计划摘要和收集校验；Agent提交不允许替换启动参数。
这是argv，不经过shell；RSI_TRAINING_BUNDLE指向
冻结bundle。方法自行选择算法、读取其数据和配方，并将声明格式的模型写入输出。
运行镜像提供所需库；平台不会自动安装、下载、补充数据或改变研究方法。

修改代码的权限包含改变算法逻辑，因此recipe字段权限不是对代码语义的证明。
资源、环境、初始模型来源、bundle范围、输出合同及固定评测仍由平台约束；
实际隔离能力必须由所选Backend提供。

## 执行与产物

TrainingPlan.v3绑定input_paths、output_path、output_type及output_subdir。
input_paths把声明的制品输入放到逻辑/job内的原生位置；未指定的输入使用默认
inputs布局。output_type为directory或file，空文件拒绝。output_subdir为空时收集
output_path，非空时只收集其下声明的相对路径；公共服务不判断目录或文件名称。
路径必须规范，不能相互覆盖或覆盖执行器request/config。路径/类型进入摘要、
能力描述、库Adapter校验和原执行收集；Agent不能通过提交替换启动合同。
例如任务可选择final_model，另一插件可选择exports/model或导出归档文件。
未选取的日志或方法源码不会进入模型候选。v1/v2清单不转换或兼容。

输入内容和依赖版本在执行前后核验。入口、环境、依赖和产物要求由启动配置
绑定；正常执行和原执行收集共用校验。输出缺失或合同失败不向作业目录发布
候选，仍保留资源回执。方法源码和数据分别变化都会改变冻结bundle及计划摘要。

可信任务装配可通过TrainService.with_execution_policy选择独立的类型化执行策略，
with_plan_preparation在输入/请求制品传输后、执行前收到plan/lease/compute，供
控制侧安装必须的受保护运行时或准备物理环境；失败仍释放资源。此钩子不在原
执行collect时重跑，避免重新应用补丁或替换已运行的环境；运行接回需绑定原资源。
无需改写TaskSpec；with_execution_observer在命令返回后、候选收集和资源释放前
接收plan/lease/result，供控制侧保留私有诊断。observer失败仍释放资源。正常运行
和原执行收集都支持此钩子；它不是Agent可调用的Gate接口。
AAR在审核后使用同一插件/服务，--base/--out由启动参数合同声明；审核状态机
与固定评测语义仍在任务插件，tracked命令不代表整个审核状态机已支持重启恢复。

CPU测试使用真实Python进程及明确的协议权重文件，覆盖代码/数据修订、不同
输出目录、输入范围、输出失败释放、原执行接回，以及AIME配置入口的两轮
反馈和选定模型最终协议。它们不验证真实模型训练、指标提升或物理隔离。
