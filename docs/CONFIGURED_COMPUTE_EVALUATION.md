# 配置算力评测执行

状态：公共执行路径已实现，本地CPU端到端检查通过；未执行实际容器、GPU、
lm_eval模型或三库组合。这不是五项复现验收。

## 分工与入口

`evaluation_runtime`装配时，内置command、lm_eval_harness和inspect_ai评分器
可选择公共`ComputeEvaluationAdapter`。它通过Host注入的ComputeAdapter执行
申请、等待、传输、评分、取回输出和释放；不导入调度器SDK、不持有集群连接。
库插件继续负责自己的命令、依赖核验、结果解析与反馈投影。

Agent仍然提交候选和自主决定迭代；Host不因这个transport新增训练或研究循环。
固定评测只能申请HEVAL角色，网络、挂载和隔离由TaskSpec及算力后端落实。
不会把Host runtime_context传入worker。资源申请、释放和预算记账沿用当前Gateway。

用户插件可在可信Host factory中调用
`configured_scoring_adapter(MyAdapter.from_target, target, runtime_context)`复用执行层。
评分器应能在worker环境中由已安装的evaluation factory装配；需要Host依赖的
原生后端不自动转换为worker评分器。原生异步后端仍可自行使用RuntimeContext。

## 配置片段

下面是lm-eval target的evaluator_runtime片段，需要填写真实镜像、依赖版本和
平台源码摘要；占位符不是可用环境。不选execution时维持明确的本地解释器执行。

```json
{
  "fingerprint": "fixed-evaluator@sha256:<固定协议身份>",
  "python": "python3",
  "model": "hf",
  "model_args": {"device": "cuda"},
  "version": "0.4.9.2",
  "dependencies": {"transformers": "4.57.6"},
  "timeout_s": 7200,
  "execution": {
    "transport": "compute",
    "python": "python3",
    "runtime_source_sha256": "<平台源码的64位SHA256>",
    "ready_timeout_s": 7200,
    "lease": {
      "image": "registry.example/evaluator@sha256:<真实镜像摘要>",
      "timeout_s": 7800,
      "gpu": 1,
      "cpu": 8,
      "mem_gb": 128,
      "disk_gb": 40
    },
    "assets": {},
    "plugins": []
  }
}
```

`execution.python`是worker引导解释器，runtime.python是库命令解释器；均为
worker环境中的路径，不能填写Host虚拟环境路径。若省略runtime.python，库插件
会在worker装配时使用其解释器。lease超时不得短于评分器超时；ready_timeout_s
是配置的资源就绪总等待期限。内部每次最多观察30秒，观察超时或临时观察失败
继续等待同一租约；只有配置期限耗尽才停止等待并释放，不另建评分或资源。

`runtime_source_sha256`绑定本次传输的平台package源文件，包括数据文件，排除
bytecode缓存。配置前在实际使用的Host安装中读取：

```python
from multivac_rsi.evaluation_execution import runtime_source_identity
print(runtime_source_identity())
```

启动时及传输后核验源码身份。更新平台源码后应显式更新配置，不能静默沿用旧
摘要。平台只传源码，不安装训练/推理/评测库；镜像必须已提供Python>=3.10及
库和依赖。真实环境需选择兼容的版本组合，而非把示例依赖当作任何MiniCPM的认证。

## 固定资产与候选

候选自动传输并在评分前后核验摘要。其他输入由assets声明，source为Host路径，
sha256使用`payload_digest(kind="code", answers={}, path=Path(source))`计算。
每项source须为不含链接的文件或目录。

评分器配置中使用`{asset:名称}`绑定传输后的worker路径。例如：

```json
{
  "include_path": "{asset:tasks}",
  "include_path_sha256": "<任务目录摘要>",
  "execution": {
    "assets": {
      "tasks": {"source": "/host/fixed_tasks", "sha256": "<任务目录摘要>"}
    }
  }
}
```

这是对完整execution配置的补充。可使用`{asset:目录}/subfile`或
`{asset:任务文件}@入口名`；路径后缀不能越出资产。固定资产在Host与worker评分
前后都核验。资产源码、原始数据和具体评测协议的绑定分别由用户配置提供。

外部评分插件须预先安装在镜像中，plugins显式列出其
`multivac_rsi.adapters`入口名，如`evaluation/my-scorer`。不允许任意模块路径，
不会自动安装或加载未选择的entry points。插件代码/依赖的身份仍应由镜像digest
及固定协议绑定。worker插件没有Host runtime_context；它应完成所申请环境内
的评分，不自行调用集群管理接口。

## 回执、用量与限制

每次评分独立申请资源，输出存入Host评测目录的compute_output。Host重新核验
候选身份、协议和指标；worker失败、输入被修改或资源释放失败均不能发布分数。
compute_execution.json保留Host诊断，compute_usage.json与Monitor记录租约、
请求的image、源码摘要和实测用量。请求image不等于实际镜像内容已被独立认证。

线程桥记录评分器可选usage()返回的实测用量，并在恢复已完成回执时保留。
失败评分已取得的资源用量也保留；未知值为null，Gateway负责累计预算，
不会根据这份回执再次扣费。当前持久状态要求measured_usage字段，不做旧格式
兼容。线程桥仍只支持排队取消和已完成回执恢复，不支持Host重启后重接正在运行
的worker评分或中断已开始的评分。

LocalProcessBackend只验证传输与真实CPU进程执行，会忽略镜像标签且没有隔离。
严格任务必须依据后端能力拒绝不合格环境。当前本地测试中的CLI fixture仅模拟
原生参数/结果格式；真实库加载、镜像能力与五项协议还需单独验收。
