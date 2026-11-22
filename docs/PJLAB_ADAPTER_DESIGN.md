# PJLab 兼容层适配设计

本文把本地 `pjlab-rjob` 和 `pjlab-sandbox-ops` 工作流映射到
`multivac_rsi.compute.backend.ComputeBackend`。目标是让 RSI 核心只看到统一的
工作容器和执行结果；rjob、Brainbox/OpenSandbox 的命令、生命周期和文件传输
细节全部留在适配器内。

## 适配器边界

```text
RSI Core / WorkContainer
          │ ComputeBackend
          ▼
PJLab Adapter
  ├─ rjob/rlaunch adapter
  └─ Brainbox/OpenSandbox adapter
          │
          ▼
真实 job / replica / sandbox instance
```

适配器应运行在能访问对应控制面的 Linux 控制机上。rjob 适配器通常运行在
`control-host` / `control-host`，通过 `rjob submit/get/logs/events/exec/stop` 操作 H 集群
（`rjob delete` 不是默认 release）；不应让
Windows agent 进程直接拼接 rjob 命令。多行远程脚本使用 base64 或文件上传，
避免 PowerShell、CRLF 和嵌套 shell 引号问题。

**隔离优先于方便挂载。** 不能把 agent 的真实 workspace、宿主机目录或共享
GPFS 根目录直接用 `--mount` 暴露给 rjob。兼容层必须建立每租约的隔离 staging
区或对象存储边界，只把 agent 明确选择的输入复制进去；输出也必须经过受控
导出和哈希校验。若集群只能提供无法隔离的挂载能力，该能力应声明为不支持，
而不是为了运行方便降低隔离级别。

## rjob/rlaunch 映射

### 能力声明

`capabilities()` 必须来自实际集群配置，而不是从请求猜测。建议初始声明：

```text
name                 = rjob-rlaunch
max_gpu_per_lease    = 集群确认的上限
gpu_types            = 集群实际可申请的型号集合
network_modes        = WHITELIST / OPEN（没有 true none 时不要声明 NONE）
read_only_mounts     = true（若 --mount 可只读绑定）
read_write_mounts    = true（GPFS staging 可写时）
sessions             = true（只有 --enable-sshd 且 SSH 通道经过适配器时）
exclusive            = 仅在调度器能保证独占时为 true
measures_gpu_time    = 只有有可靠 metrics/账单时为 true
measures_gpu_idle    = 只有持续采样 nvidia-smi/DCGM 时为 true
may_queue            = true
may_preempt          = true
supports_pools       = true（gpu pool 能映射到 cluster/quotatype 时）
```

无法证明的能力返回 `false` 或 `None`，让网关拒绝不满足的租约，不要静默降级。

### `ComputeBackend` 方法映射

| 方法 | rjob 实现 | 注意事项 |
|---|---|---|
| `provision` | 生成唯一 job name，执行 `rjob submit`，把 image/gpu/cpu/memory/timeout/env 映射到参数 | 不挂载真实 workspace 或共享 GPFS；只允许适配器创建的每租约隔离 staging，且按策略决定只读/读写 |
| `status` | `rjob get <name>` 解析 Pending/Running/Succeeded/Failed | `get` 是状态真源；`logs` 尚未有流时不能把异常当作失败 |
| `exec` | `rjob exec <replica> -- argv`，或适配器内部持有密钥的 direct-pod SSH | 每次命令单独执行和计账；超时要终止远端命令并返回 `timed_out` |
| `copy_in` | 通过隔离 staging 或受控上传通道，把 agent 选择的输入复制到租约 `/job` | 二进制不能依赖文本管道；目标路径必须由适配器检查不逃逸 `/job`；禁止把 host workspace 当作 live mount |
| `copy_out` | 从租约 `/job` 导出到隔离回收区，再交给 host artifact store | 导出前做路径和 hash 校验；找不到源路径抛 `FileNotFoundError`；基础设施错误才抛 `BackendError` |
| `logs` | `rjob logs <name> --tail/--since` 或日志文件流 | 作业启动初期日志为空是正常情况；先查状态再决定是否失败 |
| `usage` | pod metrics API；GPU 空闲可用 nvidia-smi/DCGM 采样 | 没有可靠测量时返回 `None`，不要把未知写成 0 |
| `destroy` | 默认 `rjob stop <name>`（停负载、**留作业记录**）；仅当适配器 `delete_job_on_destroy=True`（默认关）才 `rjob delete <name>`；`keep_job_on_destroy=True` 则不调用 rjob | RSI 主题只看到 `lease`/`release`。换后端只换适配器配置，循环语义不变。`keep_job_on_destroy=False` **不再**表示 delete。GPU 限额与零挂载是兼容层（ResourceLimits / Capabilities / role policy）上的设置，不进 Kernel |
| `open_channel` | `--enable-sshd` 后使用 direct-pod SSH，密钥只留在适配器 | `Session` 层继续执行命令黑名单、逐命令账本和空闲 GPU 回收；裸 SSH key 不得返回 agent |

### 生命周期和错误分类

```text
REQUESTED → QUEUED → PROVISIONING → READY → RUNNING
                                      │
                                      ├─ scheduler preemption → FAILED(infra)
                                      ├─ wall timeout          → TIMEOUT(charged)
                                      └─ explicit release      → RELEASED
```

`rjob get` 失败、调度器故障、抢占、密钥或控制面不可用属于
`BackendError/INFRA_FAILURE`，不应扣 agent 的 GPU 预算。用户代码失败、路径缺失
和命令退出码则保留为 `ExecResult` 或 `FileNotFoundError`。

## Brainbox/OpenSandbox 映射

沙盒工作流分为两个资源对象：不可变 Environment 和可运行 Sandbox instance。
适配器内部必须保存两者的 ID；创建请求丢失时，要用唯一 name 列表查询进行
reconcile，不能直接重复创建。

### 能力声明

初始建议保守声明：

```text
network_modes     = OPEN / WHITELIST（由 provider/project 配置确认）
read_only_mounts  = false（除非 provider 明确支持）
read_write_mounts = false（文件 API 不等于 host mount）
sessions          = false 或“每次 exec 一次命令”的伪会话
exclusive         = false（不能保证 GPU/主机独占时）
measures_gpu_time = false（没有 provider 账单字段时）
gpu_idle          = false
may_queue         = true
may_preempt       = true
```

### 方法映射

| 方法 | Sandbox 实现 | 注意事项 |
|---|---|---|
| `provision` | `sandboxctl sandbox create --image ... --name ... --cpu ... --memory ... --lifecycle-minutes ...` | Environment 的 image、entrypoint、resources、ports 和 volumes 是不可变配置；使用稳定 hash/name 复用精确匹配的 Environment |
| `status` | `sandboxctl sandbox status --id ...` | 区分创建、排队、Running、命令失败和应用失败；API 返回成功不等于 workload 成功 |
| `exec` | `sandboxctl sandbox exec --id ... --command ... --command-timeout ...` | 默认 entrypoint 是有限的 `sleep <N>`（N 由 lifecycle 决定，可由 `placeholder_max_s` 压低）；命令超时需映射到 `ExecResult.timed_out` |
| `copy_in` | `sandbox upload`（文本可用 `write`） | 二进制走 upload；目录先本地归档再上传 |
| `copy_out` | `sandbox download` | 下载到临时文件并原子替换，再交给 artifact store 做哈希校验 |
| `logs` | provider 日志接口或在 sandbox 内由 agent 自建日志文件后 download | 不应假设 rjob 的 logs 语义；没有流式日志时返回空迭代器并依赖 status/exec 结果 |
| `usage` | provider billing/usage API | 常见只有 wall time；`gpu_s`、`gpu_idle_s` 返回 `None` |
| `destroy` | 默认 `sandbox stop`，保留记录；永久删除必须显式调用 delete | stop 是默认清理动作，不要把 delete 当普通 release |
| `open_channel` | 通常不提供持久 shell；每次 `run()` 单独调用 `sandbox exec` | 只有 provider 明确支持持久通道时才声明 `sessions=true` |

### 沙盒生命周期

```text
Environment ensure/create
        ↓
Sandbox create (202)
        ↓
wait Running
        ↓
exec / upload / download
        ↓
renew（必要时，token 会轮换）
        ↓
stop（默认）
```

renew 会返回新的 SAT/access token。适配器必须丢弃旧 token 并重连命令、文件
客户端；任何 token 都不能写入日志、manifest 或 `ArtifactRef` 元数据。

## 工作容器的选择

建议把两类后端用于不同物理块：

```text
rjob/rlaunch：
  长时间 GPU 训练、需要集群调度的执行块；GPFS 只作为隔离 staging，
  不作为真实 workspace 的直接挂载

Brainbox/OpenSandbox：
  初始化工作容器、CPU 工具链、短任务、轻量测试、可复用环境

本地后端：
  单元测试和离线开发；明确标记 dev-open，不承诺隔离
```

一个三块 RSI 循环可以被编译成：

```text
初始化       → 隔离 Sandbox instance
执行训练     → 隔离 rjob job/replica
测试/观察    → Sandbox 或独立 rjob infer job
诊断/改进    → agent 工作容器 + 代码/模型候选

数据边界：
  real workspace → controlled export → per-lease staging → isolated unit
  isolated unit  → hash-checked export → artifact/result boundary
```

兼容层不应把这四个物理选择暴露给 RSI 核心；核心只要求获得一个工作容器和
可执行的工具入口。

## Agent 自造镜像与 Docker 能力

这不是把宿主机 Docker socket 交给 agent，而是兼容层提供三个可独立声明的
能力：

```text
image.build       agent 提供 Dockerfile/context，构建隔离镜像
container.run     agent 在隔离 runtime 中运行自己构建的子容器
image.push        通过 host/adapter 持有凭据推送到受控 registry
```

`image.build` 不等于 `container.run`。可以只提供 rootless BuildKit/Buildah/Kaniko
构建而不提供嵌套 Docker，也可以只提供运行已存在镜像的 Sandbox。三者都必须
单独出现在能力目录中。

安全边界：

- 禁止挂载宿主机 `/var/run/docker.sock`、真实 workspace、共享 GPFS 根目录或
  registry password。
- build context 只来自 agent 工作容器的隔离目录或受控上传流；构建结果以
  image digest 返回。
- registry 凭据只留在 host 或 registry sidecar，agent 只拿镜像引用。
- 子容器的网络、挂载、特权和资源仍由兼容层策略决定；Dockerfile 不能提升权限。
- 构建和运行使用每租约临时存储，租约结束后清理 layer cache 和容器。

rjob 侧优先使用预装 BuildKit/Buildah 的 builder 镜像。只有确实需要
Docker-in-Docker 或 KVM 时，才在专用隔离池使用 `--privileged true` 和
`--enable-sshd`；不挂载真实环境，内部 daemon 使用独立存储，网络默认关闭。

Sandbox 侧默认不保证嵌套 Docker。若 provider 没有 image builder，应声明
`image.build=false`，通过独立 builder 构建后再用 image digest 创建 Sandbox。

```text
Agent 工作容器：写 Dockerfile 和 build context
        ↓ 受控上传
隔离 builder：构建并返回 digest
        ↓ 受控 registry push（可选）
rjob/Sandbox runtime：运行镜像做测试
```

## Mock 兼容层（练习用）

在真实 `rjob` / `sandboxctl` 适配器落地前，可用本地 mock 练习租约生命周期与
隔离规则（**不会**调用真实 CLI）：

- `MockRjobBackend`（registry: `mock-rjob`）
- `MockOpenSandboxBackend`（registry: `mock-sandbox`）

说明见 `docs/MOCK_PJLAB.md`；冒烟脚本 `scripts/mock-pjlab-smoke.sh`。
stubs 中的 `RjobRlaunchBackend` / `HarborSandboxBackend` 仍保持
`supports("lifecycle") is False`，供能力声明与 plan-compile 拒绝测试使用。

## 实现顺序

1. 先实现一个 `CommandTransport`，把 control-host SSH、rjob CLI 和 sandboxctl CLI
   的输出统一为 `(exit_code, stdout, stderr, timed_out)`。
2. 实现 rjob 的 `provision/status/exec/destroy`，先覆盖 0-GPU 和单节点 GPU。
3. 加入 GPFS staging 的 `copy_in/copy_out`，再补 usage；没有测量就返回 `None`。
4. 实现 Sandbox 的 Environment/Sandbox reconcile、`exec`、upload/download、stop。
5. 增加独立 image builder/runtime 能力；先支持 rootless builder，再考虑专用
   Docker-in-rjob builder。
6. 将两个适配器接入 `CompatibilityLayer.open_work_container()`，并让
   `WorkContainerSpec` 只表达资源形状。
7. 用同一套 backend conformance 测试验证状态、超时、路径、回收和能力拒绝，
   另加 image digest、registry 凭据和 privileged 边界测试。
8. 最后再实现持久化 agent runner；不要让第一版适配器同时承担 agent 协议、
   内部测试和反思逻辑。

## 安全和运行规则

- rjob 命令在 `control-host` 执行；不要把 P 集群 Slurm 假设混入 H-cluster 适配器。
- 适配器保存 job/sandbox ID，但不把 SSH key、SAT、registry password 暴露给 agent。
- 创建请求返回未知时先 reconcile 唯一名称，再决定是否重试。
- 正常 release 对 rjob 使用 `rjob stop`（记录保留）。永久 `rjob delete` 只在适配器显式打开 `delete_job_on_destroy` 后执行，默认关。2026-09-18 只在 control-host 核对了 `rjob stop -h` / `rjob delete -h`，**没有**为验证新开 job，也没有对存活作业执行 stop。
- 换后端只换适配器配置（含 stop/delete、GPU 限额、挂载策略）；Kernel / RecursiveSubject / HarnessExecutor 的循环语义不变。
- 训练数据写新路径并验证 hash/count/sample，避免覆盖正在读取的 jsonl/gzip。
- 所有能力声明必须诚实；不能提供的 network、mount、session、exclusive 或
  usage 能力直接拒绝租约。
