# RSI 平台镜像规划

本文规划 **需要哪些镜像、各自职责、构建/分发方式与落地顺序**。  
依据：思想层共识、`COMPATIBILITY_PROTOCOL`、`PJLAB_ADAPTER_DESIGN`、Phase 1  
「可插拔开源 harness」，以及已落地的 `multivac-rsi-agent-runner:dev`（stub）。

原则（不可破）：

1. **逻辑内核 ≠ 物理镜像**：镜像只服务角色（runner / builder / train / sandbox），不把 RSI 语义写死进某一层。
2. **隔离优先**：不向 agent 暴露宿主机 Docker socket、真实 workspace、registry 凭据。
3. **诚实能力**：某镜像不具备 GPU / 嵌套构建 / 会话时，适配器 `capabilities()` 必须如实声明并拒绝不匹配租约。
4. **Harness 可插拔且开源**：DeepSeek Harness、Codex 等以 **变体或安装层** 接入，平台不绑定单一产品。
5. **构建与运行分离**：agent 可写 Dockerfile；真正 `docker build` / push 在独立 builder 镜像或适配器侧完成。

---

## 1. 镜像族总览

```text
                    ┌─────────────────────────┐
                    │  registry.example │
                    │  (或 registry-v2 …)      │
                    └───────────┬─────────────┘
                                │ pull by digest
        ┌───────────────────────┼───────────────────────┐
        ▼                       ▼                       ▼
┌───────────────┐     ┌─────────────────┐     ┌──────────────────┐
│ agent-runner  │     │ image-builder   │     │ role runtimes    │
│ (+ harness    │     │ (rootless /     │     │ train / env /    │
│  variants)    │     │  DinD-in-rjob)  │     │ heval / sandbox  │
└───────┬───────┘     └────────┬────────┘     └────────┬─────────┘
        │                      │                       │
        │    WorkContainer     │  build → digest       │  LeaseSpec.role
        ▼                      ▼                       ▼
   Phase 1 Runner         CompatibilityLayer      ComputeBackend
                          image.build feature     (rjob / local / …)
```

| 镜像角色 | 建议仓库名 | 谁用 | 现状 |
|---|---|---|---|
| Agent Runner 底座 | `multivac-rsi-agent-runner` | WorkContainer / Phase 1 | **已有** `:dev`（lean）+ `:full`（多引擎） |
| Runner + DSH | `multivac-rsi-agent-runner-dsh` 或同名 tag `:dsh` | 可选 harness | 未做 |
| Runner + Codex | `multivac-rsi-agent-runner-codex` 或 `:codex` | 可选 harness | 未做 |
| 隔离 Image Builder | `multivac-rsi-image-builder` | `image.build` 能力 | 未做 |
| 通用 CPU Env | `multivac-rsi-env-cpu` | `Role.ENV` / 数据处理 | 可暂用公开 slim / 自建 |
| 训练/推理 | 项目已有或 PJLab 现成（如 LlamaFactory 等） | `Role.TRAIN` / `INFER` | **复用集群镜像**，不重复造 |
| HEVAL（外评测） | `multivac-rsi-heval` 或任务私有 | Host-only，agent 不可申请 | 按任务提供，不进 agent 目录 |
| Sandbox 负载 | 由 Brainbox/OpenSandbox 镜像规范决定 | Harbor 适配器 | 跟 sandboxctl / registry-v2 |

---

## 2. 各镜像规格

### 2.1 `multivac-rsi-agent-runner`（底座，已落地）

**目的**：隔离工作容器里跑「开源 harness 适配器 + multivac_rsi runner 契约」。

| 项 | 规划 |
|---|---|
| Base | `python:3.12-slim`（或锁定 digest） |
| 用户 | 非 root `rsi` uid 10001 |
| 工作目录 | `/workspace` |
| 必装 | `multivac_rsi`（含 `runner` 契约）、入口 `rsi-agent-runner` |
| 默认 | `RSI_HARNESS=dsh` |
| 禁止 | Docker socket、密钥、宿主机 bind mount |
| 构建 | 预构建 wheel + 离线 `pip install`（control-host 常无外网 PyPI） |
| 构建机 | 经 Mac → `control-host`（或其它有 Docker 的控制机） |

**变体策略（已定：单镜像多 harness 共存）**：

- **B. 单镜像同时打入全部五个 harness 运行时**（DeepSeek Harness + Codex + OpenCode + Pi +
  Claude Code）：运行时用 `RSI_HARNESS=dsh|codex|opencode|pi|claude-code` 选择适配器；库与
  CLI 共存于同一文件系统。`claude-code` 的二进制现在也在 `:full` 里，所以选引擎不再同时是选
  镜像；但它**不是开源**，`require_open_source` 仍会拒绝它，除非
  `RSI_ACCEPTED_PROPRIETARY_HARNESSES` 按精确 id 点名——**镜像里有它和允许用它是两件事**。
  权威引擎清单由平台自己打印：`python -m multivac_rsi.harness_engine`。
- **A. 多 tag 瘦身变体** 仍可作为可选优化（只拉某一 harness 的场景），不是默认。

共存注意：依赖冲突时用分离前缀路径 / 独立 virtualenv 或独立目录（如 `/opt/harness/dsh`、`/opt/harness/codex`），
由适配器拼 `PATH`/`PYTHONPATH`，避免强制同一全局 site-packages 硬挤。镜像会更大、构建更慢，换取「一份
WorkContainerSpec.image 即可切换 harness」。

### 2.2 `multivac-rsi-agent-runner:dsh` / `:codex`

| 项 | 规划 |
|---|---|
| 继承 | `:base` 或 `:stub` |
| 增装 | 对应 **开源** 发行物（DSH runtime/SDK 或 Codex CLI/源码构建物） |
| 适配器 | `HARNESS_REGISTRY["dsh"|"codex"]` 实现 `AgentHarness` |
| 密钥 | **不**烤进镜像；运行时由 Host `SecretStore` / 环境注入到允许的角色 |
| 网络 | 默认无出站；需要拉模型时由 **策略角色** 显式放开，不得默认可 ssh/scp 出站 |

### 2.3 `multivac-rsi-image-builder`

**目的**：兑现 `CompatibilityView.features` 中的 `image.build`（及可选 `image.push`），且不把 socket 给 agent。

| 项 | 规划 |
|---|---|
| 能力 | rootless buildah/buildkit **或** 受控 DinD（仅 builder 租约可见） |
| 输入 | 适配器放入的隔离 build context（agent 经 `put` 提交的文件） |
| 输出 | image digest / 内部 tag；push 由适配器持凭据完成 |
| 与 runner 关系 | **分镜像**；agent-runner **不**内嵌 Docker CLI 访问宿主机 |

落地顺序：先 rootless builder 单机验证 → 再 DinD-in-rjob（见 PJLab 文档 §实现顺序 5）。

### 2.4 `multivac-rsi-env-cpu`

**目的**：`Role.ENV` / 0-GPU 数据与脚本执行的默认镜像。

| 项 | 规划 |
|---|---|
| 内容 | Python 工具链、常用数据库（按任务裁剪） |
| 不必 | LLM harness、CUDA |
| 可先 | 继续用 `python:3.12-slim` 作过渡，能力声明写清楚 |

### 2.5 训练 / 推理镜像

**不新造通用训练镜像**，优先：

- 集群已有：`registry.example/.../llamafactory:...` 等  
- 任务 Task Spec 的 role→policy 里写死允许的 image 集合  

平台只保证：经 `LeaseSpec.image` + Capabilities 校验。

### 2.6 HEVAL 镜像

Host 专用，**不在** `agent_requestable` 角色可用镜像列表中。内容由人类评测管线决定；与 runner 镜像严格分离，避免评测题泄漏进 agent 层。

### 2.7 Sandbox 镜像

跟 `pjlab-sandbox-ops` / Brainbox：通常为 `registry-v2.example/...`。  
由 sandbox 适配器 `provision`，不是 WorkContainer 默认镜像。若无嵌套 Docker，`image.build=false`。

---

## 3. 标签与仓库约定

```text
multivac-rsi-agent-runner:dev          # 开发迭代（当前）
multivac-rsi-agent-runner:stub         # 显式 stub（可与 dev 同内容）
multivac-rsi-agent-runner:base         # 无 stub 业务逻辑以外的最小契约层（可选拆分）
multivac-rsi-agent-runner:dsh-<ver>    # 钉 DSH 版本
multivac-rsi-agent-runner:codex-<ver>  # 钉 Codex 版本
multivac-rsi-image-builder:dev
multivac-rsi-env-cpu:dev
```

推送到 PJLab 时建议：

```text
registry.example/<project>/multivac-rsi-agent-runner:<tag>
```

**引用一律优先 digest**（运行与档案记录），tag 仅便人。

---

## 4. 与角色 / 租约的映射

| Role | 典型镜像 | 备注 |
|---|---|---|
| `WORKER` / agent 工作容器 | `multivac-rsi-agent-runner:*` | Phase 1 Runner |
| `ENV` | `multivac-rsi-env-cpu` 或 slim | 无 harness |
| `TRAIN` / `INFER` | 集群训练镜像 | GPU；策略表限制型号 |
| `HEVAL` | 任务私有 heval | agent 不可申请 |
| `JUDGE` | 轻量 CPU | 无业务代码写权限 |
| builder 租约（平台内部） | `multivac-rsi-image-builder` | 不直接暴露给 agent 为普通 role |

`WorkContainerSpec.image` 默认已改为 `multivac-rsi-agent-runner:dev`；上线后改为带 digest 的不可变引用。

---

## 5. 构建与分发流水线

```text
开发机（助手 /workspace 或 Mac）
  ├─ pip wheel → docker/agent-runner/wheels/
  ├─ docker build context 打包
  └─ scp → control-host
        ├─ sudo docker build -t …:dev
        ├─ （可选）sudo docker tag + login + push registry
        └─ 冒烟：docker run --rm … --health
```

约束：

- control-host 常无法访问 PyPI → **预构建 wheel / 缓存 base 层**  
- Windows / Mac / 助手云电脑当前 **无 Docker** → 构建留在 control-host（或未来 builder 租约）  
- CI（`.github/workflows`）可后续加：PR 构建 stub 镜像并跑 `--health`（若 GitHub runner 有 Docker）

---

## 6. 落地顺序（建议）

| 阶段 | 交付 | 依赖 |
|---|---|---|
| **M0（已完成）** | `multivac-rsi-agent-runner:dev` + stub + 离线 Dockerfile | — |
| **M1** | 钉 base digest；文档化 tag；`WorkContainer` 用不可变引用 | M0 |
| **M2** | 在同一 `agent-runner` 镜像中打入 DSH / Codex / OpenCode / Pi + 真实 `run_turn` CLI 接线；`RSI_HARNESS` 切换 | **已完成**（control-host：`multivac-rsi-agent-runner:full` ≈1.74GB；离线 vendor） |
| **M3** | `multivac-rsi-image-builder:dev`（rootless）+ 适配器 `image.build` | PJLab CommandTransport / 本地 backend |
| **M4** | `multivac-rsi-env-cpu`（若 slim 不够） | 任务需求 |
| **M5** | Push 到 PJLab registry；rjob/sandbox 只拉 digest | 凭据在适配器侧 |
| **M6** | CI 构建 stub + conformance | M1 |

**刻意不做**：在 agent-runner 里挂 Docker socket「图省事」；把 HEVAL 与 runner 做进同一镜像；为每个实验复制一份巨型「全家桶」镜像。

---

## 6b. Host-side DockerSiblingBackend（Iteration 5）

宿主机（或已持有 Docker 权限的编排进程）用 `DockerSiblingBackend` 拉起 **sibling**
`multivac-rsi-agent-runner:*` 容器：`RSI_RUNNER_IMAGE` 默认 `:full`。Agent 容器内
**不**挂 docker.sock；构建仍走独立 builder 镜像（见 §2.3）。薄实现：GPU 计量未做。

## 7. 与现有文档关系

| 文档 | 关系 |
|---|---|
| `AGENT_RUNNER_IMAGE.md` | M0 的构建/运行操作说明 |
| `PJLAB_ADAPTER_DESIGN.md` | builder / rjob / sandbox 如何消费镜像 |
| `IMPLEMENTATION_PLAN.md` Phase 1 / 6 | Runner 与物理适配器阶段 |
| `HARNESS_SELF_IMPROVEMENT.md` | harness 配置面自改、适配器 overlay、引擎镜像重建 |
| 本文 | **镜像族与里程碑的权威规划** |

---

## 8. 开放决策（需产品拍板时）

1. ~~M2 优先 DSH 还是 Codex~~ → **已定：同一镜像共存，运行时切换**。  
2. ~~变体策略 A/B~~ → **已定：默认 B（单镜像多 harness）**；A 仅作可选瘦身。  
3. Builder 选 rootless buildah/buildkit 还是 DinD-in-rjob 优先。  
4. 是否立刻申请 PJLab 项目路径用于 push `multivac_rsi-*`。
