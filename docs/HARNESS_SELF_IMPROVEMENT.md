# Harness 自指迭代与更新

目标：agent 不仅改「业务算法」，还能把 **自身所用的开源 harness**（配置、插件、提示、工具链、甚至适配器胶水）当作改进对象，在边界内可迭代、可回滚、可发布新版本。

这与思想层共识一致：改进对象开放；平台不规定 agent 内部设施；镜像构建与运行隔离；递归复用同一内核。

## 1. 分层：什么可变，什么不可变

```text
┌──────────────────────────────────────────────────────────┐
│ Host / 策略 / HEVAL / 密钥 / 预算     ← 不可被 agent 改写 │
├──────────────────────────────────────────────────────────┤
│ rsiplat 契约（AgentHarness Protocol、租约、信息边界）      │
│     ← 平台版本演进；agent 不可直接改 Host 代码             │
├──────────────────────────────────────────────────────────┤
│ 运行时底座镜像层（OS、Python、可选预装 CLI）               │
│     ← 只作 bootstrap；大版本由人/CI 发布 digest            │
├──────────────────────────────────────────────────────────┤
│ Harness 可变面（推荐落在工作区 / 制品库，而非只读镜像层）   │
│  - 配置 / profile / Cordis 插件组合                        │
│  - skills / tools / prompts                                │
│  - 适配器胶水（调用 dsh/codex 的薄包装）                   │
│  - 可选：harness 源码检出或 patch                          │
│     ← agent 自改的主战场；可 snapshot / rollback           │
└──────────────────────────────────────────────────────────┘
```

**不要**指望 agent「原地改死镜像里的 `/usr` 再希望下次租约还在」——租约销毁即丢。  
自指更新必须落在 **可持久化的制品**（Archive / 对象存储 / 新 image digest）上。

## 2. 三种更新通道（可并行）

### A. 配置与插件面（最快、最安全，默认先做）

- Harness 以「工作区布局」启动：`RSI_WORKDIR` 下的 `harness/<id>/`（profile、plugins、skills）。
- agent 改这些文件 = 改自己的运行时行为；不碰平台契约。
- Host `archive.submit` 把目录打成 artifact；下一轮 `WorkContainer` `put` 恢复。
- `RSI_HARNESS` 仍选 dsh/codex 引擎；**引擎二进制可固定，行为面可迭代**。

适用：提示词、工具开关、插件组合、编码规范、子 agent 拓扑。

### B. 适配器与胶水代码（中等）

- `rsiplat.runner` 里对 dsh/codex 的适配器若放在 **工作区可挂载的 overlay**（或独立 git 工作树），agent 可提 patch。
- 合并策略：内测通过 → archive 节点 → 人/上层 RSI 可选晋升到平台包版本。
- 平台包（site-packages 里的契约）保持稳定；实验性适配器走 workspace。

### C. 引擎与镜像重建（最重、真正「换血」）

- agent 写 Dockerfile / 依赖锁文件 → 经 **隔离 `image-builder`** 构建 → 得到新 digest。
- Host 仅在策略允许时把「下一轮默认 image」切到新 digest（或 FIXED allow-list 更新）。
- 推 registry、签名、扫描在适配器侧；凭据不进 agent。

适用：升级 Codex/DSH 大版本、换 Node、打进新系统库。

## 3. 自指在目标目录里怎么挂

把 harness 注册为兼容层目标，例如：

| target id | kind | 可观察 | 可修改 | 操作 |
|---|---|---|---|---|
| `harness.profile` | config | ✓ | ✓ | read/write/diff |
| `harness.plugins` | tree | ✓ | ✓ | add/remove/patch |
| `harness.adapter` | code | ✓ | 可选 | patch/test |
| `harness.engine` | image/runtime | ✓ | 经 builder | bump/rebuild |
| `harness.process`（元） | rsi-process | ✓ | 上层 RSI | 改进「如何改 harness」 |

`TargetMode.OPEN` 下 agent 自选；人可用 FIXED 禁止 `harness.engine` 而只允许 profile。

## 4. 推荐工作流（一轮自改）

```text
1. initialize：发现 harness.* 目标 + 当前 digest/版本写入 state
2. execute：改 profile/plugins 或提交 Dockerfile patch
3. test/observe：内测（固定用例 + harness 自带 smoke）
4. reflect：决定晋升（仅 workspace）或请求 rebuild image
5. Host：外评测；通过则 archive；rebuild 则走 image-builder → 新 digest
6. 下一轮 WorkContainer 使用「归档的 harness 面」±「新 image」
```

回滚：`archive.rollback(node)` 恢复 harness 面；镜像则切回旧 digest（policy 记录允许集合）。

## 5. 与「单镜像双引擎」的关系

当前规划：一份镜像可同时带 **dsh + codex 引擎**。  
自指迭代时：

- **引擎二进制**：慢变，走通道 C（重建镜像 / 换 tag）。
- **行为与配置**：快变，走通道 A，两套引擎可共享同一套「改进后的 skills/规范」，或各有 `harness/dsh`、`harness/codex` 子树。
- 切换引擎仍用 `RSI_HARNESS`；自改对象是树，不是「把 stub 写死进内核」。

## 6. 递归层级（可选）

| 层 | Subject |
|---|---|
| L0 | 业务算法 / 模型 |
| L1 | harness 配置与插件面 |
| L2 | 「如何改 harness」的流程本身（元 RSI） |

根 HEVAL 与资源策略始终在人侧；上层不能授予自己 HEVAL 或宿主机 socket。

## 7. 落地顺序建议

1. **先做 A**：WorkContainer 约定 `harness/` 布局 + archive 快照/恢复 + stub/dsh/codex 都从该布局读配置。  
2. 目标目录挂上 `harness.profile` / `harness.plugins`。  
3. 适配器代码可编辑 overlay（B）。  
4. 接通 `image-builder` 后开放 `harness.engine`（C）。  
5. 需要时再开 L1/L2 递归 Subject 包装。

## 8. 明确不做

- agent 改 Host 策略表、密钥、HEVAL 题面。  
- 在无 builder 的情况下「docker commit 当前容器当新官方镜像」。  
- 无内测/无 archive 的原地覆盖导致不可回滚。  
- 闭源 harness 内核（与开源约束冲突）。
