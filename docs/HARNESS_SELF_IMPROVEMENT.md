# Harness 自指迭代与更新

目标：agent 不仅改「业务算法」，还能把 **自身所用的开源 harness 的行为面**（配置、插件、提示、skills、工具组合）当作改进对象，在边界内可迭代、可回滚。
**可迭代 ≠ 重建镜像**：引擎可预装在镜像里保持相对固定；迭代发生在工作区里的 harness 面上。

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

### B. 适配器胶水（可选；先搞懂再决定要不要让 agent 改）

**「适配器胶水」是什么：**  
开源 harness（dsh / codex）各自有自己的 CLI 或 SDK；rsiplat 只认统一的
`AgentHarness` 接口（`start` / `stop` / `run_turn` / `capabilities`）。  
中间那一层「把统一接口翻译成 dsh 或 codex 的具体调用」的薄代码，就叫适配器胶水。

它不是 harness 本身，也不是 RSI 内核；只是接线：

```text
RSI / Host  ──▶  AgentHarness 契约  ──▶  胶水(dsh|codex)  ──▶  真实开源引擎
```

例如：`run_turn(prompt)` → 胶水里变成 `codex exec ...` 或 `DeepSeekHarness.run(...)`，
再把结果填回 `HarnessTurnResult`。

默认建议：胶水由平台维护、版本稳定；agent 的自指迭代优先改 **A 配置/插件面**。
只有当你希望 agent 连「怎么调用引擎」也能改时，才把胶水放到工作区 overlay 让它 patch。

### C. 引擎大版本升级（可选，**不是**「可迭代」的前提）

产品结论：**harness 可迭代不依赖镜像重建。** 日常自改走 A（以及需要时的 B）。

仅当人/运维要升级底层引擎二进制（换 Codex/DSH 大版本、换系统库）时，才走隔离
`image-builder` 发新 digest。那是发布通道，不是 agent 每轮自指的路径。

## 3. 自指在目标目录里怎么挂

把 harness 注册为兼容层目标，例如：

| target id | kind | 可观察 | 可修改 | 操作 |
|---|---|---|---|---|
| `harness.profile` | config | ✓ | ✓ | read/write/diff |
| `harness.plugins` | tree | ✓ | ✓ | add/remove/patch |
| `harness.adapter` | code | ✓ | 可选 | patch/test |
| `harness.engine` | image/runtime | ✓ | 默认否 | 人发布新镜像时才变；非自指主路径 |
| `harness.process`（元） | rsi-process | ✓ | 上层 RSI | 改进「如何改 harness」 |

`TargetMode.OPEN` 下 agent 自选；人可用 FIXED 禁止 `harness.engine` 而只允许 profile。

## 4. 推荐工作流（一轮自改）

```text
1. initialize：发现 harness.* 目标 + 当前 digest/版本写入 state
2. execute：改 profile/plugins 或提交 Dockerfile patch
3. test/observe：内测（固定用例 + harness 自带 smoke）
4. reflect：更新下一轮计划（仍在 workspace harness 面）
5. Host：外评测；通过则 archive harness 面
6. 下一轮 WorkContainer 恢复「归档的 harness 面」；引擎镜像保持不变
```

回滚：`archive.rollback(node)` 恢复 harness 配置/插件面即可。

## 5. 与「单镜像双引擎」的关系

当前规划：一份镜像可同时带 **dsh + codex 引擎**。  
自指迭代时：

- **引擎二进制**：由镜像预装，人偶尔升级；**不**作为每轮可迭代手段。
- **行为与配置**：快变，走通道 A；多套引擎可共享改进后的 skills/规范，或分树 `harness/dsh`、`harness/codex`。
- 切换引擎仍用 `RSI_HARNESS`；自改对象是树，不是「把 stub 写死进内核」。

## 6. 递归层级（可选）

| 层 | Subject |
|---|---|
| L0 | 业务算法 / 模型 |
| L1 | harness 配置与插件面 |
| L2 | 「如何改 harness」的流程本身（元 RSI） |

根 HEVAL 与资源策略始终在人侧；上层不能授予自己 HEVAL 或宿主机 socket。

## 7. 落地顺序建议

1. **先做 A**：WorkContainer 约定 `harness/` 布局 + archive 快照/恢复；dsh/codex 都从该布局读配置。  
2. 目标目录挂上 `harness.profile` / `harness.plugins`（自指主路径）。  
3. 平台侧实现稳定的 dsh/codex **胶水**（agent 默认不改）。  
4. 需要时再开 L1/L2 递归 Subject；镜像重建只留给人做引擎大版本发布。

## 8. 明确不做

- agent 改 Host 策略表、密钥、HEVAL 题面。  
- 把「每轮自指」绑定到镜像重建或 `docker commit`。  
- 无内测/无 archive 的原地覆盖导致不可回滚。  
- 闭源 harness 内核（与开源约束冲突）。

## 9. Reality check (Option A weld-back): harness is product main path

Verification:

| Layer | Path |
|---|---|
| Unit | `tests/test_harness_consciousness.py`, `tests/test_harness_gate_skills.py` |
| Gate smoke | `scripts/e2e-harness-gate-smoke.sh` |
| **Self-mod smoke** | `scripts/e2e-harness-self-mod-smoke.sh` → `artifacts/harness-self-mod-smoke/` |

### Same session / workspace: surface edits on next turn

**On the HarnessExecutor product path: 能.**

`StubHarness` / `CliHarnessGlue.run_turn` re-lists `harness/<id>/` from disk each
turn (`list_files()`); profile/plugins/skills paths are Path-backed, not a
cached blob. An agent edit under `harness/<id>/` is visible on the **next turn
without stop/start**, same `session_id` / same started adapter instance.

**Stub in-session write (stronger):** prompt may carry

```text
[[SELF_MOD_WRITE:skills/<name>.md]]
…body…
[[/SELF_MOD_WRITE]]
```

`StubHarness` applies the write *after* that turn's `list_files`, so turn *N*
baseline excludes the new file and turn *N+1* both lists it and opens the body
into `meta.skills_digest` (proves「被读到」, not only path presence).

Reproduce:

```bash
bash scripts/e2e-harness-self-mod-smoke.sh
# artifacts/harness-self-mod-smoke/summary.json + stub-turn{1,2}.txt
```

### Process / session model (honest — do not overclaim)

| Model | What this smoke proves |
|---|---|
| **Same process + same `HarnessExecutor` instance + same started adapter** | Yes (box in-process path; default when `RSI_HARNESS_IN_WORK` unset) |
| Same **workdir** multi-turn with surface re-list | Yes |
| Host edits files then spawns a **new** process, labeled「同会话」 | **Forbidden / not claimed** |
| `RSI_HARNESS_IN_WORK=1` (`work.exec` per turn) | **Not run here**; disk surface still reloads; engine session continuity depends on `RSI_SESSION_ID` |

Summary JSON always marks `path: HarnessExecutor` and `execute_mode: harness`
(not ConnectCli-only).

### Engines: proven vs unproven (this queue)

| Engine | Proven here | Unproven / boundary |
|---|---|---|
| **stub** | HarnessExecutor; same-instance next-turn pickup; in-session `SELF_MOD_WRITE`; `skills_digest` body read | — |
| **opencode** | HarnessExecutor; CliHarnessGlue `list_files` next-turn pickup (surface; `RSI_HARNESS_SURFACE_ONLY=1`) | Engine-native skill/runtime consuming markdown / live CLI turn |
| **codex** | Same as opencode (surface re-list; `RSI_HARNESS_SURFACE_ONLY=1`) | Same; real Codex skill loader / NewAPI turn not required for this item |
| **dsh / pi** | Same glue class as opencode — **not separately smoked** | Treat surface contract as shared; binary turns unproven here |
| real rjob / `control-host` | Out of scope (queue ② box stub/codex surface) | See real-rjob harness smokes elsewhere |

### `RSI_HARNESS` switch (stub ↔ opencode ↔ codex …)

Same **workspace consciousness** keeps:

| Retained | Lost / not shared |
|---|---|
| `<workspace>/.rsi/` (cycles, checks, inventory, connect markers) | Engine-internal session across different adapters |
| All sibling trees `harness/<id>/` already on disk | Skills/plugins of engine A when running engine B (separate trees) |
| Archive snapshots of surfaces (via `persist.snapshot_*`) | `HarnessExecutor.engine_id` fixed at construct — env change alone does not retarget a live executor |

`RSI_HARNESS` selects which adapter/binary; it does **not** wipe `.rsi/` or other engines' surfaces.
Evidence: `artifacts/harness-self-mod-smoke/engine-switch-retention.json`.

### Default execute = harness session (Option A)

`build_executor` / `KernelCycleImprover` **default** to `HarnessExecutor`.
`RSI_AGENT_GATE` is injected into the harness session so the agent itself runs
`rsiplat lease|wait|connect|release`. Platform skill `rsiplat-compute` is
seeded on stub / opencode / codex surfaces. Host `ConnectCliExecutor` remains
**scaffold / smoke only** (`RSI_EXECUTE_MODE=connect-cli`). See
`docs/RSI_CORE.md` §Execute and `docs/AGENT_CLI.md`.
