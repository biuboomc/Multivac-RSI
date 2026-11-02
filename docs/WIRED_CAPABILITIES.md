# 把四个新能力接进运行路径 —— 现状与未竟之事

这份笔记记录 2026-11-02 的一轮接线工作：四个已经写好契约、台账、拒绝与完整测试，
但几乎没有任何运行路径调用的能力，被接到真实的 run 上。**哪些真的被调用了、哪些
仍然只是定义**，在下面逐条写明。一个「已定义、已测试、无人调用」的函数就该被点名
为无人调用——这一点比接线本身更重要。

接线前的实测状态（逐个 grep 过生产调用方）：新函数里**只有** `widen_boundary_view`
被 run 碰到（从 `layers.py`）。其余 `commit_boundary` / `undeclared_changes` /
`eval_levels.py` 的十一个 / `review_behavior` / `layered_monitor_rules` /
`LoopStructure.steps()` 都只在自己的模块里被调用。

---

## 一、improvement object：harness、data 与「决策」

### 现在被真实运行路径调用的

- `examples/task_packages/epfl_lut6_synthesis/improvement_objects.json` 声明了两个
  对象：`epfl6-solver-harness`（唯一可变部件 `solver`）和 `epfl6-benchmark-data`
  （`instances` / `splits.json` / `references.json` / `SHA256SUMS`，**全部不可变**）。
  `manifest.json` 的 `improvement_objects` 指向它；`task_package.load_task_package`
  用 `load_declarations(..., declared_by="task")` 读它。
  `declared_by` 永远是**加载方给的参数**，文件里写 `declared_by` 会被拒绝——一个能
  自称作者的文件可以自称是 platform。
- run config `examples/run_configs/epfl_lut6_synthesis_configured.json` 的
  `task_setup.options.improvement_objects` 把每个对象绑到它的根目录
  （`workspace:` 与 `source:data`）。package 说对象是什么，只有 run 知道它落在哪。
- `ConfiguredTaskSetup.build()` 在有声明或有绑定时建 `VersionLedger(run_dir/control/objects)`，
  并把 roots 交给 `EvalBroker.open_from_package`。
- `EvalBroker._bind_objects()`：声明与绑定不一致（有声明无 root、有 root 无声明、
  有对象无 ledger）**一律拒绝**，而不是留下一个没人版本化的声明。
- `EvalBroker._commit_object_baseline()` 在 session 打开时调用
  **`commit_boundary()`**，给每个对象记一个第 0 轮版本。没有第 0 轮版本，第一次提交
  就没有比较基准，一个在它之前就被改掉的部件永远不会被看见。
- `EvalBroker._scan_objects()` 在 `_submit_attempt` 里、**评测被接受之前**调用
  **`undeclared_changes()`**；候选动了声明不允许动的部件（比如 benchmark 实例）就在
  这里被拒绝，不会被打分。扫描结果留到该轮关闭，所以记下来的版本就是被评测的那个
  状态，而不是之后工作区里的任何东西。
- `EvalBroker._commit_objects()` 在 `_complete_record()` 里为每个对象记一个版本，
  并用 `record_result()` 把这一轮的分数绑到这些版本上，`detail.versions` 里是本轮
  **所有**对象的版本号，`detail.attempt_id` 是这次提交。

验收问题「哪个 harness 版本、哪份 data 产生了这个分数」现在可以从 ledger 回答：
`ledger.trace(version_id)` 给出 `produced_by`（步，形如
`round/1/experiment->observe/0`）、`lineage` 与 `results`，`results[].detail.versions`
把同一轮的 harness 与 data 版本钉在一起，从 data 那一侧问同一个问题得到同一个答案。

### 仍是缺口：没有「决策」这种对象

**`improvement_object.ObjectKind` 没有 decision 这一项。**
位置：`src/rsiplat/improvement_object.py:78-90`，枚举是
`HARNESS / DATA / WEIGHTS / OPERATOR / LOOP`。
`ObjectVersion`（同文件 `:600` 附近）有 `produced_by` / `parent` / `author` /
`note` / `reverts`，`VersionResult` 有 `metric` / `value` / `step` / `detail`——
都是「某个工件的某个版本得了多少分」，没有一个字段能承载「在哪些候选里选了哪一个、
依据是什么」。

所以本轮**没有发明绕路**：ledger 能版本化工件，但不能记录从工件里选了什么。
平台里「决策」实际存在的地方有两处，都不在 ledger 里：

1. `layers.py` 的 activation：`act["decision"]` = `{"kind": ..., "version": ...}`，
   写进 `control/layer/activations.jsonl`（`LayerCoordinator._close`，
   `src/rsiplat/layers.py:638` 附近）。这是上层在轮边界上对下层 harness 的处置。
2. `eval_broker.py` 的 `request_final` / `_keep_reference` 写
   `<broker root>/candidate_selection.json`（`{attempt_id, kind, selected}`）。
   它记了选了哪个 attempt，**没有记依据**，也没有记它是从哪些版本里选的。

一个 decision 要能进 ledger，至少需要：
- `ObjectKind.DECISION`（或者一个和 version 并列的 `Decision` 记录），
- 候选集合：被比较的 `version_id` 列表（而不只是被选中的那一个），
- 被选中的 `version_id`，
- 依据：度量、数值、方向、以及**做决定的人/物**（`Performer` / `declared_by`），
- `produced_by`：和 version 一样的 `Step.id`，这样决策和它所依据的版本落在同一步上。

没有这些，台账只能回答「这个分数来自哪个版本」，不能回答「于是选了什么、为什么」，
也就给不出完整的可追溯性。

---

## 二、未计费的 probe level

见 `src/rsiplat/eval_levels.py` 的模块 docstring：计费与否在 `EvalBroker` 里**就是**
在不在 `self._history`（唯一的 append 在 `_complete_record`），`completed_attempts`
与 `_stop_holds_research_open` 读它的长度。三条 restore 不变量把评测只能写在哪里钉死：
参考句柄必须在 `<broker root>/evaluation_runs` 下、候选句柄必须正好等于
`<broker root>/evaluation_runs/<aid>`、`evaluation_runs` 下**每一个**目录都必须对应一个
存档的 attempt 身份。未计费的调用没有存档身份，所以它必须写在自己的 receipt 树下
——**另开一棵树意味着三条不变量一条都不用放松**。

（本节状态见文末「本轮落地与未竟」。）

---

## 三、多方 monitor 规则与一个 judge

`rsiplat.monitor_reviews` 这个 entry-point group 在接线前是**空的**：一个跑不起来的
judge 会 deny（`Monitor.review_behavior` 里 host-side 规则跑不起来算 deny，这是对的
方向），但空 group 意味着它什么也不做。

（本节状态见文末「本轮落地与未竟」。）

---

## 四、让 runner 走 `steps()`

`LoopStructure.steps()`（`src/rsiplat/loop_structure.py:354`）没有任何运行路径调用。
今天 `schedule` / `stalled` 读 `int(view["round"])`，`control/layer/history.json`
是 `rounds[].score`，轮边界是一对 held/released。

一个值得先知道而不是重新发现的结论（来自上一轮）：`loop_structure.Performer` 是
**封闭**枚举（`AGENT` / `PLUGIN` / `HUMAN`），`:178` 与 `:274` 的 `Performer(...)`
强制转换会拒绝未知字符串，`:229` 的 `from_dict` 会拒绝配置里写的，而且没有
`rsiplat.performers` entry-point group。但外部执行**不是**一种新 performer：它就是
`HUMAN`——平台既不控制它的返回时机也不保证它报告的真假，而它的成本是真钱而不是
GPU 秒。真正的缺口是 **`HUMAN` 没有执行路径**：`human_operation()` 被导出，
在 `loop_structure.py` 之外零调用。那条路径由另一个 agent 负责，不要重复做，
也不要按「`Performer` 可扩展」去设计。

---

## 操作上的注意事项（会咬人的）

- `PYTHONPATH=src` 必须带。`~/.local/lib/python3.10/site-packages/` 里有一个
  2026-09-18 的 `rsiplat` 会盖掉 checkout。
- **pytest 的 `--basetemp` 在启动时会被清空。** 不要把日志写进 basetemp 里
  （第一次整套跑完只剩 `EXIT=1`，日志被 pytest 自己删了，白跑三十分钟）。
  日志写 basetemp 之外，例如 `/var/tmp/wire4-suite.log`。
- 控制机 `/` 已经 100% 满（约 800M 可用、约 1.5M inode 可用）。**只开一个 basetemp，
  用完删掉**，前后都 `df -i /`。
- 改过 `src/` 就要重建 wheel：
  `pip wheel . -w docker/agent-runner/wheels --no-deps`（`TMPDIR` 指到自己的
  basetemp），`tests/test_agent_runner_wheel_contract.py` 是逐字节比对。
  这个 worktree 是多个 agent 共用的，wheel 里会同时包含别人未提交的 `src/` 改动；
  比对的是 wheel 与**工作区** `src/`，所以这样仍然通过。
- `src/rsiplat.egg-info/` 被 gitignore，但测试靠它解析 entry point。
  新增 entry-point group 之后必须重新生成它，否则 `plugin_reference.resolve` 找不到。
- 提交前跑 `PYTHONPATH=src python scripts/site_leak_check.py`。
- `.pytest_cache` 是这个 worktree 里所有 agent 共用的，`--lf` 不可信。
