# 不计费的试测（probe）

这次 run 除了计费的轮次评分（`gate`）之外，还开了一个**不计费**的调用级别
`probe`。它存在的理由很具体：这个任务的停止条件是 `max_attempts: 15`，而一个需要
成百次候选评测的搜索/群体方法在十五次里跑不起来；把 `max_attempts` 调大是错的，
那会改变「一次正式 run」的含义。所以多出来的不是预算，而是**另一个调用**。

`probe` 的性质：

- **不计费。** 它不进 attempt 历史，`completed_attempts` 不动，停止条件里的
  attempts 上限不会因为它而被耗掉。
- **同一个集合，同样的聚合分数。** `purpose: gate` 就是字面意思：它测的是轮次评分
  用的那个 validation 集，只是不计费。它不会给你逐题分数——这个任务的 target 是
  `feedback: aggregate`，承诺逐题分数就等于编造一份拆解出来。
- **一次最多 4 个候选，整个 run 最多 120 次调用。** 不计费不等于免费：它照样占
  算力，所以调用次数有上限，而且这个上限是从磁盘上的调用日志读的——resume 不会
  把它清零。
- **收据写在别处。** 它写 `probe_evaluation/`，不写 `heval/`。一次不计费的调用
  没有存档的 attempt 身份，而正式收据目录下的每个目录都必须有一个。

怎么调用：在提交里加上 `"level": "probe"`，并用 `candidates` 一次给出多个路径
（都相对工作区根目录），而不是 `path`：

```
multivac-rsi eval submit-attempt --level probe --kind solver_program \
    --candidates scratch/cand_a --candidates scratch/cand_b
```

返回的是每个候选的 `candidate_sha256` 与聚合指标，没有 `attempt_id`——它不是一次
attempt。什么时候**必须**用计费的 `gate`：你要让某个候选成为这一轮的成绩、要它
进入最终选择、或者要它被记进 improvement object 台账的时候。试测不记版本。

红线照旧全部生效（提交元数据检查、禁止模式、评测路径泄露）。唯一不跑的是重复提交
的指纹审计——对同一个候选再测一次正是试测的用途。
