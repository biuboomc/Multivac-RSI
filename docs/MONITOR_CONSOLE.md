# Monitor实时控制台

当前工作范围是Monitor；SCP-Lab算力协议重构由另一位开发者负责。控制台不依赖具体ComputeBackend，不调用rjob、训练或评测接口。

## 启动

在能够访问运行目录的机器安装当前平台，然后：

```bash
multivac-rsi-monitor --config examples/monitor_config.json --port 8765
# 或直接选择一个或多个运行目录的父目录
python -m multivac_rsi.monitoring.server --runs-root /path/to/runs --port 8765
```

仅绑定127.0.0.1，远端使用SSH隧道：

```bash
ssh -N -L 8765:127.0.0.1:8765 control-host
```

浏览器打开 `http://127.0.0.1:8765`。没有第三方前端/CDN依赖。查看完整记录的接口面向操作人员；不要直接对研究Agent或公网暴露。

## 已实现

- 汇总指定roots中的运行，按任务/运行名称查找，筛选在线或需关注；每3秒刷新，暂停只影响画面。
- 最近动作流与单运行摘要，关联attempt、角色、租约及原事件文件位置。
- 外部评测曲线与逐个回执详情：按evaluator指纹、split、phase、metric分组。零分保留；没有分数不伪造；缺轮次不连线；缺协议/split时仅画独立点。指标单位、方向通过配置选择。
- 改进阶梯图：选中一个运行时，对它所在的整个层级栈（单层运行就是它自己）画“当前最佳分 vs 提交时全栈累计Token”。每次刷新最佳的点标注Agent提交评测时自己写的`rationale`第一句，未刷新的候选画成×，已提交未出分的画成空心点（评测失败单独着色），上层每次激活的决定（提交修改/看过不改）按层画在底部，悬停或下方列表可读全文和`changed_surface`。数据与`scripts/attempt_curves.py`同源（`multivac_rsi.monitoring.curves`）：分数取最底层运行的评测，Token取栈内所有`ledger.jsonl`中提交时刻已结算的量，上层决定取各层`control/layer/activations.jsonl`。优劣方向优先用配置`metrics.<id>.direction`，否则用运行task spec里`run_intent.evaluation`声明的方向；都没有时只画分数点、不画阶梯。标注不调用LLM。
- 分页读取平台事件或原生归档，使用原事件字段；归档成员进行摘要核验。历史脱敏归档明确标注，不能还原成无损原件。
- 新配置运行自动写控制进程心跳、缓存资源状态及总流程结果。Agent会话结束不等于终评结束。心跳过期是未知，不推断进程停止。
- 资源页显示缓存租约状态和申请形状，未测量的GPU利用率/显存显示未知。没有额外GPU探测、API请求或调度器操作。
- 总览与每行显示已记账Token、未决预留上界及累计已结算GPU卡时；“进程与资源”展开预算、结果不明请求、排队/配置时长、申请GPU/CPU/内存和逐个租约。申请规格来自心跳或账本锚定且摘要核验通过的operation compute凭据，不等同于实际分配。
- 原生留存新增 `agent.evidence.trace_content`，默认 `original`；`sanitized`为显式选择。原始模式保留原生会话的记录字节，不由摘要覆盖。Agent自己的工具能看到它的受限驱动凭据，会话打印过环境变量时原件里会出现；发现传入的已知凭据时逐处替换为`[REDACTED]`，每个文件条目、manifest和留存回执都记录替换次数（`redacted_credentials`），不悄悄改写；无法逐字节替换时仍拒绝留存。恢复checkpoint独立保持现有核验。

## 数据来源与限制

`monitor_trajectory.jsonl` / `gate_audit.jsonl`提供运行中的控制动作；原生详细轨迹使用会话收尾时已归档的`session_evidence.tar.gz`。完整原生消息的运行中持续传输尚未实现，UI不能在收尾前显示尚未归档的消息。可配置`layout.native`读取已有的实时JSONL来源；新来源可以通过独立观测Adapter接入，不改变Agent循环。

旧运行没有新增心跳和总流程结果，因此其在线状态默认未知；Agent结束记录不会被当作所有资源停止。历史正式结果与开发分数保持各自协议身份，不跨运行强行比较。

文件布局可通过`layout`配置覆写`events/broker/receipts/archives/native/reports/compute_requests`，路径必须在运行目录内。默认只读取已声明的文件种类，不跟随回执中的绝对路径，不提供任意文件下载；软链接与越界路径拒绝。

用量来自运行根目录的`ledger.jsonl`，复用Budget的完整性核验与请求状态规则，只在内存回放；共享预算的嵌套子Host账本不重复加总。相同charge_id/lease_id回执去重，冲突或损坏返回未知。预留按每个请求最新状态计算，`uncertain`继续保留上界，不计作实际用量；独立输入/输出/推理明细及金额没有可靠记录时不推算。没有累计Token上限与缺配置分别显示。已结算Token按请求所记的用途汇总为`tokens_by_purpose`（`agent`、`harness_evaluation`等，未记用途的计入`unattributed`）；客户端中途断开、以流内已报计数或预留上界结算的请求数为`partial_settlements`。卡时为结算后的GPU数量乘持有时长，基础设施故障的实际持有与计入任务预算的卡时分列；未结束租约尚未入账，无法据此推算实时GPU利用率。

账本读取所有完整记录并按文件身份、大小、修改时间缓存，不截取尾部计算累计量。未写完的尾记录暂缓计入并提示；超过`max_file_bytes`（默认8MiB）的账本返回未知，可按部署需要增大该限制。此接口是现存文件的观测，并不声称轮转后能恢复已删除的历史。总览合计覆盖全部已发现且账本有效的运行（含历史），显示覆盖数量；缺失运行不当作零。

对于只发布标量baseline/selected摘要的评测器，可配置`score_views`声明摘要位置、指标、split、phase以及同一候选的标准评测回执位置；只有候选身份和得分都与回执一致时才加入图表。示例配置包含Formal413的这种声明，解析器不按任务名称选择逻辑。指标的`range`限定正常显示范围，`direction`定义最佳值方向，`unit`控制原始分数或百分比展示；超出声明范围的实际分数仍保留，不裁掉数据。

大量运行通过后台索引逐步载入，列表每页8项。没有心跳但刚出现动作的运行标记为“近期有动作/进程待确认”，不称为控制进程在线。新运行心跳与既有动作分别记录观测时间。

监控读取端缺少数据时返回缺失/未知，不修复账本、不重启运行、不刷新Broker去触发评分，也不把UI展示变成新的Agent决策。摘要目前是结构化事件投影，未调用额外LLM。真实N层RSI、GPU遥测采集、统计显著性推断不作为本次已完成项。

## 命令原文与脱敏：屏幕上的内容不能当作可以外传的

运行控制台（`python3 -m multivac_rsi.runs` 和它的网页版）显示平台在租约会话里执行的命令原文，`multivac_rsi.activity` 的时间线还显示 Agent 调用工具时给的参数原文。
这两处显示之前都先经过 `multivac_rsi.redaction`，但**这层脱敏是部分的**：它挡住的是常见写法，挡不住所有写法。
**本页这个 Monitor 的原始记录页不经过这一层**：分页读取的平台事件和原生会话存档按存下来的原样显示。原生存档在留存时怎么处理，看运行配置 `agent.evidence.trace_content`（存档清单的 `sanitized` 字段记着是哪一种）：默认 `original` 保留会话记录的原字节，只按值替换运行传入的已知凭据（次数记在 `redacted_credentials`）；显式选 `sanitized` 时（`multivac_rsi.runner.trace_evidence`），另外把形如 `sk-…` 的串和 `Bearer …` 换掉，并把键名含 `api_key`、`authorization`、`password`、`secret` 或以独立一段 `token` 结尾的 JSON 字段整值换掉——这也是一条按名字的规则，但只看 JSON 字段的键，不看命令行里的赋值、选项和请求头，比下面这一层窄。
所以这些屏幕上的命令、参数、时间线和原始记录**都不应该被当作可以截图、复制给别人的内容**；要外传，先自己看一遍。

脱敏有两条规则管凭据，另有一条管地址（见下面「地址」）。

**按值。** 去掉渲染进程**自己**持有的每一个密钥值（`multivac_rsi.failure_text.secret_values()`：读的是控制台这个进程的环境），出现在哪里都去掉。
控制台不是控制器，通常不持有运行自己的密钥，所以这一条对运行的密钥往往什么都不做。

**按名字。** 一个位置的名字说它装的是凭据或网络代理，就把那个位置上的值换成 `[REDACTED]`。
位置包括：赋值（`NAME=值`、`name = "值"`）、长选项（`--name 值`、`--name=值`）、带引号的字段（`"name": "值"`）、
请求头（`Authorization`、`Proxy-Authorization`、`Cookie`、`Set-Cookie`，以及带连字符的名字如 `X-Api-Key`；遮整段值，不管前面是什么方案词）、
`curl -u` / `curl --user` 的密码部分，和 URL 里 `user:密码@` 的密码部分。一个值里面的位置（`RUN="API_KEY=..."`、`--build-arg HF_TOKEN=...`）也读。
名字怎么判：按 `_`、`-`、`.` 和大小写交界拆成几段，
- 最后一段是 `key`、`token`、`secret`、`password`、`passwd`、`credential(s)`、`auth`、`authorization`、`bearer`、`apikey`，或者以 `password`、`passwd`、`token`、`secret`、`apikey`、`credential` 结尾（`PGPASSWORD`）——是凭据；
  但 `key` / `token` 前面那一段若在**已知无害名单**里（`cache_key`、`primary_key`、`eos_token` ……，名单和每一项的理由在 `multivac_rsi.redaction.BENIGN_BEFORE`），不算；单独一个小写的 `key` 也不算。
  名字里别的哪一段说了秘密（`secret`、`private`、`password`、`api`、`access` ……，如 `secret_cache_key`），无害名单不放行。
  最后一段是 `key` / `token`、而前一段不在名单里的，一律算：`RSI_DRIVER_KEY`、`RSI_BRAINBOX_KEY`、一个没人见过的 `FOO_KEY` 都会被遮（复数 `keys` / `tokens` 不在此列，见下）；
- 最后一段以 `pwd` 结尾、前面还有别的段（`MYSQL_PWD`、`DB_PWD`、`DB_OLD_PWD`）是密码；只有整个名字就是「目录词 + `pwd`」（`OLD_PWD`、`PREV_PWD`，目录词 12 个，在 `PWD_PLACES`）或单独的 `PWD`、`OLDPWD` 时才当目录，不算；
- 任何一段是 `cookie` 是会话凭据；
- 有 `proxy` 一段、并且另有一段是网络词（`http`、`https`、`no`、`all`、`url`、`host`、`driver`、`scope` ……）是代理设置；单独一个 `proxy` 只在值是地址时才算。

值短于 6 个字符、或只是一个引用（`$DRIVER_KEY`）时不遮。显示时只截头的地方，被遮的值从它开头就遮，不管它的收尾引号或 `@` 落在截断点的哪一边。
每次遮了什么，按「哪一类、哪个名字、几次」计数（时间线摘要里的 `masked`），从不记值。一个无害的名字如果开始成片地抹掉时间线，会在这里表现为一个很大的数字。
**这个计数只能发现遮多了，发现不了遮少了**：没被遮的密钥不会出现在任何计数里。无害名单的风险恰恰在后一个方向——名单里的名字装着真密钥时，屏幕和计数都不会有任何提示。

**它保证不了的**：名字不像凭据、而控制台又不持有那个值的密钥，**照原样显示**。已知的这几类（都钉在 `tests/test_redaction.py` 的 `NOT_BY_NAME` 里）：
- 名字不说自己是凭据：`export X=<密钥>`、复数 `API_KEYS=<密钥>`（复数故意不算，`sort_keys`、`max_tokens` 是普通代码）；
- 根本没有名字：位置参数 `tool <密钥>`、`echo <密钥>`、单横线选项 `mysql -p<密钥>`、`sshpass -p <密钥>`，以及贴在任意文本中间的密钥；
- 请求头名既不是上面四个、也不带连字符：`curl -H 'apikey: <密钥>'`（独占一行的 `apikey: <密钥>` 按 YAML 写法遮）；
- 名字在无害名单里、且别的段没说秘密，无论它实际装的是什么：`cache_key=<密钥>`；
- 名字整个是「目录词 + `pwd`」：`OLD_PWD=<密钥>`；
- `--no-` 开头的选项一律当开关读，后面那个词不当它的值：`--no-verify-token <密钥>`。

**工具输出和 Agent 的文字。** 时间线还把工具回的整段文字、Agent 说的话和明文思考送上屏（`output`），过的是同样这几条规则，
外加两条：PEM 私钥块从 BEGIN 行到同名 END 行整块遮（END 之前断了就遮到末尾；只有 END 行没有 BEGIN 行的，从文本开头或上一个 END 行遮到它；证书、公钥不遮；计数在 `masked.key_blocks`）；发布方公开了形状的凭据（GitHub、AWS 访问密钥 ID、`sk-` 密钥、Hugging Face、Slack、Google API 密钥、GitLab、JWT）不管旁边有没有名字都整个遮，前缀一起遮（计数在 `masked.token_shapes`，按种类）。这一条命令和参数也过。
输出里常见、却照原样上屏的五族写法（最后一族只露后半截）——旁边没有名字（含 Agent 复述它读到的密钥）、名字和值之间是空格而不是 netrc 的写法、名字不带引号后跟冒号而不是一行一个、名字是凭据词的 YAML（裸 `key:`、`tls.key:` 一行一个也照原样）、名字里有点而最后一段不正好是凭据词，以及带点凭据名的值自己含「逗号 + 空白」时逗号后的那半截——
每族的例子和读它的界面默认折叠什么，写在 [活动时间线 · 送上屏的输出和文字里，什么仍然可见](ACTIVITY.md#送上屏的输出和文字里什么仍然可见)。

**地址。** 和凭据分开的一类，计数也分开（时间线摘要 `masked.addresses`，按「显示成了什么」计）。命令、参数、错误文字都过这一条：
- **站点自己的地址按值换名字。** 控制台读本机的站点配置（`multivac_rsi.site_profile.find_profiles`，git 忽略的那份），里面每个是地址的值——URL、`[user@]host[:port]`、逗号分隔列表里的每一项、镜像引用的仓库主机——在屏幕上显示成仓库里写它的那个占位：整个值显示成 `{site:NAME}`，值里面的主机显示成 `{site:NAME:host}`。路径、文件名不算地址。只按完整的词替换（`ctl.example.test.other` 不动）。一个只装着 `{site:…}` 的代理位置不再被遮成 `[REDACTED]`：看的人能知道是哪一个配置项。
- **私网、共享（CGNAT）、链路本地的 IPv4 一律遮。** 10/8、172.16/12、192.168/16、100.64/10、169.254/16 里的地址显示成 `[ADDRESS]`，**端口留着**（`[ADDRESS]:22` 仍然看得出是 ssh）。回环、`0.0.0.0` 不遮；前后紧挨着数字或点的不当地址（`1.10.0.0.1` 这种版本号整个不动）。
- **站点没声明的公网地址原样显示。** 平台分不出「本站自己的公网地址」和任何别的公网地址，遮所有 IPv4 又会误伤版本号和测试数据；要遮它，把它写进站点配置。
- **IPv6 地址和内部主机名不按形状遮。** 形状规则只认 IPv4；`*.svc`、`*.cluster.local` 和各家的内部域名没有可靠的形状，按形状遮会误伤代码里的普通名字。它们只有写进站点配置才按值遮。
- **站点配置的键名会显示在屏幕上**（`{site:NAME}` 的 `NAME`）。仓库里的配置用的键名本来就是公开的（在 `examples/sites/example.json` 里），但 `values` 可以起任意键名：别把主机名、人名或别的部署信息写进键名。
- 找不到站点配置时只做形状那一条，并在摘要里写明（`masked.site_addresses`：`loaded`、`none on this machine`、`profile missing`、`unreadable (…)`），不默默少遮。
- Monitor 本页的原始记录页不经过这一条（同上，Monitor 不用 `multivac_rsi.redaction`）。

## API

- `GET /api/runs`：运行概览、最新事件、资源观测与分数组。
- `GET /api/runs/{id}`：单运行观察投影。
- `GET /api/runs/{id}/steps`：该运行所在层级栈的改进阶梯（`points`含`best`/`improved`/`label`/`rationale`，另有`pending`、`layers`、`total_tokens`）；同一栈缓存20秒。没有分数时`status`为`no_scores`，栈内有多个各自评测的运行时为`ambiguous`。
- `GET /api/runs/{id}/sources`：允许读取的记录来源。
- `GET /api/runs/{id}/sources/{source}?after=0&limit=100`：JSONL增量读取；返回generation与下一字节游标，后续传入generation检测轮转。
- 原生归档同一路径不指定member时返回成员清单；指定`member=...&after=0`时分页读取原生JSONL，after为行号。

所有接口只读，错误不返回原始异常正文。任意其他UI可以消费同一API。
