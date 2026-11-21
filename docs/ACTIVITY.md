# 活动时间线：一次运行到底做了什么

控制台以前只能告诉你 Agent「调了工具」，说不出是哪个工具、带什么参数、工具回了什么、Agent 当时说了什么、用了多久、在循环的哪一步。
这些其实都记下来了，只是分散在四个地方，没有任何代码把它们读到一起：

| 来源 | 记的是什么 | 时间线里的 `kind` |
|---|---|---|
| 引擎自己的会话记录（`agent_process/native_trace/session_evidence.tar.gz`） | Agent 自己用的工具和工具回的话、Agent 说的话和明文的思考、每次模型回复用了多少令牌 | `tool`、`agent_text`、`model_turn` |
| `gate_audit.jsonl` | Agent 向平台要的操作，成没成 | `gate` |
| `ledger.jsonl` 里的 `session_cmd` | 平台在租约上代执行的命令 | `platform_cmd` |
| `monitor_trajectory.jsonl` + `loop/steps.jsonl` | 循环走到了哪一步、每步多久 | `loop_step` |

`rsiplat.activity.read_run(运行目录)` 把四样读出来，按时间排成一条线。它只读已经写下的文件，不启动任何东西，不写任何东西。

```bash
python -m rsiplat.activity <运行目录>                      # 摘要：各类多少行、哪些没读成、遮掉了什么
python -m rsiplat.activity <运行目录> --rows --kind tool   # 每行一个 JSON；工具输出和思考只给摘要
python -m rsiplat.activity <运行目录> --rows --show-output --show-thinking   # 连正文一起打印
python -m rsiplat.activity <运行根目录> --survey           # 把根目录下每个运行都读一遍，只报计数
```

`--survey` 回答的是测试套件答不了的问题：这些读取函数有没有在引擎**真正写下的**记录上跑过，哪些没读懂。
它按引擎报读了几份记录、几次调用配不上、哪些记录类型不认识；报「有读取函数、却没有任何一份真实记录走到」的引擎；
报每一个读不了的文件和原因。升级了某个引擎之后跑一遍，新格式会以「不认识的类型 N 条」的样子出现，而不是时间线悄悄变空。

## 一行长什么样

格式名 `multivac_rsi.activity.v1`。每一行的字段都一样，不知道的填 `null`：

| 字段 | 含义 |
|---|---|
| `seq` | 这次读取里的序号，按时间从 1 起 |
| `run` / `layer` / `generation` | 哪个运行；第几层（调用方知道才有）；第几代（记录放在 `generations/genN/` 下才有） |
| `kind` / `name` | 上表的六类之一；工具名、Gate 操作名、`session_cmd`、`reply` / `compaction`、`text` / `thinking`（`agent_text`）、循环操作名 |
| `who` / `engine` / `model` | 谁做的（`agent` / `model` / `platform` / 循环里的执行者）；哪个引擎；哪个模型 |
| `target` / `target_kind` | 这次动作对着什么：命令原文、文件路径、查询词……以及它是哪一种 |
| `input` | 工具的全部参数（JSON 文本），只在比 `target` 多说了东西时才有 |
| `started_at` / `ended_at` / `duration_s` | 起、止（UTC，毫秒）、秒数 |
| `status` / `exit_code` / `error` | `ok` / `failed` / `denied` / `open`（读到的范围内还没结束）/ `orphan`（有结果、没人发起）；退出码；出错时的头一段话 |
| `output` | 工具回的话（`tool`）或 Agent 说的话、明文思考（`agent_text`）：`{"text", "chars", "cut"}`；别的类、还没结束的调用是 `null`。`chars` 是原文长度，`cut` 说显示的是不是全文 |
| `tokens` | 只有 `model_turn` 有：`input`（没走缓存的输入）、`cached`、`cache_write`、`output`（含推理）、`reasoning`、`total` |
| `where` | 在循环的哪里：`round`、`position`、`step`、`attempt_id`，以及 **`how_known`** |
| `source` | 这一行是从哪个文件的第几行读出来的（存档里的还带成员名和调用号），可以原样查回去 |

## 四条不会破的规矩

**不显示凭据。** 命令和参数按原文显示——这正是目的——但先过 `rsiplat.redaction`：
按值去掉本进程手里的每个密钥，按名字去掉「名字说自己是凭据或网络代理」的那个位置上的值
（赋值、`--flag`、带引号的字段、请求头、URL 里的用户信息）。摘要里的 `masked` 只记「哪个名字、几次」，从不记值。
地址单列一类：本机站点配置里的地址显示成 `{site:NAME}` / `{site:NAME:host}`，私网、CGNAT、链路本地 IPv4 显示成 `[ADDRESS]`（端口留着），
计在 `masked.addresses`（每种行下面也有一份），不进 `by_name`；PEM 私钥块从 BEGIN 行到同名 END 行整块遮，计在 `masked.key_blocks`；公开形状的凭据整个遮，计在 `masked.token_shapes`（按种类：`github`、`jwt`……）；`masked.site_addresses` 说本机站点配置读到了没有。站点没声明的公网地址原样显示；IPv6 地址和内部主机名（`*.svc`、`*.cluster.local`、内部域名）不按形状遮，只有写进站点配置的才按值遮。
这个计数只能发现遮多了，发现不了遮少了：没被遮的密钥不会出现在任何计数里。判定规则和它保证不了的写法见 [Monitor 控制台 · 命令原文与脱敏](MONITOR_CONSOLE.md#命令原文与脱敏屏幕上的内容不能当作可以外传的)。

**不截半个被遮的密钥。** `output` 先整段脱敏，再截：不超过 4000 字照原样；超过的留头 3000、尾 1000，中间换成「… (N characters not shown) …」。
单条超过 100 万字的只读前 100 万字，显示头 3000 加「… (N more characters; too long to show its end) …」，不显示尾巴——读到的不是尾巴。
这只对规则遮得住的密钥成立：一个没被遮的裸密钥可能正好被截成两半，但它本来就整条可见，截断没有多露什么（见下一节）。
思考只在引擎给出明文时显示：codex 的 `encrypted_content` 从不读；引擎只留了个空壳的思考不出行，只在摘要的 `traces[].thinking_withheld` 里计数，不会出现一个空的「思考」占位。

**不编位置。** `where.how_known` 只有三个取值：`recorded`（平台记下来的）、`time_window`（按时间落在某个记下来的步里）、`unknown`。
今天只有循环步本身是 `recorded`；工具调用上没有任何地方记位置，所以最多是 `time_window`。界面可以画 `time_window`，但必须画得和 `recorded` 不一样。

**不藏读不了的。** 引擎没有读取函数、存档清单是别的格式、某行不是 JSON、读取函数没见过的记录类型——每一样都在摘要里按文件记数
（`unread`、`traces[].unrecognized`、`traces[].undecodable_lines`、`traces[].unpaired`）。时间线空着，永远不是「有东西被跳过了」的唯一信号。

## 送上屏的输出和文字里，什么仍然可见

`output` 把工具回的整段文字和 Agent 自己的话送上了屏，脱敏还是上面那几条，没有别的：

- **按值**只对**读时间线的这个进程自己持有**的值有效。控制台不是控制器，通常不持有运行的密钥，所以这一条对运行的密钥往往什么都不做。
- **按名字**只读**名字和值挨着**的位置。到不了没有名字的东西。
- **私钥块**按 BEGIN / END 标记整块遮（OpenSSH、RSA、EC、ENCRYPTED、PGP……；文本在 END 之前断了就遮到末尾）。证书和公钥不遮。
  END 行的标签和 BEGIN 行不同名时也遮到文本末尾，块后面的普通文字跟着看不到——宁可多遮。标记只认大写，小写的 `-----begin … private key-----` 不认。**只有 END 行、没有 BEGIN 行的半块**（`tail -n`、只打尾部的工具会留下这种形状）从文本开头、或从它前面的上一个 END 行起，遮到这个 END 行，END 行留着——和「有 BEGIN 没有 END 遮到末尾」对称，同样宁可多遮：半块前面的普通文字也一起看不到。证书、公钥的 END 行不触发。
- **公开形状的凭据**：发布方公开了「前缀 + 长度 + 字符集」的，不看名字，出现在哪儿都整个遮（前缀一起遮，所以按名字的规则把它当已遮过，只计一次）。
  - 每种的来源写在 `redaction.TOKEN_SHAPES` 旁边：GitHub（`ghp_`/`gho_`/`ghu_`/`ghs_`/`ghr_` + 36 位，`github_pat_`）、AWS 访问密钥 ID（`AKIA`/`ASIA` + 16 位）、`sk-` 密钥（OpenAI、Anthropic，后面至少 20 位且带数字）、Hugging Face（`hf_` + 至少 30 位、大小写都有）、Slack（`xoxb-` 等）、Google API 密钥（`AIza` + 35 位）、GitLab（`glpat-`）、JWT（三段 base64url，前两段以 `eyJ` 开头）。
  - 两边都要有边界（不能紧挨字母、数字、`_`、`-`），所以 `task-specific`、`risk-averse`、`hf_hub_download`、单独一段的 base64 JSON 都不动。
  - 已知会多遮的：以 `hf_` 开头、30 位以上、大小写混排、不带下划线的驼峰名字。已知会漏的：发布方改了格式；`sk-` 紧挨在别的词后面（`my-sk-…`）；只有 AWS 的访问密钥 ID 有形状，它配对的秘密访问密钥没有。
  - 本站的时间线上这些形状一处都没有（2026-11-21 量的，128276 个文字字段），所以它在本站遮掉的是零；价值在形状本身和合成用例。

下面四族照原样上屏，第⑤族只上屏后半截。2026-11-21 复审在 `7d9fff6b` 上用合成凭据量了 27 种写法，13 种原样上屏；其中两种是私钥块，本节所在的提交起被遮。旁边没有名字、但属于公开形状的（JWT、带发布方前缀的 token）自形状规则起也被遮。
每族一个例子钉在 `tests/test_redaction.py` 的 `STILL_SHOWN_IN_OUTPUT` 里，规则一变那条测试就红，本节也就得跟着改：

| 族 | 例子 | 为什么遮不到 |
|---|---|---|
| ① 旁边没有名字（且不是上面那几种公开形状） | 单独一行的裸 token、没名字的 base64 串、表格行 `\| API key \| <密钥> \|`；**Agent 在说话或思考里复述它读到的密钥**（「the key in that file is <密钥>」） | 没有名字可读 |
| ② 名字和值之间是空格，且不是 netrc 的写法 | 句子里的「the password <密钥>」；单独一行、文本里没有 `machine` 或 `login` 的 `passwd <密钥>` | 只认 netrc：`login <用户> password <值>`，或行首的 `password <值>`（小写，值要到行尾，且文本里另有 `machine` 或 `login`——全文任意位置出现就算，包括 `machine learning` 这种无关用法，所以这一条偏向多遮）；空格分隔的「名字 值」在散文里到处都是（「password rotation is due next month」） |
| ③ 名字不带引号、后面跟冒号，且不是一行一个、名字是凭据词的 YAML 写法 | 句子里的 `API key: <密钥>`、行内的 `{api_key: <密钥>}`、`.pgpass` 的 `host:port:db:user:<密钥>`；**一行一个也照原样的**：名字是光秃秃的 `key:`（Kubernetes secret 里最常见的字段名）、带点的 `tls.key:`、不像凭据词的 `privatekey:`、`keyfile:` | 不带引号的「名字: 值」只在像 YAML 那样独占一行、且名字是凭据词时遮（`kubectl get secret -o yaml` 的 `api_key: <base64>` 会遮）；名字不能是光秃秃的 `key`，也不能带点；请求头规则只认四个名字或带连字符的名字。`privatekey`、`keyfile`、裸 `key` 在四种写法下都照原样显示，是既有的洞 |
| ④ 名字里有点、且最后一段不正好是凭据词 | `app.db_password=<密钥>` | 带点的名字只在最后一段**正好**是 password、passwd、secret、token、api_key、access_key、private_key、credential(s) 之一时遮（`git config -l` 的 `user.password=`、Spring 的 `spring.datasource.password =` 会遮） |
| ⑤ 带点的凭据名，值本身含「逗号 + 空白」 | `app.password=hunter, 2<密钥后半>` 显示成 `app.password=[REDACTED], 2<密钥后半>` | 不带引号的值到「逗号 + 空白」为止，这样 `app.user=me, app.token=<值>, app.host=h` 才切得对；值里不跟空白的逗号算值的一部分（`app.password=hunter,2…` 整个遮）。密钥自己带「逗号 + 空格」时只遮到逗号前，是剩下的已知缺口 |

所以：

- **工具输出是最可能整块带出凭据文件的地方**（`cat ~/.netrc`、`env`、`kubectl get secret`）。读它的界面默认只显示摘要——成败、耗时、多少字、截没截——要看正文得显式要。
  `python -m rsiplat.activity --rows` 默认把工具输出和思考的 `output.text` 换成 `null` 并标 `"folded": true`，加 `--show-output` / `--show-thinking` 才打印正文。
  失败的调用另有 `error` 字段，是结果的头 300 字，折叠时照样打印：失败的输出头一段仍然在屏上；而这一段可能带着凭据——服务把密钥回显在 401 正文里是一种，shell 把裸 token 当命令名报错是另一种。
- **Agent 说的话默认显示**：它就是这次运行的对话。但它会复述读到的东西，表 ① 的最后一个例子说的就是这个。
- **已知会多遮的：元组赋值里带点的凭据名。** `self.base_url, self.api_key = base_url, api_key` 显示成 `self.base_url, self.api_key = [REDACTED], api_key`，`masked` 里 `SELF.API_KEY` 记一次。元组赋值和逗号列表里的「`名字=密钥`」在文本上是同一个东西——`first, cfg.password=<密钥>, last` 连 `ast.parse` 都读成元组赋值——任何只看文本的豁免都会让后者的密钥原样上屏，所以宁可多遮一个变量名。
- 一行上出现 `[REDACTED]` 不代表这一行干净；`masked` 的计数只能发现遮多了，发现不了遮少了。
- 不按「高熵长串」的形状遮：它会抹掉 sha256 摘要、UUID 和 base64 夹具，和不遮所有 IPv4 是同一个理由。只按发布方公开的前缀遮，前缀是发布方的标记、不是普通的词。

## 新引擎怎么接进来

每个引擎的会话记录格式都不一样，所以读取函数跟着引擎走，和 `native_trace_export` 写在同一个类上：

```python
class MyHarness(CliHarnessGlue):
    native_trace_export = True
    native_activity = "my_package.activity:my_engine"   # module:function
```

函数拿到 `(records, trace)`：`records` 逐条给出 `(行号, 记录)`，`trace` 是 `rsiplat.activity.native.Trace`。它只管说自己**看到了什么**：

```python
def my_engine(records, trace):
    for line, record in records:
        if record["type"] == "call":
            trace.call(record["id"], record["tool"], record["args"], at_seconds, line)
        elif record["type"] == "result":
            trace.result(record["id"], at_seconds, line, ok=not record["failed"], error=record.get("text"),
                         output=record.get("text"))      # 工具回的全文，截断和脱敏由平台做
        elif record["type"] in ("say", "think"):
            trace.said(native.TEXT if record["type"] == "say" else native.THINKING, record["text"], at_seconds, line)
        elif record["type"] == "reply":
            trace.turn(ended=at_seconds, line=line, model=record["model"], counts=native.tokens(...))
        elif record["type"] in QUIET:      # 认识、但不是动作
            pass
        else:
            trace.unrecognized(record["type"])   # 不认识的要说出来，不要默默跳过
```

配对、脱敏、行格式、排序都是平台的事。`tests/test_activity.py` 里有一条测试把三个集合钉在一起：
导出会话记录的引擎、声明了读取函数的引擎、在测试里有真实形状夹具的引擎。加一个引擎而没配齐，这条测试会挂。

## 推断的环节：按规则判断，和记录分开放

记录只说 Agent 跑了什么，不说那一次工具调用是在**观察**（收集信息）、**改动**（改它在做的东西或工作文件）还是**实验**（运行它、跑测试或评测、提交这样的运行）。
`read_run` 用一张规则表（action-block 第 3 版，`rsiplat.activity.block_rules`）逐次判断；判不出就写「未知」（`unknown`），不猜，也不退回别的规则。

**和记录分开。** 判断不写进任何一行。`read_run` 的回答在 `rows` 旁边多一段 `inferred`，格式名 `multivac_rsi.activity.inferred.v1`：

| 字段 | 含义 |
|---|---|
| `calls` | 每次工具调用一条：`seq`、`inferred: true`、`block`（`observe` / `change` / `experiment` / `unknown`）、`rule`（作出判断的规则号）、`rule_version`、`engine` |
| `rule_version` | `action-block/3@<规则文件 sha256 前 8 位>+<取数文件 sha256 前 8 位>` |
| `engines` | 每个引擎开没开：`{"on": true}`，或 `{"on": false, "why": 原因}` |
| `reliability` | 规则上线前那次核对的数（下面「核对的依据」）；只在规则就是核对过的那一版时出现 |
| `labels` | 界面用的标签原文 |

`calls` 里的 `seq` **只在同一次 `read_run` 的回答里**对得上行：每次读取都重新编号，一次读取的推断不能拿去配另一次读取的行。
开、关推断，`rows` 一个字节都不差（`read_run(..., infer=False)`，命令行 `--no-inferred`）；`summary.inferred` 只计数：推断了几次、几次未知、哪些有调用的引擎关着。
命令行 `--inferred` 逐行打印推断条目。界面上，记录下来的环节（`loop_step` 行、`how_known = recorded`）和推断的环节必须画得不一样。

**规则读什么。** 工具名、`target`、`input`（按 JSON 读成对象，读不成就当空对象）、`output.text`（只有不带输入的 `write_stdin` 才读）——和核对时读的一样，形状也固定在核对时：命令和参数最多 4000 字，输出留头 3000、尾 1000（`rsiplat.activity.block_inputs`）。
以后显示上限调大调小，规则读到的仍是这个形状，答案不跟着变。脱敏规则一变，规则读到的文字就可能变；所以动脱敏或读取函数的改动，合并前要在真实运行上把规则答案逐行重比一次。

**什么时候开。** 核对过的是五个引擎：claude-code、codex、dsh、opencode、pi。认的是行的 `engine` 字段——核对时抽样按的也是这个字段；别的引擎一律关（`not measured`）。
规则文件和取数文件的字节 sha256 记在 `rsiplat.activity.inferred.MEASURED` 里，进程里只算一次：任一文件和核对时不同，五个引擎全关，原因是规则表在核对之后改过、要重新核对；
源文件读不到（只装了 `.pyc`、装在 zip 里），也全关，原因是读不到规则源文件、无法核对版本。规则文件与核对时冻结的那份只差一处 docstring，测试把它改回去后逐字节比对冻结版的 sha256。

**核对的依据（2026-11-21）。** 从当时全部记录下来的运行里，每个引擎随机抽 150 次工具调用，共 750 次。两个标注者（同一个标注模型，彼此独立）按同一份书面口径各标一遍，看到的只有调用本身、结果开头和 Agent 前一句话，看不到规则的答案。
750 次里有 150 次（整三份）被安全机制拦下、没有标注，这部分不是随机缺失；其余 600 次两遍都标了，两遍只在 3 次上不一致。

在规则给了块、两遍又一致为某个块的调用上，按各引擎在全部调用里的占比加权，规则的块与标注不同的比例是 3.2%，95% 区间 1.5%–6.7%：点估计低于事先定的 5%，区间上端高于 5%。
权重主要来自 dsh（61.7%）和 codex（27.0%）。claude-code 单看是 5/93 = 5.4%，区间到 12%；它能开，依据的是事先定的每引擎线（点估计不超过 10%），它的区间上端连这条线也跨过了。

| 引擎 | 规则给了块、与标注一致 | 两遍一致为块、规则却判未知 |
|---|---|---|
| claude-code | 88 / 93 | 23.1% |
| codex | 86 / 88 | 11.1% |
| dsh | 86 / 89 | 27.0% |
| opencode | 90 / 91 | 21.6% |
| pi | 76 / 76 | 33.9% |

约四分之一的调用是未知：600 次里 160 次（约 27%）。这是设计：判不准就说未知。

**这些数说明不了的。**
- 比的是与标注模型在同一口径下的一致程度，不是对错。两遍高度一致只说明标注稳定，不说明标注对。
- 被拦下的 150 次里规则给了块的有 98 次；若这些全算错，不加权的错块率会到 109/535 = 20.4%。这是上界，不是估计。
- 第 3 版比前一版更常说「未知」，错块率降下来，有一部分是因为少给了块，不只是判得更准。
- 只核对过这五个引擎、当时这批运行。新引擎、新的任务、新的命令写法，都没有数。

## 现在还没有的

- **运行进行中的新鲜度。** 会话存档在会话结束时才写，中途的快照最快 5 分钟一份，所以时间线目前说的是「已经存档的部分」。
- **位置。** 只有配置了循环的运行才有循环步；由 Agent 自己决定顺序的运行，所有行的位置都是 `unknown`。
- **codex 和 Claude Code 的模型回复没有起始时刻。** 这两个引擎的记录只在回复写下时留一个时刻，`model_turn` 行的 `started_at` 是 `null`、`duration_s` 也就没有（五个验收运行上实测：codex 0/281、Claude Code 0/75 有起始时刻；dsh、pi、opencode 全部有）。不要拿它们和另三个引擎比回复耗时。
- **Gate 操作的耗时和参数。** 审计文件只记一个时刻和 `has_argv`，没有耗时，也没有参数原文。
- **评测侧主机自己的账本**（`evaluator_host/ledger.jsonl`）和子代理内部的工具调用，还没读。
