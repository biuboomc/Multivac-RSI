# 活动时间线：一次运行到底做了什么

控制台以前只能告诉你 Agent「调了工具」，说不出是哪个工具、带什么参数、工具回了什么、Agent 当时说了什么、用了多久、在循环的哪一步。
这些其实都记下来了，只是分散在四个地方，没有任何代码把它们读到一起：

| 来源 | 记的是什么 | 时间线里的 `kind` |
|---|---|---|
| 引擎自己的会话记录（`agent_process/native_trace/session_evidence.tar.gz`） | Agent 自己用的工具和工具回的话、Agent 说的话和明文的思考、每次模型回复用了多少令牌 | `tool`、`agent_text`、`model_turn` |
| `gate_audit.jsonl` | Agent 向平台要的操作，成没成 | `gate` |
| `ledger.jsonl` 里的 `session_cmd` | 平台在租约上代执行的命令 | `platform_cmd` |
| `monitor_trajectory.jsonl` + `loop/steps.jsonl` | 循环走到了哪一步、每步多久 | `loop_step` |

`multivac_rsi.activity.read_run(运行目录)` 把四样读出来，按时间排成一条线。它只读已经写下的文件，不启动任何东西，不写任何东西。

```bash
python -m multivac_rsi.activity <运行目录>                      # 摘要：各类多少行、哪些没读成、遮掉了什么
python -m multivac_rsi.activity <运行目录> --rows --kind tool   # 每行一个 JSON；工具输出和思考只给摘要
python -m multivac_rsi.activity <运行目录> --rows --show-output --show-thinking   # 连正文一起打印
python -m multivac_rsi.activity <运行根目录> --survey           # 把根目录下每个运行都读一遍，只报计数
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
| `outcome` / `outcome_word` | 只有 `gate` 和 `loop_step` 行有：写入方记下的结果（六个取值之一，见下文[「失败」和「没有 / 在等 / 被停止」](#失败和没有--在等--被停止一套口径)），和界面显示的那个词；改动之前写的记录没有 `outcome`，词按下文的回退规则给 |
| `output` | 工具回的话（`tool`）或 Agent 说的话、明文思考（`agent_text`）：`{"text", "chars", "cut"}`；别的类、还没结束的调用是 `null`。`chars` 是原文长度，`cut` 说显示的是不是全文 |
| `tokens` | 只有 `model_turn` 有：`input`（没走缓存的输入）、`cached`、`cache_write`、`output`（含推理）、`reasoning`、`total` |
| `where` | 在循环的哪里：`round`、`position`、`step`、`attempt_id`，以及 **`how_known`** |
| `source` | 这一行是从哪个文件的第几行读出来的（存档里的还带成员名和调用号），可以原样查回去 |

## 四条不会破的规矩

**不显示凭据。** 命令和参数按原文显示——这正是目的——但先过 `multivac_rsi.redaction`：
按值去掉本进程手里的每个密钥，按名字去掉「名字说自己是凭据或网络代理」的那个位置上的值
（赋值、`--flag`、带引号的字段、请求头、URL 里的用户信息）。摘要里的 `masked` 只记「哪个名字、几次」，从不记值。
地址单列一类：本机站点配置里的地址显示成 `{site:NAME}` / `{site:NAME:host}`，私网、CGNAT、链路本地 IPv4 显示成 `[ADDRESS]`（端口留着），
计在 `masked.addresses`（每种行下面也有一份），不进 `by_name`；PEM 私钥块从 BEGIN 行到同名 END 行整块遮，计在 `masked.key_blocks`；公开形状的凭据整个遮，计在 `masked.token_shapes`（按种类：`github`、`jwt`……）；`masked.site_addresses` 说本机站点配置读到了没有。站点没声明的公网地址原样显示；IPv6 地址和内部主机名（`*.svc`、`*.cluster.local`、内部域名）不按形状遮，只有写进站点配置的才按值遮。
这个计数只能发现遮多了，发现不了遮少了：没被遮的密钥不会出现在任何计数里。判定规则和它保证不了的写法见 [Monitor 控制台 · 命令原文与脱敏](MONITOR_CONSOLE.md#命令原文与脱敏屏幕上的内容不能当作可以外传的)。

**不截半个被遮的密钥。** `output` 先整段脱敏，再截：不超过 4000 字照原样；超过的留头 3000、尾 1000，中间换成「… (N characters not shown) …」。
单条超过 100 万字的只读前 100 万字，显示头 3000 加「… (N more characters; too long to show its end) …」，不显示尾巴——读到的不是尾巴。
这只对规则遮得住的密钥成立：一个没被遮的裸密钥可能正好被截成两半，但它本来就整条可见，截断没有多露什么（见下一节）。
思考只在引擎给出明文时显示：codex 的 `encrypted_content` 从不读；引擎只留了个空壳的思考不出行，只在摘要的 `traces[].thinking_withheld` 里计数，不会出现一个空的「思考」占位。

**不编位置。** `where.how_known` 只有四个取值：`recorded`（平台记下来的）、`time_window`（按时间落在某个记下来的步里）、`defined`（Gate 操作，按定义归块，见下文[Gate 操作的环节](#gate-操作的环节按定义)）、`unknown`。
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
  `python -m multivac_rsi.activity --rows` 默认把工具输出和思考的 `output.text` 换成 `null` 并标 `"folded": true`，加 `--show-output` / `--show-thinking` 才打印正文。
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

函数拿到 `(records, trace)`：`records` 逐条给出 `(行号, 记录)`，`trace` 是 `multivac_rsi.activity.native.Trace`。它只管说自己**看到了什么**：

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
`read_run` 用一张规则表（action-block 第 3 版，`multivac_rsi.activity.block_rules`）逐次判断；判不出就写「未知」（`unknown`），不猜，也不退回别的规则。
规则上线前抽样核对过，核对了什么、数字和它说明不了的，见下一节[推断上线前核对了什么](#推断上线前核对了什么)。

**和记录分开。** 判断不写进任何一行。`read_run` 的回答在 `rows` 旁边多一段 `inferred`，格式名 `multivac_rsi.activity.inferred.v1`：

| 字段 | 含义 |
|---|---|
| `calls` | 每次工具调用一条，恰好六个字段：`seq`、`inferred: true`、`block`（`observe` / `change` / `experiment` / `unknown`）、`rule`（作出判断的规则号）、`rule_version`、`engine` |
| `rule_version` | `action-block/3@<规则文件 sha256 前 8 位>+<取数文件 sha256 前 8 位>` |
| `engines` | 每个引擎开没开：`{"on": true}`，或 `{"on": false, "why": 原因}`。API（`read_run`、`/api/activity`）给全表；`python -m multivac_rsi.activity` 的摘要只列本次运行有工具调用的引擎（`inferred.shown`），否则只用过 dsh 的运行也会印出五个 on |
| `labels` | 界面用的话：推断条目和「未知」的标签；有推断时，还有按**这一次读取**的计数写成的整体一句和每引擎一句（「这次运行里 N 次调用中 M 次未推断」） |
| `reliability` | 核对时的原始计数（测量编号、规则版本、各引擎的抽样框大小、D1、错块数、一致为块的调用数、其中判未知的数）；只给计数，不给算好的比例；只在规则就是核对过的那一版时出现 |

`calls` 里的 `seq` **只在同一次 `read_run` 的回答里**对得上行：每次读取都重新编号，一次读取的推断不能拿去配另一次读取的行。
开、关推断，`rows` 一个字节都不差（`read_run(..., infer=False)`，命令行 `--no-inferred`）；`summary.inferred` 只计数：推断了几次、几次未知、哪些有调用的引擎关着。
命令行 `--inferred` 逐行打印推断条目。界面上，记录下来的环节（`loop_step` 行、`how_known = recorded`）和推断的环节必须画得不一样。

**规则号不是固定清单。** 多数规则号是规则表里写死的词（`no-rule`、`python-file`、`inline:reads`、`poll:body`……），但有三种里有一段取自记录行：
`tool:<工具名>`（调用的工具名，只在它是规则表认得的工具时）、`skipped:<命令词>`（命令的第一个词，只在它是规则表里的简单命令时）、`platform:<两个词>`（平台命令行的子命令，只在规则表里有时）。
`outrank:` 可以加在另一个规则号前面，还可以叠几层。取自行的那一段来自已经脱敏的文本，而且只在落进规则表的词表时才出现；即便如此，输出时规则号仍转成可打印 ASCII，超过 120 字截断。

**规则读什么。** 工具名、`target`、`input`（按 JSON 读成对象，读不成就当空对象）、`output.text`（只有不带输入的 `write_stdin` 才读）——和核对时读的一样，形状也固定在核对时：命令和参数最多 4000 字，输出留头 3000、尾 1000（`multivac_rsi.activity.block_inputs`）。
显示上限调大调小，规则读到的仍是这个形状：显示上限和它不同时，`read_run` 另按这个形状脱敏一份只给规则看，这份不出现在任何输出里，它遮掉的东西也不计进 `masked`。

**什么时候开。** 核对过的是五个引擎：claude-code、codex、dsh、opencode、pi（它们被核对的程度不一样，见下一节）。认的是行的 `engine` 字段——核对时抽样按的也是这个字段；别的引擎一律关（`not measured`）。
此外，进程里第一次推断时查一次、记住结果，三样任一不符就五个引擎全关，条目一条也不出：
- 规则文件 `block_rules.py`、取数文件 `block_inputs.py`、金丝雀文件 `block_canary.py` 各自的字节 sha256，任一与 `multivac_rsi.activity.inferred.MEASURED` 里记的不同 → 原因里写出改过的是哪个文件、要重新核对。规则文件与核对时冻结的那份只差一处 docstring，测试把它改回去后逐字节比对冻结版的 sha256。
- 源文件读不到（只装了 `.pyc`、装在 zip 里）→ 原因是读不到规则源文件、无法核对版本。
- **输入金丝雀**不符 → 原因是输入管线在规则核对之后改过。金丝雀是 `block_canary.py` 里十一次造出来的调用（里面的密钥都是编的），和它们走完整条链——读成行、脱敏、截断、取数——之后应得的文字。
  其中九次各走到一族脱敏（按值、`NAME=value`、请求头、参数里的字段名、带点号的名字、公开形状的凭据、netrc、一行一条的 YAML、站点值），两次钉住两处截断（命令 4000 字；输出头 3000、尾 1000）。
  站点值那一次给的是一个编的、不是地址形状的值，守的是站点值在链上怎么被换成 `{site:NAME}`；站点档里哪些值算作地址（`multivac_rsi.redaction.site_addresses`）不归金丝雀管，由它自己的测试管。
  改了脱敏、截断或读取函数，只要改到这些写法，测试里就会红，线上推断也会关。

**一条无论怎么实现都在的限制。** sha256 把这三个文件绑在一个**记下来的**测量编号上，不是绑在一次**真的跑过的**测量上。有人改了规则又顺手改了 `MEASURED` 里的 sha，绑定照样通过，没有东西能分出「重新测过」和「手改了 sha」。
所以：`block_rules.py` 或 `block_inputs.py` 的 sha 变了，提交要么带一次新样本上的测量，要么**同时**带两样：
- 被绑定定义逐字节未变的比对输出。被绑定的是规则表的全部内容，以及取数文件的 `arguments`、`call_inputs` 和三个上限；文件顶层只许有这些，测试钉着。
- 在干净的这个提交上跑出的重比证据：`drift_rows: 0`、`tree_dirty: no`、`tree_sha` 是这个提交。它要在这个提交之后才跑得出来，所以放在紧跟着的下一个提交的 `docs/evidence/` 里。

两样缺任一就不合并，由评审核：重比只说明已记录的运行里规则的输入没变，逐字节比对只说明代码没变，哪一样都替不了另一样。
`block_canary.py` 有自己的 sha，它的更新走下面金丝雀的手续；这样更新期望值只动它一个的 sha，不会把同一提交里对取数或截断的改动一起放过。

**金丝雀响了以后怎么办。**
1. 先把引起金丝雀不符的那个改动提交。然后在存着全部真实运行的主机上，对这个提交跑核对时留下的重比脚本（`rerun.sh`；它要读真实运行，所以和核对记录放在一起，不在仓库里）。它逐行比较「抽样时的读取代码」和「这棵树的读取代码」给规则的输入，写出一个只有计数和 sha 的文件（工作树有未提交的改动时它拒绝写）；第 2 行是 `drift_rows: N`（输入变了的行数），第 3 行是 `tree_sha: <它比的那个提交>`。
2. `drift_rows` 是 0：真实运行里没有一次调用的输入变了，变的只是金丝雀覆盖的写法。这时才可以更新 `block_canary.py` 里的 `CANARY_EXPECTED`（只有 `block_canary.py` 的 sha 随之变，`MEASURED` 里它那一项一并更新；同一个提交不改 `block_inputs.py` 和 `block_rules.py`），同一个提交把那个输出文件放进 `docs/evidence/`。
   评审读这个文件里的两件事：`drift_rows` 是 0，`tree_sha` 是这个提交的父提交。任一不符或缺了，不合并。
3. `drift_rows` 不是 0：规则读到的东西真的变了，核对的数字不再适用。不改期望值；推断保持关着，直到在新样本上重新测量。

测试里另有几条不读期望值的断言：金丝雀渲染后不出现任何一个编的密钥和编的站点值，普通的 `--verbose` 还在，截断的长度对得上，每族脱敏都被走到。脱敏真被改坏时，把新的输出粘进期望值也过不了这几条。

这三个文件里还留着**改名前的包名**（哪个名字见[迁移页](MIGRATION_MULTIVAC_RSI.md)）：`block_rules.py`
的 `PLATFORM_CLI` 把它和 `multivac-rsi` 并列（记录在案的那些运行敲的就是那个旧命令），另外几处
在 docstring 的交叉引用里。改名那一刀特意没有碰它们：运行时比的是这三个文件的字节 sha256，改一个
字节就会让所有引擎都退回「不推断」，直到有人重新测一遍。所以这里的旧拼写是**有意的不一致**，由
`tests/test_one_cut_rename.py` 的 `MEASURED_SOURCES` 按处数钉住；真要改这三个文件，先重新测量、
再改 `inferred.py` 里登记的 sha。

## 推断上线前核对了什么

**怎么核对的（2026-11-21）。** 从当时全部记录下来的运行里，每个引擎随机抽 150 次工具调用，共 750 次。两个标注者按同一份书面口径各标一遍；两个都是**同一个标注模型**，彼此独立，看到的只有调用本身、结果开头和 Agent 前一句话，看不到规则的答案。
750 次里有 150 次（整三份）被安全机制拦下、没有标注，也没有重发——这部分**不是随机缺失**。其余 600 次两遍都标了，两遍只在 3 次上不一致。
下面所有的数，量的都是规则与这个标注模型在同一口径下的判断一致到什么程度，**不是对错的度量**；两遍高度一致只说明标注稳定，不说明标注对。

**三道门，都过了；但都不厚。**
- **第 1 道，错块率 ≤ 5%。** 在规则给了块、两遍标注又一致的调用上（D1；两遍一致的也可以是「三个块都不是」，那样规则给的块算错，这份数据里没有这种调用），按各引擎在全部调用里的占比加权，规则的块与标注不同的比例是 3.2%，95% 区间 1.5%–6.7%：点估计在线下，区间上端在线上。权重主要来自 dsh（61.7%）和 codex（27.0%）。
  claude-code 单看是 5/93 = 5.4%，高于总量那条 5% 的线，区间到 12.0%；它能开，依据的是事先定的每引擎线（D1 至少 40、错块率点估计不超过 10%），它的区间上端连 10% 也跨过了。
- **第 2 道，两遍一致为块的调用里被规则判未知的 ≤ 40%。** 加权 22.8%，95% 区间 18.0%–28.4%（不加权 136/573）。
- **第 1 道和第 2 道要当一笔交易读。** 在同一批 573 次一致为块的调用上，比起前一版规则，第 3 版的错块率从 7.9% 降到 2.5%，未知从 10.3% 升到 23.7%：准确是拿多留的未知换来的。约四分之一的调用不推断，是这个设计的结果（600 次里 160 次未知）。
- **第 3 道，收窄要修掉的错块够多、扔掉的对块够少。** 全部行上修掉 13、扔掉 8；不算只因交接规则变未知的行，修掉 6、扔掉 1。过了，但这是由个位数的行决定的，量的是这个样本，不是这条规则。

**五个引擎不是同等被核对的。** 每个引擎自己的计数：

| 引擎 | 抽样框（次） | 规则给了块且与标注一致 | 两遍一致为块、规则判未知 |
|---|---|---|---|
| dsh | 18590 | 86 of 89 | 33 of 122 |
| codex | 8140 | 86 of 88 | 11 of 99 |
| claude-code | 2980 | 88 of 93 | 28 of 121 |
| pi | 280 | 76 of 76 | 39 of 115 |
| opencode | 156 | 90 of 91 | 25 of 116 |

pi 没有错块，但它被判未知的也最多（约三分之一）；codex 被判未知的最少（约九分之一）。

**这些数说明不了的。**
- 被拦下的 150 次里规则给了块的有 98 次；若这些全算错，不加权的错块率会到 109/535 = 20.4%。这是上界，不是估计。
- 命令长于 4000 字被截断的调用，进入第 1 道的只有 3 次：说不出截断对结果有没有影响。
- **写平台交接文件的调用，规则一律标未知。** 核对样本里这类调用 14 次，两遍标注 14 次全一致；其中 7 次同一条命令里还改了别的文件（笔记和实质文件），标注为改动——约一半其实还做了别的事，界面上却显示未知。这是已知代价：要收窄就是新的规则版本，需要自己的新样本测量。
- 只核对过这五个引擎、当时那批运行。新引擎、新的任务、新的命令写法，都没有数。

## Gate 操作的环节：按定义

一行 `gate` 记的是 Agent 向平台要了什么（`gate_audit.jsonl`）。这一次调用本身是记录下来的；它属于观察、改动还是实验，不靠猜命令行，而是由操作是什么决定的。
所以 gate 行的位置是 `how_known: "defined"`：画实线，悬停提示和终端标注写「platform operation · by definition」。它不是 `recorded`：没配置循环的运行，它在环上的位置仍然不是平台记下来的。
配置了循环、而这一行落在某个记下来的步里时，照旧按时间配成 `time_window`。

三种 `how_known` 各是什么：

| `how_known` | 位置从哪来 | 画法 |
|---|---|---|
| `recorded` | 运行配置了循环，平台记下了这一步在哪 | 实线 |
| `defined` | Gate 操作，按定义归块（`multivac_rsi.activity.gate_places`） | 实线，标「by definition」 |
| `inferred` | 工具调用，规则按调用形状推断（推断段，不写进行里） | 虚线，标「inferred」 |

**操作的全集只列一处。** Gate 回答的 68 个操作名列在 `multivac_rsi.gate_ops`，Gate 的派发和各个按前缀转发的模块都从这里取名字。
每个操作在 `gate_places` 里恰好有一种归属：照抄冻结规则表 `block_rules.PLATFORM`（25 个，环节在运行时从那张表读，这里不再写一遍）、单独定义（19 个，逐条写理由）、或者没有环节（24 个，逐条写理由）。拿不准的一律没有环节。
测试（`tests/test_gate_ops.py`、`tests/test_gate_places.py`）的全集从 Gate 的派发源码和各转发模块枚举，不从映射表自己枚举；照抄的部分用平台命令行自己的解析把 `PLATFORM` 的键换算成它实际发出的操作名，不手写对照表。

**被拒的操作。** `eval.observe`、`eval.score`、`eval.final_submit`、`heval` 和 `heval.*` 只有 Host 能用，Gate 对 Agent 一律拒绝。被拒的调用什么都没做，所以不画块；行的 `status` 是 `denied`，界面显示「refused」加 Gate 写进审计记录的拒绝原文（含 Host-only），不另写一份理由。
`lease exec` 的环节按它里面跑的命令定，由推断规则在 Agent 的那次工具调用上判断，gate 行本身不画块。

### 已知

- **`PLATFORM` 里四条对不上任何命令：** `train start`、`infer start`（命令行已改用 `submit`）、`lease status`（命令是 `lease state`）、`lease list`（没有这个命令）。冻结文件不改；测试换算时把它们列出来，只报告，不判红。`train.submit`、`infer.submit` 按定义归实验，`lease.state` 按定义归观察，和这几条死条目的本意一致。
- **规则下次重新测量时一并处理的清单：**
  1. 上面四条死条目；
  2. `v3:handoff` 范围过宽：凡写交接文件的调用一律变未知（`notes/infer-round3-report-20261121.md:241`）。

## 「失败」和「没有 / 在等 / 被停止」：一套口径

轨迹事件（`monitor_trajectory.jsonl`）和 Gate 审计（`gate_audit.jsonl`）原来只有一个布尔 `ok`，读的人把 `ok: false` 一律当成失败。
现在写入方在写下这条记录的时候，用同一个分类函数（`multivac_rsi.event_outcome.classify`）判断结果，存成 `outcome`，放在 `ok` 旁边；`ok` 原样保留。
读的一方（网页、终端、`runs` 列表、值守）只读存下来的 `outcome`，不在读的时候再分类一次——读时现场补出来的就不是写入方当时知道的了。

| `outcome` | 含义 | 界面上的词 | 例子 |
|---|---|---|---|
| `ok` | 做成了 | done | 评测出分 |
| `failed` | 尝试了，但因为错误没做成，原因在系统或这次操作本身 | failed（Gate 拒绝 Host 专用操作时是 refused，后接 Gate 的原话） | 异常、非零退出、上游 5xx、拒答、各类 `*_error` 停止 |
| `none` | 要的东西还不存在，或者本来就不会有 | not yet | `no eval result in this session`；没配置的部分（错误码 `not_configured`，例如单层运行里的 `layer.describe`、没有配置循环时的 `loop.describe`） |
| `waiting` | 事情在进行，调用在它完成之前返回了 | waiting | `eval.wait` 超时返回（`observation_timed_out`）、`last_result` 的 status 是 pending |
| `stopped` | 有意结束：操作者停止，或者到了预先设定的上限 | stopped (operator) / stopped (limit) | `controller_stop`、`operator_stop`、`controller_signal`；`max_turns`、`session_time`、`wall_time`、`budget_exhausted`、`process_timeout`、`plateau`（空转上限用尽且该上限声明 `on_exhausted: end`；默认 `escalate` 从不以空转结束，见 `multivac_rsi.idle_boundary`） |
| `skipped` | 可选的步骤没有做，或者没有东西可做 | not kept (optional) | `mode: optional` 的证据从未产生（没有写过保留回执） |

**边界（值守和外部读者按这一条读）：**
- `mode: required` 的证据没有保留，仍然是 `failed`。
- `mode: optional` 的证据，只有在「产生了，但取回或校验出错」时才是 `failed`；单纯「从未产生」是 `skipped`。
- 会话结束（`agent_session_end`）记成 `ok: false` 时，按 `stop_reason` 分类；会话可能写下的每一个停止名在 `event_outcome.STOP_OUTCOMES` 里都有一类，测试从写入方（runner、会话包装、控制器）枚举这些名字，不从这张表自己枚举。

- 有的事件把 `ok` 当提示旗用，不是结果：今天知道的只有 `agent_iteration_budget`（运行收窄了任务包声明的迭代预算时记 `ok: false`）。这类事件列在 `event_outcome.NOTICE_EVENTS`，没有 `outcome`。别的事件 `ok: false` 而上面几条都对不上时，默认是 `failed`。

**旧运行。** 改动之前写的记录没有 `outcome`。界面退回按 `ok` 显示：`ok: true` 显示 done；`ok: false` 显示「unclassified (old record)」加原来的 `error` / `reason` 原文，不显示成失败，也不在读取时现场套分类函数去补。

界面上的词只在 `event_outcome.WORDS` 一处；活动行带着 `outcome_word`，网页和终端显示的是同一个词。

## 给一直开着的页面：按稳定编号只取变化（`multivac_rsi.activity.feed`）

`seq` 只在一次读取里有效：新来的行可能排在中间，后面的 `seq` 全都会挪；同一个调用在快照里是 `open`，下一份快照或最终归档里已经结束。所以页面不能按「`seq` 大于 N 的行」去取。

- **稳定编号 `id`。** 由行的来源推出：`(位置, member, 行号, kind, name, call_id)`，取 sha1 的前 16 位。位置就是源文件；会话轨迹取它归档所在的目录，所以快照和最终归档算同一个位置。2026-11-21 在主机上全部已记录的运行（204,675 行）上实测：没有两行共用一个编号。
- **整读，再按编号做差。** 运行的源文件（各个轨迹目录里的两种归档和流的 `manifest.json`、`gate_audit.jsonl`、`ledger.jsonl`、`monitor_trajectory.jsonl`、`loop/steps.jsonl`）大小或修改时间一变，就整个重新 `read_run` 一遍，和上一代按编号比较，代数加 1。不另写增量读取器：页面上的内容任何时候都等于对同一批文件的一次 `read_run`，脱敏、截断、推断都只有一份。最大的运行整读一次约 2.9 秒。
- **只在后台读。** 网页控制台里一个后台线程负责读；请求只拿当前结果，从不在请求里读文件。还没读完第一遍时回答 `pending: true`。10 分钟没人问的运行不再读。
- **运行列表也只在后台读。** `/api/runs`、总览、`/api/desk`、`/api/storage` 共用的那份运行列表，由控制台自己的一个线程来读：有请求问过、而且离上一遍已经超过 1.5 秒，才读下一遍；请求只拿上一遍的结果，最多旧 1.5 秒再加一遍的时间。没人问的控制台什么都不读。写操作（回收、起停、作答）回答之前照旧先读一遍。2026-11-22 在主机上实测（401 个运行）：读一遍从 4–5 秒降到约 2.3 秒——日志缓存以前满 256 条就整个清空，而一遍要 714 条，所以从来没命中过；总览请求的中位数从 6.7 秒降到 0.2 秒，切回标签页后总览出来的时间从 6.5 秒降到 0.2 秒。
- **读失败不清空。** 总览读失败（比如 30 秒没回答）时，页面留着上一次的卡片，并写明 `not updated: … — showing the last answer`。以前是把整块清空，读起来像「没有在跑的运行」。总览请求同一时间只发一个；切回标签页时，总览和运行列表一起发，不再排在列表后面。
- **行和 `read_run` 的行只差两处：** 去掉 `seq`（编号代替它）；工具输出和思考折叠成只剩长度，和 `python -m multivac_rsi.activity` 默认打印的一样。Agent 说的话照常给出。推断段原样给出，只是每条调用的 `seq` 换成了那一行的编号。

接口是 `GET /api/activity/<运行>?since=<代数>[&child=<子运行 id>]`。`since=0` 给全部，用于第一次打开和回放；这个全量回答可以原样存成文件拿去回放。运行名和子运行 id 只和实际存在的运行、子运行比对，从不拿请求里的文字拼路径。

页面按这个顺序应用一次回答：

1. `full` 为真：清空手里的，`rows_upsert` 就是全部行，按顺序。
2. 删掉 `removed` 里的编号。
3. `rows_upsert` 里每一项：编号已有的，**在原位置替换**——调用结束了是同一行变了，不会多出一行；编号是新的，接在末尾。它的推断是 `inferred[编号]`，没有就是没有推断。
4. 有 `order` 就按它重排。只有新行插在中间时才发；顺序以服务端为准，因为没有自己时间的行在 `read_run` 里沿用前一行的时间，页面自己排不出来。

一个会话的最终归档替换快照时，这个会话的每一行都会原位重发一次：行的 `source` 写着它是从哪个归档读出来的，这个名字变了。编号和行数都不变。

## turn 还没结束时：流式块（`multivac_rsi.runner.live_stream`、`multivac_rsi.live_pull`）

在这之前，一个 turn 进行中什么都到不了主机：快照只在 turn 之间写（`after_turn`），存档在会话结束时写。现在会话旁边多了一条只给界面用的流。

- **worker 一侧。** 会话期间一个计时线程，每 `agent.evidence.live_stream_interval_s` 秒（默认 20，`0` 关掉，否则 5–300 的整数）读一次每个来源新增的部分。只读完整的记录：最后一行还没写到换行的，留到下一次。新增的记录走和会话存档**同一个**脱敏函数（`runner.trace_evidence.redact_records`，存档导出也改成调它），写成 `.rsi/stream/<seq>.jsonl.gz`，再整体替换回执 `.rsi/stream/receipt.json`（先写块，再换回执）。
- **按行脱敏的前提。** 来源都是 JSONL，一条记录恰好一行；JSON 字符串里的换行是转义的 `\n`，所以任何值——PEM 密钥也一样——都不会跨行，块的边界只落在两行之间，切不开一个密钥。只有反转义之后才看得见的已知凭据（原始字节里替换不掉），存档会拒绝整份导出；流式这边丢掉这一块并计数（`dropped`），流继续。写块之前，在要写下的字节上再查一遍「已知凭据值不得出现」，查到也丢掉这一块：带凭据的块从不落盘。丢掉的块不占序号，回执里的序号照样一个接一个、没有空号：主机把空号读作「worker 删掉了还没拉的块」（`behind`），而丢块不是那回事。所以丢一块之后流照常往下走，丢了几块记在会话报告的 `live_stream.dropped`；一个来源的第一块被丢了，下一块仍然是 `reset`。
- **超过块上限（4 MB）的一条记录不切开**，换成一行 `{"stream_truncated": true, "bytes": N, "sha256": ...}`：截断点不可能落在密钥中间。读取时这一行不进任何读取器，只在会话的读取摘要里计数（`too_large_for_live`）；这条记录等存档到了才有。
- **哪些引擎有流。** dsh 和 pi。dsh 读的是事件文件 `.rsi/harness_trajectory.jsonl`：dsh 胶水现在在每条事件到达时就写一行（SDK 的 `on_notification`，过滤条件和 SDK 自己的 `collect()` 一样），turn 结束时把本 turn 的部分和旧写法应写的字节比对，不一样就截回 turn 开始处、按旧写法重写——最终文件和以前逐字节相同。没有返回的 turn（到了 deadline，或出错）截回 turn 开始处，和旧写法一样什么都不留。四个数进会话报告和 `agent_session_end` 的 `harness_events_rewrites`，零也写：重写的 turn 数 `turns_rewritten`、截回的 turn 数 `turns_abandoned`（没返回的都算，不管是什么停的）、其中被会话时限停下的 `turns_at_deadline`（所以不会比 `turns_abandoned` 大）、回调吞掉的异常数 `callback_errors`。所以一个所有 turn 都撞上 deadline 的会话读出来就是那样，不会看上去「一切正常」。dsh 一个会话通常就一个 turn，被 `agent.timeout_s` 截断时读作 `turns_abandoned: 1`、`turns_at_deadline: 1`——那个 1 是时限，不是放弃了一次重写。活动命令的摘要（`session_ends`，每条带 `said`）、终端控制台「what it did」下面、网页对话下面都直接写成「1 turn cut at the session time limit」。`turns_at_deadline` 出现之前的报告没有这个键：读作「没记」，写成「did not return (whether the session time limit stopped it was not recorded)」，从不读作 0。dsh 自己的 `session.v3.jsonl.zstd` 是压缩流，不能按偏移读，不送。SDK 的事件就是这个文件里的记录本身（iea37-uiverify-202611220610 实测：596 条全部逐字节相同，工具调用次序一致），所以读取 dsh 的流时把每条 `sdk_event` 的 `data` 交给 dsh 的读取器。pi 直接按偏移读它的会话文件。pi 边跑边追加会话文件，这一点在真实租约上量过（11-23，单层 CPU 运行，一个 turn）：租约里每 5 秒查一次大小，这个 turn 里文件变了 33 次（8 分钟，15.7 KB → 249 KB）；turn 结束之前，主机从流里已经拉到 14 块，字节数和租约里文件最后的大小相同。opencode 的轨迹只能整份 `opencode export`，不送。codex、Claude Code 现在不送，但它们的文件确实是边跑边写的，在真实租约上各量过一次（11-23，单层 CPU 运行，各一个 turn，每 5 秒查一次大小）：codex 的 `rollout-*.jsonl` 在一个 turn 里变了 123 次（16 分钟，到 862 KB），Claude Code 的会话 `.jsonl` 变了 50 次（16 分钟，127 KB → 793 KB）。所以给它们加流是有用的，留到以后的一批；这两次量的只是文件在长，不是页面上看得见。
- **来源变短**（dsh 对账截回了，或文件被换掉）：从头重读，这一块标 `reset`，读取方丢掉这个来源手里的内容重来。每个 runner 进程送的每个来源的第一块也是 `reset`。
- **主机一侧，一律当不可信数据**——`.rsi/` 在 Agent 的工作目录里，Agent 的工具写得到（这一点对 `.rsi/harness_trajectory.jsonl` 今天就成立，已记为审计的输入）。块名由主机按 `seq` 拼，不取回执里的文字；`seq` 必须严格递增；`lstat` 不是普通文件（例如链接）就拒；校验回执里声明的 sha256；解压按上限分段进行，超了立刻停，不先整块读进内存。每次拉取至多 8 块、解压后合计 16 MB；每个会话至多 2,000 块、256 MB。回执里每块声明的大小（`bytes`）只用来决定这一块要不要在本次拉取里开始，一块实际能解压出多少，以本次拉取和本会话各自还剩的预算为限：回执是 Agent 写得到的，谎报的大小换不来更多。一块没有声明大小，就算校验失败；声明的大小超过整次拉取的预算，就算超限。每条记录必须是 JSON 对象，不得含已知凭据值。
- **停下来。** 超限（`limit`）、校验失败（`verification`）、落后太多以至 worker 已删掉还没拉的块（`behind`）：这个会话的流不再拉，会话照常进行，结束时的存档照常取；会话结束时轨迹里记 `activity_stream_stopped`（带 `reason`）。停了以后两个控制台都写「live stream stopped (limit)」之类（终端在「what it did」下，web 在对话流的说明行里；`activity.live_stopped_text`），否则停了的流看上去只是安静。worker 没有写流（旧版本）就是没有流，不算停，什么也不记。
- **拉到的内容放在哪里。** `<native_trace>/session_evidence_live/`：每个来源一个文件，外加一份格式和存档相同的 `manifest.json`，多一段 `live`（拉到第几块、多少字节、为什么停）。`manifest.json` 每次拉取最后换，所以读取方不会看到没有清单的成员。
- **读哪一份。** 一个会话只读一份，从不合并：有最终存档读存档；没有就读还在拉的流；流停了读最新的快照；都没有才读停了的流。流还在拉时不和快照来回换，因为对 dsh 两者给记录编的行号不同（流读事件文件，快照读运行时自己的会话文件），来回换会让每一行每次都换一个编号。存档到了以后，整体替换流读出来的行。
- **dsh 在 turn 进行中，页面读的是一份 Agent 改得了的文件。** 没有流的时候，会话进行中页面读的是 `after_turn` 快照里 dsh 运行时自己的会话文件；那个文件在共享盘上是 `root:root 700`，主机账号读不了，Agent 也写不到。有了流，dsh 在 turn 进行中页面读的是流送来的事件文件 `.rsi/harness_trajectory.jsonl`，它在 Agent 的工作目录里，Agent 的工具改得了。所以这一批把 turn 进行中页面的来源，从一份 Agent 写不到的文件，换成了一份它写得到的文件：Agent 可以让页面在 turn 进行中显示它没做过的事，或者不显示它做过的事。补救只在事后：存档到了以后整体替换流读出的行，并且和存档比对计数（见下面「流和存档对不上」）。这是显示期的事，不是证据：评分、`self_distill`、留存的轨迹都不读流。
- **行从哪里来。** 读自轨迹的行，`source.via` 是 `stream` 或 `archive`。界面上不另加标记。
- **流和存档对不上。** 存档到了以后，主机把流读出的行和存档读出的行逐条比较：工具调用按调用 id、模型回复按回复 id、Agent 说的话按先后对上，比较规则读的那几样（工具、命令或目标、参数、输出）、文字和状态。流里还开着、存档里已结束的调用是正常差异，不比。其余任何不一致，轨迹里记 `activity_stream_mismatch`，带 `{rows_compared, mismatched}`——这是「有人动过流」的信号，正常应当一次也没有。`mismatched` 只从流这一侧看：流里有、存档里没有或不一样才算；流**少送**了的行（Agent 把自己的某次调用从事件文件里抹掉）它看不见，而少送恰恰是动流最省事的办法。所以旁边再记存档这一侧：`rows_archived`（存档读出的行数）和 `not_streamed`（存档里有、流里没有同名的行的数）。这个差额只显示，不判红，不记 `activity_stream_mismatch`：dsh 的存档读的是运行时自己的会话文件，本来就是流读的事件文件的超集，有差额是常态；但流被少送时，也正是在这里显出来。两个数的名字只对工具调用和模型回复准确：Agent 说的话没有 id，按先后序号配对，所以流里中途少送一条，之后的每一条都会错位，记成 `mismatched`，而不是 `not_streamed`——照样抓得到，还更严，只是数不是名字说的那个意思。比较结果（四个数）同时写进 `agent_process/report.json` 的 `live_stream_host`。
- **流不是证据。** 不进存档，不参与评分，不进 `self_distill`。会话结束时的导出、`after_turn` 快照、`snapshot_is_prefix_of_session` 那一套都没变。
- **两个周期两个键。** `stream_interval_s`（默认 300）仍然只管 `after_turn` 快照的最小间隔；`live_stream_interval_s` 管流。后者由主机放在单独的环境变量 `RSI_AGENT_LIVE_STREAM_S` 里交给 runner，而不放进 `RSI_AGENT_EVIDENCE_CONFIG`：旧版本的 runner 见到那里有不认识的键会拒绝启动，见到不认识的环境变量则不理。不想要流的运行用 `examples/config_fragments/agent_live_stream_off.json`。
- **界面目标（dsh 在真实租约上量过一次）。** 设计目标是：默认配置下，一行写下以后一分钟以内出现在页面上。算式：worker 一个周期 20 秒 + 主机拉取一个周期 20 秒 + 对话流一次轮询 3 秒 + 主机整读一次（最大的运行约 2.9 秒，见上面「整读」一条）≈ 46 秒，再加每次拉取的固定耗时。这个耗时主机现在会记下来：manifest 的 `live` 里有 `pulls`、`pull_s_median`、`pull_s_p90`、`pull_s_max`，按单调时钟，从取回执算到最后一块验完落地，只留最近 512 次；会话结束时再写一次，所以没拿到块的最后几次也在里面。只有一次的时候三个数都是它，一次都没有时都是 None。这几个数只描述传输，不是证据，也不进任何哈希。旧 manifest 没有这几个键，读作「没量」，不读作 0。真实租约上量过一次（11-22，dsh，单层 CPU 运行，默认 20 秒，一个约 55 分钟的会话）：142 次拉取，中位 1.80 秒、p90 3.89 秒、最长 5.60 秒；控制台 API 上，流送来的 241 行从写下到第一次出现，中位 22.8 秒、p90 37.6 秒、最长 43.9 秒，都在一分钟以内（这量的是 API，不含浏览器画出来的时间）。pi 那次（11-23）拉取 22 次，中位 2.81 秒、p90 4.19 秒、最长 5.24 秒。所以链路一环都没动；也不会去把默认周期调大，那只会让链路更长。
- **会话收尾。** 收尾时先停流的拉取线程，再写最后一次 manifest，再停快照的拉取线程。两条线程各至多等 30 秒，写 manifest 前至多再等 5 秒（`live_pull.CLOSE_WAIT_S`），最坏 65 秒都在会话收尾的路径上，只在传输挂住时才会出现，没有在真实租约上量过。等不到的那次拉取不会被杀掉，但从收尾开始，它什么都不再落地，也不再写 manifest。等过了 5 秒，收尾就不写 manifest，留下的是上一次完整拉取写的那份；那次挂住的拉取在被挂住之前落下的块，可能不在这份 manifest 里——反正存档到了会整体替换。最尖的一种：挂住的那次拉取正好是要以 `verification` 停流的那一次（也就是「有人动过流」的那一次），那么 `stopped` 进不了 manifest，`activity_stream_stopped` 也不会记。丢的是**通知**，不是**发现**：没通过校验的那块本来就没落盘，而存档到了以后 `compare_live` 照样拿已落盘的全部去比对。一次块都没落下的会话，收尾时不写 manifest：一份空的流会挡在快照前面。

## 现在还没有的

- **opencode、codex、Claude Code 在 turn 进行中的新鲜度。** 这三个引擎没有流（见上一节；codex、Claude Code 的文件量过是边跑边写的，加流留到以后），它们的时间线说的仍是「已经存档的部分」：会话存档在会话结束时才写，中途的快照最快 5 分钟一份。
- **位置。** 只有配置了循环的运行才有循环步；由 Agent 自己决定顺序的运行，所有行的位置都是 `unknown`。
- **codex 和 Claude Code 的模型回复没有起始时刻。** 这两个引擎的记录只在回复写下时留一个时刻，`model_turn` 行的 `started_at` 是 `null`、`duration_s` 也就没有（五个验收运行上实测：codex 0/281、Claude Code 0/75 有起始时刻；dsh、pi、opencode 全部有）。不要拿它们和另三个引擎比回复耗时。
- **Gate 操作的耗时和参数。** 审计文件只记一个时刻和 `has_argv`，没有耗时，也没有参数原文。
- **评测侧主机自己的账本**（`evaluator_host/ledger.jsonl`）和子代理内部的工具调用，还没读。
