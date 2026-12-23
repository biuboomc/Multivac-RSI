# 交付状态：各契约里有多少库，以及其余的卡在哪

更新：2026-11-04。本文只写量过的数字，每个数字都指向它的证据。
目标与验收标准见[平台总目标](PLATFORM_DELIVERY_GOAL.md)；
逐库状态见[库支持矩阵](LIBRARY_SUPPORT.md)。

## 一、各契约里适配的库的数量

2026-11-10 新增：`swebench` 的评分路径有了适配器（`multivac_rsi_evals_frameworks.swebench:SwebenchAdapter`，在默认评测注册表里以 `swebench` 之名登记），所以运行配置现在可以按名字选它。它只适配**评分**：产生日志要容器，那是运行的工作；把日志变成数字是这个库的工作。标准答案（FAIL_TO_PASS / PASS_TO_PASS）只从数据集或指定的本地副本来，**绝不从候选来**——否则候选在给自己判分。

"适配"指**有平台适配器代码、运行配置可以按名字选它**——也就是状态落在
`adapter_unverified` / `smoke_verified` / `implemented` 三者之一
（`multivac_rsi.library_catalog.CLAIMS_CODE`，`tests/test_library_catalog.py`
强制这三种状态的 entrypoint 必须真的能解析）。

| 契约 | 有适配器 | 该契约登记的库 |
| --- | --- | --- |
| 训练 | **13** | 13 |
| 推理 | **10** | 10 |
| 评测 | **22** | 23 |
| 性能（走评测契约） | **2** | 2 |
| 合计 | **47** | 48 |

训练是全部 13 个 `implemented`（`llamafactory`、`ms_swift`、`trl`、`axolotl`、`unsloth`、`verl`、`dare`、`openrlhf`、`roll`、`slime`、`nemo_rl`、`megatron_lm`、`litgpt`），推理与在线服务是全部 10 个 `implemented`（`vllm_batch`、`sglang`、`lmdeploy`、`mlx_lm`、`tgi`、`llama_cpp`、`tensorrt_llm`、`ollama`、`triton_server`、`ray_serve`），性能那两个是 `genai_perf` 和 `guidellm`（它们走的是评测契约，被测对象是那次部署本身，不是判分端点），评测是 10 个 `implemented`（`aar_sycophancy`、`ai4ai_formal`、`checked_plan_harness`、`godel_host_eval`、`harbor`、`layer`、`posttrain_aime2025`、`rsibench_gpqa_heval`、`solver_checker`、`vlmevalkit`）加 12 个 `smoke_verified`（`browsergym`、`deepeval`、`evalscope`、`inspect_ai`、`lighteval`、`lm_eval_harness`、`lmms_eval`、`opencompass`、`promptfoo`、`ragas`、`swebench`、`tau_bench`）。

`ms_swift`、`sglang`、`lmdeploy` 这三个是 2026-11-02 写的，当天都对真模型跑过了：
同一份 Qwen3-4B-Instruct-2507（8,060,896,487 字节，sha256 `2c2a34fc`）、一块 H200、
平台自己的 lease / 受限传输 / exec / 释放路径。两个推理适配器各 8 条用例、146 个 prompt token，
completion token 分别是 144 和 155，八个答案全对；`ms_swift` 六步、收回了
`checkpoint-6` 里一个 5,898,240 参数的 rank-8 LoRA。回执在 `artifacts/adapter-smoke/`，
所以三项现在都是 `smoke_verified`。（这段原来写的是「一次都没有对真模型跑过，因为 GPU job
没能被调度」——那是 2026-11-02 当天早些时候的实情，调度问题后来查清了：
那三次 job 是 `gpu=0` 提到了 GPU 池，而 GPU 池不收 `gpu=0`。）

`trl` 是 2026-11-04 写的。到这一跑之前它量了三次，而第三次才是原因，前两次的结论都更大：
先是 2026-10-31 那个从 python:3.12-slim 派生的镜像被拒在
`cannot resolve physical worker interpreter`，而那个基座里 openssh 一个包都没有，看起来就是
这个；然后同一个 CPU 池上一个**有** openssh 的、GPU 基座派生的镜像被拒在同一段解析的前一步；
最后量出来的是：rjob 后端里 `namespace` 和 `ssh_namespace` 是独立的，而这个站点档案的
`rjob_ssh_namespace` 不是 CPU 池的 namespace，所以往 CPU 池提 job、按站点 namespace 寻址
pod，那条 ssh 连不上。换到 GPU 池之后同一个镜像走通了。记下来是因为前两个结论各自都像是答案，
而其中一个（「`prepare` 建出来的镜像没法 lease」）会把十二个 CPU 镜像一起判错。

同一天另外五个训练库拿到了镜像（`megatron_lm`、`litgpt`、`verl`、`openrlhf`、`unsloth`，
digest 和探到的版本见
[`evidence/2026-11-04-training-images-pushed.json`](evidence/2026-11-04-training-images-pushed.json)），
所以它们从 `library_locked` 走到了 `image_prepared`，仍然都还差一个适配器。
其中 `megatron_lm`、`litgpt`、`verl` 三项的重解析复现了 2026-10-31 那份锁自己的
`requirements_sha256`，`openrlhf` 和 `unsloth` 没有：轮子数一样（16 和 17），哈希不同，
说明有钉死的依赖在这两周里动过，而 2026-10-31 的 wheelhouse 没留下来，所以说不出是哪一个。

`deepeval` 是同一天写的第四个，当时是 `adapter_unverified`：有代码、运行配置能按名字选它、
契约校验走通了（29 个测试），但没有对判分端点跑过，而且缺的不是代码：
那 66 个 wheel 是 cp312 的，这台控制机只有 Python 3.10。2026-11-04 补上了这一跑，
所以它现在是 `smoke_verified`。缺的那一步正是"在哪里跑"：
`CommandEvaluationAdapter.score` 把评测器当本地子进程启动，所以**必须是适配器自己的进程**
进到镜像里去，而不是把一个 worker 发出去——一次 CPU lease（`gpu=0`、4 CPU）、
deepeval 4.3.2 镜像、Python 3.12.14，23.7 秒 exit 0，job
`adpsmoke-deepeval-20261104-115903-11aa49`。走的是运行配置自己那条路
（`default_evaluation_registry()` 然后 `evaluation_adapter_from_config`），判分模型是配置里那个
推理型端点、`max_tokens` 给到 8192。两条用例——一条答到点子上、一条没有——
`AnswerRelevancyMetric` 给出 1.0 和 0.0，各带理由，和 10-31 那次库锁手跑出来的区分一致。
它不说明的事：一个指标、两条用例，证明的是适配器能驱动这个库和这个判分模型，
不是量过任何一个 benchmark。回执在 `artifacts/adapter-smoke/deepeval.json`。
**这个形状是可复用的**：`evalscope`、`lighteval`、`opencompass`、`ragas`、`tau_bench`
的真实结果同样是对着一个 OpenAI 兼容端点量出来的，所以它们要的也是同一种便宜的 CPU lease，
不是 GPU（见[库支持矩阵](LIBRARY_SUPPORT.md)）。

`lmms_eval` 是 2026-11-04 写的第五个，当天就跑成了，是 `smoke_verified`：
代码在 `multivac_rsi_evals_frameworks.lmms_eval:LmmsEvalAdapter`，运行配置能按名字选它，
35 个测试用一个放在 worker `PYTHONPATH` 上的 stub 覆盖了它的契约。
它**不是**文本 harness 那个桥的子类，因为 lmms-eval 0.7.4 的命令行有五处不一样是要命的，
每一处都是从 wheel 里读出来的而不是继承来的：`--model_args`／`--gen_kwargs` 是逗号分隔的
`key=value` 而不是 JSON；`--apply_chat_template` 是 `store_true`、不收模板名；
没有 `--samples`；聚合结果落在 `<output_path>/<model_name_sanitized>/<datetime>_results.json`，
两段都是库自己取的名，所以文本 harness 用的 `results*.json` 在这里一个都匹配不到。
在一块 H200 上对真库跑过，**把库锁自己那个数字一模一样地复现了**：
AI2D test 3088 题里的 40 题，exact_match 0.825、stderr 0.0608，41.2 秒 exit 0，job
`adpsmoke-lmms-eval-20261104-124140-ef93a9`。库锁那次是手敲 CLI，这次走的是
`default_evaluation_registry()` 加 `evaluation_adapter_from_config`，分数是从 lmms-eval
自己的聚合结果文件里读出来的，不是这边算的。资产得先取回来——库锁用的那份后来被回收了——
两个 AI2D 分片回来是 62,292,686 和 77,173,738 字节，和库锁记下的一致，所以是同一份数据。

**三个缺陷是这一跑才找出来的**，契约测试一个都找不到，因为 stub 既不 import 任务也不加载
checkpoint。最便宜的那个是一次 `gpu=0` 探针在动卡之前抓到的：`qwen2_5_vl` 的 `__init__`
最后一行是 `assert kwargs == {}`，所以 `model_args` 每个键都必须是它自己声明过的，
而 `dtype` 不是。第一块 H200 花在一个路径上：拷出来的任务记的是构建机看到的分片路径、
不是 lease 看到的，于是库在它自己的 dataset 下载里深处挂掉，报的是
`tenacity.RetryError[... FileNotFoundError]`，一个路径都不提。第三个在适配器自己身上：
任务源摘要本来是对 `include_path` 底下所有东西做的，但 lmms-eval 正是从那里 import 任务的
`utils.py`，于是 CPython 在跑的过程中往那个目录里写了 `__pycache__`，适配器就把自己启动的这一跑
当成任务源漂移给拒了——而它并没有漂移。现在 `task_source_digest()` 只对人写的文件做摘要、
跳过字节码。

它不说明的事：3088 题里的 40 题、wheel 带的 58 个任务组里的 1 个，而且库是走出口代理装的、
不是从哈希锁定的 wheelhouse——离线哈希锁定那一步是库锁早就证过的。

`ragas` 是第六个，也是 2026-11-04 当天跑成的，**第一次就过**——因为 lease 的形状在
`deepeval` 那里已经定下来了，这个桥就是照着那个形状写的。一次 CPU lease（`gpu=0`、4 CPU）、
Python 3.12.14，16.8 秒 exit 0，job `adpsmoke-ragas-20261104-130455-5afef8`，
把库锁自己那一对数复现了：有依据的回答 1.0、编造了日期和城市的回答 0.0。

**它和 `deepeval` 的关系值得写清楚**，因为这是"同一种形状能复用"的第一个证据。
`deepeval` 三条拒绝里有两条原样搬过来了：target 里出现 `api_key` 直接拒（target 会被写进
run 目录），以及 threshold 加判分模型的 `model`/`base_url`/`provider` 都进协议指纹
（挪 threshold 就挪了哪些答案算通过，而且一个判分模型给的分不是另一个给的分）。
**第三条反过来了**，这是两个桥唯一真正的契约差异：`deepeval` 把"还需要检索上下文"的指标
当成另一种输入契约拒掉，而对 `Faithfulness` 来说那个契约**就是**这个指标——
所以 `retrieved_contexts` 是必填而不是被拒，一条没有非空上下文的 case 会被拒，
因为对着空气算出来的 faithfulness 不是分数。case 的形状是
`{id, user_input, response, retrieved_contexts}`。

两件从 wheel 里读出来、没有照着 sibling 猜的事：`Faithfulness.ascore` 是协程、没有同步入口，
所以 worker 用 `asyncio.run` 驱动它、读 `MetricResult.value`；判分模型是
`ragas.llms.base.llm_factory(model, provider=..., client=AsyncOpenAI(...))` 建的。
还有一件在怪分数之前该知道的事：判分模型必须能产出结构化输出，因为 `Faithfulness`
会把回答拆成原子陈述再对每条做 NLI——做不到的模型是在库里面挂掉，不是分数难看。
`langchain-community` 读回来是 0.3.31，这个 pin 是要命的：到 0.4.2 装是能装上的，
然后 `import ragas.evaluation` 就在 `langchain_community.chat_models.vertexai` 上
`ModuleNotFoundError`——worker 自己那道依赖检查就是用来抓镜像漂移的。

它不说明的事：一个指标、两条 case，而且没有跑任何需要 embedding 的指标，
因为配置里那个端点还没有被要求提供 embedding 模型。

`evalscope` 是 2026-11-04 的第八个，`smoke_verified`，但它是**到目前为止唯一一个改了库锁结论**的：
库锁给这同一个 1.14.1 记的 `eval_type` 是 `server`，而 1.14.1 根本没有这个值。
`evalscope.constants.EvalType` 的端点成员叫 `openai_api`，报错里会把十二个合法值全列出来——
库锁说"1.14.1 会大声拒绝一个错值并且把对的那个说出来"这件事是对的，这次就是靠这个报错找回来的，
错的是它记下的那个值。lease 的形状和 `deepeval` 一样（`gpu=0`、4 CPU、evalscope 1.14.1 镜像、
Python 3.12.14，5.3 秒 exit 0，job `adpsmoke-evalscope-20261104-134027-9643da`），
三条 `general_qa` 对配置里那个端点真跑了，拿到的是**库自己在 `primary_metric_identity` 里
指名的那个指标**，Rouge-L recall，读数 0.3333。

这一跑还抓出适配器自己的两个缺陷，都已经修掉，48 个测试里有专门的用例守着：

一是**十三个指标塌成一个**。`schema_version: 2` 的报告是自己声明结构的
（`metrics[].identity`、下面的 `categories[].subsets[]`、以及一个
`primary_metric_identity`），而一份 `general_qa` 报告里有十三个指标的
`identity.name` 只有 `bleu` 和 `rouge` 两种，差别全在 `identity.dimensions` 上。
第一版适配器是泛泛地遍历报告、按它找到的 `name` 做 key，于是十三个全落到
`general_qa.example` 这一个 key 上，谁最后被写进去谁就成了分数——它当时报的 0.4667
是 Rouge-L F1，纯属巧合。改成按声明的结构读、用完整 identity 给每个指标命名之后，
那一个 key 变成 18 个，headline 也变成库自己指名的那个指标。

二是**一个干净的 0.0 其实是没算出来**。`general_qa` 的 BLEU 是走 NLTK 的，
而 NLTK 的 `punkt_tab` 是第一次用的时候才去下载。在离线镜像里这个查找每条都抛异常；
evalscope 把异常记在每条样本的 `metric_errors` 里、给这条样本判零，
聚合出来就是一个干净的 `0.0`，报告里**没有任何东西**能把它和"模型真考了零分"区分开。
现在适配器会去读逐样本的 reviews，把库记了错的指标从 metrics 里拿掉、
连出错条数一起记到 `metadata.metric_errors`。辅助指标这样挂掉就记下来、这一跑照样算分；
**主指标**这样挂掉就直接拒绝，因为那时候根本没有分数。所以这份回执里是 18 个指标、没有 bleu。

key 也和 `deepeval` 那条路不一样，值得单记一句：evalscope 那个 openai 兼容 model 写的是
`api_key or os.environ.get('EVALSCOPE_API_KEY')`，看着有环境变量这条路，
但 `TaskConfig.api_key` 默认是 `SecretStr('EMPTY')`，`get_secret_value` 出来是真值字符串
`"EMPTY"`，`or` 被它赢掉，环境变量那条路在默认情况下是死的。
把 `--api-key` 传成**空值**才会把它重新打开。所以这个桥总是传一个空的 `--api-key`、
再从配置指名的那个变量把 `EVALSCOPE_API_KEY` 导进子进程环境：
key 从来不是一个 argv 元素、从来不在写到 run 目录里的 target 里，
而 target 里出现 `api_key` 会被直接拒掉。回执在 `artifacts/adapter-smoke/evalscope.json`。

它不说明的事：三条 case 是噪声不是测量——同一份配置早一次跑在同样三道题上读到的是 0.6667，
因为那个端点是个推理模型在答开放题、而 Rouge 量的是它的用词。
这一跑证明的是适配器能驱动这个库、能把库自己的指标取出来，不是这个数稳定。
evalscope 自带的 benchmark 目录一个都没碰，judged benchmark 是直接拒绝的，
`use_cache` 也是（它拿上一次的输出目录回放、不问模型，那样跑出来的数没有测任何东西）。

**适配器的数量不再受"必须是已安装发行包"限制。** 2026-10-31 起一条选择项除了名字
还可以说它的代码在哪，包括任务包自带的 `.py` 文件或目录（见[插件引用](PLUGIN_REFERENCES.md)）。
`tests/test_packaged_adapters.py` 用三个契约各自的真实校验证明了这一点：
任务包自带的 trainer 和 inferencer 能被按名字选中并通过契约校验，
缺一个契约方法会被拒绝，自带插件也可以顶替一个内置名字。
所以**三个契约接受的适配器数量没有上限**，上面的 31 是"已经写好的数量"——其中 30 个到了 implemented 或 smoke_verified，1 个还停在 adapter_unverified。

`vlmevalkit` 是另一种结果，值得单独说：**适配器写完了、48 个测试过了，但它没有被驱动过，
所以是 `adapter_unverified` 而不是 `smoke_verified`。** 这条行原来记的拦路虎是判分模型
（"用它给 MMBench 判分需要一个判分模型，而这个依赖平台还没决定要不要接"），
2026-11-04 这个决定做了：用一个能连上的 OpenAI 兼容判分模型，接受 LLM 判出来的 MMBench 数，
判分模型进协议指纹（因为判分模型决定这个数——库自己的
`judge_util.warn_if_judge_model_changed` 就是专门为这件事警告的）。适配器实现的正是这个，
所以**记下来的那个理由已经不拦路了**。

真正拦路的是另一回事：**基础设施，不是判分模型。** 这是评测里唯一一个没有推过镜像的库
（10-31 推的 17 个里没有它），而且除了镜像，当初那次锁跑用到的东西在存储上一样都没留下——
73 个锁好的 wheel、`requirements.lock`、Qwen2.5-VL-3B-Instruct 权重、MMBench 的 TSV，
以及 job `libgpu-vlmevalkit-20261101-172322` 存下来的预测，全都没有。
留下来的只有源码树 `source/code/vlmevalkit-e6fcedaf` 和两个锁的**输入**配置。
所以真跑一次的代价是：过 egress 代理重新解锁、建并推一个镜像、
经 mihomo 中继重新拉约 7GB 权重（平台代理到不了 huggingface.co）、再从镜像站拿 TSV，
然后一次 GPU lease。是一天的量级，不是一小时，而且是这十一行里唯一要 GPU 的一行。

适配器里还钉死了两件库自己的行为，都有测试守着。一是 `exact_matching` 直接拒绝：
在 MCQ 上它按设计写一张空的准确率表（库锁量到的是 18 字节、只有表头的 `acc.csv`，
因为 300 条预测里只有 3 条是光秃秃一个选项字母），没有任何回退能从里面救出一个数——
它不是"同一个分数的便宜走法"，它是"没有分数"。二是**判分模型连不上会静默退化成同一张空表**：
`evaluate_heuristic` 建好判分模型后查 `model.working()`，false 就 `warnings.warn` 一下、
把 `model` 设成 `None`，然后这一跑照样 exit 0；更糟的是 `name_str` 是在回退**之前**算的，
所以产物文件名还是那个压根没跑过的判分模型。桥是从库自己那句警告里读出来并拒绝的，
同时也拒绝没有数据行的准确率表。

顺带记一句可复用的：`run.py` 收 `--mode eval` 和 `--reuse`，所以**对已有预测重新判分根本不需要 GPU**。
要是当初那次的预测还在，这一行就是一次便宜的 CPU lease。预测没留下，这条捷径就用不上了——
如果以后有人接这一行，这是第一件该试的事。

`opencompass` 和 `tau_bench` 是 2026-11-04 的第九、第十个，都 `smoke_verified`，
而且两个都**把库锁自己的数字一模一样地复现了**：opencompass 在同一份五条算术题上读到 score 100.00
（31.9 秒，job `adpsmoke-opencompass-20261104-142344-92f08e`），
tau_bench 在 retail 的第 0 号任务上拿到环境给的 reward 1.0、24 轮轨迹
（52.4 秒，job `adpsmoke-tau-bench-20261104-143044-a674a0`）。

这两个各自有一件事值得记下来，因为都不是"再写一个 CommandEvaluationAdapter"能解决的。

**opencompass 的配置是 Python，而且那个 Python 文件不是普通 Python。** 它的命令行只接一个
config 模块，而唯一的模型快捷参数是 Hugging Face 那一套（建的是本地模型）——
没有任何参数能把它指到一个 OpenAI 兼容端点上，所以端点评测必须有一份 config 文件。
"把配置里的字符串拼进源码"等于把配置变成代码，所以第一版让 config 去读一个 JSON sidecar，
结果 mmengine 直接拒了：`Config.fromfile` 是**解析** AST（lazy import 模式）而不是执行，
`Config._get_base_modules` 会拒绝任何上下文管理器不是 `read_base` 的 `with` 块。
也就是说这里的 config **不能打开文件**。所以配置值是以**一个 JSON 字面量**的形式进去的：
只含 str/int/float/list/dict 的 JSON 文档同时也是合法的 Python 字面量表达式，
而 JSON 的字符串转义保证任何配置字符串都闭不掉自己的引号。桥不只是这么论证——
它每次渲染都会把渲染结果 `ast.parse` 一遍、再用 `ast.literal_eval` 把字面量读回来和 spec 比对，
并且拒绝 spec 里出现 bool/None（JSON 写成 true/false/null，那不是 Python）。
测试里喂了一个试图闭引号再 `os.system` 的 prompt，它老老实实是数据。
另外 opencompass 的 work dir **不是**结果所在的地方：`main.py` 自己会追加一个时钟命名的层级、
summarizer 再加一层，所以 summary 在两层时钟目录下面，只能靠搜索找；
找到两个就报错，而不是挑一个。

**tau_bench 则是"环境自己算分"。** 别的桥是请一个库给一个答案打分；tau_bench 是跑一整段对话——
agent 和模拟用户都是那个被服务的模型——然后它自己的环境拿 agent 对数据库做的写操作去对任务的
ground truth，给出一个 reward。平台这一侧**不计算、不缩放、不后处理**这个数，回执里专门有一个
字段说明这件事。它还有两个硬事实：这个 wheel **根本没有命令行**（没有 console script、
没有 `__main__`，打进包的 `run.py` 里既没有 argparse 也没有 `__main__` 守卫，
仓库顶层那个 `run.py` 没被打包），对外只有 `run(config: RunConfig)`，
所以是一个桥自己拥有的固定 driver 去调它——和 opencompass 的 config 模板同一个套路、同一个理由：
不让任何来自 target 的东西变成 Python 源码。

另一个硬事实是第一次 smoke 的学费：`tau_bench.run` 拼 checkpoint 文件名的时候，
agent 模型过了一次 `split('/')[-1]`，而 `user_model` 是**原样**插进去的。
第一次用的是 litellm 风格的 `openai/deepseek-v4.1-flash`，于是文件名里多了一个路径分隔符，
而库只 `os.makedirs(log_dir)` 自己那一层——对话跑完了、环境也打完分了，
最后存盘抛 `FileNotFoundError`，整次 run 全丢。读库才定下正确形式：agent 和用户都是
`litellm.completion(model=self.model, custom_llm_provider=self.provider, ...)`，
provider 走自己的参数，名字必须是光的。现在适配器会直接拒掉任何一个模型名里的斜杠，
并把这个理由写在报错里——而不是等付完一整段轨迹的代价之后才发现。

## 二、另外 0 个库：有锁、有真结果、还没有适配器

`library_locked` 的含义是：有一份哈希完整的离线锁，库能用
`pip install --no-index --require-hashes` 装进钉死的基础镜像，**并且跑出了一个真数字**。
不是"能 import"。

| 契约 | `library_locked` |
| --- | --- |
| 合计 | **0** |

每个库的 wheel 数、基座 digest、锁的 sha256、跑出来的数字、以及**还差什么**，
逐条记在 [`evidence/2026-10-31-library-locks.json`](evidence/2026-10-31-library-locks.json)。

## 三、评测插件代码里有多少只属于一个 benchmark

没有一个评测是平台的：GPQA、AIME、Harbor、AAR、ai4ai、求解器和框架适配器都在 `plugins/`
下各自的发行包里，平台只经 entry point 找到它们（[评测插件组](../EVALUATION_PLUGIN_GROUPS.md) §7）。
`scripts/report_benchmark_code.py` 顺 import 图再顺字符串（worker 侧模块是按名字投递的），
把这些发行包的每个文件归给能到它的评测，再和"出厂配置到底选了什么"join：

| | 文件 | 行 |
| --- | --- | --- |
| 只属于一个 benchmark，可以再搬进它的任务包 | 32 | **7226** |
| 多个评测或 benchmark 共用，留在插件发行包里 | 66 | 30057 |
| 没有评测能到，但配置按名字直接选它（host binding） | 1 | 7 |
| 什么都到不了，`src/`、`plugins/` 和 `examples/` 里也没东西提到 | 3 | 1307 |
| 合计（不含 1 行的 `__init__.py`） | **102** | **38597** |

"可以再搬"的 32 个文件 7226 行里，5 个文件 2546 行（5 个 benchmark 名下）是各只被一个
评测目标选的框架适配器，留在 `multivac-rsi-evals-frameworks` 更合适；其余 27 个文件 4680 行
是五个 benchmark 的代码（含 `osworld-weights` 的 `trajectory_seal` 254 行），搬之前都要那个 benchmark 自己的一次运行来证明。
共用的 66 个文件分成几组（含已抽进 `plugins/` 的 OSWorld / WildClaw / mu-Bench / RoboCasa 四个插件包与共享支持基座）：`solver_checker*`（两个评测都能到）、
`ai4ai*` 七个文件（2 份配置）、`harbor*` 五个（两个评测）、`rsibench_gpqa_*` 与 `gpqa`、
`plan_harness*`（`checked-plan-harness`，4 份 AISLE 配置）、
`plan_weights*` 与它起候选服务用的 `served_weights`（`checked-plan-weights`，color_001 与 pKa 两份自改参数配置）、
`dsh_harness_worker` 和
`harness_session_evidence`（`multivac-rsi-evals-harness-support`，`rsibench-gpqa-harness` 和
`checked-plan-harness` 两个评测都用），以及框架发行包的 `registrations` 和 `lm_eval_harness`、
`lmms_eval`——它们不是写死的任务配置，而是多个任务按名字选的插件能力。
脚本自己对账：桶里的文件数和行数必须等于目录里的，因为它一度只覆盖了 35 个文件里的 34 个而没有任何提示。
量的方法和它错过的几次见[插件引用](PLUGIN_REFERENCES.md)。

## 四、其余的卡在什么上

**要一次镜像推送**（`prepare` 会 build+push+probe 一步完成）：

- 已经做完的那部分：2026-10-31 这 17 个库全部拿到了钉死镜像，到了 `image_prepared`。推进的是
  操作者自己的镜像仓库（和 worker 镜像同一个），不是共享的项目仓库。每个 digest、锁的
  sha256、以及从推上去的镜像里探回来的发行包版本，逐条记在
  [`evidence/2026-10-31-framework-images-pushed.json`](evidence/2026-10-31-framework-images-pushed.json)。
  其中 14 个是 `prepare` 一步建+推+探出来的；另外 3 个（`deepspeed`、`browsergym`、`ollama`）
  的镜像要带 pip 装不出来的东西——`g++`+`libgomp1`、chromium 运行库加浏览器本体、1.5 GB 的
  服务端二进制——所以是先各自建好、按 digest 推上去，再用
  `ExistingFrameworkImageSpec`（`kind: "prebuilt"`）核对，做法记在
  [库支持矩阵](LIBRARY_SUPPORT.md#自带非-pip-组件的镜像怎么做)。
  这三个还额外在自己的 digest 里把真活跑了一遍，所以证据比另外十四个硬一层。
  但到了 `image_prepared` 都不等于能用。那份回执里 17 条镜像记录，每一条的 `not_yet` 都带着
  同一句「no platform adapter: no entry point, so a run configuration cannot select it by name」，
  而且回执自己的 `read_carefully.an_image_is_not_an_adapter` 把这句话说成是对**全部**记录
  成立的。**那是 2026-10-31 推镜像那一刻的陈述，不是现在对目录的陈述**。
  它已经过期了 **14** 条：`browsergym`、`deepeval`、`evalscope`、`genai_perf`、`guidellm`、`lighteval`、`llama_cpp`、`mlx_lm`、`ollama`、`opencompass`、`ragas`、`swebench`、`tau_bench`、`trl`——这几条现在都有 entry point，运行配置能按名字选到它们。
  回执是证据，不改；当前状态只看 `multivac_rsi.library_catalog` 里那一行的 `status`。
  这 17 条里有 **14** 条已经拿到适配器代码、**3** 条还没有；
  `tests/test_library_catalog.py::test_the_document_does_not_repeat_the_receipts_blanket_adapter_claim`
  会在这两个数字变了而这段话没改时失败——它不是比对字面，而是从回执和目录里把这两个数重新算出来。
  上面这两句里的数字和那串 id 都由 `scripts/sync_library_docs.py` 从回执和目录里生成，
  和两张表一样，所以不要手动改它们：改了 `--check` 会报出来。

  一条回执的 `not_yet` 一般都这样：它写的是写它那天缺什么，不是今天缺什么。
  今天缺什么由目录的 `status` 说，这也是 `test_a_pushed_image_is_not_still_listed_as_missing`
  这类检查存在的理由——今天这份库覆盖审计之所以对七行给错了答案，就是把那一句话当成了逐行的现状。
- 还剩 `triton_server` 要一个本来就带 Triton 的基座：PyPI 上的 `tritonserver` 只是
  in-process API 的绑定，`import tritonserver` 就 `ImportError: libtritonserver.so`，
  真正的服务端是 NVIDIA 容器里的 C++ 库，任何 index 上都没有。它比上面三项还差一层——
  那三项都已经跑出过真结果，它连 import 都过不去。
- 同一条路也解决 3 个不在 pip 索引里的库（`promptfoo` 要 npm，
  `agentbench` 和 `tau_bench` 只在 GitHub）。

**要一块 GPU**：

- 18 个库从 `library_locked` / `descriptor_only` / `adapter_unverified` 走到 `smoke_verified`（其中 3 个已经有适配器，差的只是一次真跑）——
  装得上不等于跑得起来，训练框架要跑完一步、推理框架要真的载入权重。
- 上面那 3368 行的搬动：它们属于四个 benchmark（`aar-sycophancy-native` 10 个文件 1922 行、
  `godel-solver` 4 个 793 行、`posttrain-aime-official` 5 个 419 行、
  `rsibench-gpqa-harness` 1 个 211 行），每一个都要那个 benchmark 自己的运行来证明没搬坏
  （各有 worker 侧部件和一份自指纹，读 diff 不够），而这四个都要 GPU。
  唯一纯 CPU 能跑的 `solver_checker` 恰恰在共用那一桶里（16 个任务包、26 份配置选它），不该搬。
- 五项研究复现的验收（见 [REPRODUCTION_STATUS.md](../REPRODUCTION_STATUS.md)）。

**要你自己跑一条命令**：

- 控制机 `/tmp` 是 7 GiB tmpfs、只有约 25.5 万 inode 且已用满，全是反复跑测试留下的
  `/tmp/pytest-of-account`。这会让 `tests/test_child_runs.py` 的控制 socket 建不起来
  （那个 fixture 用 `/tmp` 是对的，socket 路径必须短）。清理：`rm -rf /tmp/pytest-of-account`。
- `python -m multivac_rsi.storage reclaim` 从未 `--apply` 过。
- 另外 5 个能 push 的 checkout 没装 pre-push 钩子，它们的 HEAD 仍带 358–612 个含站点值的文件；
  装法 `cd <checkout> && scripts/install_git_hooks.sh`（见[部署指南](DEPLOYMENT_GUIDE.md) §3.1）。

## 五、2026-11-19 改了训练引导程序（一次，两个原因）：改动之前保留的训练计划读不回来

`TrainingPlan.executor_sha256` 是 `TRAINING_BOOTSTRAP` 全文的 sha256（`src/multivac_rsi/training.py`）。
那段引导程序是**框架无关的一份**，每个训练适配器的单元跑的都是它。所以对它的任何一次改动——
无论多小、无论是为哪个适配器改的——都会改掉这个摘要，而 `TrainingPlan.from_dict` 会用
`retained training executor differs` 拒绝**改动之前**保留下来的每一份计划。

这是设计如此：摘要存在的理由就是「一份计划不会在它没被核对过的程序下被重放」。这里记下它的
后果，因为后果是操作性的而不是理论性的。

- **这次改的是什么（两件，同一次）**：
  1. 把引导程序里的 `expand` 拆成 `expand` 和 `expand_env`，让「在字符串内部替换路径绑定」
     只发生在 **`PYTHONPATH` 这一个变量**上（`SUBSTRING_ENV`），因为它是个路径表，平台目录要
     放在配置自己的值前面。别处——包括其他环境变量——都是「整个值相等才替换」：recipe 的提示
     模板里 `{output}` 是一个花括号字段而不是路径，命令元素可能是程序正文或 JSON，而一个环境
     变量的值完全可能因为同样的理由带着花括号。按变量名限定，是因为「对所有环境变量值做子串
     替换」仍然会改写本来不该被动的文本，也就是这个函数当初要修的那个毛病，只是范围小一圈。
  2. 加了**序列长度预扫**：计划可以声明 `length_filter`，引导程序就在训练命令之前、用单元自己的
     tokenizer 和 chat template（带图的样本还要用图像处理器）量每一行的 token 数，把放不进
     `max_length` 的行**丢掉并计数**，而不是让 trainer 去截断。截断砍掉的是序列末尾，也就是要学
     的那部分，而且截断前缀上的 loss 看起来就是 loss——没有任何东西会报出来。丢弃比例超过
     `max_dropped_fraction`（**没有默认值，必须由配置说出来**，见下）时作业**显式失败**，
     而不是在一个悄悄缩小了的数据集上训练。
     计数写进作业的 `state.json`（`data_length_filter`），`LENGTH_FILTER_SOURCE` 以 JSON 字面量
     嵌进引导程序，所以摘要盖的就是真正跑的那份程序。
  这两件事**合在一次改动里**，是故意的：摘要移动一次就会拒掉所有保留计划，移动两次就是拒两遍。
  促成第 2 件的具体事实是 OSWorld 权重那条链的 recipe 里 `max_length` 是 4096，而一张
  1920×1080 截图单独就是 2042 token、一步要发四张。
- **过滤出来的那份拷贝保持数据集的形状**：一个输入文件对一个输出文件，同名。
  `datasets.load_dataset` 读一个目录时是**按目录里的文件推断 split** 的，所以把它们拼成一个
  文件的拷贝会把「`train.jsonl` + `validation.jsonl`」变成「一个 train split，里面装着
  validation 的行」——而且只在**有东西被丢掉之后**才会这样，也就是最难被发现的那种版本。一个
  为了「不让任何样本被截断」而加的过滤器，不能变成那个让运行在自己留出集上训练的东西。
  被清空的文件不写出去（空文件会被读成一个空 split），`length_filter.json` 里用
  `emptied_files` 说明是哪些；`filtered_files` 是每个文件剩下多少行；`filtered_sha256` 覆盖
  被重写文件的文件名和内容，**也覆盖被带过去的那些条目**（`carried_over`）——它摘的是
  「trainer 会读到的那个目录」，而一个带过去的条目就是那个目录的一部分，漏掉它就等于摘要
  范围小于实际读到的范围。带过去的条目是链接而不是拷贝，它们的字节属于数据集输入本身、
  由上游那份输入的摘要钉住，所以这里加进去的是**目录的成员构成**（哪些条目被带过去了），
  而不是给一个故意不拷贝的图片集再做一份摘要。扫文件用的是 `iterdir`，和 lease 之前做预检的 `trl._data_files` 同一个集合，
  也就是 `load_dataset` 会读的那个集合——用 `rglob` 会去量 trainer 根本看不到的文件。
- **2026-11-20 复审找到的那条：在真正钉住的 transformers 版本下，这个过滤器整个是空转的。**
  `Measure.conversation` 的纯文本分支调的是
  `apply_chat_template(messages, tokenize=True, …)`，**没有传 `return_dict`**，然后把返回值
  交给 `flat()`。`flat()` 对不是 list/tuple 的东西做 `list(ids)`——而 `list()` 一个映射得到的
  是**它的键**。transformers 5 的 `apply_chat_template` 返回映射，于是**每一行都量成 2 个
  token**（`input_ids` 和 `attention_mask`），无论它多长：什么都不会被丢，记录里
  `count: 0`，而收据**肯定地声称数据已经被测量过**。这比「守卫拦不住」更坏一档——它报告
  自己拦过了，而它一个都没量。
  这件事能活下来是因为**钉住的版本和验证时用的版本不是一个**：三条已提交的 trl 路径钉的是
  transformers 5.2.0 / 5.22.1（`rsibench_aime26_weights_27b_self` 的 trl 适配器干脆没钉，
  跟镜像里是什么就是什么），而开发和测试都在这台机器的 4.55.4 上做，那个版本
  `return_dict` 默认 `False`、返回裸 list，**本地永远跑不出这个缺陷**。两个测试桩也都返回
  裸 list，所以它们和本机版本一致、和任何一次运行用的版本都不一致。
  三处修法：纯文本分支显式传 `return_dict=True` 并取 `["input_ids"]`（形状由这个程序决定，
  不由装的是哪个版本决定）；`flat()` 遇到映射直接拒绝而不是展平（调用方必须指明要哪个键，
  一个同时带 mask 的映射没有「它的 ids」这种默认）；以及每一行都过一道**合理性下界**——
  一行不可能少于某个 token 数，低于这个就不是「短样本」而是「这次测量
  没有发生」，拒绝而不是采用。这个下界是**推导出来的，不是猜的**：第一版猜 64 字符一个
  token，而这个 checkpoint 把 10000 个空格变成 79 个 token、合 126.6 字符一个，于是一行带长
  空白的真实数据（缩进代码块、对齐表格、无障碍树）会被误拒。真正谁都赢不过的界是**词表里
  最长那一条**——字母表是字节级的，一条 N 个字符的词条最多覆盖 N 个字节、因而最多 N 个
  字符——再乘以 2 留余量（要抓的是「每行都返回两个 token」这种既小又恒定的值，乘 2 不影响
  抓它，而把界压在最坏真实情况上会在 tokenizer 报词表的方式稍有不同时误拒一个真作业）。
  **带图的行还要把图算进去**：`text_chars` 给一个 image part 记 0（它数的是字符，没错），
  所以一行 OSWorld 数据——八个字符加三张截图——按文本算出来的界是 1，一个每行都返回两个
  token 的处理器正好能过，而**那恰恰是这个过滤器存在的理由**。每张图自己占一段，所以界里
  按图计数：每张图的最小 token 数优先从处理器自己声明的最小像素预算推导
  （`min_pixels // (patch_size² × merge_size²)`），推不出来时退到 2（一张图至少有自己的内容
  token 和一个边界标记）。测试桩改成返回映射，也就是**按钉住的那个版本的行为写**，
  所以一旦过滤器又回到数键，`test_a_mapping_return_is_measured_by_its_ids_and_not_its_keys`
  会红。
  **一般教训：凡是钉了版本的依赖，测试桩要按钉住的那个版本写，不是按本机装的那个。**
- **阈值按源文件算，因为一个文件就是一个 split。** 原来 `fraction = 丢弃数 / 总行数` 是整个
  数据集的：train.jsonl 两行全超长、validation.jsonl 三十行正常，整体比例 1/16 低于任何
  常用阈值，于是不拒绝——而过滤后的目录里只剩 validation.jsonl，recipe 里
  `dataset_train_split` 指的那个 split **已经不存在了**。现在整体和逐文件都算，任一超过阈值
  就拒绝，记录里 `dropped_per_file` / `dropped_fraction_per_file` 说明是哪个文件。
- **过滤后的拷贝带上数据集里不是数据文件的东西。** 重绑定的是那个目录，所以凡是没被带过去
  的东西对 trainer 就不存在了——一个 `train.jsonl` + `images/` 的数据集，零丢弃时训练正常，
  一条丢弃就重绑到一个没有 `images/` 的目录，而图片路径是相对数据集根的。现在按名字做符号
  链接带过去（图片集可能很大，而 trainer 在同一个单元里读它），记录里 `carried_over` 列出
  带了什么。
- **两件事不再有默认值，必须由配置说出来。** 一是 `max_length`：原来「没写就不装过滤器，
  SFTTrainer 自己的默认值生效」——那句话描述的是一个**静默截断**的作业，也就是这个过滤器
  存在要防的那件事，于是最需要被拦的那份配置恰好是唯一不被拦的。现在没写就在读配置时拒绝。
  二是 `max_dropped_fraction`：`0.0`（丢一条就让作业失败）和正数（丢掉、计数、用剩下的训练）
  是对同一个问题的两个不同回答，平台不知道该选哪个,而原来的默认值 0.0 **在每一条已提交的
  路径上都悄悄回答了「失败」**，而用户要的是「丢弃并计数」。现在没写就拒绝。
  三份已提交的 trl 配置（`aisle_color_001_self_weights`、`rsibench_aime26_weights_27b_self`、
  `val_gpqa_two_training_libraries` 的 trl 备选）都加了 `"max_dropped_fraction": 0.0`——
  **这恰好是它们原来从默认值拿到的行为，一行一个键，语义不变**，只是从继承变成明说。哪条
  车道想要「丢弃并计数」，改自己那个数即可；OSWorld 权重那条在它自己的分支上写的是 0.5。
- **`/max_length` 作为可变字段：复审建议拒绝，这里不拒绝，理由记下来。** 它不是一个指标，
  是一个训练设置；Agent 把自己的序列长度调大，得到的就是一个在那个长度上训练的模型和相应
  的显存代价，而过滤器按它调到的那个数去量——这是**正确**的行为，「在实际会用的长度上没有
  任何样本被截断」仍然成立。会出问题的情形是「被测对象顺手决定了结论可信」，而这里要的审计
  性已经有了：记录里 `max_length` 就是这次测量用的那个数，和计数并排放着
  （`test_the_pre_scan_measures_this_dataset_on_the_lease_and_drops_nothing` 钉住了这一点）。
  读的人能看到这个界被动过，不需要相信它没被动过。如果仍然要拒绝，那是一个策略决定而不是
  缺陷修复,请明确告诉我。
- **这个缺陷为什么当初一道检查都没拦住**，记在这里因为它的一般形式比这一处修复重要。
  引导程序重绑定的是一个**常量目录**（`FILTERED_DIR`），不是记录里的 `filtered_path`，
  所以修复前后 trainer 拿到的都是一个目录——那个目录里恰好只有一个叫 `data.jsonl` 的文件，
  `datasets.load_dataset` 把它读成单独一个 `train` split，于是留出集的行变成训练行。
  **下游没有任何一层有机会说不**：绑定是个合法目录，数据加载成功，训练正常收敛，分数也有，
  退出码 0。一般形式是——**凡是经由一次「形状被静默重新解释」发生的缺陷（一个目录被读成一个
  split、一个文件名被当成语义），它对它下游的每一道检查都是不可见的**，因为每一层拿到的都是
  一个合法的对象，没有任何东西是畸形的。「绑一个常量目录」看上去很干净，而它干净的外观正是
  这个缺陷能活下来的原因；真正让它正确的是另一端**按源文件分别写**，不是重绑定这一侧。
  这段话也写在 `training.py` 重绑定那几行旁边，因为下一个读到那段代码的人会先觉得它干净。
- **记录里一个字段描述的东西和实际发生的事不同，本身就是收据缺陷**。修复前 `filtered_path`
  指的是那个单文件，而实际被绑定的是它所在的目录——两者不是一回事。现在它指目录，和重绑定
  一致。这不是笔误：收据里的每个值都要能回答「这个值为什么是这样」，一个描述错对象的字段
  回答不了。
- **声明了长度但声明得不能用，在读配置的时候就被拒**：`max_length` 在 recipe 里出现、却不是一个
  正整数（JSON 里 `65536.0` 是个数但不是序列长度），`TrlSftAdapter._length_filter` 抛
  `TrainingInputError`。之前这种 recipe 得到的是「没有过滤器、也没有任何抱怨」，于是样本没被
  量过、trainer 按自己的默认值截断——恰好是过滤器存在要防的那个状态，只不过是由一份**看起来
  已经限定了样本长度**的配置走到的。`max_length` 整个不写是另一回事：那是 SFTTrainer 自己的
  默认值在起作用，适配器不去猜，返回 `None`。
- **恢复出来的作业带着它那份计数**：`validate_retained_snapshots` 从 `state.json` 把
  `data_length_filter` 读回条目的 `data_filter`。少了这一步，一个恢复出来的作业经
  `train.status` 报出来就是「没有 `data_length_filter`」，而下一次 `_persist` 会把那个仍然躺在
  状态文件里的字段**抹掉**——和 collected 那条路径同一个毛病，高一层。
- **读不出那份记录会报出来，不是沉默**：计划声明了 `length_filter` 却读不到
  `length_filter.json` 时，`TrainService._length_filter_note` 返回
  `{'unreadable': …, 'note_path': …}`，而不是 `None`。它仍然不会让一个已经训完的作业失败——这份
  记录是关于数据的证据，不是决定作业成败的东西——所以失败信息就落在本该是计数的地方。
- **影响范围**：所有适配器，不只 trl——`trl`、`ms_swift`、`python_method`、`self_lora`、
  `pinned_program` 的保留计划一样读不回来；活着的作业和终态作业一样；两条 research_recovery
  路径一样。
- **不受影响**：从自己的 launch snapshot 恢复的运行。快照里是那一刻的引导程序，摘要自洽。
- **为什么不能只给 trl 单开一份**：那会让「每个适配器的单元跑同一个被核对过的程序」这件事不再
  成立，而这正是这个摘要能说明问题的前提。

### 训练长度的下界：提示余量 + 输出上限

用户 2026-11-19 的决定（修订后）：一份训练样本的 `max_length` 要装得下**评测可能发给模型的提示**
加上**评测允许它生成的回复**。**不是服务端上下文**——`max_context` 是一段多轮会话累积到的上限，
而一条训练样本是一个提示加一个回复；而且 27B 在单张 H200 上根本训不到 131072（光 logits 就
40 到 80 GiB），所以按上下文设下界，等于设了一个这套硬件上没有运行能满足的下界。

**字段**。两个数声明在**评测声明里、`options` 的旁边**，而不是 `options` 里面：

```json
"evaluation": {
  "plugin": "...",
  "options": { ... },
  "training_sequence_bound": {
    "prompt_headroom_tokens": 8192,
    "output_cap_tokens": 32768
  }
}
```

为什么在旁边而不在里面：`load_task_evaluation` 把 `options` 当**关键字参数**交给评测插件的工厂
（`factory(**dict(options))`），所以声明在 `options` 里的数就得是**每一个**评测插件的参数。
第一版正是这样挂掉的——`PlanHarnessEvaluation.__init__() got an unexpected keyword argument
'training_sequence_bound'`。`configured.py` 的 `_keys(evaluation, ("plugin", "options",
"training_sequence_bound"), "evaluation")` 只在这一处允许它，放错地方会在读配置时就被拒，
而不是等到控制器启动。

- `prompt_headroom_tokens`：**必填**。一条样本里提示可以占多少。平台推导不出它。
- `assumes`：**选填，但凡这两个数依赖评测的执行值就该填**。形如
  `{"model_max_tokens": 8192, "history_steps": 3}`（键支持 `proxy.fixed.max_tokens` 这样的点
  路径），解析时和评测**当前**的值比一遍，不一致、或者评测根本没有这个字段，就直接拒。
- `output_cap_tokens`：**只在评测自己没有声明补全上限时才填**。平台优先从评测**自己在执行的那个
  字段**读，并且在两者都有且不一致时直接拒——否则填进去的那个数是**没有任何代码读的数**，
  而这正是这个检查存在要防的毛病（第一版解析器读 `serve.context`，而 AIME 车道实际传的是
  `proxy.max_context`，为过检查加上去的 `serve.context` 会是一个没人读的数）。

实际在执行的那两个字段：

| 评测 | 字段 | 执行它的代码 |
|---|---|---|
| AISLE | `candidate_transport.options.max_output_tokens` | `declared-api-limits` 用它构造 `DeclaredApiBound`，超过允许量的请求被拒 |
| harbor（AIME 线） | `proxy.fixed.max_tokens` | `token_sampling_proxy` 用 `max_context - fixed.max_tokens` 算出它肯接受的提示长度 |
| OSWorld | `model_max_tokens` | `unit_loop` 用它做问动作那次调用的 `max_tokens=int(request["model_max_tokens"])` |

多处声明补全上限时取最小的：无论候选被交到哪一个后面，超过最小那个的回复总有一环不接受。

**余量和上限不是两个独立的数——这是 `assumes` 存在的理由**。提示随自己的补全上限一起长的评测，
一条样本的下界不是「余量 + 上限」里那两个可以各自替换的数。OSWorld 一步的真实下界是
`harness + (history_steps + 1) * screenshot_tokens + (history_steps + 1) * model_max_tokens`
（`runner.step_token_floor`）——历史里那几条回复受的是**同一个**上限——所以把上限从 8192 翻到
16384，下界动的是它的四倍：默认臂 40936，思考臂 73704。而平台只会从
`model_max_tokens` 读出多出来的那 8192，算到 49128 就**通过**了，比那条臂一步能占的少 24568。
两个数本身看不出它们是在哪条臂上算的，所以 block 另外写出它假定的执行值，解析时比一遍；
一个把思考打开的 fragment 就在应用的那一刻变红，而不是带着一个本来不属于它的下界跑完。

**正确的修法是让插件自己报下界**（OSWorld 的 `runner.step_token_floor` 已经算得出来），
这条登记为后续；AIME 的多轮 episode 是同一个形状，两者值得一起设计。`assumes` 是在那之前
把这个假定变成**看得见、可被推翻**的东西，而不是留一个「对一条臂成立、对另一条臂静悄悄错」的数。

**两条路径调用同一个函数**。`multivac_rsi.training.evaluation_training_bound` 解析出下界，
`check_training_sequence_length` 比较并拒绝。`RunConfig.launch_readiness` 在任何东西被租用之前
跑它；`prepare_training_request` 在 `policy.apply(changes)` **之后**跑同一个函数——那里才是
`mutable_fields` 生效的地方，提交时刻，而它从不经过启动校验。少了后者，下界只对运行启动时的那个
值成立，而不对 Agent 要求的那个值成立，后者才是真正参与训练的值。Agent 把值改到下界以下被拒，
改到下界以上允许（抬高是正当的：过滤器就按抬高后的数去量，用到的长度上没有任何截断）。

**启动报告写出比较用到的三个数**，不只是和：`{"checked": true, "floor": …,
"prompt_headroom_tokens": …, "output_cap_tokens": …, "output_cap_from": …}`。
一个不同意这个下界的人需要看出自己不同意的是哪一半，而提示余量正是平台无法核验的那一半。

**提示余量是自己声明的数，平台没法验证它够不够**。这里没有任何东西能检查声明的余量真的覆盖了
评测实际发出的提示。所以**过滤器丢弃的计数是唯一的事后证据**：**如果丢弃比例高，说明声明的余量
偏小**。这也是为什么 `max_dropped_fraction` 必须显式声明而不是有个默认值——计数要有人看，
而不是在一个默认阈值下被吞掉。

**书面声明不适用**。`training.sequence_length_floor` 只接受
`{"applies": false, "reason": <非空字符串>}`：没有任何能填数字的形式（下界属于评测，训练块能给
自己定下界就等于考生自己定及格线），且不允许出现在 `mutable_fields` 里——Agent 若能写它，
根本不必去降 `max_length`，直接关掉检查即可，而每一份回执都还是对的。`launch_readiness` 对声明
不适用的运行报 `{"checked": false, "reason": …}`，报告里带的是决定而不是空缺。
声明不适用的目前只有一份，有测试把这个集合连同它的理由钉住，再加一份是可见的改动：

- `val_gpqa_two_training_libraries`：**永久**。那条评测既不传补全上限也不传上下文，没有任何
  东西能给下界提供哪怕一半。

`rsibench_aime26_weights_27b_self` 以前也在这个集合里，是**临时**的占位，等的就是「一条训练
样本的提示有多长」的可追溯实测值：之前为它引用的 98304 是 `proxy.max_prompt`——harbor 愿意接受
的**整段多轮会话**的提示上限，不是一条训练样本的提示长度，声明它等于把下界放回 131072。
2026-11-20 这个分布量出来了。样本是五次已完成的 AIME26 权重运行
（`v02gpu-c2-aime26-20261113c`、`-20261115a`、`-20261115c`、`-20261115d`、`-20261117a`）的
Agent 真实提交过的 15 份训练数据，共 **18314 条**记录，每条是**一整个 episode**（题目，然后终端
观察与回复交替，以被学习的那条回复结尾；中位 7 条消息，最多 13 条）；用这次运行自己的目标检查点
和 chat template、走平台自己的过滤器代码（`LENGTH_FILTER_SOURCE` 的 `Measure`）量得提示
**p50 689、p90 1128、p99 2237、最大 4898**，整条记录最长 4995。声明的余量取 **16384**。**真正起作用的是它对投影的覆盖**：
那五次运行与这次运行之间唯一变了的量是补全额度（4096 → 32768），而记录里的历史回复本身就是补全，
所以提示里属于历史回复的那部分（p99 1865、最大 4453）可能随额度一起长；只把这一部分按 8 倍放大，
投影出 p50 2851、p99 15324、最大 36069。16384 **高出投影 p99 仅 6.9%，并且故意不覆盖投影最大值**
（比它低 2.2 倍）。它同时也是实测最大值的 3.3 倍，但那个倍数不是起作用的数，先写它会让余量看起来比
实际更宽。下界 **49152 = 16384 + 32768**，配方的 `max_length` 也是 49152，在
`agent.kwargs.model_info.max_input_tokens` 把每条提示裁到的 98304 以下。

**那个 8 倍是悲观包络，不是预测，而且这一点是量出来的。** 同样 15 份数据集里全部 **50383 条** assistant
消息：**3900–4096 这一段一条都没有**，超过额度一半（≥2048）的占 **0.23%**，p50 只有 136、p99 1472，
唯一一条超过 4096 的（4300）带着闭合标签且 JSON 可解析，说明它不是被截断的。所以那些回复是**内容
决定**的，不是被额度卡住的；拿额度的倍数去乘它们，投影出的那条尾巴谁都没观测到。**所以
`max_dropped_fraction` 保持 0.0**：那个包络可以为余量买保险，但不能同时用来许可真实的丢弃——一条
超过下界的记录在第一条上就响亮失败，而收据里的 `data_length_filter` 去测新额度下的真实分布。

**这份样本没有覆盖的东西**（体量不等于覆盖）：五次运行的 `proxy.fixed.max_tokens` **全是 4096**，
评测路径和 Agent 自己的生成路径都是，也就是样本恰恰在决定这次外推正确性的那一维上完全同质；
另外记录长度是驱动模型写作习惯的函数，而驱动模型不是这条评测的字段，`assumes` 锁不住它——换驱动
模型，这份测量描述的就是另一批 Agent。

**范围**。只在声明了 length filter 的 adapter 上触发，目前只有 `trl`
（`_lengths_the_platform_reads`）。其余适配器的长度在该库自己的词汇下（llamafactory 的
`cutoff_len`），本文件把它记作适配器自己的义务，而不是平台去猜——是**写明的范围，不是跳过**。
按 13 份带 `training` 的配置算，`trl` 只占 4 份，另外 9 份的训练长度不受这个下界约束。
- **操作上怎么办**：这次改动之后，不要用改动之前保留的计划 resume；重新提交一份请求，或者从那条
  运行自己的 launch snapshot 起。
- **只有 `TrlSftAdapter` 声明了 `length_filter`**。`llamafactory` / `ms_swift` / `pinned_program` /
  `python_method` 都还没有，所以它们的样本仍然是没被量过的。这不是平台能代劳的事：哪个 recipe 键
  表示序列长度属于各个库自己的词汇（TRL 的 `max_length`、llamafactory 的 `cutoff_len`……），平台
  去猜要么漏掉一个、要么因为一个它不认识的字段去拒绝一份配方。所以「声明」是适配器的义务，写在
  `TrainingPlan.length_filter` 的文档里；平台这边负责机制和计划级校验。同理，没有任何东西把
  `max_length` 和服务上下文绑在一起——多数运行根本不起服务，两者都存在时这个关系属于那条评测
  自己的配置和测试（OSWorld 权重那条在 `tests/test_osworld_training_alignment.py` 里绑住）。
- **`length_filter` 本身是可选的**：`TrainingPlan.from_dict` 把它当可选键读（改动之前保留的
  计划在形状上仍然是这个形状），所以拒绝那些计划的理由只有一个——executor 摘要，而不是两个。
  没有声明它的适配器什么都不会多跑。
- `tests/test_training_bootstrap_identity.py` 把这几句话钉住：摘要就是引导程序本身、旧摘要被
  拒绝、拒绝与适配器无关、匹配的摘要能来回读、以及本文确实写了这件事。
  `tests/test_training_length_filter.py` 用一个桩 `transformers`（图像一张记 2042 token，就是
  实测值）跑**真的那份**预扫程序：丢弃、计数、阈值失败、以及多轮和带图样本是按 trainer 看到的
  样子量的。
- **回执写出它用的是哪一个按图下界**。`tokens_per_image` 和 `tokens_per_image_from` 只在真的
  有某一行带图时才出现（下界是用到才解析的，纯文本数据集不会为了写一句话去加载视觉处理器）。
  要这两个键是因为那个回退是**静默**的：`min_pixels // (patch_size ** 2 * merge_size ** 2)`
  推不出来时就落到常量 2，而 2 是两者里**更松**的那个。只有 `max_chars_per_token` 的时候，
  拿两次运行的丢弃计数做比较的人看不出各自用的是哪一个，而看不出的那一次恰好是放过去更多的
  那一次。
