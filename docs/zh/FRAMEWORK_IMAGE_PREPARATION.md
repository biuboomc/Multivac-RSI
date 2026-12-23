# 配置化框架镜像准备

当前状态（2026-10-12）：宿主侧（Host-side）依赖包解析、离线镜像构建准备、CLI 冒烟测试以及运行绑定均已实现。`control-host` 上已通过该路径完成 LlamaFactory 与 lm-evaluation-harness 镜像的构建与推送；同一路径也已完成对一个固定摘要的既有 vLLM 镜像的探测校验。一个微型独立三方库检查点（checkpoint）交接工作流已验证通过。基于配置的智能体完整工作流以及五项研究复现实验仍有待最终验收。

用户在运行/任务配置中选定训练、推理或评测适配器后，宿主侧会通过一个独立的准备步骤将该适配器所需的依赖安装到其专属运行时镜像中。智能体接收配置好的 `train`、`infer` 与 `eval` 操作接口；宿主则自行掌控镜像构建器、镜像仓库凭据、资源调度器以及私有评测器镜像。训练镜像与推理镜像可作为经授权的执行环境开放使用，而固定的隐藏评测器则始终仅限宿主内部调用。

镜像准备配置文件是一个包含 `schema_version: 1` 与非空 `images` 列表的 JSON 对象。每个镜像条目包含以下字段：

| 字段 | 含义 |
| --- | --- |
| `role` | `train`、`infer` 或 `heval` |
| `adapter` | 所选适配器的 ID；构建器中不会出现任何基准测试（benchmark）名称 |
| `base_image` | 以 `@sha256:` 固定摘要的既有基础镜像 |
| `tag` | 可写入的目标镜像仓库路径及带版本号的标签（tag） |
| `requirements` | 指向完整 pip 依赖锁定文件的相对路径；每行格式均为 `name==version --hash=sha256:<wheel hash>` |
| `wheelhouse` | 仅存放已锁定 wheel 安装包的相对目录 |
| `python` | 基础镜像内部 Python 解释器的绝对路径 |
| `version_package` | 与适配器 `version` 字段相对应的已安装分发包名称 |
| `packages` | 镜像推送完成后需要探测校验的已安装分发包版本列表 |
| `remove_packages` | 可选字段；在安装锁定依赖前需先从派生镜像中卸载的冲突分发包列表，将记录在准备回执（receipt）中 |
| `smoke_command` | 可选字段；以所配置的 Python 解释器开头的参数列表（argv），一旦执行失败将阻止生成准备就绪回执 |

对于既有的摘要锁定镜像，也可以改为设置 `kind: "prebuilt"`，并配合提供 `role`、`adapter`、`image`、`python`、`version_package` 与 `packages`。系统会执行相同的离线版本探测并在无需重新构建或推送的情况下生成回执。这一机制既支持接入用户自备镜像，也避免了对本已兼容的框架重复执行安装。

在准备最终镜像之前，宿主可先针对不可变基础镜像解析所配置的软件包版本。`resolve` 子命令会在该基础镜像内部运行 pip 的模拟解析（dry-run），仅将选定的安装集合下载或构建至本地 wheelhouse 目录，并输出一份完整的哈希锁定文件。解析器在解析阶段可以使用所配置的软件包索引源；而最终的镜像构建以及版本/CLI 探测则全程在无网络环境下运行。示例如下：

```bash
multivac-rsi-images resolve resolve-lm-eval.json --docker-command 'sudo -n docker' --site ~/.config/multivac-rsi/site.json
multivac-rsi-images prepare prepare.json prepared-images.json --docker-command 'sudo -n docker' --site ~/.config/multivac-rsi/site.json
```

配置文件与常规运行配置一样，使用 `{site:registry}` / `{site:user_images}` / `{site:project_images}` 占位符来声明镜像仓库地址，并由 `--site` 绑定本地站点配置文件（site profile）；生成的回执所锁定的是**未绑定前**原始配置文件的摘要，从而确保被锁定的是可移植配置本身，而非某一特定站点渲染后的产物。若未传入 `--site`，占位符将保留原样字面量，后续构建会直接将其拒绝。

`resolve` 是整个流程中唯一需要访问网络的步骤，因此也是唯一涉及出站网络配置与外部拉取约束的环节：

- **出站网络（Egress）。** `--site` 会将当前部署环境的 `egress_proxy` 与 `no_proxy` 注入解析容器。缺少这项注入时，在宿主机只能通过代理访问外网的站点中，解析根本无法进行：容器会在连接包索引源时直接超时，而不会给出任何有诊断价值的报错。无需经过代理即可直连的内部索引源则应列入站点配置的 `no_proxy` 中。`prepare` 步骤不受此影响，始终保持 `--network=none` 运行。
- **`extra_index_urls`。** 当某个分发包在默认 PyPI 上的构建产物不适用时，可通过该字段补充额外的解析索引源。例如 `guidellm` 依赖 `torch`，但仅用于驱动远端推理端点的评测工具完全用不上体积庞大的 CUDA 版 wheel；因此其描述文件添加了 `https://download.pytorch.org/whl/cpu` 并将版本约束为 `torch==2.9.1+cpu`。该额外索引源会同时传递给模拟解析（dry-run）与锁定版本下载两个阶段，因为下载锁定包时同样需要从该索引源拉取文件。
- **`constraints`。** 位于配置目录下的 pip 约束文件（constraints file），用于将某个传递依赖压制在特定版本之下，防止其升级到破坏上游调用方兼容性的新版本。例如 `ragas` 0.4.3 在声明 `langchain-community` 依赖时未设置版本上限；pip 默认会拉取 0.4.2，而该版本恰好移除了 `ragas/llms/base.py` 所导入的聊天模型类，导致安装包虽能成功落盘，执行 `import ragas.evaluation` 时却直接报错失败。`examples/framework_images/constraints_ragas.txt` 将该依赖约束在 0.4 以下。约束文件中的每一行都必须是注释或单个“包名 + 版本限定符”，且约束仅作用于解析阶段 —— 锁定下载阶段不再做任何依赖求解，自然也无须施加约束。

解析记录会同时记载上述信息，使得每一份锁定文件都能清楚交代它是由哪些索引源与哪份依赖压制约束共同生成的：`extra_index_urls`、`constraints_sha256`、`proxied_egress`。

当用户自备 pip 解析报告或自建 wheelhouse 时，也可直接使用 `multivac-rsi-images report` 与 `multivac-rsi-images lock`。首次远端自动解析使用了 `examples/framework_images/pjlab_lm_eval_resolve.json`，并在 `source/runtime/framework_images/20261012/lm-eval-hf-auto/` 下生成了 18 个带版本固定与哈希锁定的 wheel 包。

`prepare` 子命令全程以 `--network=none` 及 `pip --no-index --require-hashes` 模式离线构建镜像，先在本地探测校验软件包版本与所配置的 CLI，随后推送镜像标签。接着它会解析镜像仓库返回的精确摘要（digest），并在无网络条件下针对该精确摘要再次重复全部探测校验。唯有当所有选定镜像均通过校验后，系统才会写出 `prepared-images.json`。随后，运行配置可将 `framework_images` 字段指向该回执文件；`multivac-rsi-run` 会将该回执嵌入其冻结的启动配置中，并在分配任何研究工作节点之前，直接拒绝任何镜像、解释器路径或版本号与已准备镜像不一致的适配器配置。运行配置中训练与推理的 `adapter_config.lease.image` 必须使用回执返回的精确摘要。对于经过准备流程生成的评测器镜像，还额外要求 `evaluator_runtime.execution.lease.image` 与之一致（因为这才是计算工作节点实际拉取运行的镜像），同时其声明的运行时镜像也必须匹配。所有解释器路径字段均须与探测确认的路径完全一致。训练配置中的 `dependencies` 映射则用于声明需要额外探测校验的依赖包。

依赖包版本解析已针对所选基础镜像实现自动化，但用户或环境提供方仍需负责选定基础镜像、目标软件包版本、索引源以及需要移除的不兼容可选包 —— 具体的模型架构与 GPU 硬件兼容性是无法仅凭 Python 包元数据自动推导出来的。首批三件套框架便采用了彼此分离的镜像：ROLL 基础镜像内置了基于 Torch 2.10/CUDA 13 与 Transformers 5.2 的 vLLM 开发版，而 LlamaFactory 0.9.3 则要求 Transformers 版本不超过 4.52。

选定的 PJLab 镜像回执存放在 [2026-10-12-framework-images.json](../evidence/2026-10-12-framework-images.json) 中，其对应的构建配置位于 `examples/framework_images/pjlab_three_frameworks.json`。其中，LlamaFactory 镜像基于锁定摘要的 ROLL 基础镜像构建，卸载了不兼容的可选包 `apex` 与 vLLM，离线安装了 24 个哈希锁定的 wheel 包，并通过了该库 CLI 的 `train -h` 冒烟测试。vLLM 镜像采用的是经探测校验的既有预构建镜像。选定的支持 HF 本地加载的 lm-eval 镜像采用了 ROLL 基础镜像的另一独立派生分支，离线安装了 18 个哈希锁定的 wheel 包；此外还额外准备了一个包含 69 个 wheel 包的轻量级纯 CPU 版 lm-eval 镜像，供基于远端端点的评测场景使用。所有持久化的构建输入与回执文件均保存在 `control-host` 的 `/mnt/shared-storage-user/account/rsi/source/runtime/framework_images/20261012/` 目录下。

我们在 `runs/framework-trio-smoke-20261012-01` 下运行了一次独立的三方库级联工作流：LlamaFactory 0.9.3 在一个微型离线 GPT-2 模型上完成了单步 SFT 训练，并保存了一份 430 KB 的完整检查点；vLLM 在单张 H200 显卡上加载了这同一个检查点并完成了批量推理输出；lm-evaluation-harness 0.4.13 则通过其 HF 模型适配器加载该检查点，并对两道公开算术题完成了打分（`exact_match=0`，对于随机初始化的微型模型而言符合预期）。vLLM 首次尝试在 V1 多进程模式的 CUDA 初始化阶段报错失败；按运行时配置附加 `VLLM_ENABLE_V1_MULTIPROCESSING=0` 重试后顺利通过。这一实验确立了底层三方库之间的检查点交接链路。至于通过平台配置化的智能体动作、私有评测器、故障恢复以及五项研究任务协议驱动的完整端到端工作流，仍有待后续验收。

在正式恢复五项任务的研究实验之前，必须先验收通过一条完整的配置化端到端路径：构建并推送全部三个不可变镜像，在真实计算后端上完成探测校验，训练一个经授权的小型模型，使用所选推理适配器加载其产出的检查点，再使用所选评测适配器对同一检查点完成打分，随后由智能体观测反馈结果并自主决定是否提交下一轮尝试。整个过程中涉及的所有镜像摘要、源码版本、模型与数据身份标识、资源回执以及失败记录，均须完整留存于新的运行目录中。仅靠纯 CPU 测试夹具（fixture）或两道题的评测器冒烟测试，不足以作为通过该验收门禁的依据。
