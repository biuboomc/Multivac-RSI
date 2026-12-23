## Unified max tokens

`RSI_MAX_TOKENS` default **128000** (`generation_limits.DEFAULT_MAX_TOKENS`).
Overrides, first one set wins in this order: `DSH_MAX_TOKENS`, `RSI_PI_MAX_TOKENS`,
`RSI_MAX_TOKENS`. A non-positive or unparseable value falls back to the default.
**No model-name clamp:** `resolve_max_tokens` accepts `model=` but never reduces the
configured allowance because of it, so a provider's own ceiling surfaces as a provider
rejection rather than a silent downgrade.

# Agent Runner 镜像

完整镜像族规划见 [IMAGE_PLAN.md](IMAGE_PLAN.md)。

镜像名建议：`multivac-rsi-agent-runner:<tag>`。

> **多架构在线构建目标（`linux/amd64` + `linux/arm64`）**：`--target full` 依赖离线预备的 `x86_64` vendor 二进制；在 Apple Silicon（`linux/arm64`）或无离线 vendor 包的 `linux/amd64` 宿主机上，可按需直接构建 5 个内置 harness 的单引擎目标或全量合集目标：
> ```bash
> # 按单个 harness 构建（五选一：pi / codex / opencode / claude-code / dsh）
> docker build -f docker/agent-runner/Dockerfile --target pi          -t multivac-rsi-agent-runner:pi .
> docker build -f docker/agent-runner/Dockerfile --target codex       -t multivac-rsi-agent-runner:codex .
> docker build -f docker/agent-runner/Dockerfile --target opencode    -t multivac-rsi-agent-runner:opencode .
> docker build -f docker/agent-runner/Dockerfile --target claude-code -t multivac-rsi-agent-runner:claude-code .
> docker build -f docker/agent-runner/Dockerfile --target dsh         -t multivac-rsi-agent-runner:dsh .
> # 或一次打包全部 5 个内置 harness
> docker build -f docker/agent-runner/Dockerfile --target full-online -t multivac-rsi-agent-runner:full-online .
> ```
> 以上目标均自动识别 `TARGETARCH`（`amd64`/`arm64`），直接遵循 Docker 预定义代理参数（`--build-arg http_proxy=... --build-arg https_proxy=...`）；`claude-code` 仍受运行时 `RSI_ACCEPTED_PROPRIETARY_HARNESSES` 约束。

这是 Phase 1 的**运行时底座**：在隔离工作容器里启动可插拔的**开源** agent harness。
平台不绑定 DeepSeek Harness 或 Codex；通过环境变量选择适配器。

## 外部获取路径（本仓库不发布镜像）

这一节只回答一个问题：**一个拿到这个仓库的人，怎么得到 agent-runner 镜像。**

结论：**我们没有发布任何预构建镜像。** 仓库里出现的引用，无论写成哪种形状——

```
{site:registry}/multivac-rsi-agent-runner@sha256:…      一个镜像一个仓库
{site:user_images}:multivac-rsi-agent-runner@sha256:…   共用一个仓库，名字在标签里
```

——`{site:…}` 都由本地站点配置绑定，外部用户既没有那个地址也没有读权限，拉不到。写字面名字加
摘要的那些同样指向本部署自己的 registry。外部用户唯一的路径是**自己构建、推到自己的 registry、
把自己的摘要写回站点配置**。好消息是：构建所需的全部输入都是公开可得的，没有一项是专有发行物。

**引用的形状由部署决定；「必须钉摘要」不由形状决定。** 上面那种「一个镜像一个仓库」
（`<registry>/<镜像名>@sha256:…`）只是两种常见形状之一。很多 registry 不允许随便新建仓库，
那样的部署会把镜像名放进标签、共用一个仓库（`<registry>/<仓库>:<镜像名>-<标签>@sha256:…`；
本仓库已有这种先例：`{site:user_images}:posttrain-aime-roll-20261001@sha256:…`）。两种写法平台
都接受，因为 `assert_image_digest_pinned` 要求的是引用里带 `@sha256:<摘要>`——它看摘要，不看
仓库名。**浮动标签（只有 `:tag`、没有 `@sha256:`）两种形状下都被拒绝**，而且拒绝发生在
**构造**的时候：`agent_cpu_lease_spec` 在建 `LeaseSpec` 时就解析并检查镜像
（`src/multivac_rsi/agent_cpu.py:127`），模型服务契约在 `__init__` 里检查
（`src/multivac_rsi/driver_services/contract.py:181`）。带浮动标签的 **agent-runner** spec 构造不出来，所以也
没有东西能拿去申请算力。

**换形状（或换成你自己推的摘要）要动哪些被跟踪的文件。** 站点配置的
`values.agent_runner_image` 写整条引用（含 `@sha256:`）。`examples/` 下 **75 个**文件写占位符
`{site:agent_runner_image}`，它们随站点配置走、不用动；另有 **24 个**写的是字面引用
（名字 + `@sha256:` + 摘要），这些是你的工作量（有 1 个文件两者都写）：

| 要改的 | 个数 | 改什么 |
|---|---|---|
| `examples/task_packages/*/task_spec.json` | 22 | `default_image`（部分包还有 `roles.*.lease_images` 的 `env`/`worker`）写的是字面「仓库名 + `@sha256:` + 摘要」，换成你自己那条整引用 |
| `examples/run_configs/godel_gpqa_drop_configured.json` | 1 | 同一文件里既有占位符也有字面引用；只改字面那一处 |
| `examples/sites/example.json` | 1 | 模板值，摘要是全零，本来就等你填 |

另有 3 个 `examples/task_packages/*/development_records/` 下的文件也写着字面引用：那是当时的
记录、不是配置，**不要改**。

**「一个仓库 + 名字在标签里」这种形状有一个代价，别以为能省。** 标签里要带构建的 sha（例如
`…-full-claude-2.1.306-<主干短 sha>`），否则同一个标签会被多次构建复用——而覆盖一个已经推上去
的标签，等于让任何钉着「仓库:标签」的引用悄悄指向另一个镜像。所以标签带 sha 是对的，代价是
**每次重建，整段引用都变**（不只是摘要变），凡是写整段的地方都要整批改一遍。

（数字量于 2026-11-22 的主干。为什么不是「一律写占位符」：任务包的 `default_image` 今天写字面
引用，见下面「平台不提供什么」里关于任务包里那个名字的一条。）

### 从零构建需要什么

| 输入 | 来源 | 本仓库是否提供 | 外部是否可得 |
|---|---|---|---|
| 基础镜像 `python:3.12-slim` | Docker Hub 官方库 | 只在 Dockerfile 里引用 | **可得**（公开） |
| `multivac_rsi` wheel | `docker/agent-runner/wheels/multivac_rsi-0.1.0-py3-none-any.whl` | **提供**（已跟踪） | **可得**（在仓库里，也可 `pip wheel --no-deps .` 重建） |
| `multivac_rsi` 的运行时依赖 | 没有（只有 Windows 上的 `tzdata`） | — | **可得**；lean 构建因此能完全离线（`pip --no-index`） |
| DSH：`deepseek-harness-sdk==0.1.5rc1`、`deepseek-harness-runtime-bin==0.1.5rc1` | 公开 PyPI | 否（`vendor/wheels/`，gitignore） | **部分**。2026-11-05 实测 `pip download --index-url https://pypi.org/simple`：`deepseek-harness-sdk==0.1.5rc1` 取得到；`deepseek-harness-runtime-bin` 公开只有 `0.0.0.dev0`，`==0.1.5rc1` 取不到。镜像里装的就是 `0.1.5rc1`，所以 `:full` 的 DSH 这一项外部目前**复不出来**，不是像本表以前写的那样两个版本都公开可得 |
| Codex CLI `0.154.0`（linux-x64 原生） | 公开 npm `@openai/codex` | 否（`vendor/bin/codex`） | **可得** |
| Codex 自带的 `bwrap`（musl，529,776 字节） | 同一 npm tarball 的 `package/vendor/x86_64-unknown-linux-musl/codex-resources/bwrap` | **钉死 sha256**：`docker/agent-runner/bwrap.codex-digest` | **可得**，且公开 tarball 里的那个文件正好等于仓库钉的摘要 |
| OpenCode `1.18.31`（linux-x64 原生） | 公开 npm `opencode-ai` | 否（`vendor/bin/opencode`） | **可得** |
| Node `v26.8.2`（linux-x64） | `nodejs.org/dist` | 否（`vendor/bin/node`） | **可得** |
| Pi `0.85.1`：`@earendil-works/pi-coding-agent` + `{chord,pi-agent-core,pi-ai,pi-tui}` | 公开 npm | 否（`vendor/pi/`） | **可得** |
| `libatomic.so.1`（Pi/Node 在 debian slim 上需要） | Debian `libatomic1` | 否（`vendor/lib/`） | **可得** |
| Claude Code CLI（`:full`，也可用 `Dockerfile.claude-code` 加到别的 base 上） | 公开 npm `@anthropic-ai/claude-code`（本部署用 `2.1.306`） | 否（`vendor/bin/claude`） | **可得** |
| `openssh-client`、`rsync`（仅 `Dockerfile.tools`） | Debian 镜像源，构建时 apt；或 `--build-arg OFFLINE=1` 从 `docker/agent-runner/offline-packages` 装预取的 `.deb`，整个构建不跑 apt | 否（那个目录在 `.gitignore` 里，跟踪的只有一份 README） | **可得**。默认这条要联网；`OFFLINE=1` 这条不要 |
| `docker/agent-runner/vendor/` 这个目录本身 | 由上面几行拼出来 | **不提供**（`.gitignore`，几百 MB 第三方二进制） | 需自己准备；输入都公开 |
| 一个可写的、算力后端能拉到的 registry | 你自己的部署 | 不提供 | **不可得**，必须自备 |
| 模型 API 凭据 | 你自己的账号 | 不提供（凭据不进仓库、不进镜像层） | **不可得**，必须自备 |
| 本部署镜像的 `@sha256:` 摘要 | 本部署的私有 registry | 示例配置里写着字面值 | **不可得**，必须换成你自己的 |

也就是说，"外部不可得"的只有三类：我们私有 registry 里的镜像与它们的摘要、一个可写
registry、模型凭据。四个 harness 引擎（DSH、Codex、OpenCode、Pi）和 Claude Code 全部在公开
PyPI / npm 上，版本就是上表这些。

### lean（`:dev`）：只要 Docker 和 Docker Hub

`multivac_rsi` 没有运行时依赖，所以 lean 构建不需要 PyPI、不需要 apt、不需要任何 vendor 文件：

```bash
pip wheel --no-deps . -w docker/agent-runner/wheels      # 可选：仓库里已跟踪一个
docker build -f docker/agent-runner/Dockerfile --target lean \
  -t YOUR_REGISTRY/multivac-rsi-agent-runner:dev .
docker run --rm YOUR_REGISTRY/multivac-rsi-agent-runner:dev --health
```

lean 里**没有任何 harness 引擎**。镜像的 ENV 把 `RSI_HARNESS` 预设成 `dsh`（`Dockerfile`
第 22 行 base 层、第 93 行 full 层各一次），但**平台代码本身没有默认引擎**：
`harness_engine_class` 对未设 / 空 / 空白的 id 直接抛
`ValueError`（`a harness adapter id is required`），不会回落到任何引擎。所以在 lean 里即便
沿用预设的 `dsh`，`run_turn` 也会直接报错。
lean 只够 `--health`、CLI 接线检查，以及跑你自己写的 harness。

### full（`:full`）：先把公开发行物放进 gitignore 的 `vendor/`

需要的文件与它们公开的来源：

```text
docker/agent-runner/vendor/
├── bin/claude      @anthropic-ai/claude-code@2.1.306 的 linux-x64 原生构建
├── bin/codex       @openai/codex@0.154.0-linux-x64 里的原生二进制
├── bin/bwrap       同一 tarball 的 package/vendor/x86_64-unknown-linux-musl/codex-resources/bwrap
├── bin/opencode    opencode-ai@1.18.31 的 linux-x64 原生二进制
├── bin/node        node-v26.8.2-linux-x64.tar.xz 里的 bin/node
├── bin/pi          一行 sh: exec /opt/harness/bin/node /opt/harness/pi/dist/bundle/cli.js "$@"
├── pi/             @earendil-works/pi-coding-agent@0.85.1 解包（含 dist/bundle/cli.js）
│   └── node_modules/@earendil-works/{chord,pi-agent-core,pi-ai,pi-tui}@0.85.1
├── wheels/         deepseek-harness-sdk==0.1.5rc1 + deepseek-harness-runtime-bin==0.1.5rc1 及依赖
└── lib/            libatomic.so.1 与 libatomic.so.1.2.0
```

取法（任意一台有外网的 Linux x64 机器，不必是构建机）：

```bash
npm pack @openai/codex@0.154.0-linux-x64 opencode-ai@1.18.31 \
         @earendil-works/pi-coding-agent@0.85.1 \
         @earendil-works/chord@0.85.1 @earendil-works/pi-agent-core@0.85.1 \
         @earendil-works/pi-ai@0.85.1 @earendil-works/pi-tui@0.85.1
pip download --only-binary=:all: --platform manylinux2014_x86_64 --python-version 3.12 \
    -d docker/agent-runner/vendor/wheels \
    deepseek-harness-sdk==0.1.5rc1 deepseek-harness-runtime-bin==0.1.5rc1
# node: nodejs.org/dist/v26.8.2/node-v26.8.2-linux-x64.tar.xz
# libatomic: debian 的 libatomic1 包，或构建机上的 /usr/lib/x86_64-linux-gnu/libatomic.so.1*
```

`vendor/bin/bwrap` **必须**是 Codex 自带的那个，不能是发行版的 `/usr/bin/bwrap`：Codex 把期望
的 sha256 编进了二进制，不符就 `BWRAP_DIGEST_MISMATCH`，`approval=never` 也绕不过（见下面
「Codex bwrap digest」一节）。`scripts/sync-codex-bwrap.sh` 从本机已安装的 Codex 里取并对
`bwrap.codex-digest` 校验，`:full` 的 Dockerfile 在 COPY 之后再校验一次。2026-11-02 核对过：
公开 npm tarball 里那个文件的 sha256 就等于仓库钉死的 `01fb705f…`，所以外部用户按上表版本取
到的二进制一定过得了这道门——这个钉子不是只有本部署能满足的。

然后：

```bash
docker build -f docker/agent-runner/Dockerfile --target full \
  --build-arg RSI_TIP_SHA=$(git rev-parse --short HEAD) \
  --build-arg CLAUDE_CODE_VERSION=2.1.306 \
  -t YOUR_REGISTRY/multivac-rsi-agent-runner:YOUR_TAG .
```

`CLAUDE_CODE_VERSION` 没有默认值，必须写：那道断言是
`claude --version | grep -F "${CLAUDE_CODE_VERSION}"`，空值能匹配任何输出，断言就白做了。
它要等于 `vendor/bin/claude` 实际的版本，不是你希望的版本。

两个派生变体同理，`--build-arg BASE=` 填你自己刚构建并推送的镜像（带 `@sha256:`）：

- `Dockerfile.tools`：加 `ssh`、`ssh-keygen`、`rsync`，`multivac-rsi ssh` / `multivac-rsi layer ssh` 需要。
  默认走 apt，**要能访问 Debian 镜像源**。`--build-arg OFFLINE=1` 改成从
  `docker/agent-runner/offline-packages` 装预取的 `.deb`，整个构建不联网：某个部署的出口代理
  递不动大的 apt 归档（取失败 → apt 重试 → 构建进程越过 3 GiB 上限，连死三次），这条路是
  为那种环境留的，不是给日常用的捷径。

  **这一层缺了不会在构建时报错，所以它有一道出门检查。** 一个没有这三个工具的 runner 建得
  出来、推得上去、拉得下来，要等到两层运行的上层 Agent 按它自己的协议文档去 exec `ssh`
  才炸成 `No such file or directory`。实际发生过：改名之后连续四个构建都没有这一层，七个
  任务镜像一起继承了它。所以配方末尾那句
  `for tool in ssh ssh-keygen rsync; do command -v "$tool" || exit 1; done` **两条路都要过**。

  离线这条路上的闸一共三道，强度递增。2026-11-23 用三个只差一个归档的构建实测过，三个结果
  互不相同：

  | 目录内容 | 结果 | 被谁拦下 |
  |---|---|---|
  | 十二个归档，齐 | 构建成功，末尾打出三个工具的路径 | — |
  | 少一个**依赖**归档（`libkrb5-3`） | 构建失败 | `dpkg -i` 自己报 `Errors were encountered while processing` 并非零退出 |
  | 少的是**那三个工具之一**（`openssh-client`） | 构建失败 | dpkg 什么都没报，末尾那句 `command -v` 拦下的 |

  所以 `ls /offline-packages/*.deb` 那句只管"目录非空"，它是三道里最弱的一道，但不是唯一一道。

  **仓库里没有任何测试读 `offline-packages`，而且读不了。** 那个目录在 `.gitignore` 里、
  跟踪的只有一份 README，所以"这组归档对不对"只能在构建时成立，没法做成仓库里的断言。
  还有一种情况三道闸都不管：归档**齐全但多装了别的东西**。那只有拿构建结果和 base 做差集
  才看得见（差集必须正好等于装进去的那一组），而那个比对在构建脚本里，不在仓库里。
- `Dockerfile.claude-code`：把 Claude Code 加到**一个还没有它的 base** 上。`:full` 自己已经
  装了 `claude`，所以 agent-runner 不再需要这个变体；需要它的是**任务自己的 solver 镜像**
  （`{site:user_images}@sha256:…`，由任务工具链构建而非由本 Dockerfile 构建，
  `tests/test_portable_agent_runner_image.py` 的 `SOLVER_BUILDS` 里有五个不含 `claude`）。
  把 npm 原生 linux-x64 构建解包成 `<context>/package/claude`，构建本身不需要网络。

### 把自己的摘要写回配置

平台**不接受浮动 tag**：`assert_image_digest_pinned` 在申请租约之前就要求镜像引用含
`@sha256:`。推送后取你自己的摘要：

```bash
docker push YOUR_REGISTRY/multivac-rsi-agent-runner:YOUR_TAG
docker inspect --format '{{index .RepoDigests 0}}' YOUR_REGISTRY/multivac-rsi-agent-runner:YOUR_TAG
```

仓库里的示例运行配置把 `agent.worker.image`（以及 `overrides.lease_images.<role>`）写成
`{site:agent_runner_image}`：**整条**镜像引用来自站点配置的 `values.agent_runner_image`，摘要
也在里面。外部用户只在自己的站点配置里写一次，示例配置一份都不用改：

```json
"values": {
  "agent_runner_image": "YOUR_REGISTRY/multivac-rsi-agent-runner@sha256:<上一步取到的摘要>"
}
```

`examples/sites/example.json` 带这个字段的模板值（摘要是全 0 的假值），拷成本机的
`~/.config/multivac-rsi/site.json`（每台机器一份，在所有 checkout 之外）改掉即可。`load_site` 拒绝不含 `@sha256:` 的值，
所以 digest pin 仍然是唯一写法。

另一条路是配置里**不写** image：`agent.worker.image` 现在可以缺省，缺省时从
`RSI_AGENT_RUNNER_IMAGE` 取；两者都没有时的报错会把这两个位置一起说出来。显式写出的 image
仍然优先于环境变量——示例写的 `{site:agent_runner_image}` 已经是部署自己的选择，不该被某个
shell 里留下的旧变量悄悄换掉。

选 harness 的配置片段（`agent_claude_code`、`agent_codex`、`agent_ai4ai_*`、`epfl6_layer_opus55`
及几个 `layered_*_setup` 的 `base_patch`）也写 `{site:agent_runner_image}`。曾经它们各自钉死
本部署的第二个构建（`@sha256:5e94acc8`，比当时的默认镜像多一个 `claude`），一共十五处；现在
只有一个 agent-runner，五个引擎的二进制都在里面，所以片段不再需要自己的摘要，外部用户一行
都不用改。

选引擎仍然是选一个装了那个引擎的镜像，只是这件事现在由站点配置的那一个值回答。片段若要钉
**任务自己的**镜像（`{site:user_images}@sha256:…`，带 solver 工具链），那就得是一个确实装了
所选 harness 的构建：`tests/test_portable_agent_runner_image.py` 的 `RUNNER_BUILDS` /
`SOLVER_BUILDS` 记着每个构建实测装了哪些 harness 二进制，`tests/test_config_fragments.py`
和 `test_a_run_configuration_selects_a_harness_only_on_an_image_that_can_run_it` 据此检查。

### 我们还没有提供的

- **任何可公开拉取的 agent-runner 镜像。** 没有公共 registry、没有 tarball、没有
  `docker save` 的归档。外部用户必须自己构建。
- **`vendor/` 的 lock 文件。** 上表的版本是从本部署当前镜像里实测出来的（`rsi.tip_sha`
  标签只记平台 tip，不记 harness 版本），仓库里没有一份可被校验的 vendor 清单；除 `bwrap`
  以外的 vendor 二进制也没有钉死的哈希。
- **一个以上的 agent-runner 构建。** 这里只有一个在用（`@sha256:7c6423d2`，2026-11-23 起，从主干 `df7153c5` 构建；Claude Code 2.1.306）：
  本 Dockerfile 的 `--target full`（五个引擎的二进制都来自这一个文件）再加 `Dockerfile.tools`
  一层 apt。运行配置、配置片段和任务包都只认这一个；外部用户同样只需要一个构建，但它必须装齐
  五个引擎的二进制，否则选 harness 又会落到一个起不来的镜像上。
  它上一版 `@sha256:63dddabe`（主干 `c5030408`，2026-11-22）是第一个 wheel、命令和 import 都已改名的构建，装的引擎相同；再上一版 `@sha256:14705c4c`（2026-11-15 起）是改名前的最后一个，wheel 带 `image_tokens_per_image`；再往前 `@sha256:f94bbcf9`（`all-five-f9832f87`）装的引擎相同，只是 Claude Code 和 wheel 较旧。
  再上一版（`@sha256:5e94acc8`）的 `claude` 是构建**之后**叠的一层
  （`Dockerfile.claude-code` 叠在 `Dockerfile.tools` 叠在 `:full` 上），仓库里没有任何一个
  Dockerfile 能产出它，`--target full` 重建出来的镜像仍然起不了 claude-code。现在 `:full`
  自己就装 `claude`，只有 ssh/rsync 那层还是派生的——因为只有它需要联网 apt。
- **任务包里一个能拉取的 runner 名字（已知不一致，暂不改；2026-11-22 量实）。** 任务包的
  `default_image`（部分包还有 `roles.*.lease_images` 的 env/worker）写的是
  `<仓库名>@sha256:<摘要>`——一个不带 registry 的仓库名加摘要。**向 registry 问过**：那个摘要
  在那个仓库里答 *not found*，它实际只在本部署的用户镜像仓库里解析（见
  `WHERE_EACH_RUNNER_LIVES` 的注释，以及那里记下的「这个表只和仓库里的文件对账、从不和
  registry 对账」这条已知缺口）。这样写的引用共 **43 处、分布在 22 个文件**（21 个任务包 +
  `docs/DIRECT_SSH.md`），在 `tests/test_portable_agent_runner_image.py` 的
  `REFERENCES_THAT_RESOLVE_NOWHERE` 里按确切处数登记——多一处是新错，少一处是修好了，两种
  情况都得有人把数字挪动。
  **运行主路不受影响**：Agent 的 worker 镜像来自 `{site:agent_runner_image}`，script lease 自
  6140d6c7 起先用运行的 `lease_images.env`/`worker`。**但有五条路会回落到包里那个值**——
  `services.py` 里未指定镜像的 train/infer/env lease（`:282`/`:376`/`:429`）、`verify.py:82`、
  以及没有 `lease_images` 的 script lease（`script_lease.py:236`）——它们都**不经过**
  `assert_image_digest_pinned`（那只在 `agent_cpu.py:127` 和
  `driver_services/contract.py:181`），所以不会被早拒，而是在拉镜像时失败，**只在 lease 变成
  FAILED 时才看得见**。
  **这 22 个文件里的摘要指的是上一个构建**（`PRE_RENAME_RUNNER`），不是站点值指的那个；实际
  用哪个镜像由运行配置 / 站点值决定。为什么不顺手换成新摘要：仓库名照样不对，换完只是把一个
  错的引用指向另一个它同样不在的地方。真正的修法是**任务包也写 `{site:agent_runner_image}`、
  由包加载时绑定站点值**——那是行为改动，要有自己的测试，单独一批做。
- **模型凭据。** 五个引擎都要你自己的 API key，只经站点配置的 `credential_files` 进控制
  器环境，不进镜像层、不进 argv、不进日志。

## Tip 刷新（ENV_NAIL / Host timeout·hint → 预构建 wheel → 镜像）

Host tip 链：`4ce37be`（nail TIMEOUT/HINT=0）+ **ENV_NAIL**（policy 同级注入 + live env 证据 + fail-closed + cli_glue/gateway 1s 夹修复）。源码落地后镜像 `root_v2` 仍可能装旧 wheel — **必须**重建。

内容基线 LABEL 默认仍可 stamp `4ce37be`（timeout/hint 语义）；ENV_NAIL tip 重建时建议 `--build-arg RSI_TIP_SHA=$(git rev-parse --short HEAD)`。

### Digest pin（7a38b08-r1 硬门）

**Checklist:** LeaseSpec / run config 的 `agent.worker.image` 与 `overrides.lease_images` **必须**含 `@sha256:`；纯 `:root_v2` 在 agent_cpu / nails 路径 **fail-closed**（`assert_image_digest_pinned`，lease 前 raise）。Env 覆盖 `RSI_AGENT_RUNNER_IMAGE` 允许，但同样必须含 `@sha256:`。live_env `compute.get` 失败时，若设 `evidence_dir`，先落盘 `exec_stdout.txt` / `exec_stderr.txt`（及 `WORKER_LIVE_ENV_JSON=` 行）再 raise。

默认钉死（Host inspect PASS digest）：

```text
registry.example/project-gpu/multivac-rsi-agent-runner@sha256:a398b660725806ccd42a6d3b9c7cf9d2967d1d5f8b7f02654b1b8c9026ae8677
```

（docker 兼容亦可 `…:root_v2@sha256:a398b660…`；浮动 tag alone 禁止（必须带 @sha256:）。）

**必须**在 tip 后重建并推送（tag 仍可用；LeaseSpec 用 digest）：

```text
registry.example/project-gpu/multivac-rsi-agent-runner:root_v2
```

（push tag 后更新 run config 里
该角色的镜像；包里只留仓库名加摘要，registry 由 `{site:…}` 给出，见 `docs/TASK_PACKAGE_FORMAT.md`。
`extra.agent_runner_image` 已删除：平台没有任何代码读它。）

源码里**没有**镜像常量：`agent_cpu.resolve_agent_runner_image` 只从传入的 image 或
`RSI_AGENT_RUNNER_IMAGE` 取，两者都没有就 raise（`agent runner image is required`，报错里会
说清该设哪个站点值、哪个环境变量），不含 `@sha256:` 也 raise，未绑定的 `{site:…}` 同样 raise。
所以镜像只有两个来源：run config（其值通常来自站点配置的 `values.agent_runner_image`）和那个
环境变量。

容器内安装的代码须满足：

- `RSI_TURN_TIMEOUT_S<=0` → `CliHarnessGlue.turn_timeout_s()` 返回 `None`（不杀 turn）
- `RSI_CODEX_COMPUTE_HINT=0`（且 `RSI_AGENT_GATE` 已设）→ `CodexHarness._augment_prompt` **不**追加 env 四步 lease/connect 块；`HINT=1` 时追加
- Worker 启动写 `.rsi/worker_live_env.json`（TIMEOUT/HINT / resolved_turn_timeout_s / multivac_rsi.__file__·version / sys.path[0]；无密钥）。验活：拷回 Host 看 `resolved_turn_timeout_s` 是否为 `null`
- nail=`0` 但 `turn_timeout_s()` 非 `None` → runner **fail-closed**（侦测 stale wheel）

重建步骤（仓库根）：

```bash
# 1) 刷新离线 wheel（覆盖 docker/agent-runner/wheels/multivac_rsi-*.whl）
#    在仓库里直接 pip wheel 会复用 setuptools 的 build/lib，那个目录保留着已删除
#    的模块，于是 wheel 里会多出源码里早没有的文件（实测：2026-11-04 的 779c167a
#    删掉了 src/multivac_rsi/layers.py，而 build/lib/multivac_rsi/layers.py 仍在，被打进了
#    wheel）。所以从一份只含已跟踪文件的导出里构建：
export=$(mktemp -d) && git archive HEAD | tar -x -C "$export"
(cd "$export" && pip wheel . --no-deps -w docker/agent-runner/wheels)
cp "$export"/docker/agent-runner/wheels/multivac_rsi-*.whl docker/agent-runner/wheels/
# 不要把 TMPDIR 指到 /mnt/shared-storage-user（fuseblk）：pip 装构建依赖会报
# OSError(19, 'No such device')。
# 本地契约：pytest tests/test_agent_runner_wheel_contract.py
# 两条都要过：第一条验打包的模块是当前源码，第二条验打包集合与已跟踪集合一致。
# 因此：**任何改动 src/multivac_rsi 的提交都要在同一轮里重建 wheel**，否则这两条立刻
# 变红。不是可选的收尾动作——wheel 是跟踪文件，它和源码的落差就是这么攒出来的。
# 2) 在有 Docker 的机器（control-host）build/push；建议 stamp tip sha
sudo docker build --no-cache -f docker/agent-runner/Dockerfile --target full \
  --build-arg RSI_TIP_SHA=$(git rev-parse --short HEAD) \
  -t registry.example/project-gpu/multivac-rsi-agent-runner:root_v2 .
# lean 同理 --target lean
sudo docker push registry.example/project-gpu/multivac-rsi-agent-runner:root_v2
```

本仓库提交 wheel + 文档 + 契约测试；**不在助手环境真 docker build/push**。

**硬门（db8fd42-r1）：** 仅验 `LABEL rsi.tip_sha` 不够 — 必须 `docker build --no-cache` 打断 wheels/`pip install` 层，并用 `multivac_rsi.agent_runner_gate.assert_image_tip_semantics(image)` / `assert_committed_wheel_tip_semantics()` 确认 `TIMEOUT=0→turn_timeout_s() is None`、存在 `dump_worker_live_env`、`HINT=0` 不注入四步。过硬门再请批窗；本 tip 不在助手环境 docker push。

### Codex bwrap digest（BWRAP_DIGEST_MISMATCH）

Codex CLI（如 `@openai/codex@0.154.0`）把期望的 bubblewrap sha256 **编进二进制**；sandbox 启动时校验 `/opt/harness/bin/bwrap`。digest 不符 → `BWRAP_DIGEST_MISMATCH`，`approval=never` **无法绕过**。

- **钉文件（进仓库）：** `docker/agent-runner/bwrap.codex-digest` → `sha256:01fb705f067bd5365b63d8ad2323a61c8d007733ca5e649437e086f3fb9935d8`
- **正确二进制：** 与镜像内 Codex **同版**的 `codex-resources/bwrap`（npm `@openai/codex-linux-x64` … `/vendor/x86_64-unknown-linux-musl/codex-resources/bwrap`，约 530KB musl）
- **禁止：** 系统 `/usr/bin/bwrap` / distro bubblewrap 0.6.x（约 72KB；本仓库曾误 vendor，got=`d7880722…`）
- **本地同步：** `bash scripts/sync-codex-bwrap.sh`（写 `vendor/bin/bwrap`，gitignore；对钉校验）
- **构建硬门：** `:full` Dockerfile 在 COPY 后 `sha256sum` 与钉比对，不匹配则 build fail
- **重建：** bwrap 变更必须 `docker build --no-cache --target full`（COPY 层缓存会留下旧二进制），再 push `:root_v2` 并更新 run config / `RSI_AGENT_RUNNER_IMAGE` 的 `@sha256:` pin
- **契约：** `pytest tests/test_bwrap_codex_digest.py`



## 构建

在有 Docker 的机器上（例如 `control-host`），于仓库根目录：

```bash
# lean / :dev（仅 multivac_rsi，不含引擎）
docker build -f docker/agent-runner/Dockerfile --target lean -t multivac-rsi-agent-runner:dev .
# full（+ 五个引擎的二进制：claude / codex / opencode / pi 的 CLI 与 node，+ deepseek-harness-sdk 的 wheel）
docker build -f docker/agent-runner/Dockerfile --target full -t multivac-rsi-agent-runner:full .
```

`:full` 不在构建机拉网：把 Linux x64 引擎二进制和 DSH wheel 放到 `docker/agent-runner/vendor/`（该目录 gitignore）。`multivac_rsi` 仍走预构建 wheel。

## 在 control-host 上构建（当前路径）

本机与助手云电脑通常没有 Docker。推荐：

1. 在仓库根准备好 `docker/agent-runner/wheels/*.whl`（`pip wheel . -w docker/agent-runner/wheels`）
2. 经 Mac 跳板拷到 `control-host` 后执行：

```bash
sudo docker build -f docker/agent-runner/Dockerfile --target lean -t multivac-rsi-agent-runner:dev .
sudo docker build -f docker/agent-runner/Dockerfile --target full -t multivac-rsi-agent-runner:full .
sudo docker run --rm multivac-rsi-agent-runner:full --health
sudo docker run --rm -e RSI_HARNESS=codex multivac-rsi-agent-runner:full --list
```

镜像留在 **control-host** 的 Docker 里。

## 运行（冒烟）

```bash
docker run --rm multivac-rsi-agent-runner:dev --health
docker run --rm multivac-rsi-agent-runner:full --health
docker run --rm -e RSI_HARNESS=dsh multivac-rsi-agent-runner:full --prompt "hello"
```

镜像 ENV 预设 `RSI_HARNESS=dsh`（平台代码无默认，见下面「配置」一节）。`:full` 里五个引擎
的二进制都在，可切 `codex`/`opencode`/`pi`/`claude-code`；但 `claude-code` **装得上不等于用得
上**，仍须由 `RSI_ACCEPTED_PROPRIETARY_HARNESSES` 按精确 id 点名才允许——镜像归镜像，许可归
许可，这两件事是分开的。`run_turn` 会调各引擎非交互 CLI（无 API key
时真实模型调用会失败，但 argv/进程接线已通）。

```bash
docker run --rm -e RSI_HARNESS=codex multivac-rsi-agent-runner:full --prompt "ping"
```

## 配置

| 变量 | 含义 | 默认 |
|---|---|---|
| `RSI_HARNESS` | 引擎 id。已注册的五个：`claude-code`/`codex`/`dsh`/`opencode`/`pi`（权威清单：`python -m multivac_rsi.harness_engine`，只打印名字与要求，不打印值）。`claude-code` **不是开源**，`require_open_source` 会拒绝它，除非 `RSI_ACCEPTED_PROPRIETARY_HARNESSES` 用逗号分隔的列表按**精确 id** 点名（读进程环境变量，不是运行配置字段）| 平台代码**无默认**（未设即报错）；本镜像的 ENV 预设 `dsh` |
| `RSI_WORKDIR` | 容器内工作目录 | `/workspace` |
| `RSI_PROMPT` | 未传 `--prompt` 时的一次性提示 | 无默认；未设即只发 opening brief。（`health-check` 不是默认值，只是 `prepare_turn_prompt` 与空串同等对待的占位串）|
| `RSI_TURN_TIMEOUT_S` | 单次 `run_turn` 超时秒数 | `600` |
| `RSI_OPENCODE_MODEL` / `RSI_OPENCODE_PROVIDER` | OpenCode `-m provider/model`（裸 model 时默认 provider=`newapi`） | 空 |
| `RSI_CODEX_MODEL` / `RSI_CODEX_BASE_URL` | Codex：有 base URL 时写入 `CODEX_HOME/config.toml` 的 `model` + 自定义 `model_providers`（也可复用 `OPENAI_MODEL` / `OPENAI_BASE_URL`）；无 base URL 时仍可用 `-c model=` | 空 |
| `RSI_CODEX_PROVIDER` | 自定义 provider id（写入 `model_provider` / `[model_providers.<id>]`） | `newapi` |
| `DSH_MODEL` / `DSH_PROVIDER` | DeepSeek Harness SDK model/provider（NewAPI 需自定义 llm-pi-ai Cordis 配置，见下方） | 空 |

适配器已注册：`claude-code`/`codex`/`dsh`/`opencode`/`pi`（`claude-code` 另需 `RSI_ACCEPTED_PROPRIETARY_HARNESSES` 点名）；引擎未安装时 turn 直接报错。`:full` 把引擎装进 `/opt/harness` 与 site-packages；行为面仍在 `/workspace/harness/<id>/{profile,plugins,skills}`，用 Archive 快照/回滚，日常自改不靠镜像重建。


## :full bake checklist (Pi + libatomic)

`docker/agent-runner/vendor/` is **gitignored**. Do not `git add -f` binaries or
`node_modules`. Sync blobs via tarball / rsync; commit only Dockerfile, docs,
scripts, and the multivac_rsi wheel under `docker/agent-runner/wheels/` when needed.

### Prepare on a machine with the artifacts (this box / Mac)

1. **libatomic** (Pi/Node on debian slim):
   ```bash
   mkdir -p docker/agent-runner/vendor/lib
   cp -a /usr/lib/x86_64-linux-gnu/libatomic.so.1* docker/agent-runner/vendor/lib/
   # or from a deb-extracted tree / prior sync
   ```
2. **Pi `@earendil-works` modules** (e.g. from `pi-earendil-modules.tgz`):
   ```bash
   mkdir -p docker/agent-runner/vendor/pi/node_modules/@earendil-works
   tar xzf pi-earendil-modules.tgz -C docker/agent-runner/vendor/pi/node_modules/@earendil-works
   # expect: chord, pi-agent-core, pi-ai, pi-tui (e.g. 0.85.1)
   ```
3. **Also required for `:full`** (unchanged): `vendor/bin/{codex,opencode,node,pi,bwrap}`,
   (`bwrap` = **Codex-bundled** `codex-resources/bwrap` matching `bwrap.codex-digest`;
   **never** system `/usr/bin/bwrap` — see § Codex bwrap digest). Sync: `bash scripts/sync-codex-bwrap.sh`.
   `vendor/wheels/` (DSH SDK + deps), and `docker/agent-runner/wheels/multivac_rsi-*.whl`.
4. **Dockerfile**: `COPY docker/agent-runner/vendor/pi/` → `/opt/harness/pi/`
   (includes `node_modules/...`). Build verifies the four packages exist.
5. Pack sync (example):
   ```bash
   tar czf rsi-full-vendor-sync.tgz \
     docker/agent-runner/Dockerfile \
     docker/agent-runner/wheels/*.whl \
     docker/agent-runner/vendor/lib \
     docker/agent-runner/vendor/pi/node_modules/@earendil-works \
     docs/AGENT_RUNNER_IMAGE.md docs/HARNESS_NEWAPI.md \
     scripts/hdev-rebuild-full.sh
   # rename scripts → runs/ on extract if desired
   ```

### Rebuild on control-host (via Mac jump host)

```bash
# on Mac: scp sync tarball to control-host, extract into build tree
ssh control-host 'cd ~/rsi-platform-build && bash runs/hdev-rebuild-full.sh .'
# or: sudo docker build -f docker/agent-runner/Dockerfile --target full -t multivac-rsi-agent-runner:full .
sudo docker run --rm multivac-rsi-agent-runner:full --health
# Pi modules + libatomic smoke:
sudo docker run --rm --entrypoint bash multivac-rsi-agent-runner:full -c \
  'ls /opt/harness/pi/node_modules/@earendil-works; test -f /opt/harness/lib/libatomic.so.1'
```

## :full 离线 vendor（control-host 无外网时）

把下面放到 `docker/agent-runner/vendor/`（已 gitignore，不进仓库）：

- `bin/codex`、`bin/opencode`、`bin/node`、`bin/pi`（Linux x64 原生/包装）
- `bin/bwrap`：**必须** Codex 同版 `codex-resources/bwrap`（`scripts/sync-codex-bwrap.sh`），禁系统 bubblewrap；钉见 `bwrap.codex-digest`
- `pi/`（`@earendil-works/pi-coding-agent` 解包目录）
- `wheels/`：`deepseek-harness-sdk` + `deepseek-harness-runtime-bin`（manylinux x86_64）及其依赖（pydantic 等）

Mac 上可从 npm / PyPI 下载后经 SSH 同步到 control-host 再 `docker build --target full`。


## 外网：容器内置 control-host mihomo 代理

镜像已默认写入（引擎会自动读这些变量，**不必**再手动 `export` / `-e HTTP_PROXY`）：

| 变量 | 默认 |
|---|---|
| `HTTP_PROXY` / `HTTPS_PROXY` / `http_proxy` / `https_proxy` | `http://198.51.100.11:17890` |
| `ALL_PROXY` / `all_proxy` | `socks5h://198.51.100.11:17891` |
| `NO_PROXY` / `no_proxy` | 本机 + `10.0.0.0/8` + `.example` 等 |

对应 control-host 宿主机 IP `198.51.100.11` 上的 mihomo mixed / SOCKS（`allow-lan` + `bind-address: 0.0.0.0`）。容器默认桥接网络也可直连该地址，**不必**再手动传 `-e HTTP_PROXY`：

```bash
# mihomo 需在宿主机运行中；镜像已内置代理地址
sudo docker run --rm \
  -e RSI_HARNESS=opencode \
  multivac-rsi-agent-runner:full --prompt "ping"
```

换地址：`-e HTTP_PROXY=...` 覆盖（Host `collect_worker_env` / 启动 `-e` 优先于镜像 ENV）。IP 若变更，重建镜像或运行时覆盖环境变量。

一般镜像用途可 `-e RSI_DISABLE_PROXY=1` 关闭代理。pack1 对 `RSI_DISABLE_PROXY` 的禁令曾由
`scripts/rsibench_gpqa_agent_cpu_launch.py` 执行，**该脚本已在 `3518845e` 删除**，现在仓库里
没有任何代码强制这条禁令；它只留在
`examples/task_packages/rsibench_gpqa_diamond/development_records/` 的历史检查单里。worker 仍
应走 mihomo 的 mixed / SOCKS 端口。

`docker build` 拉外网时可 `-e`/`--build-arg` 使用同一代理，或 `--network=host`。

## 隔离约定

- 不挂载宿主机 Docker socket（entrypoint 检测到 `/var/run/docker.sock` 会直接退出）。
- 不写入 registry / API 密钥到镜像层。
- 非 root 用户 `rsi`（uid 10001）运行。


## TODO / known blockers

### Pi `libatomic.so.1`

`/opt/harness/bin/pi`（Node 包装）在 debian slim 上需要 `libatomic.so.1`。
`:full` 已改为从 `docker/agent-runner/vendor/lib/` 拷贝该库并设置 `LD_LIBRARY_PATH=/opt/harness/lib`（仍不跑 apt）。

准备 vendor 时请带上 `lib/libatomic.so.1`（及 `libatomic.so.1.2.0`）；本仓库构建机可从宿主机
`/usr/lib/x86_64-linux-gnu/libatomic.so.1*` 复制。重建 `:full` 后 Pi 应能启动。

### NewAPI / Codex / OpenCode / DSH / Pi notes

- **Codex + NewAPI**：必须写自定义 `model_providers.<id>`（`base_url` + `env_key = "OPENAI_API_KEY"` + `wire_api = "responses"`），并由 runner 设置 `CODEX_HOME=<workdir>/.codex`。不要用内置 `openai_base_url`（会走 ChatGPT 登录路径 → 401）。有 base URL 时**不要**传 `--ignore-user-config`。
- **直连 NewAPI**（非 pack1 launch）：关闭镜像内置 mihomo 代理，`-e RSI_DISABLE_PROXY=1`。pack1 agent_cpu launch **forbid** `RSI_DISABLE_PROXY`。
- **OpenCode**：需要可写的 `XDG_CONFIG`（或等价配置目录），否则 provider 配置无法落盘。
- **DSH**：用默认 `deepseek-official` + `OPENAI_BASE_URL`/`DEEPSEEK_BASE_URL` + key；**禁止** `DSH_PROVIDER=openai`。`max_tokens` 走 `resolve_max_tokens`，即上面「Unified max tokens」那一套（默认 **128000**，用 `DSH_MAX_TOKENS` 覆盖）；有 base URL 时**没有** 8192 这样的另一套默认，也没有按模型名的上限钳制——端点自己的上限由端点拒绝来体现。
- **Pi vendor**：需 `node_modules/@earendil-works/chord`（及 `pi-agent-core`/`pi-ai`/`pi-tui`）+ `libatomic`；详见 [HARNESS_NEWAPI.md](HARNESS_NEWAPI.md)。

See also [HARNESS_NEWAPI.md](HARNESS_NEWAPI.md).

### DSH + NewAPI

默认 SDK 组合注册的是 `deepseek-official`（读 `DEEPSEEK_API_KEY` / `DEEPSEEK_BASE_URL`）。
OpenAI-compatible NewAPI 需要 Cordis/`llm-pi-ai` 自定义 provider（`api: openai-completions` + `baseURL`），不能只靠 `DSH_PROVIDER=openai`。



## Non-stub smoke (control-host)

`scripts/e2e-option-a-nonstub-smoke.sh` was deleted in `3518845e`. The non-stub smoke that
exists is the real-rjob full loop, which also defaults to **codex**:

```bash
HARNESS=codex MULTI_IN_TURN=3 bash scripts/e2e-nonstub-rjob-full-loop.sh
```

(It takes `MULTI_IN_TURN`, not `STEPS`, and syncs the tree to the control host itself.)

`:full` must include `/opt/harness/bin/bwrap` whose sha256 matches
`docker/agent-runner/bwrap.codex-digest` (Codex-bundled, not system bwrap).
The smoke adds `--cap-add=SYS_ADMIN --security-opt seccomp=unconfined` for
nested bwrap on control-host kernels that deny unprivileged userns. Credentials: host
`~/newapi-harness.env` only — never commit or log keys.
## Local Docker / macOS (Colima) Notes

- **No private `registry:2` needed for local Docker runs**: When `compute.backend == "docker"`, you can either put a locally built tag (e.g., `multivac-rsi-agent-runner:codex`) directly in `agent.worker.image` — the platform automatically resolves and pins it via `docker image inspect` to its immutable `RepoDigest` or `sha256:<64hex>` Image ID at launch time — or put that `sha256:<64hex>` Image ID directly in `site.json`'s `values.agent_runner_image`. Remote backends (`rjob`, etc.) still strictly require registry digests (`<repo>@sha256:<digest>`).
- **Host gateway resolution (`host.docker.internal`)**: `DockerSiblingBackend` automatically passes `--add-host host.docker.internal:host-gateway` for non-`NONE` network leases, so containers on Colima / Lima / Linux Docker Engine can reach the host proxy without manual `dnsmasq` or gateway IP hardcoding.
- **Layered runs on Docker**: Local Docker containers do not run `sshd`; set `task_setup.options.evaluation.options.lower_ssh: false` for multi-layer Docker runs (preflight refuses `lower_ssh: true` on `backend: "docker"`).
- **Codex sandbox inside `--cap-drop ALL` containers**: `compute_worker` automatically defaults `RSI_CODEX_SANDBOX=danger-full-access` because the container lease itself is the sandbox.
- **Colima mount & disk sizing**: Colima only auto-mounts `$HOME` by default. If your workspace lives outside `$HOME`, start Colima with `--mount <workspace_path>:w`, and allocate at least `--disk 20` if building multiple harness targets locally.
- **Training / Inference / Evaluation framework images (42 frameworks)**: see [`docker/frameworks/README.md`](../../docker/frameworks/README.md) for public, self-contained Dockerfiles (`Dockerfile.gpu-base`, `Dockerfile.training`, `Dockerfile.inference`, `Dockerfile.evaluation`) and `manifest.json`.
