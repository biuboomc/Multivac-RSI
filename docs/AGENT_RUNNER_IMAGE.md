## Unified max tokens

`RSI_MAX_TOKENS` default **65536** (64k). Overrides: `DSH_MAX_TOKENS`, `RSI_PI_MAX_TOKENS`.
Gemini models are clamped to **65536** (API upper bound exclusive 65537).

# Agent Runner 镜像

完整镜像族规划见 [IMAGE_PLAN.md](IMAGE_PLAN.md)。

镜像名建议：`rsiplat-agent-runner:<tag>`。

这是 Phase 1 的**运行时底座**：在隔离工作容器里启动可插拔的**开源** agent harness。
平台不绑定 DeepSeek Harness 或 Codex；通过环境变量选择适配器。

## Tip 刷新（ENV_NAIL / Host timeout·hint → 预构建 wheel → 镜像）

Host tip 链：`4ce37be`（nail TIMEOUT/HINT=0）+ **ENV_NAIL**（policy 同级注入 + live env 证据 + fail-closed + cli_glue/gateway 1s 夹修复）。源码落地后镜像 `root_v2` 仍可能装旧 wheel — **必须**重建。

内容基线 LABEL 默认仍可 stamp `4ce37be`（timeout/hint 语义）；ENV_NAIL tip 重建时建议 `--build-arg RSI_TIP_SHA=$(git rev-parse --short HEAD)`。

### Digest pin（7a38b08-r1 硬门）

**Checklist:** LeaseSpec / run config 的 `agent.worker.image` 与 `overrides.lease_images` **必须**含 `@sha256:`；纯 `:root_v2` 在 agent_cpu / nails 路径 **fail-closed**（`assert_image_digest_pinned`，lease 前 raise）。Env 覆盖 `RSI_AGENT_RUNNER_IMAGE` 允许，但同样必须含 `@sha256:`。live_env `compute.get` 失败时，若设 `evidence_dir`，先落盘 `exec_stdout.txt` / `exec_stderr.txt`（及 `WORKER_LIVE_ENV_JSON=` 行）再 raise。

默认钉死（Host inspect PASS digest）：

```text
registry.example/project-gpu/rsiplat-agent-runner@sha256:a398b660725806ccd42a6d3b9c7cf9d2967d1d5f8b7f02654b1b8c9026ae8677
```

（docker 兼容亦可 `…:root_v2@sha256:a398b660…`；浮动 tag alone 禁止（必须带 @sha256:）。）

**必须**在 tip 后重建并推送（tag 仍可用；LeaseSpec 用 digest）：

```text
registry.example/project-gpu/rsiplat-agent-runner:root_v2
```

（push tag 后更新 run config 里
该角色的镜像；包里只留仓库名加摘要，registry 由 `{site:…}` 给出，见 `docs/TASK_PACKAGE_FORMAT.md`。
`extra.agent_runner_image` 已删除：平台没有任何代码读它。）

源码里**没有**镜像常量：`agent_cpu.resolve_agent_runner_image` 只从传入的 image 或
`RSI_AGENT_RUNNER_IMAGE` 取，两者都没有就 raise（`agent runner image is required`），
不含 `@sha256:` 也 raise。所以镜像只有两个来源：run config 和那个环境变量。

容器内安装的代码须满足：

- `RSI_TURN_TIMEOUT_S<=0` → `CliHarnessGlue.turn_timeout_s()` 返回 `None`（不杀 turn）
- `RSI_CODEX_COMPUTE_HINT=0`（且 `RSI_AGENT_GATE` 已设）→ `CodexHarness._augment_prompt` **不**追加 env 四步 lease/connect 块；`HINT=1` 时追加
- Worker 启动写 `.rsi/worker_live_env.json`（TIMEOUT/HINT / resolved_turn_timeout_s / rsiplat.__file__·version / sys.path[0]；无密钥）。验活：拷回 Host 看 `resolved_turn_timeout_s` 是否为 `null`
- nail=`0` 但 `turn_timeout_s()` 非 `None` → runner **fail-closed**（侦测 stale wheel）

重建步骤（仓库根）：

```bash
# 1) 刷新离线 wheel（覆盖 docker/agent-runner/wheels/rsiplat-*.whl）
pip wheel . -w docker/agent-runner/wheels
# 本地契约：pytest tests/test_agent_runner_wheel_contract.py
# 2) 在有 Docker 的机器（control-host）build/push；建议 stamp tip sha
sudo docker build --no-cache -f docker/agent-runner/Dockerfile --target full \
  --build-arg RSI_TIP_SHA=$(git rev-parse --short HEAD) \
  -t registry.example/project-gpu/rsiplat-agent-runner:root_v2 .
# lean 同理 --target lean
sudo docker push registry.example/project-gpu/rsiplat-agent-runner:root_v2
```

本仓库提交 wheel + 文档 + 契约测试；**不在助手环境真 docker build/push**。

**硬门（db8fd42-r1）：** 仅验 `LABEL rsi.tip_sha` 不够 — 必须 `docker build --no-cache` 打断 wheels/`pip install` 层，并用 `rsiplat.agent_runner_gate.assert_image_tip_semantics(image)` / `assert_committed_wheel_tip_semantics()` 确认 `TIMEOUT=0→turn_timeout_s() is None`、存在 `dump_worker_live_env`、`HINT=0` 不注入四步。过硬门再请批窗；本 tip 不在助手环境 docker push。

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
# lean / :dev（仅 rsiplat，不含引擎）
docker build -f docker/agent-runner/Dockerfile --target lean -t rsiplat-agent-runner:dev .
# full（+ Node CLIs: codex/opencode/pi + deepseek-harness-sdk）
docker build -f docker/agent-runner/Dockerfile --target full -t rsiplat-agent-runner:full .
```

`:full` 不在构建机拉网：把 Linux x64 引擎二进制和 DSH wheel 放到 `docker/agent-runner/vendor/`（该目录 gitignore）。`rsiplat` 仍走预构建 wheel。

## 在 control-host 上构建（当前路径）

本机与助手云电脑通常没有 Docker。推荐：

1. 在仓库根准备好 `docker/agent-runner/wheels/*.whl`（`pip wheel . -w docker/agent-runner/wheels`）
2. 经 Mac 跳板拷到 `control-host` 后执行：

```bash
sudo docker build -f docker/agent-runner/Dockerfile --target lean -t rsiplat-agent-runner:dev .
sudo docker build -f docker/agent-runner/Dockerfile --target full -t rsiplat-agent-runner:full .
sudo docker run --rm rsiplat-agent-runner:full --health
sudo docker run --rm -e RSI_HARNESS=codex rsiplat-agent-runner:full --list
```

镜像留在 **control-host** 的 Docker 里。

## 运行（冒烟）

```bash
docker run --rm rsiplat-agent-runner:dev --health
docker run --rm rsiplat-agent-runner:full --health
docker run --rm -e RSI_HARNESS=dsh rsiplat-agent-runner:full --prompt "hello"
```

默认 `RSI_HARNESS=dsh`。`:full` 里可切 `codex`/`opencode`/`pi`；`run_turn` 会调各引擎非交互 CLI（无 API key 时真实模型调用会失败，但 argv/进程接线已通）。

```bash
docker run --rm -e RSI_HARNESS=codex rsiplat-agent-runner:full --prompt "ping"
```

## 配置

| 变量 | 含义 | 默认 |
|---|---|---|
| `RSI_HARNESS` | 开源 harness 适配器 id：`dsh`/`codex`/`opencode`/`pi` | 无（必须指定） |
| `RSI_WORKDIR` | 容器内工作目录 | `/workspace` |
| `RSI_PROMPT` | 未传 `--prompt` 时的一次性提示 | `health-check` |
| `RSI_TURN_TIMEOUT_S` | 单次 `run_turn` 超时秒数 | `600` |
| `RSI_OPENCODE_MODEL` / `RSI_OPENCODE_PROVIDER` | OpenCode `-m provider/model`（裸 model 时默认 provider=`newapi`） | 空 |
| `RSI_CODEX_MODEL` / `RSI_CODEX_BASE_URL` | Codex：有 base URL 时写入 `CODEX_HOME/config.toml` 的 `model` + 自定义 `model_providers`（也可复用 `OPENAI_MODEL` / `OPENAI_BASE_URL`）；无 base URL 时仍可用 `-c model=` | 空 |
| `RSI_CODEX_PROVIDER` | 自定义 provider id（写入 `model_provider` / `[model_providers.<id>]`） | `newapi` |
| `DSH_MODEL` / `DSH_PROVIDER` | DeepSeek Harness SDK model/provider（NewAPI 需自定义 llm-pi-ai Cordis 配置，见下方） | 空 |

适配器已注册：`dsh`/`codex`/`opencode`/`pi`；引擎未安装时 turn 直接报错。`:full` 把引擎装进 `/opt/harness` 与 site-packages；行为面仍在 `/workspace/harness/<id>/{profile,plugins,skills}`，用 Archive 快照/回滚，日常自改不靠镜像重建。


## :full bake checklist (Pi + libatomic)

`docker/agent-runner/vendor/` is **gitignored**. Do not `git add -f` binaries or
`node_modules`. Sync blobs via tarball / rsync; commit only Dockerfile, docs,
scripts, and the rsiplat wheel under `docker/agent-runner/wheels/` when needed.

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
   `vendor/wheels/` (DSH SDK + deps), and `docker/agent-runner/wheels/rsiplat-*.whl`.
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
# or: sudo docker build -f docker/agent-runner/Dockerfile --target full -t rsiplat-agent-runner:full .
sudo docker run --rm rsiplat-agent-runner:full --health
# Pi modules + libatomic smoke:
sudo docker run --rm --entrypoint bash rsiplat-agent-runner:full -c \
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
  rsiplat-agent-runner:full --prompt "ping"
```

换地址：`-e HTTP_PROXY=...` 覆盖（Host `collect_worker_env` / 启动 `-e` 优先于镜像 ENV）。IP 若变更，重建镜像或运行时覆盖环境变量。

一般镜像用途可 `-e RSI_DISABLE_PROXY=1` 关闭代理；**pack1** `scripts/rsibench_gpqa_agent_cpu_launch.py` **禁止** `RSI_DISABLE_PROXY`（launch / `--dry-run-launch` / `--check` 会失败），worker 须走 mihomo `198.51.100.11:17890` / `:17891`。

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
- **DSH**：用默认 `deepseek-official` + `OPENAI_BASE_URL`/`DEEPSEEK_BASE_URL` + key；**禁止** `DSH_PROVIDER=openai`。有 base URL 时默认 `max_tokens=8192`（Gemini 上限 <65537）。
- **Pi vendor**：需 `node_modules/@earendil-works/chord`（及 `pi-agent-core`/`pi-ai`/`pi-tui`）+ `libatomic`；详见 [HARNESS_NEWAPI.md](HARNESS_NEWAPI.md)。

See also [HARNESS_NEWAPI.md](HARNESS_NEWAPI.md).

### DSH + NewAPI

默认 SDK 组合注册的是 `deepseek-official`（读 `DEEPSEEK_API_KEY` / `DEEPSEEK_BASE_URL`）。
OpenAI-compatible NewAPI 需要 Cordis/`llm-pi-ai` 自定义 provider（`api: openai-completions` + `baseURL`），不能只靠 `DSH_PROVIDER=openai`。



## Option A non-stub smoke (control-host)

Prefer **codex** first (script default):

```bash
HARNESS=codex STEPS=2 bash scripts/e2e-option-a-nonstub-smoke.sh
```

`:full` must include `/opt/harness/bin/bwrap` whose sha256 matches
`docker/agent-runner/bwrap.codex-digest` (Codex-bundled, not system bwrap).
The smoke adds `--cap-add=SYS_ADMIN --security-opt seccomp=unconfined` for
nested bwrap on control-host kernels that deny unprivileged userns. Credentials: host
`~/newapi-harness.env` only — never commit or log keys.
