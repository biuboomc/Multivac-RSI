# Agent Runner 镜像

完整镜像族规划见 [IMAGE_PLAN.md](IMAGE_PLAN.md)。

镜像名建议：`rsiplat-agent-runner:<tag>`。

这是 Phase 1 的**运行时底座**：在隔离工作容器里启动可插拔的**开源** agent harness。
平台不绑定 DeepSeek Harness 或 Codex；通过环境变量选择适配器。

## 构建

在有 Docker 的机器上（例如 `control-host`），于仓库根目录：

```bash
# lean / :dev（仅 rsiplat + stub）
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
docker run --rm -e RSI_HARNESS=stub rsiplat-agent-runner:full --prompt "hello"
```

默认 `RSI_HARNESS=stub`。`:full` 里可切 `dsh`/`codex`/`opencode`/`pi`；`run_turn` 会调各引擎非交互 CLI（无 API key 时真实模型调用会失败，但 argv/进程接线已通）。

```bash
docker run --rm -e RSI_HARNESS=codex rsiplat-agent-runner:full --prompt "ping"
```

## 配置

| 变量 | 含义 | 默认 |
|---|---|---|
| `RSI_HARNESS` | 开源 harness 适配器 id：`stub`/`dsh`/`codex`/`opencode`/`pi` | `stub` |
| `RSI_WORKDIR` | 容器内工作目录 | `/workspace` |
| `RSI_PROMPT` | 未传 `--prompt` 时的一次性提示 | `health-check` |
| `RSI_TURN_TIMEOUT_S` | 单次 `run_turn` 超时秒数 | `600` |

适配器已注册：`stub`/`dsh`/`codex`/`opencode`/`pi`。`:full` 把引擎装进 `/opt/harness` 与 site-packages；行为面仍在 `/workspace/harness/<id>/{profile,plugins,skills}`，用 Archive 快照/回滚，日常自改不靠镜像重建。


## :full 离线 vendor（control-host 无外网时）

把下面放到 `docker/agent-runner/vendor/`（已 gitignore，不进仓库）：

- `bin/codex`、`bin/opencode`、`bin/node`、`bin/pi`（Linux x64 原生/包装）
- `pi/`（`@earendil-works/pi-coding-agent` 解包目录）
- `wheels/`：`deepseek-harness-sdk` + `deepseek-harness-runtime-bin`（manylinux x86_64）及其依赖（pydantic 等）

Mac 上可从 npm / PyPI 下载后经 SSH 同步到 control-host 再 `docker build --target full`。


## 外网：经 control-host mihomo 代理

control-host 上 mihomo 默认只听本机：

- HTTP mixed：`http://127.0.0.1:17890`
- SOCKS：`socks5h://127.0.0.1:17891`
- 助手：`source ~/.config/mihomo/mihomo_helpers.bash && mihomo_proxy_on`

容器默认网络进不去宿主机 `127.0.0.1`。需要外网时用 **host 网络**（推荐）并把代理环境变量打进容器：

```bash
source ~/.config/mihomo/mihomo_helpers.bash && mihomo_proxy_on
sudo docker run --rm --network=host \
  -e HTTP_PROXY=http://127.0.0.1:17890 \
  -e HTTPS_PROXY=http://127.0.0.1:17890 \
  -e http_proxy=http://127.0.0.1:17890 \
  -e https_proxy=http://127.0.0.1:17890 \
  -e NO_PROXY=127.0.0.1,localhost,.example \
  -e RSI_HARNESS=codex \
  rsiplat-agent-runner:full --prompt "ping"
```

`docker build` 若要拉外网（非离线 vendor 路径），同样加 `--network=host` 与上述 `HTTP_PROXY`/`HTTPS_PROXY` build-arg/环境变量。不要轻易把 mihomo 改成 `allow-lan`，除非明确要给桥接网段暴露代理。

## 隔离约定

- 不挂载宿主机 Docker socket（entrypoint 检测到 `/var/run/docker.sock` 会直接退出）。
- 不写入 registry / API 密钥到镜像层。
- 非 root 用户 `rsi`（uid 10001）运行。
