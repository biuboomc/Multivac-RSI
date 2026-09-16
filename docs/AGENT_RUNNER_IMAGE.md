# Agent Runner 镜像

完整镜像族规划见 [IMAGE_PLAN.md](IMAGE_PLAN.md)。

镜像名建议：`rsiplat-agent-runner:<tag>`。

这是 Phase 1 的**运行时底座**：在隔离工作容器里启动可插拔的**开源** agent harness。
平台不绑定 DeepSeek Harness 或 Codex；通过环境变量选择适配器。

## 构建

在有 Docker 的机器上（例如 `control-host`），于仓库根目录：

```bash
docker build -f docker/agent-runner/Dockerfile -t rsiplat-agent-runner:dev .
```


## 在 control-host 上构建（当前路径）

本机与助手云电脑通常没有 Docker。推荐：

1. 在仓库根准备好 `docker/agent-runner/wheels/*.whl`（`pip wheel . -w docker/agent-runner/wheels`）
2. 经 Mac 跳板拷到 `control-host` 后执行：

```bash
docker build -f docker/agent-runner/Dockerfile -t rsiplat-agent-runner:dev .
sudo docker run --rm rsiplat-agent-runner:dev --health
```

镜像留在 **control-host** 的 Docker 里。

## 运行（冒烟）

```bash
docker run --rm rsiplat-agent-runner:dev --health
docker run --rm rsiplat-agent-runner:dev --prompt "hello"
```

默认 `RSI_HARNESS=stub`（开源占位适配器，只用于验证镜像与契约）。

```bash
docker run --rm -e RSI_HARNESS=stub rsiplat-agent-runner:dev --prompt "ping"
```

## 配置

| 变量 | 含义 | 默认 |
|---|---|---|
| `RSI_HARNESS` | 开源 harness 适配器 id：`stub`/`dsh`/`codex`/`opencode`/`pi` | `stub` |
| `RSI_WORKDIR` | 容器内工作目录 | `/workspace` |
| `RSI_PROMPT` | 未传 `--prompt` 时的一次性提示 | `health-check` |

适配器已注册：`stub`/`dsh`/`codex`/`opencode`/`pi`。引擎二进制可后装进 `/opt/harness/<id>`；行为面在 `/workspace/harness/<id>/{profile,plugins,skills}`，用 Archive 快照/回滚，不靠镜像重建迭代。

## 隔离约定

- 不挂载宿主机 Docker socket（entrypoint 检测到 `/var/run/docker.sock` 会直接退出）。
- 不写入 registry / API 密钥到镜像层。
- 非 root 用户 `rsi`（uid 10001）运行。
