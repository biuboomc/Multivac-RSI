# 受控 worker 的断网执行

`rjob` Compute 配置可显式启用 `enforce_network_policy=true`，并要求 `automount_service_account_token=false`。未启用时能力仍只声明 `open`，请求 `none` 会在资源申请前拒绝。启用后支持角色策略中的 `open` 和 `none`，不支持 `whitelist`，也不允许通过 `process_boundary_policy` 覆盖角色的网络决定。

角色为 `none` 时，可信启动器先创建新的 Linux network namespace，再沿用既有文件权限边界、凭据环境清理、capabilities 清零和 NoNewPrivs。研究命令及其子进程继承该 namespace；namespace 创建失败会拒绝执行，不改成联网，也不把管理 capabilities 交给研究进程。调度器/SSH 管理连接仍归控制面。

```json
"compute": {
  "backend": "rjob",
  "options": {
    "enforce_network_policy": true,
    "automount_service_account_token": false
  }
}
```

需要断网的角色仍在 Task Spec 的对应 `roles.<role>.network` 中声明 `none`。仅启用后端选项不会替用户改变角色策略；Agent driver 与研究 worker 可使用不同策略。镜像所需解释器可以通过 `worker_python_by_image` 配置。

同一 ROLL 摘要镜像的 0 GPU 实际检查：新子 namespace 与可信父进程不同，UDP 外网路由检查返回 ENETUNREACH，capabilities=0、NoNewPrivs=1，子进程再次 `unshare` 被拒绝，管理凭据检查通过。Agent 镜像的 `open` 命令也正常。Windows 82 passed/1 skipped，Linux 83 passed；实际诊断资源已 Stopped。

当前每次受控 invocation 创建独立 namespace，尚未提供跨 invocation 的长期共享本地 TCP 环境；没有因此声明 GPU/CUDA、所有网络库或完整不可信代码隔离已验收。AI4AI 固定 grader 的保护目录装配及任务目录映射仍需完成后，才开始新研究快照。证据见 `docs/evidence/2026-10-09-controlled-worker-environment.json`。
