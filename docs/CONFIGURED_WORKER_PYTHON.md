# Compute worker 的 Python 配置

`rjob` 后端的可选 `worker_python` 指定镜像内用于受控操作和凭据边界检查的 Python。它与控制机的 `control_python`、Agent runner 的 Python、训练脚本选择的 Python 分开。

```json
"formal_compute": {
  "backend": "rjob",
  "options": {
    "control_python": "/usr/bin/python3",
    "worker_python": "/opt/conda/bin/python3",
    "automount_service_account_token": false
  }
}
```

示例是任务插件中的独立 Compute 配置；相同选项也可以放在公共运行配置的 `compute.options`。后端不识别 ROLL/conda 或特定任务名，路径由用户针对镜像选择。未设置时保留 `bash -lc 'command -v python3'` 自动发现；自动发现失败会明确要求配置，不猜测别的解释器。

必须提供规范的绝对 POSIX 文件路径，不能位于研究可写目录。后端先使用镜像中的 `readlink -f` 解析 symlink，在执行前拒绝指向研究目录的解释器；再用隔离的标准库启动验证实际路径。失败不会自动切换解释器，也不会缓存失败结果。验证通过后，同一 worker 使用已解析路径及相应 PATH 执行既有进程边界，保留服务账号和管理凭据检查。

一个 Compute 实例使用多个镜像时，可声明 `worker_python_by_image`，key 必须是完整摘要镜像引用，value 仍经过相同的路径和 symlink 检查。匹配按请求镜像的完整引用进行；匹配项优先于可选 `worker_python` 默认值，未匹配时使用该默认值或原自动发现。匹配项失败不回退到另一个解释器。映射在构造时复制，不因外部配置对象随后变化而改变。

```json
"worker_python_by_image": {
  "registry.example/training@sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa": "/opt/conda/bin/python3"
}
```

AI4AI v5 的公共 TRAIN 使用与 Agent runner 不同的镜像，单独 formal_compute 的解释器配置不能覆盖它。新增映射已在同一后端实例上验证：ROLL 使用显式 conda 路径，Agent image 保留其自动发现的系统路径；镜像与模型名字不进入 Kernel。检查证据见 `docs/evidence/2026-10-09-controlled-worker-environment.json`。

当前 ROLL 摘要镜像的真实诊断确认：默认 SSH login/nonlogin PATH 均找不到 Python，`/usr/bin/python3` 不存在，`/opt/conda/bin/python3` 实际指向 Python 3.11.13。显式配置后，0 GPU worker 完成凭据边界检查及受控标准库命令，并已释放。该诊断不能代替 GPU 训练或任务闭环验收。
