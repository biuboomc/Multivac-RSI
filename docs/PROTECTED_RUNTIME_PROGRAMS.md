# 可信评测程序包

`build_protected_runtime` 将可信插件的固定程序字节打包为确定性的 gzip/tar，文件顺序和打包时间不影响摘要。文件限定在平台程序命名空间，拒绝路径逃逸和超限；同一字节对应相同的 `sha256` 和保护目录。

```python
from multivac_rsi.protected_runtime import build_protected_runtime

bundle = build_protected_runtime({
    "src/multivac_rsi/task_protocol/grader.py": frozen_grader_bytes,
})
root = bundle.stage(host_compute, host_owned_lease, directory=control_directory)
```

后端必须声明 `protected_runtime` 并实现 Host-only 安装扩展。Gateway 要求 ready、Host-owned lease，AgentGate 不提供安装操作。不支持的后端不会改用研究执行命令写入保护目录；任务插件应在资源分配前核对能力。

受控后端先检查上传文件的规范路径、非链接、大小和摘要，再从**同一份字节**校验及解包，避免校验后从可变路径重新读取。拒绝链接、重复成员、路径逃逸和过大展开；保护目录必须位于实际可写/私有根以外且尚不存在。安装只写程序文件，不执行包内代码，不能覆盖既有目录。运行阶段沿用原文件权限边界和降权。

Windows 71 passed/2 skipped，Linux 73 passed。真实 ROLL、0 GPU、断网 Host-owned DEPLOY 检查完成安装、执行和改写拒绝：研究进程即使尝试修改文件权限再写入，程序字节仍保持不变；管理凭据检查通过，worker 已 Stopped。证据 `docs/evidence/2026-10-09-protected-runtime-programs.json`。

该能力提供固定程序装配，尚未替代大模型/数据的只读挂载、完整 TargetScope、累计恢复或不可信代码审计。AI4AI 的文件名、源码身份适配与具体目录布局归任务插件；公共运行时不识别 benchmark、模型或 grader 指标。
