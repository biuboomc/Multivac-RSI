# 受控评测运行环境装配

触发：AI4AI v5 两次真实 replay 在固定 setup 失败。0 GPU 诊断确认 `/assets/models` 写入被已有文件权限边界拒绝；普通 `unshare -n` 在去掉 capabilities 后失败，但同镜像的可信启动器可创建 namespace。Agent 自行申请的公共 TRAIN worker 还遇到默认 PATH 缺少 Python。v5 原始失败、中止记录与原生轨迹保留，不热改运行。

实施顺序与验收：

1. 公共 Compute 后端允许按镜像配置可信 worker Python；共享验证路径/symlink 检查，错误时不猜测或回退。Agent driver/image 与训练 image 分别适配，Kernel 不包含镜像常量。配置、两镜像选择及拒绝检查先验证。
2. 通用受控启动器在去掉 capabilities 和应用 Landlock 前创建用户配置要求的断网 namespace。后端仅在显式启用此执行能力时声明 `none`；角色策略决定是否断网，不接受 Agent 覆盖。真实 0 GPU 验证不可连接外网、capabilities=0、NoNewPrivs=1、凭据不可读及创建失败拒绝。
3. 为可信评测插件装配 checksummed 只读程序文件；沿用 Host-only 的保护目录安装路径，不通过研究执行命令向只读目录写入，不把 grader 放入 Candidate 可写根。API 与数据包属于共有运行时能力，AI4AI 源文件与具体路径映射属于任务插件。
4. AI4AI 将研究代码、训练资产副本和输出放入已有可写路径，将固定 grader 置于保护运行时；冻结适配后的 baseline 源码，使 Agent 看到的源码与 patch 应用起点一致。协议指纹绑定原始源码、适配源码、固定 grader、路径映射与运行期限。namespace 改由 Compute 执行，任务命令不再运行 `unshare`。所有资源请求、使用和清理仍记 Monitor/ledger。
5. 固定 setup 失败显式区分基础设施，私有正文留 Host；不自动研究重试。不增加 grader 写权限、不恢复 Candidate capabilities、不把 mock 预检当研究成功。
6. 新不可变源码/wheel 快照通过 Windows/Linux 合约、已安装入口、固定资产 preflight 与同镜像实际 setup/断网诊断；再验证 CUDA 和真实 Agent patch→proxy128→再修改→选择→matched baseline/selected fresh Formal413。此前失败不计完成轮次。

状态：诊断已取得实际失败证据，任务运行已操作端中止并保留。实现和上述最终运行验收尚未完成；本工作包是训练/评测能执行所需的环境接入，不代替后续完整 TargetScope、恢复和递归目标。

阶段进展：第 1/2 项共有实现 `04e99ff` 已通过 Windows 82 passed/1 skipped、Linux 83 passed，以及两镜像实际解释器/角色网络诊断。ROLL 子进程确实断网，保留 cap=0/NoNewPrivs=1/凭据边界；创建权限仅用于可信启动器。旧 namespace 元数据探针失败保留，修正观察方式后成功，10 个 task/diagnostic worker 全部 Stopped。第 3–6 项尚未完成；不开始 v6 研究运行。

第 3 项共有实现 `100e5e4` 已完成确定性程序包和 Host-owned 保护目录安装，Windows 71 passed/2 skipped、Linux 73 passed。真实 ROLL/0 GPU/断网 DEPLOY 安装执行及写入拒绝通过，worker 已 Stopped。第 4 项任务实现 `531143f` 已完成规范目录映射、固定 grader 绑定及适配源码冻结；Windows/Linux 各 77 项检查通过，实际固定输入/setup/CUDA 诊断已发起。尚未启动新研究运行；新的训练、反馈循环及 Formal 仍未验收。
