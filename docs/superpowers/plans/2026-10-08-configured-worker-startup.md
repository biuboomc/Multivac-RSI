# 配置驱动的 worker 启动实施计划

范围：统一 `rsiplat-run` 的本地进程与 Compute worker 启动，迁出 GPQA 准备逻辑；不启动新的研究运行，不改变 driver。

1. 为已安装可信任务插件定义 `prepare_package / prepare_agent / bind_worker / close` 生命周期。包变换发生在 Host 权威配置冻结之前；worker 绑定只准备公开资产和固定 evaluator，不主动评分。通过显式 `rsiplat.task_setups` entry point 选择，不接受任意 import 路径。
2. `compute_worker` 配置显式指定镜像、资源、工作目录、Gate listen/advertise 和可选平台源码。Host 打开带内存令牌的 Gate，调用一次已有 worker runner；保持 Host 身份申请初始 worker、Agent 身份提出研究请求。
3. 共用 driver 环境生成和会话报告解析；凭据只读所选环境变量，不进入配置快照和输出。Driver 的本地/远程服务选择独立于 target model。
4. 迁出 GPQA 的包变换、Agent 材料和 worker 后绑定函数，旧 launcher 保留兼容导出。共享入口不认识模型名、trainer、rjob mount 或评分规则。
5. 验证：配置前置拒绝、插件导入范围、变换先于冻结、绑定先于 Agent 执行、单次启动、错误清理、报告失败保真、资源传播及旧入口回归。脚本 transport 测试只证明装配；真实模型五轮仍需要后续实跑证据。

暂不声明完成：恢复、全网络隔离、五任务统一验收、本地 serve 的新模型实跑。

## 本轮已验证状态

- `rsiplat-run` 增加 Compute worker transport、资源与解释器配置、TCP-only Gate；共用 driver 环境与会话报告。
- 已安装 TaskSetup 插件生命周期接入；GPQA 三个准备/绑定函数迁入插件，旧 launcher 兼容导出。
- Windows 相关选择 57 passed；最新源码快照在 control-host 的 Linux 相关选择 89 passed。包含真实 command evaluator 与 Broker/公开资产绑定；Agent transport 为测试替身，不算真实自主研究闭环。
- 通过 setuptools 84 构建并传输 wheel，安装后 GPQA 示例 `--check` 成功发现 TaskSetup entry point。控制端 setuptools 59.6 配合 `--no-build-isolation` 曾产出无效 UNKNOWN wheel，未用于研究。
- Gemini 3.8 Flash 保持用户选定的 driver。新入口尚未进行真实模型研究验收；上一运行仍为失败记录，零个训后候选。

证据：`docs/evidence/2026-10-08-configured-worker-startup.json`。整体目标保持未完成。
