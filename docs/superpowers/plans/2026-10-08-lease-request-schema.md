# 租约请求字段校验

实跑中，Agent 从 CLI 转为直接调用 Gate，把 `--mem 128` 写成 JSON `mem:128`；协议实际使用 `mem_gb`。旧 Gate 忽略未知字段并采用默认 8 GiB。第二轮训练在保存完整权重时返回 255，不能仅据此推断 OOM，但资源误声明已由轨迹与代码确认。

1. `lease.request` 拒绝未声明字段，在 provision 前明确报错；尤其不能把 mem/disk/timeout 等 CLI 名称默默当作未提供。保持 CLI 到协议的正常转换。
2. 返回本次被接受的资源形状与期限，让直接接口调用者能够检查。仅返回 LeaseSpec 的公开字段，不返回调度器、挂载、env 或凭据。CLI 默认仍打印 opaque ID。
3. 验证错字段不产生资源申请；合法 128 GiB 请求真实进入后端 ResolvedLease；CLI payload 字段正确；错误身份字段不能改变权限。
4. 只读核对已释放训练 worker 的资源与终态记录。不能将连接错误或组件测试替代训练/完整权重/五轮回执，也不热修改活会话的研究输入。

目标仍为一套共享接口完成五任务合理复现。

2026-10-09 验证：最终独立快照 Linux 89 passed；Windows 45 passed、6 项 Unix relay 测试跳过。调度器只读资源回执确认两次申请分别为 8192 MB 和 131072 MB，均为 1 GPU、8 CPU。接口文档说明 canonical 字段、保留默认值、资源响应与实际硬件证据的区别。证据见 `docs/evidence/2026-10-09-lease-request-schema.json`。活运行不热修改。
