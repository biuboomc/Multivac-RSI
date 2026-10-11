# 配置入口与镜像迁移

这些配置是环境相关示例，不是开箱即可实跑的默认部署。需要替换新run目录、
控制端可达地址和本机资产路径；模型、镜像和路由的声明不证明其当前可用。
检查命令是 `rsiplat-run <config.json> --check`，检查不会创建worker或调用模型。

## 镜像的配置归属

| 用途 | 配置位置 | 说明 |
|---|---|---|
| 主Agent运行worker | RunConfig `agent.worker.image` | 三个现有远端示例已显式提供digest；不从公共Python常量取默认值 |
| Agent申请的资源 | TaskSpec `extra.lease_images` | role→image；Host解析省略值并校验显式请求 |
| 私有评测环境 | 任务插件的evaluator配置 | 不使用Agent镜像兜底；不向Agent开放HEVAL权限 |
| 本地Driver服务 | `driver_service`所选插件options | 与Agent worker和被训练模型分别配置；不是本次镜像迁移的替代项 |

示例结构（替换为自己的环境引用，不要照抄占位值）：

```json
{
  "agent": {
    "worker": {"image": "registry.example/agent@sha256:<digest>"}
  }
}
```

任务资源配置结构：

```json
{
  "extra": {
    "lease_images": {
      "train": "registry.example/trainer@sha256:<digest>",
      "infer": "registry.example/inference@sha256:<digest>",
      "worker": "registry.example/research@sha256:<digest>"
    }
  }
}
```

这两段只是字段说明，不是完整可执行配置。镜像值无需来自同一registry；
具体镜像标识和执行能力由所选ComputeBackend决定。

## 已迁移的任务配置

- GPQA：train/infer分别引用任务既有训练/评测镜像，env/worker引用任务Agent镜像。
- AIME：train/infer/worker显式使用既有训练环境；主Agent运行镜像仍在启动配置中。
- AI4AI：train使用既有训练镜像，env/worker使用任务既有公共环境镜像。
- Gödel：worker/infer使用任务既有solver执行环境镜像，不引入MiniCPM训练路径。
- AAR：`agent_requestable=[]`保持不变；训练通过reviewed action及插件中的
  `train_image/train_python`配置，不制造一个原始TRAIN租约入口。

任务适配器统一读取`extra.lease_images.train`。`extra.train_image`已删除，
提供旧字段将直接拒绝。插件options中的训练镜像是部署绑定参数，必须与
任务角色配置一致，不会覆盖它。

AI4AI/AAR目前没有与其余三任务同样完整的仓库启动JSON示例；其历史operator
启动材料不能冒充新的标准示例。这是待收敛的配置装配工作，不通过新增隐式
默认值弥补，也不表示这两个任务的研究验收已完成。

## 检查结果（2026-10-11）

五个任务包load通过；现有GPQA/AIME/Gödel远端示例和library_arc_cpu本地示例
均通过RunConfig.check。相关61项本地测试通过。未访问集群、下载镜像、创建
资源或调用模型；检查不证明远端部署、训练或预算路由已经可用。
