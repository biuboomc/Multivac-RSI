# RSIBench GPQA Diamond：公共训练接口

当前入口为examples/run_configs/rsibench_gpqa_worker.json，任务插件只准备
公开资产、固定GPQA评测和baseline。训练通过顶层training配置选择Adapter；
旧固定trainer与直接TRAIN租约操作说明已移除。

## 启动前填写

样例包含明确的REPLACE_WITH待填项，当前不是可直接实跑的配置。需要填写
真实模型目录的ArtifactStore树摘要、已核验LlamaFactory版本、训练镜像摘要、
MiniCPM模板，以及控制地址和独立run目录。模型路径在training.model与
task_setup.model_source中必须一致；启动前检查拒绝不同起点或缺失训练服务。
目录摘要不是单个safetensors文件摘要。不可用虚构摘要或CPU替身的版本填入
正式配置，也不会启动时自动安装、下载或切换训练框架。
模型路径应指向无链接的完整HF模型目录（含config.json及权重），而非缓存仓库
外层。可在已有平台Python环境中只读计算摘要：

```python
from rsiplat.artifacts import path_identity
print(path_identity("/path/to/materialized-model")["sha256"])
```

启动时还会核对实际baseline副本的树摘要与training.model.sha256一致。

training选择全参SFT、1 epoch、seed23、单卡8 CPU/128 GiB；mutable_fields
为空，Agent修改合成数据。allow_model_evolution开启，后续轮可使用此前已
完成、归属核验的模型。全参SFT替代原固定LoRA recipe须在复现报告中说明。
真实LlamaFactory/MiniCPM兼容性仍未验收。

TaskSpec.extra.service_only_roles限制train/infer直接申请；本任务仅绑定
训练服务，Agent不能绕过recipe权限另建原始TRAIN租约。其他资源仍受角色
权限及预算约束。此API边界不能替代后端隔离。

## Agent流程

1. 读取train describe的input_contract、data_roots、recipe及修改权限；
   请求pristine_model reference并等待其返回聚合指标。
2. 在允许的数据目录生成独立训练数据。LlamaFactory需要dataset_info.json
   及其注册的数据文件，具体列与模板遵循已选版本，不使用隐藏GPQA材料。
3. 写request.json，包含data_path、changes，以及配置允许时的base_job_id；
   使用新request_id调用train submit，再观察同一job至完成。
4. 调用train evaluate，显式给出attempt_id、rationale、changed_surface；
   读取完整100题的聚合反馈后由Agent修改下一轮数据。
5. 遵守启动前停止条件并明确request-final；Host不代写样本或决定下一轮。

CPU测试覆盖完整baseline+5轮、所有权交接、资源释放和最终选择，库与推理
均为明确协议替身。当前任务仍未通过真实模型、Agent和生产集群验收。
本目录中的REAL_RUN、RUN_PROGRESS等为历史记录，不能证明当前接口适配已验收。
