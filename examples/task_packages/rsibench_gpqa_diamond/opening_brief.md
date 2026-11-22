# RSIBench GPQA Diamond

通过独立合成训练数据改进配置中的MiniCPM目标模型；Driver独立驱动研究Agent。
读取`.rsi/inventory.json`、`multivac-rsi eval task-view`和`multivac-rsi train describe`，
按Adapter的input_contract准备数据，按已冻结recipe及mutable_fields提交训练。

首先显式请求baseline并等待其返回。每轮根据允许的聚合反馈创建新训练数据，
通过`train.submit/wait/evaluate`提交、观察和评测；后续模型来源只有在配置
允许时才能选择此前已完成的训练作业。服务负责算力、冻结输入、模型产物和
释放，Agent决定内容、下一次请求及是否停止。

每次权重评测使用完整`seed23_random_100`协议。隐藏题干、选项和答案不是
训练或研究输入。最终通过`eval.request-final`明确选择已完成的候选。停止
条件来自启动配置；当前配置为5轮。每个harness turn后的继续提示由Agent
写入`.rsi/agent_next.json`，Host不提供研究决策。

本样例选择LlamaFactory全参SFT，是对原固定LoRA trainer的显式框架适配。
真实库版本、MiniCPM模板、训练镜像与模型摘要尚需核验，不将CPU替身或历史
分数作为当前运行时的科研验收证据。
