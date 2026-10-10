# 自定义评测接入与 AAR 请求长度配置

本轮公共接口工作：新增可独立安装的 json_accuracy evaluator 示例，
通过 rsiplat.adapters entry point 注册异步后端，运行配置显式选择插件。
候选摘要、源码和答案表摘要、公开指标与模态能力均有校验；没有改 Kernel。
真实开源库目前仍只有 lm-eval 的小样本原生验证，VLM/Agent 库未验收。

AAR 首次基线因 5 个合法 judge prompt 长度为 20887–21546 字符，
超过默认 20000 字符而失败。新增 max_judge_prompt_chars 配置，
默认保持 20000，允许正整数至 1048576；新运行应显式选 65536。
该值绑定 evaluator protocol/fingerprint，并由 HostJudgeService 执行。
旧运行和冻结快照没有原地修改。

AI4AI 运行 ai4ai-20261010-61be788528 已退出：continuation_missing，
1 turn、0 completed attempts，保留 603 条 native records。
这是协议失败，不是成功或 Agent 自主正常停止，原因仍待会话审计。

原生会话审计已定位：Luna 反复向 exec/write 工具传入
`sandbox_permissions="danger-full-access"`，SDK 拒绝在已有同等模式下
申请升级。Agent 最终承认没有生成或提交 patch，随后没有写 continuation。
保留原始会话，不能归类为评测失败或成功自主停止；工具协议兼容仍待修复。

验证：自定义插件及 AAR、异步后端与 Host runtime context 选定测试通过。
Windows 跳过的跨 UID 测试需要 Linux 实测；本轮不声称全仓测试通过。

后续验证：Windows 选定测试 50 passed、1 skipped；远端 Linux 的
native compute / judge mailbox / custom evaluator 13 passed。
插件在平台已安装环境通过 pip --no-deps 实际安装，entry point 加载成功。

公共提交 b8e01b32c6b260117775748bd8953c05bf2a4b50 已部署为独立源码和 wheel。
archive SHA256: 2d663e6427fc23230414c386aabb426212ec598cf2b987d13f7490cd27c67198。
wheel SHA256: ca9c82e7eba94f58b66ea5d6a4292997cb8eb32f1ee5aaf7975dfdedf5209e84。
远端 runtime: source/runtime/platform/platform-b8e01b3-installed。

新版 AAR: runs/aar-20261010-98f1bd425f，authority frozen，Agent ready，
Agent 自主提交 ref-8c04391029cd411890a83b991a862d6b 基线，目前 running。
judge prompt limit 65536，没有更改旧运行或在文件写入凭据。
前一次部署目录 aar-20261010-9b87a41816 启动失败：launcher receipt 过早
写入触发 run_dir guard。已修正启动器时序，失败目录保留。
