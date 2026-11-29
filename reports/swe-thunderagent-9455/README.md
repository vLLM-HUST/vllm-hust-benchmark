# 9455 双 A6000 上的 SWE-bench Verified 限流层收益

首轮 28 并发下，限流层将整批耗时降低 12.8%，首 token P95 降低 37.7%。相同的 28 份工作树补丁均未解决对应任务，解决数 0/28。反序组、原生组与 28
道互不重复的补充任务仍在执行。

在 Ray Serve LLM 上使用 ThunderAgent 的 mini-swe-agent 实际修复 SymPy 仓库，再用 SWE-bench 4.1.0
的测试脚本和评分函数判定。客户端逐轮读取模型生成的命令，在与网络隔离的独立容器执行，把结果送入下一轮。两张卡各运行一个 Qwen2.5-7B-Instruct 副本。

| 批次         | 程序数 | 解决数 | 整批秒 | 解决数/GPU·h | 首 token P95 秒 | 缓存命中率 | 两个副本 KV 峰值 | 引擎抢占数 |
| ------------ | -----: | -----: | -----: | -----------: | --------------: | ---------: | ---------------- | ---------: |
| Ray 直连     |      7 |      0 |  225.5 |         0.00 |            1.18 |      95.0% | 54.0% / 100.0%   |        1.0 |
| Ray 限流层   |      7 |      0 |  216.5 |         0.00 |            0.83 |      95.0% | 68.1% / 83.1%    |        0.0 |
| Ray 直连 ①   |     28 |      0 |  684.8 |         0.00 |           23.69 |       5.2% | 100.0% / 100.0%  |        7.0 |
| Ray 限流层 ① |     28 |      0 |  597.2 |         0.00 |           14.77 |      72.4% | 100.0% / 99.9%   |        2.0 |

## 配对结果

- Ray 直连 → Ray 限流层。整批耗时变化 -4.0%，首 token P95 变化 -29.8%，解决数 0 → 0。
- Ray 直连 ① → Ray 限流层 ①。整批耗时变化 -12.8%，首 token P95 变化 -37.7%，解决数 0 → 0。

## 口径与可复算性

每个批次都运行 SymPy 1.7 的全部七道题。28 并发对每题启动四个独立工作树和 program，分组隔离前缀缓存；28 个 program 对应七道独立题。每个批次分配新的缓存盐。A、B
共用物理模型服务，A 按 program 固定均分到两个 Ray 模型入口，B 由 ThunderAgent 决定排队、放行和后端。N 使用相同两张 GPU 的原生 vLLM OpenAI
服务。运行顺序 A7、B7、A28、B28、B28r、A28r、N28。每个请求均禁用业务超时，最多 30 轮，每轮最多 512 个生成 token，temperature=0，上下文上限
16,384。各引擎启用 prefix caching、eager、batch invariance，每卡指定 2,048 个 KV blocks。

整批时间从同步开始至最后一个 program 返回（含 B 的
release），隔离环境创建、删除及离线判分在计时外。解决数按最终工作树补丁的官方测试判定，包含触及步骤预算或上下文上限的最终工作树；自然提交另计。每 GPU 小时解决数 = 解决数 × 3600
/ (2 × 整批秒数)。首 token P95 取所有有首 token 的请求，前缀命中率按两个引擎的 token 计数器增量加权。KV 峰值按约每 0.5 秒一次的引擎采样。配对基线保留
program 亲和性。

先用每题对应 base commit 和隔离工作树校验评分环境。七份官方参考补丁 7/7 解决，七个空补丁 0/7 解决。工具执行容器只含当前 base commit；隐藏测试、参考补丁、Docker
控制接口均在工具容器之外。各批次使用同一份官方测试规范和解析器。测试日志归档保留完整测试输出区段及原始文件 SHA-256。

| 批次         | 模型返回状态（program 数）                              | 成功产生首 token 的调用数 |
| ------------ | ------------------------------------------------------- | ------------------------: |
| Ray 直连 ①   | LimitsExceeded 16, Submitted 8, ContextLengthExceeded 4 |                       612 |
| Ray 直连     | LimitsExceeded 4, Submitted 2, ContextLengthExceeded 1  |                       153 |
| Ray 限流层 ① | LimitsExceeded 16, Submitted 8, ContextLengthExceeded 4 |                       612 |
| Ray 限流层   | LimitsExceeded 4, Submitted 2, ContextLengthExceeded 1  |                       153 |

运行版本为 Ray 2.60.0、vLLM 0.30.1rc1.dev535+gd2125ea68、ThunderAgent 7ddc8610。范围仅覆盖 SymPy 1.7 的七道 Verified
题和该运行版本，无法外推整个 Verified、SWE-bench Pro 或 vLLM 0.23.0。

[Ray 集成分支](https://github.com/yancanmao/ray/tree/feat/thunderagent-request-throttling-260) ·
[官方任务集](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified) ·
[原始记录与复算脚本](../../archive/swe-thunderagent-9455/)
