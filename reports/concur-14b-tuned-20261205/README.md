# CONCUR-Tuned / ThunderAgent · 14B Program 工作负载

**同一个 workload 上，CONCUR-Tuned 将整批时间由 796.77 秒降到 579.74 秒（−27.24%），实际 Prefill 由 5,035,648 降到 884,736
tokens（−82.43%）。** 三组完整结果均完成 32 个 Program、384 次调用。

| 策略                     | Makespan（秒） | 完整 Program P95（秒） | 实际 Prefill tokens | 续轮 KV 命中率 |
| ------------------------ | -------------: | ---------------------: | ------------------: | -------------: |
| Native vLLM              |         796.77 |                 796.06 |           5,035,648 |         16.90% |
| CONCUR-Tuned             |         579.74 |                 579.58 |             884,736 |         87.23% |
| ThunderAgent（默认配置） |         767.70 |                 767.32 |           4,244,864 |         30.30% |

Qwen2.5-14B-Instruct BF16，2 张 Ascend NPU，TP2，有效 KV 400,000 tokens。32 个 Program 同时到达，首轮 4,096
tokens，续轮追加真实输出和 2,048 个工具输入，每次输出 64 tokens，Act 5 秒，共 12 轮。固定 seed 17，程序使用独立前缀盐。ThunderAgent
是独立启动的同规格作业。详见 [离线 HTML](evaluation.html) 和
[原件、代码及恢复说明](../../submissions/concur-14b-tuned-20261205/README.md)。

CONCUR-Tuned 沿用论文核心 AIMD，使用 0.5 秒观测、20 秒决策和区间计数器差分，窗口上限为 32。完整运行没有触发缩窗，收益出现在受控扩窗期间。该结果是冻结 workload
的配对实测，单参数贡献尚未测量。CONCUR-Original-Local 只有截尾窗口的数据，保留在报告和原件中。归档供机制研究和复核使用。
