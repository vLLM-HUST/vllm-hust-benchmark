# SuperLoad ShareGPT 会话续接实测

本记录引用 SuperLoad 于 2026 年 11 月 30 日发布的四配置对照。硬件为单张昇腾 910B2，模型为 Qwen2.5-3B-Instruct（BF16），使用 vLLM
0.23.0、vLLM-Ascend、eager 模式和 Longhorn ext4 Direct I/O。实验从原版 vLLM V1 外部 KV 连接器入口运行。
[原始报告](https://github.com/KimmoZAG/SuperLoad/blob/eeecf7c9986e539863f931826b26d64b5b4b603a/report/results/vllm-variable-2026-11-30/README.md)

每轮运行同一计划的 8 条 ShareGPT 会话续接，每条生成 16 个 token，每轮合计回载 576 MiB。四种配置各启动两次，交换执行顺序，每次预热一轮、计时三轮。各配置使用统一的 378
MiB 主机缓冲预算。每配置计时 48 条请求，低回载量组 30 条（9–27 MiB），高回载量组 18 条（144–180 MiB）。

| 配置                      | 低回载量首 token P95 | 高回载量首 token P95 |      生成吞吐 |
| ------------------------- | -------------------: | -------------------: | ------------: |
| FIFO，固定 2 页           |          1,678.01 ms |          1,610.94 ms | 44.43 token/s |
| SuperLoad，固定 2 页      |            563.46 ms |          1,604.67 ms | 47.23 token/s |
| SuperLoad，固定 8 页      |            585.20 ms |          1,379.53 ms | 52.07 token/s |
| SuperLoad，变块 2/8/28 页 |            523.45 ms |          1,609.10 ms | 49.59 token/s |

目录卡片使用固定 2 页 FIFO 与 SuperLoad 2/8/28 页变块的同后端对照。六轮的合并生成吞吐计算为输出 token 总数除以累计运行时间，原始比值为
49.58813941914185 / 44.42679874216492，增幅为 11.62%。首 token P95 对六轮合并的逐请求延迟应用最近秩法。与固定 8 页 SuperLoad
相比，变块降低了低回载量组首 token P95，但高回载量组首 token P95 增加 16.6%，吞吐下降 4.8%。

192 个计时请求的命中 token 数和实际回载字节数均与计划一致，输出 token 序列均与种子阶段的完整 prefill 一致。性能适用范围为该单卡回放，现有结果未覆盖图模式、多卡或新打包入口。

## 证据与复算

原始实验提交为
[eeecf7c](https://github.com/KimmoZAG/SuperLoad/commit/eeecf7c9986e539863f931826b26d64b5b4b603a)。[汇总与逐轮数据](https://github.com/KimmoZAG/SuperLoad/blob/eeecf7c9986e539863f931826b26d64b5b4b603a/report/results/vllm-variable-2026-11-30/summary.json)
及
[原始测量包](https://github.com/KimmoZAG/SuperLoad/blob/eeecf7c9986e539863f931826b26d64b5b4b603a/report/results/vllm-variable-2026-11-30/measurements.zip)
均保留在固定提交。测量包收录请求计划、前缀索引、输出指纹和连接器日志，SHA-256 为
`875c17fe5f9c710521de96f675059577bac8527dd1f14c8b490eba1206ece96a`。<!-- pragma: allowlist secret -->

在原始实验提交的工作树中解包并复算。

```bash
python3 -m zipfile -e report/results/vllm-variable-2026-11-30/measurements.zip runs/variable-audit
python3 -m experiments.vllm_ascend compare --work runs/variable-audit \
  --fifo-label fifo --fifo-label fifo-reverse \
  --superload-label variable --superload-label variable-reverse
```

插件安装、启动和回滚说明见 [vLLM-HUST/SuperLoad](https://github.com/vLLM-HUST/SuperLoad)。
