# 在两张 RTX A6000 上将 ThunderAgent 限流层接入 Ray Serve LLM

验收比较同一份上游限流层运行在独立进程和 Ray Serve 中的表现。完整批次耗时和首个非空内容 token 的 P95，预设非劣性上限分别为 +5% 和
+10%。以三个配对比值的几何平均判定，并保留每组原始结果。

## 固定输入回放

128 个并发 SWE-smith program，各三轮。每组模型实际处理 812,355 个输入 token，生成 17,758 个输出 token。逐请求核对输入 SHA
和输出长度。工具等待回放，生成内容不回填。每个批次使用独立缓存盐。实验先后顺序为 A/B、B/A、A/B。A 是独立 ThunderAgent，B 是 Ray Serve LLM。

| Ray 入口                                     | 轮次 | A 整批秒 |   B 整批秒 | A 首 token P95 秒 | B 首 token P95 秒 | 回答文本不同 / 384 |
| -------------------------------------------- | ---: | -------: | ---------: | ----------------: | ----------------: | -----------------: |
| Python proxy                                 |    1 |    46.94 |      49.79 |             23.30 |             24.33 |                165 |
| Python proxy                                 |    2 |    48.39 |      51.17 |             24.75 |             26.46 |                188 |
| Python proxy                                 |    3 |    45.78 |      52.04 |             23.28 |             26.51 |                183 |
| **Python proxy 几何平均 B/A 变化**           |      |          | **+8.44%** |                   |        **+8.31%** |             未通过 |
| HAProxy direct ingress                       |    1 |    46.58 |      54.84 |             21.98 |             23.04 |                178 |
| HAProxy direct ingress                       |    2 |    49.73 |      46.78 |             23.85 |             23.67 |                165 |
| HAProxy direct ingress                       |    3 |    47.76 |      48.47 |             23.10 |             24.65 |                173 |
| **HAProxy direct ingress 几何平均 B/A 变化** |      |          | **+3.96%** |                   |        **+3.54%** |               通过 |

相同输入直连原生 vLLM，两个副本物理 KV 使用峰值分别为 99.76%、97.41%，384 个请求耗时 37.81 秒，首 token P95 为 2.45
秒。这个负载下，限流没有带来相对于直接推理的加速。各限流批次结束时 program 数均为零。

独立 ThunderAgent 自身相邻两次回放，分别也有 171/384、164/384 个生成文本哈希不同。HAProxy 集成组自身重复为
170/384、166/384。跨组差异与同一实现重复运行的波动同量级，差异的具体数值原因尚未单独验证。

## 上游 mini-swe-agent 闭环

64 个不同 SWE-bench Verified SymPy 实例并发，各自检出指定的 base commit。客户端使用固定上游 DefaultAgent 和
VllmModel，读取真实模型流、执行模型命令、回填工具输出，结束或达到三轮预算即释放。每次最多生成 192
token，temperature=0。模板中的工作路径映射到相应实例的实际目录。模型与限流层等待无限，关闭客户端重试。客户端和工具位于 9455 专属 CPU Pod，模型生成的命令通过
seccomp 禁用 socket，各命令运行期限为 30 秒，工具执行池为 8，因此整批时间含工具等待。没有运行修复评分。

| 轮次 |    A/B 整批秒 | A/B 首 token P95 秒 | A/B 请求数 | A/B 工具调用 | 相同命令序列 / 64 | 相同完整历史 / 64 |
| ---- | ------------: | ------------------: | ---------: | -----------: | ----------------: | ----------------: |
| 1    | 60.58 / 27.99 |       10.90 / 16.01 |  192 / 192 |      28 / 30 |                33 |                 2 |
| 2    | 26.65 / 31.51 |       10.40 / 10.65 |  192 / 192 |      41 / 35 |                27 |                 1 |
| 3    | 27.29 / 30.74 |        13.64 / 9.87 |  192 / 192 |      46 / 41 |                26 |                 0 |

几何平均 B/A 变化为整批 **-14.93%**，首 token P95 **+2.86%**，闭环性能门槛通过。各轮两组都完成并释放 64/64 个
program。模型输出和命令会分叉，不能据此声称逐轨迹等价。

首次闭环独立组完成，Ray 组工具 Pod 触发 Kubernetes OOMKilled，剩余 8 个 program 随后释放。正式配对从头重跑，工具 Pod 内存限额从 2 GiB 调至 8
GiB，每个工具子进程的虚拟内存上限为 768 MiB，两组一致。后续跨机测试 A11/B11 虽均完成，但出现 kubectl WebSocket 写超时，下一轮 B12
工具通道关闭。正式数据采用集群内客户端 A31–B33，SSH 和 kubectl 均在计时路径之外。

## 行为与部署

在受控案例中，两条路径都将前 10 个 program 交替分配到两个副本。第 11 个进入 paused 且无 backend。只释放第一个 program 后，第 11 个在副本 0
恢复，下一轮仍在副本 0，step_count=2，最终队列和 program 均清空。这个案例验证了新 program 分配、等待、释放、恢复和续轮放置。

9455 的两台机器各用一张 A6000。Ray 2.60.0，vLLM
0.30.1rc1.dev535+gd2125ea68，Qwen2.5-0.5B-Instruct，TP1、eager、前缀缓存、8192 上下文，每副本 32,768 token KV。独立
vLLM 使用 mp 执行器、显存比例 0.35；Ray LLMServer 使用 Ray 执行器、显存比例 0.92。两组模型同卡驻留，按组串行发请求，实际 KV 块数一致。调度和指标采样周期均为
1 秒。17 个上游源文件逐个校验通过。

Ray 将限流层作为单个 CPU Serve deployment 托管，一个模型路由对应一个单副本 LLMServer。限流层读取实际模型的 /metrics，选定副本后，将同一 program
的流式请求发到相应模型路由。HAProxy 配置 client/server/connect timeout 为 0、retries 为 0。在 Serve HTTP API 传
request_timeout_s=None，实测传 -1 会立即返回 408。

此结果限于两张卡、0.5B 模型和上述截断工作负载。它不能外推到 7B、四卡、整题完成时间或 SWE-bench 修复率。

上游源版本和客户端见
[ThunderAgent mini-swe-agent](https://github.com/ThunderAgent-org/ThunderAgent/tree/7ddc8610270e56d3b109eed8796b3a4360fc67c9/examples/inference/mini-swe-agent)。

## 数据与复算

[原始逐请求、模型采样、受控行为、闭环记录与事前计划](../../archive/thunderagent-ray-serve-9455-20261129/)。公开的工具命令以 SHA-256
表示，同一命令的相等性得以保留。A1–B3 和 A4–B6 对应两套回放入口，闭环采用独立的 live64 文件。

```bash
cd archive/thunderagent-ray-serve-9455-20261129
python3 analyze.py A1 B1 A2 B2 A3 B3
python3 analyze.py A4 B4 A5 B5 A6 B6
python3 analyze_live.py A31 B31 A32 B32 A33 B33
```
