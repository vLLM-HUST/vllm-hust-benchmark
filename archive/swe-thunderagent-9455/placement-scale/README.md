# Ray Serve 可插拔副本路由跨机压力验证

2026-11-29，在 9455 的 tm1、tm2 分别启动一个 CPU Pod。Ray 2.60.0。被测插件对应 yancanmao/ray 的 f02c2f7，插件文件 SHA-256 为
ce8e89d5060cc422e2420e1cee6e2e1f5d6625a606b4b9b7a6988a0e899310ca。一个 deployment、每节点两个 Echo 副本；两个客户端
actor 分居两节点，经标准 DeploymentHandle 发请求。测试策略从四个完整 replica ID 中选定目标。业务调用无超时；故障测试中的 result(timeout_s=...)
是测试进程等待断言的运维期限。

| 并发 program | 每 program 轮数 | 重复次数 | 实际执行请求总数 | 整批用时中位数 |
| -----------: | --------------: | -------: | ---------------: | -------------: |
|           64 |               4 |        3 |              768 |       0.927 秒 |
|          256 |               4 |        3 |             3072 |       3.983 秒 |
|          512 |               4 |        3 |             6144 |       9.084 秒 |

9 组的决策、执行审计、客户端响应分别闭合。9,984 次调用全部落到目标副本，每个 program 四轮亲和性一致，错投、重复执行、缺失均为零。各批中两个节点恰好各执行一半。Echo
模型每次需向策略 actor 写一次审计，所以表中用时包含审计开销。规模指同时推进的客户端 program
数，不代表同时在引擎中执行的请求数。首次用时含冷启动影响。这是逐请求放置正确性测试；没有比较原生与限流层的推理性能。

故障测试单独提交 128 个 program 请求。策略 actor 暂缓选择后被终止，在同名新 actor 上线前取消 64 个。取消的 64 个均未执行。其余 64 个由替换 actor
决策并恰好执行一次。操作针对策略进程失联和路由重试，不覆盖真实 KV 预留、已开始生成后的取消或限流层状态恢复。

标准 OpenAI ingress 的超时探针设置 RAY_SERVE_LLM_ROUTER_HTTP_TIMEOUT=-1，运行环境读回 -1.0。在 router_request_timeout
内等待 20 毫秒会抛出 OpenAIHTTPException，状态码 408。此为 ingress 上下文级复现。GPU 端到端业务验收需要验证整条路径的无限等待语义、admit/finish
的生命周期和 KV 计量。

使用 python3 analyze.py 复算同目录 traces.tar.gz。每批包含以内部 request_id 为键的决策、执行审计和客户端响应。run_scale.py 与
run_recovery.py 是实际运行脚本。 本次使用的两个 CPU Pod 已释放。
