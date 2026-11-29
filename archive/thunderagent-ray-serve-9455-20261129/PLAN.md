# 9455 ThunderAgent 性能与行为验收

冻结于性能采集前。使用控制面实验 SOP。目标为两张 RTX A6000 上 Ray Serve 集成路径相对于固定上游 ThunderAgent 的端到端非劣性。以下 5% 和 10%
为本轮工程判据，非论文标准。

- 固定 tm1、tm2，各一张 A6000；同一 Qwen2.5-0.5B-Instruct、vLLM、TP1、eager、前缀缓存、8192 上下文、每副本 2048
  块。请求客户端、排队恢复、转发不限时。健康探测单列。
- A 为独立 Uvicorn 运行上游 MultiBackendRouter/register_routes，直达两个独立 vLLM HTTP 服务。B 为 Ray Serve
  ThunderAgent 到两个 LLMServer。C 为独立限流层到与 B 完全相同的模型入口，用来定位 A/B 差异。共用调度间隔 1 秒和关闭业务超时的适配。
- 冻结 128 个 SWE-smith program 的最初三轮，复用实存轨迹中的文本、输出长度、工具等待。使用固定上游 mini-swe-agent 的 SWE-bench
  消息模板构造起始请求，后续带入已有轨迹记录，独立 program 并发到达。输出强制固定长度，实际模型生成，工具等待回放，任务不评分。另执行确定性受控排队/恢复案例以检验行为。
- 先同输入直连轮标定压力，逐副本观察 KV 实际高水位（目标 ≥95%）与模型等待。限流两组要实测等待/恢复和清空。各轮以 cache_salt
  隔离不同批次的前缀缓存命中，轮内允许跨请求共享。各组同样预热。
- 顺序 A/B、B/A、A/B，逐轮报告 makespan 与首个非空 content token 的 P95。128/128 program、384/384 请求成功、每请求输入 SHA/输入输出
  token 数一致、无遗留 program 为完整性条件。各配对时间比的几何平均 B/A ≤1.05（整批）且 ≤1.10（首 token
  P95），并列出最差配对。阈值仅支持该负载工程验收，不解释为统计等价。比较程序状态、放行、释放、两副本承载与排队，异步分配顺序按观察报告。
- 预计准备约 5–12 分钟；测量以第一轮校准，预计 10–30 分钟；分析与清理约 3 分钟。保留失败和全部配对。

## 第二版独立验收

前两对默认 Ray HTTP 入口整批差距分别为 +6.07%、+5.75%。候选仅切换 Ray 2.60 内置 HAProxy 到副本的 direct ingress；保留原
LLMServer/限流层/模型参数和相同物理设备。保持客户、转发、排队、HAProxy 等待无限，关闭 HAProxy 重试。修订版仍做 A/B、B/A、A/B 三对，同一事前阈值。架构 C
仅用于诊断默认路径差异。

## 追加闭环负载

采用上游 mini-swe-agent DefaultAgent、VllmModel 和 SWE-bench 提示模板，64 个互不相同的 SWE-bench Verified SymPy
实例，各自加载数据集指定 base_commit。真实执行模型命令，下一轮读真实输出；每个 program 限三轮、每次最多生成 192 token，不设业务期限、不重试、不计修复得分。四道
astropy 是冒烟。64 并发闭环与固定输入回放分别汇报。闭环 A/B、B/A、A/B 三对沿用 5%/10%
门槛，逐轮报告请求数、工具数和输出/步骤差异；若工作量分叉则不将单条轨迹视为精确等价。

64 并发预跑发现 git archive 缺少 .git，且模板的 /testbed 与实际目录不一致。正式测量前修正为 git checkout --detach 指定 SHA，并验证
HEAD，只将模板的 /testbed 改为每例真实且跨组稳定的工作目录。模型命令可执行 git diff。试跑不计入正式三对。

64 并发闭环第一轮 A1 完成、B1 未完成。工具 Pod 返回 OOMKilled（2 GiB），清理 8 个遗留实验 program 后两组从头重跑。正式轮
A11/B11、B12/A12、A13/B13 共用新工具 Pod（内存限额 8 GiB、每子进程虚拟地址空间上限 768 MiB、同 UID 进程数限制
96），其他测量规则不变。该工具故障记录保留。

追加检验模型输出与完整历史的一致性。默认 greedy 在独立 ThunderAgent 自身重复时也有约四成固定请求输出不同。两组统一启用 vLLM 的
VLLM_BATCH_INVARIANT=1。先做新缓存盐的 128×3 固定输入配对、64 个真实 program
配对，分别计数生成哈希、工具命令与最终消息历史的相等数。若不能通过这项检验，保留负结果。该配置和性能数字与此前默认内核分开汇报。

重试 A11/B11 都完成 64 个 program，但 B11 同时记录多次 kubectl WebSocket 写超时，B12 的工具通道关闭。将这组保留为诊断。正式闭环
A31/B31、B32/A32、A33/B33 使用 9455 内部客户端；模型生成与工具执行都在集群内计时，传回日志不在测量路径。工具命令禁用 socket，stdin 为
/dev/null，两组共享相同资源约束。增加逐工具和 program 耗时。
