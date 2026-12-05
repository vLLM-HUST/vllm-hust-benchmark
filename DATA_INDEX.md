# 数据导航与 Agent 读写指南

先读 [agent.md](agent.md)，再用本页定位数据。索引只是导航，不证明实验通过、数据可比或 原件已恢复。不要因为文件位于 benchmark
就把失败、诊断、估算、历史数据当作正式成绩。

## PyramidKV rc2（2026-12-01 UTC）

[现行候选的 70 题兼容性配对](reports/pyramidkv-rc2-mmlu-20261201/README.md) 收录固定输入、逐题核算及原始流校验回执。12,032
条提示均低于压缩阈值。

[LongBench 与 8 GiB 服务回归](reports/pyramidkv-rc2-longbench-20261201/README.md) 收录 300 题质量门槛、32K
容量探针和同设备吞吐观察。

## 9455 四节点限流层配对实验（2026-11-28）

[四张 RTX A6000 的高并发实测与调度分析](reports/controller-9455-a6000-20261128/README.md)收录两种运行顺序、 逐副本 KV
压力、首轮与续轮延迟，以及可复算的脱敏逐请求证据。

## 35B C48 调度预算

[单 TP2 完整批次及独立 600 秒窗口](reports/controller-35b-c48-budget-20261126/README.md)。

## 35B 双 devbox 多轮回放（2026-11-25）

[直连与默认限流层的固定配对](reports/controller-35b-two-devbox-20261125/README.md)保留冻结输入、逐请求记录和分层图。

## 9455 上的 ThunderAgent 实际修复任务

[Ray Serve LLM 限流层的 SWE-bench Verified 实测](reports/swe-thunderagent-9455/README.md)比较相同模型副本上的限流层开关，并收录官方测试判分、逐轮首
token 延迟和 KV 容量采样。

## 四卡 SWE-bench Lite 并发曲线（2026-11-30）

[四卡并发扫描与逐组证据](reports/swe-four-a6000-concurrency/README.md)收录原生 vLLM 和限流层的反序配对、吞吐、首 token P95、逐卡 KV
指标与复算材料。

## KV-tiering 完整 SWE 历史回放补证（2026-11-17）

[2026-11-18 SWE前8轮压力诊断](reports/tech-outcomes-20261117/kv-tiering/diagnostics/swe-pressure-8turn-20261118/README.md)：新增一次1016请求/组、固定输出的Native/MOD配对，公开2032条数值及CPU复算；全流程吞吐+17.63%，同时保留TPOT回退、FS配额耗尽与后台错误。与正式五项和此前两层全量实验分开，不作为榜单或质量验收。

[分项报告](reports/tech-outcomes-20261117/kv-tiering/README.md)：完整历史实验的离线
复核，区分两层性能和三层机制，保留零/负结果。公开9臂/9885条请求的数值与离线复算入口，完整原件以保管人和受控位置索引关联；当前为草稿，不进入官方榜单或任务质量验收。

## DiffSpec 本轮补证（2026-11-15）

[合并版功能回归与历史原生 Eagle3 配对](reports/tech-outcomes-20261117/diffspec/README.md)：固定 #11 的两真实请求加受控
dummy、拒绝后缀和四 rank 一致性记录；35B 加速数字仍归属于 10 月 30 日冻结实现。

## 课题四正式送测与补测

[V2 证据导航和补测清单](docs/topic4-evidence-map.md)集中列出在途 B1/扩展对照、已有原件、四指标验收缺口和入库方式。先核对是否已有可复算证据，再安排新增测量。

算力方法以[送测 V2](docs/topic4-submission-v2-20261119.md)为准；[早期 M01 方法与配对](docs/B0_REFERENCE_COMPUTE.md)保留原计时协议和结论，供追溯。

## DeepLinkEngine 安装与流程原件（2026-11-20）

[安装、API 实测和未完成流程的可恢复存档](reports/deeplinkengine-user-journey-20261120/README.md)补齐独立 HTTP
验证，保留失败和停止原因；新增推理实验 0 次，不替代 R9/R10 或完整项目验收。

## R9 Qwen run-29 补测（2026-11-21）

[固定五项、有效算力、上下文四租户与 4.4 公开租金核算](reports/r9-qwen-run29-20261121/README.md)。 按工况保留两臂卡号与封存证据。下面保留此前阶段记录。

## R9 Qwen 已完成阶段（2026-11-21）

[Original018/R9 配对实测与原件复算](reports/r9-qwen-partial-20261121/README.md)补接 MMLU200、Frontier160、C8
4K/16K，保留 HLE 启动失败及未执行阶段，不新增推理。

## R9 书生模型集成验证（2026-11-20）

[原生单模型实测及可恢复证据](reports/r9-intern-native-20261120/README.md)记录MMLU200、C8连续4K/16K与公开R8参考的全部收益、取舍、SDK字节等价和安装/复算回执；不作为Original018或项目完整验收。

## Instance Controller 扩缩容实测（2026-11-20）

[单峰和双峰真机配对](reports/instance-controller-scaling-20261120/README.md)记录完成请求、延迟、峰内接单和预约资源，覆盖默认 CUDA
Graph 模式。

## r10 3072 长上下文修订（2026-11-24）

[V5 4.3 配对与四租户回归](reports/r10-3072-context-20261124/README.md)保存独立修订版工况、原门槛及封存摘要。

## r10 固定五项与 C8（2026-11-20）

[R10 稳定包与补丁 B0 原生 F/T 对照](reports/r10-stable-patched-b0-ft-20261123-v1/README.md)
包含两组配对的有效算力区间、原生三轮回执、源码资格复核及公开算术复算包。

[两版修复候选的 V2 4.1–4.4 证据](docs/topic4-evidence-map.md#r10-%E4%B8%A4%E4%B8%AA%E4%BF%AE%E5%A4%8D%E5%80%99%E9%80%89%E7%9A%84-v2-%E8%AF%81%E6%8D%AE)按候选保存实测、数据集、判定及封存来源。

[B1-r10 一键实测](reports/r10-fixed-five-20261120/README.md)包含固定五项、4K/16K C8、两臂评分和封存来源。

[原生 RMS 修订实测与连续写回复查](reports/r10-native-rms-20261121/README.md)包含 HLE、FrontierScience、4K/16K C8
与双卡组件数据。

[r10 native-rms 五项配对](reports/r10-native-rms-fixed-five-20261121/README.md)记录其全部五项、C8 和封存证据。

[r10 contiguous-restore 五项配对](reports/r10-contiguous-restore-fixed-five-20261121/README.md)记录其全部五项、C8
和封存证据。

## SR系列探索与候选处置（2026-11-20）

[B1-sr4 共享专家融合](reports/b1-sr4-20261120/README.md)记录两轮 C8、候选 C1 和固定五项的可公开配对结果。

[统一探索台账](reports/sr-exploration-20261120/README.md)登记已发布SR1/SR2、早期vSpec组合消融、Engine
C/E/K探索及完整MOD目录处置。已包含、无收益、退化、质量/兼容失败与尚未完成资格分别保留；推荐当前引擎增量前先核对此表。

## KV Controller 路由真机回放（2026-11-19）

[同后端配对及公开数据](reports/kv-controller-routing-20261119/README.md)记录 24 与 48 个 SWE-smith program 的整批和请求
P95。

## 课题四送测方案 V2（2026-11-19）

[固定 B0 与送测时最新 B1 的四项测试方案](docs/topic4-submission-v2-20261119.md)：明确同轮 F/T、独立参考分母、五项固定范围、16K/32K
分窗判据、按公开租赁报价估算单位成本与完整区间利用率。历史成绩保留其原版本和协议。

## r8 上下文与四租户补齐（2026-11-18 UTC）

[冻结 r8 / original018 配对补测](reports/r8-context-tenant-20261119/README.md)：真实公开历史的4K、16K、32K及四租户正式阶段全部完成，保留五窗口、租户分布、原始流与完整封存摘要；原五项不重跑。有效算力参考单独认证，不把本专项采样利用率当作效率。

## Control Plane 评测入口

- [请求限流控制器固定五项](reports/controller-r8-full-coverage-20261122/README.md)对比同一 B1 引擎直连与经控制器，覆盖轨迹重负载和闭环
  C8。服务侧矩阵速率、同费率加速卡成本和 V2 4.1 的原生参考效率分别解读。
- [三档上下文及四租户](reports/controller-r8-context-tenant-20261122/README.md)记录冻结公开历史、五个时间窗口、逐租户结果和逐卡采样。
- [35B 真实 Agent 单题执行、评分和复算](reports/request-throttling-real-agent-single-task-20261124/README.md)保留同题六次执行、两组评分器对照、三次
  program 释放及独立 MMLU-Pro B0 启动来源。六份补丁均未通过该题官方评分，三臂同题性能待测。
- [实例控制器扩缩容](reports/instance-controller-scaling-20261120/README.md)分别报告峰段接单、全窗口和资源预约。[KV Controller 路由](reports/kv-controller-routing-20261119/README.md)报告同后端配对的
  24 与 48 program 请求。

## 第八版请求限流控制器全指标复测（2026-11-22）

[固定五项、SWE Trace Heavy Load 和闭环并发 8](reports/controller-r8-full-coverage-20261122/README.md)保留配对性能、尾部时延、评分、服务侧算力下界、单位成本、双卡利用率和原始归档摘要。

[R8 双卡原生参考效率](reports/controller-r8-native-efficiency-20261123/README.md)记录直连及经请求限流控制器两臂的 §4.1
原生时钟、必要算量、独立参考和封存复算。

## 第八版请求限流控制器上下文与四租户实测（2026-11-22）

[三档上下文及四租户同引擎配对](reports/controller-r8-context-tenant-20261122/README.md)保留整阶段、五个提交窗口、逐租户请求和双卡使用率。[网站数据投影](website-publication/data/controller-r8-context-tenant-v1.json)

## SWE Trace Heavy Load 第八版请求限流控制器复测（2026-11-22）

[完整批次、分层时延和逐程序结果](reports/controller-r8-20261122-repeat/README.md)保留第二组真实双卡配对和设备采样；[网站复测数据](website-publication/data/controller-r8-heavy-load-repeat-v1.json)与首轮结果各自可追溯。

## Request Throttling Controller 第八版对照（2026-11-18）

[多轮缓存竞争与四项固定负载](reports/controller-r8-20261118/README.md)：完整保留正收益、退化、输出量和原评分；多轮新输入为合成token-ID并继承真实输出，不是完整Agent解决率。Humanity’s
Last Exam按要求暂缓。
[时延补充数据](website-publication/data/controller-r8-latency-v1.json)从已封存的请求与引擎计数器复算，区分客户端和引擎口径。

## 真实上下文与四租户补测（2026-11-15）

[双卡B0/B1配对报告](reports/context-tenant-a01-20261115/README.md)：保留全部窗口、原始流和局部负收益，追加长上下文与四租户工况判读；原五项数据不重跑。

## MuxPD 成果补证（2026-11-14）

[TP8 历史争用与 wl38 默认模式报告](reports/tech-outcomes-20261117/muxpd/README.md)： 复核 TP8 出词间隔改善及首 token
代价，首次归档 wl38 六种真实文本派生负载在 TP2/TP4 的全部 24 份结果， 含 SLO 计算、请求身份、正负结果和原件哈希。单轮性能结果不替代质量验收，也不进入官方榜单。

## vSpec 0.15.2 专题证据（2026-11-17）

[FrontierScience 与 HLE-Verified 两轮复测入口](reports/tech-outcomes-20261117/vspec/README.md)：各含 vSpec 与原生
MTP2/4/6/8 的冻结题单、脱敏吞吐、逐题号评分及独立 gamma 诊断 trace。公开目录不含题目、图像或回答正文；本地兼容补丁和质量限制见各报告。本集合是专题实验，不进入官方榜单。

## PegaFlow 本地缓存恢复慢尾归因（2026-11-10）

优化效果对比：[DMA 优化前后的本地拷贝与真实模型性能](reports/pegaflow-restore-causal-20261110/HANDOFF-20261111.md)。

[跨宿主机调查记录](reports/pegaflow-restore-causal-20261110/README.md)：四张 910B2 的 178 次固定缓冲区恢复， 以及独立
CANN、内存来源、任务数量和模型保存失败对照；追加
[IPC 与多 stream 干预](reports/pegaflow-restore-causal-20261110/FOLLOWUP.md)及完整模型验证。
[原宿主机续测与设备时间线](reports/pegaflow-restore-causal-20261110/HOST-RETURN.md)补充 98 次原生恢复： 严重慢化重新出现，多
stream 未稳定修复；完整任务记录显示，恢复变慢主要伴随任务间空档增加。
[异步路径续查](reports/pegaflow-restore-causal-20261110/ASYNC-PATH.md)再补充 90 次原生恢复及接口、NUMA、锁和设备队列对照；
将空档定位到批次接口返回之后，并保留底层触发原因的开放状态。 [驱动与队列推进](reports/pegaflow-restore-causal-20261110/QUEUES.md)补充 47
次恢复及独立队列标定， 记录驱动接收后数秒驻留和测量影响，区分已定位的阶段与仍待确认的触发原因。
[内核通道观测](reports/pegaflow-restore-causal-20261110/KERNEL-VIEW.md)补充正常节点的方法标定、
六次全标记原生恢复及慢节点继续采集的判别标准。
[2026-11-11 续查](reports/pegaflow-restore-causal-20261110/RESUME-20261111.md)补充 34 次原生恢复、118 项独立 C
对照， 记录驱动接收至硬件下发的长驻留、暂停进程干预、主机内存来源及 4GiB 严重慢尾。
[DMA 内存准备因果对照](reports/pegaflow-restore-causal-20261110/CONTAINER-DMA-20261111.md)再追加 212 次原生恢复、 50
项 C payload 和 18 项纯 DMA 准备对照，包含四卡可逆开关、随机配对与注册后仍慢的例外。
[同地址直接 HAL 对照](reports/pegaflow-restore-causal-20261110/DIRECT-DMA-20261111.md)追加 76 次正式大小恢复和 12 次
pilot， 比较 CANN 异步与预准备描述符的同步旁路，单列成本并继续验证驱动接收后、硬件下发前的驻留。
[DMA 双缓冲真实重放](reports/pegaflow-restore-causal-20261110/MODEL-RERUN-20261111.md)保存 2P2D 六组共 1,246
条正式请求及可变源数据验收： 原四会话负载完整完成；六会话仍有 128 秒原生恢复，分列预算、接纳与事件等待，并提供原件及复算入口。

## PegaFlow 四卡模拟器标定（2026-10-29）

[阶段报告与证据清单](reports/pegaflow-four-card-calibration-20261029/README.md)：81、91 各两张 910B2，包含 1,572
次训练请求执行、1,464 次保留验证执行及原生拷贝对照。报告区分实测与模拟结果，说明恢复慢尾和精度边界。

## 从哪里读、允许怎么改

原生调度适配验收见 [2026-11-09 报告](reports/pegaflow-native-scheduler-20261109/README.md)： 单容器双 910B2 的 36
次真实请求、687 轮调度状态对照及 6 项原生接口测试。该集合验证 调度/缓存状态适配，耗时预测误差需单独评估。

| 想做的事                                 | 权威入口                                                                                                              | 写入规则                                                            |
| ---------------------------------------- | --------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| 查一次运行的原始输入、输出、环境和校验和 | [submissions/](submissions/)：每轮目录中的 manifest、原始结果、日志、checksums                                        | 新运行建新目录；不手改旧指标或覆盖原件                              |
| 查专题实验、分析及验收边界               | [reports/](reports/)：先 README，再报告引用的原件/manifest                                                            | 原始证据保持不变；订正另存新版本并说明 supersedes，不抹掉失败       |
| 查正式榜单、模型配置、数据集验证         | [leaderboard-data/README.md](leaderboard-data/README.md)、[dataset-validation/](leaderboard-data/dataset-validation/) | 先验证准入，再通过已有生产流程更新；不要把所有 submissions 自动入榜 |
| 改网站展示数据                           | [website-publication/README.md](website-publication/README.md)、[data/](website-publication/data/)                    | 在 benchmark 修改来源，通过校验后以固定提交发布；不先改网站副本     |
| 查历史 MOD、迁移数据、Release 附件       | [archive/](archive/)：对应 README、manifest、release.json                                                             | 冻结原件只追加；Release/嵌套包按 manifest 核验，不执行其中代码      |
| 改实验规格、验收口径、数据结构           | [docs/](docs/)、[schemas/](schemas/)、[包内契约](src/vllm_hust_benchmark/data/)                                       | 修改契约及其测试/生成物；不能用改口径掩盖实验失败                   |
| 改生产、校验、迁移工具                   | [scripts/](scripts/) 和对应 tests                                                                                     | 先查现有工具，不将新实验结果写入测试 fixture                        |
| 查测试用例                               | [tests/fixtures/](tests/fixtures/)                                                                                    | 测试数据不是实测数据，不可用于网站成绩                              |

Archive 与 reports 内也可能同时包含代码、报告和原始数据；上述规则是安全默认值，不意味着 每个 JSON 都是原始测量。修改前读该集合的契约和
provenance。涉及原件订正时保留旧字节及说明， 不要仅重新计算 SHA256 来掩盖内容改变。

GenNova 与 GenNova Autotune 产品级独立结果已迁往
[GenNova-HUST/gennova-benchmark](https://github.com/GenNova-HUST/gennova-benchmark)。历史 MOD 索引的维护入口见
[迁移记录](reports/gennova-mod-evidence-20261105/README.md)。 旧网站采集快照中的已迁移引用标记为
`relocated-to-external-repository`，并给出新仓库固定版本入口；它不是本仓库中的产品结果副本，也不是当前公开网站可访问性的证明。

## 常用问题入口

- **固定五项与16K稳定性订正：** [复核与未决范围](reports/five-datasets-standard-20261113/STABILITY-AUDIT-v1.md)，
  区分已完成执行、实际总上下文覆盖、预算终止、合成C8及真实任务连续窗口；v1原投影保留，v2追加审计。

- **项目最终目标与里程碑区别：** [最终目标及已确认解释](reports/project-final-goals-20261113/README.md)，
  列出90%同工况参考、吞吐2×/时延20%、32K及成本30%/多租户四项最终要求；
  [本轮双阶段判定](reports/five-datasets-standard-20261113/README.md)不复用里程碑通过标记来代替最终验收。

- **PyramidKV Qwen3.5 缩池对照：**
  [TP2/C128，请求 456,704、实际 457,113 槽位](reports/pyramidkv-qwen35-pool456704-20261104/README.md)，单轮开关测量；保留
  127/128 目标请求压缩覆盖、原严格验收失败及设备变化说明。仅 Eager 性能诊断，不入正式榜单。

- **固定B0完整回答联合测量：**
  [2026-10-30配对](reports/full-answer-joint-20261030/README.md)，包含固定200题/max8192的同轮质量、时延、吞吐、利用率、公开报价成本及4K/16K连续窗口；失败配置与私有原件哈希独立保留，不替代M01旧计数轮。

- **中期 B0/B1、质量、长上下文、资源成本、M01：** [中期报告目录](reports/vllm-hust-midterm-20261019/README.md)，
  [B1 候选审计](reports/vllm-hust-midterm-20261019/B1-CANDIDATE-AUDIT.md)，以及该目录的
  `m01-*`、`quality*`、`long*` 文件/子目录。按当前报告的链接找证据，不凭文件名日期选“最新有效”。

- **MuxPD 实际 decode 图数值边界：**
  [首 D 图归约复核](reports/muxpd-prefix-first-decode-graph-20261029/README.md)，保留 v1
  构造失败、跨物理卡分配及执行路径偏差；局部同输入结果不代表答案不退化或性能验收通过。

- **Frontier 原始并发曲线：** [56-run 索引](reports/frontier-raw-recovery-20261020/README.md)。

- **迁入 benchmark 的 MOD 数据：** [2026-10-21](archive/mod-git-20261021/)、
  [2026-10-22](archive/mod-git-20261022/)；每个 capsule 的 manifest 记录原仓库、固定提交、路径和 SHA256。
  [2026-10-23 后续盘点](archive/mod-followup-20261023/README.md)列出尚待分类的 MOD 数据、BiDKV 消费者迁移、
  旧安装资产保留依据及硬件/审核阻塞；路径命中不等于可删除实测原件。
  [剩余 MOD 与安装消费者复核](archive/mod-followup-20261023/REMAINING-CONSUMERS.md)补充 SimLLM 消费者迁移、合并后公开盘点、逐
  Release 附件核对和旧本地输入的有界可用性检查。

- **大文件/Release：** [Frontier 原件](archive/frontier-recovered-20261021/README.md)、
  [源码和校准附件](archive/frontier-capsules-20261021/README.md)、
  [terminal history](archive/terminal-history-20261021/README.md)。下载固定资产后先核验包摘要，再核验成员； 本索引不联网，不枚举
  GitHub 当前所有资产，也不证明远端链接仍可下载。

- **Split-Batch 缺失原件：**
  [可用性审计](archive/mod-git-20261022/split-probe-recovery/local-reference-audit.json)。 33
  处旧引用仍不可回验，停止重复追索；新实验不能回填成旧原件恢复。恢复/补测是否继续以
  [#326 的最新决定](https://github.com/vLLM-HUST/llm-workloads-and-benchmarks/issues/326)为准，旧计划不是执行授权。

- **当前验收标准：** [README 的 Current Delivery Contract](README.md#current-delivery-contract)，
  [公开目标](docs/OFFICIAL_TARGETS.zh-CN.md)；历史规格不能覆盖当前权威契约。

- **PyramidKV Qwen2.5 同配置复测：**
  [三轮 TP1 开关对照](reports/pyramidkv-qwen25-matched-20261103/README.md)，保留当前运行时、候选代码、480 个正式请求及原始流式响应。仅
  Eager 诊断复测，不进入官方榜单。

- **PyramidKV 模型影响比较：**
  [单轮 TP2 开关对照](reports/pyramidkv-model-comparison-20261103/README.md)，同文本、同双卡配置下比较两个模型，保留用户缩减轮次的记录和可复算原件。仅
  Eager 诊断，不进入官方榜单。

- **PyramidKV KV 池压力测量：**
  [14B 并发 64、35B 并发 128 单轮 TP2 对照](reports/pyramidkv-pressure-20261103/README.md)，保留有效开关组、客户端 100
  连接限制的修正和中止记录，并核验服务端实际并发。仅 Eager 诊断，不进入官方榜单。

- **PyramidKV 固定 KV 池对照：**
  [Qwen2.5 TP2/C64，228,352 槽位单轮对照](reports/pyramidkv-pool228352-20261103/README.md)，保持请求、批预算和插件版本，核验两臂原生池容量；记录用户批准的设备变化及跨轮比较限制。仅
  Eager 诊断。

## 按路径查询（不加载大数据，不运行实验）

机器索引：[docs/data-index.json](docs/data-index.json)。包含集合、文件数、格式、入口和写入规则。 入口最多显示 12
个；`entrypoints_truncated` 表示还有其他入口。需要完整文件列表时用 `--files`。

```bash
python scripts/data_index.py --query m01
python scripts/data_index.py --query 'midterm b0' --files --limit 100
python scripts/data_index.py --query 'gdn manifest' --files
python scripts/data_index.py --query 'website-publication dataset' --files
python scripts/data_index.py --query 'archive split' --limit 100
```

查询是大小写不敏感的**路径关键词 AND**，不是 JSON 正文搜索。`matched` 是全部匹配数， `truncated` 表示输出被 `--limit`
截断；零匹配不代表实验不存在。先定位集合，再查 README、 manifest 和报告中的字段。文件数只统计 Git tracked 路径（包括已暂存新增文件），不包含未跟踪文件、
归档包内部成员或远端 Release 成员；它不是“实验数”。

## 增添、改写和验证的最短流程

### 网站引用与 Release 附件入口

[V0.75 上线与索引复核回执](docs/data-entrypoints-v075-audit.json)同步当前采集快照、133 份线上文件及 Release
附件入口；[MOD 与外部门禁复核](archive/mod-followup-20261023/V075-FOLLOWUP.md)列出仍待迁移和受阻项。 V0.75 浏览器回执见其中的公开
issue 链接，未伪称已经上传为 Release 附件。

[V0.72 上线与索引复核回执](docs/data-entrypoints-v072-audit.json)记录 2026-10-23 的线上字节校验、
发布身份订正及附件状态；它是带时间的验收快照，不替代下述当前索引，也不代表 M01 已通过。

[关联入口索引](docs/data-entrypoints.json) 补足目录索引不包含的三类信息：

- `publication_bindings`：网站 `data/` 路径到 benchmark 原文件或压缩描述符/分片的映射，包含还原后 SHA256。
- `references`：固定网站提交的前端 HTML/JS/MJS 字面引用，以及 benchmark 发布数据中的链接、结构化证据路径；保留引用来源，区分已映射、动态模板、未映射和外部链接。
- `releases`：GitHub 分页 API 返回的全部非 draft Release 及附件名称、下载 URL、大小、资产 ID、API digest、上传状态。附件通过逐 Release
  分页端点读取，避免列表内嵌清单漏项。仅 `state=uploaded` 表示上传完成； `starter`
  是未完成上传，保留失败元数据但不可当作可下载证据。包含历史附件，不将它们自动认定为当前验收证据。

[采集快照](docs/data-entrypoints-sources.json) 固定网站 commit、输入文件摘要、Release 元数据和采集时间。
发布清单优先采自线上；若获取失败，明确记录错误并标明使用的是网站 Git 中的历史副本，不能当作线上当前版本。 网站部署时会重新生成数据，网站代码提交与线上发布数据身份不是同一个概念。

```bash
python scripts/data_entrypoints.py --query midterm
python scripts/data_entrypoints.py --kind publication_bindings --query dataset
python scripts/data_entrypoints.py --kind releases --query m01 --limit 20
python scripts/data_entrypoints.py --kind assets --query profiler --limit 20
python scripts/data_entrypoints.py --query unmapped-frontend-reference

# 本地数据/描述符内容变化：离线重建并检查
python scripts/data_entrypoints.py --write
python scripts/data_entrypoints.py --check

# 网站或 Release 更新：显式联网重新采集，不修改网站，不下载 Release 附件
python scripts/data_entrypoints.py --refresh \
  --website /path/to/vllm-hust-website --revision <完整网站提交>
```

`--check` 会发现本地发布内容、分片及映射的过期情况，但不会联网发现新增/删除的远端 Release。 远端更新后应执行 `--refresh` 并审查快照差异。索引不执行
JavaScript，不保证动态链接已解析，也不证明 外部链接可下载、附件 SHA256 已回验或页面已经完成浏览器验收。`unmapped-embedded-path` 可能是原始机器路径，
不是自动判定网站断链；`snapshot_publication_status` 仅比较与采集清单的字节身份。 Release 中 manifest/inventory/SHA256SUMS
等附件也是可直接下载的入口，包内部成员仍由这些清单描述。

若既有快照包含公开 Release，而刷新返回空清单，工具会拒绝覆盖；先独立核对 API 和可见性， 不能把一次空响应当作所有附件已删除。线上清单获取失败时的历史副本回退也必须保留错误标记。

### 数据维护步骤

1. 明确要改的是原件、分析、契约还是展示；检查 worktree，保留他人改动。
1. 新实验写入独立目录，记录来源版本、模型/精度、真实芯片、参数、请求、开始结束时间、失败和局限。 测试脚本不能伪造结果；设备执行需遵守原有资源与审批规则。
1. 已有报告的结论需要订正时，追加订正/新分析并链接旧证据。可编辑当前展示和导航，但不能倒改原始测量。
1. 沿原有生产链更新派生文件、manifest、校验和及对应测试；字段语义不明确时先读 schema/生产脚本。 `.publication.json` 与
   `.publication.part-*` 是压缩发布包，不能直接把分片当 JSON 改；使用 [发布工具和格式说明](website-publication/README.md)。
1. 按任务运行下列已有校验器。它们的通过不代表硬件实验或模型正确性通过。
1. 只暂存本轮路径，然后更新导航并检查；提交审查后再发布固定版本链接。

```bash
# 根据改动范围选择；网站发布另按 website-publication/README.md 执行
python scripts/verify_submission_checksums.py --root submissions
python scripts/validate_public_leaderboard_snapshots.py
PYTHONPATH=src python -m vllm_hust_benchmark.dataset_validation --root leaderboard-data/dataset-validation
PYTHONPATH=src python -m vllm_hust_benchmark.official_targets --check --repo-root .

# 先 git add <明确的新/删路径>；只读内容变化不改变路径索引
python scripts/data_index.py --write
git add docs/data-index.json
python scripts/data_index.py --check
python -m pytest -q tests/test_data_index.py
```

目录索引 `data_index.py` 完全离线、按路径确定性生成，不读取证据正文，只写 `docs/data-index.json`。 关联入口生成器 `data_entrypoints.py`
另行读取发布数据、核验并还原发布分片；只有显式 `--refresh` 才联网， 从固定网站 Git 对象、线上发布清单及 Release API 更新采集快照。不下载或解包 Release
附件，不执行网站代码。 不要手改生成索引；CI 检查目录路径和关联入口是否与本地来源及采集快照一致。

## #326 收尾入口

[活跃消费者收尾与历史保留清单](docs/issue326-closeout.md)区分已验证入口、历史保留、缺失和外部阻塞；不再以逐篇迁移旧数字作为开放式任务。

## 五数据集共享标准（2026-11-13）

标准固定在 `docs/dataset-standards/five-datasets-v1`，两项目使用字节相同的 v1；运行目录中的旧协议不覆盖。
`python docs/dataset-standards/five-datasets-v1/verify.py` 校验所有附件。新样本、预算、评分或 tokenizer 必须另发版本。
网站只发布协议与来源索引，不分发题目、答案和原始研究用途 trace，也不把协议冻结当实测。

## 固定五项完整结果（2026-11-13）

[一键执行与完整公开指标](reports/five-datasets-standard-20261113/README.md)：
15阶段由封存原件重新核验，新增推理0阶段；保留原日期、失败父批次与负结果。 五项范围已执行完成；HLE/Frontier评分未决及真实trace的16K输入覆盖限制仍阻止整体验收。

## B1 r6固定五项复测（2026-11-14）

[15阶段封存复核与四目标验收](reports/five-datasets-r6-20261114/README.md)：10阶段复用、5阶段新增，672条solver/trace请求每臂均完成；保留质量下降、裁判未决、当前MMLU参考及16K/32K、多租户证据缺口。

## r8 当前有效算力参考（2026-11-19）

[已封存三轮认证与网站发布订正](reports/r8-compute-reference-20261119-v2/README.md)：固定MMLU200/out256、BF16/TP2，保留六份必要算量、六份同步原生计时和原完整参考分母。B1效率下界89.7838%，50%里程碑达成、90%最终目标未达成；本次补接已有结果，新增推理0轮。

## 官方 B0 0.23 C8 已封存结果（2026-11-21）

[原件与 CPU 复算](reports/official-b0-023-c8-20261121-v1/README.md)：4K/16K 合成 C8 正式阶段与独立预热；原整轮失败、新 F/T
未认证，驱动未记录。

## 官方 B0 0.23 固定全套报告（2026-11-22）

[报告与匿名复算](reports/official-b0-023-full-report-20261122-v1/README.md)：固定五项、真实上下文、四租户及三次原生
T；自动算量适用性未通过，F 与效率留空。旧 C8 原件保留，元数据归档不包含完整 SSE。

## B0 0.23 / 0.30 MTP KV 补丁复测

[独立 F/T 复测与 CPU 复算](reports/b0-mtp-kv-prefix-repair-v1/README.md)：Qwen3.5-35B-A3B，TP2。每个补丁版三轮正式计时，附算量和有效算力区间。

## R10 与 B0 0.23 / 0.30 补丁版的原生 F/T 对照（2026-11-23）

[三臂有效算力与复算证据](reports/r10-stable-patched-b0-ft-20261123-v1/README.md)汇总 R10 稳定包的一组新计时和两版 B0
的封存结果。每臂三轮，每轮 200 条。

## 官方 B0 0.30 固定配置报告（2026-11-22）

[报告、原件与匿名复算](reports/official-b0-030-full-report-20261122-v1/README.md)：固定五项、真实上下文、四租户和原三次 T。200
请求独立 companion 后自动算量合同拒绝，F/效率为空；原失败保留，C8 仅计数和时钟，元数据包省略完整 SSE。

## B0 0.28 源码候选固定配置报告（2026-11-23）

[报告、原件与匿名复算](reports/official-b0-028-source-full-report-20261123-v1/README.md)：九组原测、完整质量与原三次 T；封存
JSON 的自动 F/T 预检拒绝，F 为空。候选身份、原失败与完整准入失败均保留；元数据包不含完整 SSE。

## R12 候选 · GDN 跨请求前缀检查点

[双 910B2 冻结负载与逐请求配对汇总](reports/r12-prefill-checkpoint-20261201/README.md)收录原版 R11、dev5、dev7 及两次 dev8
实测，含命中与未命中分组、冷前缀尾延迟和输出一致性。
