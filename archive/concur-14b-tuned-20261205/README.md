# CONCUR 14B 原件与 RIDE 接入快照

- [实验报告](../../reports/concur-14b-tuned-20261205/README.md)
- [独立代码仓库固定提交](https://github.com/vLLM-HUST/concur-controller/tree/46469d653bd0ce04c326cd39691b123e34375ff1)
  和 [可解包源码](concur-controller-source.zip)
- [原件包](evidence.tar.gz)、[冻结 workload](workload-manifest.json.gz)、[来源、逐文件 SHA256 和结果](archive-manifest.json)

RIDE 包名为 `ride-concur-controller`，已发布代码中的入口是 `ride.controllers` 入口组下的
`concur = concur_controller.adapter:Adapter`，角色为 `requests`。归档中的
`runs/native-and-tuned-complete/concur-tuned/controller/controller.json` 是实际运行配置。Tuned 的 20
秒决策节奏由本次实验的 `runner/controller_arms.py` 与 `runner/concur_timing.py` 接入原 RIDE 限流层。归档保留原始适配和
`runner/evidence/controller.diff`，该快照的 Tuned 功能需要随实验入口一起运行。

## 恢复与验收

在本目录执行以下命令。保留压缩包，并到新的目标目录解包。

```sh
shasum -a 256 -c SHA256SUMS
mkdir restored
tar -xzf evidence.tar.gz -C restored
unzip concur-controller-source.zip -d restored
python3 verify_restored.py restored
```

`runs/` 下四个目录分别保存 Original-Local 300 秒、Native/Tuned 300 秒、Native/Tuned 整批和 ThunderAgent
整批。保存的原件包括原始请求事件、逐秒引擎样本、决策、输入、启动配置、环境摘要、终态和释放回执。`archive-manifest.json` 的 `source` 字段是原本相对于
`experiments/program-level-evaluation` 的路径。只读聚合脚本、实跑入口及源码版本同包保留。历史执行时不同版本的 launcher SHA 可在各作业的
`engine/runtime.json` 查询，当前 runner 支持恢复这两类运行。

在已有 14B 权重、相同 vLLM/vLLM-Ascend、RIDE 与 ThunderAgent 依赖的独立 Ray 环境中，安装恢复目录中的 CONCUR
包并运行基准脚本。归档不包含模型权重或平台镜像。

```sh
python -m pip install ./restored/concur-controller
python restored/runner/tuned_run.py ./native-and-tuned-full ./workload-manifest.json.gz --budget 960 --reverse
python restored/runner/tuned_run.py ./thunderagent-full ./workload-manifest.json.gz --budget 960 --thunderagent-only
```

离线查看时单独打开报告目录里的 `evaluation.html` 即可。

## 独立 RIDE 控制器安装包

公众可从本目录下载 [wheel](ride_concur_controller-0.1.1-py3-none-any.whl)、
[对应源码](concur-controller-0.1.1-source.zip) 和 [Tuned 配置示例](concur-tuned.example.json)。代码来自
`concur-controller` 的 `b39bb77`，运行原件仍对应各自记录的历史版本。将下载的 wheel 安装进 RIDE 及执行进程使用的 Python
环境，按实例填写模型服务和状态路径。RIDE 独立注册类型为 `concur`。20 秒周期需要显式配置。
