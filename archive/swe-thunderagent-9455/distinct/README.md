# 独立题对照

将本目录的 `observations.tar.xz` 解包到空目录。解包后运行上级归档提供的 `analyze.py`。本目录的 `tasks-manifest.json` 对应 28
道互不重复的题。将上级的 `fetch_tasks.py` 复制到本目录执行可验证原始任务记录。自然组运行本目录的 benchmark.py，整批共享同一缓存盐；固定环境组使用本目录的
`benchmark_fixed.py`，每题一份工作树。两种实验分别配对。原生对照与固定环境限流组均保存逐次工具输出哈希。

复算固定环境对照时，将本目录的归档解压到工作目录下的 distinct/observed，在工作目录执行上级提供的
fixed_analysis.py。它按题核对补丁、工具动作、退出状态和观测哈希，并分别计算首轮与续轮 P95。
