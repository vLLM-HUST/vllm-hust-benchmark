# 独立题对照

将本目录的 `observations.tar.xz` 解包到空目录。解包后运行上级归档提供的 `analyze.py`。本目录的 `tasks-manifest.json` 对应 28
道互不重复的题。将上级的 `fetch_tasks.py` 复制到本目录执行可验证原始任务记录。自然组运行上级 benchmark 脚本并让整批共享同一缓存盐；固定环境组使用本目录的
`benchmark_fixed.py`，每题一份工作树。两种实验分别配对。原生对照与固定环境限流组均保存逐次工具输出哈希。
