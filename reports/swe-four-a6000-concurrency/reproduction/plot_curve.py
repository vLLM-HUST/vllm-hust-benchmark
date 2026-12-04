"""Read analyzed run records and plot individual repetitions and their means."""

import json
from pathlib import Path
import statistics
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

records = json.loads(Path(sys.argv[1]).read_text())
points = sorted({r["concurrency"] for r in records})
fig, axes = plt.subplots(3, 1, figsize=(8.1, 8.4), sharex=True, constrained_layout=True)
metrics = [
    ("Completed agent steps / min", lambda r: r["steps_per_minute"]),
    ("Client TTFT P95 (s)", lambda r: r["ttft_p95_s"]),
    (
        "Lowest of four GPU KV peaks (%)",
        lambda r: 100 * min(a["kv_peak"] for a in r["replicas"]),
    ),
]
for ax, (ylabel, value) in zip(axes, metrics):
    for prefix, label, color in [
        ("N", "Native vLLM", "#385a87"),
        ("B", "Request Throttling Controller", "#ba541d"),
    ]:
        xs, ys = [], []
        for x in points:
            repeated = [
                value(r)
                for r in records
                if r["arm"].startswith(prefix) and r["concurrency"] == x
            ]
            if not repeated:
                continue
            xs.append(x)
            ys.append(statistics.mean(repeated))
            ax.scatter([x] * len(repeated), repeated, color=color, s=20, alpha=0.45)
        ax.plot(xs, ys, color=color, label=label, marker="o", markerfacecolor="white")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.2)
axes[0].legend(frameon=False)
axes[-1].axhline(95, color="grey", linestyle="--", linewidth=0.8)
axes[-1].set_xlabel("Concurrent agent programs")
axes[-1].set_xticks(points)
fig.savefig(sys.argv[2], dpi=170)
