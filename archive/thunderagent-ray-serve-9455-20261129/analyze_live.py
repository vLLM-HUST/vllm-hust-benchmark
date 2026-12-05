"""Compare matched SWE-bench runs without assuming that model outputs are identical."""

import json
from collections import Counter
from pathlib import Path
from statistics import geometric_mean
import sys

root = Path(__file__).resolve().parent
labels = sys.argv[1:] or ["A1", "B1", "A2", "B2", "A3", "B3"]
pairs = []
runs = {}
for label in labels:
    run = json.loads((root / f"live64-{label}.json").read_text())
    rows = run["rows"]
    assert len(rows) == len({r["id"] for r in rows}) == 64
    assert all(r["released"] and r["calls"] == len(r["ttft"]) for r in rows)
    runs[label] = dict(**run["summary"], statuses=Counter(r["status"] for r in rows))
for a, b in zip(labels[::2], labels[1::2]):

    def by_id(label):
        rows = json.loads((root / f"live64-{label}.json").read_text())["rows"]
        return {r["id"]: r for r in rows}

    x, y = by_id(a), by_id(b)
    assert x.keys() == y.keys()
    pairs.append(
        dict(
            a=a,
            b=b,
            seconds=runs[b]["seconds"] / runs[a]["seconds"],
            p95=runs[b]["p95"] / runs[a]["p95"],
            same_history=sum(x[i]["history_sha"] == y[i]["history_sha"] for i in x),
            same_commands=sum(
                [t["command"] for t in x[i]["tools"]]
                == [t["command"] for t in y[i]["tools"]]
                for i in x
            ),
            same_status=sum(x[i]["status"] == y[i]["status"] for i in x),
        )
    )
m, t = (geometric_mean(p[k] for p in pairs) for k in ("seconds", "p95"))
print(
    json.dumps(
        dict(
            runs=runs,
            pairs=pairs,
            makespan_ratio=m,
            p95_ratio=t,
            performance_gate_pass=m <= 1.05 and t <= 1.10,
        ),
        indent=2,
    )
)
