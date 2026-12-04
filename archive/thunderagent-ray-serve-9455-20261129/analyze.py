import gzip
import json
import statistics
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
labels = sys.argv[1:] or ["A1", "B1", "A2", "B2", "A3", "B3"]
summaries = {}
requests = {}
for label in labels:
    folder = root / label
    s = json.loads((folder / "summary.json").read_text())
    data = json.loads((folder / "requests.json").read_text())
    records = {(r["id"], r["turn"]): r for r in data}
    assert len(records) == 384 and len({p for p, _ in records}) == 128
    requests[label] = records
    samples = json.load(gzip.open(folder / "samples.json.gz", "rt"))
    s["queue_area_program_seconds"] = sum(
        len(a["waiting"]) * (b["time"] - a["time"])
        for a, b in zip(samples, samples[1:])
    )
    s["peak_model_waiting"] = [
        max(row["models"][i]["num_requests_waiting"] for row in samples)
        for i in range(2)
    ]
    summaries[label] = s
pairs = []
for a, b in zip(labels[::2], labels[1::2]):
    x, y = requests[a], requests[b]
    assert x.keys() == y.keys()
    assert all(
        tuple(x[k][f] for f in ("prompt_sha", "input", "output"))
        == tuple(y[k][f] for f in ("prompt_sha", "input", "output"))
        for k in x
    )
    pairs.append(
        dict(
            a=a,
            b=b,
            makespan_ratio=summaries[b]["seconds"] / summaries[a]["seconds"],
            p95_ratio=summaries[b]["p95"] / summaries[a]["p95"],
            different_output_hashes=sum(
                x[k]["answer_sha"] != y[k]["answer_sha"] for k in x
            ),
        )
    )
m, t = (
    statistics.geometric_mean(p[k] for p in pairs)
    for k in ("makespan_ratio", "p95_ratio")
)
print(
    json.dumps(
        dict(
            summaries=summaries,
            pairs=pairs,
            makespan_ratio=m,
            p95_ratio=t,
            performance_gate_pass=(m <= 1.05 and t <= 1.10),
        ),
        indent=2,
    )
)
