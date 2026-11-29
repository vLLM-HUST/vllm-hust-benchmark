"""Audit completed native pilot programs and per-replica engine telemetry."""

import collections
import json
from pathlib import Path
import sys

folder = Path(sys.argv[1])
summary = json.loads((folder / "summary.json").read_text())
rows = [json.loads(p.read_text()) for p in folder.glob("[0-9]*.json")]
samples = [
    json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()
]
window = [
    s for s in samples if summary["window_start"] <= s["at"] < summary["window_end"]
]
print(
    json.dumps(
        {
            "summary": summary,
            "exit_counts": collections.Counter(r["status"] for r in rows),
            "slots": [
                dict(collections.Counter(r["status"] for r in rows if r["i"] % 4 == i))
                for i in range(4)
            ],
            "complete_metrics_samples": sum(len(s["slots"]) == 4 for s in window),
            "window_samples": len(window),
            "kv_peak_per_replica": [
                max(
                    (
                        s["slots"][i]["kv_cache_usage_perc"]
                        for s in window
                        if len(s["slots"]) > i
                        and "kv_cache_usage_perc" in s["slots"][i]
                    ),
                    default=None,
                )
                for i in range(4)
            ],
        },
        indent=2,
    )
)
