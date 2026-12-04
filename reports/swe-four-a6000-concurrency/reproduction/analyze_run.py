"""Recompute window throughput, TTFT and KV pressure from one completed arm."""

import collections
import json
import math
import sys
from pathlib import Path


def analyze(folder):
    summary = json.loads((folder / "summary.json").read_text())
    lo, hi = summary["window_start"], summary["window_end"]
    seconds = hi - lo
    rows = [json.loads(p.read_text()) for p in folder.glob("[0-9]*.json")]
    steps = [s for r in rows for s in r["steps"]]
    count = sum(
        lo <= s["tool"].get("end_ts", 0) < hi and "returncode" in s["tool"]
        for s in steps
    )
    assert count == summary["complete_steps"]
    ttft = sorted(
        q["first_token_ts"] - q["start_ts"]
        for q in (s["query"] for s in steps)
        if q.get("first_token_ts") is not None and lo <= q["first_token_ts"] < hi
    )
    samples = [
        json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()
    ]
    window = [s for s in samples if lo <= s["at"] < hi]
    good = [
        s
        for s in window
        if len(s.get("slots", [])) == 4
        and all("kv_cache_usage_perc" in slot for slot in s["slots"])
    ]
    assert len(good) >= 0.98 * len(window) and len(good) >= 2
    replicas = []
    for i in range(4):
        slots = [s["slots"][i] for s in good]

        def delta(key):
            return slots[-1][key] - slots[0][key]

        queries = delta("prefix_cache_queries_total")
        hits = delta("prefix_cache_hits_total")
        replicas.append(
            {
                "kv_peak": max(s["kv_cache_usage_perc"] for s in slots),
                "kv_ge95_seconds": sum(
                    min(2.0, b["at"] - a["at"])
                    for a, b in zip(good, good[1:])
                    if a["slots"][i]["kv_cache_usage_perc"] >= 0.95
                ),
                "hits": hits,
                "queries": queries,
                "preemptions": delta("num_preemptions_total"),
            }
        )
    active = None
    if all("start_ts" in row for row in rows):
        active = (
            sum(max(0, min(hi, r["end_ts"]) - max(lo, r["start_ts"])) for r in rows)
            / seconds
        )
    return {
        "arm": folder.name,
        "concurrency": summary["concurrency"],
        "steps": count,
        "window_seconds": seconds,
        "steps_per_minute": count * 60 / seconds,
        "mean_active_programs": active,
        "first_token_samples": len(ttft),
        "ttft_p95_s": ttft[math.ceil(0.95 * len(ttft)) - 1] if ttft else None,
        "elapsed_including_drain_s": summary["total_seconds"],
        "exit_counts": dict(collections.Counter(r["status"] for r in rows)),
        "samples": len(good),
        "replicas": replicas,
    }


if __name__ == "__main__":
    print(json.dumps([analyze(Path(name)) for name in sys.argv[1:]], indent=2))
