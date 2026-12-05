"""Integrate sampled two-replica load during a measured batch."""

import json
import sys
from pathlib import Path


def queue_stats(folder):
    m = [json.loads(line) for line in (folder / "metrics.jsonl").open()]
    any_idle = 0
    idle_at_end = [0.0, 0.0]
    for j in (0, 1):
        live = [
            s["at"]
            for s in m
            if len(s["slots"]) == 2 and s["slots"][j].get("num_requests_running", 0) > 0
        ]
        if live:
            idle_at_end[j] = max(0, m[-1]["at"] - max(live))
    for a, b in zip(m, m[1:]):
        if len(a["slots"]) != 2:
            continue
        counts = [
            v.get("num_requests_running", 0) + v.get("num_requests_waiting", 0)
            for v in a["slots"]
        ]
        if min(counts) == 0 and max(counts) > 0:
            any_idle += b["at"] - a["at"]
    qfile = folder / "queues.jsonl"
    q = [json.loads(line) for line in qfile.open()] if qfile.is_file() else []
    return dict(
        samples=len(m),
        one_engine_busy_seconds=round(any_idle, 1),
        idle_seconds_after_last_sampled_request=[round(v, 1) for v in idle_at_end],
        max_waiting_programs=max((len(s["waiting"]) for s in q), default=None),
        sampled_waiting_seconds=round(
            sum(
                b["observed_at"] - a["observed_at"]
                for a, b in zip(q, q[1:])
                if a["waiting"]
            ),
            1,
        )
        if q
        else None,
    )


if __name__ == "__main__":
    print(
        json.dumps(
            {
                p.name: queue_stats(p)
                for p in Path(sys.argv[1]).iterdir()
                if (p / "metrics.jsonl").is_file()
            },
            indent=2,
        )
    )
