"""Summarize complete graded batches using only stored request and engine observations."""

import json
from collections import Counter
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def summarize(folder):
    summary = read(folder / "summary.json")
    grades = read(folder / "grades.json")
    rows = [read(folder / f"{i}.json") for i in range(summary["programs"])]
    assert len(rows) == len(grades)
    samples = [
        json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()
    ]
    slots = [
        [
            s["slots"][i]
            for s in samples
            if len(s["slots"]) == 2 and "kv_cache_usage_perc" in s["slots"][i]
        ]
        for i in (0, 1)
    ]

    def delta(slot, field):
        return slot[-1][field] - slot[0][field]

    hits = sum(delta(slot, "prefix_cache_hits_total") for slot in slots)
    queries = sum(delta(slot, "prefix_cache_queries_total") for slot in slots)
    solved = sum(x["resolved"] for x in grades.values())
    return dict(
        **summary,
        solved=solved,
        solved_gpu_hour=solved * 3600 / (2 * summary["seconds"]),
        hit_rate=hits / queries if queries else None,
        samples=[len(s) for s in slots],
        peak=[max(t["kv_cache_usage_perc"] for t in slot) for slot in slots],
        preemptions=[delta(s, "num_preemptions_total") for s in slots],
        statuses=dict(Counter(r["status"] for r in rows)),
        solved_by_task=dict(
            Counter(r["id"] for r in rows if grades[str(r["i"])]["resolved"])
        ),
    )


if __name__ == "__main__":
    batches = {
        d.name: summarize(d)
        for d in sorted(Path(".").iterdir())
        if (d / "summary.json").exists() and (d / "grades.json").exists()
    }
    print(json.dumps(batches, indent=2))
