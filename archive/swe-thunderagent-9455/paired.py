"""Compare observable agent actions and final worktrees by task and repeat index."""

import json
from pathlib import Path


def paired(a, b):
    left, right = Path(a), Path(b)
    n = json.loads((left / "summary.json").read_text())["programs"]
    results = []
    for i in range(n):
        ra, rb = [json.loads((d / f"{i}.json").read_text()) for d in (left, right)]
        assert ra["id"] == rb["id"]

        def actions(r):
            return [
                (x["tool"].get("action"), x["tool"].get("returncode"))
                for x in r["steps"]
            ]

        same_patch = (left / f"{i}.patch").read_bytes() == (
            right / f"{i}.patch"
        ).read_bytes()
        results.append(
            {
                "task": ra["id"],
                "i": i,
                "identical_actions": actions(ra) == actions(rb),
                "identical_patch": same_patch,
                "identical_status": ra["status"] == rb["status"],
            }
        )
    return {
        k: sum(v[k] for v in results)
        for k in ["identical_actions", "identical_patch", "identical_status"]
    } | {"programs": n}


if __name__ == "__main__":
    print(
        json.dumps(
            {
                a + "-" + b: paired(a, b)
                for a, b in [
                    ("A7", "B7"),
                    ("A28", "B28"),
                    ("A28r", "B28r"),
                    ("N28", "B28"),
                    ("N28", "B28r"),
                ]
                if Path(a, "summary.json").exists() and Path(b, "summary.json").exists()
            },
            indent=2,
        )
    )
