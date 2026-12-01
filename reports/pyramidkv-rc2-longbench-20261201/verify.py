"""Recompute the LongBench development and holdout gates from public F1 records."""

import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same(left, right):
    return math.isclose(left, right, rel_tol=0, abs_tol=1e-10)


def main():
    contract = read("contract.json")
    summary = read("summary.json")
    require(
        hashlib.sha256((ROOT / "contract.json").read_bytes()).hexdigest()
        == summary["contract_sha256"],
        "Quality contract mismatch",
    )
    source = (ROOT / "run_longbench_pair.py.txt").read_bytes()
    require(
        hashlib.sha256(source).hexdigest() == contract["driver_sha256"],
        "Driver source mismatch",
    )
    rows = read("quality-cases.json")
    require(
        len(rows) == 300 and len({x["case_id"] for x in rows}) == 300,
        "Quality coverage mismatch",
    )
    tasks = {"narrativeqa", "qasper", "2wikimqa"}
    require(
        {row["case_id"] for row in rows}
        == {f"{task}-{i:03d}" for task in tasks for i in range(100)},
        "Unexpected task selection",
    )
    max_mean = contract["quality_gate"]["max_mean_loss_f1_points"]
    max_task = contract["quality_gate"]["max_per_task_loss_f1_points"]
    gates = {}
    for name in ("development", "holdout", "all"):
        scope = rows if name == "all" else [r for r in rows if r["subset"] == name]
        report = (
            summary["quality"] if name == "all" else summary["quality"]["subsets"][name]
        )
        losses = []
        for task in tasks:
            group = [r for r in scope if r["task"] == task]
            require(
                len(group) == (100 if name == "all" else 50),
                "QA sample allocation differs",
            )
            first = 50 if name == "holdout" else 0
            last = 50 if name == "development" else 100
            require(
                {r["case_id"] for r in group}
                == {f"{task}-{i:03d}" for i in range(first, last)},
                "Cases changed between development and holdout",
            )
            values = {}
            for metric, score_name in (("baseline", "B0"), ("pyramidkv", "B1")):
                scores = [r[score_name] for r in group]
                require(all(0 <= value <= 1 for value in scores), "F1 outside [0,1]")
                calculated = 100 * statistics.mean(scores)
                require(
                    same(calculated, report["scores"][metric][task]), "Task F1 differs"
                )
                values[score_name] = calculated
            loss = values["B0"] - values["B1"]
            require(
                same(loss, report["baseline_minus_pyramidkv_f1_points"][task]),
                "Task F1 delta differs",
            )
            losses.append(loss)
        require(
            same(statistics.mean(losses), report["mean_drop_points"]),
            "Mean F1 delta differs",
        )
        gates[name] = statistics.mean(losses) <= max_mean and max(losses) <= max_task
        if name != "all":
            require(gates[name] == report["gate_passed"], "Subset gate differs")
    require(
        all(gates.values()) == summary["quality"]["gate_passed"], "Overall gate differs"
    )
    print(json.dumps({"quality_cases": len(rows), "gates": gates}, indent=2))


if __name__ == "__main__":
    main()
