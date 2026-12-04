"""Recompute strict MMLU-Pro subset scores from published answer letters."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    contract = read("contract.json")
    tasks = read("tasks.json")
    summary = read("summary.json")
    require(
        hashlib.sha256((ROOT / "contract.json").read_bytes()).hexdigest()
        == summary["contract_sha256"],
        "Contract mismatch",
    )
    require(
        hashlib.sha256((ROOT / "tasks.json").read_bytes()).hexdigest()
        == contract["files_sha256"]["tasks.json"],
        "Task-bank mismatch",
    )
    require(len(tasks) == contract["tasks"] == 70, "Unexpected task count")
    require(len({x["case_id"] for x in tasks}) == len(tasks), "Duplicate case")
    require(
        contract["full_test_count"] == summary["full_prompt_count"] == 12032,
        "Full inventory count differs",
    )
    require(
        contract["full_eligible_tasks"] == summary["full_eligible_count"] == 0,
        "Compression-eligibility record differs",
    )
    require(summary["verified_streams"] == 2 * len(tasks), "Stream count differs")
    scores = {}
    runtime = contract["runtime"]
    require(
        hashlib.sha256((ROOT / "run_mmlu_pair.py.txt").read_bytes()).hexdigest()
        == runtime["sources"]["run_pair_sha256"],
        "Driver does not match frozen source",
    )
    for arm, flag in (("B0", "0"), ("B1", "1")):
        launch = read(arm + "-launch.json")
        require(
            launch["environment"]
            == {
                **runtime["environment"],
                "VLLM_ASCEND_PYRAMIDKV_ENABLED": flag,
            },
            "Unexpected arm activation",
        )
        for key in ("command", "method_config_sha256"):
            require(launch[key] == runtime[key], f"Frozen launch mismatch: {key}")
        report = summary["arms"][arm]
        rows = report["outcomes"]
        require(len(rows) == len(tasks), "Missing case")
        for row, task in zip(rows, tasks, strict=True):
            require(row["case_id"] == task["case_id"], "Case order differs")
            prediction = row["prediction"]
            valid = (
                row["transport_success"]
                and isinstance(prediction, str)
                and len(prediction) == 1
                and prediction in "ABCDEFGHIJ"[: task["option_count"]]
            )
            require(row["valid"] == valid, "Prediction validity differs")
            require(
                row["correct"] == (valid and prediction == task["answer"]),
                "Recorded correctness differs from the score",
            )
            require(
                row["eligible"] == (task["prompt_tokens"] > 4096), "Eligibility differs"
            )
        correct = sum(row["correct"] for row in rows)
        require(
            correct == report["correct"] and correct / len(tasks) == report["accuracy"],
            "Accuracy differs",
        )
        require(
            report["transport_failures"]
            == sum(not row["transport_success"] for row in rows),
            "Transport count differs",
        )
        require(
            report["invalid_answers"] == sum(not row["valid"] for row in rows),
            "Invalid-answer count differs",
        )
        require(
            report["length_limited"] == sum(row["length_limited"] for row in rows),
            "Output-limit count differs",
        )
        require(
            report["scheduler_commits"] == report["worker_acks"] == 0,
            "Unexpected compression",
        )
        scores[arm] = correct
    require(
        summary["accuracy_change_percentage_points"]
        == 100 * (scores["B1"] / len(tasks) - scores["B0"] / len(tasks)),
        "Accuracy delta differs",
    )
    predictions = [summary["arms"][arm]["outcomes"] for arm in ("B0", "B1")]
    require(
        summary["paired_predictions_equal"]
        == sum(
            a["prediction"] == b["prediction"]
            for a, b in zip(*predictions, strict=True)
        ),
        "Prediction-match count differs",
    )
    print(json.dumps({"count_per_arm": len(tasks), "correct": scores}, indent=2))


if __name__ == "__main__":
    main()
