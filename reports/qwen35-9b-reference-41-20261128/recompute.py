"""Verify the published Qwen3.5-9B conservative reference from its public DAG."""

from decimal import Decimal, ROUND_FLOOR, localcontext
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "website-publication/data"
SUMMARY = DATA / "qwen35-9b-reference-41.json"


def longest(nodes, critical_path):
    finish = []
    for _, rank, seconds, parents in nodes:
        duration = Decimal(seconds)
        assert duration.is_finite() and duration > 0 and rank in (0, 1, None)
        assert len(parents) == len(set(parents))
        assert all(type(i) is int and 0 <= i < len(finish) for i in parents)
        finish.append(duration + max((finish[i] for i in parents), default=Decimal(0)))
    assert set(critical_path) <= set(range(len(nodes))) and critical_path
    assert all(a in nodes[b][3] for a, b in zip(critical_path, critical_path[1:]))
    elapsed = max(finish)
    assert elapsed == sum(Decimal(nodes[i][2]) for i in critical_path)
    return elapsed


def main():
    summary = json.loads(SUMMARY.read_bytes())
    locator = summary["recompute_graph"]
    graph = (DATA / locator["path"]).read_bytes()
    assert sha256(graph).hexdigest() == locator["sha256"]
    graph = json.loads(graph)
    assert summary["qualification"] == "qualified-lower-bound"
    assert set(summary["arms"]) == set(graph["arms"]) == {"B0", "B1"}
    for role, arm in summary["arms"].items():
        total_wall = total_ref = Decimal(0)
        total_arithmetic = 0
        for expected, row, path in zip(
            (1, 2, 3), arm["rounds"], graph["arms"][role], strict=True
        ):
            assert row["repetition"] == path["repetition"] == expected
            elapsed = longest(path["nodes"], path["critical_path"])
            wall = Decimal(row["original_wall_seconds"])
            operations = row["arithmetic_basic_lower"]
            assert elapsed == Decimal(row["projected_seconds_lower"])
            with localcontext() as context:
                context.prec, context.rounding = 32, ROUND_FLOOR
                assert 100 * elapsed / wall == Decimal(row["efficiency_percent_lower"])
                assert operations / (2 * 10**12 * wall) == Decimal(
                    row["measured_tflops_per_card_lower"]
                )
            total_wall += wall
            total_ref += elapsed
            total_arithmetic += operations
        aggregate = arm["aggregate"]
        assert total_wall == Decimal(aggregate["wall_seconds"])
        assert total_ref == Decimal(aggregate["independent_reference_seconds_lower"])
        assert total_arithmetic == aggregate["arithmetic_basic_lower"]
        with localcontext() as context:
            context.prec, context.rounding = 32, ROUND_FLOOR
            assert 100 * total_ref / total_wall == Decimal(
                aggregate["efficiency_percent_lower"]
            )
            assert total_arithmetic / (2 * 10**12 * total_wall) == Decimal(
                aggregate["effective_tflops_per_card_lower"]
            )
        print(role, total_ref, aggregate["efficiency_percent_lower"])


if __name__ == "__main__":
    main()
