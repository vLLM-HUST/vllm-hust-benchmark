import json
import statistics
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

root = Path(__file__).parent
batches = defaultdict(list)
with tarfile.open(root / "traces.tar.gz") as tar:
    for member in tar:
        if not member.name.endswith(".json"):
            continue
        data = json.load(tar.extractfile(member))
        s = data["summary"]
        n = s["programs"]
        required = {f"{s['label']}/{i}/{t}" for i in range(n) for t in range(4)}
        executed = data["executions"]
        replied = data["responses"]
        decided = data["decisions"]
        assert len(executed) == len(replied) == len(decided) == len(required)
        assert {k for k, _, _ in executed} == {k for k, _, _ in replied} == required
        assert {(k, r) for k, r, _ in executed} == {(k, r) for k, r, _ in replied}
        targets = Counter(
            (key.rsplit("/", 1)[0], replica) for key, replica, _ in executed
        )
        assert targets == Counter(tuple(v) for v in decided.values()) and set(
            targets.values()
        ) == {4}
        assert sorted(Counter(node for _, _, node in executed).values()) == [2 * n] * 2
        assert sorted(Counter(r for _, r, _ in replied).values()) == [n] * 4
        batches[n].append(s)
assert set(batches) == {64, 256, 512}
for n, rows in sorted(batches.items()):
    assert {r["label"] for r in rows} == {f"{n}-{i}" for i in range(3)}
    print(
        n,
        sum(r["calls"] for r in rows),
        round(statistics.median(r["seconds"] for r in rows), 3),
    )
