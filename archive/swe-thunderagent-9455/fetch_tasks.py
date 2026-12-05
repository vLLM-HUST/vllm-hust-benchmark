"""Fetch exactly the frozen public issues and verify source records before benchmarking."""

import concurrent.futures
import hashlib
import json
from pathlib import Path
import urllib.parse
import urllib.request

root = Path(__file__).resolve().parent
manifest = json.loads((root / "tasks-manifest.json").read_text())


def fetch(offset):
    query = urllib.parse.urlencode(
        dict(
            dataset="princeton-nlp/SWE-bench_Verified",
            config="default",
            split="test",
            offset=offset,
            length=100,
        )
    )
    with urllib.request.urlopen(
        "https://datasets-server.huggingface.co/rows?" + query, timeout=60
    ) as result:
        return [entry["row"] for entry in json.load(result)["rows"]]


with concurrent.futures.ThreadPoolExecutor(5) as pool:
    data = {
        r["instance_id"]: r
        for batch in pool.map(fetch, range(0, 500, 100))
        for r in batch
    }
rows = []
for record in manifest:
    row = data[record["instance_id"]]
    digest = hashlib.sha256(
        json.dumps(row, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    if digest != record["sha256"]:
        raise ValueError(f"Dataset row changed for {record['instance_id']}")
    rows.append(row)
(root / "tasks.json").write_text(json.dumps(rows))
