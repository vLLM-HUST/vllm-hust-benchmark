"""Export benchmark timing inputs and engine counters for offline recomputation."""

import io
import json
import sys
import tarfile
from pathlib import Path


def write_json(archive, name, payload):
    data = json.dumps(payload, separators=(",", ":")).encode()
    info = tarfile.TarInfo(name)
    info.size = len(data)
    archive.addfile(info, io.BytesIO(data))


if __name__ == "__main__":
    with tarfile.open(sys.argv[1], "w:gz") as archive:
        for arg in sys.argv[2:]:
            folder = Path(arg)
            for name in ["metrics.jsonl", "summary.json"]:
                archive.add(folder / name, arcname=f"{folder.name}/{name}")
            archive.add(
                folder.with_name(folder.name + "-audit.json"),
                arcname=f"{folder.name}/audit.json",
            )
            for path in sorted(folder.glob("[0-9]*.json")):
                raw = json.loads(path.read_text())
                row = {
                    k: raw[k]
                    for k in (
                        "id",
                        "i",
                        "status",
                        "calls",
                        "start_ts",
                        "end_ts",
                        "seconds",
                    )
                }
                row["steps"] = [
                    {
                        "query": {
                            k: v
                            for k, v in step["query"].items()
                            if k in {"start_ts", "first_token_ts", "last_token_ts"}
                        },
                        "tool": {
                            k: v
                            for k, v in step["tool"].items()
                            if k in {"start_ts", "end_ts", "returncode", "exception"}
                        },
                    }
                    for step in raw["steps"]
                ]
                write_json(archive, f"{folder.name}/{path.name}", row)
