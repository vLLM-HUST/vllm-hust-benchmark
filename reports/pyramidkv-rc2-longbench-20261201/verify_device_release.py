"""Recompute device release from both sealed runs' original npu-smi snapshots."""

import argparse
import hashlib
import json
import re
import tarfile
from pathlib import Path

PROCESS = re.compile(r"^\|\s*(5|7)\s+\d+\s*\|\s*(\d+)\s+[^|]+\|", re.MULTILINE)
EMPTY = re.compile(r"No running processes found in NPU (5|7)\b")


def process_inventory(snapshot):
    if "Process id" not in snapshot:
        raise ValueError("Device process table is missing")
    processes = {"5": [], "7": []}
    for device, pid in PROCESS.findall(snapshot):
        processes[device].append(int(pid))
    empty = set(EMPTY.findall(snapshot))
    for device, pids in processes.items():
        if bool(pids) == (device in empty):
            raise ValueError(
                f"NPU {device} requires process rows or an explicit empty row"
            )
        pids.sort()
    return processes


def read_pair(path, directory, names):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    archive_hash = digest.hexdigest()
    checks = {}
    with tarfile.open(path, "r:gz") as archive:
        for arm, name in zip(("B0", "B1"), names, strict=True):
            inventories = {}
            snapshots = {}
            for stage in ("before", "after"):
                member = f"{directory}{name}-device-{stage}.txt"
                with archive.extractfile(member) as stream:
                    data = stream.read()
                inventories[stage] = process_inventory(data.decode())
                snapshots[stage] = {
                    "member": member,
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            if inventories["before"] != inventories["after"]:
                raise ValueError(
                    f"{path.name}: device process inventory changed for {arm}"
                )
            checks[arm] = {
                "restored_processes": inventories["after"],
                "snapshots": snapshots,
            }
    return {"archive_sha256": archive_hash, "checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mmlu", type=Path, required=True)
    parser.add_argument("--longbench", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            {
                "mmlu": read_pair(args.mmlu, "paired/", ("B0", "B1")),
                "longbench": read_pair(args.longbench, "", ("baseline", "pyramidkv")),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
