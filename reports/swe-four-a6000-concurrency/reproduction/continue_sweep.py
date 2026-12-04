"""Continue the paired concurrency scan after its first 4/12/24 pass."""

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time


def result(arm):
    with open(f"{arm}-audit.json") as f:
        audit = json.load(f)
    if (
        audit["exit_counts"].get("RetryError")
        or audit["complete_metrics_samples"] < 0.98 * audit["window_samples"]
    ):
        raise ValueError(
            f"Invalid transport or incomplete four-replica telemetry in {arm}"
        )
    if not audit["summary"]["complete_steps"] or not audit["window_samples"]:
        raise ValueError(f"No complete steps or engine samples in {arm}")
    return audit


def run(arms):
    subprocess.run(["bash", "sweep.sh", *arms], check=True)
    for arm in arms:
        result(arm)


if __name__ == "__main__":
    os.chdir("/tmp/myc-9455-lite-curve-1129")
    # The first paired pass runs in a separate, already-started shell.
    while not Path("B24r1-audit.json").is_file():
        first = subprocess.run(
            ["pgrep", "-f", "^bash sweep.sh N4r1 B4r1"], capture_output=True
        )
        if first.returncode:
            raise RuntimeError("First pass ended before B24r1 was audited")
        time.sleep(10)
    points = [4, 12, 24]
    for c in points:
        for arm in "NB":
            result(f"{arm}{c}r1")
    while (
        points[-1] < 48 or min(result(f"N{points[-1]}r1")["kv_peak_per_replica"]) < 0.95
    ):
        c = 48 if points[-1] == 36 else 4 * math.ceil(1.5 * points[-1] / 4)
        available = (
            int(
                next(
                    line.split()[1]
                    for line in open("/proc/meminfo")
                    if line.startswith("MemAvailable:")
                )
            )
            * 1024
        )
        if available < c * 256 * 1024**2 or shutil.disk_usage(".").free < 16 * 1024**3:
            raise RuntimeError(
                f"Insufficient client resources for {c} concurrent tool environments"
            )
        run([f"B{c}r1", f"N{c}r1"])
        points.append(c)
    for c in reversed(points):
        order = "BN" if c in (4, 24) else "NB"
        run([f"{arm}{c}r2" for arm in order])
    Path("completed-sweep.json").write_text(
        json.dumps({"concurrency": points, "repetitions": 2}, indent=2)
    )
