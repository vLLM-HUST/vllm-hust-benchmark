import concurrent.futures as cf
import json
from pathlib import Path
import subprocess
import sys

tasks = json.loads(Path("tasks.json").read_text())
label = sys.argv[1]
folder = Path(label)
if label in ("gold", "empty"):
    folder.mkdir(exist_ok=True)
    for i, task in enumerate(tasks):
        (folder / f"{i}.patch").write_text(task["patch"] if label == "gold" else "")


def grade(path):
    i = int(path.stem)
    task = tasks[i % len(tasks)]
    script = (Path("specs") / task["instance_id"]).read_text()
    patch = path.read_bytes()
    apply = "cd /testbed\n"
    if patch:
        apply += (
            "git apply - <<'MYC_GRADE_PATCH' || exit 42\n"
            + patch.decode()
            + "\nMYC_GRADE_PATCH\n"
        )
    with (folder / f"{i}.testlog").open("wb") as log:
        result = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "-i",
                "--network",
                "none",
                "--cap-drop",
                "ALL",
                "--security-opt",
                "no-new-privileges",
                "--pids-limit",
                "128",
                "--memory",
                "3g",
                "--entrypoint",
                "/bin/bash",
                "myc-swe-benefit:" + task["instance_id"].split("-")[-1],
            ],
            input=(apply + script).encode(),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    print(i, result.returncode, flush=True)


with cf.ThreadPoolExecutor(3) as pool:
    list(pool.map(grade, folder.glob("*.patch")))
