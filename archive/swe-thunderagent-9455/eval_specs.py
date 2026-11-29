import json
from pathlib import Path
from swebench.harness.test_spec.test_spec import make_test_spec
from swebench.harness.grading import get_eval_report
import sys
import tempfile

root = Path("/data")
tasks = json.loads((root / "tasks.json").read_text())
if len(sys.argv) == 1:
    for task in tasks:
        (root / "specs" / task["instance_id"]).write_text(
            make_test_spec(task).eval_script
        )
else:
    folder = root / sys.argv[1]
    reports = {}
    for log in folder.glob("*.testlog"):
        i = int(log.stem)
        task = tasks[i % len(tasks)]
        patch = (folder / f"{i}.patch").read_text()
        # The shallow base makes git show include historical non-UTF8 source.
        # Only escape undecodable preamble bytes. Verify the test output itself is UTF-8.
        raw = log.read_bytes()
        marker = b"+ : '>>>>> Start Test Output'"
        if marker in raw:
            raw.split(marker, 1)[1].decode("utf-8")
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8") as normalized:
            normalized.write(raw.decode("utf-8", errors="backslashreplace"))
            normalized.flush()
            report = get_eval_report(
                make_test_spec(task),
                {
                    "instance_id": task["instance_id"],
                    "model_patch": patch,
                    "model_name_or_path": "qwen",
                },
                normalized.name,
                True,
            )[task["instance_id"]]
        reports[i] = report
    (folder / "grades.json").write_text(json.dumps(reports))
