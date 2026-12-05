"""Run on the client host with dedicated rootless Docker and the ThunderAgent checkout."""

import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import httpx
import yaml
from minisweagent import package_dir
from minisweagent.agents.default import DefaultAgent
from minisweagent.models.vllm_model import VllmModel

label, concurrency, warmup, duration = sys.argv[1], *map(int, sys.argv[2:])
enabled = label.startswith("B")
url = os.environ["SERVE_URL"]
slots = (
    os.environ.get("MODEL_ENDPOINTS", "").split(",")
    if os.environ.get("MODEL_ENDPOINTS")
    else [f"{url}/thunder-model-{i}" for i in range(4)]
)
folder = Path(label)
folder.mkdir()
cases = json.loads(Path("tasks.json").read_text())
template = yaml.safe_load((package_dir / "config/extra/swebench.yaml").read_text())[
    "agent"
]
barrier = threading.Barrier(concurrency + 1)
stop = threading.Event()
metrics = {
    "kv_cache_usage_perc",
    "num_requests_running",
    "num_requests_waiting",
    "num_preemptions_total",
    "prefix_cache_queries_total",
    "prefix_cache_hits_total",
}


def docker(*args, data=None, check=True):
    return subprocess.run(
        ["docker", *args],
        input=data,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        check=check,
    )


class Environment:
    def __init__(self, name):
        self.name = name
        self.observations = []

    def get_template_vars(self):
        return {"cwd": "/testbed"}

    def execute(self, command):
        result = docker(
            "exec", "-w", "/testbed", self.name, "/bin/bash", "-c", command, check=False
        )
        self.observations.append(hashlib.sha256(result.stdout.encode()).hexdigest())
        return {"returncode": result.returncode, "output": result.stdout}


def sample():
    with (
        httpx.Client(timeout=5, trust_env=False) as client,
        (folder / "metrics.jsonl").open("w") as out,
    ):
        while not stop.is_set():
            sample = {"at": time.time(), "slots": []}
            try:
                for i in range(len(slots)):
                    response = client.get(slots[i] + "/metrics")
                    response.raise_for_status()
                    slot = {}
                    for line in response.text.splitlines():
                        key = line.split("{")[0].removeprefix("vllm:")
                        if key in metrics:
                            slot[key] = float(line.split()[-1])
                    sample["slots"].append(slot)
            except Exception as error:
                sample["error"] = str(error)
            out.write(json.dumps(sample) + "\n")
            out.flush()
            stop.wait(0.5)


def run_one(i):
    generation, lane = divmod(i, concurrency)
    case = cases[(lane + generation * 5) % len(cases)]
    name = f"myc-benefit-{label.lower()}-{i}"
    docker(
        "run",
        "-d",
        "--network",
        "none",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--pids-limit",
        "96",
        "--memory",
        "2g",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "PYTHONHASHSEED=0",
        "-e",
        "TZ=UTC",
        "-e",
        "PATH=/opt/miniconda3/envs/testbed/bin:/usr/local/bin:/usr/bin:/bin",
        "--name",
        name,
        "--entrypoint",
        "sleep",
        "myc-swe-benefit:" + case["instance_id"].split("-")[-1],
        "infinity",
    )
    docker("exec", name, "touch", "-d", "@946684800", "/")
    env = Environment(name)
    pid = 10000 + i
    endpoint = url if enabled else slots[i % len(slots)]
    model = VllmModel(
        model_name="qwen",
        base_url=endpoint + "/v1",
        job_id=pid,
        step_limit=30,
        max_completion_tokens=512,
        timeout=None,
        model_kwargs={"temperature": 0},
    )
    model.client.max_retries = 0
    original = model.client.chat.completions.create

    def completion(**kwargs):
        body = kwargs["extra_body"]
        body["cache_salt"] = f"swe-curve-{label}-{lane // len(cases)}"
        if not enabled:
            body.pop("program_id", None)
            body.pop("is_last_step", None)
        return original(**kwargs)

    model.client.chat.completions.create = completion
    agent = DefaultAgent(
        model,
        env,
        **(template | {"step_limit": 30, "job_timeout": -1, "cost_limit": 0}),
    )
    try:
        if i < concurrency:
            barrier.wait(timeout=180)
        began_at = time.time()
        started = time.monotonic()
        try:
            status, detail = agent.run(case["problem_statement"])
        except Exception as error:
            status, detail = type(error).__name__, str(error)
        finally:
            if enabled:
                release = httpx.post(
                    url + "/programs/release",
                    json={"program_id": str(pid)},
                    timeout=None,
                )
                release.raise_for_status()
        elapsed = time.monotonic() - started
        patch = docker(
            "exec",
            "-w",
            "/testbed",
            name,
            "bash",
            "-ec",
            "git add -N -A && git diff --binary HEAD",
        ).stdout
        (folder / f"{i}.patch").write_text(patch)
        row = {
            "id": case["instance_id"],
            "i": i,
            "status": status,
            "detail": detail[-1024:],
            "seconds": elapsed,
            "start_ts": began_at,
            "end_ts": began_at + elapsed,
            "calls": model.n_calls,
            "steps": agent.step_timings,
            "observation_sha256": env.observations,
        }
        (folder / f"{i}.json").write_text(json.dumps(row))
        print(i, status, model.n_calls, len(patch), round(elapsed, 1), flush=True)
        return row
    finally:
        model.client.close()
        docker("rm", "-f", name)


def run_slot(slot):
    i = slot
    rows = []
    while i < concurrency or time.time() < window_end:
        row = run_one(i)
        rows.append(row)
        if row["status"] == "RetryError":
            raise RuntimeError(f"Transport failure in program {i}: {row['detail']}")
        i += concurrency
    return rows


window_end = float("inf")
with cf.ThreadPoolExecutor(concurrency) as pool:
    futures = [pool.submit(run_slot, slot) for slot in range(concurrency)]
    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    try:
        barrier.wait(timeout=180)
        start = time.time()
        window_start = start + warmup
        window_end = window_start + duration
        rows = [row for future in futures for row in future.result()]
    finally:
        stop.set()
        sampler.join()
steps = [
    step
    for row in rows
    for step in row["steps"]
    if window_start <= step["tool"].get("end_ts", 0) < window_end
    and "returncode" in step["tool"]
]
summary = {
    "concurrency": concurrency,
    "window_start": window_start,
    "window_end": window_end,
    "complete_steps": len(steps),
    "steps_per_minute": 60 * len(steps) / duration,
    "programs_including_drain": len(rows),
    "total_seconds": time.time() - start,
}
(folder / "summary.json").write_text(json.dumps(summary, indent=2))
print(summary, flush=True)
