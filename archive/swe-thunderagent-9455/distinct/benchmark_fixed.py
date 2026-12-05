"""Run on the client host with dedicated rootless Docker and the ThunderAgent checkout."""

import concurrent.futures as cf
import hashlib
import json
import math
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

label, repeats = sys.argv[1], int(sys.argv[2])
enabled = label.startswith("B")
url = os.environ["SERVE_URL"]
slots = (
    os.environ.get("MODEL_ENDPOINTS", "").split(",")
    if os.environ.get("MODEL_ENDPOINTS")
    else [f"{url}/thunder-model-{i}" for i in range(2)]
)
folder = Path(label)
folder.mkdir()
cases = json.loads(Path("tasks.json").read_text()) * repeats
template = yaml.safe_load((package_dir / "config/extra/swebench.yaml").read_text())[
    "agent"
]
barrier = threading.Barrier(len(cases) + 1)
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
                for i in range(2):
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
    case = cases[i]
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
    endpoint = url if enabled else slots[i % 2]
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
        body["cache_salt"] = f"swe-benefit-{label}-{i // len(cases)}"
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
        barrier.wait(timeout=180)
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


with cf.ThreadPoolExecutor(len(cases)) as pool:
    futures = [pool.submit(run_one, i) for i in range(len(cases))]
    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    try:
        barrier.wait(timeout=180)
        rows = [future.result() for future in futures]
    finally:
        stop.set()
        sampler.join()
times = sorted(
    s["query"]["prefill_s"]
    for r in rows
    for s in r["steps"]
    if "prefill_s" in s["query"]
)
summary = {
    "seconds": max(r["seconds"] for r in rows),
    "programs": len(rows),
    "calls": len(times),
    "p95": times[math.ceil(0.95 * len(times)) - 1] if times else None,
}
(folder / "summary.json").write_text(json.dumps(summary))
print(summary, flush=True)
