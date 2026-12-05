"""Official mini-swe-agent, 64 different SWE-bench Verified cases at their base commits."""

import concurrent.futures as cf
import hashlib
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
import httpx
import yaml
from minisweagent import package_dir
from minisweagent.agents.default import DefaultAgent
from minisweagent.models.vllm_model import VllmModel

root = Path(__file__).resolve().parent
arm = sys.argv[1]
url = os.environ[{"A": "PARITY_REFERENCE_ORIGIN", "B": "PARITY_RAY_ORIGIN"}[arm[0]]]
cases = json.loads((root / "live64-cases.json").read_text())
config = yaml.safe_load((package_dir / "config/extra/swebench.yaml").read_text())
server = subprocess.Popen(
    ["python3", "-u", "/tmp/local/tools_fixed_fixture.py"],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    text=True,
)
lock = threading.Lock()
pending = {}
seq = 0


def reader():
    try:
        for line in server.stdout:
            obj = json.loads(line)
            f = pending.pop(obj["key"])
            if "error" in obj:
                f.set_exception(RuntimeError(obj["error"]))
            else:
                f.set_result(obj["value"])
    finally:
        for f in list(pending.values()):
            f.set_exception(RuntimeError("tool channel closed"))


threading.Thread(target=reader, daemon=True).start()


def call(i, op, **args):
    global seq
    with lock:
        seq += 1
        f = pending[seq] = cf.Future()
        server.stdin.write(json.dumps(dict(case=i, key=seq, op=op, **args)) + "\n")
        server.stdin.flush()
    try:
        return f.result(timeout=180)
    except TimeoutError as exc:
        raise RuntimeError(f"tool RPC {op} case={i} did not return") from exc


class Environment:
    def __init__(self, i):
        self.i = i
        self.tools = []

    def get_template_vars(self):
        return {"cwd": f"/tmp/rtc-local-worktrees/{self.i}"}

    def execute(self, command):
        start = time.monotonic()
        response = call(self.i, "exec", command=command)
        self.tools.append(
            dict(
                command=command,
                seconds=time.monotonic() - start,
                returncode=response["returncode"],
                output_sha=hashlib.sha256(response["output"].encode()).hexdigest(),
            )
        )
        if (
            cases[self.i]["instance_id"] == "sympy__sympy-21930"
            and command.strip() == "ls -la"
        ):
            (root / ("listing-" + arm + ".txt")).write_text(response["output"])
        return response


barrier = threading.Barrier(len(cases) + 1)


def agent(i):
    env = Environment(i)
    m = VllmModel(
        model_name="qwen",
        base_url=url + "/v1",
        job_id=9000 + i,
        step_limit=3,
        max_completion_tokens=192,
        timeout=None,
        model_kwargs={"temperature": 0},
    )
    m.client.max_retries = 0
    # Each paired run starts a new cache domain; within-run sharing stays enabled.
    original = m.client.chat.completions.create

    def with_salt(**kwargs):
        kwargs["extra_body"] = {
            **kwargs.get("extra_body", {}),
            "cache_salt": "live64-" + arm,
        }
        return original(**kwargs)

    m.client.chat.completions.create = with_salt
    a = DefaultAgent(
        m,
        env,
        **(
            {
                k: (
                    v.replace("/testbed", env.get_template_vars()["cwd"])
                    if isinstance(v, str)
                    else v
                )
                for k, v in config["agent"].items()
            }
            | {"step_limit": 3, "cost_limit": 0, "job_timeout": -1}
        ),
    )
    barrier.wait(timeout=120)
    try:
        agent_start = time.monotonic()
        status, detail = a.run(cases[i]["problem_statement"])
        release = client.post(
            url + "/programs/release", json={"program_id": str(9000 + i)}
        )
        release.raise_for_status()
        return dict(
            id=cases[i]["instance_id"],
            seconds=time.monotonic() - agent_start,
            status=status,
            calls=m.n_calls,
            tools=env.tools,
            released=release.json()["released"],
            ttft=[
                s["query"]["prefill_s"]
                for s in a.step_timings
                if "prefill_s" in s["query"]
            ],
            history_sha=hashlib.sha256(
                json.dumps([(m["role"], m["content"]) for m in a.messages]).encode()
            ).hexdigest(),
        )
    except BaseException:
        client.post(url + "/programs/release", json={"program_id": str(9000 + i)})
        raise
    finally:
        m.client.close()


try:
    with (
        httpx.Client(timeout=None, trust_env=False) as client,
        cf.ThreadPoolExecutor(len(cases)) as pool,
    ):
        assert not client.get(url + "/programs").json()
        list(pool.map(lambda i: call(i, "prepare"), range(len(cases))))
        call(0, "seal")
        futures = [pool.submit(agent, i) for i in range(len(cases))]
        barrier.wait(timeout=120)
        start = time.monotonic()
        rows = [f.result() for f in futures]
        elapsed = time.monotonic() - start
        assert (
            all(r["released"] for r in rows)
            and not client.get(url + "/programs").json()
        )
        ttfts = sorted(t for r in rows for t in r["ttft"])
        summary = {
            "seconds": elapsed,
            "p95": ttfts[math.ceil(0.95 * len(ttfts)) - 1],
            "calls": len(ttfts),
            "programs": len(rows),
            "tools": sum(len(r["tools"]) for r in rows),
        }
        (root / ("live64-" + arm + ".json")).write_text(
            json.dumps({"summary": summary, "rows": rows})
        )
        print(summary)
finally:
    server.stdin.close()
    server.wait(timeout=120)
