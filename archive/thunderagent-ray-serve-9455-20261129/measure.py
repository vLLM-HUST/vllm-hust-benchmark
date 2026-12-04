import asyncio
import gzip
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
import httpx

root = Path("/tmp/parity")
data = json.load(gzip.open(root / "input.json.gz", "rt"))
head, worker = os.environ["HEAD"], os.environ["WORKER"]
native = [f"http://{ip}:18000" for ip in (head, worker)]
slots = [f"http://{head}:8000/thunder-model-{i}" for i in range(2)]
origins = {
    "A": f"http://{head}:18001",
    "B": f"http://{head}:8000",
    "C": f"http://{head}:18002",
}
metrics = (
    "kv_cache_usage_perc",
    "num_requests_running",
    "num_requests_waiting",
    "prefix_cache_hits_total",
    "prefix_cache_queries_total",
    "num_preemptions_total",
)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


async def run(label):
    arm = label[0]
    ctrl = origins.get(arm)
    models = native if arm in ("A", "N") else slots
    folder = root / label
    folder.mkdir()
    samples = []
    records = []
    done = asyncio.Event()
    async with httpx.AsyncClient(
        timeout=None,
        trust_env=False,
        limits=httpx.Limits(max_connections=512, max_keepalive_connections=256),
    ) as c:

        async def get(url):
            r = await c.get(url)
            r.raise_for_status()
            return r.json()

        async def snapshot():
            replies = await asyncio.gather(*(c.get(u + "/metrics") for u in models))
            values = []
            for r in replies:
                r.raise_for_status()
                v = {}
                for line in r.text.splitlines():
                    if line.startswith("vllm:"):
                        key = line.split("{")[0][5:]
                        if key in metrics:
                            v[key] = float(line.split()[-1])
                assert "kv_cache_usage_perc" in v
                values.append(v)
            diag = await get(ctrl + "/scheduler-diagnostics") if ctrl else {}
            return {
                "time": time.monotonic(),
                "models": values,
                "waiting": [
                    (x["program_id"], x["state"]) for x in diag.get("waiting", [])
                ],
                "backends": list(diag.get("backends", {}).values()),
            }

        async def sampler():
            while not done.is_set():
                samples.append(await snapshot())
                try:
                    await asyncio.wait_for(done.wait(), 0.45)
                except asyncio.TimeoutError:
                    pass

        async def post_release(pid):
            r = await c.post(ctrl + "/programs/release", json={"program_id": pid})
            r.raise_for_status()
            assert r.json()["released"]

        async def request(endpoint, pid, msgs, n, salt):
            payload = {
                "model": "qwen",
                "messages": msgs,
                "temperature": 0,
                "max_tokens": n,
                "ignore_eos": True,
                "cache_salt": salt,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            if ctrl:
                payload["program_id"] = pid
            start = time.monotonic()
            first = None
            usage = None
            ended = False
            content = []
            async with c.stream(
                "POST", endpoint + "/v1/chat/completions", json=payload
            ) as r:
                if r.status_code != 200:
                    raise RuntimeError((r.status_code, (await r.aread())[:600]))
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    msg = line[5:].strip()
                    if msg == "[DONE]":
                        ended = True
                        continue
                    obj = json.loads(msg)
                    for choice in obj["choices"]:
                        piece = choice["delta"].get("content")
                        if piece:
                            if first is None:
                                first = time.monotonic()
                            content.append(piece)
                    if obj.get("usage"):
                        usage = obj["usage"]
            assert ended and first and usage and usage["completion_tokens"] == n, (
                pid,
                n,
                usage,
            )
            return {
                "ttft": first - start,
                "latency": time.monotonic() - start,
                "prompt_sha": digest(msgs),
                "input": usage["prompt_tokens"],
                "output": n,
                "answer_sha": digest("".join(content)),
            }

        # Fixed warm-up gives both schedulers the same request size before the batch.
        for i in range(4):
            pid = "warm-" + str(i)
            await request(
                ctrl or models[i % 2],
                pid,
                next(iter(data.values()))[0]["messages"],
                4,
                label + "-warm",
            )
            if ctrl:
                await post_release(pid)
        if ctrl:
            assert not await get(ctrl + "/programs")
        await snapshot()
        obs = asyncio.create_task(sampler())

        async def program(i, pid, turns):
            for j, t in enumerate(turns):
                row = await request(
                    ctrl or models[i % 2],
                    pid,
                    t["messages"],
                    t["out"],
                    label + "-batch",
                )
                records.append(dict(id=pid, turn=j, **row))
                if j < 2:
                    await asyncio.sleep(t["wait"])
            if ctrl:
                await post_release(pid)

        begin = time.monotonic()
        try:
            await asyncio.gather(
                *(program(i, pid, turns) for i, (pid, turns) in enumerate(data.items()))
            )
        finally:
            done.set()
            await obs
            (folder / "requests.json").write_text(json.dumps(records))
            with gzip.open(folder / "samples.json.gz", "wt") as f:
                json.dump(samples, f)
        elapsed = time.monotonic() - begin
        final = await get(ctrl + "/programs") if ctrl else {}
        assert not final and len(records) == 384
        p95 = sorted(r["ttft"] for r in records)[math.ceil(0.95 * len(records)) - 1]
        summary = dict(
            label=label,
            seconds=elapsed,
            p95=p95,
            requests=len(records),
            input=sum(r["input"] for r in records),
            output=sum(r["output"] for r in records),
            peak_queue=max(len(s["waiting"]) for s in samples),
            ever_queued=len({i for s in samples for i, _ in s["waiting"]}),
            final_programs=final,
            peak_kv=[
                max(s["models"][i]["kv_cache_usage_perc"] for s in samples)
                for i in range(2)
            ],
        )
        (folder / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary), flush=True)


for label in sys.argv[1:]:
    asyncio.run(run(label))
