import asyncio
import json
import os
from pathlib import Path
import httpx

root = Path("/tmp/parity")


async def check(arm):
    origin = "http://" + os.environ["HEAD"] + ":" + {"A": "18001", "B": "8000"}[arm]
    async with httpx.AsyncClient(timeout=None, trust_env=False) as client:

        async def get(path):
            r = await client.get(origin + path)
            r.raise_for_status()
            return r.json()

        async def release(pid):
            r = await client.post(
                origin + "/programs/release", json={"program_id": pid}
            )
            r.raise_for_status()
            assert r.json()["released"]

        async def chat(pid, messages):
            r = await client.post(
                origin + "/v1/chat/completions",
                json={
                    "program_id": pid,
                    "model": "qwen",
                    "messages": messages,
                    "temperature": 0,
                    "max_tokens": 8,
                    "cache_salt": "behavior" + arm,
                },
            )
            r.raise_for_status()
            return r.json()

        assert not await get("/programs")
        urls = list((await get("/scheduler-diagnostics"))["backends"])
        slots = []
        held = []
        msgs = [{"role": "user", "content": " blue" * 5600 + " Name the color."}]
        for i in range(24):
            pid = "controlled-" + str(i)
            task = asyncio.create_task(chat(pid, msgs))
            waiting = False
            while not task.done():
                diag = await get("/scheduler-diagnostics")
                if any(s["program_id"] == pid for s in diag["waiting"]):
                    waiting = True
                    break
                await asyncio.sleep(0.025)
            if waiting:
                break
            await task
            held.append(pid)
            slots.append(urls.index((await get("/programs"))[pid]["backend"]))
        assert waiting and held and not task.done()
        queued = (await get("/programs"))[pid]
        assert queued["backend"] is None and queued["state"] == "paused"
        await release(held[0])
        r = await task
        resumed = (await get("/programs"))[pid]
        assert urls.index(resumed["backend"]) == slots[0]
        # Drain the other held programs before the continuation to leave a unique previous placement.
        for old in held[1:]:
            await release(old)
        answer = r["choices"][0]["message"]["content"]
        await chat(
            pid,
            msgs
            + [
                {"role": "assistant", "content": answer},
                {"role": "user", "content": "Repeat briefly."},
            ],
        )
        following = (await get("/programs"))[pid]
        assert (
            following["backend"] == resumed["backend"] and following["step_count"] == 2
        )
        await release(pid)
        assert not await get("/programs")
        result = dict(
            arm=arm,
            slots=slots,
            waiting_pid=pid,
            queued=queued,
            resumed=resumed,
            following=following,
            final=await get("/scheduler-diagnostics"),
        )
        (root / ("behavior-" + arm + ".json")).write_text(json.dumps(result, indent=2))
        print(arm, slots, pid, flush=True)


for a in ("A", "B"):
    asyncio.run(check(a))
