import asyncio
import json
import time
from collections import Counter
from pathlib import Path

import ray
from ray import serve

NS = "placement-scale"
POLICY = "placement-policy"


@ray.remote(num_cpus=0)
class Policy:
    def __init__(self):
        self.decisions = {}
        self.executions = []

    def select_replica(self, request):
        if len(request.candidates) != 4:
            return None
        index = int(request.program_id.split("/")[-1])
        target = request.candidates[index % 4]
        key = request.request_id
        decision = (request.program_id, target)
        if self.decisions.setdefault(key, decision) != decision:
            raise RuntimeError("decision changed")
        return target

    def record(self, key, replica, node):
        self.executions.append((key, replica, node))

    def take(self):
        data = self.decisions, self.executions
        self.decisions, self.executions = {}, []
        return data


@serve.deployment(
    num_replicas=4, max_replicas_per_node=2, ray_actor_options={"num_cpus": 0.25}
)
class Echo:
    def __init__(self):
        self.audit = ray.get_actor(POLICY, namespace=NS)
        self.replica = serve.get_replica_context().replica_id.to_full_id_str()
        self.node = ray.util.get_node_ip_address()

    async def __call__(self, key):
        await self.audit.record.remote(key, self.replica, self.node)
        return key, self.replica


@ray.remote(num_cpus=0)
class Caller:
    async def batch(self, label, count, offset):
        handle = serve.get_deployment_handle("Echo", app_name="scale")

        async def program(index):
            session = f"{label}/{index}"
            calls = handle.options(session_id=session)
            rows = []
            for turn in range(4):
                key = f"{session}/{turn}"
                begin = time.perf_counter()
                received, replica = await calls.remote(key)
                assert received == key
                rows.append((key, replica, time.perf_counter() - begin))
            return rows

        return await asyncio.gather(*(program(i) for i in range(offset, count, 2)))


def main():
    ray.init(address="auto", namespace=NS)
    nodes = sorted(n["NodeManagerAddress"] for n in ray.nodes() if n["Alive"])
    assert len(nodes) == 2, nodes
    policy = Policy.options(name=POLICY).remote()
    serve.start(proxy_location="Disabled")
    app = Echo.options(
        request_router_config={
            "request_router_class": "rtc_serve_placement.ProgramPlacementRouter",
            "request_router_kwargs": {"actor_name": POLICY, "actor_namespace": NS},
        }
    ).bind()
    serve.run(app, name="scale", route_prefix=None)
    clients = [Caller.options(resources={f"node:{n}": 0.001}).remote() for n in nodes]
    out = Path("/tmp/scale-results")
    out.mkdir(exist_ok=True)
    try:
        for count in (64, 256, 512):
            for repeat in range(3):
                label = f"{count}-{repeat}"
                begin = time.perf_counter()
                batches = ray.get(
                    [c.batch.remote(label, count, i) for i, c in enumerate(clients)]
                )
                elapsed = time.perf_counter() - begin
                decisions, executions = ray.get(policy.take.remote())
                rows = [r for b in batches for program in b for r in program]
                expected = {f"{label}/{i}/{t}" for i in range(count) for t in range(4)}
                selected = Counter(decisions.values())
                actual = Counter((k.rsplit("/", 1)[0], v) for k, v, _ in executions)
                assert selected == actual and all(n == 4 for n in actual.values())
                assert len(decisions) == len(rows) == len(executions) == len(expected)
                assert (
                    {k for k, _, _ in executions} == {k for k, _, _ in rows} == expected
                )
                assert {(k, v) for k, v, _ in executions} == {
                    (k, v) for k, v, _ in rows
                }
                per_node = Counter(n for _, _, n in executions)
                per_replica = Counter(v for _, v, _ in executions)
                assert len(per_node) == 2 and len(per_replica) == 4
                data = dict(
                    label=label,
                    programs=count,
                    calls=len(rows),
                    seconds=elapsed,
                    nodes=per_node,
                    replicas=per_replica,
                )
                (out / f"{label}.json").write_text(
                    json.dumps(
                        dict(
                            summary=data,
                            decisions=decisions,
                            executions=executions,
                            responses=rows,
                        )
                    )
                )
                print(json.dumps(data), flush=True)
    finally:
        serve.shutdown()
        ray.shutdown()


if __name__ == "__main__":
    main()
