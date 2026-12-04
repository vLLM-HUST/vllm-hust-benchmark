import json
import time
import ray
from ray import serve
from ray.serve.exceptions import RequestCancelledError


@ray.remote(num_cpus=0)
class Gate:
    def __init__(self, hold):
        self.hold = hold
        self.seen = 0

    def select_replica(self, request):
        self.seen += 1
        if self.hold or len(request.candidates) != 4:
            return None
        return request.candidates[int(request.program_id) % 4]

    def count(self):
        return self.seen


@ray.remote(num_cpus=0)
class Ledger:
    def __init__(self):
        self.rows = []

    def append(self, key, replica):
        self.rows.append((key, replica))

    def read(self):
        return self.rows


@serve.deployment(
    num_replicas=4, max_replicas_per_node=2, ray_actor_options={"num_cpus": 0.25}
)
class Worker:
    def __init__(self, ledger):
        self.ledger = ledger

    async def __call__(self, key):
        replica = serve.get_replica_context().replica_id.to_full_id_str()
        await self.ledger.append.remote(key, replica)
        return replica


def main():
    ray.init(address="auto", namespace="recovery")
    serve.start(proxy_location="Disabled")
    try:
        ledger = Ledger.remote()
        gate = Gate.options(name="controller").remote(True)
        w = Worker.options(
            request_router_config={
                "request_router_class": "rtc_serve_placement.ProgramPlacementRouter",
                "request_router_kwargs": {
                    "actor_name": "controller",
                    "actor_namespace": "recovery",
                },
            }
        )
        h = serve.run(w.bind(ledger), name="recovery", route_prefix=None)
        replies = [h.options(session_id=str(i)).remote(i) for i in range(128)]
        until = time.monotonic() + 45
        while ray.get(gate.count.remote()) < 2:
            assert time.monotonic() < until
            time.sleep(0.05)
        ray.kill(gate)
        for response in replies[::2]:
            response.cancel()
        for response in replies[::2]:
            try:
                response.result(timeout_s=10)
            except RequestCancelledError:
                pass
            else:
                raise AssertionError("cancelled request returned")
        assert not ray.get(ledger.read.remote())
        until = time.monotonic() + 30
        while True:
            try:
                fresh = Gate.options(name="controller").remote(False)
                break
            except ValueError:
                assert time.monotonic() < until
                time.sleep(0.1)
        finished = {i: replies[i].result(timeout_s=45) for i in range(1, 128, 2)}
        audit = ray.get(ledger.read.remote())
        assert len(audit) == 64 and dict(audit) == finished
        ids = sorted(set(finished.values()))
        assert len(ids) == 2
        assert all(finished[i] == ids[0 if i % 4 == 1 else 1] for i in finished)
        print(
            json.dumps(
                dict(
                    submitted=128,
                    cancelled=64,
                    recovered=len(finished),
                    executions=len(audit),
                    cancelled_executions=sum(i % 2 == 0 for i, _ in audit),
                    replacement_policy_calls=ray.get(fresh.count.remote()),
                )
            ),
            flush=True,
        )
    finally:
        serve.shutdown()
        ray.shutdown()


if __name__ == "__main__":
    main()
