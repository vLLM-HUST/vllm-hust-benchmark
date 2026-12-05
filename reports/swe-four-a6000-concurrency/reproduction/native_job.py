"""Serve four identical native engines for the finite calibration lease."""

import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy


@ray.remote(num_gpus=1, num_cpus=2, max_restarts=0)
class NativeEngine:
    def __init__(self, script):
        self.log = open("/tmp/myc-swe-curve-native.log", "w")
        self.process = subprocess.Popen(
            ["bash", "-c", script], stdout=self.log, stderr=subprocess.STDOUT
        )

    def ready(self):
        url = f"http://{ray.util.get_node_ip_address()}:18000"
        client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        for _ in range(300):
            if self.process.poll() is not None:
                raise RuntimeError(Path(self.log.name).read_text()[-3000:])
            try:
                with client.open(url + "/v1/models", timeout=2) as response:
                    if json.load(response)["data"][0]["id"] == "qwen":
                        return url
            except OSError:
                pass
            time.sleep(2)
        raise RuntimeError("model startup exceeded ten minutes")

    def stop(self):
        self.process.terminate()
        self.process.wait()


if __name__ == "__main__":
    ray.init(address="auto")
    nodes = [n for n in ray.nodes() if n["Alive"] and n["Resources"].get("GPU") == 1]
    assert len(nodes) == 4
    script = Path("/tmp/myc-native-curve.sh").read_text()
    engines = [
        NativeEngine.options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(n["NodeID"], False)
        ).remote(script)
        for n in nodes
    ]
    try:
        endpoints = ray.get([e.ready.remote() for e in engines])
        print(json.dumps(endpoints), flush=True)
        Path("/tmp/myc-native-curve-ready.json").write_text(json.dumps(endpoints))
        until = time.monotonic() + int(os.environ.get("CURVE_LEASE_SECONDS", "3600"))
        while time.monotonic() < until and not os.path.exists(
            "/tmp/myc-native-curve-stop"
        ):
            time.sleep(3)
    finally:
        ray.get([e.stop.remote() for e in engines], timeout=60)
