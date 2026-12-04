import json
import time
import ray
from ray import serve
from thunderagent_controller_mod.ray_serve import build_controller

ray.init(num_cpus=2, include_dashboard=False, object_store_memory=128 * 1024**2)
serve.start(
    proxy_location="HeadOnly",
    http_options={"host": "0.0.0.0", "port": 18081, "request_timeout_s": None},
)
endpoints = [f"http://127.0.0.1:18080/model-{n}" for n in range(4)]
serve.run(
    build_controller(
        {"backends": endpoints, "scheduler_interval": 1.0, "metrics_interval": 1.0}
    ),
    name="thunderagent",
    route_prefix="/",
)
print(json.dumps({"ray_version": ray.__version__, "endpoints": endpoints}), flush=True)
while True:
    time.sleep(60)
