import json
import math
from pathlib import Path
from paired import paired

a, b = Path("distinct/observed/ND2"), Path("distinct/observed/BD2")
evidence = paired(a, b)
evidence["identical_tool_outputs"] = 0
for i in range(28):
    left, right = [json.loads((d / f"{i}.json").read_text()) for d in (a, b)]
    evidence["identical_tool_outputs"] += (
        left["observation_sha256"] == right["observation_sha256"]
    )
for d in (a, b):
    rows = [json.loads((d / f"{i}.json").read_text()) for i in range(28)]
    result = {}
    for first, label in [(True, "first_request_p95"), (False, "continuation_p95")]:
        times = sorted(
            s["query"]["prefill_s"]
            for r in rows
            for s in r["steps"]
            if (s["step_index"] == 1) == first and "prefill_s" in s["query"]
        )
        result[label] = times[math.ceil(0.95 * len(times)) - 1]
    evidence[d.name] = result
print(json.dumps(evidence, indent=2))
