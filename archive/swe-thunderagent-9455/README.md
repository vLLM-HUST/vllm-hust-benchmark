# Reproduce the 9455 SWE-bench measurements

To inspect the published results, unpack `observations.tar.gz` into an empty directory and run
`python /path/to/analyze.py` and `python /path/to/paired.py` from that directory. Each folder
contains one observation per program, its final patch, engine metrics, official grade and held-out
test output. A complete original test-log checksum accompanies each test-output window. `gold` and
`empty` contain evaluator controls.

To run new measurements on a dedicated environment:

1. Run `python fetch_tasks.py` to verify and materialize the seven public dataset records. Set
   `DOCKER_HOST` to the isolated benchmark Docker daemon and run `bash prepare.sh`. It requires the
   local official `swebench/sweb.eval.x86_64.sympy_1776_sympy-20590:latest` image. Each derived tool
   image contains a worktree and a shallow history at the corresponding base.
1. Use the Ray branch linked from the report. Start the two fixed model replicas and the controller
   with
   `--batch-invariant --controller-on-head --max-model-len 16384 --num-gpu-blocks-override 2048 --scheduler-interval 0.5`.
   Set `SERVE_URL` to the reachable Ray ingress. Put the mini-swe-agent package from ThunderAgent
   commit `7ddc8610270e56d3b109eed8796b3a4360fc67c9` on the Python path. The measurement used OpenAI
   Python 2.54.0, `MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT=1` and local direct network access to both
   model slots.
1. Run `python benchmark.py A7 1`, then `B7 1`, `A28 4`, `B28 4`, `B28r 4`, and `A28r 4` with the
   same script. For `N28 4`, replace the Ray deployments with two standalone vLLM instances on the
   same GPUs and set `MODEL_ENDPOINTS` to their comma-separated HTTP origins. Preserve the same
   model, cache size, batch invariance, eager execution, and 2048-token batch cap. Use a fresh label
   for each batch to create a new cache domain.
1. In a trusted SWE-bench 4.1.0 environment mount the results directory at `/data`, create
   `/data/specs`, then run `python /data/eval_specs.py`. On the runner, `python grade.py LABEL`
   applies the prediction and runs the official test script in a clean container. Finish with
   `python /data/eval_specs.py LABEL` in the trusted environment. Use `gold` and `empty` to validate
   the grader independently.
