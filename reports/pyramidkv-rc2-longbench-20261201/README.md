# PyramidKV rc2 LongBench and 8-GiB serving regression

This 2026-12-01 UTC pair records candidate regression evidence for
[PyramidKV issue #1](https://github.com/vLLM-HUST/vllm-ascend-pyramidkv-hust/issues/1). Both fresh
processes installed the public
[0.4.0rc2.dev0 wheel](https://github.com/vLLM-HUST/vllm-ascend-pyramidkv-hust/releases/tag/v0.4.0rc2.dev0)
at SHA-256 `5392b2a8afa971cf0af1b9928d693ab80a71976256de87e7f85b5f9c3a4819be`. The frozen graph/MTP2
BF16 TP2 Qwen3.5-35B-A3B deployment used Ascend 910B2 physical 5/7, pinned core/Ascend revisions,
CANN 9.1.0, aligned 1368/beta-2, batched metadata configuration, and equal 8-GiB KV reservations per
worker. B0 disabled compression. B1 enabled it.

## Task quality

Each arm ran the same first 100 rows each from NarrativeQA, Qasper and 2WikiMQA. IDs 0–49 in each
task are development and IDs 50–99 are holdout. The plan hashes exactly reproduce the pinned
[rc1 reconstruction](https://github.com/vLLM-HUST/vllm-hust-benchmark/blob/5beebde98d8f2aad20becb2e9e5c17b07f9e5cf9/reports/pyramidkv-standalone-effects-20261103/private-reconstruction.json).
The fixed gate allows at most three mean F1 points and five per-task points of loss in each subset.
The gate **passed**. F1 is on a 0–100 scale.

| Split       | Task        | B0 F1 | B1 F1 | B1 − B0 |
| ----------- | ----------- | ----: | ----: | ------: |
| development | narrativeqa | 27.01 | 27.24 |   +0.22 |
| development | qasper      | 51.74 | 51.76 |   +0.02 |
| development | 2wikimqa    | 65.03 | 63.03 |   -2.00 |
| holdout     | narrativeqa | 30.74 | 29.95 |   -0.79 |
| holdout     | qasper      | 49.35 | 48.87 |   -0.47 |
| holdout     | 2wikimqa    | 64.27 | 64.77 |   +0.50 |

## Serving observations

B0 and B1 completed 411 and 411 requests respectively. B0 logged 0 scheduler commits and 0 TP ACKs.
B1 logged 327 commits and 654 TP ACKs. Every commit was joined to its request and both ranks. Both
arms completed the frozen 32K C1/C2/C4 capacity probes. Those operating points leave maximum
resident capacity undetermined.

These are B1-relative-to-B0 timing observations from the same pair with three cohorts per synthetic
cell. The device-5 keepalive was present. This one-pair record leaves repeatability, the 2-GiB
pressure profile and general performance qualification open.

| Input and concurrency | Output throughput | Mean TTFT | Mean TPOT | Mean E2E |
| --------------------- | ----------------: | --------: | --------: | -------: |
| 1024-c1               |            -3.25% |    +2.22% |    +3.57% |   +3.43% |
| 1024-c4               |           +29.25% |   -42.81% |    -9.96% |  -23.45% |
| 8192-c1               |            -5.75% |    +4.33% |    +8.12% |   +6.24% |
| 8192-c4               |            -0.83% |    -9.23% |    +9.28% |   +0.80% |
| 24576-c1              |            -4.40% |    +2.16% |   +10.53% |   +4.64% |
| 24576-c4              |            -2.54% |    +2.91% |    +2.21% |   +2.52% |

All four 8K and 24K cells recorded lower output throughput with compression enabled. The 1K C4 cell
recorded higher throughput with zero compression commits.

## Evidence and reproduction

- [Contract](contract.json) and [plan manifest](plan-manifest.json) identify the exact inputs,
  driver and serving profile. Use the LongBench inputs and reconstruction steps in the pinned
  [rc1 reproduction guide](https://github.com/vLLM-HUST/vllm-hust-benchmark/blob/5beebde98d8f2aad20becb2e9e5c17b07f9e5cf9/reports/pyramidkv-standalone-effects-20261103/REPRODUCE.md).
  Install the rc2 wheel on the listed host and use the recorded
  [pair driver](run_longbench_pair.py.txt) to re-run the frozen 8-GiB experiment. The container
  image digest was unavailable from this host.
- The pair driver imports the companion [MMLU launch code](run_mmlu_pair.py.txt). Restore the
  [pinned October scorer](https://github.com/vLLM-HUST/vllm-hust-benchmark/blob/b308da7eb2ecad86a9349d0dcc0f4867c197a73a/src/vllm_hust_benchmark/mmlu_pro_pyramidkv.py)
  and its
  [historical contract](https://github.com/vLLM-HUST/vllm-hust-benchmark/blob/b308da7eb2ecad86a9349d0dcc0f4867c197a73a/reports/pyramidkv-five-dataset-adaptation-20261009/plan/contract.json)
  at the recorded module and contract paths. The
  [current MMLU capsule](https://github.com/vLLM-HUST/vllm-hust-benchmark/tree/2d54c14c8687f5a7f81c35b7abbb74f64ee7e452/reports/pyramidkv-rc2-mmlu-20261201)
  contains the model SHA-256 pins and prerequisite standalone runtime receipt. Re-check the model
  hashes and record the new host's file stats for the driver's preflight. Restore the rc2 source
  archive and wheel in the recorded tool layout, or adapt local paths and freeze a fresh contract
  before running the pair. The sealed private originals retain the request bank and copies of both
  run scripts.
- [The device release check](device-release.json) re-reads all eight original snapshots from the
  LongBench and MMLU-Pro archives. The first parser missed the separator between the chip and PID
  columns. The corrected parser matched the real process rows and confirmed that both devices
  returned to their pre-run process inventories after every arm.
- `sha256sum -c SHA256SUMS` and `python verify.py` verify the public files and recompute the gate
  from each case's exact F1 in [quality-cases.json](quality-cases.json).
- [The private audit](verify_raw_pair.py.txt) verified 822 exact payloads, SSE streams, exit
  receipts, compression events and QA F1 scores. The private archive
  `longbench-rc2-originals.tar.gz` was re-read locally against all 2515 original files. Its public
  [size and hash inventory](originals.json) records the sealed bytes.
