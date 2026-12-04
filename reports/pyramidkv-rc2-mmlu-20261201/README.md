# PyramidKV rc2 MMLU-Pro compatibility

This 2026-12-01 UTC receipt addresses the MMLU-Pro portion of
[PyramidKV issue #8](https://github.com/vLLM-HUST/vllm-ascend-pyramidkv-hust/issues/8). It uses the
public
[0.4.0rc2.dev0 wheel](https://github.com/vLLM-HUST/vllm-ascend-pyramidkv-hust/releases/tag/v0.4.0rc2.dev0)
with SHA-256 `5392b2a8afa971cf0af1b9928d693ab80a71976256de87e7f85b5f9c3a4819be`. The same wheel was
installed in both fresh Qwen3.5-35B-A3B BF16 TP2 processes on 910B2 devices 5 and 7. The server used
the pinned vLLM and Ascend revisions, CANN 9.1.0, graph/MTP2, and the aligned 1368/beta-2 profile.
B0 disabled compression and B1 enabled it. The frozen deployment and actual activation receipts are
included here.

## Result

| Measure                          |     B0 |     B1 |
| -------------------------------- | -----: | -----: |
| Correct on the fixed subset      |  56/70 |  55/70 |
| Strict extracted-answer accuracy | 80.00% | 78.57% |
| Transport failures               |      0 |      0 |
| Invalid extractions              |      0 |      0 |
| Length-limited responses         |      6 |      6 |
| Scheduler compression commits    |      0 |      0 |
| TP acknowledgements              |      0 |      0 |

Extracted predictions agreed on 69/70 cases. Full output text matched on 66/70 cases. The single
changed prediction on health case `mmlu-pro-06004` moved from correct to incorrect, a loss of 1.43
percentage points. The experiment leaves the cause of the answer change undetermined. The CPU audit
verified 140 raw responses and their frozen payloads. The 12,032-prompt inventory reproduced byte
for byte, spanning 898 to 2,910 input tokens. The fixed source sampler takes the first five numeric
IDs in each of 14 categories. All prompts were below the `>4096` admission threshold, so MMLU-Pro
remains `not-exercised`. Full-test accuracy remains unmeasured. This run provides no measured
compression effect on MMLU-Pro. An existing device keepalive was present and no timing claim is
drawn from this pair.

## Reproduction and evidence

- The dataset, prompt template, tokenizer, 70 selected cases and 12,032-row inventory match the
  [October input contract](https://github.com/vLLM-HUST/vllm-hust-benchmark/tree/b308da7eb2ecad86a9349d0dcc0f4867c197a73a/reports/pyramidkv-five-dataset-adaptation-20261009).
  Its reproduction guide lists the fixed input sources. The new contract freezes the standalone
  runtime and the exact wheel. The container image digest was unavailable from this environment.
- [The frozen contract](contract.json), [weights receipt](model-verification.json),
  [selected cases](tasks.json), [numeric outcomes](summary.json) and each arm's launch and exit
  receipts are public. Run `sha256sum -c SHA256SUMS` and `python verify.py` to check the files and
  recompute subset accuracy from extracted answer letters.
- The preparation and launch are recorded in [run_mmlu_pair.py.txt](run_mmlu_pair.py.txt). Replay
  with the same prepared host, published release wheel, pinned historical scorer, and official
  inputs. Adjust local paths and record a new runtime identity on a new host. The historical
  analyzer's first paired pass rejected the new standalone activation key.
  [The offline audit](verify_raw_pair.py.txt) validates each actual arm and then omits only that
  treatment key when comparing the environments. The original driver log is preserved.
- The private raw archive includes the task prompt IDs, original SSE, complete scoring inputs,
  server and device logs, and reproduction sources. `mmlu-rc2-originals.tar.gz` was re-read locally
  against all 467 original files. It is indexed by [path, size and SHA-256](originals.json). Public
  verification recomputes the numeric results from answer letters. The private audit re-parses each
  original SSE and checks exact payloads.

HLE and FrontierScience await the
[judge handoff](https://github.com/vLLM-HUST/vllm-ascend-pyramidkv-hust/issues/33). SWE V1 and
Terminal ARM64 await the
[workspace and image handoff](https://github.com/vLLM-HUST/vllm-ascend-pyramidkv-hust/issues/32).
The result is specific to the candidate compatibility contract and is filed under
[benchmark issue #254](https://github.com/vLLM-HUST/vllm-hust-benchmark/issues/254).
