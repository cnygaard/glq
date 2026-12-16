# Trellis fused MoE: size the grouped buffers by the routings, not the experts

Change: `moe_trellis_group_capacity` in `glq/csrc/glq_cuda.cu`, the static row capacity of
`fused_moe_trellis_3inst`'s expert-grouped buffer, from `R + E*16` to `R + min(R, E)*15`
(rounded up to 8). R = tokens × top_k, E = experts. Trellis entry only.

Box: g7e.4xlarge, RTX PRO 6000 Blackwell Server Edition 96 GB, driver 620.70.10;
install.sh v0.8.43 (vLLM 0.35.0, torch 2.14.0, transformers 5.25.1). "before" = the
installed PyPI glq 0.8.43; "after" = main 66ed908 plus this change via PYTHONPATH. The JIT
extension was rebuilt from scratch before each arm. 2026-12-16. Run output: `moe_cap_before.txt`
/ `moe_cap_after.txt` (tests + op A/B), `moe_cap_mutation.txt`, `e2e_summary.txt`,
`e2e/lt_{before,after}.txt` (the `run_model.py` runs).

## Tests (`tests/test_moe_trellis_capacity.py`, plus `tests/test_expert_arena_exactness.py`)

- Peak allocation of the op at B=1, top-2, 128 experts: 4,758,528 B before (2,056 grouped
  rows), under the 32-row capacity after. RED before, GREEN after.
- A batch equals its tokens run one at a time, byte for byte, at R == E, R < E and R > E.
  Passes on both builds. Mutation (capacity with no padding room): all three cases fail.
- The arena exactness tests: 10/10 with the change.

## Op A/B at Lightning's MoE shape (`_moe_trellis_capacity_ab.py`)

Synthetic layer: hidden 2688, moe_intermediate 1856, 128 experts, top-6, relu2 non-gated,
4 bpw. Output byte-identical at every batch size (ALL_IDENTICAL). Eager, median of 200:

| B | before µs | after µs |
|--:|--:|--:|
| 1 | 247.0 | 116.2 |
| 2 | 267.5 | 139.5 |
| 4 | 322.3 | 193.8 |
| 8 | 400.9 | 305.3 |
| 16 | 484.4 | 437.0 |
| 32 | 636.9 | 627.4 |

## End to end: Lightning-30B-A3B GLQ trellis 4 bpw, bf16, `run_model.py --greedy --repeats 3`

| | before | after |
|---|--:|--:|
| B=1 decode tok/s | 123.39 (123.38–123.40) | **210.53** (210.51–210.57) |
| B=8 decode tok/s, total | 858.3 (858.2–866.8) | **1,169.6** (1,168.9–1,169.8) |
| TTFT B=1 / B=8 | 38 / 81 ms | 39 / 84 ms |
| weights after load | 15.84 GiB | 15.84 GiB |
| KV capacity (max-model-len 4096, util 0.85) | 1,480,704 tokens | 1,482,166 tokens |
| load incl. compile and graph capture | 102.1 s | 100.0 s |
| coherence sample (greedy) | | byte-identical |

## Where the step goes now (nsys, ms per decode step, 128-token window)

"after": `e2e/lt_after_b{1,8}_cuda_gpu_kern_sum.csv`. "before" and NVFP4
(`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4`, vLLM's own kernels): `baseline/`, an
earlier profiling run of the 0.8.43 release on the same instance type and stack. Same nsys
capture (`--capture-range=cudaProfilerApi --cuda-graph-trace=node`, `run_model.py --profile
--decode 128`, `VLLM_WORKER_MULTIPROC_METHOD=spawn`). Kernels grouped by name: MoE = the
grouped/`glq_moe_` kernels, the 46-per-step expert matmul, top-k and Marlin MoE.

| | B=1 before | B=1 after | B=1 NVFP4 | B=8 before | B=8 after | B=8 NVFP4 |
|---|--:|--:|--:|--:|--:|--:|
| MoE experts + routing | 4.490 | 1.444 | 1.141 | 5.412 | 3.009 | 2.982 |
| dense linears | 2.811 | 2.650 | 1.541 | 2.993 | 2.912 | 2.241 |
| lm_head | 0.481 | 0.479 | 0.139 | 0.511 | 0.509 | 0.143 |
| copies / casts | 0.654 | 0.549 | 0.152 | 0.878 | 0.852 | 0.178 |
| rest | 0.365 | 0.309 | 0.455 | 0.769 | 0.798 | 0.663 |
| **total** | **8.801** | **5.432** | **3.429** | **10.564** | **8.080** | **6.207** |

The MoE expert matmul went from 51.9 to 18.8 µs per launch and the grouped output RHT from
21.5 to 4.7 µs: their grids no longer cover 2,056 rows. The remaining B=1 gap to NVFP4
(2.0 ms) is now mostly the dense linears (1.1 ms), the dtype casts (0.4 ms) and the bf16
lm_head (0.34 ms, a checkpoint choice).
