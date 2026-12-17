# Benchmark records

Part of the GLQ documentation; start at the [README](../README.md).

These are dated records. Each section names the GPU and the vLLM version it ran on, and
some of the checkpoints measured here are no longer published; the numbers stand as
records of those runs. Current per-model results are on each model card and in
[LEADERBOARD.md](../LEADERBOARD.md).

## Matched 4-bit head-to-head (measured)

Numbers behind the matrix: GLQ vs AWQ vs NVFP4 on **one** base model (`gemma-4-26B-A4B-it`, an
MoE), **all at ~4-bit** so footprint is directly comparable, on a single RTX PRO 6000 Blackwell
(vLLM 0.23, seed 0, thinking mode). bf16 is the uncompressed ceiling. The GLQ row is the
E8-lattice build [`gemma-4-26B-A4B-it-GLQ-4bpw`](https://huggingface.co/xv0y5ncu/gemma-4-26B-A4B-it-GLQ-4bpw),
measured before the trellis codebook existed, so its decode speed is that kernel's.

| Method | bits | Weights, exact on disk¹ | MMLU-Pro n=60² | AIME-2026 n=30² |
|---|--:|--:|--:|--:|
| bf16 (ceiling) | 16 | ~50 GB | 91.7% | 90.0% |
| **GLQ 4 bpw** | 4.0 | **14.97 GB** | **93.3%** | **90.0%** |
| AWQ 4-bit | ~4.25 | 17.19 GB | 86.7% | 83.3% |
| NVFP4 (W4A4) | ~4 | 18.78 GB | 86.7% | **90.0%** |

**GLQ has the smallest footprint, the top MMLU-Pro, *and* matches the bf16 ceiling on hard
reasoning** — AIME-2026 GLQ 90.0% = bf16 90.0% = NVFP4 90.0% > AWQ 83.3% (GLQ reproduces bf16's
27/30 exactly, at <1/3 the footprint); MMLU-Pro is saturated (all 86.7–93.3%, inside the ±8% n=60
band → a tie). The trade is **decode speed**: GLQ ran the same 30-problem AIME in **58 min** vs
~24 min for AWQ/NVFP4 and ~32 min for bf16 — its W4A16 kernel is L2-codebook-gather-bound on
Blackwell, where NVFP4's native FP4 tensor cores, AWQ's Marlin, and even bf16 all decode faster.
So GLQ's win is **footprint + quality, not speed** — the pick when you are memory-bound. Full
tables, truncations, chain lengths, and caveats:
[`benchmarks/_quant_compare_gemma4_26b.md`](../benchmarks/_quant_compare_gemma4_26b.md).

<sub>¹ Exact safetensors weight bytes summed from tensor headers (tower-independent — all three ship
the identical 1.15 GB vision tower); loaded footprints track this ordering (GLQ ~14.0 < AWQ 15.6 <
NVFP4 17.1 GiB). ² Thinking mode, single-sample pass@1, seed-fixed subsets; n=60 MMLU-Pro 95% CI ≈
±8%, n=30 AIME ≈ ±15% — a fidelity comparison on one model / one GPU, not a leaderboard. NVFP4 is
W4A4 (4-bit activations) and defaults to fp8 KV, a speed edge the W4A16 methods don't take;
calibration differs per vendor. The paired GLQ-vs-bf16 view (incl. AIME-2024) is in
[Quality & footprint](#quality--footprint) below.</sub>

## Trellis 3INST vs bf16 vs NVFP4 (measured)

The same exercise for the **trellis-3INST** format on a dense model: SmolLM3-3B, one
RTX PRO 6000 Blackwell, vLLM 0.25.0, glq 0.7.1. Speed = `vllm bench sweep serve`
(random 128-in/256-out, ignore-eos, seed 42, mean of 3 runs); quality = wikitext-2 PPL +
AIME-2026 in thinking mode (32k budget, 8 samples/problem, avg@8).

| | **GLQ trellis-3INST 4 bpw** | bf16 | NVFP4 (W4A4)¹ |
|---|--:|--:|--:|
| Weights on disk | **1.9 GB** | 5.8 GB | 2.5 GB |
| Decode, 1 stream (tok/s) | **176** | 180 | 301 |
| Decode, 32 streams (tok/s) | 2,423 | 4,887 | 7,600 |
| PPL (wikitext-2) | 9.23 | 9.12 | n/a² |
| AIME-2026 avg@8 (thinking) | **41.7%** | 47.5% | 32.5% |
| 240-generation batch job, wall-clock³ | 52 min | 36 min | 32 min |

**The read**: at 4 bpw trellis, GLQ decodes **single-stream at bf16 parity** in a third of
the memory, and keeps most of the reasoning quality (−5.8 pts AIME vs bf16) where this
NVFP4 checkpoint's 4-bit activations cost −15 pts. NVFP4 is decisively faster — but its
FP4 tensor cores exist **only on Blackwell**; on the 24 GB 3090-class (sm_86) / 4090-class
(sm_89) cards GLQ targets, NVFP4 cannot use FP4 hardware, while GLQ's fp16-mma kernels have
no Blackwell dependency (core GLQ kernels validated on sm_86 / sm_89 / sm_120; the trellis
kernels measured on sm_89 (L4) and sm_120).

<sub>¹ [`Firworks/SmolLM3-3B-nvfp4`](https://huggingface.co/Firworks/SmolLM3-3B-nvfp4), a
community w4a4 checkpoint — results are scoped to it, not to NVFP4 at large. ² The
checkpoint does not load in HF transformers; quality measured via vLLM (AIME row).
³ 30 AIME problems × 8 samples at up to 32k tokens each, launched as one batch — fixed
load/compile overhead and the low-concurrency straggler tail compress the steady-state
speed ratios (3.1× at c=32 becomes 1.6× on the real job).</sub>

Where GLQ speed stands after v0.7.1 (measured, SmolLM3-3B on an RTX PRO 6000, vLLM 0.25):
**single-stream (B=1) trellis-3INST decode is at bf16 parity** — 176 vs 180 tok/s — while
using a third of the weight memory. At batch, bf16 still leads (2,423 vs 4,887 tok/s at
concurrency 32) — the batched GEMM is the remaining gap, though v0.8.14 narrowed it: a
parallel-column reduce in the batched kernel is worth −26–29% kernel time at B=16–64
(RTX PRO 6000, 27B shapes; −12–21% on an L4) and +11.8% serving throughput at
concurrency 32 (Qwen3.8-27B-3bpw, same box/workload), bit-identical outputs. On a
bandwidth-starved L4 the compressed batched kernel now beats cuBLAS-on-dense through
B=32. The shell/e8p codebooks decode
slower than trellis; their draw is the 2–8 bpw range and mixed precision. A
weight-quantization method's headline win remains **footprint** — the freed VRAM as KV /
longer-context headroom, and fitting models bf16 can't — but at 4 bpw trellis the
single-user speed cost of that footprint is now ~zero on the hardware we measured.

That parity is specific to that 3B on that card. On the larger gemma-4 26B-A4B MoE, on the
same GPU type with vLLM 0.27.1, GLQ 4 bpw decoded 88.4 tok/s at B=1 against bf16's 131.4
and NVFP4's 153.9 (the [model card](https://huggingface.co/xv0y5ncu/gemma-4-26B-A4B-it-GLQ-trellis-3inst-4bpw)).
Re-measured 2026-12-17 on the same GPU type with vLLM 0.35.0 and glq 0.8.44, one session,
`benchmarks/run_model.py`: 134.2 against 139.9 and 167.3. Most of GLQ's gain is 0.8.44's
fused MoE change: on vLLM 0.35.0 it took this checkpoint from 95.8 to 134.3 tok/s at B=1.

## Quality & footprint

### SmolLM3-3B at matched 4.5 bpw vs GPTQ

Blackwell RTX PRO 6000, 128 calibration samples,
`lm-evaluation-harness` limit=200/task (GSM8K n=500, MMLU 50/subtask).
GLQ 4.5 bpw uses two-pass mixed allocation (91 layers @ 4 bpw + 161 @
5 bpw, avg 4.64 bpw).

| Task                     | bf16   | **GLQ 4.5 bpw** | GPTQ W4 g128 |
|--------------------------|--------|-----------------|--------------|
| ARC-challenge (acc_n)    | 0.490  | **0.475**       | 0.420        |
| ARC-easy (acc_n)         | 0.745  | **0.735**       | 0.695        |
| HellaSwag (acc_n)        | 0.660  | 0.660           | **0.675**    |
| MMLU (acc)               | 0.617  | **0.603**       | 0.589        |
| TruthfulQA mc2           | 0.529  | **0.545**       | 0.515        |
| WinoGrande               | 0.655  | 0.660           | **0.670**    |
| WikiText-2 ppl ↓         | 10.67  | **10.90**       | 11.33        |
| GSM8K flex (n=500)       | 0.722  | **0.738**       | 0.688        |
| IFEval prompt-strict     | 0.310  | 0.310           | 0.285        |
| IFEval prompt-loose      | 0.325  | **0.330**       | 0.295        |
| IFEval inst-strict       | 0.478  | 0.472           | 0.453        |
| IFEval inst-loose        | 0.494  | 0.491           | 0.469        |

GLQ beats GPTQ on 10/12 metrics. WikiText-2 ppl gap to bf16: +2.2 %
(GLQ) vs +6.2 % (GPTQ). GSM8K flex matches bf16; GPTQ drops 0.034.

### Small models: SmolLM2-360M-Instruct at 4 bpw

GPTQ requires a group-size dividing the hidden dim; SmolLM2-360M's
hidden=960 is not divisible by 128, forcing `group_size=64` (~4.5 eff
bpw) and losing quality. GLQ has no group-size constraint.

| Method        | bpw stored | 5-task avg | % of bf16 |
|---------------|------|------------|-----------|
| bf16          | 16.0 | 0.557      | 100 %     |
| **GLQ 4-bit block-diagonal** (current) | 4.0 | — | **97.9 %**¹ |
| GLQ 4-bit legacy (padded) | ~6.4 eff¹ | 0.555 | 99.6 % |
| GPTQ W4 (g64) | ~4.5 | 0.486      | 87.2 %    |

5-task = ARC-e, HellaSwag, PIQA, WinoGrande, LAMBADA; 128 calibration
samples; L40S. GPTQ's LAMBADA collapses to 0.346; GLQ preserves 0.508.

<sub>¹ The original "4 bpw" checkpoint predates block-diagonal FHT and stored its
power-of-2 padding as real bits — effectively ~6.4 bits/weight, so its 99.6 % was
earned with extra storage. The true-4-bpw re-quant
(`SmolLM2-360M-Instruct-GLQ-block-diagonal-4bpw`, no longer public)
scores 97.9 % of bf16 on the same 5 tasks (paired GLQ/bf16 runs on the vLLM stack)
— still well clear of GPTQ. The group-size constraint on GPTQ applies regardless.</sub>

### Gemma-4 family — GLQ vs bf16, paired (thinking mode)

Each GLQ checkpoint was run **head-to-head against its bf16 base on the same
questions**, in thinking mode (these are reasoning models), on a single RTX PRO 6000
Blackwell with vLLM 0.23. These are **small-n fidelity** comparisons (95% CI ≈ ±8%
MMLU-Pro, ±15% AIME), single-sample pass@1 — not leaderboard scores.

| Model (GLQ vs bf16) | bpw | Footprint GLQ / bf16 | MMLU-Pro n=60 | AIME-2024 n=30 |
|---|--:|--:|--:|--:|
| Gemma-4-31B-it | 5.0 mix | **16.5** / 57.9 GiB | 90.0% vs 86.7% | 90.0% vs 86.7% |
| Gemma-4-26B-A4B-it (MoE) | 4.0 | **~15** / ~50 GiB | 93.3% vs 91.7% | 93.3% vs 93.3% |
| Gemma-4-12B-it | 5.0 mix | **6.9** / 24 GiB | 81.7% vs 78.3% | 83.3% vs 93.3%† |

On these runs GLQ is **within noise of bf16** — ahead on MMLU-Pro for all three,
ahead/tied on AIME-2024 for the 31B and 26B-A4B. †At n=30 the 12B AIME-2024 gap
(bf16 +3 items) is not statistically significant; likewise the 31B's AIME-2026
(GLQ 83.3% vs bf16 90.0%, bf16 +2 items). Footprint is the consistent win — a 31B in
16.5 GiB fits one 24–32 GB card where bf16 (~58 GiB) needs three. See each model card
for the full paired tables, thinking budgets, and caveats.

For decode speed against bf16 and NVFP4 on a current build, see
[How GLQ compares](../README.md#how-glq-compares).
