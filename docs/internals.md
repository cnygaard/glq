# GLQ internals

Part of the GLQ documentation; start at the [README](../README.md).

## Trellis quantization: constraints, per-layer embeddings, lookup-table heads

Trellis constraints differ from the shell/e8p paths: **integer bpw only
(2–8)** — mixed precision and fractional rates are rejected rather
than silently rounded — and the fused kernel needs layer dims with
`out % 32 == 0`, `in % 64 == 0` (standard transformer shapes qualify).
Above 4 bpw the layer becomes a two-stage stacked RVQ (a K=4 code plus a
K=bpw−4 residual), which costs roughly 2× the decode of a single stage;
5–8 bpw checkpoints need **glq ≥ 0.8.0** and the 3INST variant, the default since 0.8.8.
Models with per-layer embeddings are handled automatically, with the codebook
chosen per architecture. Gemma-4 E2B/E4B route the PLE table to the shell
codebook (glq ≥ 0.7.2). Qwen3.8-Flash-Next (`qwen4_exp`) routes it to trellis
with a block-diagonal RHT (glq ≥ 0.8.20): its n-gram table is 95.4 GiB, most of
the checkpoint, and its rows are 160 wide — not a power of two — so the shell
path's full Hadamard would pad every one of them. `GLQ_PLE_CODEBOOK` and
`GLQ_PLE_BPW` override the codebook and the rate for a single run. On vLLM ≥ 0.30.0
that table can also be served from pinned host memory — see
[PLE table in host memory](moe-offload.md#ple-table-in-host-memory-qwen4exp-vllm--0300).
A joint-schema model such as Cloudflare/clef-flash reads `lm_head` only as a row lookup,
for its decision head, and never multiplies by it. For such a model `--embed-bpw N` and
`--lm-head-bpw N` (trellis, 2–8, with `--streaming`; glq ≥ 0.8.40) code `embed_tokens`
and `lm_head` as lookup tables, the same way the PLE table is coded. glq refuses both flags
for a source without `joint_head_config.json`, because a generative model multiplies by
`lm_head` for every token. On 16,384 real clef-flash rows per table, per-row trellis
measured 23.4 dB SQNR at 4 bpw, against 19.3–19.9 dB for shell at the same size. Each
248,320 × 4096 table goes from 1.89 GiB in bf16 to 0.47 GiB. vLLM 0.33's Qwen3.5 model
builds `embed_tokens` without a quantization config, so no quantized embedding format loads
there on its own. The glq plugin routes a GLQ-coded `embed_tokens` to GLQ and logs a
`glq[…embed_tokens]:` line when it does. Measured on clef-flash 4 bpw (vLLM 0.33.0, one RTX
PRO 6000): both tables at 4 bpw load in 5.33 GiB, against 8.16 GiB with both in bf16, and
EvalSafe O\*NET (first 30 documents, 1,500 questions) scores 0.8507 for both builds (bf16
0.8526).
`--streaming` is **required** for the Gemma-4 and Qwen3.5/Qwen3.8 families, not
just recommended.

## CUDA-graph decode wrapper

The B=1 autoregressive decode path is Python-dispatch-bound in eager
mode. `CUDAGraphWrapper` captures the fixed-shape decode and replays
it; benchmarks below are on SmolLM3-3B 3.5bpw, L40S.

| Mode       | GLQ 3.5 bpw | bf16   |
|------------|-------------|--------|
| Eager      | 25 tok/s    | 40     |
| CUDA graph | 37 tok/s    | 40     |

```python
from glq.cuda_graph import CUDAGraphWrapper
wrapper = CUDAGraphWrapper(model)
logits = wrapper(input_ids)   # first call captures; replays after
```

The wrapper falls back to eager for variable shapes (prefill, batch>1,
extra kwargs). For 24B models the matmul is compute-bound at B=1, so
graphs don't help (Devstral-24B GLQ 4 bpw: 6.6 tok/s eager vs 6.4
graphed).

## Tuning vLLM CUDA-graph capture sizes

vLLM captures both **FULL** model-forward graphs (single replay per fixed
shape) and **PIECEWISE** subgraphs split at attention. It derives the
capture set from the serving configuration, so a single-sequence harness
gets a short list and batched serving may fall back to PIECEWISE-only at
widths it never captured. **Read the list vLLM prints at startup rather
than predicting it** — the derivation has changed across releases. On
0.20 it was `max_num_seqs * 2`, giving `[1, 2]` for one sequence; on
0.31.0 with `--max-num-seqs 1` and one speculative token it chose
`[1, 2, 4]` with `max_cudagraph_capture_size: 4`, having accounted for
the wider verify step. For batched serving, raise the list explicitly:

```python
from vllm import LLM
llm = LLM(model="xv0y5ncu/Gemma-4-E4B-it-GLQ-4bpw",
          compilation_config={
              "cudagraph_capture_sizes": [1, 2, 4, 8, 16],
          })
```

Measured impact on Gemma-4-E4B-it-GLQ-4bpw, RTX PRO 6000 Blackwell,
256-token decode, **vLLM 0.20** (where the default was `[1, 2]`):

| Mode | B=1 tok/s | B=4 tok/s (total) |
|---|---:|---:|
| Eager | 14.4 | 35.0 |
| Piecewise + default capture `[1, 2]` | 39.4 | 132.7 |
| Piecewise + capture `[1, 2, 4, 8, 16]` | **40.0** | **157.3 (+18.5 %)** |

At B=1 the FULL graph was already captured (no change). At B=4 the
extended list keeps the FULL graph active where the default
degenerated to PIECEWISE-only, recovering ~6 tok/s per sequence.

Cost: ~10-20 MB VRAM per captured shape on 3B / E4B models (vLLM
prints the total at "Graph capturing finished in N s, took X GiB").
On 24-31B models budget ~100-200 MB per shape. Capture time is
~1 s per shape, one-time at LLM init.

## Bit widths

| bpw | Primary | Residual stages |
|-----|---------|-----------------|
| 2   | 16 b    | —                |
| 3   | 16 b    | + 8 b            |
| 4   | 16 b    | + 16 b           |
| 5   | 16 b    | + 16 b + 8 b     |
| 6   | 16 b    | + 16 b + 16 b    |
| 7   | 16 b    | + 16 b + 16 b + 8 b |
| 8   | 16 b    | + 16 b + 16 b + 16 b |

One global scale per layer; no group-size parameter. Non-power-of-2
hidden sizes use block-diagonal FHT (v0.2.9+) — e.g. 2688 is
decomposed as `2048 + 512 + 128` so on-disk storage matches the
nominal rate exactly.

The table above applies to the shell and e8p codebooks. The
[trellis codebook](#trellis-codebook---codebook-trellis--qtip-derived-tcq)
takes integer rates only: 2–4 bpw as a single K-bit trellis code, 5–8 bpw
as two stacked codes (K=4 plus a K=bpw−4 residual).

## Trellis codebook (`--codebook trellis`) — QTIP-derived TCQ

`--codebook trellis` replaces the per-8-weight lattice lookup with **trellis-coded
quantization** (TCQ) over 256-weight sequences, following
[QTIP](https://github.com/Cornell-RelaxML/qtip) (Tseng et al., 2024): a Viterbi search
encodes each row against a tail-biting trellis, so neighbouring weights share state and
the effective codebook is exponentially larger than a flat lookup at the same rate. In our
SmolLM3-3B tests it is GLQ's best format across **2–8 bpw** — at 2 bpw it clearly beats the
e8p codebook (wikitext-2 PPL 11.74 vs 13.21, bf16 9.12;
[`benchmarks/_qtip_study.md`](../benchmarks/_qtip_study.md)) — and at 4 bpw its decode is GLQ's fastest
(single-stream at bf16 parity, see
[the measured table](benchmarks.md#trellis-3inst-vs-bf16-vs-nvfp4-measured)).

**Variants.** 3INST, the default since 0.8.8, decodes each 16-bit trellis state
*arithmetically* (a hash + two fp16 halves — "3 instructions", no lookup table), which is
what the fused fast path is built around. `GLQ_TRELLIS_VARIANT=hyb` selects the older
variant, which uses a 512-entry lookup table and exists for back-compat with earlier hyb
checkpoints. Quality measured equal-or-slightly-better for 3INST in our paired tests.

**What the v0.7.1 kernels do** (the 129 → 179 tok/s single-stream jump): the input
Hadamard transform and fp16 cast run *inside* every decode block instead of as separate
1-block launches; the five lowest FHT butterfly stages run as warp shuffles; and the
per-shard output transforms of fused QKV / gate-up layers batch into single launches.
All bit-exact — wikitext-2 PPL is unchanged to the fourth decimal across the entire
optimization series. Runtime opt-outs, should you ever need the unfused paths:
`GLQ_TRELLIS_FUSE_INPUT=0`, `GLQ_TRELLIS_BATCH_OUT_RHT=0`.

**Rates 5–8 bpw (stacked RVQ, v0.8.0).** A trellis code's window collapses as K grows —
at 16 bits of state a native K=6 keeps far less history than K=4 — so above 4 bpw GLQ
stacks **two** codes instead of widening one: a K=4 primary plus a K=(bpw−4) residual
fitted per layer. Measured on SmolLM3-3B, that is worth it: 6 bpw reaches wikitext-2 PPL
**9.1310** against bf16's 9.1220, closing 92% of the 4 bpw → bf16 gap, at exactly 6.00
bits/weight on disk. The cost is decode: two stages means ~2× the state decodes, which is
irreducible — measured 1.9× on sm_120 and 2.3–2.7× on sm_89 at B=1. These serve on vLLM
(`--quantization glq`, 3INST only; HYB has no two-stage kernel), and a checkpoint whose
stored stages disagree with its declared bpw is rejected at load rather than served a
stage short.

**Storage layout.** Trellis checkpoints store indices in the decoder-native "kernel"
layout (`trellis_layout: "kernel"` in the config) — loading them requires
**glq ≥ 0.7.0**, or **≥ 0.8.0** for the 5–8 bpw two-stage layout; older versions abort
with a layout error rather than decode garbage. Mixed precision and fractional rates are
rejected at quantize time. Quantization cost is the Viterbi encode: ~35 min for a 3B on
one GPU (CUDA-graph-cached).

## E8P codebook (`--codebook e8p`) — derivative of QuIP#

`--codebook e8p` is **derivative work that ports the E8P codebook and its
tensor-core decode kernels from
[QuIP#](https://github.com/Cornell-RelaxML/quip-sharp)** (Tseng et al., 2024).
It swaps the default E8-shell codebook for QuIP#'s 2-bit **E8P** (padded-D̂8)
grid decoded on tensor cores (`mma.sync` GEMV), plus residual vector
quantization for the higher rates. The port is self-contained (no `quiptools`
dependency); full credit and the citation are in
[Acknowledgments](../README.md#acknowledgments).

| bpw | RVQ recipe (stages)         | added per stage |
|-----|-----------------------------|-----------------|
| 2   | `[E8P]`                     | 16-bit E8P (primary) |
| 3   | `[E8P, E81B]`               | + 8-bit E81B residual |
| 4   | `[E8P, E8P]`                | + 16-bit E8P residual |
| 5   | `[E8P, E8P, E81B]`          | + 8-bit E81B |
| 6   | `[E8P, E8P, E8P]`           | + 16-bit E8P |
| 7   | `[E8P, E8P, E8P, E81B]`     | + 8-bit E81B |
| 8   | `[E8P, E8P, E8P, E8P]`      | + 16-bit E8P |

Each E8P stage is a 16-bit tensor-core decode (`mma.sync` GEMV, +2 bpw); odd
bit-widths end in a single 8-bit **E81B** residual (WMMA lookup-matmul, +1 bpw).

```bash
glq-quantize --model HuggingFaceTB/SmolLM2-360M --output ./out \
    --codebook e8p --bpw 4 --nsamples 128
```

The entire linear — input RHT → E8P tensor-core decode (all RVQ stages) →
×Wscale → output RHT — runs as a **single fused CUDA op**
(`glq_fused_linear_e8p_cuda`), so vLLM captures B=1 decode in a **FULL CUDA
graph** exactly like the default path (HF inference is supported too). On
SmolLM3-3B 4 bpw (RTX PRO 6000 Blackwell, vLLM 0.23) that fused op runs B=1
decode at **~85 tok/s**; collapsing the per-linear dispatch into one opaque op
is what makes cudagraph a win here — the equivalent unfused multi-op path is
~7× slower under capture. **The full 2–8 bpw range serves on both HF and vLLM
as of v0.6.7** (the 5–8 bpw N-stage decode landed there); the fused op is
bit-exact against the unfused reference across all of 2–8 bpw (decode reproduces
the quantize-side weight to ~66–68 dB SQNR per bit-width).

## transformers compatibility

The installer pins the transformers version it was released with (5.25.1 for glq 0.8.42).
If you install `glq[hf]` yourself, use transformers 5.x: 4.57.x has a weight-loading bug that
produces garbage output for small (≤ 1B) GLQ models.

## Inference kernels

`glq/inference_kernel.py` + `glq/csrc/glq_cuda.cu` provide CUDA C and
Triton kernels that compute `Y = X @ dequant(W)^T` without
materializing the weight matrix. Each kernel iterates over `N/8`
codebook blocks per output row, gathers 8-D vectors from the L2-cached
codebook, and accumulates the matmul directly against indices.

| Path | When | Notes |
|------|------|-------|
| **CUDA C Tensor Core** | B ≥ 2 (prefill) | inline PTX `mma.sync` against codebook-loaded registers; 3-5× faster than Triton |
| **CUDA C split-K matvec** | B = 1 (decode) | 4 rows/warp + `__shfl_xor_sync` reduction; 2.7× faster than Triton |
| **CUDA C shared-mem FHT** | RHT step | double-buffered butterfly; low 5 stages as warp shuffles (v0.7.1) |
| **Trellis 3INST fused linear** | trellis checkpoints, B = 1 | lookup-free decode with the input RHT + cast computed in-block — one kernel per linear (v0.7.1) |
| **Shard-batched output RHT** | trellis, fused QKV / gate-up | per-shard output transforms in one `grid.y` launch (v0.7.1) |
| **Triton fallback** | no `ninja`, or `n_pad > 32 768` | always available |

The table covers the E8 kernels and the v0.7.1 trellis decode. Since then the trellis path
has gained a batched kernel (through B=64, with a parallel-column reduce), the fused grouped
MoE decode (glq ≥ 0.8.1) and CPU kernels (`glq/csrc/cpu`). The trellis decode is
walked through in [trellis-3inst.md](trellis-3inst.md).

**Bit-exact determinism.** Every kernel reduces partial sums in a fixed
order (scratch-buffer split-K or in-block reduction) instead of
`atomicAdd` across k-splits, so running the
same prompt at B=1 decode or B=8 prefill produces identical logits
across runs — required for reproducible lm-eval scoring and
on-policy RL rollouts.

Direct kernel access:

```python
from glq.inference_kernel import glq_dequant_matmul
y = glq_dequant_matmul(x, Qidxs, codebook, Wscale,
                       Qidxs2=Qidxs2, codebook2=codebook2,
                       inv_resid_scale=inv_rs)  # 3/4 bpw two-stage
```

## Architecture

The main modules, not every file:

```
glq/
  quantize_model.py    # glq-quantize: the model pipeline and CLI
  trellis.py           # trellis (QTIP TCQ) codebook, the default
  codebook.py, codebook_e8p.py   # E8 shell and E8P lattice codebooks
  rht.py, hadamard.py  # Randomized Hadamard Transform, fast Walsh-Hadamard transform
  ldlq.py              # block-LDL quantization with error feedback
  resume.py            # per-layer resume checkpoints (local or S3)
  quantized_linear.py  # drop-in nn.Linear replacement
  inference_kernel.py  # CUDA / Triton dispatch; inference_kernel_cpu.py for CPU
  csrc/                # CUDA kernels (glq_cuda.cu, glq_trellis.cu, glq_e8p.cu) and cpu/
  hf_integration.py    # HuggingFace Transformers integration
  chat.py, code.py     # glq-chat and glq-code
  supervisor.py        # owns the vLLM server's lifetime and sizes it for the card
  fit.py               # the fit check run before any download
  tooling.py           # per-family serving settings (parsers, dtype, drafters)
  switchyard*.py       # glq-code --switchyard: router, rater, review proxy
  installer/           # glq-setup, the second stage of install.sh
  bench/               # glq-bench
glq_vllm/              # vLLM plugin: linear, MoE and embedding methods, expert arena
```
