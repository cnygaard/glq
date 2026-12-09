# GLQ — fit larger LLMs on smaller GPUs

**Lattice and trellis-coded post-training quantization** for LLM weights: **2–8 bits/weight**,
served on **vLLM · HuggingFace Transformers**, with **deterministic**
fused CUDA kernels. Validated
from 24 GB 3090-class GPUs (A10G, sm_86) to a 96 GB RTX PRO 6000 Blackwell
(sm_120).

The recommended codebook is **trellis-coded quantization** (QTIP-derived TCQ, `--codebook
trellis`, since v0.7): it reaches an effective quantization dimension of 256 with a
lookup-free decode, which is why it wins where the bits are scarcest — 2 bpw on SmolLM3-3B
gives PPL **11.94** against **13.79** for the lattice path (bf16 9.12). It takes uniform
integer bit-rates, 2–8.

The **E8 lattice** codebooks — each group of 8 weights as a 16-bit index into a
65,536-entry codebook — remain, and not only for the checkpoints published before v0.7:
they are what fractional and per-layer mixed bit-rates run on, which trellis refuses.

Both share the rest of the pipeline. A Randomized Hadamard Transform makes the weights
incoherent
so Euclidean nearest-neighbour rounding is near-optimal under the Hessian-weighted
proxy loss, and a fused CUDA kernel matmuls **directly against the compressed
indices** — on the GPU serving path the dense weight is never materialized, so
GPU memory drops with the compression ratio (CPU inference and a few
architecture fallbacks dequantize instead).

**What you get**
- **NEW in v0.7 — trellis (TCQ) codebook**: single-stream decode at **bf16 speed**
  (176 vs 180 tok/s, SmolLM3-3B 4 bpw vs bf16, RTX PRO 6000 / vLLM) in a **third of the
  memory**, and good quality at 2–3 bpw. See
  [Trellis codebook](docs/internals.md#trellis-codebook---codebook-trellis--qtip-derived-tcq).
- **2–8 bpw**, **no group-size constraint**, optional **per-layer mixed precision**.
- **Serve anywhere** — a vLLM plugin (weight + MoE + embedding) and an
  HF Transformers integration — `pip install 'glq[vllm]'` or `'glq[hf]'`, load, run.
- **Small footprint** — smallest of the ~4-bit quantizers we measured (vs AWQ /
  NVFP4 on a 26B); a 31B fits ≈16.5 GiB at 5 bpw where bf16 needs ≈58 GiB, with
  quality within noise of bf16 on our paired reasoning evals.
- **Deterministic kernels** — bit-identical logits across runs (reproducible
  lm-eval scoring / on-policy RL rollouts).

**Pick your path** → [run a model](#run-a-pre-quantized-model) ·
[fit a bigger model on your card](#available-pre-quantized-checkpoints) ·
[quantize your own](#quantize-your-own-model) ·
[how GLQ compares](#how-glq-compares) · serve with
[vLLM](#docker-image-nvidia-gpu) ·
[how it works](#how-it-works)

## System requirements

**Linux x86_64.** An NVIDIA GPU is the fast path; since 0.8.16 a CPU-only machine is
also supported — the installer detects the hardware and sets up the matching vLLM
backend automatically.

- **GPU (recommended)**: NVIDIA Ampere-class or newer (`sm_86+`). Developed for 24–32 GB
  cards (3090 / 4080 / 4090 / L4 / L40S); validated live on an Ada L4 (`sm_89`) and an
  RTX PRO 6000 Blackwell (`sm_120`). A recent NVIDIA driver is required; a CUDA
  *toolkit* is not — `pip install glq` ships prebuilt kernels (CPython 3.12–3.14,
  x86_64), and `nvcc` is only needed for the from-source fallback (and for FlashInfer's
  sampler JIT on Blackwell — without it `glq-chat` falls back to vLLM's built-in sampler).
- **CPU-only**: supported; see [docs/install.md](docs/install.md#cpu-only-machines).

- **Distros**: GLQ has only been tested end-to-end on **Ubuntu**. The installer's
  pre-flight is additionally exercised (Docker + GPU) on Ubuntu 24.04/26.04, Debian 13,
  Fedora 43/44, AlmaLinux 9, Arch and openSUSE Tumbleweed
  (`tests/test_installer_distros.py`), so other distros are expected to install and run.
- **Windows**: no native support (no Windows wheels, and vLLM is Linux-only). WSL2 with
  the NVIDIA CUDA driver should work in principle — untested.
- **macOS**: not supported. There is no CUDA on Apple hardware, and Docker Desktop on
  macOS cannot pass through an NVIDIA GPU, so a container does not help.
- **Python**: 3.12–3.14 (the installer creates its own venv).

## Quickstart

### Installer command (venv, glq, vLLM, chat UI, optional pi agent)

```bash
curl -fsSL https://raw.githubusercontent.com/cnygaard/glq/main/install.sh | bash
```

Or preselect components — `bash -s --` is how arguments reach a piped script. With
the quantize deps, for making your own checkpoints:

```bash
curl -fsSL https://raw.githubusercontent.com/cnygaard/glq/main/install.sh | bash -s -- --components core,vllm,chat,quantize
```

Or with the pi coding agent (installs node via nvm; afterwards `glq-code` serves a
tool-calling vLLM and runs pi against it):

```bash
curl -fsSL https://raw.githubusercontent.com/cnygaard/glq/main/install.sh | bash -s -- --components core,vllm,chat,picode
```

More on glq-code: [docs/glq-code.md](docs/glq-code.md).

The pi adapter for Arete-27B: [docs/glq-code.md](docs/glq-code.md#the-pi-adapter-for-arete-27b).

Switchyard: [docs/switchyard.md](docs/switchyard.md).

CPU-only serving on a machine that has a GPU you don't want used (no flag needed on a
machine without one — the installer detects it):

```bash
curl -fsSL https://raw.githubusercontent.com/cnygaard/glq/main/install.sh | bash -s -- --cpu
```

Installer details: [docs/install.md](docs/install.md). The **components**:

| Component | What it installs | Default |
|---|---|:-:|
| `core` | the venv + glq itself | always |
| `vllm` | vLLM — the OpenAI-compatible server behind the chat UI and picode | ✓ |
| `chat` | the Gradio chat UI | ✓ |
| `picode` | the pi coding agent (installs node via nvm) — run with `glq-code`, which starts a tool-calling vLLM for it and frees the GPU when pi exits | opt-in |
| `quantize` | the deps for quantizing your own models (`glq[quantize]`) | opt-in |
| `bench` | the deps for `glq-bench` (`glq[bench]`) — `datasets` for the quality tasks, `pandas` for the decode sweep | opt-in |
| `switchyard` | NVIDIA's Switchyard router for `glq-code --switchyard`, built from source with cargo (installs Rust through rustup when none is new enough) — needs `picode` | opt-in |

Installer flags: [docs/install.md](docs/install.md).

How glq-chat sizes the server: [docs/glq-code.md](docs/glq-code.md#how-glq-chat-and-glq-code-size-the-server).

It also publishes a public `https://….gradio.live` link by default, so the chat can be
opened from a phone or another machine with no port forwarding. That link is
**unauthenticated for as long as the chat runs — anyone holding it can use your GPU**;
`--no-share` keeps everything on localhost.

The rest of this section document the manual path.

### Run a pre-quantized model

```bash
pip install 'glq[hf]'   # glq + transformers + accelerate; requires PyTorch ≥ 2.0
```

```python
import glq.hf_integration  # registers GLQ with transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained(
    "xv0y5ncu/SmolLM2-360M-Instruct-GLQ-block-diagonal-4bpw",
    device_map="auto",
)
tok = AutoTokenizer.from_pretrained("xv0y5ncu/SmolLM2-360M-Instruct-GLQ-block-diagonal-4bpw")
print(tok.decode(model.generate(
    **tok("The capital of France is", return_tensors="pt").to(model.device),
    max_new_tokens=20,
)[0], skip_special_tokens=True))
```

`import glq.hf_integration` registers `quant_method="glq"` with HF
Transformers; `from_pretrained` then swaps `nn.Linear` for `E8RHTLinear`
and uses the fused CUDA C kernel on inference. CPU falls back to a
naive dequantize-then-matmul.

Or serve the fastest GLQ checkpoint on vLLM (the trellis-3INST decode —
single-stream speed at bf16 parity, 1.9 GiB of weights):

```bash
pip install 'glq[vllm]'   # glq ≥ 0.7.0 (trellis kernel storage layout)
vllm serve xv0y5ncu/SmolLM3-3B-trellis-3inst-4bpw-kernel --quantization glq
```

> **Blackwell (sm_120 — RTX 5090, RTX PRO 6000):** vLLM's FlashInfer sampler ships no
> prebuilt kernel for this architecture and compiles one at startup. Without the NVIDIA
> CUDA Toolkit that build fails and takes the engine down *before the first token* — GLQ's
> own kernels are fine and load normally. Either install the toolkit, or run with
> `VLLM_USE_FLASHINFER_SAMPLER=0`. `glq-chat` detects this and falls back on its own;
> `vllm serve` and the `LLM(...)` API do not.

### Available pre-quantized checkpoints

The table mirrors the live [**start-here** collection](https://huggingface.co/collections/xv0y5ncu/start-here-recommended-glq-checkpoints)
— the same curated list `glq-setup --list` and the installer picker read — in its order,
plus one downloads-earned extra at the end. Everything is on the
[**`xv0y5ncu`** HF org](https://huggingface.co/xv0y5ncu).

| Repo | Base model | bpw | License | Footprint¹ | Best for |
|---|---|---|--:|--:|---|
| [`SmolLM3-3B-trellis-3inst-4bpw-kernel`](https://huggingface.co/xv0y5ncu/SmolLM3-3B-trellis-3inst-4bpw-kernel) | SmolLM3-3B | 4.0 trellis | Apache 2.0 | 1.9 GiB | **flagship / fastest GLQ decode** — single-stream at bf16 parity |
| [`gemma-4-26B-A4B-it-GLQ-trellis-3inst-4bpw`](https://huggingface.co/xv0y5ncu/gemma-4-26B-A4B-it-GLQ-trellis-3inst-4bpw) | Gemma-4-26B-A4B (MoE) | 4.0 trellis | Apache 2.0 | 14.4 GiB | best quality-per-GB (MoE) |
| [`gemma-4-26B-A4B-it-GLQ-trellis-3inst-3bpw`](https://huggingface.co/xv0y5ncu/gemma-4-26B-A4B-it-GLQ-trellis-3inst-3bpw) | Gemma-4-26B-A4B (MoE) | 3.0 trellis | Apache 2.0 | 11.9 GiB | the 26B for 12–16 GB cards — AIME-2026 avg@8 82.1% vs 86.25% at 4 bpw |
| [`Gemma-4-31B-it-GLQ-5.0bpw-mix3-8`](https://huggingface.co/xv0y5ncu/Gemma-4-31B-it-GLQ-5.0bpw-mix3-8) | Gemma-4-31B | 5.0 mix | Apache 2.0 | 16.5 GiB | a 31B on **one** 24–32 GB card (vs 57.9 GiB bf16) |
| [`Gemma-4-12B-it-GLQ-5.0bpw`](https://huggingface.co/xv0y5ncu/Gemma-4-12B-it-GLQ-5.0bpw) | Gemma-4-12B | 5.0 mix | Apache 2.0 | 6.9 GiB | 12B, mixed 3–8 bpw allocation |
| [`gemma-4-E4B-it-GLQ-trellis-3inst-4bpw`](https://huggingface.co/xv0y5ncu/gemma-4-E4B-it-GLQ-trellis-3inst-4bpw) | Gemma-4-E4B (8B, multimodal) | 4.0 trellis | Apache 2.0 | 6.58 GiB | a capable model on an 8–12 GB card |
| [`SmolLM3-3B-GLQ-block-diagonal-3.5bpw`](https://huggingface.co/xv0y5ncu/SmolLM3-3B-GLQ-block-diagonal-3.5bpw) | SmolLM3-3B | 3.5 mix | Apache 2.0 | 1.8 GiB | fractional-bpw example; small + fast |
| [`SmolLM2-360M-Instruct-GLQ-trellis-3inst-6bpw`](https://huggingface.co/xv0y5ncu/SmolLM2-360M-Instruct-GLQ-trellis-3inst-6bpw) | SmolLM2-360M | 6.0 trellis | Apache 2.0 | 0.31 GiB | near-lossless tiny — wikitext-2 PPL within +0.2% of bf16 |
| [`SmolLM2-135M-Instruct-GLQ-block-diagonal-4bpw`](https://huggingface.co/xv0y5ncu/SmolLM2-135M-Instruct-GLQ-block-diagonal-4bpw) | SmolLM2-135M | 4.0 | Apache 2.0 | 0.1 GiB | smallest checkpoint; CI smoke tests |
| [`Devstral-Small-2-24B-Instruct-GLQ-4bpw`](https://huggingface.co/xv0y5ncu/Devstral-Small-2-24B-Instruct-GLQ-4bpw) | Devstral-Small 24B | 4.0² | Apache 2.0 | ~20.5 GiB | coding / agentic (top-15 by downloads; not in start-here) |

**39 public checkpoints total** — the [HF org](https://huggingface.co/xv0y5ncu) also has
trellis builds of the whole Gemma-4 family (E2B/E4B/12B/26B/31B at 4 bpw), SmolLM3-3B and
SmolLM2-360M trellis ladders at 3–6 bpw, the Gemma-4 12B/31B/E4B family across
**3–8 bpw** (incl. `e8p` variants), and
[Nemotron 3.5](https://huggingface.co/collections/xv0y5ncu/nemotron-35-glq-quantized-6ae27914915e479765fc3107)
Lightning-30B-A3B at 3 and 4 bpw (needs glq ≥ 0.8.32) and Super-VL-120B-A12B at 3 and 4 bpw
(needs glq ≥ 0.8.33 and transformers ≥ 5.18; measured on 5.19.0). Per-model **quality** (MMLU-Pro / AIME, paired vs bf16) and **throughput** are in
each model card and in [How GLQ compares](#how-glq-compares) and
[Quality & footprint](docs/benchmarks.md#quality--footprint) below.

<sub>¹ **Footprint** = resident weight memory after load (vLLM's `Model loading took … GiB`)
— the figure that decides whether a model fits a 24/32 GB card. For current (block-diagonal)
checkpoints it tracks the bpw budget — that is what lets a 31B fit one GPU.</sub>

<sub>² Quantized before block-diagonal FHT became the quantizer default: power-of-2 FHT padding
is stored as real bits, so the checkpoint holds more bits per weight than its nominal rate and
the footprint is correspondingly larger than 4 bpw implies. The `-block-diagonal-` repos above
are true-to-label re-quants.</sub>

### Serving models bigger than the card

See [docs/moe-offload.md](docs/moe-offload.md).

### Speculative decoding

See [docs/speculative-decoding.md](docs/speculative-decoding.md).

### Quantize your own model

```bash
pip install 'glq[quantize]'    # adds transformers, datasets, etc.

glq-quantize \
    --model HuggingFaceTB/SmolLM2-360M \
    --output ./smollm2-glq-4bpw \
    --bpw 4 \
    --nsamples 128 \
    --device cuda
```

This produces a **trellis** checkpoint: `--codebook` defaults to `trellis` (3INST
variant), the recommended format since v0.7. Other bit-widths: `--bpw 2` through
`--bpw 8`, **uniform integers only** — trellis has no mixed-precision encoding. For
fractional rates like `2.5`, and for per-layer mixed precision, add `--codebook e8_shell`
(or `e8p`); the refusal names them if you forget. `glq-quantize --help` lists every flag.

**`--streaming`** loads one layer at a time from safetensors. It is **required** for the
gemma-4 and Qwen3.5/Qwen3.8 families (their per-layer embeddings / multimodal wrappers
only load correctly this way), and useful for anything bigger than system RAM. Do *not*
pass it for Llama/SmolLM-style models — the streaming loader does not support their
profile — they load whole anyway.

A realistic large-model run (this is how the published Qwen3.8-27B checkpoints were made):

```bash
GLQ_TRELLIS_VARIANT=3inst glq-quantize \
    --model Qwen/Qwen3.8-27B \
    --output ./qwen38-27b-trellis-3inst-4bpw \
    --codebook trellis --bpw 4 --nsamples 128 --streaming
```

For **mixed-precision** allocation, run a two-pass flow: a profile
pass writes a per-layer `bpw_allocation.json`, then a quantize pass
applies it. See [`examples/quantize_mixed_precision.md`](examples/quantize_mixed_precision.md).

**Trellis (TCQ) quantization** — the fastest-decoding GLQ format and the
recommended pick from 2 bpw up:

```bash
GLQ_TRELLIS_VARIANT=3inst glq-quantize \
    --model HuggingFaceTB/SmolLM3-3B \
    --output ./smollm3-trellis-3inst-4bpw \
    --codebook trellis --bpw 4 --nsamples 128
```

Always set `GLQ_TRELLIS_VARIANT=3inst` for new quantizations: the
lookup-free 3INST decode is what the fused fast path is built for, and
its quality measured equal-or-slightly-better than the legacy `hyb`
lookup-table variant in our paired tests. (`hyb` remains the env default
only for back-compat with existing hyb checkpoints.)

Trellis constraints, per-layer embeddings and lookup-table heads: [docs/internals.md](docs/internals.md).

**Mixture-of-Experts** (Gemma-4 26B-A4B and similar) needs **glq ≥ 0.8.1**,
which added the fused grouped trellis MoE decode. It serves under a full
CUDA graph — on an RTX PRO 6000 Blackwell the 26B-A4B at 4 bpw decodes
**91.6 tok/s at B=1** and 1341 tok/s at B=32, against 8.5 / 248 for the
per-expert fallback loop that preceded it. The fallback is still there for
prefill and for layer shapes the fused path declines, so a checkpoint that
cannot take the fast path still serves, just eagerly.

For how it actually works — the RHT bracket, the LDLQ + Viterbi encode, the
packed-tile storage layout and the fused decode — see
[docs/trellis-3inst.md](docs/trellis-3inst.md).
See [Trellis codebook](docs/internals.md#trellis-codebook---codebook-trellis--qtip-derived-tcq)
for details.

## Docker image (NVIDIA GPU)

See [docs/docker.md](docs/docker.md).

## How GLQ compares

GLQ sits next to the other post-training quantizers — AWQ, GPTQ, NVIDIA's NVFP4
(TensorRT Model Optimizer), and Unsloth's dynamic mixed-precision. They optimize for
different things; here is the honest layout.

| | **GLQ** | AWQ | GPTQ | NVFP4 (ModelOpt) | Unsloth dynamic |
|---|---|---|---|---|---|
| Bits / weight | **2–8** + mixed | 4 (grouped) | 3–4 (grouped) | ~4 (W4A4) | mixed 2–8 (selective) |
| Group-size constraint | **none** | g64/g128 | g64/g128 | — | — |
| Core method | E8 lattice + RHT + LDLQ | activation-aware scale | block error-feedback | FP4 + per-tensor scale | per-layer bit allocation |
| Footprint at ~4-bit | **smallest** (no per-group scales/zeros) | + group scales/zeros | + group scales/zeros | + FP8 scales | varies |
| Speed on Blackwell | W4A16; **single-stream at bf16 parity** (trellis 3INST, 3B measured) | W4A16 (Marlin) | W4A16 (Marlin) | **fastest at batch** (native FP4) | n/a (GGUF) |
| Serving stack | **vLLM · HF** | vLLM · HF · TRT | vLLM · HF · TRT | vLLM · TRT-LLM | **llama.cpp / Ollama** (GGUF) |
| Bit-exact deterministic kernels | **yes** | — | — | — | — |
| Fine-tuning (QLoRA) | — | — | — | — | **yes** |

<sub>A "—" means the feature is absent or not advertised by that method — we have not
tested the other methods for those properties.</sub>

**Where each wins** — pick by your constraint, not by a single "best":

- **GLQ** — the smallest footprint of the ~4-bit methods we measured, the widest bit-range (2–8) with
  per-layer mixed precision, deterministic kernels, and built-in KV compression. The pick
  when you are **memory-bound** — fit a bigger model or longer context on a 24–32 GB card —
  and serve on vLLM / HF.
- **NVFP4 (ModelOpt)** — **fastest on Blackwell** (native FP4 tensor cores). The pick when
  you have a Blackwell GPU with memory to spare and want raw decode speed; it trades a larger
  footprint than GLQ for that speed.
- **AWQ / GPTQ** — mature, ubiquitous 4-bit weight-only with fast Marlin kernels. The safe
  default on any GPU when a ~4-bit footprint is enough and you don't need <4 bpw.
- **Unsloth dynamic** — selective mixed-precision for the **GGUF / llama.cpp** stack, plus a
  strong QLoRA fine-tuning story. A different target (CPU/edge/Ollama, or training) than GLQ's
  GPU serving — GLQ also does per-layer mixed precision, but for the vLLM/HF stack.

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

Measured comparisons: [docs/benchmarks.md](docs/benchmarks.md).

## How it works

Every codebook shares the same bracket: rotate (RHT), quantize with error
feedback (LDLQ), then serve from the compressed form with fused kernels.
What differs is the codebook in the middle — **trellis is the default**
since v0.8.8; the E8 lattice family covers fractional and mixed precision.

1. **Randomized Hadamard Transform.** Random sign flips followed by a
   Fast Walsh–Hadamard Transform rotate both weights and Hessian.
   After RHT the Hessian is approximately diagonal, so plain Euclidean
   nearest-neighbour against the codebook is near-optimal under the
   Hessian-weighted proxy loss. Large layers use a block-diagonal
   transform; the inverse runs inside the inference kernels.

2. **LDLQ error feedback.** Block-LDL decomposition of the Hessian
   drives a sequential sweep — GPTQ-style, but over multi-weight blocks
   instead of scalar columns. Each block's quantization error
   propagates forward to correct downstream blocks.

3. **Codebooks.**
   - **Trellis (default; QTIP-style TCQ).** No stored codebook at all: a
     16-bit state slides along the weight stream emitting two weights per
     step, and each weight costs its K bits (2–4 native). The shipped
     `3inst` variant decodes a state arithmetically — an integer
     multiply-add, a mask/xor, and one fp16 add — so decode needs no
     table lookup and no shared memory. Encoding is a Viterbi
     (add-compare-select) sweep over the trellis, fused in Triton.
     5–8 bpw stack two trellis stages as residual VQ (each stage K ≤ 4,
     residual scale fitted per layer).
   - **E8 lattice (`e8_shell`, `e8p`).** 65,536 vectors from the first
     seven shells of the E8 lattice; each 8-weight group is one 16-bit
     index (2 bpw primary), refined by 8-bit or 16-bit residual stages.
     This is the path for fractional (e.g. 3.5 bpw) and per-layer mixed
     precision; `e8p` adds a block-diagonal tensor-core decode.

4. **Fused inference kernels.** Custom CUDA and Triton kernels keep the
   weights compressed end-to-end — the dense matrix is never
   materialized, so VRAM scales with the compression ratio. Trellis
   decode runs entirely in registers and feeds tensor-core `mma`
   directly (B=1 GEMV, a batched kernel through B=64 with a
   parallel-column reduce, dense fallback for long prefills); E8 decode
   gathers from the L2-cached 1 MiB codebook. Decode is bit-exact
   against the Python reference and deterministic run-to-run — no
   atomics, fixed reduction order — which is what lets the test suite
   gate kernels with `torch.equal` rather than tolerances.

## Advanced

Codebooks, kernels and tuning: [docs/internals.md](docs/internals.md).

## Acknowledgments

This project builds on **[QuIP#](https://github.com/Cornell-RelaxML/quip-sharp)**
(Tseng et al., 2024). The default E8-shell pipeline is *inspired by* its
Hadamard-incoherence + lattice-codebook formulation, and the optional
`--codebook e8p` path is **derivative work that ports QuIP#'s E8P (padded-D̂8)
codebook and its tensor-core decode / residual kernels** — the `grid_packed_abs`
codebook plus the `decode_matvec_e8p`, `decompress_packed_e8p`, and E81B
lookup-matmul kernels in [`glq/csrc/glq_e8p.cu`](glq/csrc/glq_e8p.cu). All credit
for the E8P codebook and those kernels belongs to the QuIP# authors; this
repository is an independent port, not an official QuIP# release. See the
[QuIP# repository](https://github.com/Cornell-RelaxML/quip-sharp) for the paper
and citation.

The `--codebook trellis` path is likewise **derivative of
[QTIP](https://github.com/Cornell-RelaxML/qtip)** (Tseng et al., 2024): the tail-biting
trellis formulation, the hybrid lookup codebook, the "3INST" lookup-free decode idea, and
the bit-unpack structure of the kernels in
[`glq/csrc/glq_trellis.cu`](glq/csrc/glq_trellis.cu) all originate there — GLQ grafts
them onto its own RHT + LDLQ pipeline and fused-linear kernel architecture. All credit
for TCQ and the 3INST decode belongs to the QTIP authors; see the
[QTIP repository](https://github.com/Cornell-RelaxML/qtip) for the paper and citation.

Other foundations:

- E8 lattice: Korkin & Zolotarev (1872); Gosset (1900); Conway & Sloane, *Sphere Packings, Lattices and Groups*; [Viazovska (2016)](https://arxiv.org/abs/1603.04246) — sphere-packing optimality in 8 dimensions.
- Block-feedback quantization: [GPTQ](https://arxiv.org/abs/2210.17323) (Frantar et al., 2022).
- INT8 KV cache: [KIVI](https://arxiv.org/abs/2402.02750) (Liu et al., 2024).

## License

GNU General Public License v3.0 (GPL-3.0). See [LICENSE](LICENSE).
