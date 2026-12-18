# GLQ — fit larger LLMs on smaller GPUs

**Post-training quantization for LLM weights at 2–8 bits/weight**, trellis-coded and
E8-lattice codebooks, plus the serving tools around it: a vLLM plugin; `glq-code` and
`glq-chat`, which size a vLLM server to your card and run a coding agent or a chat UI on it;
and MoE expert offload with a routing-aware expert cache in VRAM. Linux and NVIDIA GPUs,
built for 24–32 GB cards, with a CPU fallback.

```bash
curl -fsSL https://raw.githubusercontent.com/cnygaard/glq/main/install.sh | bash
```

## Highlights

- **A 27B in 16.58 GiB that scores like bf16 on AIME.**
  [Arete-27B 4 bpw](https://huggingface.co/xv0y5ncu/Arete-27B-GLQ-trellis-3inst-4bpw) scored
  AIME-2026 avg@8 93.75% against bf16's 93.33% (50.13 GiB), a tie: paired 95% CI −1.4 to
  +2.3 points (RTX PRO 6000, vLLM 0.32.0, 32k reasoning budget). → [Quality](#quality)
- **MoE models bigger than the card.** The experts live in host RAM, and GLQ keeps the ones
  the router keeps choosing in a VRAM cache. Nemotron 3.5 Super-VL-120B-A12B at 3 bpw, on a
  24 GB-class budget, decodes 20.83 tok/s with the cache against 9.66 tok/s with vLLM's
  expert offload alone, and fits its full 1,048,576-token window (RTX PRO 4500 capped with
  `--gpu-mem 0.70`, PCIe 5, vLLM 0.32.0, B=1; long prompts are slow to prefill).
  → [Models bigger than your card](#models-bigger-than-your-card)
- **`glq-code`: a coding agent in one command.** It starts a vLLM server planned for your
  card (weights, the context window's KV cache, expert offload), runs the pi coding agent
  against it, and frees the GPU when you quit. A model too big for the machine is refused
  before the download.
  → [Coding agent](#coding-agent-glq-code)
- **Switchyard: local first, a hosted model when needed.** `glq-code --switchyard` puts
  NVIDIA's [Switchyard](https://github.com/NVIDIA-NeMo/Switchyard) router between pi and two
  models. Your GLQ model answers first; an answer rated probably wrong, a stuck turn, or a
  message asking for the capable model goes to an [OpenRouter](https://openrouter.ai/models)
  model you choose.
  → [Switchyard](#switchyard-local-first-hosted-when-needed)
- **Speculative decoding.** `--dspark` (DSpark drafters for Nemotron 3.5 Super-VL and
  Kolibri 1) and `--mtp`. Super-VL with 4 draft tokens on a 24 GB-class budget: 1.56× decode
  per request on coding prompts. → [Speculative decoding](#speculative-decoding)
- **`glq-chat`**: the same server planning behind a Gradio chat UI.
- **CPU-only machines**: trellis checkpoints, dense or MoE, on vLLM's CPU backend with GLQ's
  own kernels, at single-digit tok/s, on distributions with glibc 2.39 or newer (Ubuntu
  24.04 or later). → [docs/install.md](docs/install.md#cpu-only-machines)
- **The quantizer**: 2–8 bpw with no group-size constraint, per-layer mixed precision on the
  E8 codebooks, per-layer resume (local or S3), and bit-exact deterministic kernels.
  → [Quantize your own model](#quantize-your-own-model)

Where a model already fits in VRAM, bf16 and NVFP4 still decode faster than GLQ on a large
Blackwell card (gemma-4 26B-A4B on an RTX PRO 6000, vLLM 0.35.0: 134.2 tok/s at B=1 against
139.9 and 167.3). GLQ's case is fitting the model, a longer context, or both.
→ [How GLQ compares](#how-glq-compares)

## Quickstart

The installer creates a venv at `~/.glq/venv`, sizes the published checkpoints against your
GPU, offers the ones that fit, and can start GLQ when it finishes. It runs as your user and
never calls `sudo`. Afterwards:

```bash
glq-chat     # vLLM + a Gradio chat UI on http://localhost:7860
glq-code     # vLLM + the pi coding agent (needs the picode component)
```

Choose components with `bash -s --`, which is how arguments reach a piped script:

```bash
curl -fsSL https://raw.githubusercontent.com/cnygaard/glq/main/install.sh | bash -s -- --components core,vllm,chat,picode
```

| Component | What it installs | Default |
|---|---|:-:|
| `core` | the venv + glq itself | always |
| `vllm` | vLLM — the OpenAI-compatible server behind the chat UI and picode | ✓ |
| `chat` | the Gradio chat UI | ✓ |
| `picode` | the pi coding agent (installs node via nvm) — run with `glq-code`, which starts a tool-calling vLLM for it and frees the GPU when pi exits | opt-in |
| `quantize` | the deps for quantizing your own models (`glq[quantize]`) | opt-in |
| `bench` | the deps for `glq-bench` (`glq[bench]`) — `datasets` for the quality tasks, `pandas` for the decode sweep | opt-in |
| `switchyard` | NVIDIA's Switchyard router for `glq-code --switchyard`, built from source with cargo (installs Rust through rustup when none is new enough) — needs `picode` | opt-in |

`--cpu` sets up the CPU backend on a machine whose GPU you don't want used; a machine without
one is detected. Every flag, and how the installer behaves in a script:
[docs/install.md](docs/install.md).

`glq-chat` publishes a public `https://….gradio.live` link by default, so the chat can be
opened from a phone or another machine with no port forwarding. That link is
**unauthenticated for as long as the chat runs — anyone holding it can use your GPU**;
`--no-share` keeps everything on localhost.

### Serve with vLLM yourself

```bash
pip install 'glq[vllm]'
vllm serve xv0y5ncu/gemma-4-E4B-it-GLQ-trellis-3inst-4bpw --quantization glq
```

> **Blackwell (sm_120 — RTX 5090, RTX PRO 6000):** vLLM's FlashInfer sampler ships no
> prebuilt kernel for this architecture and compiles one at startup. Without the NVIDIA
> CUDA Toolkit that build fails and stops the engine *before the first token* — GLQ's
> own kernels are fine and load normally. Either install the toolkit, or run with
> `VLLM_USE_FLASHINFER_SAMPLER=0`. `glq-chat` detects this and falls back on its own;
> `vllm serve` and the `LLM(...)` API do not.

### Transformers

```bash
pip install 'glq[hf]'   # glq + transformers + accelerate
```

```python
import glq.hf_integration  # registers GLQ with transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

mid = "xv0y5ncu/SmolLM2-360M-Instruct-GLQ-trellis-3inst-4bpw"
model = AutoModelForCausalLM.from_pretrained(mid, device_map="auto")
tok = AutoTokenizer.from_pretrained(mid)
print(tok.decode(model.generate(
    **tok("The capital of France is", return_tensors="pt").to(model.device),
    max_new_tokens=20,
)[0], skip_special_tokens=True))
```

`import glq.hf_integration` registers `quant_method="glq"` with transformers, and
`from_pretrained` swaps `nn.Linear` for GLQ's own layer. vLLM is the faster and better-tested
path; the gemma-4 MoE checkpoints serve on vLLM only. Use transformers 5.x
([why](docs/internals.md#transformers-compatibility)).

## Pick a checkpoint

The [**start-here** collection](https://huggingface.co/collections/xv0y5ncu/start-here-recommended-glq-checkpoints-6a69d719895179a9ede69119)
is the curated list the installer and `glq-code` offer, in this order:

| Repo | Base model | bpw | Weights loaded¹ | Note |
|---|---|--:|--:|---|
| [`Arete-27B-GLQ-trellis-3inst-4bpw`](https://huggingface.co/xv0y5ncu/Arete-27B-GLQ-trellis-3inst-4bpw) | Arete-27B (Qwen3.8-27B fine-tune) | 4 | 16.58 GiB | AIME-2026 avg@8 93.75% vs bf16 93.33% |
| [`gemma-4-26B-A4B-it-GLQ-trellis-3inst-4bpw`](https://huggingface.co/xv0y5ncu/gemma-4-26B-A4B-it-GLQ-trellis-3inst-4bpw) | Gemma-4-26B-A4B (MoE) | 4 | 14.4 GiB | AIME-2026 avg@8 86.25%, the same as NVFP4 at 18.2 GiB |
| [`gemma-4-26B-A4B-it-GLQ-trellis-3inst-3bpw`](https://huggingface.co/xv0y5ncu/gemma-4-26B-A4B-it-GLQ-trellis-3inst-3bpw) | Gemma-4-26B-A4B (MoE) | 3 | 10.41 GiB | the 26B for 12–16 GB cards; AIME-2026 avg@8 82.08% |
| [`Gemma-4-31B-it-GLQ-5.0bpw-mix3-8`](https://huggingface.co/xv0y5ncu/Gemma-4-31B-it-GLQ-5.0bpw-mix3-8) | Gemma-4-31B | 5.0 mix | 16.5 GiB | a 31B on one card (57.9 GiB in bf16) |
| [`Gemma-4-12B-it-GLQ-5.0bpw`](https://huggingface.co/xv0y5ncu/Gemma-4-12B-it-GLQ-5.0bpw) | Gemma-4-12B | 5.0 mix | 6.9 GiB | mixed 3–8 bpw allocation |
| [`gemma-4-E4B-it-GLQ-trellis-3inst-4bpw`](https://huggingface.co/xv0y5ncu/gemma-4-E4B-it-GLQ-trellis-3inst-4bpw) | Gemma-4-E4B (multimodal) | 4 | 6.58 GiB | for 8–12 GB cards |

All six are Apache 2.0, like their base models. The quality figures, with their setups, are on
each model card.

**37 public checkpoints** on the [xv0y5ncu](https://huggingface.co/xv0y5ncu) org, in family
collections: [Gemma-4](https://huggingface.co/collections/xv0y5ncu/gemma-4-glq-quantized-6a69d71c4710ceb216cde074)
(E2B to 31B),
[Nemotron 3.5](https://huggingface.co/collections/xv0y5ncu/nemotron-35-glq-quantized-6ae27914915e479765fc3107)
(Lightning-30B-A3B and Super-VL-120B-A12B, 3 and 4 bpw),
[Arete](https://huggingface.co/collections/xv0y5ncu/arete-glq-quantized-6aef0827e596cb299655f7a1)
(27B, 3–6 bpw),
[Kolibri 1](https://huggingface.co/collections/xv0y5ncu/kolibri-1-glq-quantized-6add191e52c4f6180e03c269),
[Clef](https://huggingface.co/collections/xv0y5ncu/clef-glq-quantized-6b1486703def749c9bd4a19f)
(the clef-flash decision model, Switchyard's rater),
[SmolLM2 / SmolLM3](https://huggingface.co/collections/xv0y5ncu/smollm2-smollm3-glq-quantized-6a69d71f167a61761062b025)
and the [bit-width sweeps](https://huggingface.co/collections/xv0y5ncu/bit-width-sweeps-quality-vs-footprint-6a69d72076f9b4288e84effe).
Measured speed and quality per GPU: [LEADERBOARD.md](LEADERBOARD.md).

<sub>¹ Resident weight memory after load (vLLM's `Model loading took … GiB`), the figure that
decides whether a model fits a card. The KV cache comes on top.</sub>

## Coding agent: glq-code

```bash
glq-code                                               # pick a model sized for this machine
glq-code --model xv0y5ncu/Arete-27B-GLQ-trellis-3inst-4bpw
glq-code --max-model-len 65536 -- --continue           # glq-code's flags, then pi's
```

`glq-code` picks the context window from what the card can afford, in tiers from 8,192 to
262,144 tokens, and sizes vLLM's KV cache to hold it at one stream. For gemma-4 26B-A4B at
4 bpw the planner chooses 65,536 tokens on a 24 GB card and the full 262,144 on a 96 GB card.
The fit check prices the weights, the KV floor, the expert cache and the pinned host RAM
before anything downloads; `--force` overrides it. Everything after `--` goes to pi
unchanged. The model picker, the planner and the opt-in pi adapter for Arete-27B:
[docs/glq-code.md](docs/glq-code.md).

### Switchyard: local first, hosted when needed

```bash
curl -fsSL https://raw.githubusercontent.com/cnygaard/glq/main/install.sh | bash -s -- --components core,vllm,chat,picode,switchyard
read -rs OPENROUTER_API_KEY && export OPENROUTER_API_KEY   # read, so it stays out of shell history
glq-code --switchyard --switchyard-model <openrouter-id>
```

The local model always tries first. Its tool steps and thinking stream to pi as usual; its
final answer is rated before pi sees it. An answer rated below the threshold, or a turn that
is stuck, goes to the OpenRouter model, which then keeps the turn until your next message.

- **Who rates:** on 24 GiB cards and smaller, the served model rates its own answers. On
  larger cards, a GLQ build of Cloudflare's
  [clef-flash](https://huggingface.co/Cloudflare/clef-flash) decision model rates them on a
  second vLLM server, and glq-code plans the worker around it.
- **Cost:** OpenRouter bills each request it answers, at that model's rates. A rating that
  fails keeps the local answer, so a broken rater never sends work to OpenRouter.
- **Your key** is read from the environment; glq-code writes it nowhere.

Review and judge modes, the rater, logs and measurements: [docs/switchyard.md](docs/switchyard.md).

## Models bigger than your card

vLLM can keep weights in pinned host RAM and read them over PCIe. For an MoE, offloading only
the experts keeps the cost low, because a token reads just the experts it is routed to:

```bash
vllm serve xv0y5ncu/gemma-4-26B-A4B-it-GLQ-trellis-3inst-4bpw --quantization glq \
    --offload-backend uva --cpu-offload-gb 12 --cpu-offload-params experts \
    --max-model-len 64000 --limit-mm-per-prompt '{"image": 0, "video": 0, "audio": 0}'
```

On an L4 (PCIe 4 x16, vLLM 0.30.0) that served the 26B MoE from 2.57 GiB of VRAM at
11.74 tok/s, against 35.70 tok/s fully resident (13.32 GiB).

GLQ then adds a **routing-aware expert cache**: a per-layer VRAM arena that keeps the experts
the router keeps choosing, so a repeat is a local read instead of a PCIe transfer. `glq-chat`
and `glq-code` turn it on whenever they offload experts. Super-VL-120B-A12B 3 bpw, every
routed expert in host RAM, RTX PRO 4500 (PCIe 5) capped with `--gpu-mem 0.70` to a 24 GB-class
budget, vLLM 0.32.0, B=1, 3 repeats
([`benchmarks/supervl3_offload_24gb/`](benchmarks/supervl3_offload_24gb/README.md)):

| arm | window | expert cache | weights in VRAM | decode tok/s |
|---|--:|--:|--:|--:|
| vLLM expert offload only | 8,192 | off | 4.72 GiB | 9.66 |
| the same VRAM as resident experts instead | 8,192 | off | 12.13 GiB | 10.35 |
| plus the GLQ expert cache | 8,192 | 7.95 GiB | 12.72 GiB | **20.83 (2.16×)** |
| expert cache, the model's full window | 1,048,576 | 3.94 GiB | 8.80 GiB | **20.68** |

The control row is what makes the point: the same VRAM spent on more resident experts buys
7%, spent on the cache it buys 2.16×. Prefill is the cost of this setup: a 256,011-token
prompt took 1,297 s to its first token. Quality under offload was not evaluated. Driving vLLM
yourself, the cache is an environment variable (`GLQ_MOE_EXPERT_CACHE=<GiB>`); the details,
the L4 measurements and the PLE-table offload: [docs/moe-offload.md](docs/moe-offload.md).

## Speculative decoding

`glq-chat` and `glq-code` take `--dspark` for a checkpoint with a known DSpark drafter, and
`--mtp N` for one that carries an MTP head. Both are off unless you ask.

| family | drafter | in VRAM | needs |
|---|---|--:|---|
| Nemotron 3.5 Super-VL | [`RedHatAI/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B.dspark`](https://huggingface.co/RedHatAI/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B.dspark) | 2.25 GiB | glq ≥ 0.8.34 |
| Kolibri 1 | [`intuit/Kolibri-1-dspark`](https://huggingface.co/intuit/Kolibri-1-dspark) | 0.77 GiB | glq ≥ 0.8.35, and the `aleph-alpha-inference` plugin |

```bash
glq-code --model xv0y5ncu/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GLQ-trellis-3inst-3bpw --dspark
```

`--dspark` lets the planner choose the number of draft tokens that still fits beside the
window and the expert cache; `--dspark N` asks for N. On Super-VL 3 bpw, on the RTX PRO 4500
capped at 21.96 GiB (vLLM 0.32.0, AIPerf SPEED-Bench coding prompts, 10 requests, one
stream): 31.50 tok/s per request with 4 draft tokens against 20.15 without, 1.56×. The
deeper step costs KV cache, and output is not byte-identical with speculation on. More,
including Kolibri 1: [docs/speculative-decoding.md](docs/speculative-decoding.md).

## Quantize your own model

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

A large-model run, the recipe the published Arete-27B builds used:

```bash
glq-quantize \
    --model NousResearch/Arete-27B \
    --output ./arete-27b-trellis-3inst-4bpw \
    --bpw 4 --nsamples 128 --seqlen 2048 --streaming \
    --resume --resume-bucket <your-private-s3-bucket>
```

`--resume` checkpoints every layer as it finishes, locally and, with `--resume-bucket`, to a
private S3 bucket, so a spot reclaim costs one layer rather than the run. `--expert-devices`
spreads an MoE's routed experts over several identical GPUs.

For **mixed-precision** allocation, run a two-pass flow: a profile
pass writes a per-layer `bpw_allocation.json`, then a quantize pass
applies it. See [`examples/quantize_mixed_precision.md`](examples/quantize_mixed_precision.md).

Trellis constraints, per-layer embeddings and lookup-table heads:
[docs/internals.md](docs/internals.md). How a trellis checkpoint is made and read — the RHT
bracket, the LDLQ + Viterbi encode, the packed-tile storage and the fused decode:
[docs/trellis-3inst.md](docs/trellis-3inst.md).

## How GLQ compares

GLQ sits next to the other post-training quantizers — AWQ, GPTQ, NVIDIA's NVFP4
(TensorRT Model Optimizer), and Unsloth's dynamic mixed-precision. They optimize for
different things; here is the honest layout.

| | **GLQ** | AWQ | GPTQ | NVFP4 (ModelOpt) | Unsloth dynamic |
|---|---|---|---|---|---|
| Bits / weight | **2–8** + mixed | 4 (grouped) | 3–4 (grouped) | ~4 (W4A4) | mixed 2–8 (selective) |
| Group-size constraint | **none** | g64/g128 | g64/g128 | — | — |
| Core method | trellis (TCQ) or E8 lattice + RHT + LDLQ | activation-aware scale | block error-feedback | FP4 + per-tensor scale | per-layer bit allocation |
| Footprint at ~4-bit | **smallest** we measured (no per-group scales/zeros) | + group scales/zeros | + group scales/zeros | + FP8 scales | varies |
| Decode on a large Blackwell card, model resident | slower than bf16 (W4A16) | W4A16 (Marlin) | W4A16 (Marlin) | **fastest** (native FP4) | n/a (GGUF) |
| Serving stack | **vLLM · HF** | vLLM · HF · TRT | vLLM · HF · TRT | vLLM · TRT-LLM | **llama.cpp / Ollama** (GGUF) |
| Bit-exact deterministic kernels | **yes** | — | — | — | — |
| Fine-tuning (QLoRA) | — | — | — | — | **yes** |

<sub>A "—" means the feature is absent or not advertised by that method — we have not
tested the other methods for those properties.</sub>

**Where each wins** — pick by your constraint, not by a single "best":

- **GLQ** — the smallest footprint of the ~4-bit methods we measured, the widest bit-range
  (2–8) with per-layer mixed precision, deterministic kernels, MoE expert offload with a
  routing-aware VRAM cache, and serving tools that size the server to the card. The pick
  when you are **memory-bound** — a bigger model or a longer context on a 24–32 GB card —
  and serve on vLLM.
- **NVFP4 (ModelOpt)** — **fastest on Blackwell** (native FP4 tensor cores). The pick when
  you have a Blackwell GPU with memory to spare and want raw decode speed; it trades a larger
  footprint than GLQ for that speed.
- **AWQ / GPTQ** — mature, ubiquitous 4-bit weight-only with fast Marlin kernels. The safe
  default on any GPU when a ~4-bit footprint is enough and you don't need <4 bpw.
- **Unsloth dynamic** — selective mixed-precision for the **GGUF / llama.cpp** stack, plus a
  strong QLoRA fine-tuning story. A different target (CPU/edge/Ollama, or training) than GLQ's
  GPU serving — GLQ also does per-layer mixed precision, but for the vLLM/HF stack.

**Speed, measured.** gemma-4 26B-A4B on one RTX PRO 6000, vLLM 0.35.0, glq 0.8.44, one
session (`benchmarks/run_model.py`, 256 decode tokens, median of 3): GLQ 4 bpw decodes
134.2 tok/s at B=1 in 13.32 GiB, against 139.9 for bf16 (47.47 GiB) and 167.3 for NVFP4
(17.05 GiB, with the fp8 KV cache its checkpoint sets). At B=32 the order is the same
(2,040 / 2,906 / 3,409 tok/s in total), and GLQ takes 517 ms to the first token against 58
and 61 ms. GLQ reads 3.6× fewer weight bytes than bf16 but spends compute decoding them, so
it gains most where memory, not compute, is the limit: on bandwidth-limited cards, and when
the model would not fit at all. Older results, including these three on vLLM 0.27.1 and a 3B
at bf16 parity, are in [docs/benchmarks.md](docs/benchmarks.md).

### Quality

AIME-2026, avg@8 over 30 problems, thinking on, a 32k reasoning budget, each model's own
sampling. Both on one RTX PRO 6000:

| model | GLQ | reference | weights, GLQ vs reference |
|---|--:|--:|--:|
| Arete-27B 4 bpw (vLLM 0.32.0) | 93.75% | bf16 93.33%, paired on the same machine | 16.58 vs 50.13 GiB |
| gemma-4 26B-A4B 4 bpw (vLLM 0.27.1) | 86.25% | NVFP4 86.25%, same session | 14.4 vs 18.2 GiB |
| gemma-4 26B-A4B 3 bpw (vLLM 0.27.1) | 82.08% | NVFP4 86.25%, same session | 10.41 vs 18.2 GiB |

The Arete pair is a tie (paired 95% CI −1.4 to +2.3 points). At n=30 the standard error is
about 5 points, so the 26B differences are within noise; the 3 bpw build does reason longer
and hits the budget more often (74 truncations against 29). Per-model tables, including the 5 and 6 bpw
Arete builds: the model cards and [LEADERBOARD.md](LEADERBOARD.md). Older comparisons (a
matched 4-bit GLQ / AWQ / NVFP4 run, SmolLM3 against GPTQ, paired gemma-4 runs):
[docs/benchmarks.md](docs/benchmarks.md).

## How it works

Every codebook shares the same bracket: rotate (RHT), quantize with error
feedback (LDLQ), then serve from the compressed form with fused kernels.
What differs is the codebook in the middle — **trellis is the default**
since v0.8.8; the E8 lattice family covers fractional and mixed precision.
At 2 bpw on SmolLM3-3B, trellis reaches wikitext-2 PPL 11.74 against 13.21 for the E8P
lattice codebook (bf16 9.12; [`benchmarks/_qtip_study.md`](benchmarks/_qtip_study.md)).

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

Codebook details, kernels, CUDA-graph tuning and the source layout:
[docs/internals.md](docs/internals.md).

## System requirements

- **Linux x86_64** and Python 3.12–3.14 (the installer creates its own venv).
- **NVIDIA GPU**: prebuilt kernels for sm_80, sm_86, sm_89, sm_90 and sm_120, so a recent
  driver is enough; a CUDA toolkit is needed only for the from-source fallback (and for
  FlashInfer's sampler on Blackwell, see above). Built for 24–32 GB cards, and measured on
  sm_86 (A10G), sm_89 (L4, L40S) and sm_120 (RTX PRO 4500, RTX PRO 6000).
- **CPU-only** machines are supported on distributions with glibc 2.39 or newer (Ubuntu
  24.04 or later): [docs/install.md](docs/install.md#cpu-only-machines).
- **Distros**: tested end to end on Ubuntu. The installer's pre-flight also runs in Docker
  with a GPU on Debian, Fedora, AlmaLinux, Amazon Linux, Arch, Azure Linux and openSUSE
  (`tests/test_installer_distros.py`).
- **Windows**: no native support (vLLM is Linux-only); WSL2 is untested. **macOS**: not
  supported (no CUDA).

A Docker image with glq, vLLM, glq-chat and pi: [docs/docker.md](docs/docker.md).

## Documentation

| page | covers |
|---|---|
| [docs/install.md](docs/install.md) | installer behaviour and flags, CPU-only machines |
| [docs/glq-code.md](docs/glq-code.md) | glq-code and glq-chat: the picker, the fit check, how the server is sized, the pi adapter |
| [docs/switchyard.md](docs/switchyard.md) | Switchyard: review and judge modes, the rater, logs, measurements |
| [docs/moe-offload.md](docs/moe-offload.md) | weight offload, the expert cache, the PLE table in host memory |
| [docs/speculative-decoding.md](docs/speculative-decoding.md) | DSpark and MTP |
| [docs/trellis-3inst.md](docs/trellis-3inst.md) | how a trellis checkpoint is made and read |
| [docs/internals.md](docs/internals.md) | codebooks, bit widths, kernels, CUDA graphs, source layout |
| [docs/benchmarks.md](docs/benchmarks.md) | dated benchmark records |
| [docs/docker.md](docs/docker.md) | the Docker image |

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
