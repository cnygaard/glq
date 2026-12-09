# Serving models bigger than the card

Part of the GLQ documentation; start at the [README](../README.md).

## Serving from host memory — weight offload (vLLM ≥ 0.30.0)

vLLM can keep part of the weights in pinned host RAM and let the GPU read them over PCIe,
which trades decode speed for VRAM. GLQ works with this unchanged, and benefits from it
*more* than denser 4-bit formats do: every cost in this regime is proportional to the bytes
moved, and GLQ moves fewer.

**This is most useful for MoE models**, where only the routed experts are read per token.
Offloading just the experts is what makes the trade cheap.

```bash
vllm serve xv0y5ncu/gemma-4-26B-A4B-it-GLQ-trellis-3inst-4bpw \
    --quantization glq \
    --offload-backend uva \
    --cpu-offload-gb 12 \
    --cpu-offload-params experts \
    --max-model-len 64000 \
    --limit-mm-per-prompt '{"image": 0, "video": 0, "audio": 0}'
```

`--cpu-offload-gb` is the host-memory budget in GiB; `--cpu-offload-params` restricts offload
to parameters whose name contains that segment. Pass **one value** — `experts,mlp` is read as
a single literal string, not a list. The `--limit-mm-per-prompt` line is needed only because
this checkpoint carries a vision tower; without it a text-only serve fails at startup.

`--max-model-len` is the longest sequence the engine will accept — prompt plus generated
tokens — and it sizes the KV reservation per sequence. This checkpoint declares 262,144, so
raise it as far as your KV pool allows; offload makes a long context **more** affordable, not
less, because the VRAM the weights give up goes to the KV pool (see the KV column growing in
the table below). The measurements below were taken at `--max-model-len 4096`, which is a
benchmark setting and not a serving recommendation.

Measured on one **L4 (24 GB, sm_89, PCIe 4 ×16)**, vLLM 0.30.0, torch 2.13.0, glq 0.8.23,
`gemma-4-26B-A4B-it-GLQ-trellis-3inst-4bpw`, B=1, 64 decode steps, one run per row:

| configuration | weights on GPU | KV cache | TTFT | decode |
|---|--:|--:|--:|--:|
| resident (no offload) | 13.32 GiB | 22,706 tok | 53 ms | **35.70 tok/s** |
| `--cpu-offload-gb 4` | 9.28 GiB | 41,861 tok | 208 ms | 17.65 tok/s |
| `--cpu-offload-gb 8` | 5.25 GiB | 60,738 tok | 351 ms | 11.47 tok/s |
| `--cpu-offload-gb 12` | 2.27 GiB | 74,838 tok | 471 ms | 9.11 tok/s |
| **`12` + `--cpu-offload-params experts`** | **2.57 GiB** | 73,641 tok | 417 ms | **11.74 tok/s** |

Restricting the offload to experts is the difference between 9.11 and 11.74 tok/s at the same
footprint. Note the KV cache *grows* as weights leave the card — offload buys context as well
as headroom.

**VRAM capacity buys context, not speed.** The same expert-offload configuration, with vLLM
capped to a fraction of the card:

| VRAM available | weights | KV cache | decode |
|---|--:|--:|--:|
| 22.5 GiB | 2.57 GiB | 73,641 tok | 11.739 tok/s |
| 8.1 GiB | 2.57 GiB | 20,824 tok | 11.751 tok/s |
| **6.1 GiB** | 2.57 GiB | 11,406 tok | **11.750 tok/s** |

Flat to within 0.1% across a 3.7× range: once offloaded, decode is bounded by the PCIe link
rather than by the GPU. **A 26B-parameter MoE serves in ~6 GiB of VRAM at 11.75 tok/s with
11,406 tokens of context.**

Limits and caveats, all measured or explicitly untested:

- **Use `--offload-backend uva`.** The `prefetch` backend bulk-copies whole layer groups, so it
  transfers unrouted experts and loses the sparsity: at a *smaller* offload volume it ran
  2.4× slower. It also currently fails with GLQ (`CPU storage for …trellis_packed is not
  pinned!`).
- **These numbers are MoE.** Dense models have no routing sparsity — every weight is read every
  token — so expect the unfiltered column's behaviour, not the expert column's. Untested here.
- **The L4 is a favourable card for this**: ~300 GB/s VRAM against ~25 GB/s PCIe 4 is a ~12:1
  deficit, where a 3090 is ~37:1. Cards on **×8 or ×4 links** will be proportionally slower —
  lane width is untested.
- The 6.1 GiB row is a *simulated* cap on a ×16 card. It shows capacity is not the binding
  constraint; it is not a measurement of a real 6 GB GPU.
- **Quality under offload is unmeasured.** Output was checked for coherence, not accuracy.
- n=1 per row, B=1 only.

## Routing-aware expert cache (glq ≥ 0.8.27)

Weight offload makes a model fit, and then every routed expert is re-read over PCIe. `glq-chat`
and `glq-code` now keep the hottest experts in a per-layer VRAM arena with LRU residency, so a
repeat routing is a local read instead of a bus transfer. **On by default whenever experts are
offloaded**, and off otherwise — with the model resident there is no PCIe traffic to remove.

| card | arena | decode | vs no arena |
|---|--:|--:|--:|
| L4, 22.49 GiB, sm_89 | 8 GiB | **17.211** tok/s | **2.674×** (6.436) |
| RTX PRO 4500 Blackwell, 32 GiB, sm_120 | 8.95 GiB | **28.795** tok/s | **2.20×** (13.067) |

Both B=1, `Qwen3.8-Flash-Next` 3 bpw, one checkpoint per row, same checkpoint in both arms
(that checkpoint is no longer published; the next table is on a published one).
**Output is byte-identical** with the cache on or off (md5 matched across the baseline, an
iso-VRAM control and two arena sizes). On the L4 an iso-VRAM control at a matched 14.79 GiB
footprint reached 7.052 tok/s, so **2.441× of the gain is routing-awareness** rather than
simply more resident weight.

### A 120B MoE on a 24 GB-class budget

[`NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GLQ-trellis-3inst-3bpw`](https://huggingface.co/xv0y5ncu/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GLQ-trellis-3inst-3bpw)
with every routed expert in host RAM, on an RTX PRO 4500 (PCIe 5) capped with
`--gpu-mem 0.70` to a 24 GB-class budget. vLLM 0.32.0, bf16, text only, B=1, 256 tokens,
3 repeats ([`benchmarks/supervl3_offload_24gb/`](../benchmarks/supervl3_offload_24gb/README.md)):

| arm | window | arena | weights in VRAM | decode tok/s |
|---|--:|--:|--:|--:|
| expert offload only | 8,192 | off | 4.72 GiB | 9.66 |
| same VRAM as resident experts (iso-VRAM control) | 8,192 | off | 12.13 GiB | 10.35 |
| plus the expert arena | 8,192 | 7.95 GiB | 12.72 GiB | **20.83 (2.16×)** |
| arena, the model's full window | 1,048,576 | 3.94 GiB | 8.80 GiB | **20.68** |

Prefill is the cost of this setup, not decode: on a `vllm serve` of the full-window arm, a
256,011-token prompt took 1,297 s to its first token and then decoded at 19.32 tok/s. Speed reflects this
card and its PCIe 5 link, and quality under offload was not evaluated.

Two things to know:

- **It needs CUDA graphs.** The same configuration measured 2.674× graphed and only 1.247×
  eager, so `--enforce-eager` gives most of it back.
- **VRAM is spent on it**, taken from what is left after the context window is paid for. The
  hit-rate curve is flat near the top — 71 slots/layer measured 16.816 tok/s against 94 at
  17.211 — so a smaller arena costs little.

Driving vLLM yourself, set the budget in GiB and the step width:

```bash
GLQ_MOE_EXPERT_CACHE=8 GLQ_MOE_ARENA_MAX_TOKENS=1 vllm serve … \
    --cpu-offload-gb 42 --cpu-offload-params experts --offload-backend uva
```

`GLQ_MOE_EXPERT_CACHE=0` disables it. `GLQ_MOE_ARENA_MAX_TOKENS` is the widest decode step the
arena serves — one token per concurrent stream, times `1 + num_speculative_tokens` if you
enable MTP or DSpark; steps wider than the cap take the ordinary path.

## PLE table in host memory (Qwen4Exp, vLLM ≥ 0.30.0)

Qwen3.8-Flash-Next's n-gram PLE table is the bulk of the checkpoint. vLLM ≥ 0.30.0
can hold it in pinned host memory and read rows over UVA. **The control moved in vLLM
0.31.0:** it is now `--engram-config '{"cpu_offload": true}'`, which defaults to `true`;
`VLLM_PLE_CPU_OFFLOAD` was the switch on 0.30.x and 0.31.0 no longer reads it at all
(it logs `Unknown vLLM environment variable detected`). GLQ ≥ 0.8.23 supports that for a
**trellis-coded** table: the packed rows stay on the host and the gather, decode and
inverse RHT run on the GPU, so nothing but the row bytes crosses PCIe — 80 B per row
at 4 bpw against 320 B for a dense bf16 row.

Measured on one RTX PRO 6000 Blackwell (sm_120), vLLM 0.30.0, torch 2.13.0,
`Qwen3.8-Flash-Next-GLQ-trellis-3inst-3bpw-ple4`, `--gpu-mem 0.95`, one run per arm.
**That checkpoint has since been withdrawn**, so the numbers below stand as a record of the
code path rather than something you can reproduce from a published build; the support itself
is unchanged and applies to any trellis-coded PLE table you quantize yourself:

| | offload ON | offload OFF |
|---|---|---|
| Weights on GPU | **50.38 GiB** | 74.14 GiB |
| GPU KV cache | **151,552 tokens** (74.0× conc.) | 30,347 tokens (14.8×) |
| Decode B=1 | 31.595 tok/s | 31.602 tok/s |
| Decode B=8 | 232.4 tok/s aggregate | 230.5 tok/s aggregate |

The table itself is `[320001536, 40]` int16 = **23.842 GiB**, and that is what moves:
−23.76 GiB resident, **5.0× the KV cache**, decode unchanged within noise on this run.
FlashInfer's autotuner saved 0 configs in *both* arms, so the comparison is not
confounded by kernel selection.

Requirements and limits:

- Needs **~24 GiB of free host RAM** to pin. Pinned pages cannot be swapped, so a
  machine without the headroom will fail to allocate rather than degrade gracefully.
- **Trellis PLE only.** A shell-coded table is refused with a message naming the
  setting; its rows are padded to a power of two and have no offload path yet.
- **Single shard (ETP=1).** vLLM's dense pinned lookup masks out-of-range vocab rows
  inside its own kernel; GLQ's row decode does not, so a sharded table is refused
  rather than silently decoding foreign rows.
- At `--gpu-mem 0.95` the larger KV pool can leave too little free VRAM for
  FlashInfer's autotune workspace, which logs one `OOM on device 0` **warning** during
  startup and continues. It cost nothing measurable here; lower `--gpu-mem` if you
  want the headroom back — with weights at 50 GiB there is plenty of KV either way.

To keep the table resident, pass `--engram-config '{"cpu_offload": false}'` (on vLLM 0.30.x,
which predates that flag, set `VLLM_PLE_CPU_OFFLOAD=0`).
