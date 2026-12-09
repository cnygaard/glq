# glq-code and glq-chat

Part of the GLQ documentation; start at the [README](../README.md).

## Passing flags to pi, the model picker and the fit check

`glq-code` takes its own flags first and hands **everything after a `--` separator** to pi
verbatim, so pi's session flags work unchanged:

```bash
glq-code                               # a fresh session
glq-code -- --continue                 # = pi --continue   (resume the last session)
glq-code -- --resume                   # = pi --resume     (pick a session)
glq-code --max-model-len 65536 -- -c   # glq-code's flags, then pi's
```

The separator is required: without it argparse claims the flag for `glq-code` and the run
stops rather than reaching pi. `pi --help` lists the rest.

With no `--model` and no installer pick, `glq-code` offers the published collection sized
against your hardware, best fit preselected, and filtered to the families it can actually
serve. With no terminal — CI, a pipe, `curl | bash` — it takes the recommendation without
prompting instead.

A checkpoint too large for the machine is **refused before the download** rather than failing
with an out-of-memory several minutes into the weight load. The check prices weights, runtime
overhead, the KV floor and the expert arena against the card, **and the pinned expert budget
against host RAM** — which is the limit that binds first on a small-RAM box, and the one no
amount of extra offload can relieve, because pinned pages cannot be swapped out. It never
refuses on a number it could not read (offline, no `nvidia-smi`, `--gpu-memory-utilization`),
and `--force` overrides it. `glq-chat` carries the same check.

## How glq-chat and glq-code size the server

`~/.glq/venv/bin/glq-chat` is the one command afterwards: it starts vLLM, waits for
it, serves the Gradio UI on <http://localhost:7860>, and stops the server again when
you press Ctrl-C — vLLM has no idle unload, so a server left running keeps its share
of the card. It sizes the VRAM reservation from the checkpoint — weights, runtime
overhead and a cache big enough for the context it is about to serve — and picks that
context from what the card could afford, in tiers from 8192 up to 262144, clamped to
the model's own maximum. The window and the pool are one decision: a window is only
offered if the pool is then sized to hold it, priced at the concurrency the server
will admit — eight concurrent requests for a chat server, one for `glq-code`, since a
coding agent is a single stream and the same card affords a much longer window for it.

What that gives depends on the checkpoint and the command, so one worked example
(gemma-4 26B-A4B at 4 bpw, 14.4 GiB resident): a 24 GB card serves 8192 for chat and
65536 for `glq-code`; a 96 GB card reaches the model's full 262144 for both.
`--gpu-memory-utilization` / `--max-model-len` / `--cpu-offload-gb` pin the pool, the
window and the host-offload budget respectively; `--no-serve` attaches to a server you
started yourself.

For a checkpoint that declares offloadable MoE experts in its `config.json` — the published
Nemotron 3.5 and Kolibri 1 builds do, the gemma-4 26B-A4B ones do not — the
budget is sized for the window as well as for the card: a window you pin with
`--max-model-len` drives how much goes to host RAM, and `glq-code` will additionally
spend a bounded amount of extra offload to reach a longer tier, since one stream on a
small card is where context is worth the most. `glq-chat` does not make that trade, and
neither does anything that already fits. An offloaded expert that the
[expert arena](moe-offload.md#routing-aware-expert-cache-glq--0827) does not hold is re-read
over PCIe on each token that routes to it, so `--cpu-offload-gb 0` is how you buy the speed back.

The first start takes minutes — weights download, model load, CUDA-graph capture —
so it reports progress in vLLM's own words while it waits and writes the full server
log to `~/.glq/vllm.log`. `--verbose` streams that log instead of summarising it.

## The pi adapter for Arete-27B

**The pi adapter for Arete-27B (opt-in).** `glq-code --pi-adapter` serves
[harness-hub/Qwen3.8-27B-pi-adapted](https://huggingface.co/harness-hub/Qwen3.8-27B-pi-adapted),
a rank-32 LoRA trained to drive pi, on top of an Arete-27B or Qwen3.8-27B GLQ checkpoint. The
GLQ weights are not changed: vLLM applies the adapter at runtime. glq-code downloads one pinned
revision of it and serves it with the sampling it was trained with, 0.8 / top-p 1.0. The adapter
is served under the checkpoint's own id, so pi asks for and shows that id as usual; its
`models.json` entry is named "Arete-27B-GLQ-trellis-3inst-4bpw (pi adapter)". On that server the
base model answers to `<id>-base`. pi offers its reasoning levels. The adapter was trained and evaluated with thinking
off (`/thinking off` in pi); pi starts at its own level (medium unless you saved another), and
thinking on with the adapter has not been measured.

```bash
glq-code --pi-adapter --model xv0y5ncu/Arete-27B-GLQ-trellis-3inst-4bpw
```

The adapter was trained on Qwen3.8-27B in bf16, and its card's Terminal-Bench results were
measured there, not on Arete and not on a 4-bit build. Whether it helps Arete has not been
measured, which is why it is off by default.

It combines with DSpark speculation through a named drafter. `--mtp` is refused with it: Arete
has no MTP head, and the pairing has not been run on Qwen3.8-27B.

```bash
glq-code --pi-adapter --model xv0y5ncu/Arete-27B-GLQ-trellis-3inst-4bpw \
    --draft-model RedHatAI/Qwen3.8-27B-speculator.dspark --dspark 3
```

The drafter does not apply the adapter, so it drafts for the base model. The adapter-served
model checks every drafted token, so the mismatch shows up as lower acceptance, not as different
output.

Measured with vLLM 0.33.0 on one RTX PRO 6000 (96 GB), Arete-27B 4 bpw, B=1, 2026-11-22.
Every row has a matching run without the adapter:

| | without | with the adapter |
|---|--:|--:|
| decode, `vllm bench serve`, 10 requests, 1,024-token prompts | 38.8 tok/s | 33.2 tok/s (−14%) |
| TTFT, same requests | 0.41 s | 0.41 s |
| decode, glq-code's server, 256 tokens, 3 repeats | 38.6 tok/s | 32.8 tok/s |
| glq-code start to ready, first launch | 298 s | 326 s |
| KV cache at the 262,144-token window | 23.31 GiB | 22.97 GiB |

On that card glq-code planned and served the full 262,144-token window. pi read `hello.py`
through a tool call and answered 63, and the adapter's turns carried no reasoning.

On a 24 GB card, emulated by capping the memory budget on the same GPU, glq-code refuses this
build with the adapter: it is short by 0.30 GiB because its runtime estimate for Arete is
conservative. With `--force`, vLLM held 25,988 tokens of KV for the planned 16,384-token
window, and the same `hello.py` check passed.

With the DSpark drafter on the same card, glq-code planned and served the full 262,144-token
window. vLLM held 25.49 GiB of KV, enough for 1.19 such requests, and the `hello.py` check
passed. The decode figures below come from one prompt at temperature 0: 256 tokens, three
repeats. They give a feel for the speed-up, not a speed benchmark. Acceptance is vLLM's count
over the whole run, pi's turns included. The no-adapter rows run with thinking on, so their
text differs too.

| decode, B=1 | no draft | DSpark, depth 3 | DSpark, auto (planner chose depth 4) |
|---|--:|--:|--:|
| with the adapter | 32.8 tok/s | 55.1–59.9 tok/s, 36.0% accepted | 59.8–60.9 tok/s, 29.0% accepted |
| without it | 38.6 tok/s | 64.6 tok/s, 43.5% accepted | — |
