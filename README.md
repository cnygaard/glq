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
  [Trellis codebook](#trellis-codebook---codebook-trellis--qtip-derived-tcq).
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
- **CPU-only**: no GPU → the installer sets up vLLM's CPU backend and GLQ's own fused
  CPU kernels (AVX2 floor, AVX-512 tiers used when present); `--cpu` forces this on a
  GPU machine. Trellis checkpoints only — dense **or MoE** since 0.8.17 (e8p/shell need
  CUDA) — and expect single-digit tok/s. Measured serving under vLLM on an 8-vCPU
  Sapphire Rapids (AVX-512-FP16), one request at a time, 64 decoded tokens, vLLM's
  default core binding: `gemma-4-26B-A4B` trellis-4bpw at **3.0 tok/s**, 0.4 s to first
  token, 18.6 GiB resident (13.9 GiB weights + a 4 GiB KV pool) — against **2.7 tok/s**
  for the dense `gemma-4-E4B` on the same box, because an MoE reads only its top-k
  experts per token. `glq-chat` also gives the kernels the core vLLM holds back
  (`VLLM_CPU_NUM_OF_RESERVED_CPU=0`), measured at **3.4 tok/s**. **Never set more threads
  than physical cores**: measured on a 48-core Sapphire Rapids, 96 threads is **1.99x
  slower** than 48 — slower even than an unoptimised 48-thread baseline. Trellis decode is
  compute-bound rather than bandwidth-bound (45.3% core-bound against 19.3% memory-bound,
  at 4.6% of DRAM peak; Qwen3.8-Flash-Next 3bpw under HF, batch 1), so threads beyond the
  physical cores add only barrier contention. Usable for short
  answers and background work, not fast chat. Model recommendations size against
  system RAM, and `glq-chat` sizes the KV pool from the checkpoint **and from the RAM
  that is actually free** — on CPU the weights, the pool, the runtime and the page cache
  all come out of the same RAM, so a browser already holding 10 GiB is 10 GiB this cannot
  have, and a machine with no swap (the cloud default) thrashes rather than failing
  cleanly when they do not fit. It prints the arithmetic before starting and says how
  much it is over by if it does not fit; `VLLM_CPU_KVCACHE_SPACE` overrides it.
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

**Handing hard tasks to a hosted model, with Switchyard (opt-in).** `glq-code --switchyard`
puts NVIDIA's [Switchyard](https://github.com/NVIDIA-NeMo/Switchyard) router (0.4.0,
Apache-2.0) between pi and two models: the GLQ model glq-code serves, and an
[OpenRouter](https://openrouter.ai/models) model you name. The local model always tries
first. Then its final answer is rated, and the turn calls for help when the answer is probably
wrong or when it is stuck.

Who rates (`--switchyard-rater`, default `auto`):

- **24 GiB cards and smaller:** the served model rates its own answers, so no second model
  takes VRAM.
- **Larger cards:** a GLQ build of Cloudflare's
  [clef-flash](https://huggingface.co/Cloudflare/clef-flash) decision model rates them, on a
  second vLLM server that starts before the worker.
  - glq-code plans the worker around the rater's reserved VRAM: the 4 bpw build reserves
    6.80 GiB, the 2 bpw build 4.67 GiB. That is the measured per-process peak plus 256 MiB
    (RTX PRO 6000, vLLM 0.33.0, 8,192-token window, eager).
  - It uses the larger build the worker still fits beside.
  - On a 32 GB card that costs the worker context: Arete-27B 4 bpw served 16,384 tokens beside
    the 4 bpw rater, against 65,536 alone (RTX PRO 4500, vLLM 0.33.0,
    `benchmarks/switchyard_glq_code/RATER.md`).
  - Where the worker fits beside neither build, the served model rates itself, as it does on
    smaller cards.
  - If the rater's server does not start (no access to the repo, no network), the served
    model rates itself, and the worker keeps the window it was planned beside the rater.
- `--switchyard-rater self` keeps the served model as the rater on any card, with the card
  planned for one server.
- `--switchyard-rater clef` refuses to start without the second server.

On 9 labelled agent answers, clef-flash GLQ 4 bpw was right 8 times and Arete-27B 4 bpw rating
itself 7 times (`benchmarks/switchyard_glq_code/`).

```bash
curl -fsSL https://raw.githubusercontent.com/cnygaard/glq/main/install.sh | bash -s -- --components core,vllm,chat,picode,switchyard
read -rs OPENROUTER_API_KEY && export OPENROUTER_API_KEY   # read, so it stays out of shell history
glq-code --switchyard --switchyard-model <openrouter-id>
```

How a turn is decided (review mode, the default):

- **Tool steps** stream from the local model to pi unchanged, from the first tool-call delta on.
- **The model's thinking** streams to pi as it is written.
- **A final answer** has its text held back, then rated by the rater through vLLM's
  `/v1/systemone`: the first-token probability of "yes" to "is the final answer correct, and
  does it do what the task asked?", with the tool results as evidence, at temperature 0, with
  reasoning off.
  - At or above the threshold (0.5 unless `--switchyard-threshold` says otherwise), the answer
    goes to pi.
  - Below it, the answer is dropped and the same request goes to the OpenRouter model. Its
    reply streams to pi after the local model's thinking, so pi shows both thoughts and only
    the OpenRouter model's answer.
- **A stuck turn** goes to the OpenRouter model before the local model spends another step on
  it. A turn counts as stuck when:
  - it calls one tool with the same arguments 3 times; or
  - the rater calls it stuck twice in a row (asked from step 8, every 4 steps).
- **Once a turn goes to OpenRouter it stays there** until your next message, which starts on the
  local model again.
- **A rating that fails** (an HTTP error, a timeout, a first token that is not a label) keeps the
  local answer, so a broken rater never bills OpenRouter. A turn whose local reply fails or is
  cut off at the length limit goes to OpenRouter.
- **Probe:** glq-code asks the rater one obvious question through `/v1/systemone` once vLLM is
  up. A rater that cannot answer it is refused. `--switchyard-rater self` is the way out when
  the rater is clef-flash, and `--switchyard-mode judge` otherwise.

`--switchyard-mode judge` keeps the earlier behaviour: Switchyard asks the local model, before
anyone answers, how likely it is to finish each new task (`p_solve`), and a task rated below the
threshold goes to OpenRouter, tool calls and all.

- **Installing it:** the `switchyard` component builds `switchyard-server` with cargo, since
  Switchyard publishes no binaries. It installs Rust through rustup when none is new enough
  (1.96.1), and the build takes several minutes.
- **Your key:** the router reads `OPENROUTER_API_KEY` from the environment glq-code starts it
  in. The generated routes file (`~/.glq/switchyard/routes.toml`) names the variable, never the
  key. glq-code writes the key nowhere.
- **What it costs:** OpenRouter bills each request it answers, at that model's rates. In review
  mode an escalated turn costs a local attempt (free) plus OpenRouter's answer. In judge mode:
  - the router also sends a task to OpenRouter when it cannot read the local model's verdict,
    or when the judge fails or times out (Switchyard's `fail_open` default);
  - so the judge runs with reasoning turned off wherever the family's chat template allows it:
    gemma-4, Qwen3.8 / Arete, Nemotron 3.5, SmolLM3 and Kolibri. GLM-5.3 and other families
    reason before their verdict, with up to 8,192 tokens of room for it.
- **Checks before vLLM loads:** before spending minutes on the weights, glq-code checks that:
  - the model id is in OpenRouter's catalog and takes tool calls;
  - the key is set;
  - `switchyard-server` 0.4.x is installed and its port (4000, `--switchyard-port`) is free;
  - Switchyard's own `--dry-run` accepts the routes file.
- **pi's side:** pi gets a provider `switchyard` beside the usual `glq` one. In review mode it
  points at glq-code's review proxy (127.0.0.1, a free port), which reaches Switchyard's `local`
  and `capable` routes. pi's window is the smaller of the two models', so pi compacts before
  either model would refuse a turn.
  - The proxy sends pi its response headers at once, and an SSE comment after every 15 s
    without output. pi's HTTP client gives up after 300 s without either, and one local turn on
    a hard task can take longer than that.
  - When you interrupt pi mid-turn, the proxy closes the local request, so vLLM stops
    generating, and nothing goes to OpenRouter.
- **Seeing what was routed:** when pi exits, glq-code prints:
  - how many calls each tier answered;
  - in review mode, how many answers were rated, kept and handed on, and how many turns were
    handed on as stuck;
  - in judge mode, how often the judge was asked.
- **Logs:** Switchyard logs every routed call to `~/.glq/switchyard/routing.jsonl`. The review
  logs each decision, as numbers only (P, label mass, ms, decision), to
  `~/.glq/switchyard/review.jsonl`.
- **Your own routes file:** `--switchyard-config PATH` serves a file you wrote. The models then
  come from that file alone.
  - Review mode needs routes with `id = "local"` and `id = "capable"`, and takes
    `--switchyard-threshold` beside the file.
  - Judge mode needs a route with `id = "switchyard"`, and its threshold is in the file.

glq-code accepts Switchyard's 0.4 releases only: before 1.0, a minor release may change the
routes schema.

The measurements below are judge mode, from before review mode existed.

**Wiring test** (one RTX PRO 4500 32 GB, vLLM 0.33.0, Nemotron 3.5 Lightning 4 bpw, 2026-12-01).
Both tiers pointed at the local vLLM, so no OpenRouter call was made.

- **Install:** the component built `switchyard-server` in 48 s, after installing Rust through
  rustup.
- **Judge:** it answered with reasoning off (0 reasoning tokens) and was asked once per task,
  not once per tool step.
- **Routing:**
  - a verdict the router could read kept the task local;
  - a verdict cut to one token sent the whole task to the capable tier.
- **Each arm:** pi answered from `hello.py`, and both processes left the GPU afterwards.

**Against OpenRouter** (same box and day, `deepseek/deepseek-v4.1-flash` as the capable tier):

- **The real setup:** glq-code checked the model against OpenRouter's catalog, found the key,
  and served the generated routes file.
- **Escalation:** forced through an unreadable verdict, OpenRouter answered a bug-fix task
  end to end. That was 4 calls, at a provider-reported $0.00075.
- **Self-judging:** Lightning rated every task it judged at 1.0. So, measured, it kept every
  task local by its own verdict, even at `--switchyard-threshold 1.0`. A local model that rates
  itself too highly hands nothing on. Pick the judge accordingly; larger local models were not
  measured as judges.

Details: `benchmarks/switchyard_glq_code/RESULT.md`.

CPU-only serving on a machine that has a GPU you don't want used (no flag needed on a
machine without one — the installer detects it):

```bash
curl -fsSL https://raw.githubusercontent.com/cnygaard/glq/main/install.sh | bash -s -- --cpu
```

Creates a venv at `~/.glq/venv`, then discovers the published checkpoints, sizes
them against your GPU and offers the ones that fit. When it finishes it offers to
start GLQ and open the chat; answer no and it just prints the steps. It refuses to
run as root and never calls `sudo`.

In a terminal the installer **prompts** for components and checkpoint (the prompts
read `/dev/tty`, so they appear even though the script itself arrives on stdin).
Scripted — `--yes`, `--dry-run`, or no terminal at all (CI, `ssh host 'cmd'`,
`docker build`) — it prompts for **nothing** and installs the defaults, so use
`--components` there to get anything non-default. The **components**:

| Component | What it installs | Default |
|---|---|:-:|
| `core` | the venv + glq itself | always |
| `vllm` | vLLM — the OpenAI-compatible server behind the chat UI and picode | ✓ |
| `chat` | the Gradio chat UI | ✓ |
| `picode` | the pi coding agent (installs node via nvm) — run with `glq-code`, which starts a tool-calling vLLM for it and frees the GPU when pi exits | opt-in |
| `quantize` | the deps for quantizing your own models (`glq[quantize]`) | opt-in |
| `bench` | the deps for `glq-bench` (`glq[bench]`) — `datasets` for the quality tasks, `pandas` for the decode sweep | opt-in |
| `switchyard` | NVIDIA's Switchyard router for `glq-code --switchyard`, built from source with cargo (installs Rust through rustup when none is new enough) — needs `picode` | opt-in |

Other flags: `--dry-run` prints every command without running it; `--list` shows the
checkpoints and exits; `--start` / `--no-start` decide the handoff without being
asked; `--no-modify-path` leaves your shell rc file alone (by default the venv's
`bin/` is appended to `PATH` in `~/.bashrc` / `~/.zshrc` so `vllm`, `glq-chat` and
`ninja` resolve by name in new shells).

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

For a checkpoint that declares offloadable MoE experts — none of the published ones today — the
budget is sized for the window as well as for the card: a window you pin with
`--max-model-len` drives how much goes to host RAM, and `glq-code` will additionally
spend a bounded amount of extra offload to reach a longer tier, since one stream on a
small card is where context is worth the most. `glq-chat` does not make that trade, and
neither does anything that already fits. Every offloaded expert is re-read over PCIe on
each token that routes to it, so `--cpu-offload-gb 0` is how you buy the speed back.

The first start takes minutes — weights download, model load, CUDA-graph capture —
so it reports progress in vLLM's own words while it waits and writes the full server
log to `~/.glq/vllm.log`. `--verbose` streams that log instead of summarising it.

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
[Quality & footprint](#quality--footprint) below.

<sub>¹ **Footprint** = resident weight memory after load (vLLM's `Model loading took … GiB`)
— the figure that decides whether a model fits a 24/32 GB card. For current (block-diagonal)
checkpoints it tracks the bpw budget — that is what lets a 31B fit one GPU.</sub>

<sub>² Quantized before block-diagonal FHT became the quantizer default: power-of-2 FHT padding
is stored as real bits, so the checkpoint holds more bits per weight than its nominal rate and
the footprint is correspondingly larger than 4 bpw implies. The `-block-diagonal-` repos above
are true-to-label re-quants.</sub>

### Serving from host memory — weight offload (vLLM ≥ 0.30.0)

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

### Routing-aware expert cache (new in 0.8.27)

Weight offload makes a model fit, and then every routed expert is re-read over PCIe. `glq-chat`
and `glq-code` now keep the hottest experts in a per-layer VRAM arena with LRU residency, so a
repeat routing is a local read instead of a bus transfer. **On by default whenever experts are
offloaded**, and off otherwise — with the model resident there is no PCIe traffic to remove.

| card | arena | decode | vs no arena |
|---|--:|--:|--:|
| L4, 22.49 GiB, sm_89 | 8 GiB | **17.211** tok/s | **2.674×** (6.436) |
| RTX PRO 4500 Blackwell, 32 GiB, sm_120 | 8.95 GiB | **28.795** tok/s | **2.20×** (13.067) |

Both B=1, `Qwen3.8-Flash-Next` 3 bpw, one checkpoint per row, same checkpoint in both arms.
**Output is byte-identical** with the cache on or off (md5 matched across the baseline, an
iso-VRAM control and two arena sizes). On the L4 an iso-VRAM control at a matched 14.79 GiB
footprint reached 7.052 tok/s, so **2.441× of the gain is routing-awareness** rather than
simply more resident weight.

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

### Speculative decoding with a DSpark drafter

`glq-chat` and `glq-code` take `--dspark` for a checkpoint with a known DSpark drafter. Two
families have one, and both drafters load without remote code. It is off unless you ask for
it.

| family | drafter | in VRAM | needs |
|---|---|--:|---|
| Nemotron 3.5 Super-VL | [`RedHatAI/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B.dspark`](https://huggingface.co/RedHatAI/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B.dspark) | 2.25 GiB | glq ≥ 0.8.34 |
| Kolibri 1 | [`intuit/Kolibri-1-dspark`](https://huggingface.co/intuit/Kolibri-1-dspark) | 0.77 GiB | glq ≥ 0.8.35, and the `aleph-alpha-inference` plugin, which brings the vLLM it supports (0.29.x) |

```bash
glq-code --model xv0y5ncu/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GLQ-trellis-3inst-3bpw --dspark
glq-code --model xv0y5ncu/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GLQ-trellis-3inst-3bpw \
    --dspark 3 --max-model-len 262144
glq-code --model xv0y5ncu/Kolibri-1-GLQ-trellis-3inst-3bpw --dspark
```

- **`--dspark`** lets the planner choose the number of draft tokens. It plans the window, the
  offload and the expert arena as it would without a drafter, then keeps the deepest step
  (4 down to 1 draft tokens) whose arena fits beside that window. The window keeps priority:
  if no step fits, the startup message says DSpark is off and the plan is the one you would
  get without the flag.
- **`--dspark N`** asks for N draft tokens. The arena is raised to hold the N+1-token verify
  step (for N=3 on Super-VL 3 bpw: 88 slots/layer, 6.79 GiB), and vLLM decides at startup
  whether the window still fits.
- **`--draft-model REPO`** picks another drafter. Neither flag combines with `--mtp`.

The drafter stays in VRAM. Output is not byte-identical with speculation on, even at
temperature 0. On Super-VL, measured by hand with the same vLLM flags on an RTX PRO 4500
capped at 21.96 GiB (PCIe 5 x16, vLLM 0.32.0, AIPerf SPEED-Bench coding prompts, 10 requests
of 4,096 output tokens, temperature 1.0, one stream, 16,384 window): **31.50 tok/s per request
with 4 draft tokens against 20.15 without a drafter (1.56×)**. The deeper step is paid for in
KV cache: the pool fell from 6.02 to 1.97 GiB.

On Kolibri 1, measured with `benchmarks/run_model.py` on an uncapped 32 GB RTX PRO 4500 (PCIe
5 x16, 30 GiB host RAM plus 32 GiB swap, vLLM 0.29.0 with aleph-alpha-inference 1.0.0), with
the plan `glq-code --dspark` makes for that box: fp16, the full 262,144 window, 18 GiB of
experts on host, a 4 GiB arena, one stream, 256 tokens at temperature 0, 3 repeats. Result:
**118.56 tok/s with 4 draft tokens against 53.31 without (2.22×)**, with 55.5% of draft tokens
accepted. The drafter added 0.80 GiB to the loaded weights (15.37 GiB), and the KV pool still
held 1.73 times the window. That is one prompt, so it is not a benchmark, and it is not
comparable with the Super-VL figure (different harness and sampling). Through `glq-chat` at
the card's temperature 1.0, three chat requests had 50.3% of their draft tokens accepted.

**A 262,144-token window with 3 draft tokens fits a 24 GB budget**, measured through the
launcher on the same GPU type capped at 22.11 GiB (0.92 of 24 GiB):

```bash
glq-code --model xv0y5ncu/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GLQ-trellis-3inst-3bpw \
    --dspark 3 --max-model-len 262144 --cpu-offload-gb 40 --gpu-memory-utilization 0.6931
```

vLLM loaded 14.15 GiB (drafter and a 6.79 GiB arena included) and kept 5.68 GiB of KV cache,
1.86 times what one 262,144-token request needs; the arena served 4-token steps on all 40 MoE
layers. That is one short coding-agent session (4 requests, 77% of draft tokens accepted), not a
speed measurement. It puts all 39.52 GiB of routed experts in pinned host RAM: that worked on a
60.3 GiB host in this run, but the planner's own limit is about half of host RAM, so on a
smaller host it plans fewer experts there and `--cpu-offload-gb`, as above, overrides it.
Time to first token was 33–38 s per turn for ~1.9k-token prompts, with or without the drafter.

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

Trellis constraints differ from the shell/e8p paths: **integer bpw only
(2–8)** — mixed precision and fractional rates are rejected rather
than silently rounded — and the fused kernel needs layer dims with
`out % 32 == 0`, `in % 64 == 0` (standard transformer shapes qualify).
Above 4 bpw the layer becomes a two-stage stacked RVQ (a K=4 code plus a
K=bpw−4 residual), which costs roughly 2× the decode of a single stage;
5–8 bpw checkpoints need **glq ≥ 0.8.0** and `GLQ_TRELLIS_VARIANT=3inst`.
Models with per-layer embeddings are handled automatically, with the codebook
chosen per architecture. Gemma-4 E2B/E4B route the PLE table to the shell
codebook (glq ≥ 0.7.2). Qwen3.8-Flash-Next (`qwen4_exp`) routes it to trellis
with a block-diagonal RHT (glq ≥ 0.8.20): its n-gram table is 95.4 GiB, most of
the checkpoint, and its rows are 160 wide — not a power of two — so the shell
path's full Hadamard would pad every one of them. `GLQ_PLE_CODEBOOK` and
`GLQ_PLE_BPW` override the codebook and the rate for a single run. On vLLM ≥ 0.30.0
that table can also be served from pinned host memory — see
[PLE table in host memory](#ple-table-in-host-memory-qwen4exp-vllm--0300).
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
See [Trellis codebook](#trellis-codebook---codebook-trellis--qtip-derived-tcq)
for details.

## Docker image (NVIDIA GPU)

A prebuilt image ships everything needed to run GLQ models — `glq`, PyTorch,
vLLM, transformers and lm-eval, plus `glq-chat` and the pi coding agent for
`glq-code`:

```
ghcr.io/cnygaard/glq-env:latest     # glq + vLLM + transformers + lm-eval + chat + pi
```

The image is built on plain `ubuntu:24.04` and gets its CUDA toolchain from PyPI
wheels (the same path `install.sh` takes on your own machine), so there is no system
CUDA version to match — `--gpus all` supplies the driver at run time. Versions
are not pinned here because the installer resolves them; the image records what
it actually got at `/home/glq/glq-image-versions`.

> **Tags before 0.8.28 are stale.** The image build failed from v0.8.6 through
> v0.8.27 — `docker build` has no GPU, so the installer correctly chose the CPU
> stack while the Dockerfile asserted the CUDA one. `:latest` therefore pointed
> at a v0.8.6-era build for seven releases. Pin `:0.8.28` or newer.

**Prerequisite — GPU access in Docker.** You need an NVIDIA GPU plus
the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
installed on the host; that's what makes the `--gpus all` flag pass
the GPU into the container. Verify it works:

```bash
docker run --rm --gpus all ghcr.io/cnygaard/glq-env:latest nvidia-smi
```

If that prints your GPU table, you're set. (No toolkit → `--gpus`
errors with "could not select device driver".)

**Produce output.** Give the model cache a **named volume** (the image's
`HF_HOME` is `/cache/hf`, so models persist across runs instead of
re-downloading), then generate:

```bash
docker run --rm --gpus all \
    -v glq-hf:/cache/hf \
    ghcr.io/cnygaard/glq-env:latest \
    python -c '
import glq.hf_integration, torch                      # registers GLQ with HF
from transformers import AutoModelForCausalLM, AutoTokenizer
mid = "xv0y5ncu/SmolLM3-3B-GLQ-3.5bpw"
tok = AutoTokenizer.from_pretrained(mid)
model = AutoModelForCausalLM.from_pretrained(
    mid, device_map="cuda", torch_dtype=torch.float16)
ids = tok("The capital of France is", return_tensors="pt").to("cuda")
print(tok.decode(model.generate(**ids, max_new_tokens=20)[0],
                 skip_special_tokens=True))
'
```

A **named volume** rather than a bind mount, deliberately. The image runs as
an unprivileged user (uid 10001, high enough not to collide with `ubuntu`'s
1000) and `/cache/hf` is owned by that user *inside the image*. Docker
initialises a named volume from the image's contents **and ownership**, so it
is writable; a bind mount instead replaces the directory with the host's,
carrying the host uid, and the container cannot write to it:

```
OSError: PermissionError at /cache/hf/hub/models--… when downloading …
         Check cache directory permissions.
```

Mounting the host cache somewhere else (`-v "$HOME/.cache/huggingface:/tmp/hf"`)
silences that, but only because `HF_HOME` still points at the image's own
`/cache/hf` — the download then happens inside the container and `--rm`
discards it, so nothing is shared or persisted.

**To share an existing host cache**, run as yourself so the uids match:

```bash
docker run --rm --gpus all \
    --user "$(id -u):$(id -g)" \
    -e HF_HOME=/cache/hf \
    -v "$HOME/.cache/huggingface:/cache/hf" \
    ghcr.io/cnygaard/glq-env:latest …
```

Expected output:

```
The capital of France is Paris. It is located in the north of the country.
```

The first run downloads the model into the mounted cache; later runs
reuse it. Swap `mid` for any GLQ checkpoint (see
[Available pre-quantized checkpoints](#available-pre-quantized-checkpoints)).

**Flag reference:**

| Flag | Why |
|---|---|
| `--gpus all` | binds **all** host GPUs into the container (needs the NVIDIA Container Toolkit). Use `--gpus '"device=0"'` to pick one. |
| `-v glq-hf:/cache/hf` | persists downloaded weights in a named volume (`HF_HOME=/cache/hf` inside) so they survive `--rm`. A **bind** mount here fails: the image runs as uid 10001 and a host directory arrives owned by the host uid — see above for sharing an existing host cache. |
| `--rm` | remove the container when it exits (drop it to keep the container around). |

**Serving (vLLM) & an interactive shell.** The image bundles vLLM, so
you can serve an OpenAI-compatible endpoint — publish the port and
mount the cache:

```bash
# Plain chat — the model ships its own chat template, so nothing extra needed:
docker run --rm --gpus all -p 8000:8000 \
    -v glq-hf:/cache/hf \
    ghcr.io/cnygaard/glq-env:latest \
    vllm serve xv0y5ncu/Gemma-4-E4B-it-GLQ-4bpw --max-model-len 64000
```

**Tool-calling + thinking.** Gemma-4's tool template is *not* in the model (its
bundled `chat_template.jinja` is plain chat) and *not* in the vLLM pip wheel, so
fetch it from vLLM's `examples/` first, then mount it:

```bash
curl -fsSL https://raw.githubusercontent.com/vllm-project/vllm/v0.20.2/examples/tool_chat_template_gemma4.jinja \
    -o tool_chat_template_gemma4.jinja

docker run --rm --gpus all -p 8000:8000 \
    -v glq-hf:/cache/hf \
    -v "$PWD/tool_chat_template_gemma4.jinja:/work/tool.jinja:ro" \
    ghcr.io/cnygaard/glq-env:latest \
    vllm serve xv0y5ncu/Gemma-4-E4B-it-GLQ-4bpw \
        --max-model-len 64000 \
        --enable-auto-tool-choice \
        --tool-call-parser gemma4 \
        --reasoning-parser gemma4 \
        --chat-template /work/tool.jinja \
        --default-chat-template-kwargs '{"enable_thinking": true}'
```

Pass `--chat-template` the **in-container** mount path (`/work/tool.jinja`), not
the host path. `--default-chat-template-kwargs '{"enable_thinking": true}'`
defaults Gemma-4 reasoning on. The `gemma4` parsers and all of these flags are
accepted by the image's bundled vLLM 0.20.2 and the model loads; note that
startup runs a multi-minute `torch.compile` + CUDA-graph capture before the
endpoint is ready. See the
[vLLM Gemma-4 recipe](https://docs.vllm.ai/projects/recipes/en/latest/Google/Gemma4.html)
for the full tool-calling / reasoning reference.

> **Image vs. pip:** the image is a convenience bundle and may lag the PyPI
> package — `pip install -U glq` inside the container (or your own venv) always
> gets the newest release. The pip package is the source of truth; the image just
> saves you assembling a matching CUDA + vLLM + transformers stack.

The image's default command is a shell (`docker run --rm -it --gpus all
ghcr.io/cnygaard/glq-env:latest`) if you'd rather poke around interactively.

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

### Matched 4-bit head-to-head (measured)

Numbers behind the matrix: GLQ vs AWQ vs NVFP4 on **one** base model (`gemma-4-26B-A4B-it`, an
MoE), **all at ~4-bit** so footprint is directly comparable, on a single RTX PRO 6000 Blackwell
(vLLM 0.23, seed 0, thinking mode). bf16 is the uncompressed ceiling.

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
[`benchmarks/_quant_compare_gemma4_26b.md`](benchmarks/_quant_compare_gemma4_26b.md).

<sub>¹ Exact safetensors weight bytes summed from tensor headers (tower-independent — all three ship
the identical 1.15 GB vision tower); loaded footprints track this ordering (GLQ ~14.0 < AWQ 15.6 <
NVFP4 17.1 GiB). ² Thinking mode, single-sample pass@1, seed-fixed subsets; n=60 MMLU-Pro 95% CI ≈
±8%, n=30 AIME ≈ ±15% — a fidelity comparison on one model / one GPU, not a leaderboard. NVFP4 is
W4A4 (4-bit activations) and defaults to fp8 KV, a speed edge the W4A16 methods don't take;
calibration differs per vendor. The paired GLQ-vs-bf16 view (incl. AIME-2024) is in
[Quality & footprint](#quality--footprint) below.</sub>

### Trellis 3INST vs bf16 vs NVFP4 (measured)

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
kernels to date on sm_120).

<sub>¹ [`Firworks/SmolLM3-3B-nvfp4`](https://huggingface.co/Firworks/SmolLM3-3B-nvfp4), a
community w4a4 checkpoint — results are scoped to it, not to NVFP4 at large. ² The
checkpoint does not load in HF transformers; quality measured via vLLM (AIME row).
³ 30 AIME problems × 8 samples at up to 32k tokens each, launched as one batch — fixed
load/compile overhead and the low-concurrency straggler tail compress the steady-state
speed ratios (3.1× at c=32 becomes 1.6× on the real job).</sub>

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
([`SmolLM2-360M-Instruct-GLQ-block-diagonal-4bpw`](https://huggingface.co/xv0y5ncu/SmolLM2-360M-Instruct-GLQ-block-diagonal-4bpw))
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

For decode speed vs bf16 on the current stack, see
[How GLQ compares](#how-glq-compares) — single-stream trellis-3INST at bf16
parity, bf16 ahead at batch (measured numbers there).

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

### CUDA-graph decode wrapper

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

### Tuning vLLM CUDA-graph capture sizes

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

### PLE table in host memory (Qwen4Exp, vLLM ≥ 0.30.0)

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

To keep the table resident, set `VLLM_PLE_CPU_OFFLOAD=0` or pass
`--engram-config '{"cpu_offload": false}'`.

### Bit widths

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

### Trellis codebook (`--codebook trellis`) — QTIP-derived TCQ

`--codebook trellis` replaces the per-8-weight lattice lookup with **trellis-coded
quantization** (TCQ) over 256-weight sequences, following
[QTIP](https://github.com/Cornell-RelaxML/qtip) (Tseng et al., 2024): a Viterbi search
encodes each row against a tail-biting trellis, so neighbouring weights share state and
the effective codebook is exponentially larger than a flat lookup at the same rate. In our
SmolLM3-3B tests it is GLQ's best format across **2–8 bpw** — at 2 bpw it clearly beats the
e8p codebook (PPL 11.74 vs 13.21) — and at 4 bpw its decode is GLQ's fastest
(single-stream at bf16 parity, see
[the measured table](#trellis-3inst-vs-bf16-vs-nvfp4-measured)).

**Variants.** `GLQ_TRELLIS_VARIANT=3inst` decodes each 16-bit trellis state
*arithmetically* (a hash + two fp16 halves — "3 instructions", no lookup table), which is
what the fused fast path is built around; the default `hyb` uses a 512-entry lookup
table and exists for back-compat with earlier hyb checkpoints. Quality measured
equal-or-slightly-better for 3INST in our paired tests — **use 3INST for new quants**.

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

### E8P codebook (`--codebook e8p`) — derivative of QuIP#

`--codebook e8p` is **derivative work that ports the E8P codebook and its
tensor-core decode kernels from
[QuIP#](https://github.com/Cornell-RelaxML/quip-sharp)** (Tseng et al., 2024).
It swaps the default E8-shell codebook for QuIP#'s 2-bit **E8P** (padded-D̂8)
grid decoded on tensor cores (`mma.sync` GEMV), plus residual vector
quantization for the higher rates. The port is self-contained (no `quiptools`
dependency); full credit and the citation are in
[Acknowledgments](#acknowledgments).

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

### Devstral-24B tokenizer

`transformers` 5.x auto-routes Mistral/Devstral models through
`mistral_common`, which rejects the standard `tokenizer.json`. Use
`PreTrainedTokenizerFast` explicitly:

```python
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

path = snapshot_download("xv0y5ncu/Devstral-Small-2-24B-Instruct-GLQ-4bpw")
tok = PreTrainedTokenizerFast(tokenizer_file=f"{path}/tokenizer.json")
tok.pad_token, tok.eos_token, tok.bos_token = "<pad>", "</s>", "<s>"
model = AutoModelForCausalLM.from_pretrained(
    "xv0y5ncu/Devstral-Small-2-24B-Instruct-GLQ-4bpw",
    device_map="cuda", dtype="float16",
)
```

`examples/inference_hf.py` includes a `load_tokenizer()` helper that
handles this automatically.

### transformers compatibility

For models ≤ 1B parameters use `transformers >= 5.0`. Transformers
4.57.x has a weight-loading bug that produces garbage output for small
GLQ models. Larger models (3B+) work with both 4.x and 5.x.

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

```
glq/
  codebook.py          # E8ShellCodebook: enumeration, encode/decode
  hadamard.py          # Fast Walsh-Hadamard Transform
  rht.py               # Randomized Hadamard Transform
  ldlq.py              # Block-LDL quantization with error feedback
  quantize_model.py    # Full model pipeline + CLI
  quantized_linear.py  # E8RHTLinear: drop-in nn.Linear replacement
  inference_kernel.py  # Triton kernels + CUDA dispatch
  csrc/glq_cuda.cu     # CUDA C kernels (split-K matvec, TC, FHT)
  hf_integration.py    # HuggingFace Transformers integration
  kv_cache.py          # INT8 quantized KV cache
  cuda_graph.py        # B=1 decode wrapper
glq_vllm/              # vLLM integration: weight + KV cache (v0.3.0+)
```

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
