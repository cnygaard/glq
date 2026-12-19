# Installing GLQ

Part of the GLQ documentation; start at the [README](../README.md).

## What the installer does

Creates a venv at `~/.glq/venv`, then discovers the published checkpoints, sizes
them against your GPU and offers the ones that fit. When it finishes it offers to
start GLQ and open the chat; answer no and it just prints the steps. It refuses to
run as root (`--allow-root` overrides that) and never calls `sudo`.

In a terminal the installer **prompts** for components and checkpoint (the prompts
read `/dev/tty`, so they appear even though the script itself arrives on stdin).
Scripted — `--yes`, `--dry-run`, or no terminal at all (CI, `ssh host 'cmd'`,
`docker build`) — it prompts for **nothing** and installs the defaults, so use
`--components` there to get anything non-default. The components are listed in the
README's [Quickstart](../README.md#quickstart).

Other flags: `--dry-run` prints every command without running it; `--list` shows the
checkpoints and exits; `--start` / `--no-start` decide the handoff without being
asked; `--no-modify-path` leaves your shell rc file alone (by default the venv's
`bin/` is appended to `PATH` in `~/.bashrc` / `~/.zshrc` so `vllm`, `glq-chat` and
`ninja` resolve by name in new shells). The terminal you ran the installer in is not
one of them: an installer cannot change its parent shell's `PATH`, so the last line
it prints is the command to run there, `source ~/.bashrc` (or `~/.zshrc`).

More flags, from `install.sh --help`:

| flag | what it does |
|---|---|
| `--preflight` | checks the prerequisites and exits, changing nothing |
| `--model REPO_ID` | the checkpoint to serve, instead of the picker |
| `--chat gradio\|openwebui\|none` | which chat UI to install |
| `--glq-version VER` / `--glq-source SPEC` | pin a glq release, or install glq from a wheel, path or VCS ref |
| `--no-uv` | install packages with pip instead of uv (slower). pip is also used when pip has an index, proxy or certificate configured, because uv does not read pip's settings |
| `--allow-root` | permit running as root (not recommended) |

Anything else is passed through to `python -m glq.installer`.

## CPU-only machines

- **Distributions with glibc 2.39 or newer** (Ubuntu 24.04, Fedora 40, Debian 13 or later).
  The CPU path installs vLLM's own CPU build from the same release as the GPU path's pin
  (v0.35.0), and those wheels are tagged `manylinux_2_39`. Pre-flight refuses an older glibc
  (Ubuntu 22.04 has 2.35, Debian 12 2.36, RHEL 9 2.34) before it downloads anything. GPU
  installs use vLLM's CUDA build and are not held to this floor.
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
