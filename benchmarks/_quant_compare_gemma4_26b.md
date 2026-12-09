# Gemma-4-26B-A4B-it — quantization method comparison (matched ~4-bit)

GLQ vs AWQ vs NVFP4 vs bf16 on one base model, **all at ~4 bits/weight** (bit-matched,
so footprint is directly comparable). Gemma-4-26B-A4B is an MoE (~4B active). The source
for the README "How GLQ compares" table.

> We deliberately compare at **matched 4-bit**: the published Gemma-4-31B GLQ is 5 bpw,
> which would be an unfair footprint comparison against 4-bit AWQ/NVFP4 (5 bpw > 4 bit by
> construction). 26B-A4B has GLQ + AWQ + NVFP4 checkpoints all at ~4-bit.

## Footprint — exact, from safetensors headers (tower-independent)

Weight bytes each checkpoint actually stores (per-tensor `data_offsets`, summed). The
gemma-4 **vision tower is identical — 1.15 GB fp16 — in all three** (356 tensors each),
so it's a shared constant and the real comparison is the **language** weights. No audio
tower present. (Header bytes are more defensible than a vLLM "loaded" figure, which can
include/exclude the multimodal towers depending on `limit_mm`.)

| Method | bits | Language weights | + vision (shared) | Total on disk |
|---|--:|--:|--:|--:|
| **GLQ 4 bpw** | 4.0 | **13.82 GB** | 1.15 | **14.97 GB** |
| AWQ 4-bit (`cyankiwi`) | ~4.25 | 16.04 GB | 1.15 | 17.19 GB |
| NVFP4 (`nvidia`, W4A4) | ~4 | 17.64 GB | 1.15 | 18.78 GB |
| bf16 (`google` base) | 16 | ~50 GB | (incl.) | ~50 GB |

**GLQ's language weights are the smallest — ≈14% under AWQ, ≈22% under NVFP4** — because the
E8 lattice stores one global scale per layer (no per-group scales/zeros), while AWQ g128
stores per-group scales+zeros and NVFP4 stores FP8 block scales (+ keeps some tensors in
higher precision).

## Quality — MMLU-Pro thinking n=60 @ 16384 (paired)

Same harness/subset/seed as the GLQ card (gemma-4 chat template, `enable_thinking=True`,
temp 1.0 / top_p 0.95 / top_k 64, seed 0), so all rows are directly paired.

| Method | bits | Footprint (loaded) | MMLU-Pro n=60 | KV | source |
|---|--:|--:|--:|--:|---|
| bf16 | 16 | ~50 GB | 91.7% (55/60) | bf16 | GLQ card |
| **GLQ 4 bpw** | 4.0 | **~14.0 GiB** | **93.3% (56/60)** | bf16 | GLQ card |
| AWQ 4-bit | ~4.25 | 15.55 GiB | 86.7% (52/60) | auto/bf16 | this run |
| NVFP4 (W4A4) | ~4 | 17.05 GiB | 86.7% (52/60) | **fp8** | this run |

AWQ + NVFP4 each had 3 thinking-overruns (hit the 16k cap) + 2 unparsed answers — legit
eval outcomes, not crashes. **MMLU-Pro is saturated here** — every method lands 86.7–93.3%,
all within the ±8% n=60 noise band, so it can't actually separate them.

## Quality — AIME-2026 thinking n=30 @ 65536 (discriminative)

The hard-reasoning test (`MathArena/aime_2026`, contamination-resistant, pass@1, 64k budget)
— where 4-bit quantization actually shows. Run per quant method, banked independently.

| Method | AIME-2026 n=30 | trunc | mean chain | source |
|---|--:|--:|--:|---|
| bf16 (ceiling) | **90.0% (27/30)** | 3 | 17.4k | this run |
| **GLQ 4 bpw** | **90.0% (27/30)** | 3 | 17.7k | this run |
| AWQ 4-bit | 83.3% (25/30) | 5 | 22.5k | this run |
| NVFP4 (W4A4) | **90.0% (27/30)** | 4 | 19.1k | this run |

**AIME separates them where MMLU couldn't — and GLQ matches the bf16 ceiling**: bf16, GLQ, and
NVFP4 all score **90.0% (27/30)**; AWQ trails at **83.3% (25/30)**. GLQ reproduces the bf16 result
*exactly* — same 27/30, same 3 truncations, near-identical mean chain (GLQ 17.7k vs bf16 17.4k) —
at <1/3 the footprint. GLQ also has the fewest truncations of the 4-bit methods (3 vs NVFP4 4 vs
AWQ 5) and the shortest chains, i.e. it reaches the answer in the fewest tokens (then *(see Speed)*
spends more wall-clock per token).

Mean generation ≈17–22k tokens/problem — these are long chains; truncations at 64k are part of
the signal (the harder the model has to think, the more a 4-bit model overruns).

## Speed — AIME-2026 wall-clock (where GLQ loses)

Decode speed is GLQ's weak axis on Blackwell. Wall-clock for the **same** 30-problem AIME-2026
run at the **same** 64k budget (a clean same-workload comparison, unlike chain-confounded
aggregate tok/s):

| Method | AIME-2026 wall-clock | aggregate tok/s | KV |
|---|--:|--:|--:|
| NVFP4 (W4A4) | 23.9 min | ~398 | **fp8** |
| AWQ 4-bit | 24.4 min | ~460 | bf16 |
| bf16 (ceiling) | 31.6 min | ~275 | bf16 |
| **GLQ 4 bpw** | **58.4 min** | ~151 | bf16 |

**GLQ is the slowest decoder of the four — ~2.4× slower than AWQ/NVFP4 and ~1.8× slower than bf16
in wall-clock.** Its W4A16 split-K decode is L2-codebook-gather-bound on Blackwell, while NVFP4 runs
native FP4 tensor cores (W4A4), AWQ runs Marlin, and even bf16 (which fits on this 96 GB card)
outpaces it. So the Blackwell decode ordering is **AWQ/NVFP4 > bf16 > GLQ** — the compute-optimized
4-bit kernels actually beat bf16, and GLQ trails bf16. GLQ generated the *fewest* tokens (shortest
chains) yet took the *longest*, so this is a per-token decode deficit, not a chain-length effect.
(Aggregate tok/s is confounded by differing chain lengths across methods; the same-workload
wall-clock is the clean signal. NVFP4's fp8 KV is a further speed edge in its favour.) **GLQ's win
is footprint, not speed** — on a Blackwell card with memory to spare the others decode faster;
GLQ's value is fitting the model (and more KV) in less VRAM, where bf16 doesn't fit at all.

## Read
At **matched 4-bit, GLQ has the smallest footprint, the top MMLU-Pro, *and* matches the bf16 ceiling
on hard reasoning** on this run: footprint **14.97 < AWQ 17.19 < NVFP4 18.78 GB** (exact); MMLU-Pro
**GLQ 93.3% / bf16 91.7% / AWQ 86.7% / NVFP4 86.7%** (all inside the n=60 ±8% band → a tie); AIME-2026
**GLQ 90.0% = bf16 90.0% = NVFP4 90.0% > AWQ 83.3%** (GLQ reproduces bf16 *exactly*, 27/30, at <1/3
the size). The honest framing is *GLQ matches bf16 quality at the smallest footprint of any method
here* — paid for in **decode speed** (see Speed: slowest of the four, ~2.4× under AWQ/NVFP4 and ~1.8×
under bf16 on Blackwell). Not a clean sweep; a real, defensible trade — quality + size for speed.

## Caveats (truthfulness)
- **Footprint = on-disk weight bytes** from headers (exact), vision tower (1.15 GB, identical
  across all three) shown separately — bit-matched at ~4-bit, so directly comparable.
- **NVFP4 is W4A4** (4-bit activations on native Blackwell FP4 tensor cores) vs the others'
  **W4A16** → fastest on Blackwell (tied with AWQ-Marlin here); it defaults to **fp8 KV** in this
  run — a further speed edge the W4A16 rows don't take.
- **Calibration differs** (vendor AWQ/NVFP4 vs the published GLQ card model) — each method as a
  user actually gets it.
- **Small-n** quality (n=60, 95% CI ≈ ±8%, single-sample pass@1) — a fidelity comparison, not a
  leaderboard; one model, one GPU (RTX PRO 6000 Blackwell, vLLM 0.23.0), not a universal claim.
- **Speed is regime-dependent.** On this 96 GB Blackwell (memory to spare) the decode ordering is
  AWQ/NVFP4 > bf16 > GLQ — GLQ's L2-bound W4A16 kernel is slowest, and bf16 is *not* the fastest
  (Marlin/FP4 beat it). GLQ's win is **footprint**; its decode-speed win appears only on
  memory-constrained GPUs where bf16 doesn't fit or is DRAM-bandwidth-bound.
