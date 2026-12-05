# Review mode's rater on a second server: clef-flash beside the worker (2026-12-05)

On a card above 24 GiB, `glq-code --switchyard` (review mode) rates the local model's answers
with a GLQ build of Cloudflare's clef-flash on a second vLLM server, and plans the worker around
the VRAM that server holds. Code: `glq/switchyard_rater.py`, `reserved_bytes` in
`glq/supervisor.py` and `glq/fit.py`, the wiring in `glq/code.py`.

Every number below is from vLLM 0.33.0, glq 0.8.39 plus this branch, and nvidia-smi per-process
memory: on one RTX PRO 6000 (96 GB, sm_120), except the last section's RTX PRO 4500 (32 GB).

## The rater's footprint (`results_rater_measure/`)

`rater_measure{,2,3,4}.sh` served each build alone and sent the 9 labelled answers of
`rate_answers.py` plus requests of 2,285, 6,785 and 8,192 tokens.

| build | settings | after ready | peak |
|---|---|--:|--:|
| 4 bpw | 16,384 window, 1 GiB KV, 8,192-token chunks | 6,920 MiB | 16,122 MiB |
| 4 bpw | same, 4,096-token chunks | | 12,942 MiB |
| 4 bpw | same, 2,048-token chunks | | 9,726 MiB |
| 4 bpw | 8,192 window, 512 MiB KV, 512-token chunks | 6,026 MiB | 7,378 MiB, still growing |
| 4 bpw | same, `--enforce-eager` (two processes) | 6,704 MiB | 6,710 MiB |
| 2 bpw | same, `--enforce-eager` | 4,516 MiB | 4,522 MiB |

- With CUDA graphs the peak grows with the request. Eager stays flat, and it was ready in
  45–47 s against about 90 s.
- A 6,785-token rating took 1.6 s eager and 1.5 s compiled.
- Both builds made the same 9 decisions at 0.5 as the 4 bpw Hub smoke (8 of 9 right).
  - The eager 4 bpw build's P(solved) differed from it by at most 0.011.
  - The 2 bpw build's differed by at most 0.088.
- A fixed-fraction rater (`--gpu-memory-utilization 0.12`, no fixed KV pool) did not start: its
  KV pool came to 0.32 GiB, under the 0.6 GiB a 16,384-token request needs.
- So the rater runs eager, with `--kv-cache-memory-bytes 512M`, `--max-num-batched-tokens 512`
  and an 8,192-token window. It reserves its peak plus 256 MiB: 6.80 GiB for 4 bpw, 4.67 GiB
  for 2 bpw.

## End to end (`results_rater_96*/`)

The setup:
- `run_review_e2e.sh` on the same box, with Arete-27B GLQ 4 bpw as the worker;
- both Switchyard routes on that one local vLLM, so "capable" is Arete answering again;
- threshold 0.5;
- the branch tree installed with `install.sh --glq-source`, components
  `core,vllm,picode,switchyard`.

| arm | rater | rater ready | worker ready | P(solved), time per rating | decision | wall |
|---|---|--:|--:|---|---|--:|
| hello | clef 4 bpw | 46 s | 192 s, cold | 0.942, 108 ms | kept, says 63 | 249 s |
| bugfix | clef 4 bpw | 46 s | 62 s | 0.955, 185 ms | kept, tests pass | 131 s |
| goldbach | clef 4 bpw | 46 s | 62 s | 0.084, 188 ms | sent to capable | 340 s |
| hello, `--switchyard-rater self` | Arete | – | 62 s | 0.905, 236 ms | kept, says 63 | 72 s |
| hello, no HF token | Arete (fallback) | did not start | 62 s | 0.818, 234 ms | kept, says 63 | 88 s |

Checks that passed on every clef arm:
- **Which servers ran:**
  - the rater's log resolved `ClefFlashForJointSchema` and logged the GLQ `embed_tokens` table;
  - it loaded 4.46 GiB of weights and had 11,936 tokens of KV;
  - nvidia-smi showed two compute processes while the arm ran.
- **Memory:**
  - the rater's peak was 6,710 MiB, as measured alone;
  - the worker's was 44,820–45,378 MiB;
  - together they peaked at 52,088 MiB;
  - the serve arguments asked for 0.45 (worker) + 0.072 (rater) of the card;
  - the worker loaded 16.58 GiB of weights and kept its 262,144-token window.
- **Ratings:** each arm's 2 `/v1/systemone` posts (the probe and one rating) went to the rater,
  and none went to the worker.
- **Routing:** the review's decision matched Switchyard's routing log, and pi retried no request.
- **Teardown:** after pi exited, no GPU process, router or glq-code was left.

The no-token arm is what an account without access to the private clef repos sees today. The
rater's vLLM stopped with `RepositoryNotFoundError: 401` even with the weights in the local cache.
glq-code then printed a note and Arete rated its own answer. The failed attempt cost about 16 s
of wall time against the `self` arm.

## End to end on a 32 GB card (`results_rater_32*/`)

The same driver, arms and install method ran on a g7.4xlarge with an RTX PRO 4500 (32,623 MiB,
read by glq as 31.86 GiB, sm_120), vLLM 0.33.0, Ubuntu 26.04.1, on 2026-12-05. This is the tight
case: Arete-27B 4 bpw gets a 16,384-token window beside the rater and 65,536 alone.

| arm | rater | rater ready | worker ready | worker KV | P(solved), time per rating | decision | wall |
|---|---|--:|--:|--:|---|---|--:|
| hello | clef 4 bpw | 108 s | 220 s | 2.77 GiB, 30,508 tokens | 0.942, 211 ms | kept, says 63 | 344 s |
| bugfix | clef 4 bpw | 48 s | 64 s | 4.40 GiB, 48,587 tokens | 0.959, 611 ms | kept, tests pass | 158 s |
| goldbach | clef 4 bpw | 34 s | 48 s | 4.40 GiB, 48,587 tokens | 0.077, 1,217 ms | sent to capable | 334 s |
| hello, `--switchyard-rater self` | Arete | – | 140 s | 5.91 GiB, 86,388 tokens | 0.905, 434 ms | kept, says 63 | 154 s |

- **The plan held.** In every clef arm the worker served the planned 16,384-token window at
  util 0.698 next to the rater's 0.214 (0.912 in all), and two GPU processes ran for the whole
  arm.
- **Peaks:** the rater peaked at 6,332–6,336 MiB, under its 6.80 GiB reservation (6,966 MiB) and
  below the 6,710 MiB it peaked at on the RTX PRO 6000. The worker peaked at 21,280–23,046 MiB,
  and the two together at 27,610–29,378 MiB of 32,623.
- **Ratings:** each arm's 2 `/v1/systemone` posts went to the rater and none to the worker.
  The decisions matched those on the RTX PRO 6000: hello and bugfix kept, goldbach handed on.
- **Teardown:** the card was free after every arm.
- **The `self` arm** served the 65,536-token window at util 0.80, with a worker peak of
  24,504 MiB. The rater therefore cost this card three quarters of the worker's window.
- **The first arm was the box's first start.** Both servers took longer to become ready, and
  the worker found 1.63 GiB less KV than in the next two arms (30,508 against 48,587 tokens).
  The cause was not measured. 16,384 tokens fit in both cases; 32,768 would not have fit in
  the first.
- **The probe, the rater's first request,** took 2,124, 2,181 and 7,233 ms, against 640–649 ms
  on the RTX PRO 6000. The rater runs eager, and vLLM's log says that disables its JIT kernel
  warmup, so the first request builds kernels. Why it took longer on this card, and varied this
  much, was not measured.
- **Rating times are not comparable across rows.** Each arm rates whatever answer the local
  model wrote, so the state lengths differ. The like-for-like pair is the two hello arms on this
  card: clef rated 63 in 211 ms, and Arete rating itself took 434 ms.

## Not covered here

- **TTFT** of pi's requests: the driver does not measure it.
- **The 2 bpw build as a running rater**: it was measured alone (above), and the planner picks it
  only when the worker does not fit beside 4 bpw. No e2e arm reached that case.
- **Other workers:** only Arete-27B 4 bpw ran.
