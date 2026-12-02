# glq-code --switchyard: install, wiring e2e and paid smoke (2026-12-01)

A wiring test plus a short paid smoke, not a quality or speed benchmark. Both check that each
routing branch does what glq-code and its README say, on real hardware.

- **The wiring test** uses no OpenRouter and no key: both tiers point at the one local vLLM. The
  routes come from glq-code's own generator (`switchyard.routes_toml`), with the capable tier's
  client moved to 127.0.0.1:8000. Script: `run_wiring_e2e.sh`. Raw output: `results/` (28 files,
  sha256 checked on both ends).
- **The paid smoke** sends the capable tier to OpenRouter for real. Script: `run_paid_smoke.sh`.
  It is described in its own section below.

**Setup**

- **Box:** g7.4xlarge (spot), one RTX PRO 4500 Blackwell 32 GB (sm_120), 16 vCPU, 60 GiB RAM,
  Ubuntu 26.04.1, Python 3.14.4.
- **Install:** `install.sh --glq-source <branch tree> --components core,vllm,picode,switchyard`.
  The tree is main `4888726` plus this branch's uncommitted changes, reported as glq 0.8.39.
- **Versions:** vLLM 0.33.0, torch 2.14.0, transformers 5.19.0, pi 1.7.0, switchyard-server
  0.4.0, rustc 1.100.1 (installed by rustup).
- **Model:** `xv0y5ncu/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GLQ-trellis-3inst-4bpw`, served in
  bf16 at a 262,144-token window.
  - Weights: "Model loading took 15.84 GiB".
  - KV cache: 11.0 to 11.27 GiB, 1.74M to 1.78M tokens.
- **Prompt:** pi `-p` with "Read hello.py … tell me exactly what it prints". The file prints 63.

## Install

8 min 31 s from start to the self-check (21:04:15 → 21:12:46 UTC). The box had no Rust, so the
component installed rustup's stable into `~/.cargo`. `cargo install --locked switchyard-server
--version 0.4.0` then reported `Finished release … in 47.57s`. The self-check was all ok,
including `switchyard-server resolvable: /home/ubuntu/.cargo/bin/switchyard-server 0.4.0`.

## Routing arms

| arm | judge setup | verdict (outcome record) | where the 2 answer calls went | pi answered 63 | glq-code rc | wall |
|---|---|---|---|:-:|:-:|--:|
| `thr_0.0` | reasoning off, 1,024 tokens, threshold 0.0 | parsed: score 1.0 ≥ 0.0 | `local` ×2 | yes | 0 | 354 s* |
| `thr_1.0` | same, threshold 1.0 | parsed: score 1.0 ≥ 1.0 | `local` ×2 | yes | 0 | 63 s |
| `thr_0.0_judge1` | max_output_tokens **1**, threshold 0.0 | `fail_open`, `reason_code: parse_error` | `capable` ×2 | yes | 0 | 62 s |

\* The first arm includes the weight download, the kernel JIT and torch.compile. vLLM was ready
in 342 s.

What each row shows:

- **The judge ran with reasoning off.** The judge call (`target: judge`, `tier: classifier`)
  had 988 prompt tokens, 56 completion tokens and `reasoning_tokens: 0`. Nemotron's
  `enable_thinking: false` reached the template.
- **The verdict was read.** In `thr_0.0`, a verdict Switchyard could not parse would have gone
  to `capable`. Both answer calls went to `local`.
- **The judge was asked once per user turn.** Each arm made one judge call, then two answer
  calls (the read tool step and the final answer), all four on one `session_id`. That session
  id comes from the `x-session-id` header pi sends with `PI_COMPAT`. Without it, Switchyard
  would judge each step.
- **`thr_1.0` did not reach `capable`.** The judge rated this task 1.0, and 1.0 meets a
  threshold of 1.0. So that arm tested a second parsed verdict, not escalation.
- **An unreadable verdict goes to the capable tier.** The router logged `judge verdict
  unavailable; routing without one … reason="parse_error"`, then `fall_through … target=capable`.
  The task stayed on `capable` for its tool step and its answer. This is the cost path the
  README warns about.
- **The exit summary matched the router's own stats** in each arm:
  - "local answered 2 calls … the judge was asked 1 times";
  - in the last arm, "capable answered 2 calls …".
- **Shutdown was clean.** After every arm there were no GPU compute processes and no
  `switchyard-server`.
- **pi's config was right.** `~/.pi/agent/models.json` held both providers. The `switchyard` one
  had `baseUrl http://127.0.0.1:4000/v1`, the three `compat` keys, and the window 262,144 with
  `maxTokens` 131,072.

Judge latency, from the router log ("consulting llm judge" to "Model selected"), was the first
request after each start:
- 2.56 s and 2.52 s for a 56-token verdict;
- 1.74 s for the 1-token one.

## Paid smoke against OpenRouter (same box, same day)

The capable tier was `deepseek/deepseek-v4.1-flash`, the user's pick, at $0.051 in and $0.567
out per 1M tokens.
- The key was piped from `.env` into a 0600 file on the box. `run_paid_smoke.sh` reads it
  into the environment there.
- A grep for the key found it in none of the files glq-code or pi wrote: the routes file,
  pi's `models.json`, and glq-code's stdout and stderr.
- Raw output is in `results_paid/` (41 files, sha256 checked).

| arm | how | verdict | answered by | task done | rc | wall |
|---|---|---|---|:-:|:-:|--:|
| A `hello.py` | `--switchyard-model <slug>`, threshold 0.5 | score 1.0 ≥ 0.5 | local ×2 | 63 | 0 | 54 s |
| B bug fix | same | score 1.0 ≥ 0.5 | local ×6 | tests pass | 0 | 66 s |
| C bug fix | same, `--switchyard-threshold 1.0` | score 1.0 ≥ 1.0 | local ×6 | tests pass | 0 | 71 s |
| D bug fix | the generator's OpenRouter defaults, judge capped at 1 token, `--switchyard-config` | `fail_open`, `parse_error` | **OpenRouter ×4** | tests pass | 0 | 44 s |

- **The generated-config path ran for real** in A, B and C. glq-code checked the slug against
  OpenRouter's catalog (found, takes tools, 1,048,576-token window). It also checked that the
  key was set and that Switchyard's dry run accepted the file.
  - The routes file names `api_key_env = "OPENROUTER_API_KEY"` and holds no key.
  - pi's window stayed 262,144, the smaller of the two models'.
- **The bug fix task:** `median` read `s[mid + 1]` for even lengths. Both B and C (local) and D
  (OpenRouter) found the bug, fixed it, and ran the tests to a pass.
- **The OpenRouter calls in D:** 1,542 to 2,323 prompt tokens each.
  - The provider-reported cost in the routing log came to $0.00075 for the four calls.
  - The key's own `usage` read 0 both before and right after D.

**Finding: Lightning rated every task it judged at 1.0.** That was five tasks, in the wiring
test and in A, B and C. Raising the threshold to its maximum does not change that, because a
score of 1.0 meets a threshold of 1.0. In this run, a self-judging Lightning sent nothing to
OpenRouter by its own verdict. Only the forced fail-open arm reached it. Whether a larger local
judge (Arete-27B, Super-VL) rates harder tasks below 1.0 is not measured.

## Not covered here

- **Other judge families:** only Nemotron's reasoning-off settings were exercised. The
  GLM-style "reasons first, 8,192 tokens" path has not run.
- **An escalation by the judge's own verdict:** every escalation above came from a forced,
  unreadable verdict.

## Test suites, same box and tree

`pytest tests/ -m "not slow" --ignore=tests/test_glq_vllm.py`: 6,364 passed, 87 skipped and
5 failed, in 31 min 52 s. The same 5 fail on main `4888726` on this box, so this branch did not
cause them:

- **2 in `test_chat_supervisor`:** gradio is not installed, because the box was installed
  without the `chat` component.
- **`test_slot_bytes_need_no_trellis_import`:** the import pulls in vllm.
- **`test_kolibri_profile`:** transformers 5.19.0 has no `kolibri1`.
- **`test_qwen4exp_ple_vllm_hook`:** vLLM 0.33 behaves differently.

The same selection locally (CPU, Python 3.13, gradio installed) passed: 5,418 passed,
891 skipped.

`tests/test_switchyard.py` on the box, under `-W error`: 59 passed, none skipped. That includes
the four tests that run the installed `switchyard-server` 0.4.0's own `--dry-run` on the
generated file:
- three judge variants, all accepted;
- one with the key variable unset, which it refused.
