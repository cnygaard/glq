"""glq-code review mode's rater on a second server: clef-flash beside the worker.

In review mode (`glq.switchyard_review`) every finished answer is rated through vLLM's
`/v1/systemone` before pi sees it. On a card of 24 GiB or less the worker rates itself: there
is no room for a second model. Above that, a second vLLM server runs a GLQ build of
Cloudflare's clef-flash, a decision model with one forward pass per question, and the worker is
planned around it (`VllmSupervisor(reserved_bytes=...)`).

Two servers on one card follow vLLM's own rules (v0.33.0, `v1/worker/utils.py`,
`gpu_worker.py`):

* `--gpu-memory-utilization` is a fraction of the WHOLE card, and a server refuses to start
  unless that much is free. So the worker asks for no more than `0.92 - reserved / card`.
* A server sizes its KV from a device-wide memory reading, so the two start one after the
  other: the rater first (small, quick, and the one that can fail on repo access), then the
  worker.
* The rater runs with a fixed KV pool (`--kv-cache-memory-bytes`), which skips vLLM's memory
  profiling. Its footprint is then whatever the prefill activations grow to, so the reservation
  is the MEASURED per-process peak, and the settings below are the ones that keep it flat.

Measured on an RTX PRO 6000 (vLLM 0.33.0, glq 0.8.39), nvidia-smi per-process memory, the
9 labelled answers of `benchmarks/switchyard_glq_code/rate_answers.py` plus requests of 2,285,
6,785 and 8,192 tokens:

    4 bpw, 16,384 window, 1 GiB KV, 8,192-token chunks   6,920 MiB ready, 16,122 after 16k
    4 bpw,  8,192 window, 512 MiB KV, 512-token chunks   6,026 MiB ready,  7,378 after 8k
    same, --enforce-eager (two processes)                6,704 MiB ready,  6,710 after 8k
    2 bpw, same, --enforce-eager                         4,516 MiB ready,  4,522 after 8k

The compiled server grows with the request; the eager one does not, and starts in 45-47 s
against 90 s. A 6,785-token rating takes 1.6 s eager against 1.5 s compiled.

Both builds make the same 9 decisions at 0.5 as the 4 bpw Hub smoke did (8 of 9 right). The
4 bpw eager server's P(solved) differs from it by at most 0.011, the 2 bpw build's by 0.088
(Goldbach 0.27 -> 0.18, a wrong "hello" 0.34 -> 0.41). The window is 8,192 because
the clef strategy reads `min(16384, max_model_len)` tokens and truncates the state to fit, and
review mode's state is capped near 16,000 characters (`switchyard_review.TASK_CHARS` and its
siblings), a few thousand tokens.
"""
from __future__ import annotations

import socket
from dataclasses import dataclass
from pathlib import Path

GIB = 1024 ** 3
MIB = 1024 ** 2

#: Cards up to and including this size rate with the worker. 24 GB-class cards read 22.49
#: (L4) to 23.99 GiB; 32 GB cards read 31.4 (RTX 5090) to 31.86 (RTX PRO 4500).
SEPARATE_RATER_ABOVE_BYTES = 24 * GIB

#: `--switchyard-rater`: `auto` uses clef above 24 GiB where the worker fits beside it,
#: `self` always rates with the worker, `clef` refuses to start without the separate rater.
CHOICES = ("auto", "self", "clef")
DEFAULT_CHOICE = "auto"

#: Request fields that turn reasoning off: systemone reads the first token. The same switch
#: the clef cards and every measurement above used.
THINKING_OFF = {"chat_template_kwargs": {"enable_thinking": False}}

RATER_MAX_MODEL_LEN = 8192
#: One 8,192-token request needs about 0.3 GiB; 512 MiB holds 1.67 of them.
RATER_KV_CACHE = "512M"
RATER_PREFILL_TOKENS = 512
#: Over the measured peak: nvidia-smi rounds to MiB, and a different driver or CUDA context
#: size moves the figure a little.
RESERVE_MARGIN_BYTES = 256 * MIB


@dataclass(frozen=True)
class RaterBuild:
    repo: str
    bpw: int
    #: The Hub's safetensors bytes, for the download line.
    file_bytes: int
    #: vLLM's `Model loading took`.
    loaded_bytes: int
    #: nvidia-smi's per-process peak with `serve_args`, CUDA context included.
    peak_bytes: int

    @property
    def reserved_bytes(self) -> int:
        return self.peak_bytes + RESERVE_MARGIN_BYTES


#: Most preferred first: the largest build the worker fits beside is the one used.
RATER_BUILDS = (
    RaterBuild("xv0y5ncu/clef-flash-GLQ-trellis-3inst-4bpw", 4, file_bytes=5_649_677_544,
               loaded_bytes=int(4.46 * GIB), peak_bytes=6_710 * MIB),
    RaterBuild("xv0y5ncu/clef-flash-GLQ-trellis-3inst-2bpw", 2, file_bytes=3_413_064_936,
               loaded_bytes=int(2.37 * GIB), peak_bytes=4_522 * MIB),
)


def serve_args() -> list[str]:
    """What the rater's server needs beyond `VllmSupervisor`'s own flags."""
    return ["--kv-cache-memory-bytes", RATER_KV_CACHE,
            "--max-num-batched-tokens", str(RATER_PREFILL_TOKENS),
            "--enforce-eager",
            # The rater reads text only; clef's image and video processing stays off.
            "--limit-mm-per-prompt", '{"image": 0, "video": 0}']


def candidates(choice: str, *, vram_bytes, serve: bool, util_given: bool
               ) -> tuple[tuple[RaterBuild, ...], str]:
    """The clef builds to try, best first, or `()` and the reason none is tried."""
    if choice not in CHOICES:
        raise ValueError(f"--switchyard-rater must be one of {', '.join(CHOICES)}, "
                         f"not {choice!r}")
    if choice == "self":
        return (), "--switchyard-rater self"
    if not serve:
        return (), "with --no-serve glq-code starts no server"
    if util_given:
        return (), ("--gpu-memory-utilization sizes one server by hand, so there is no plan "
                    "for a second")
    if not vram_bytes:
        return (), "glq-code could not read this card's memory, so there is no plan for a second"
    if choice == "auto" and int(vram_bytes) <= SEPARATE_RATER_ABOVE_BYTES:
        return (), "a card of 24 GiB or less has no room for a second model"
    return RATER_BUILDS, ""


def choose(builds, plan_worker, judge):
    """`(build, worker, refused)`: the first build the worker fits beside, and its plan.

    `plan_worker(reserved_bytes)` plans the worker; `judge(plan)` is the fit check. Only a
    verdict of True counts: an unsized worker (`fits is None`) cannot be planned beside
    anything. `refused` lists `(build, report)` for each build tried and passed over.
    """
    refused = []
    for build in builds:
        worker = plan_worker(build.reserved_bytes)
        report = judge(worker)
        if report.fits is True:
            return build, worker, refused
        refused.append((build, report))
    return None, None, refused


def rater_utilization(build: RaterBuild, vram_bytes) -> float:
    """`--gpu-memory-utilization` for the rater: its reservation, rounded up, no floor.

    With a fixed KV pool vLLM reserves nothing by this fraction; it is only the free-memory
    check at startup, which the rater passes on a card the worker has not loaded yet.
    """
    raw = build.reserved_bytes / float(vram_bytes)
    return -(-round(raw * 1e6) // 1000) / 1000


def free_port(avoid=()) -> int:
    """A TCP port nothing is listening on, other than `avoid`."""
    while True:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        if port not in set(avoid):
            return port


def default_log_path() -> Path:
    from glq.supervisor import default_log_path as worker_log
    return worker_log().with_name("vllm-rater.log")


def rater_supervisor(build: RaterBuild, *, vram_bytes, port: int, factory=None,
                     log_path=None, **kw):
    """The rater's own `VllmSupervisor`: its port, its log, and a fraction of its own."""
    if factory is None:
        from glq.supervisor import VllmSupervisor as factory
    return factory(model=build.repo, port=port,
                   gpu_memory_utilization=rater_utilization(build, vram_bytes),
                   max_model_len=RATER_MAX_MODEL_LEN, max_num_seqs=1,
                   extra_args=serve_args(), weights_bytes=build.file_bytes,
                   log_path=log_path or default_log_path(), **kw)
