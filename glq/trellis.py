"""Shippable QTIP trellis-coded-quantization codebook for GLQ.

Trellis-coded quantization (TCQ, QTIP / arXiv 2406.11235, Cornell RelaxML — the QuIP#/e8p
group) reaches effective quantization dimension 256 with a lookup-free / small-LUT decode,
beating GLQ's 8-D E8 lattice at low bit-rates. Validated end-to-end for GLQ: SmolLM3-3B
Wikitext-2 PPL trellis-2bit **11.94 < e8p-2bit 13.79** (bf16 9.12); layer proxy +1.32 dB.

This module promotes the validated scratch (`benchmarks/_qtip_{trellis,ldlq}.py`) into the
package and adds the **shippable compressed storage** — the exact byte layout QTIP's CUDA
`decompress_matvec` kernel consumes — so a stored checkpoint decodes bit-exactly both here
(pure torch, the kernel's oracle) and, in S1, on-GPU. The trellis reuses GLQ's RHT + LDLQ
error-feedback verbatim (GLQ's `block_LDL` is provably identical to QTIP's BlockLDLQ); only
the codebook changes.

Variants (both ship with CUDA kernels, glq/csrc/glq_trellis.cu):
  * ``"hyb"``   — ``quantlut_sym`` V=2 tlut_bits=9: decodes via a 512-entry tlut replicated in
                  shared memory. ~1.1 dB over e8p at 2 bpw.
  * ``"3inst"`` — lookup-free V=1 (``decode_3inst``): quality ≈ HYB at 2 & 4 bpw, decodes
                  ARITHMETICALLY (no tlut, zero dynamic smem) on the ``<R, IS_3INST>`` kernel
                  instantiations — removes the smem codebook-gather from the B=1 decode path.

QTIP is GPL-3.0, same license as GLQ; the Viterbi/pack/permute logic is ported from its
``lib/codebook/bitshift.py``, ``lib/algo/{ldlq,finetune}.py``. See
``~/.claude/plans/hazy-churning-shannon.md``.
"""
import contextlib
import math
import os
import threading
import warnings
from collections import namedtuple

import numpy as np
import torch
from torch import nn

from glq.ldlq import block_LDL
from glq.rht import RHT

TD = 16  # QTIP tile dim td_x == td_y == 16 → 256-element tiles

# ---------------------------------------------------------------------------
# Encoder-side CUDA-graph capture of the Viterbi (offline quant speedup).
# The 127-step Viterbi loop (`bitshift_codebook.viterbi`) is launch-bound: nsys shows ~96%
# of CUDA-API time is kernel-launch + memcpy DISPATCH, GPU busy only ~17%. Capturing the
# whole `viterbi` as one CUDA graph per (T, B, has_overlap) collapses that dispatch. It is
# ENCODE-ONLY (decode uses `decode_layer`, never the Viterbi), deterministic (min/argmin/
# gather, no atomics), and a pure speed change → replay is `torch.equal` to eager, which is
# the gate. CPU / kill-switch fall back to the unchanged eager `viterbi`.
_GLQ_TRELLIS_CUDAGRAPH_ENABLED = True   # module kill-switch (mirrors _GLQ_FUSED_TRELLIS_ENABLED)
# Layers with B above this fall back to eager: they hold a large `from_state`/`cost` graph
# pool (4 MB·B at K=2) and are more GPU-bound, so they lose the least from staying eager.
_GLQ_TRELLIS_CUDAGRAPH_MAX_B = int(os.environ.get("GLQ_TRELLIS_CUDAGRAPH_MAX_B", "256"))
_VitGraph = namedtuple("_VitGraph", "graph x_buf overlap_buf out_buf")


def _fused_step_fallback_allowed(capturing: bool) -> bool:
    """Whether viterbi's fused-step handler may run its eager fallback.

    Outside capture: yes — a Triton compile/launch failure must not kill a quantize, and the
    compiled update is bit-exact. Inside a CUDA-graph capture: no. The fallback would launch
    a kernel into a region that is already failing, so the capture handler would never see a
    clean error and the context would be poisoned twice. Re-raise instead and let the
    capture handler recover.
    """
    return not capturing


def _is_capturing() -> bool:
    """True while this thread's stream is capturing a CUDA graph."""
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:                            # noqa: BLE001 - no CUDA / old torch
        return False


def cuda_device_scope(device):
    """Make ``device`` current while capturing or quantizing for it, when it names one.

    CUDA streams, graph pools and kernel launches (Triton, the compiled Viterbi update, the
    FHT) follow the CURRENT device, not their tensors'. A thread quantizing for cuda:1 with
    cuda:0 current would capture and launch into cuda:0's stream. An unindexed ``"cuda"``
    already means the current device, so it changes nothing: one-device runs behave as
    before, including tests that pass ``"cuda"`` symbolically on a CPU-only host.
    """
    if not str(device).startswith("cuda"):
        return contextlib.nullcontext()
    d = device if isinstance(device, torch.device) else torch.device(device)
    if d.index is None:
        return contextlib.nullcontext()
    return torch.cuda.device(d)


def prewarm_codebook(codebook, T_dim, B, device, dtype=torch.float16):
    """Prewarm every RVQ stage of a GLQ codebook, for B rows of T_dim-long tiles.

    A 4 bpw run builds several codebooks (`rvq_stages`), and each carries its OWN graph
    cache, pool and lock — capture being process-global does not make them share state.
    Prewarming only the primary leaves the residual stages capturing inside the pool, which
    is the same failure with fewer occurrences.

    Both capture paths are covered: `prewarm_shape` for a B that fits one pair graph,
    `prewarm_chunks` for a wider B that `quantize_seq` chunks. Each returns at once for
    the other's case.

    Accepts a TrellisCodebook (wrapping `.cb`) or a bare bitshift_codebook, and is a no-op
    for codebooks that have no capture path at all (e8p / shell).
    """
    stages = getattr(codebook, "rvq_stages", None) or [codebook]
    for stage in stages:
        inner = getattr(stage, "cb", stage)
        for name in ("prewarm_shape", "prewarm_chunks"):
            fn = getattr(inner, name, None)
            if fn is not None:
                fn(T_dim, B, device=device, dtype=dtype)


def _recover_cuda_context() -> bool:
    """Bring the CUDA context back to a usable state after a failed graph capture.

    A capture that raises part-way leaves the context in an error state. Anything launched
    next — including the eager path the capture handler advertises as its fallback — fails
    with `device-side assert triggered`, several frames from the real cause. That is exactly
    how a 335 GiB quantize died: the warning said "using the per-pass path" and the next
    line was the assert.

    Synchronizing surfaces any deferred error here, where it can be attributed, instead of
    at the caller's first kernel. Returns True when the context looks usable.

    No CUDA (CPU-only box, or torch built without it) means nothing to recover: True, so the
    caller's error path does not itself fail.
    """
    if not torch.cuda.is_available():
        return True
    try:
        torch.cuda.synchronize()
        return True
    except Exception:                            # noqa: BLE001 - context is unusable
        return False


def _disable_cudagraph_capture(reason: str) -> None:
    """Stop attempting capture for the rest of the process.

    The per-shape None sentinel is not enough: a context that has already been poisoned once
    is not shape-specific, and retrying on the next shape risks compounding the failure.
    Costs speed on later shapes, which is the right trade against a crash.
    """
    global _GLQ_TRELLIS_CUDAGRAPH_ENABLED
    _GLQ_TRELLIS_CUDAGRAPH_ENABLED = False
    warnings.warn(
        f"trellis CUDA-graph capture disabled for this process after a failure: {reason}",
        RuntimeWarning, stacklevel=3)


def _trellis_cudagraph_on():
    return (_GLQ_TRELLIS_CUDAGRAPH_ENABLED
            and not os.environ.get("GLQ_TRELLIS_NO_CUDAGRAPH")
            and torch.cuda.is_available())


# Stage-6 fused Triton ACS step (glq/trellis_step_kernel.py): one kernel per Viterbi step
# instead of the two the compiled `update` produces. Bit-exact (torch.equal-gated); the
# compiled `update` remains the CPU / kill-switch / no-triton fallback.
_GLQ_TRELLIS_FUSED_STEP_ENABLED = True
_fused_step_mod = None                       # lazy import result: module or False

# Rows (16-row weight tiles) per Viterbi call. Each ACS step ping-pongs two (B, 2^L) fp32
# cost buffers, so the resident set is 512 KB·B at L=16 — and once it outgrows L2 the
# per-row cost jumps hard. Measured µs/row: a 48 MB-L2 L4 goes 359 (B=60) → 1185 (B=160),
# while a 128 MB-L2 RTX PRO 6000 stays flat at 72-75 from B=100 to B=192. The right width
# is therefore per-GPU, read from L2 at runtime, not a constant. Chunking is bit-exact —
# Viterbi rows never interact and pad columns are discarded — so this is purely a speed
# knob; override with GLQ_TRELLIS_CHUNK_B. Fraction is fitted to the two GPUs above.
_GLQ_TRELLIS_L2_FRACTION = 0.75
_chunk_b_cache = {}


def _fused_step_available():
    global _fused_step_mod
    if _fused_step_mod is None:
        try:
            from . import trellis_step_kernel as _tsk
            _fused_step_mod = _tsk if _tsk._HAS_TRITON else False
        except Exception:
            _fused_step_mod = False
    return _fused_step_mod is not False


def _fused_step_on():
    return (_GLQ_TRELLIS_FUSED_STEP_ENABLED
            and os.environ.get("GLQ_TRELLIS_FUSED_STEP", "1") != "0"
            and torch.cuda.is_available()
            and _fused_step_available())

# MMA-fragment intra-tile reorder (QTIP lib/algo/ldlq.py:10-13). Applied to the 256-element
# tile BEFORE trellis-quantizing (for_kernel) so decoded lanes land in tensor-core fragment
# order; INV restores natural (row-major 16×16) order for the reconstructed weight.
_PERMUTE = torch.arange(256).reshape(2, 8, 2, 4, 2).permute(1, 3, 2, 0, 4).flatten()
_INV_PERMUTE = torch.zeros(256, dtype=torch.int64)
_INV_PERMUTE[_PERMUTE] = torch.arange(256)


# ---------------------------------------------------------------------------
# lookup-free decode helpers (3inst / 1mad / 2mad) — QTIP bitshift.py
# ---------------------------------------------------------------------------
def decode_1mad(x):
    x = x.to(torch.int64) & ((1 << 32) - 1)
    x = (x * 34038481 + 76625530) & ((1 << 32) - 1)
    y = (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + ((x >> 24) & 255) - 510
    return (y.to(torch.float32)) / 147.800537109375


def decode_2mad(x):
    x = x.to(torch.int64) & ((1 << 32) - 1)
    x = (x * 264435761 + 1013904223) & ((1 << 32) - 1)
    x = (((x * 1664525) >> 32) + x) & ((1 << 32) - 1)
    y = (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + ((x >> 24) & 255) - 510
    return (y.to(torch.float32)) / 147.800537109375


def decode_3inst(x):

    def bfe16_to_fp16(v):
        v[torch.where(v >= 2 ** 15)] -= 2 ** 16
        return torch.tensor(v.to(torch.int16).numpy().view(np.float16))

    a, b, fpmask = 89226354, 64248484, 996162400
    x = x.to(torch.int64) & ((1 << 32) - 1)
    x = x * a + b
    mask = (1 << 15) + ((1 << 12) - 1)
    mask = (mask << 16) + mask
    res = (mask & x) ^ fpmask
    return (bfe16_to_fp16(res >> 16) + bfe16_to_fp16(res & ((1 << 16) - 1))).float()


def quantlut_sym(tlut, L, nbits):
    with torch.no_grad():
        lut = torch.arange(1 << L, device=tlut.device)
        lut = (lut + 1) * lut
        sflp = 1 - ((lut >> 15) & 1) * 2
        lut = (lut >> (16 - nbits - 1)) & ((1 << nbits) - 1)
    lut = tlut[lut]
    lut[:, 0] = lut[:, 0] * sflp
    return lut


def _make_hyb_tlut(tlut_bits=9, seed=0):
    """kmeans-fit the HYB (V=2) tunable LUT on 2-D Gaussian samples (encoder-only).

    Deterministic given ``seed``; ALL layers share one tlut, which is stored in the
    checkpoint so the decoder never needs scipy/kmeans. Mirrors QTIP's quantlut_sym init.
    """
    import scipy.cluster.vq  # lazy — encode-time only

    torch.manual_seed(seed)
    init = torch.randn(2 ** tlut_bits, 2)
    data = torch.randn(1 << 20, 2)
    centroids = torch.tensor(scipy.cluster.vq.kmeans(data.numpy(), init.numpy())[0])
    return (centroids / centroids.std(unbiased=False)) * 0.9682458365518543


# ---------------------------------------------------------------------------
# bitshift trellis codebook (QTIP bitshift.py, tqdm/train paths stripped)
# ---------------------------------------------------------------------------
def unpack_trellis_windowed(packed, T, L, K, V):
    """Decode packed tail-biting states without needing a codebook instance.

    The one implementation of the sliding window; ``bitshift_codebook.unpack_trellis``
    delegates here, and the embedding decode path (which must be expressible as a torch
    custom op, so it cannot hold a codebook object) calls it directly. Kept in one place
    because two copies of a bit-layout routine drift silently.
    """
    p = packed.view(torch.uint16).to(torch.int32)
    uint_mask = (2 ** torch.arange(16, dtype=torch.int32, device=p.device)).flip(0)
    bf = (p.unsqueeze(-1) & uint_mask) > 0
    pad_amt = math.ceil(T * K / 16) * 16 - T * K
    bf = bf.reshape(p.shape[0], T * K + pad_amt)[:, :T * K]
    # Tail-biting wrap: the last windows run off the end and read the opening bits.
    bf = torch.cat([bf, bf[:, :L - K * V]], dim=-1)
    L_mask = (2 ** torch.arange(L, dtype=torch.int32, device=p.device)).flip(0)
    win = bf.unfold(1, L, K * V)[:, :T // V, :]
    return (win.int() * L_mask).sum(dim=-1)


class bitshift_codebook(nn.Module):

    def __init__(self, L=16, K=2, V=2, tlut_bits=9, decode_mode="quantlut_sym", tlut=None):
        super().__init__()
        self.idx_dtype = torch.int32
        # K*V is the bits consumed per trellis STEP; L is the shift-register width. At
        # K*V == L every state reaches every state (the trellis degenerates to memoryless)
        # AND `pack_trellis`'s `bf[:, :-(L - K*V)]` slices to empty, silently producing
        # zero-length packed rows. Above L the shifts are negative. Fail loudly instead.
        if K * V >= L:
            raise ValueError(
                f"trellis needs K*V < L: got K={K}, V={V} (K*V={K * V}) with L={L}. "
                f"At K*V == L the trellis is degenerate and the bit-packing slices to empty.")
        self.L, self.K, self.V = L, K, V
        self.tlut_bits, self.decode_mode = tlut_bits, decode_mode

        if decode_mode == "3inst":
            assert V == 1
            self.register_buffer("lut", decode_3inst(torch.arange(2 ** L)).unsqueeze(0))
            self.tlut = None
        elif decode_mode == "1mad":
            assert V == 1
            self.register_buffer("lut", decode_1mad(torch.arange(2 ** L)).unsqueeze(0))
            self.tlut = None
        elif decode_mode == "2mad":
            assert V == 1
            self.register_buffer("lut", decode_2mad(torch.arange(2 ** L)).unsqueeze(0))
            self.tlut = None
        elif decode_mode == "quantlut_sym":
            assert V == 2 and tlut_bits > 0
            if tlut is None:
                tlut = _make_hyb_tlut(tlut_bits)              # encoder: fit once
            self.register_buffer("tlut", tlut.float())
            self.register_buffer("lut", quantlut_sym(self.tlut, L, tlut_bits).T.contiguous())
        else:
            raise ValueError(decode_mode)

        self.fakeinf = torch.tensor(torch.inf)
        self.register_buffer("sumdelta", (torch.arange(2 ** (K * V)) << (L - K * V)).view(1, 1, -1))
        self.register_buffer("state", torch.arange(2 ** L).unsqueeze(0))
        self.register_buffer(
            "state_cand",
            (self.state >> (K * V))[0, ::2 ** (K * V)].unsqueeze(-1) + self.sumdelta)
        self.register_buffer("recons_state", self.recons(self.state))
        # arange(2^KV) for the overlap tail-biting mask, as a device BUFFER — the original
        # `torch.arange(...).to(X.device)` is a CPU→CUDA copy, which is ILLEGAL during CUDA-graph
        # capture and silently forced the overlap pass onto the eager fallback.
        self.register_buffer("_kv_arange", torch.arange(2 ** (K * V)).view(1, 1, -1))
        # arange(2^(L-KV)) row vector for the view-min ACS: predecessor state =
        # _prev_base[j] + argmin_k << (L-KV) — the closed form of the state_cand gather.
        self.register_buffer("_prev_base", torch.arange(2 ** (L - K * V)).view(1, -1))

        # Viterbi CUDA-graph cache: (T, B, has_overlap) -> _VitGraph. Plain attrs (NOT buffers)
        # so `.to(device)` never touches them. Lazily populated on first CUDA `quantize_seq`.
        # The lock is REQUIRED: MoE experts quantize on a ThreadPoolExecutor sharing this one
        # codebook instance, and CUDA-graph capture is process-global/exclusive — concurrent
        # captures (or replays racing on the shared static buffers) would corrupt/abort.
        self._vit_graphs = {}
        self._vit_graph_pool = None
        self._vit_lock = threading.Lock()

    def recons(self, encoded):
        return self.lut[:, encoded.int().to(self.lut.device)].to(encoded.device)

    @torch.compile
    def update(self, cost, thing, out_row):
        # ACS in closed form. The candidate predecessors of new-state group j (= s >> KV)
        # are exactly {j + k·2^(L-KV), k ∈ [0, 2^KV)} (see state_cand's construction), so the
        # original expand+gather over state_cand is a strided VIEW of cost: cand_cost[b,j,k]
        # == cost.view(B, 2^KV, 2^(L-KV))[b,k,j]. min over k keeps the identical ascending-k
        # candidate order (same tie-break as the gathered min) — bit-exact, but coalesced and
        # with zero index-tensor traffic. prev_state = j + argmin_k·2^(L-KV), arithmetically.
        state_err = (self.recons_state - thing.unsqueeze(-1)).square().sum(dim=0)
        best = cost.view(len(cost), 2 ** (self.K * self.V), -1).min(dim=1)
        cost = state_err + best.values.unsqueeze(-1).expand(
            -1, -1, 2 ** (self.K * self.V)).reshape(state_err.shape)
        # int32: states < 2^16 always fit; halves the from_state stream (the largest pure-DRAM
        # write in the loop) and the traceback's gather-source reads. Cast fuses into the
        # reduction epilogue under inductor.
        # Written straight into the caller's from_state row (functionalized mutation → the
        # store fuses into the reduction epilogue; a separate return would cost an extra
        # copy kernel per step). Every from_state[i] slice has identical shape/stride, so
        # this compiles ONCE, exactly like the X[i*V:(i+1)*V] input slices.
        out_row.copy_((self._prev_base
                       + (best.indices << (self.L - self.K * self.V))).to(torch.int32))
        return cost

    def viterbi(self, X, overlap=None):
        T, B = X.shape
        assert T % self.V == 0
        cost = (self.recons_state - X[:self.V].unsqueeze(-1)).square().sum(dim=0)
        if overlap is not None:
            mask = torch.ones(B, 2 ** self.L, device=X.device) * self.fakeinf
            allow = (overlap << (self.K * self.V)).unsqueeze(-1) + self._kv_arange
            mask.scatter_(1, allow[0], 0)
            cost = torch.min(cost + mask, self.fakeinf)
        # empty, NOT zeros: rows 1..T//V-1 are fully overwritten by the forward loop before
        # the traceback reads them, and row 0 is never read — the (T//V, B, 2^(L-KV)) fill
        # was pure dead work (380 µs/call, 5.8% of quantize GPU time at int64).
        from_state = torch.empty(T // self.V, B, 2 ** (self.L - self.K * self.V),
                                 dtype=torch.int32, device=self.state.device)
        use_fused = X.is_cuda and _fused_step_on()
        for i in range(1, T // self.V):
            if use_fused:
                try:
                    cost = _fused_step_mod.fused_update(
                        self, cost, X[i * self.V:(i + 1) * self.V], from_state[i])
                    continue
                except Exception as e:
                    # Loud, process-wide fallback (mirrors the graph-capture sentinel):
                    # a Triton compile/launch failure must not kill quantization — the
                    # compiled update is bit-exact. Nothing was written for this step
                    # (the failure precedes the kernel's stores), so redoing it is safe.
                    #
                    # EXCEPT while capturing a CUDA graph: launching the fallback into a
                    # region that is already failing poisons the context a second time and
                    # denies the capture handler a clean error. Re-raise; it recovers.
                    if not _fused_step_fallback_allowed(_is_capturing()):
                        raise
                    global _GLQ_TRELLIS_FUSED_STEP_ENABLED
                    _GLQ_TRELLIS_FUSED_STEP_ENABLED = False
                    use_fused = False
                    warnings.warn(
                        f"fused trellis ACS step failed; falling back to the compiled "
                        f"update for this process. {type(e).__name__}: {e}",
                        RuntimeWarning, stacklevel=2)
            cost = self.update(cost, X[i * self.V:(i + 1) * self.V], from_state[i])
        if overlap is not None:
            mask = torch.ones(B, 2 ** self.L, device=X.device) * self.fakeinf
            allow = (overlap.unsqueeze(-1) + self.sumdelta.unsqueeze(0))
            mask.scatter_(1, allow[0, 0], 0)
            cost = torch.min(cost + mask, self.fakeinf)
        final_state = torch.empty(T // self.V, B, dtype=self.idx_dtype, device=X.device)
        final_state[T // self.V - 1] = torch.argmin(cost, dim=-1)
        for i in range(T // self.V - 1, 0, -1):
            self._tb_step(from_state[i], final_state[i], final_state[i - 1])
        return final_state

    @torch.compile
    def _tb_step(self, from_row, fs_i, fs_out):
        # One fused kernel per traceback step (was 3: int64 cast+shift, gather, row copy).
        # Identical ops in identical order to the original eager body — bit-exact; the
        # 255-step sequential chain itself is inherent to the trellis.
        fs_out.copy_(torch.gather(
            from_row, -1,
            (fs_i.to(torch.int64).unsqueeze(-1)) >> (self.K * self.V))[..., 0])

    # -- CUDA-graph capture of `viterbi` (see module header) ------------------
    @torch.no_grad()
    def _capture_viterbi(self, X, overlap, warmup_iters=3):
        """Warm (compile `update` + prime allocator) on a side stream, then capture the whole
        `viterbi` into the shared graph pool. Returns a _VitGraph with the static I/O buffers."""
        if self._vit_graph_pool is None:
            self._vit_graph_pool = torch.cuda.graph_pool_handle()
        x_buf = torch.empty_like(X)
        overlap_buf = torch.empty_like(overlap) if overlap is not None else None
        x_buf.copy_(X)
        if overlap_buf is not None:
            overlap_buf.copy_(overlap)
        # Side-stream warmup: the FIRST call compiles @torch.compile(update) for this B and
        # primes the caching allocator; capture-during-compile would be illegal.
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(warmup_iters):
                self.viterbi(x_buf, overlap_buf)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._vit_graph_pool,
                              stream=self._capture_stream(X.device)):
            out_buf = self.viterbi(x_buf, overlap_buf)
        return _VitGraph(graph, x_buf, overlap_buf, out_buf)

    def _capture_stream(self, device):
        """This codebook's capture stream, on its own device.

        `torch.cuda.graph` otherwise captures on one class-wide stream, created on whichever
        device captured first. A second card then captured on the first card's stream, so the
        caching allocator saw no capture on its own device and called cudaMalloc mid-capture:
        CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED from cuMemAlloc_v2, measured on cuda:1 after
        cuda:0. One stream per codebook keeps every graph sharing its pool on one stream, as
        the class-wide one did on a single card.
        """
        s = getattr(self, "_vit_capture_stream", None)
        if s is None or s.device != device:
            s = self._vit_capture_stream = torch.cuda.Stream(device=device)
        return s

    @torch.no_grad()
    def _viterbi_graphed(self, X, overlap=None):
        """Replay a cached CUDA graph of `viterbi` (lazy-capture on miss). Bit-exact to eager.

        The whole capture + copy-in → replay → clone-out is under `_vit_lock`: capture is
        process-global/exclusive (a sibling MoE-expert thread launching any kernel mid-capture
        would corrupt it), and the static x_buf/out_buf are shared across chunks/threads. The
        `.clone()` (enqueued inside the lock) reads this replay's result before the next
        copy-in can overwrite `out_buf`. The lock cost is ~nil — the ThreadPool only existed to
        overlap host dispatch, which the graph has already collapsed to one launch."""
        key = (int(X.shape[0]), int(X.shape[1]), overlap is not None)  # (T, B, has_overlap)
        with self._vit_lock:
            if not _GLQ_TRELLIS_CUDAGRAPH_ENABLED:   # see _pair_graphed
                return self.viterbi(X, overlap)
            if key not in self._vit_graphs:
                try:
                    self._vit_graphs[key] = self._capture_viterbi(X, overlap)
                except Exception as e:
                    # WARN rather than fail silently — a silent global disable previously hid
                    # a real capture bug. But the eager fallback promised here can only run if
                    # the context survived the failed capture, so recover first and drop the
                    # shared pool (the pair path uses it too).
                    self._vit_graph_pool = None
                    self._vit_graphs[key] = None
                    if not _recover_cuda_context():
                        raise RuntimeError(
                            f"trellis Viterbi CUDA-graph capture failed for {key} and the CUDA "
                            f"context could not be recovered, so the eager fallback cannot "
                            f"run. Re-run with GLQ_TRELLIS_NO_CUDAGRAPH=1. "
                            f"Original error: {type(e).__name__}: {e}") from e
                    warnings.warn(
                        f"trellis Viterbi CUDA-graph capture failed for {key}; using eager for "
                        f"this shape. {type(e).__name__}: {e}", RuntimeWarning, stacklevel=2)
                    _disable_cudagraph_capture(f"viterbi capture {key}")
            entry = self._vit_graphs[key]
            if entry is None:                      # capture failed for this shape → eager
                return self.viterbi(X, overlap)
            entry.x_buf.copy_(X)
            if entry.overlap_buf is not None:
                entry.overlap_buf.copy_(overlap)
            entry.graph.replay()
            return entry.out_buf.clone()

    # -- one graph per tail-biting PAIR (single-chunk shapes) ------------------
    def _pair_body(self, x_buf):
        """Both tail-biting passes + the overlap derivation, as one replayable region.
        Single-chunk `quantize_seq` is an exact reshape identity around `viterbi`, so this
        equals the two-`quantize_seq` path bit-for-bit; the `>>` runs on-device (int32)."""
        T = x_buf.shape[0]
        roll_X = torch.roll(x_buf, T // (2 * self.V) * self.V, 0)
        s1 = self.viterbi(roll_X, None)
        overlap = s1[T // (2 * self.V)] >> (self.K * self.V)
        return self.viterbi(x_buf, overlap)

    @torch.no_grad()
    def _capture_pair(self, X, warmup_iters=3):
        if self._vit_graph_pool is None:
            self._vit_graph_pool = torch.cuda.graph_pool_handle()
        x_buf = torch.empty_like(X)
        x_buf.copy_(X)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(warmup_iters):
                self._pair_body(x_buf)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._vit_graph_pool,
                              stream=self._capture_stream(X.device)):
            out_buf = self._pair_body(x_buf)
        return _VitGraph(graph, x_buf, None, out_buf)

    @torch.no_grad()
    def prewarm_shape(self, T_dim, B, device, dtype=torch.float16):
        """Capture the pair graph for (T_dim, B) now, single-threaded.

        CUDA-graph capture is process-global and exclusive: a kernel launched by any other
        thread while a capture is in flight invalidates it
        (`cudaErrorStreamCaptureInvalidated`). `_vit_lock` serialises threads entering
        `_pair_graphed`, but the MoE expert pool's other workers are inside
        `quantize_layer_e8_shell_rht` running RHT/LDLQ kernels and hold no lock — which is
        exactly how a 1024-expert layer killed capture on the first expert.

        Every expert in a group is identically shaped, so one capture here serves all of
        them and the pool only ever REPLAYS. Replay under concurrency is safe, and is what
        `_vit_lock` genuinely suffices for.

        The gate is deliberately the same expression `quantize` applies before calling
        `_pair_graphed`: prewarming a shape the lazy path would reject holds a graph nothing
        replays, and skipping one it accepts leaves that shape capturing inside the pool —
        the bug this exists to remove.
        """
        # Normalize: callers pass "cuda", torch.device("cuda") or a tensor's .device, and
        # `getattr(device, "type", None)` silently returns None for the string form — which
        # made prewarm a no-op that looked like it had run.
        device = torch.device(device) if not isinstance(device, torch.device) else device
        if device.type != "cuda" or not _trellis_cudagraph_on():
            return
        if B > min(self._chunk_b(device), _GLQ_TRELLIS_CUDAGRAPH_MAX_B):
            return
        key = ("pair", int(T_dim), int(B))
        with self._vit_lock:
            if key in self._vit_graphs:
                return
            try:
                with cuda_device_scope(device):
                    X = torch.empty(int(T_dim), int(B), device=device, dtype=dtype)
                    self._vit_graphs[key] = self._capture_pair(X)
            except Exception as e:                       # noqa: BLE001
                # Identical recovery to the lazy path: a failed capture poisons the context,
                # so the pool must not be handed a half-broken one.
                self._vit_graph_pool = None
                self._vit_graphs[key] = None
                if not _recover_cuda_context():
                    raise RuntimeError(
                        f"trellis prewarm capture failed for {key} and the CUDA context "
                        f"could not be recovered. Re-run with GLQ_TRELLIS_NO_CUDAGRAPH=1. "
                        f"Original error: {type(e).__name__}: {e}") from e
                warnings.warn(
                    f"trellis prewarm capture failed for {key}; quantization continues on "
                    f"the per-pass path. {type(e).__name__}: {e}",
                    RuntimeWarning, stacklevel=2)
                _disable_cudagraph_capture(f"prewarm {key}")

    @torch.no_grad()
    def prewarm_chunks(self, T_dim, NO, device, dtype=torch.float16):
        """Capture the per-chunk Viterbi graphs `quantize_seq` replays for NO rows, now,
        single-threaded.

        `prewarm_shape`'s counterpart for an NO too wide for one pair graph. That takes the
        two-pass path, where `quantize_seq` splits the rows into chunks and
        `_viterbi_graphed` used to capture each chunk shape lazily, inside the expert pool.
        GLM-5.3's 4096-row experts are this case: 256 tiles against a `_chunk_b` of 192 on
        an RTX PRO 6000, so two chunks of 128. With experts spread over several GPUs, a
        capture there is also exposed to the other cards' workers.

        The gate, the chunk width and the keys come from the expressions `quantize`,
        `quantize_seq` and `_viterbi_graphed` use, so the pool only replays.
        """
        device = torch.device(device) if not isinstance(device, torch.device) else device
        if device.type != "cuda" or not _trellis_cudagraph_on():
            return
        if NO <= min(self._chunk_b(device, T=T_dim), _GLQ_TRELLIS_CUDAGRAPH_MAX_B):
            return                                   # one pair graph: prewarm_shape's case
        _, bs = self._chunk_plan(NO, T_dim, device)
        if bs > _GLQ_TRELLIS_CUDAGRAPH_MAX_B:
            return                                   # quantize_seq runs these chunks eager
        for has_overlap in (False, True):
            key = (int(T_dim), int(bs), has_overlap)
            with self._vit_lock:
                if key in self._vit_graphs:
                    continue
                try:
                    with cuda_device_scope(device):
                        X = torch.zeros(int(T_dim), int(bs), device=device, dtype=dtype)
                        overlap = (torch.zeros(int(bs), device=device, dtype=self.idx_dtype)
                                   if has_overlap else None)
                        self._vit_graphs[key] = self._capture_viterbi(X, overlap)
                except Exception as e:                       # noqa: BLE001
                    # The same recovery as the lazy path and prewarm_shape.
                    self._vit_graph_pool = None
                    self._vit_graphs[key] = None
                    if not _recover_cuda_context():
                        raise RuntimeError(
                            f"trellis prewarm capture failed for {key} and the CUDA context "
                            f"could not be recovered. Re-run with GLQ_TRELLIS_NO_CUDAGRAPH=1. "
                            f"Original error: {type(e).__name__}: {e}") from e
                    warnings.warn(
                        f"trellis prewarm capture failed for {key}; quantization continues "
                        f"eager. {type(e).__name__}: {e}", RuntimeWarning, stacklevel=2)
                    _disable_cudagraph_capture(f"prewarm {key}")
                    return

    @torch.no_grad()
    def _pair_graphed(self, X):
        """Replay the pair graph for (T, NO) single-chunk quantizes; None on capture failure
        (caller falls back to the classic two-`quantize_seq` path). Locking as in
        `_viterbi_graphed` — capture is process-global and the static buffers are shared."""
        key = ("pair", int(X.shape[0]), int(X.shape[1]))
        with self._vit_lock:
            # A previous failure disables capture process-wide; honour that here, not only
            # at the call site, or the next shape attempts capture on a context that has
            # already proven unable to support it.
            if not _GLQ_TRELLIS_CUDAGRAPH_ENABLED:
                return None
            if key not in self._vit_graphs:
                try:
                    self._vit_graphs[key] = self._capture_pair(X)
                except Exception as e:
                    # Drop the shared pool: both capture paths use it, so one poisoned by
                    # this failure would taint the other.
                    self._vit_graph_pool = None
                    self._vit_graphs[key] = None
                    if not _recover_cuda_context():
                        raise RuntimeError(
                            f"trellis pair CUDA-graph capture failed for {key} and the CUDA "
                            f"context could not be recovered, so the per-pass fallback "
                            f"cannot run. Re-run with GLQ_TRELLIS_NO_CUDAGRAPH=1. "
                            f"Original error: {type(e).__name__}: {e}") from e
                    warnings.warn(
                        f"trellis pair CUDA-graph capture failed for {key}; using the "
                        f"per-pass path. {type(e).__name__}: {e}", RuntimeWarning,
                        stacklevel=2)
                    _disable_cudagraph_capture(f"pair capture {key}")
            entry = self._vit_graphs[key]
            if entry is None:
                return None
            entry.x_buf.copy_(X)
            entry.graph.replay()
            return entry.out_buf.clone()

    def free_viterbi_graphs(self):
        """Release captured Viterbi graphs + their pool (call after quantization to reclaim VRAM)."""
        self._vit_graphs.clear()
        self._vit_graph_pool = None

    def _chunk_b(self, device, T=None):
        """Viterbi rows per call on this device: the largest B whose cost ping-pong still
        sits in L2, floored at 16 and capped at the historical 2^(24-L).

        ``T`` (the sequence length) additionally caps B, because ``viterbi`` allocates::

            from_state = empty(T // V, B, 2 ** (L - K*V))

        which the L2 heuristic above does not model — it sizes B from the *cost* ping-pong
        alone. For the 16x16 weight tiles this codebook was built for (T=256) that is
        harmless, but an embedding row is the whole table width: gemma-4's PLE is 8960 wide,
        and at the L2-derived B=144 that single allocation is 8960*144*4096*4 = **19.7 GiB**,
        which OOMs a 46 GB card. Measured exactly that on an L40S.

        The cap is deliberately derived from T and fixed constants, never from free memory:
        a B that moved with machine state would make the encoded checkpoint move with it too,
        and byte-identical encoding is a hard requirement. For T=256 the cap does not bind,
        so the shipped weight path is unchanged.
        """
        env = os.environ.get("GLQ_TRELLIS_CHUNK_B")
        if env:
            return max(1, int(env))
        hard_cap = 2 ** (24 - self.L)
        if getattr(device, "type", None) != "cuda":
            return self._cap_b_for_T(hard_cap, T, device)
        idx = torch.cuda.current_device() if device.index is None else device.index
        key = (idx, self.L)
        if key not in _chunk_b_cache:
            try:
                l2 = int(getattr(torch.cuda.get_device_properties(idx), "L2_cache_size", 0))
            except Exception:
                l2 = 0
            if l2 > 0:
                per_row = 2 * 4 * (2 ** self.L)          # cost + cost_new, fp32
                b = int(_GLQ_TRELLIS_L2_FRACTION * l2 / per_row) // 16 * 16
                _chunk_b_cache[key] = max(16, min(hard_cap, b))
            else:                                        # unknown L2 → historical behaviour
                _chunk_b_cache[key] = hard_cap
        return self._cap_b_for_T(_chunk_b_cache[key], T, device)

    #: Fallback ceiling on the single ``from_state`` allocation, used when the device's
    #: capacity is unknown (CPU, or a driver that will not report it).
    _STATE_BUDGET_BYTES = 2 << 30

    #: Share of a GPU's TOTAL memory `from_state` may take. Total, not free: total is a
    #: property of the card, so the chunk size is reproducible on the same hardware, whereas
    #: free memory moves with whatever else is resident.
    _STATE_BUDGET_FRACTION = 0.25

    def _state_budget(self, device):
        try:
            if getattr(device, "type", None) == "cuda" or str(device).startswith("cuda"):
                idx = torch.cuda.current_device()
                total = torch.cuda.get_device_properties(idx).total_memory
                return max(self._STATE_BUDGET_BYTES,
                           int(total * self._STATE_BUDGET_FRACTION))
        except Exception:                                    # noqa: BLE001
            pass
        return self._STATE_BUDGET_BYTES

    def _cap_b_for_T(self, b, T, device=None):
        """Cap B so ``from_state`` fits the budget.

        Safe to size generously: B is **output-invariant**. ``quantize_seq`` chunks over NO,
        and those are independent tail-biting sequences, so a row's Viterbi cannot depend on
        its batch-mates — verified by encoding the same table at B in {96, 48, 16, 7, 1} and
        getting identical state, packed bytes and W_hat. Time, though, is inversely
        proportional to B: the work is (rows/B) sequential Viterbi calls of T steps each, so
        an over-tight cap costs directly. A 2 GiB budget on a 44 GiB card left B=14 for a
        8960-wide table and made the step take tens of minutes.

        The cap only ever LOWERS B, and only when the budget actually binds — which for a
        256-element weight tile it does not. That matters beyond tidiness: B straddles the
        CUDA-graph threshold (graphed at or below it, eager above), so clamping weight-path B
        would silently move the shipped encode between two different code paths. It must be
        free to stay where it is.
        """
        if T is None:
            return b
        per_row = (T // self.V) * 2 ** (self.L - self.K * self.V) * 4
        capped = self._state_budget(device) // max(1, per_row)
        return max(1, min(b, capped))

    def _chunk_plan(self, NO, T, device):
        """``(nchunks, bs)`` for `quantize_seq` over NO rows of length T on ``device``.

        Balanced chunks: take the fewest chunks that respect the device width, then even
        them out. Rounding NO up to a multiple of the width instead would process 288 rows
        for a 160-row layer at width 144 — slower than not chunking at all. Shared with
        `prewarm_chunks`, which captures the graphs these chunks replay.
        """
        cap = min(self._chunk_b(device, T=T), NO)
        nchunks = math.ceil(NO / cap)
        return nchunks, math.ceil(NO / nchunks)

    def quantize_seq(self, X, overlap=None):
        T, NO = X.shape
        nchunks, bs = self._chunk_plan(NO, T, X.device)
        pad_amt = nchunks * bs - NO
        X = torch.nn.functional.pad(X, (0, pad_amt))
        T, N = X.shape
        X = X.reshape(T, N // bs, bs).transpose(0, 1).contiguous()
        if overlap is not None:
            overlap = torch.nn.functional.pad(overlap, (0, pad_amt)).reshape(N // bs, bs)
        Qidxs = torch.zeros(N // bs, T // self.V, bs, dtype=self.idx_dtype, device=X.device)
        # CUDA-graph the per-chunk Viterbi when on-device; CPU/kill-switch/oversize B use eager.
        use_graph = (X.is_cuda and _trellis_cudagraph_on() and bs <= _GLQ_TRELLIS_CUDAGRAPH_MAX_B)
        _vit = self._viterbi_graphed if use_graph else self.viterbi
        for i in range(len(X)):
            Qidxs[i] = _vit(X[i], overlap=None if overlap is None else overlap[i])
        return Qidxs.transpose(0, 1).reshape(T // self.V, N)[:, :NO]

    def quantize(self, X):
        X = X.T.contiguous().to(torch.float16)
        T, NO = X.shape
        # Single-chunk shapes take ONE graph per tail-biting pair: both Viterbi passes plus
        # the overlap shift replay as a single launch (halves graph launches + Python/copy/
        # clone round-trips per quantize). Multi-chunk / CPU / kill-switch keep the classic
        # per-pass path below; so does a failed pair capture (None from _pair_graphed).
        state = None
        if (X.is_cuda and _trellis_cudagraph_on()
                and NO <= min(self._chunk_b(X.device, T=T),
                              _GLQ_TRELLIS_CUDAGRAPH_MAX_B)):
            state = self._pair_graphed(X)
        if state is None:
            roll_X = torch.roll(X, T // (2 * self.V) * self.V, 0)
            state = self.quantize_seq(roll_X, overlap=None)
            overlap = state[T // (2 * self.V)] >> self.K * self.V
            state = self.quantize_seq(X, overlap=overlap)
        hatX = self.recons(state).transpose(0, 1).reshape(X.shape)
        return hatX.T.contiguous().to(X.device), state.T.contiguous().to(X.device)

    def pack_trellis(self, trellis):
        """(B, T//V) int trellis states → (B, ceil(T*K/16)) int16 (tail-biting, MSB-first)."""
        B, T = trellis.shape
        bf = torch.zeros(B, T * self.K * self.V + self.L - self.K * self.V,
                         dtype=bool, device=trellis.device)
        bf[:, :self.L] = (trellis[:, 0].unsqueeze(-1) & (2 ** torch.arange(
            self.L, device=trellis.device).flip(dims=(-1,))).unsqueeze(0)) > 0
        K_mask = 2 ** torch.arange(self.K * self.V, device=trellis.device).flip(dims=(-1,)).unsqueeze(0)
        for i in range(1, T):
            assert ((trellis[:, i - 1] & ((1 << (self.L - self.K * self.V)) - 1)) ==
                    (trellis[:, i] >> (self.K * self.V))).all()
            bf[:, (self.L + (i - 1) * self.K * self.V):(self.L + i * self.K * self.V)] = (
                (trellis[:, i] & ((1 << (self.K * self.V)) - 1)).unsqueeze(-1) & K_mask) > 0
        bf = bf[:, :-(self.L - self.K * self.V)]
        pad_amt = math.ceil(T * self.K * self.V / 16) * 16 - T * self.K * self.V
        bf = torch.nn.functional.pad(bf, (0, pad_amt)).reshape(
            -1, (T * self.K * self.V + pad_amt) // 16, 16)
        uint_mask = (2 ** torch.arange(16, dtype=torch.int32, device=bf.device)).flip(
            dims=(-1,)).unsqueeze(0).unsqueeze(0)
        return (bf.to(torch.int32) * uint_mask).sum(dim=-1).to(torch.uint16).view(torch.int16)

    def unpack_trellis(self, packed, T):
        """Inverse of ``pack_trellis``: (B, ceil(T*K/16)) int16 → (B, T//V) int trellis.

        The defining recurrence looks sequential::

            trellis[:, i] = ((trellis[:, i-1] << K*V) & (2**L - 1))
                            + bits[L + (i-1)*K*V : L + i*K*V]

        but ``<< K*V`` masked to L bits is a shift register: it discards the top K*V bits
        and admits K*V fresh ones. By induction ``trellis[:, i]`` is just the L-wide window
        of the (tail-biting) bitstream at offset ``i*K*V``, so every step is independent and
        the whole thing is one strided ``unfold``.

        Worth the rewrite because embedding decode puts this on the per-token path, where
        the loop form is launch-bound rather than work-bound: measured on an RTX PRO 6000
        at T=160, it cost ~8.1 ms at *any* batch size (160 tiny kernels) against 0.11 ms
        here — 74x at B=8, 47x at B=4096. ``tests/test_trellis_storage.py`` pins the output
        against the sequential form verbatim, and asserts the op count no longer grows
        with T.
        """
        return unpack_trellis_windowed(packed, T, self.L, self.K, self.V)


# ---------------------------------------------------------------------------
# GLQ-facing codebook wrapper (duck-typed like E8ShellCodebook: codesz, quantize)
# ---------------------------------------------------------------------------
class TrellisCodebook:
    """GLQ-duck-typed (codesz=16) wrapper around QTIP's bitshift trellis codebook.

    Encoder (``tlut=None``, HYB): kmeans-fits the tlut once. Decoder (``tlut`` given):
    reconstructs the codebook deterministically from the stored tlut — no scipy/kmeans.
    """

    is_trellis = True

    def __init__(self, variant="hyb", K=2, device="cpu", tlut=None):
        if variant == "3inst":
            self.cb = bitshift_codebook(L=16, K=K, V=1, tlut_bits=0, decode_mode="3inst")
        elif variant == "hyb":
            self.cb = bitshift_codebook(L=16, K=K, V=2, tlut_bits=9,
                                        decode_mode="quantlut_sym", tlut=tlut)
        else:
            raise ValueError(variant)
        self.cb = self.cb.to(device)
        self.cb.fakeinf = self.cb.fakeinf.to(device)   # plain attr, not moved by .to()
        self.variant = variant
        self.K, self.V, self.L = K, self.cb.V, self.cb.L
        self.tlut_bits = self.cb.tlut_bits
        self.tlut = self.cb.tlut                        # (2**tlut_bits, V) fp32, or None
        # Both variants ship in the kernel (for_kernel/MMA-fragment) storage layout: HYB decodes
        # on the tlut CUDA kernels, 3inst on the lookup-free <R, IS_3INST=true> kernels
        # (glq_trellis.cu). Checkpoints stamp `trellis_layout: "kernel"` in config.json; the
        # loader refuses natural-layout 3inst checkpoints from before this flip (they must be
        # re-quantized — a kernel-layout decoder would silently scramble them).
        self.has_kernel = variant in ("hyb", "3inst")
        self.codesz = TD
        self.device = device
        # QTIP scale: Wr /= rms(Wr)/(rms(lut)*0.9)  ⇔  GLQ Wscale = rms(W)*opt_scale
        self.opt_scale = 1.0 / (self.cb.lut.double().square().mean().sqrt().item() * 0.9)

    def quantize_tiles(self, tiles):
        """(B, 256) fp32 tiles → (hatX (B,256), state (B, 256//V)). No permute."""
        return self.cb.quantize(tiles)

    def recons(self, state):
        return self.cb.recons(state)

    def pack_trellis(self, state):
        return self.cb.pack_trellis(state)

    def unpack_trellis(self, packed, T):
        return self.cb.unpack_trellis(packed, T)


def replicate_trellis_codebook(codebook, device):
    """The same trellis codebook on another device, for quantizing experts there.

    Every RVQ stage is rebuilt on ``device`` from the original's variant, K and tlut, so a
    HYB codebook never refits its k-means tlut. Each copy has its own Viterbi graph cache,
    pool and lock: the lock serialises one card's workers, and one card must not wait on
    another's. A copy whose buffers differ from the original's is refused, because the
    checkpoint must not depend on which card encoded an expert.
    """
    stages = list(getattr(codebook, "rvq_stages", None) or [codebook])
    copies = [TrellisCodebook(variant=s.variant, K=s.K, device=device, tlut=s.tlut)
              for s in stages]
    for src, dst in zip(stages, copies):
        _check_replica(src, dst)
    copies[0].rvq_stages = copies
    return copies[0]


_STAGE_CACHE_LOCK = threading.Lock()


def trellis_stage_codebooks(codebook, bpw):
    """The stage codebooks for one sublayer at ``bpw`` (`trellis_rvq_recipe`), in a run whose
    codebook was built for another rate (a mixed-bpw map).

    The run's own stages (``codebook.rvq_stages``) are reused where the K matches, so the run's
    own rate returns exactly its own objects. Any other K is built once on the codebook's device
    and cached on the primary. A 3inst codebook is a pure function of K, so a stage built here
    encodes exactly as a uniform run's would; HYB fits its tlut by k-means per codebook, so a
    rate it was not built for is refused.
    """
    own = list(getattr(codebook, "rvq_stages", None) or [codebook])
    want = trellis_rvq_recipe(bpw)
    if [s.K for s in own] == want:
        return own
    if codebook.variant != "3inst":
        raise ValueError(
            f"mixed trellis rates need the 3inst variant: this {codebook.variant} codebook was "
            f"built for {[s.K for s in own]} and cannot encode {int(bpw)} bpw ({want}) without "
            f"fitting a second tlut")
    with _STAGE_CACHE_LOCK:
        cache = codebook.__dict__.setdefault("_stage_cache", {})
        out = []
        for k in want:
            s = next((c for c in own if c.K == k), None) or cache.get(k)
            if s is None:
                s = cache[k] = TrellisCodebook(variant=codebook.variant, K=k,
                                               device=codebook.device)
            out.append(s)
    return out


def _check_replica(src, dst):
    """Raise unless ``dst`` encodes exactly as ``src``: equal buffers, scale and layout."""
    a, b = src.cb.state_dict(), dst.cb.state_dict()
    diff = sorted(k for k in a.keys() | b.keys()
                  if k not in a or k not in b or not torch.equal(a[k].cpu(), b[k].cpu()))
    meta = ("variant", "K", "V", "L", "opt_scale", "has_kernel")
    meta_diff = [m for m in meta if getattr(src, m) != getattr(dst, m)]
    if diff or meta_diff:
        raise RuntimeError(
            f"trellis codebook copy on {dst.device} differs from the original on "
            f"{src.device}: buffers {diff}, attributes {meta_diff}")


# ---------------------------------------------------------------------------
# for_kernel byte tile-flip (QTIP lib/algo/finetune.py:196-201) + its inverse
# ---------------------------------------------------------------------------
def _kernel_flip_perm(m, n, K, nbytes, device):
    """Flat byte permutation of the finetune tile-flip: kernel[i] = natural[perm[i]]."""
    idx = torch.arange(nbytes, dtype=torch.int64, device=device)
    return idx.view(-1, 2).flip((-1,)).reshape(
        m // 16 // 2, 2, n // 16 // 2, 2, 16 * 16 // 8, K).permute(0, 2, 4, 3, 1, 5).flip((-1,)).contiguous().flatten()


def kernel_tile_flip(packed, m, n, K, forward=True):
    """Reorder packed int16 bytes into (forward) / out of (inverse) MMA-fragment order.

    QTIP's kernel expects the packed trellis with a specific byte shuffle; the inverse
    (needed by the pure-torch decode) is derived by tracking the byte-index permutation.
    """
    shp = packed.shape
    b = packed.contiguous().view(torch.uint8).flatten()
    perm = _kernel_flip_perm(m, n, K, b.numel(), b.device)
    if forward:
        out = b[perm]
    else:
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(perm.numel(), device=perm.device)
        out = b[inv]
    return out.contiguous().view(torch.int16).reshape(shp)


# ---------------------------------------------------------------------------
# layer pack / unpack / decode — the compressed-storage round-trip
# ---------------------------------------------------------------------------
def pack_layer(cb, Qidxs, m, n, has_kernel=True):
    """(m, n//V) trellis states → packed int16 [(m//16)*(n//16), ceil(256*K/16)].

    Regroups per-column-block indices into per-tile sequences (QTIP finetune.py:192-194)
    then bit-packs; ``has_kernel`` additionally applies the MMA-fragment byte flip.
    """
    td, V = TD, cb.V
    packed = cb.pack_trellis(
        Qidxs.reshape(m // td, td, n // td, td // V).transpose(1, 2).reshape(-1, td * td // V))
    if has_kernel:
        packed = kernel_tile_flip(packed, m, n, cb.K, forward=True)
    return packed


def unpack_layer(cb, packed, m, n, has_kernel=True):
    """Inverse of ``pack_layer`` at the per-tile level → trellis states (num_tiles, 256//V)."""
    if has_kernel:
        packed = kernel_tile_flip(packed, m, n, cb.K, forward=False)
    return cb.unpack_trellis(packed, TD * TD)          # (num_tiles, 256//V)


def decode_layer(cb, packed, m, n, has_kernel=True):
    """Pure-torch reference decode: packed int16 → normalized hatW (m, n).

    This is the exact oracle the CUDA ``decompress_matvec`` kernel (S1) must match
    bit-for-bit. Un-flips the byte layout, unpacks the tail-biting trellis, reconstructs
    each 256-tile, undoes the ``_PERMUTE`` (kernel layout), and re-tiles to (m, n).
    """
    td = TD
    trellis = unpack_layer(cb, packed, m, n, has_kernel)          # (num_tiles, 256//V)
    rec = cb.recons(trellis)                                      # (V, num_tiles, 256//V)
    nt = trellis.shape[0]
    tiles = rec.permute(1, 2, 0).reshape(nt, td * td)            # (num_tiles, 256) weight = step*V + v
    if has_kernel:
        tiles = tiles[:, _INV_PERMUTE.to(tiles.device)]
    return tiles.reshape(m // td, n // td, td, td).transpose(1, 2).reshape(m, n)


# ---------------------------------------------------------------------------
# LDLQ (Hessian error feedback) with the trellis codebook — GLQ block_LDL
# ---------------------------------------------------------------------------
def trellis_ldlq(W, H, cb, Wscale=None, for_kernel=True):
    """LDLQ reverse sweep, block 16, tile-trellis codebook.

    Returns (hatWr_norm (m,n)  — NORMALIZED reconstruction (pre-Wscale),
             Qidxs (m, n//V)   — trellis states in the (permuted, if for_kernel) tile order,
             Wscale (float)).
    GLQ's block_LDL == QTIP's BlockLDLQ; feedback reads only rows below the block, so QTIP's
    diagonal-zeroing is a no-op ⇒ this is QTIP BlockLDLQ with GLQ machinery.
    """
    dev = cb.device
    W, H = W.float().to(dev), H.float().to(dev)
    m, n = W.shape
    b = TD
    assert n % b == 0 and m % b == 0, f"trellis needs m,n %16 (got {m}x{n})"
    perm = _PERMUTE.to(dev)
    inv_perm = _INV_PERMUTE.to(dev)

    damp = 0.01 * torch.diag(H).mean()
    L, _ = block_LDL(H + damp * torch.eye(n, device=dev), block_size=b)

    if Wscale is None:
        Wscale = W.pow(2).mean().sqrt().item() * cb.opt_scale
    Wr = W / Wscale
    hatWr = torch.zeros_like(Wr)
    R = Wr.clone()
    Qidxs = torch.zeros(m, n // cb.V, dtype=torch.int32, device=dev)
    for k in reversed(range(n // b)):
        kb, ke = k * b, (k + 1) * b
        feedback = R[:, ke:] @ L[ke:, kb:ke] if ke < n else 0.0
        WXWX = Wr[:, kb:ke] + feedback                        # (m, 16)
        tiles = WXWX.reshape(m // b, b * b)                   # (m/16, 256)
        if for_kernel:
            tiles = tiles[:, perm]
        hatX, state = cb.quantize_tiles(tiles)                # (m/16,256),(m/16,256//V)
        if for_kernel:
            hatX = hatX[:, inv_perm]
        hatWr[:, kb:ke] = hatX.reshape(m, b).to(hatWr.dtype)
        R[:, kb:ke] = Wr[:, kb:ke] - hatWr[:, kb:ke]
        Qidxs[:, (b // cb.V) * k:(b // cb.V) * (k + 1)] = state.reshape(m, b // cb.V)
    return hatWr, Qidxs, Wscale


# ---------------------------------------------------------------------------
# YAQA two-sided LDLQ (arXiv 2505.22988) — Kronecker-factored KL Hessian
# ---------------------------------------------------------------------------
def _antidiag_tile_order(M, N):
    """Anti-diagonals of an M×N tile grid, in DECREASING ``d = jm + jn``.

    Two-sided feedback for tile ``(jm, jn)`` reads the residual at rows ``>= jm`` and
    columns ``>= jn``; every such tile has ``d' >= d``, so walking ``d`` downwards makes
    each dependency already-quantized. Tiles sharing a ``d`` are mutually independent
    (larger ``jm`` forces smaller ``jn``), so one diagonal is one batched codebook call.

    Returns a list of diagonals, each a list of ``(jm, jn)``.

    NB: YAQA's own ``starts`` list (``lib/algo/ldlq.py:23-27``) emits ``(0, N-1)`` twice —
    it walks the last column up and then row 0 left, and those two ranges share a corner —
    so it re-quantizes the ``d = N-1`` diagonal. We visit each tile exactly once; the
    duplicate is redundant work whose second pass would silently use different feedback.
    """
    out = []
    for d in range(M + N - 2, -1, -1):
        lo, hi = max(0, d - (N - 1)), min(M - 1, d)
        out.append([(jm, d - jm) for jm in range(lo, hi + 1)])
    return out


def trellis_ldlq_2hess(W, Hin, Hout, cb, Wscale=None, for_kernel=True):
    """YAQA two-sided LDLQ with the trellis codebook.

    Classic LDLQ feeds quantization error back along the input axis only. YAQA approximates
    the full-model KL Hessian as a Kronecker product, yielding an input factor ``Lin`` (n×n)
    and an output factor ``Lout`` (m×m), so error propagates along both axes.

    ``Hout=None`` reduces this to classic LDLQ and is **bit-identical** to
    :func:`trellis_ldlq` — the feedback values are the same, only the tile *grouping*
    differs, and the codebook quantizes each 256-element tile independently.

    Same returns as :func:`trellis_ldlq`: ``(hatWr (m,n), Qidxs (m, n//V), Wscale)``.

    Slice convention follows GLQ's one-sided path: feedback reads from the *next* block
    onward, which is why the diagonal-zeroing YAQA applies (``finetune.py:176,187``) is a
    no-op here — block_LDL's diagonal block is identity.
    """
    dev = cb.device
    W = W.float().to(dev)
    Hin = Hin.float().to(dev)
    m, n = W.shape
    b = TD
    assert n % b == 0 and m % b == 0, f"trellis needs m,n %16 (got {m}x{n})"
    perm, inv_perm = _PERMUTE.to(dev), _INV_PERMUTE.to(dev)

    damp = 0.01 * torch.diag(Hin).mean()
    Lin, _ = block_LDL(Hin + damp * torch.eye(n, device=dev), block_size=b)

    Lout = None
    if Hout is not None:
        Hout = Hout.float().to(dev)
        damp_o = 0.01 * torch.diag(Hout).mean()
        Lout, _ = block_LDL(Hout + damp_o * torch.eye(m, device=dev), block_size=b)

    if Wscale is None:
        Wscale = W.pow(2).mean().sqrt().item() * cb.opt_scale
    Wr = W / Wscale
    hatWr = torch.zeros_like(Wr)
    Qidxs = torch.zeros(m, n // cb.V, dtype=torch.int32, device=dev)

    for diag in _antidiag_tile_order(m // b, n // b):
        targets = []
        for jm, jn in diag:
            r0, r1, c0, c1 = jm * b, (jm + 1) * b, jn * b, (jn + 1) * b
            t = Wr[r0:r1, c0:c1].clone()
            if c1 < n:                                   # input-side (classic LDLQ)
                t = t + (Wr[r0:r1, c1:] - hatWr[r0:r1, c1:]) @ Lin[c1:, c0:c1]
            if Lout is not None and r1 < m:
                LoT = Lout[r1:, r0:r1].T
                t = t + LoT @ (Wr[r1:, c0:c1] - hatWr[r1:, c0:c1])   # output-side
                if c1 < n:                                            # cross term
                    t = t + LoT @ (Wr[r1:, c1:] - hatWr[r1:, c1:]) @ Lin[c1:, c0:c1]
            targets.append(t)

        tiles = torch.stack(targets, dim=0).reshape(-1, b * b)
        if for_kernel:
            tiles = tiles[:, perm]
        hatX, state = cb.quantize_tiles(tiles)
        if for_kernel:
            hatX = hatX[:, inv_perm]
        hatX = hatX.reshape(-1, b, b)
        state = state.reshape(-1, b, b // cb.V)
        for j, (jm, jn) in enumerate(diag):
            hatWr[jm * b:(jm + 1) * b, jn * b:(jn + 1) * b] = hatX[j].to(hatWr.dtype)
            Qidxs[jm * b:(jm + 1) * b,
                  (b // cb.V) * jn:(b // cb.V) * (jn + 1)] = state[j]
    return hatWr, Qidxs, Wscale


# ---------------------------------------------------------------------------
# Trellis RVQ (stacked 5-8 bpw): recipe, N-stage LDLQ, N-stage decode
# ---------------------------------------------------------------------------
# The recipe lives in its own module so serving-side sizing can read it without importing
# this one; re-exported here, where the quantizer and every older caller import it from.
from .trellis_recipe import trellis_rvq_recipe  # noqa: E402,F401


# Multiplier on the free rms-ratio residual-scale estimate, keyed by the RESIDUAL stage's
# rate K2. The rms ratio is computed from the STAGE-1 residual, so it is identical at every
# bpw on a layer and cannot see K2 — yet the optimum moves a lot with it, because the scale
# trades granular error against overload: at K2=1 (two levels) you want to amplify MORE than
# rms-matching so the levels straddle the bulk, while at K2=4 the cells are already fine and
# tail clipping dominates, so you want to amplify LESS.
#
# Calibrated by expanding-bracket + golden-section search on 3 real SmolLM3-3B attention
# layers (`benchmarks/_trellis_rs_validate.py`). Excluding one pathological layer
# (layers.0.self_attn.q_proj, also the outlier in the Phase-0 study), the optimal multiplier
# varies only 1.01-1.05x ACROSS layers at fixed K2 — i.e. the per-layer rms ratio already
# carries the layer dependence and this constant carries the rate dependence. Values are the
# median over layers, which matches the outlier-excluded mean to 2-3%.
#
# SCOPE: fitted on SmolLM3-3B self-attention. Re-check on an MLP (down_proj) and a second
# model before treating as universal. The outlier layer wants ~0.30 at K2=4 where the
# constant gives 0.74, so a shape-aware estimate (residual kurtosis, still free from the
# same block) is the obvious refinement if high-bpw layers ever look weak.
_RESID_SCALE_CAL = {1: 1.29, 2: 1.06, 3: 0.94, 4: 0.74}


def trellis_ldlq_nstage(W, H, cbs, Wscale=None, for_kernel=True, resid_scales=None):
    """LDLQ reverse sweep with an N-stage residual (RVQ) trellis quantizer.

    Returns ``(hatWr_norm, [Qidxs per stage], Wscale, cum_inv_rs)`` where
    ``cum_inv_rs[s] = 1 / prod(resid_scales[:s])`` is the reconstruction weight of stage s,
    so the decode is the plain weighted sum ``sum_s decode(stage_s) * cum_inv_rs[s]``.

    The residual stages run INSIDE the per-column-block loop, matching e8p
    (``glq/ldlq.py``): LDLQ feedback then compensates only the FINAL residual. Staging the
    whole layer through stage 1 and only then quantizing the residual would decouple the
    two and lose that.

    ``len(cbs) == 1`` delegates to :func:`trellis_ldlq` so the shipped 2/3/4 bpw path stays
    bit-identical — those checkpoints are byte-compare-gated.
    """
    if len(cbs) == 1:
        hatWr, Qidxs, Wscale = trellis_ldlq(W, H, cbs[0], Wscale=Wscale,
                                            for_kernel=for_kernel)
        return hatWr, [Qidxs], Wscale, [1.0]

    dev = cbs[0].device
    W, H = W.float().to(dev), H.float().to(dev)
    m, n = W.shape
    b = TD
    assert n % b == 0 and m % b == 0, f"trellis needs m,n %16 (got {m}x{n})"
    perm = _PERMUTE.to(dev)
    inv_perm = _INV_PERMUTE.to(dev)

    damp = 0.01 * torch.diag(H).mean()
    L, _ = block_LDL(H + damp * torch.eye(n, device=dev), block_size=b)

    if Wscale is None:
        Wscale = W.pow(2).mean().sqrt().item() * cbs[0].opt_scale
    Wr = W / Wscale
    hatWr = torch.zeros_like(Wr)
    R = Wr.clone()
    Qidxs = [torch.zeros(m, n // cb.V, dtype=torch.int32, device=dev) for cb in cbs]

    rs = list(resid_scales) if resid_scales is not None else None
    cum_inv_rs = None
    for k in reversed(range(n // b)):
        kb, ke = k * b, (k + 1) * b
        feedback = R[:, ke:] @ L[ke:, kb:ke] if ke < n else 0.0
        WXWX = Wr[:, kb:ke] + feedback
        tiles = WXWX.reshape(m // b, b * b)
        if for_kernel:
            tiles = tiles[:, perm]

        hatX, state = cbs[0].quantize_tiles(tiles)
        _store_states(Qidxs[0], state, cbs[0], m, b, k)
        resid = tiles - hatX

        if rs is None:
            # Fit the residual amplification once, from the first block processed:
            #   rs = rms(target)/rms(residual)  *  C[K2]
            # The rms ratio carries the PER-LAYER scale (a global constant loses up to 2 dB
            # on real layers) and _RESID_SCALE_CAL carries the PER-RATE correction the ratio
            # cannot see. Estimated from one block (m*16 samples, ample for an rms), so it
            # costs no extra Viterbi pass — a search would cost ~10x on a multi-hour quantize.
            r_t = tiles.float().pow(2).mean().sqrt().item()
            r_r = max(resid.float().pow(2).mean().sqrt().item(), 1e-12)
            base = r_t / r_r
            rs = [base * _RESID_SCALE_CAL.get(cbs[s + 1].K, 1.0)
                  for s in range(len(cbs) - 1)]
        if cum_inv_rs is None:
            cum_inv_rs = [1.0]
            for r in rs:
                cum_inv_rs.append(cum_inv_rs[-1] / r)

        recon = hatX
        resid = resid * rs[0]
        for s in range(1, len(cbs)):
            hatX_s, state_s = cbs[s].quantize_tiles(resid)
            _store_states(Qidxs[s], state_s, cbs[s], m, b, k)
            recon = recon + hatX_s * cum_inv_rs[s]
            if s < len(cbs) - 1:
                resid = (resid - hatX_s) * rs[s]

        if for_kernel:
            recon = recon[:, inv_perm]
        hatWr[:, kb:ke] = recon.reshape(m, b).to(hatWr.dtype)
        R[:, kb:ke] = Wr[:, kb:ke] - hatWr[:, kb:ke]
    return hatWr, Qidxs, Wscale, cum_inv_rs


def _store_states(Qidxs, state, cb, m, b, k):
    """Write one column block's trellis states into the per-stage index slab."""
    w = b // cb.V
    Qidxs[:, w * k:w * (k + 1)] = state.reshape(m, w)


def decode_layer_nstage(cbs, packed_list, cum_inv_rs, m, n, has_kernel=True):
    """Pure-torch N-stage decode: ``sum_s decode_layer(stage_s) * cum_inv_rs[s]``.

    Matmul linearity means the CUDA path may equivalently decode each stage and sum the
    OUTPUTS (what e8p does), so this stays the oracle for either implementation.
    """
    out = None
    for cb, packed, scale in zip(cbs, packed_list, cum_inv_rs):
        d = decode_layer(cb, packed, m, n, has_kernel=has_kernel) * scale
        out = d if out is None else out + d
    return out


def quantize_layer_trellis_rht(W, H, cb, block_diagonal=True, for_kernel=None):
    """RHT + trellis-LDLQ, mirroring ``quantize_layer_e8_shell_rht``.

    Returns (W_hat (m,n) in original weight space, artifacts dict with the compressed
    trellis + per-codebook metadata needed to reconstruct at inference).

    ``cb`` is a codebook LIST for the stacked 5-8 bpw RVQ (stage 1 K=4 + stage 2 K=bpw-4);
    a bare codebook is accepted and treated as a single stage, which keeps the shipped
    2/3/4 bpw path — and its byte-identical checkpoints — on exactly the old code.

    ``for_kernel`` selects the stored tile layout (the MMA-fragment ``_PERMUTE`` + byte
    flip). It MUST match the layout the decoder uses — i.e. the codebook's ``has_kernel``.
    It therefore DEFAULTS to ``cb.has_kernel`` so store-layout == decode-layout for every
    variant automatically; the driver relies on this. Both shipped variants (HYB + 3inst)
    are has_kernel=True → kernel layout. Pass explicitly only in tests.
    """
    if isinstance(cb, (list, tuple)):
        cbs = list(cb)
    else:
        # The driver attaches the stacked recipe to the primary codebook (see
        # quantize_model.py) so the rest of its duck-typing stays single-object.
        cbs = list(getattr(cb, "rvq_stages", None) or [cb])
    cb0 = cbs[0]
    if for_kernel is None:
        for_kernel = cb0.has_kernel
    dev = cb0.device
    m, n = W.shape
    Wf, Hf = W.float().to(dev), H.float().to(dev)
    damp = 0.01 * torch.mean(torch.diag(Hf))
    Hf = Hf + damp * torch.eye(n, device=dev)
    rht = RHT(m, n, device=dev, block_diagonal=block_diagonal, apply_left=True, e8p=False)
    Wt = rht.transform_weights(Wf)
    Ht = rht.transform_hessian(Hf)
    assert Wt.shape == (m, n), f"trellis needs no RHT padding; got {tuple(Wt.shape)} for {m}x{n}"
    hatWr_norm, Qidxs, Wscale, cum_inv_rs = trellis_ldlq_nstage(
        Wt, Ht, cbs, for_kernel=for_kernel)
    W_hat = rht.inverse_transform_weights(hatWr_norm * Wscale)
    # Artifacts are the per-layer E8RHTLinear-trellis buffers — TENSORS ONLY (the driver
    # .cpu()'s every value + writes it to the state_dict). Codebook metadata (variant/K/V)
    # lives in config.json (each stage's K is re-derived from ITS OWN packed shape at load,
    # and the presence of trellis_packed2 IS the stage count — so no new config key).
    artifacts = {
        "trellis_packed": pack_layer(cb0, Qidxs[0], m, n, has_kernel=for_kernel).cpu(),
        "SU": rht.su.detach().to(torch.float16).cpu(),          # (m,) RHT row signs
        "SV": rht.sv.detach().to(torch.float16).cpu(),          # (n,) RHT col signs
        "Wscale": torch.tensor(float(Wscale), dtype=torch.float32),
    }
    if len(cbs) > 1:
        # Stage 2 of the stacked RVQ. Emitted ONLY when it exists — the loader keys the
        # stage count off this buffer's presence, so a zero-size placeholder here would
        # falsely advertise a second stage.
        artifacts["trellis_packed2"] = pack_layer(
            cbs[1], Qidxs[1], m, n, has_kernel=for_kernel).cpu()
        artifacts["inv_resid_scale2"] = torch.tensor(float(cum_inv_rs[1]),
                                                     dtype=torch.float32)
    if cb0.tlut is not None:
        artifacts["tlut"] = cb0.tlut.detach().to(torch.float16).cpu()
    return W_hat, artifacts
