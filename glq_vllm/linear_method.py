"""GLQ linear method for vLLM — fused dequant+matmul (Phase 2).

Keeps compressed GLQ indices (Qidxs, SU, SV) in GPU memory.
Dequant on-the-fly in apply() using GLQ's CUDA C and Triton kernels.

Supports:
- Standard linear layers (ColumnParallel, RowParallel, Replicated)
- Fused QKV layers (QKVParallelLinear) — per-shard GLQ buffers
"""

import math
import os
import sys
from typing import Callable

import torch
import torch.nn.functional as F
from vllm.model_executor.layers.linear import LinearMethodBase
from vllm.model_executor.parameter import BasevLLMParameter

from glq.codebook import E8ShellCodebook
from glq import inference_kernel as _ik
from glq.inference_kernel import glq_dequant_matmul, _try_load_cuda_ext
from glq.hadamard import _block_decompose
from glq.quantized_linear import _pack_block_meta

# CUDA C FHT kernels are 1.3-1.6× faster than Triton. JIT-compiled on first use.
_VLLM_USE_TRITON = False


# Shared codebook singleton — moved to GPU on first use
_codebook = None
_codebook2_small = None
_codebook_device = None

# Per-device cache of empty sentinel tensors used in the block-diag fast
# path (passed to the kernel as ``cb_packed`` / ``Qidxs2`` etc. when the
# corresponding stage is inactive). Allocating ``torch.empty(0, ...)`` on
# every apply was ~8 extra dispatches per layer.
_empty_sentinels: dict[torch.device, tuple] = {}


def _get_empty_sentinels(device):
    s = _empty_sentinels.get(device)
    if s is None:
        s = (
            torch.empty(0, dtype=torch.int16, device=device),
            torch.empty(0, dtype=torch.float16, device=device),
        )
        _empty_sentinels[device] = s
    return s


_codebook_e8p = None
_codebook_e81b = None
_codebook_e8p_device = None


def _ensure_codebook(device, max_bpw: int = 2, codebook_type: str = "e8_shell"):
    """Lazy-load codebook and move to target device. Upgrades cb2 if higher bpw needed.

    For ``codebook_type == "e8p"`` returns the E8PCodebook (.grid_packed_abs) + E81BCodebook
    (.e81b_grid) singletons instead of the shell pair."""
    global _codebook, _codebook2_small, _codebook_device
    global _codebook_e8p, _codebook_e81b, _codebook_e8p_device

    if codebook_type == "e8p":
        if _codebook_e8p is not None and _codebook_e8p_device == device:
            return _codebook_e8p, _codebook_e81b
        from glq.codebook_e8p import E8PCodebook, E81BCodebook
        # vLLM sets the default dtype to fp16 during model init; the codebook's
        # construction matmuls (E8P nearest-codeword `round`) assume fp32, so pin it.
        _prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)
        try:
            cb = E8PCodebook(device=device, verbose=False)
            cb2 = E81BCodebook(device=device, verbose=False)
        finally:
            torch.set_default_dtype(_prev_dtype)
        _codebook_e8p, _codebook_e81b, _codebook_e8p_device = cb, cb2, device
        return cb, cb2

    if _codebook is not None and _codebook_device == device:
        # Upgrade codebook2 if a higher bpw layer is encountered later
        if max_bpw >= 3 and _codebook2_small is None:
            # Always use the full codebook for cb2 — 4bpw layers have
            # indices up to 65535, 3bpw indices (0-255) are a valid subset
            _codebook2_small = _codebook
        return _codebook, _codebook2_small

    cb_path = os.path.join(os.path.dirname(__file__), "..", "glq", "e8_codebook.pt")
    if os.path.exists(cb_path):
        cb = E8ShellCodebook.load(cb_path, device="cpu")
    else:
        cb = E8ShellCodebook(device="cpu", verbose=False)

    # Always use full codebook for cb2 — supports both 3bpw and 4bpw
    cb2 = cb if max_bpw >= 3 else None

    cb._move_to_device(device)
    if cb2 is not None and cb2 is not cb:
        cb2._move_to_device(device)

    _codebook = cb
    _codebook2_small = cb2
    _codebook_device = device
    return cb, cb2


# --- Standalone helpers (no vLLM dependency, for testing) ---

def _get_codebook():
    cb_path = os.path.join(os.path.dirname(__file__), "..", "glq", "e8_codebook.pt")
    if os.path.exists(cb_path):
        return E8ShellCodebook.load(cb_path, device="cpu")
    return E8ShellCodebook(device="cpu", verbose=False)


def _get_codebook2(bpw: int):
    cb = _get_codebook()
    if bpw >= 4:
        return cb
    elif bpw >= 3:
        return cb.make_small(256)
    return None


def dequantize_glq_weight(
    Qidxs, SU, SV, Wscale, codebook,
    Qidxs2=None, inv_resid_scale=0.0, codebook2=None,
    out_features=None, in_features=None,
):
    """Dequantize GLQ indices to a dense weight matrix (CPU, for testing)."""
    from glq.hadamard import fast_hadamard_transform

    m_pad, n_blocks = Qidxs.shape
    n_pad = n_blocks * 8
    W_rht = codebook.decode(Qidxs.long().reshape(-1)).reshape(m_pad, n_pad).float()
    if Qidxs2 is not None and inv_resid_scale != 0.0 and codebook2 is not None:
        W_rht2 = codebook2.decode(Qidxs2.long().reshape(-1)).reshape(m_pad, n_pad).float()
        W_rht = W_rht + W_rht2 * inv_resid_scale
    W_rht = W_rht * Wscale.float()
    W = fast_hadamard_transform(W_rht.clone())
    W = W * SV.float().unsqueeze(0)
    W = fast_hadamard_transform(W.T.clone()).T
    W = W * SU.float().unsqueeze(1)
    if out_features is not None and in_features is not None:
        W = W[:out_features, :in_features]
    return W.half()


# --- GLQ buffer helpers ---

def _glq_pad(n):
    """Next power of 2."""
    return 1 << (n - 1).bit_length() if n > 0 else 1


def _e8p_pad(d, min_block):
    """e8p block-diagonal padded dim = sum of pow2 blocks each >= min_block (a multiple of
    min_block). For an already-pow2 dim this equals _glq_pad. Sizing the e8p create_weights
    buffers at this (the checkpoint) shape lets the loader take the in-place copy_ branch so
    the post-load .data→GPU move sticks (vLLM reverts moves on shape-mismatch replacements)."""
    from glq.hadamard import _block_decompose_min
    return sum(_block_decompose_min(d, min_block))


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _detect_block_diag(m_pad: int, n_pad: int):
    """Return (is_block_diag, blocks_m, blocks_n) for a given buffer shape.

    Block-diagonal checkpoints (Phase B, post-glq v0.2.9) land non-power-of-2
    ``m_pad``/``n_pad`` equal to the true ``out_features``/``in_features``.
    Legacy pow2 checkpoints land the padded size. Decomposing the exact dim
    into a sum of power-of-2 blocks lets the fused kernel run the multiblock
    FHT without padding waste.
    """
    is_bd = not (_is_pow2(m_pad) and _is_pow2(n_pad))
    blocks_m = _block_decompose(m_pad) if is_bd else [m_pad]
    blocks_n = _block_decompose(n_pad) if is_bd else [n_pad]
    return is_bd, blocks_m, blocks_n


def _glq_weight_loader(param, loaded_weight, *args, **kwargs):
    """GLQ weight loader — handles per-expert, shared, and standard params."""
    expert_id = kwargs.get('expert_id')
    shard_id = kwargs.get('shard_id')
    if expert_id is not None:
        if param.data.dim() >= 2:
            # Per-expert tensor: Qidxs (E, m_pad, nblk) or SU (E, m_pad).
            slot = param.data[expert_id]
            # Gated w13 = [gate; up] stacked: gate (shard "w1") fills the first
            # half of the output rows, up (shard "w3") the second half. The GLQ
            # checkpoint stores gate_proj/up_proj jointly-quantized then row-
            # split, so each loaded half has exactly m_pad/2 rows and shares one
            # Wscale/SV — placing them into the two halves reassembles an exact
            # w13. (Down-proj / shard "w2" is a single full-width projection.)
            if shard_id in ('w1', 'w3') and loaded_weight.shape[0] * 2 == slot.shape[0]:
                off = 0 if shard_id == 'w1' else slot.shape[0] // 2
                slot[off:off + loaded_weight.shape[0]].copy_(loaded_weight)
            else:
                # Full per-expert copy (w2/down, or non-split). A slot of another shape is
                # resized only while the stacked buffer holds no expert yet (a sentinel sized
                # by its first load): resizing re-allocates ALL experts as zeros, so after a
                # load it would drop every expert loaded before and serve them as zeros.
                if slot.shape != loaded_weight.shape:
                    if getattr(param, '_glq_expert_loaded', False):
                        name = args[0] if args and isinstance(args[0], str) else \
                            kwargs.get('weight_name', '<unnamed>')
                        raise ValueError(
                            f"GLQ MoE load: {name} expert {expert_id} shard {shard_id} is "
                            f"{tuple(loaded_weight.shape)}, but this layer's stacked buffer "
                            f"already holds experts of {tuple(slot.shape)}. Every expert of a "
                            f"layer's projection must share one shape (one rate); "
                            f"re-allocating would zero the experts already loaded.")
                    new_shape = list(param.data.shape)
                    for d in range(loaded_weight.dim()):
                        new_shape[d + 1] = loaded_weight.shape[d]
                    param.data = torch.zeros(new_shape, dtype=param.data.dtype,
                                             device=param.data.device)
                param.data[expert_id].copy_(loaded_weight)
            param._glq_expert_loaded = True
        elif param.data.dim() == 1 and loaded_weight.dim() == 0:
            # Per-expert scalar (Wscale, inv_resid_scale): param is (num_experts,)
            param.data[expert_id] = loaded_weight.item()
        elif param.data.dim() == 1 and loaded_weight.dim() >= 1:
            # Shared 1D param (SV): copy once on first expert
            if expert_id == 0:
                if param.data.shape != loaded_weight.shape:
                    param.data = torch.empty_like(loaded_weight)
                param.data.copy_(loaded_weight)
        elif param.data.dim() == 0:
            # Scalar param: just copy
            param.data.copy_(loaded_weight)
        return True
    # Non-expert path: auto-resize and copy
    if param.data.shape != loaded_weight.shape:
        param.data = torch.empty_like(loaded_weight)
    param.data.copy_(loaded_weight)
    return True


def _make_glq_param(tensor):
    """Create nn.Parameter with GLQ weight_loader attached."""
    p = torch.nn.Parameter(tensor, requires_grad=False)
    p.weight_loader = _glq_weight_loader
    return p


def _register_glq_buffers(layer, prefix, out_size, in_size):
    """Register one set of GLQ compressed buffers on the layer.

    Higher-stage buffers (Qidxs3 / Qidxs4 and their matching
    inv_resid_scale*) are allocated as **zero-sized sentinels** for
    layers whose checkpoint doesn't carry them. The
    ``weight_loader`` (see ``_glq_weight_loader`` above) replaces
    ``param.data`` wholesale with the loaded shape when the stage is
    present. Qidxs2 is left at full size because every bpw >= 3 layer
    has it and the wholesale-replacement path is rarely exercised for
    it, so empty(0) there would just churn allocations on every load.

    Memory: for a mix-3-8 5 bpw 31B checkpoint this drops the
    post-load model footprint from ~94 GiB (OOM on a 96 GiB card) to
    ~66 GiB by skipping the Qidxs3/Qidxs4 pre-alloc on the majority
    of layers (only 6-8 bpw layers populate them).
    """
    m_pad = _glq_pad(out_size)
    n_pad = _glq_pad(in_size)
    n_blocks = n_pad // 8
    p = prefix
    setattr(layer, f'Qidxs{p}', _make_glq_param(
        torch.zeros(m_pad, n_blocks, dtype=torch.int16)))
    setattr(layer, f'SU{p}', _make_glq_param(
        torch.ones(m_pad, dtype=torch.float16)))
    setattr(layer, f'SV{p}', _make_glq_param(
        torch.ones(n_pad, dtype=torch.float16)))
    setattr(layer, f'Wscale{p}', _make_glq_param(
        torch.ones((), dtype=torch.float32)))
    setattr(layer, f'Qidxs2{p}', _make_glq_param(
        torch.zeros(m_pad, n_blocks, dtype=torch.int16)))
    setattr(layer, f'inv_resid_scale{p}', _make_glq_param(
        torch.zeros((), dtype=torch.float32)))
    # Phase D: N-stage RVQ for 5-8 bpw — sentinels only. forward() reads
    # these only when ``_glq_n_stages >= 3 / >= 4``, which is gated by
    # ``inv_resid_scale2.item() != 0.0`` (set when the checkpoint loads
    # an actual stage-3 tensor).
    setattr(layer, f'Qidxs3{p}', _make_glq_param(
        torch.empty(0, dtype=torch.int16)))
    setattr(layer, f'inv_resid_scale2{p}', _make_glq_param(
        torch.zeros((), dtype=torch.float32)))
    setattr(layer, f'Qidxs4{p}', _make_glq_param(
        torch.empty(0, dtype=torch.int16)))
    setattr(layer, f'inv_resid_scale3{p}', _make_glq_param(
        torch.zeros((), dtype=torch.float32)))
    return m_pad, n_pad


class GLQShardedParameter(BasevLLMParameter):
    """Parameter that stores per-shard GLQ buffers for fused QKV layers.

    vLLM's stacked_params_mapping renames q_proj.Qidxs → qkv_proj.Qidxs
    and calls load_qkv_weight with shard_id="q"|"k"|"v". This parameter
    routes each shard to a separate internal buffer (different padded sizes
    because GLQ pads to power-of-2 and each shard has independent RHT).
    """

    def __new__(cls, shard_sizes, inner_dim, dtype, sentinel: bool = False,
                **kwargs):
        # Phase B: param.data is a zero-byte placeholder. Fused load goes
        # through _glq_shard_loader → _shard_data[i], bypassing the standard
        # vLLM shape-check + resize path that needs a real param.data.
        data = torch.empty(0, dtype=dtype)
        return super().__new__(cls, data=data, **kwargs)

    def __init__(self, shard_sizes: list[int], inner_dim: int,
                 dtype: torch.dtype, weight_loader: Callable,
                 sentinel: bool = False, **kwargs):
        data = torch.empty(0, dtype=dtype)
        super().__init__(data=data, weight_loader=weight_loader)
        self._shard_sizes = shard_sizes
        self._inner_dim = inner_dim
        self._dtype = dtype
        # Phase A: when sentinel=True, allocate zero-size per-shard buffers
        # and rely on load_qkv_weight / load_merged_column_weight to resize
        # on first store. Used for stage-3/4 indices that only exist for
        # bpw ≥ 5 / ≥ 7 layers; saves ~20 GB on Gemma-4-31B mix-3-8.
        self._shard_data = []
        if sentinel:
            for _ in shard_sizes:
                self._shard_data.append(torch.empty(0, dtype=dtype))
        else:
            for sz in shard_sizes:
                m_pad = _glq_pad(sz) if sz > 1 else 1
                if inner_dim > 0:
                    self._shard_data.append(
                        torch.zeros(m_pad, inner_dim, dtype=dtype))
                elif inner_dim == -1:
                    # 1D vector per shard (SU sign vector)
                    self._shard_data.append(
                        torch.ones(m_pad, dtype=dtype))
                else:
                    # Scalar per shard (Wscale, inv_resid_scale)
                    self._shard_data.append(torch.zeros((), dtype=dtype))

    def load_qkv_weight(self, loaded_weight: torch.Tensor, **kwargs):
        shard_id = kwargs.get("shard_id")
        idx = self._shard_id_as_int(shard_id)
        if idx < len(self._shard_data):
            if self._shard_data[idx].shape != loaded_weight.shape:
                self._shard_data[idx] = torch.empty_like(loaded_weight)
            self._shard_data[idx].copy_(loaded_weight)

    def load_merged_column_weight(self, loaded_weight: torch.Tensor, **kwargs):
        shard_id = kwargs.get("shard_id")
        if shard_id is not None:
            idx = self._shard_id_as_int(shard_id)
        else:
            idx = 0
        if idx < len(self._shard_data):
            if self._shard_data[idx].shape != loaded_weight.shape:
                self._shard_data[idx] = torch.empty_like(loaded_weight)
            self._shard_data[idx].copy_(loaded_weight)

    def load_column_parallel_weight(self, loaded_weight: torch.Tensor):
        """A whole-matrix load (no shard id). Only coherent for a single-shard parameter.

        Reaching here with several shards is a contradiction between how the layer was
        built and what the checkpoint holds: create_weights allocated per-shard slots
        (``pre_fused`` was False), while the loader is handing over ONE matrix. This used
        to be a silent no-op, and that silence is what let NemotronH ship with every Mamba
        ``in_proj`` serving zeros — the slots stayed at their zero init, the footprint was
        right, and the only symptom was fluent-looking garbage several layers later.
        Failing here turns that into a load-time error naming the layer's shape.
        """
        if len(self._shard_data) == 1:
            self._shard_data[0].copy_(loaded_weight)
            return
        raise ValueError(
            f"GLQ: a single-matrix load reached a parameter with "
            f"{len(self._shard_data)} shard slots {self._shard_sizes}. The checkpoint "
            f"stores this layer as ONE jointly-quantized matrix but it was built as "
            f"per-shard — `GLQvLLMConfig._is_prefused` did not recognise its prefix "
            f"(check checkpoint-vs-module spelling, e.g. `backbone.` vs `model.`). "
            f"Loading it shard-wise would serve a zero weight.")

    @property
    def weight_loader(self) -> Callable:
        """Override BasevLLMParameter.weight_loader to return our shard router,
        not the layer's weight_loader method."""
        return self._glq_shard_loader

    def _glq_shard_loader(self, param, loaded_weight, *args, **kwargs):
        """Route to load_qkv_weight or load_merged_column_weight."""
        shard_id = kwargs.get('shard_id') or (args[0] if args else None)
        # Group-coalesced fusions attach _shard_id_map in create_weights: vLLM's
        # weights-mapper hands a TUPLE shard id for a checkpoint matrix spanning
        # several partitions (Qwen3.5 in_proj_qkv -> (0, 1, 2)); normalize it to the
        # GLQ shard index before the int/str routing below.
        id_map = getattr(self, '_shard_id_map', None)
        if id_map is not None and shard_id is not None:
            key = tuple(shard_id) if isinstance(shard_id, (tuple, list)) else shard_id
            shard_id = id_map.get(key, shard_id)
        if shard_id is not None:
            self.load_qkv_weight(loaded_weight, shard_id=shard_id, **{k: v for k, v in kwargs.items() if k != 'shard_id'})
        else:
            self.load_column_parallel_weight(loaded_weight)

    def get_shard(self, idx: int) -> torch.Tensor:
        return self._shard_data[idx]

    @property
    def num_shards(self) -> int:
        return len(self._shard_data)

    def to(self, *args, **kwargs):
        """Move per-shard buffers in place. Since Phase B made param.data
        empty(0), we can't rely on ``super().to()`` round-tripping back to
        a ``GLQShardedParameter`` (PyTorch may downcast to plain Tensor
        when the wrapped storage is empty). Operate on ``self`` directly."""
        self.data = self.data.to(*args, **kwargs)
        self._shard_data = [s.to(*args, **kwargs) for s in self._shard_data]
        return self

    def cuda(self, device=None):
        target = device if device is not None else torch.cuda.current_device()
        return self.to(device=target)


def _glq_apply_shard(x, device, cb, cb2, Qidxs, SU, SV, wscale,
                     has_stage2, inv_rs, Qidxs2, out_features, in_features,
                     m_pad, n_pad, log_n, log_m,
                     Qidxs3=None, inv_rs2=0.0, Qidxs4=None, inv_rs3=0.0,
                     block_diag_meta=None):
    """Run input RHT → dequant+matmul → output RHT for explicit tensors.

    Block-diagonal (Phase B) path: when ``block_diag_meta`` is provided, dispatches
    to the single-call ``glq_fused_linear_block_diag_cuda`` which handles
    input-RHT + dequant+matmul + output-RHT for non-power-of-2 dims in one
    host call. Pow2 path falls through to the legacy 3-call sequence.

    Stages 3-4 (Phase D, 5-8 bpw) reuse the primary 65536-entry E8 codebook —
    matches the convention in glq.quantized_linear's fallback path.
    """
    dtype = x.dtype
    B = x.shape[0]
    # custom_ops are registered at ``import glq_vllm`` time (__init__.py
    # calls _ensure_registered()). If they're missing here the install is
    # broken — fail loud, don't silently fall back to a path dynamo can't
    # trace.
    _GLQ_DEBUG = os.environ.get("GLQ_DEBUG") == "1"

    # Weight tensors are guaranteed on GPU after process_weights_after_loading
    # (it walks GLQShardedParameter._shard_data too); skipping the per-call
    # ``.to(device)`` guards saves ~6 dispatches per layer.

    primary_cb = cb.codebook_half
    cb2_half = cb2.codebook_half if has_stage2 and cb2 is not None else None

    if _GLQ_DEBUG:
        print(f"GLQ_DEBUG _glq_apply_shard: m_pad={m_pad} n_pad={n_pad} "
              f"bd_meta={'set' if block_diag_meta is not None else 'NONE'}",
              file=sys.stderr, flush=True)
    # ── Block-diagonal fast path (Phase B + D) ──────────────────────
    if (block_diag_meta is not None
            and hasattr(torch.ops.glq, "fused_linear_block_diag")
            and n_pad <= 32768 and m_pad <= 32768):
        _empty_i16, _empty_f16 = _get_empty_sentinels(device)
        bn_tensor = block_diag_meta["blocks_n_tensor"]  # CPU int64
        bm_tensor = block_diag_meta["blocks_m_tensor"]
        bn_meta = block_diag_meta["blocks_n_meta_gpu"]
        bm_meta = block_diag_meta["blocks_m_meta_gpu"]
        q2 = Qidxs2 if has_stage2 else _empty_i16
        cb2_arg = cb2_half if has_stage2 and cb2_half is not None else _empty_f16
        q3 = Qidxs3 if Qidxs3 is not None else _empty_i16
        cb3_arg = primary_cb if Qidxs3 is not None else _empty_f16
        q4 = Qidxs4 if Qidxs4 is not None else _empty_i16
        cb4_arg = primary_cb if Qidxs4 is not None else _empty_f16
        # Dispatched as a registered torch.ops.glq op so vLLM's
        # torch.compile / piecewise-CUDA-graph capture treats this call
        # as an opaque kernel boundary.
        x_half = x.half().contiguous()
        wscale_f = float(wscale)
        irs_f = float(inv_rs) if has_stage2 else 0.0
        irs2_f = float(inv_rs2) if Qidxs3 is not None else 0.0
        irs3_f = float(inv_rs3) if Qidxs4 is not None else 0.0
        y = torch.ops.glq.fused_linear_block_diag(
            x_half, SV, SU, Qidxs, primary_cb, wscale_f,
            in_features, out_features, n_pad, m_pad,
            bn_tensor, bm_tensor, bn_meta, bm_meta,
            q2, cb2_arg, irs_f,
            q3, cb3_arg, irs2_f,
            q4, cb4_arg, irs3_f,
        )
        if dtype != torch.float16:
            y = y.to(dtype)
        return y

    # Input RHT — C++ kernel for n_pad ≤ 16384, Triton wrapper for >16384.
    # Both go through ``torch.ops.glq.*`` so dynamo sees one op call per
    # branch (no untraced raw Triton-kernel calls).
    x_rht = torch.empty(B, n_pad, dtype=torch.float32, device=device)
    rsqrt_n = 1.0 / math.sqrt(n_pad)
    x_half = x.half().contiguous()
    if n_pad <= 16384:
        torch.ops.glq.input_rht(x_half, SV, x_rht,
                                in_features, in_features, rsqrt_n, n_pad, log_n)
    else:
        torch.ops.glq.input_rht_triton(x_half, SV, x_rht,
                                        in_features, in_features, rsqrt_n,
                                        n_pad, log_n)

    if _GLQ_DEBUG:
        torch.cuda.synchronize()
        print(f"GLQ_DEBUG: input_rht OK x_rht={x_rht.shape} nan={x_rht.isnan().any().item()}", file=sys.stderr, flush=True)

    # Dequant + matmul (always through glq_dequant_matmul which handles dispatch)
    cb_packed = getattr(cb, 'codebook_packed', None)
    # Phase D: stages 3/4 reuse the primary 65536-entry codebook.
    cb3_arg = primary_cb if Qidxs3 is not None else None
    cb4_arg = primary_cb if Qidxs4 is not None else None

    y_rht = glq_dequant_matmul(
        x_rht, Qidxs, primary_cb, wscale,
        Qidxs2=Qidxs2, codebook2=cb2_half,
        inv_resid_scale=inv_rs, codebook_packed=cb_packed,
        Qidxs3=Qidxs3, codebook3=cb3_arg, inv_resid_scale2=inv_rs2,
        Qidxs4=Qidxs4, codebook4=cb4_arg, inv_resid_scale3=inv_rs3)

    if _GLQ_DEBUG:
        torch.cuda.synchronize()
        print(f"GLQ_DEBUG: matmul OK y_rht={y_rht.shape} nan={y_rht.isnan().any().item()}", file=sys.stderr, flush=True)

    # Output RHT
    rsqrt_m = 1.0 / math.sqrt(m_pad)
    if _GLQ_DEBUG:
        print(f"GLQ_DEBUG: output_rht params B={B} out={out_features} m_pad={m_pad} log_m={log_m} SU={SU.shape} SU_dev={SU.device} y_rht_dev={y_rht.device}", file=sys.stderr, flush=True)
    # Output RHT — same C++/Triton split as input_rht. Both branches go
    # through torch.ops.glq.* so dynamo traces a single op call.
    if m_pad <= 16384:
        y = torch.empty(B, out_features, dtype=torch.float16, device=device)
        torch.ops.glq.output_rht(y_rht, SU, y, out_features, m_pad, log_m, rsqrt_m)
        if _GLQ_DEBUG:
            torch.cuda.synchronize()
            print(f"GLQ_DEBUG: output_rht OK y={y.shape}", file=sys.stderr, flush=True)
        if dtype != torch.float16:
            y = y.to(dtype)
    else:
        # Allocate fp16 (matches the C++ branch), let the Triton kernel
        # store fp16, then cast to the target dtype if needed. This keeps
        # both branches numerically equivalent and avoids the Triton
        # kernel's missing bf16 store path.
        y = torch.empty(B, out_features, dtype=torch.float16, device=device)
        torch.ops.glq.output_rht_triton(y_rht, SU, y, out_features,
                                         m_pad, log_m, rsqrt_m)
        if dtype != torch.float16:
            y = y.to(dtype)
    return y


def _glq_apply_single(x, layer, prefix, cb, cb2, device):
    """Apply one set of GLQ buffers stored on the layer under `{name}{prefix}`.

    Tensors are guaranteed to live on ``device`` after
    ``process_weights_after_loading`` — no per-call ``.to(device)``.
    """
    Qidxs = getattr(layer, f'Qidxs{prefix}')
    SU = getattr(layer, f'SU{prefix}')
    SV = getattr(layer, f'SV{prefix}')
    wscale = getattr(layer, f'_glq_wscale{prefix}')
    has_stage2 = getattr(layer, f'_glq_has_stage2{prefix}')
    inv_rs = getattr(layer, f'_glq_inv_rs{prefix}')
    m_pad = getattr(layer, f'_glq_m_pad{prefix}')
    n_pad = getattr(layer, f'_glq_n_pad{prefix}')
    log_n = getattr(layer, f'_glq_log_n{prefix}')
    log_m = getattr(layer, f'_glq_log_m{prefix}')
    out_features = getattr(layer, f'_glq_out{prefix}')
    in_features = getattr(layer, f'_glq_in{prefix}')

    Qidxs2 = getattr(layer, f'Qidxs2{prefix}') if has_stage2 else None
    # Phase D N-stage: stage 3/4 tensors when _glq_n_stages >= 3 / 4.
    n_stages = getattr(layer, f'_glq_n_stages{prefix}', 2 if has_stage2 else 1)
    inv_rs2 = getattr(layer, f'_glq_inv_rs2{prefix}', 0.0)
    inv_rs3 = getattr(layer, f'_glq_inv_rs3{prefix}', 0.0)
    Qidxs3 = getattr(layer, f'Qidxs3{prefix}') if n_stages >= 3 else None
    Qidxs4 = getattr(layer, f'Qidxs4{prefix}') if n_stages >= 4 else None
    # Phase B block-diagonal metadata — set by process_weights_after_loading.
    block_diag_meta = getattr(layer, f'_glq_bd_meta{prefix}', None)
    return _glq_apply_shard(
        x, device, cb, cb2,
        Qidxs=Qidxs, SU=SU, SV=SV, wscale=wscale,
        has_stage2=has_stage2, inv_rs=inv_rs, Qidxs2=Qidxs2,
        out_features=out_features, in_features=in_features,
        m_pad=m_pad, n_pad=n_pad, log_n=log_n, log_m=log_m,
        Qidxs3=Qidxs3, inv_rs2=inv_rs2,
        Qidxs4=Qidxs4, inv_rs3=inv_rs3,
        block_diag_meta=block_diag_meta,
    )


def _glq_apply_e8p(x, layer):
    """E8P apply: one validated, torch.ops-dispatched (cudagraph-capturable) call per
    (shard), reusing E8RHTLinear._e8p_linear_apply. Single layer → one call; fused QKV/
    gate_up → one call per shard, concatenated (mirrors the shell fused loop)."""
    from glq.quantized_linear import E8RHTLinear
    _apply = E8RHTLinear._e8p_linear_apply
    grid = layer._glq_e8p_grid
    e81b_grid = layer._glq_e81b_grid

    # Block-diagonal RHT tensors are precomputed once in _setup_e8p_weights
    # (before compile/capture) and held on each meta dict, so dynamo lifts them
    # as frozen constants rather than tracing a per-forward torch.tensor alloc.
    # A pow2 n_pad decomposes to a single block → the C++ op takes the full RHT.
    def _blocks(meta):
        return meta['_bn'], meta['_bm'], meta['_bnm'], meta['_bmm']

    if getattr(layer, 'glq_is_fused', False):
        outs = []
        for i, meta in enumerate(layer._glq_e8p_meta):
            bn, bm, bnm, bmm = _blocks(meta)
            outs.append(_apply(
                x, layer.SV.get_shard(i), layer.SU.get_shard(i),
                layer.Qidxs_e8p.get_shard(i), layer.Qidxs2_e8p.get_shard(i),
                layer.Qidxs2_e81b.get_shard(i), grid, e81b_grid,
                meta['wscale'], meta['inv_rs'], meta['has_e8p2'], meta['has_e81b'],
                meta['in'], meta['out'], meta['n_pad'], meta['m_pad'],
                bn, bm, bnm, bmm,
                Qidxs3_e8p=layer.Qidxs3_e8p.get_shard(i),
                Qidxs3_e81b=layer.Qidxs3_e81b.get_shard(i),
                Qidxs4_e8p=layer.Qidxs4_e8p.get_shard(i),
                Qidxs4_e81b=layer.Qidxs4_e81b.get_shard(i),
                has_e8p3=meta['has_e8p3'], has_e81b3=meta['has_e81b3'],
                has_e8p4=meta['has_e8p4'], has_e81b4=meta['has_e81b4'],
                inv_rs2=meta['inv_rs2'], inv_rs3=meta['inv_rs3'],
                bias=None, out_dtype=x.dtype))
        return torch.cat(outs, dim=-1)
    meta = layer._glq_e8p_meta[0]
    bn, bm, bnm, bmm = _blocks(meta)
    return _apply(
        x, layer.SV, layer.SU, layer.Qidxs_e8p, layer.Qidxs2_e8p, layer.Qidxs2_e81b,
        grid, e81b_grid, meta['wscale'], meta['inv_rs'], meta['has_e8p2'], meta['has_e81b'],
        meta['in'], meta['out'], meta['n_pad'], meta['m_pad'],
        bn, bm, bnm, bmm,
        Qidxs3_e8p=layer.Qidxs3_e8p, Qidxs3_e81b=layer.Qidxs3_e81b,
        Qidxs4_e8p=layer.Qidxs4_e8p, Qidxs4_e81b=layer.Qidxs4_e81b,
        has_e8p3=meta['has_e8p3'], has_e81b3=meta['has_e81b3'],
        has_e8p4=meta['has_e8p4'], has_e81b4=meta['has_e81b4'],
        inv_rs2=meta['inv_rs2'], inv_rs3=meta['inv_rs3'],
        bias=None, out_dtype=x.dtype)


_GLQ_BATCH_OUT_RHT = os.environ.get("GLQ_TRELLIS_BATCH_OUT_RHT", "1") != "0"

# Largest output sub-block the SHARD-BATCHED output RHT can transform. Its kernel keeps the
# whole block in shared memory with a ping-pong pair of buffers (2 * bs * 4 B), so bs=8192
# is 64 KiB — inside the ~99 KiB per-block opt-in on sm_86 / sm_89 / sm_120, where the next
# power of two would need 128 KiB and cannot be allocated at all. glq_output_rht_shards_cuda
# enforces the same bound with a TORCH_CHECK; the two must stay in sync.
_S4B_MAX_OUT_BLOCK = 8192


def _trellis_yrht_rvq2_entry():
    """The stacked-RVQ (5-8 bpw) y_rht entry, or None on a build that predates it.

    Resolved by NAME, in both op-registry and pybind form, because the failure it guards is
    silent: the 1-stage ``..._yrht`` entry accepts every argument S4b already has and would
    run happily on a 2-stage layer, dropping the residual and serving 4 bpw quality with no
    error. None here makes _setup_trellis_weights disable S4b instead, so the per-shard path
    resolves its own ``_rvq2`` op and raises if that is missing too.
    """
    if (hasattr(torch.ops, "glq")
            and hasattr(torch.ops.glq, "fused_linear_trellis_3inst_yrht_rvq2")):
        return torch.ops.glq.fused_linear_trellis_3inst_yrht_rvq2
    from glq import inference_kernel as _ik
    _ik._try_load_cuda_ext()
    return getattr(_ik._glq_cuda, "glq_fused_linear_trellis_3inst_yrht_rvq2_cuda", None)


def _glq_apply_trellis(x, layer):
    """Trellis apply: one fused torch.ops call per shard, reusing the SAME staticmethod the
    HF path runs (E8RHTLinear._trellis_linear_apply) so serving and eager share one validated
    code path. Single layer → one call; fused QKV/gate_up → one call per shard, concatenated
    (mirrors _glq_apply_e8p). Bias is applied once by apply(), not per shard.

    S4b (fused 3INST layers, GLQ_TRELLIS_BATCH_OUT_RHT=0 kills): each shard's fused op
    stops at the y_rht seam and deposits into a shared (B, total_m) fp32 buffer; ONE
    shard-batched output-RHT launch then replaces the per-shard output RHTs AND the
    torch.cat (qkv 3→1 launches, gate/up 2→1)."""
    from glq.quantized_linear import E8RHTLinear
    _apply = E8RHTLinear._trellis_linear_apply

    # Block-diagonal RHT tensors are precomputed once in _setup_trellis_weights (before
    # compile/capture) and held on each meta dict, so dynamo lifts them as frozen constants
    # instead of tracing a per-forward torch.tensor CPU alloc (which aborts graph capture).
    def _blocks(meta):
        return meta['_bn'], meta['_bm'], meta['_bnm'], meta['_bmm']

    if getattr(layer, 'glq_is_fused', False):
        s4b = getattr(layer, '_glq_s4b', None)
        # S4b's shards-RHT op is CUDA-only; on CPU fall through to the per-shard loop,
        # which funnels into _trellis_linear_apply's CPU branch.
        if s4b is not None and _GLQ_BATCH_OUT_RHT and x.is_cuda:
            _has_ops = hasattr(torch.ops, "glq")
            if _has_ops and hasattr(torch.ops.glq, "fused_linear_trellis_3inst_yrht"):
                _yrht = torch.ops.glq.fused_linear_trellis_3inst_yrht
                _shards_rht = torch.ops.glq.output_rht_shards
            else:
                from glq import inference_kernel as _ik
                # require_cuda_ext, not a bare attribute reach: with the build failed this
                # is None, and the user's first sign of it was an AttributeError here rather
                # than the compiler error that actually explains it.
                _ext = _ik.require_cuda_ext("glq_fused_linear_trellis_3inst_yrht_cuda")
                _yrht = _ext.glq_fused_linear_trellis_3inst_yrht_cuda
                _shards_rht = _ext.glq_output_rht_shards_cuda
            # Stacked RVQ (5-8 bpw) deposits into the SAME y_rht buffer through the _rvq2
            # entry, so S4b's one batched output RHT covers both stages of every shard.
            # _setup_trellis_weights already refused to build s4b if this entry is missing.
            _yrht2 = _trellis_yrht_rvq2_entry() if s4b['has_s2'] else None
            xh = x.half().contiguous()
            total_m = s4b['total_m']
            y_rht = torch.empty((x.shape[0], total_m),
                                dtype=torch.float32, device=x.device)
            col = 0
            for i, meta in enumerate(layer._glq_trellis_meta):
                if not meta.get('loaded', True):
                    # Never-loaded shard (KV-shared k/v): exact-zero columns. y_rht
                    # is torch.empty, so the region must be zeroed explicitly; the
                    # output RHT maps zeros to zeros. Slice zero_() is graph-safe.
                    y_rht[:, col:col + meta['m_pad']].zero_()
                    col += meta['m_pad']
                    continue
                bn, _, bnm, _ = _blocks(meta)
                if meta['has_s2']:
                    _yrht2(xh, layer.SV.get_shard(i),
                           layer.trellis_packed.get_shard(i),
                           layer.trellis_packed2.get_shard(i),
                           bn, bnm, meta['wscale'], meta['inv_rs2'],
                           meta['in'], meta['n_pad'], meta['m_pad'], y_rht, col)
                else:
                    _yrht(xh, layer.SV.get_shard(i), layer.trellis_packed.get_shard(i),
                          bn, bnm, meta['wscale'], meta['in'], meta['n_pad'], meta['m_pad'],
                          y_rht, col)
                col += meta['m_pad']
            y = torch.empty((x.shape[0], total_m),
                            dtype=torch.float16, device=x.device)
            _shards_rht(y_rht, s4b['su_cat'], y, total_m,
                        s4b['shard_meta'], s4b['max_bs'])
            return y.to(x.dtype)

        outs = []
        for i, meta in enumerate(layer._glq_trellis_meta):
            if not meta.get('loaded', True):
                outs.append(torch.zeros(x.shape[0], meta['out'],
                                        dtype=x.dtype, device=x.device))
                continue
            bn, bm, bnm, bmm = _blocks(meta)
            # trellis_packed2/inv_resid_scale2 are KEYWORD arguments — the 14 positional args
            # above are the 1-stage signature, and the residual was appended to the shared
            # staticmethod precisely so these call sites keep their positional meaning.
            # Passing them unconditionally is safe: an absent stage is a numel-0 shard with
            # inv_rs2 == 0.0, which routes back to the 1-stage entry.
            outs.append(_apply(
                x, layer.SV.get_shard(i), layer.SU.get_shard(i),
                layer.trellis_packed.get_shard(i), layer.tlut.get_shard(i),
                bn, bm, bnm, bmm, meta['wscale'],
                meta['in'], meta['out'], meta['n_pad'], meta['m_pad'],
                bias=None, out_dtype=x.dtype,
                trellis_packed2=layer.trellis_packed2.get_shard(i),
                inv_resid_scale2=meta['inv_rs2']))
        return torch.cat(outs, dim=-1)

    meta = layer._glq_trellis_meta[0]
    bn, bm, bnm, bmm = _blocks(meta)
    return _apply(
        x, layer.SV, layer.SU, layer.trellis_packed, layer.tlut,
        bn, bm, bnm, bmm, meta['wscale'],
        meta['in'], meta['out'], meta['n_pad'], meta['m_pad'],
        bias=None, out_dtype=x.dtype,
        trellis_packed2=layer.trellis_packed2, inv_resid_scale2=meta['inv_rs2'])


class GLQLinearMethod(LinearMethodBase):
    """GLQ fused dequant+matmul linear method for vLLM.

    Weights stay compressed (int16 indices + sign vectors).
    Supports standard linear layers AND fused QKV (per-shard buffers).
    """

    def __init__(self, quant_config, bpw: int = 2, pre_fused: bool = False,
                 codebook_type: str = "e8_shell", block_diagonal: bool = True,
                 variant: str = "hyb", shard_groups=None):
        self.quant_config = quant_config
        self.bpw = bpw
        self.codebook_type = codebook_type
        # Trellis variant (hyb/3inst). Decides whether a tlut buffer exists: hyb loads a
        # (512, 2) tlut; 3inst is lookup-free — its tlut is registered ZERO-SIZE, which is
        # ALSO what routes _trellis_linear_apply to the no-tlut fused op (tlut.numel()==0).
        self.variant = variant
        # RHT layout for the e8p managed-param buffers. True (default) =
        # block-diagonal padding (mult-of-64 cols / mult-of-16 rows); False =
        # legacy full pow2 Hadamard (one block spanning the next pow2). The
        # shell path sizes via ``_glq_pad`` and self-corrects on load, so this
        # flag only affects how the e8p Qidxs buffers are pre-sized here.
        self.block_diagonal = block_diagonal
        # ``pre_fused``: the checkpoint stores this fused linear as ONE
        # jointly-quantized matrix (e.g. sarvam/Bailing's ``query_key_value``),
        # not as separate per-shard weights merged at load. A jointly-quantized
        # matrix has a single row-direction Hadamard spanning all output rows,
        # so it MUST be dequantized as a whole — it cannot be split into q/k/v
        # shards. Load it as a single (non-sharded) GLQ matrix; its dequant
        # output [q;k;v] is exactly what QKVParallelLinear consumes.
        self.pre_fused = pre_fused
        # ``shard_groups``: vLLM partition indices grouped per checkpoint matrix, for
        # fused layers whose partition structure differs from the checkpoint's (Qwen3.5's
        # in_proj_qkvz: four [2048] partitions but two quantized matrices [6144, 2048] —
        # the qkv matrix has ONE row-RHT spanning partitions 0-2 and cannot be split).
        # None for every classic fusion; qkv_proj / gate_up_proj map 1:1.
        self.shard_groups = tuple(tuple(g) for g in shard_groups) if shard_groups else None

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        # Coalesce vLLM partitions into checkpoint-matrix shards where the two
        # structures differ (see shard_groups in __init__). Everything downstream —
        # the trellis %32/%64 gate, per-shard buffer sizing, dequant metadata — must
        # see the checkpoint's shard shapes.
        shard_id_map = None
        if self.shard_groups and len(output_partition_sizes) > 1:
            shard_id_map = {
                (g if len(g) > 1 else g[0]): gi
                for gi, g in enumerate(self.shard_groups)}
            output_partition_sizes = [
                sum(output_partition_sizes[i] for i in g) for g in self.shard_groups]

        # A pre-fused checkpoint matrix (e.g. ``query_key_value``) is loaded as a
        # single non-sharded GLQ matrix even though vLLM's layer reports
        # multiple output partitions — see GLQLinearMethod.pre_fused.
        is_fused = len(output_partition_sizes) > 1 and not self.pre_fused
        layer.glq_is_fused = is_fused
        layer.glq_in_features = input_size_per_partition
        layer.glq_bpw = self.bpw
        is_e8p = (self.codebook_type == "e8p")
        layer.glq_is_e8p = is_e8p
        is_trellis = (self.codebook_type == "trellis")
        layer.glq_is_trellis = is_trellis
        # Trellis NEVER pads (m_pad == out_features, n_pad == in_features), so unlike e8p
        # there is no padding to hide an awkward shape behind: the kernel hard-requires
        # out % 32 and in % 64. A tensor-parallel split can make a shard violate that, so
        # refuse up front rather than serve garbage.
        if is_trellis:
            for _osz in output_partition_sizes:
                if _osz % 32 != 0 or input_size_per_partition % 64 != 0:
                    raise ValueError(
                        f"GLQ trellis needs out%32==0 and in%64==0 per shard, got out={_osz}, "
                        f"in={input_size_per_partition} (trellis never pads). Reduce the "
                        f"tensor-parallel size, or use --codebook e8p for this model.")
            if self.variant == "hyb" and int(self.bpw) >= 5:
                # Stacked RVQ has no 2-stage HYB kernel and never will — the fused entries
                # take no tlut. `_trellis_linear_apply` raises on HYB+stage2, but that would
                # fire mid-forward; refuse at load instead.
                raise ValueError(
                    f"GLQ trellis {int(self.bpw)} bpw needs variant 3inst — stacked RVQ has "
                    "no 2-stage HYB decode. Re-quantize with GLQ_TRELLIS_VARIANT=3inst.")

        weight_loader = extra_weight_attrs.get("weight_loader")

        if is_fused and is_trellis:
            # Fused QKV / gate_up for trellis: per-shard compressed buffers. trellis_packed's
            # 2-D shape [(m/16)*(n/16), 16R] does not fit GLQShardedParameter's
            # (m_pad, inner_dim) convention, so use the sentinel escape hatch — empty(0), which
            # the loader's empty_like() replaces with the checkpoint's exact tensor. That is
            # safe here (and ONLY here): GLQShardedParameter keeps its buffers in a private
            # _shard_data list vLLM doesn't manage, unlike a plain nn.Parameter.
            # SV is PER-SHARD: q/k/v get independent random Hadamards despite sharing the
            # input dim, so each shard carries a full n_pad-length SV.
            layer.glq_shard_sizes = output_partition_sizes
            layer.glq_num_shards = len(output_partition_sizes)
            n_pad = input_size_per_partition            # trellis never pads
            ops = output_partition_sizes
            layer.trellis_packed = GLQShardedParameter(
                ops, 1, torch.int16, weight_loader=weight_loader, sentinel=True)
            # Stacked-RVQ residual (5-8 bpw). sentinel=True does double duty: the buffer is
            # shape-agnostic (the loader resizes it to whatever K2 the checkpoint carries),
            # AND get_shard(i).numel() == 0 becomes the per-shard "no stage 2" test — which
            # also covers a never-loaded KV-shared shard without a separate flag.
            layer.trellis_packed2 = GLQShardedParameter(
                ops, 1, torch.int16, weight_loader=weight_loader, sentinel=True)
            layer.inv_resid_scale2 = GLQShardedParameter(
                [1] * len(ops), 0, torch.float32, weight_loader=weight_loader)
            layer.tlut = GLQShardedParameter(
                ops, 1, torch.float16, weight_loader=weight_loader, sentinel=True)
            layer.SU = GLQShardedParameter(ops, -1, torch.float16, weight_loader=weight_loader)
            layer.SV = GLQShardedParameter([n_pad] * len(ops), -1, torch.float16,
                                           weight_loader=weight_loader)
            layer.Wscale = GLQShardedParameter([1] * len(ops), 0, torch.float32,
                                               weight_loader=weight_loader)
            layer.glq_n_pad = n_pad
        elif is_fused and is_e8p:
            # Fused QKV/gate_up for e8p: per-shard int64 TC-packed buffers. The
            # GLQShardedParameter loaders use empty_like, so sentinel=True placeholders
            # are replaced by the loaded q/k/v (or gate/up) Qidxs_e8p on load.
            layer.glq_shard_sizes = output_partition_sizes
            layer.glq_num_shards = len(output_partition_sizes)
            # block-diag (default) pads to a mult-of-64; legacy pow2 checkpoints
            # (block_diagonal=False) pad the input dim to the next power of two.
            n_pad = (_e8p_pad(input_size_per_partition, 64)
                     if self.block_diagonal else _glq_pad(input_size_per_partition))
            ops = output_partition_sizes
            layer.Qidxs_e8p = GLQShardedParameter(ops, 1, torch.int64,
                                                  weight_loader=weight_loader, sentinel=True)
            layer.Qidxs2_e8p = GLQShardedParameter(ops, 1, torch.int64,
                                                   weight_loader=weight_loader, sentinel=True)
            layer.Qidxs2_e81b = GLQShardedParameter(ops, 1, torch.int64,
                                                    weight_loader=weight_loader, sentinel=True)
            # Stage-3/4 residual buffers (5-8 bpw) — sentinel: each shard resizes to
            # whatever its checkpoint key carries (E8P or E81B), or stays numel-0.
            layer.Qidxs3_e8p = GLQShardedParameter(ops, 1, torch.int64,
                                                   weight_loader=weight_loader, sentinel=True)
            layer.Qidxs3_e81b = GLQShardedParameter(ops, 1, torch.int64,
                                                    weight_loader=weight_loader, sentinel=True)
            layer.Qidxs4_e8p = GLQShardedParameter(ops, 1, torch.int64,
                                                   weight_loader=weight_loader, sentinel=True)
            layer.Qidxs4_e81b = GLQShardedParameter(ops, 1, torch.int64,
                                                    weight_loader=weight_loader, sentinel=True)
            layer.SU = GLQShardedParameter(ops, -1, torch.float16, weight_loader=weight_loader)
            layer.SV = GLQShardedParameter([n_pad] * len(ops), -1, torch.float16,
                                           weight_loader=weight_loader)
            layer.Wscale = GLQShardedParameter([1] * len(ops), 0, torch.float32,
                                               weight_loader=weight_loader)
            layer.inv_resid_scale = GLQShardedParameter([1] * len(ops), 0, torch.float32,
                                                        weight_loader=weight_loader)
            layer.inv_resid_scale2 = GLQShardedParameter([1] * len(ops), 0, torch.float32,
                                                         weight_loader=weight_loader)
            layer.inv_resid_scale3 = GLQShardedParameter([1] * len(ops), 0, torch.float32,
                                                         weight_loader=weight_loader)
            layer.glq_n_pad = n_pad
        elif is_fused:
            # Fused QKV: use GLQShardedParameter for per-shard storage
            layer.glq_shard_sizes = output_partition_sizes
            layer.glq_num_shards = len(output_partition_sizes)
            n_pad = _glq_pad(input_size_per_partition)
            n_blocks = n_pad // 8

            # Each GLQ buffer is a GLQShardedParameter that routes shard_id
            layer.Qidxs = GLQShardedParameter(
                output_partition_sizes, n_blocks, torch.int16, weight_loader=weight_loader)
            # SU is a 1D sign vector of size m_pad per shard — use -1 as sentinel
            # to allocate per-shard with correct padded size
            layer.SU = GLQShardedParameter(
                output_partition_sizes, -1, torch.float16, weight_loader=weight_loader)
            # SV is per-shard too: the quantizer uses an independent random
            # Hadamard rotation per layer, so q/k/v have different SV vectors
            # even though they share the input dim. Each shard stores a full
            # n_pad-length SV; reuse GLQShardedParameter with
            # shard_sizes=[n_pad]*num_shards to get that layout.
            layer.SV = GLQShardedParameter(
                [n_pad] * len(output_partition_sizes), -1, torch.float16,
                weight_loader=weight_loader)
            layer.Wscale = GLQShardedParameter(
                [1] * len(output_partition_sizes), 0, torch.float32, weight_loader=weight_loader)
            layer.Qidxs2 = GLQShardedParameter(
                output_partition_sizes, n_blocks, torch.int16, weight_loader=weight_loader)
            layer.inv_resid_scale = GLQShardedParameter(
                [1] * len(output_partition_sizes), 0, torch.float32, weight_loader=weight_loader)
            # Stage 3/4 indices: sentinel-allocate (empty(0) per shard) — the
            # loader auto-resizes on first store, so layers with bpw < 5/7
            # never materialise these tensors. inv_resid_scale2/3 stay
            # full-size (scalar): process_weights_after_loading reads them
            # as the "stage exists?" gate.
            layer.Qidxs3 = GLQShardedParameter(
                output_partition_sizes, n_blocks, torch.int16,
                weight_loader=weight_loader, sentinel=True)
            layer.inv_resid_scale2 = GLQShardedParameter(
                [1] * len(output_partition_sizes), 0, torch.float32, weight_loader=weight_loader)
            layer.Qidxs4 = GLQShardedParameter(
                output_partition_sizes, n_blocks, torch.int16,
                weight_loader=weight_loader, sentinel=True)
            layer.inv_resid_scale3 = GLQShardedParameter(
                [1] * len(output_partition_sizes), 0, torch.float32, weight_loader=weight_loader)

            layer.glq_n_pad = n_pad

        # Dummy weight param so vLLM code that accesses layer.weight
        # (e.g. mamba_mixer2.py) doesn't crash during __init__
        if not hasattr(layer, 'weight'):
            layer.weight = _make_glq_param(torch.empty(1, dtype=params_dtype))

        if not is_fused:
            # Standard: single set of GLQ buffers (no suffix)
            out_sz = sum(output_partition_sizes)
            layer.glq_out_features = out_sz
            if is_trellis:
                # FULL-SIZE registration (same invariant as the e8p stage-2 note below): a
                # plain nn.Parameter must be allocated at the checkpoint's exact shape so the
                # loader takes the in-place ``copy_`` branch and keeps the CUDA storage from
                # create_weights. A shape mismatch sends it down ``param.data =
                # empty_like(loaded)``, which strands .data on CPU — vLLM then restores its
                # registered param after process_weights, reverting the move, and the kernel
                # aborts on a CPU tensor at cudagraph capture.
                m_pad, n_pad = out_sz, input_size_per_partition   # trellis never pads
                # Both stage rates come from the quantizer's own recipe, never from bpw
                # directly: above 4 bpw the layer is stacked RVQ (K=4 primary + K=bpw-4
                # residual), so `16 * bpw` would size stage 1 at 96 cols against a 64-col
                # checkpoint and trip exactly the CPU-stranding path described above. Sharing
                # trellis_rvq_recipe with the quantizer is what keeps the serving layout from
                # drifting from the storage layout.
                from glq.trellis import trellis_rvq_recipe
                _K1, *_rest = trellis_rvq_recipe(int(self.bpw))   # packed cols == 16*K
                _K2 = _rest[0] if _rest else 0
                _rows = (m_pad // 16) * (n_pad // 16)
                layer.trellis_packed = _make_glq_param(torch.zeros(
                    _rows, 16 * _K1, dtype=torch.int16))
                # Stage 2 is FULL-SIZE when the recipe has one (same in-place-copy_ invariant)
                # and 0-size otherwise — never a small placeholder, because numel()==0 is what
                # the decode uses to decide the stage is absent.
                layer.trellis_packed2 = _make_glq_param(
                    torch.zeros(_rows, 16 * _K2, dtype=torch.int16) if _K2
                    else torch.zeros(0, dtype=torch.int16))
                layer.inv_resid_scale2 = _make_glq_param(
                    torch.zeros((), dtype=torch.float32))
                # hyb: full-size (512, 2) tlut, loaded from the checkpoint. 3inst: ZERO-SIZE —
                # no checkpoint key exists, and numel()==0 is what routes the apply to the
                # no-tlut lookup-free op. (A full-size zeros tlut here would silently take
                # the HYB path with a garbage table.)
                layer.tlut = _make_glq_param(
                    torch.zeros(512, 2, dtype=torch.float16) if self.variant == "hyb"
                    else torch.zeros(0, dtype=torch.float16))
                layer.SU = _make_glq_param(torch.ones(m_pad, dtype=torch.float16))
                layer.SV = _make_glq_param(torch.ones(n_pad, dtype=torch.float16))
                layer.Wscale = _make_glq_param(torch.ones((), dtype=torch.float32))
            elif is_e8p:
                # Block-diagonal dims (= the checkpoint shape; equals _glq_pad for pow2 dims).
                # Legacy pow2 checkpoints (block_diagonal=False) sized every dim to
                # the next power of two, so size the buffers the same way to load them.
                if self.block_diagonal:
                    m_pad, n_pad = _e8p_pad(out_sz, 16), _e8p_pad(input_size_per_partition, 64)
                else:
                    m_pad, n_pad = _glq_pad(out_sz), _glq_pad(input_size_per_partition)
                mp16, nb64 = max(m_pad // 16, 1), max(n_pad // 64, 1)
                layer.Qidxs_e8p = _make_glq_param(
                    torch.zeros(mp16, nb64, 8, 4, dtype=torch.int64))
                layer.SU = _make_glq_param(torch.ones(m_pad, dtype=torch.float16))
                layer.SV = _make_glq_param(torch.ones(n_pad, dtype=torch.float16))
                layer.Wscale = _make_glq_param(torch.ones((), dtype=torch.float32))
                layer.inv_resid_scale = _make_glq_param(torch.zeros((), dtype=torch.float32))
                # Stage-2 residual: register at the FINAL shape the checkpoint
                # carries so the loader takes the in-place ``copy_`` branch (shape
                # match) and keeps the create_weights CUDA storage. The empty(0)
                # sentinel path would force ``param.data = empty_like(loaded)``,
                # repointing .data at fresh CPU storage; for a registered
                # nn.Parameter vLLM manages/restores .data, so a later move back
                # to CUDA is reverted and the decompress kernel aborts on a CPU
                # tensor at cudagraph capture. (The fused GLQShardedParameter path
                # is immune — it moves its private ``_shard_data`` list, not a
                # managed param.) Residual stages 2/3/4 (bpw 2-8): each is E8P
                # (TC-packed (mp16,nb64,8,4)) or E81B ((m_pad,nb64)) — stage k is
                # E81B only as the final stage of odd bpw. (mirror _e8p_stage_is_e81b)
                _nf = int(self.bpw) // 2
                _st = [False] * _nf + ([True] if int(self.bpw) % 2 == 1 else [])

                def _res_buf(k):  # residual stage k=1/2/3 -> (Qidxs{k+1}_e8p, _e81b)
                    act = len(_st) > k
                    e8p = (torch.zeros(mp16, nb64, 8, 4, dtype=torch.int64)
                           if act and not _st[k] else torch.empty(0, dtype=torch.int64))
                    e81b = (torch.zeros(m_pad, nb64, dtype=torch.int64)
                            if act and _st[k] else torch.empty(0, dtype=torch.int64))
                    return _make_glq_param(e8p), _make_glq_param(e81b)

                layer.Qidxs2_e8p, layer.Qidxs2_e81b = _res_buf(1)
                layer.Qidxs3_e8p, layer.Qidxs3_e81b = _res_buf(2)
                layer.Qidxs4_e8p, layer.Qidxs4_e81b = _res_buf(3)
                layer.inv_resid_scale2 = _make_glq_param(torch.zeros((), dtype=torch.float32))
                layer.inv_resid_scale3 = _make_glq_param(torch.zeros((), dtype=torch.float32))
            else:
                m_pad, n_pad = _register_glq_buffers(
                    layer, '', out_sz, input_size_per_partition)
            layer.glq_m_pad = m_pad
            layer.glq_n_pad = n_pad

        # Group-coalesced fusions: hand every sharded buffer the id map so the loader
        # can normalize vLLM's shard ids — the GDN mapper sends a TUPLE (0, 1, 2) for
        # in_proj_qkv and the int 3 for in_proj_z, and BasevLLMParameter's
        # _shard_id_as_int asserts on a tuple.
        if shard_id_map is not None:
            for _p in layer._parameters.values():
                if isinstance(_p, GLQShardedParameter):
                    _p._shard_id_map = shard_id_map

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Set up codebook and cache scalars. Dequant Mamba layers to dense."""
        device = next(layer.parameters()).device
        bpw = getattr(layer, 'glq_bpw', 2)

        if getattr(layer, 'glq_is_trellis', False):
            self._setup_trellis_weights(layer, device)
            return

        if getattr(layer, 'glq_is_e8p', False):
            self._setup_e8p_weights(layer, device)
            return

        # NOTE: a previous Mamba dequant fallback (matched on
        # ``layer.weight.numel() <= 1``) accidentally caught our own dummy
        # weight stub from ``create_weights``, dequantising every non-fused
        # GLQ linear back to bf16 and silently bypassing the kernel path.
        # That fallback was removed (sglang fork reverted the equivalent
        # commit). If a future model genuinely needs dense fallback, gate
        # it on a model-specific class check rather than a generic numel
        # heuristic.

        # Ensure shared codebook is on the right device
        # Determine max_bpw across all shards. Stage 3/4 imply 5+ bpw.
        max_bpw = 2
        if getattr(layer, 'glq_is_fused', False):
            for i in range(layer.glq_num_shards):
                inv_rs = layer.inv_resid_scale.get_shard(i).item()
                inv_rs2 = (layer.inv_resid_scale2.get_shard(i).item()
                           if hasattr(layer, 'inv_resid_scale2') else 0.0)
                if inv_rs2 != 0.0:
                    max_bpw = max(max_bpw, max(bpw, 5))
                elif inv_rs != 0.0:
                    max_bpw = max(max_bpw, bpw)
        else:
            inv_rs = layer.inv_resid_scale.item()
            inv_rs2 = (layer.inv_resid_scale2.item()
                       if hasattr(layer, 'inv_resid_scale2') else 0.0)
            if inv_rs2 != 0.0:
                max_bpw = max(bpw, 5)
            elif inv_rs != 0.0:
                max_bpw = bpw

        _ensure_codebook(device, max_bpw=max_bpw)
        _try_load_cuda_ext()

        # Ensure all weight tensors are on GPU (includes Phase D stage 3/4).
        # For ``GLQShardedParameter``, the per-shard buffers live in
        # ``_shard_data`` (a Python list); moving the outer ``.data`` to
        # GPU does not propagate, so we walk the list explicitly.
        # Without this, every ``layer.Qidxs.get_shard(i)`` call returns
        # a CPU tensor and ``_glq_apply_shard`` triggers an implicit
        # ``.to(device)`` per call → ~1600 redundant ``aten::copy_``
        # dispatches per decode token on Gemma-4-E2B.
        for attr in ['Qidxs', 'SU', 'SV', 'Wscale', 'Qidxs2', 'inv_resid_scale',
                     'Qidxs3', 'inv_resid_scale2', 'Qidxs4', 'inv_resid_scale3']:
            t = getattr(layer, attr, None)
            if t is None:
                continue
            if isinstance(t, GLQShardedParameter):
                for i, sd in enumerate(t._shard_data):
                    if sd.device != device:
                        t._shard_data[i] = sd.to(device)
            elif hasattr(t, 'device') and t.device != device:
                setattr(layer, attr, torch.nn.Parameter(t.data.to(device), requires_grad=False))

        # Cache scalars for all shards
        if getattr(layer, 'glq_is_fused', False):
            layer._glq_shard_meta = []
            # Phase B: recover actual (possibly non-pow2) shard shapes from the
            # loaded per-shard Qidxs buffers. At register time we sized to pow2;
            # the weight loader overwrote with whatever the checkpoint contained.
            for i in range(layer.glq_num_shards):
                out_sz = layer.glq_shard_sizes[i]
                qidxs_i = layer.Qidxs.get_shard(i)
                if qidxs_i.dim() == 2:
                    m_pad = qidxs_i.shape[0]
                    n_pad = qidxs_i.shape[1] * 8
                else:
                    m_pad = _glq_pad(out_sz)
                    n_pad = layer.glq_n_pad
                inv_rs_val = layer.inv_resid_scale.get_shard(i).item()
                # Phase D: detect active stage count from non-zero inv_resid_scale*.
                inv_rs2_val = (layer.inv_resid_scale2.get_shard(i).item()
                               if hasattr(layer, 'inv_resid_scale2') else 0.0)
                inv_rs3_val = (layer.inv_resid_scale3.get_shard(i).item()
                               if hasattr(layer, 'inv_resid_scale3') else 0.0)
                if inv_rs3_val != 0.0:
                    n_stages = 4
                elif inv_rs2_val != 0.0:
                    n_stages = 3
                elif inv_rs_val != 0.0:
                    n_stages = 2
                else:
                    n_stages = 1
                is_bd, blocks_m, blocks_n = _detect_block_diag(m_pad, n_pad)
                bd_meta = None
                if is_bd:
                    bd_meta = {
                        "blocks_n_tensor": torch.tensor(blocks_n, dtype=torch.int64, device='cpu'),
                        "blocks_m_tensor": torch.tensor(blocks_m, dtype=torch.int64, device='cpu'),
                        "blocks_n_meta_gpu": _pack_block_meta(blocks_n).to(device, non_blocking=True),
                        "blocks_m_meta_gpu": _pack_block_meta(blocks_m).to(device, non_blocking=True),
                    }
                layer._glq_shard_meta.append({
                    'wscale': layer.Wscale.get_shard(i).item(),
                    'has_stage2': inv_rs_val != 0.0,
                    'inv_rs': inv_rs_val,
                    'n_stages': n_stages,
                    'inv_rs2': inv_rs2_val,
                    'inv_rs3': inv_rs3_val,
                    'out': out_sz,
                    'in': layer.glq_in_features,
                    'm_pad': m_pad,
                    'n_pad': n_pad,
                    'log_n': int(math.log2(n_pad)) if _is_pow2(n_pad) else 0,
                    'log_m': int(math.log2(m_pad)) if _is_pow2(m_pad) else 0,
                    'bd_meta': bd_meta,
                })
        else:
            inv_rs = layer.inv_resid_scale.item()
            layer._glq_wscale = layer.Wscale.item()
            layer._glq_has_stage2 = inv_rs != 0.0
            layer._glq_inv_rs = inv_rs
            # Phase D: detect N-stage from non-zero inv_resid_scale*.
            inv_rs2 = (layer.inv_resid_scale2.item()
                       if hasattr(layer, 'inv_resid_scale2') else 0.0)
            inv_rs3 = (layer.inv_resid_scale3.item()
                       if hasattr(layer, 'inv_resid_scale3') else 0.0)
            if inv_rs3 != 0.0:
                layer._glq_n_stages = 4
            elif inv_rs2 != 0.0:
                layer._glq_n_stages = 3
            elif inv_rs != 0.0:
                layer._glq_n_stages = 2
            else:
                layer._glq_n_stages = 1
            layer._glq_inv_rs2 = inv_rs2
            layer._glq_inv_rs3 = inv_rs3
            # Update dims from actual loaded Qidxs shape (auto-resize may have changed them)
            if hasattr(layer, 'Qidxs') and layer.Qidxs.dim() == 2:
                layer._glq_m_pad = layer.Qidxs.shape[0]
                layer._glq_n_pad = layer.Qidxs.shape[1] * 8
                layer._glq_out = layer.glq_out_features
                layer._glq_in = layer.glq_in_features
            else:
                layer._glq_m_pad = layer.glq_m_pad
                layer._glq_n_pad = layer.glq_n_pad
                layer._glq_out = layer.glq_out_features
                layer._glq_in = layer.glq_in_features
            # Phase B: detect block-diag from the loaded (possibly non-pow2)
            # buffer shape, build block decomposition + packed metadata so
            # the forward path can dispatch to glq_fused_linear_block_diag_cuda.
            is_bd, blocks_m, blocks_n = _detect_block_diag(
                layer._glq_m_pad, layer._glq_n_pad)
            if is_bd:
                layer._glq_bd_meta = {
                    "blocks_n_tensor": torch.tensor(blocks_n, dtype=torch.int64, device='cpu'),
                    "blocks_m_tensor": torch.tensor(blocks_m, dtype=torch.int64, device='cpu'),
                    "blocks_n_meta_gpu": _pack_block_meta(blocks_n).to(device, non_blocking=True),
                    "blocks_m_meta_gpu": _pack_block_meta(blocks_m).to(device, non_blocking=True),
                }
                layer._glq_log_n = (int(math.log2(layer._glq_n_pad))
                                    if _is_pow2(layer._glq_n_pad) else 0)
                layer._glq_log_m = (int(math.log2(layer._glq_m_pad))
                                    if _is_pow2(layer._glq_m_pad) else 0)
            else:
                layer._glq_bd_meta = None
                layer._glq_log_n = int(math.log2(layer._glq_n_pad))
                layer._glq_log_m = int(math.log2(layer._glq_m_pad))

        # Remove weight_loader from params — no longer needed after loading,
        # and function references prevent vLLM v1 serialization
        for name, param in layer.named_parameters():
            try:
                if hasattr(param, 'weight_loader') and not isinstance(
                    type(param).__dict__.get('weight_loader'), property
                ):
                    del param.weight_loader
            except (AttributeError, TypeError):
                pass

    def _setup_e8p_weights(self, layer, device):
        """e8p: cache codebook grids + per-(shard) scalars/flags. Block-diag dims are read
        back from the loaded Qidxs shape in ``_meta`` (m_pad=rows*16, n_pad=cols*64), so a
        block-diag or a legacy pow2 checkpoint both resolve to their stored padded dims."""
        grid_cb, e81b_cb = _ensure_codebook(device, max_bpw=8, codebook_type="e8p")
        _try_load_cuda_ext()
        layer._glq_e8p_grid = grid_cb.grid_packed_abs.to(device)
        layer._glq_e81b_grid = e81b_cb.e81b_grid.to(device) if e81b_cb is not None else None

        # Move e8p buffers to device (GLQShardedParameter per-shard lists + plain params).
        for attr in ['Qidxs_e8p', 'Qidxs2_e8p', 'Qidxs2_e81b',
                     'Qidxs3_e8p', 'Qidxs3_e81b', 'Qidxs4_e8p', 'Qidxs4_e81b',
                     'SU', 'SV', 'Wscale',
                     'inv_resid_scale', 'inv_resid_scale2', 'inv_resid_scale3']:
            t = getattr(layer, attr, None)
            if t is None:
                continue
            if isinstance(t, GLQShardedParameter):
                for i, sd in enumerate(t._shard_data):
                    if sd.device != device:
                        t._shard_data[i] = sd.to(device)
            elif hasattr(t, 'device') and t.device != device:
                # Move the data IN PLACE — keep the same registered Parameter
                # object. ``setattr(layer, attr, nn.Parameter(...))`` creates a
                # NEW object; vLLM still holds the original (CPU) param it
                # registered at build time and effectively reverts ``layer.attr``
                # back to it after process_weights, so the moved data is lost and
                # the decompress kernel aborts on a CPU tensor (confirmed on the
                # non-fused stage-2 Qidxs2_e8p, which the loader resized via
                # ``empty_like(loaded)`` onto CPU). Mutating ``.data`` preserves
                # object identity — as the full-size Qidxs_e8p and the fused
                # ``_shard_data`` moves already do — so the move sticks.
                t.data = t.data.to(device)

        def _meta(Qe8p, Q2e8p, Q2e81b, Q3e8p, Q3e81b, Q4e8p, Q4e81b,
                  wscale, inv_rs, inv_rs2, inv_rs3, out_sz):
            def _nz(t):
                return bool(t is not None and t.numel() > 0)
            return {
                'wscale': wscale, 'inv_rs': inv_rs, 'inv_rs2': inv_rs2, 'inv_rs3': inv_rs3,
                'has_e8p2': _nz(Q2e8p), 'has_e81b': _nz(Q2e81b),
                'has_e8p3': _nz(Q3e8p), 'has_e81b3': _nz(Q3e81b),
                'has_e8p4': _nz(Q4e8p), 'has_e81b4': _nz(Q4e81b),
                'm_pad': Qe8p.shape[0] * 16, 'n_pad': Qe8p.shape[1] * 64,
                'out': out_sz, 'in': layer.glq_in_features,
            }

        if getattr(layer, 'glq_is_fused', False):
            layer._glq_e8p_meta = [
                _meta(layer.Qidxs_e8p.get_shard(i), layer.Qidxs2_e8p.get_shard(i),
                      layer.Qidxs2_e81b.get_shard(i),
                      layer.Qidxs3_e8p.get_shard(i), layer.Qidxs3_e81b.get_shard(i),
                      layer.Qidxs4_e8p.get_shard(i), layer.Qidxs4_e81b.get_shard(i),
                      layer.Wscale.get_shard(i).item(),
                      layer.inv_resid_scale.get_shard(i).item(),
                      layer.inv_resid_scale2.get_shard(i).item(),
                      layer.inv_resid_scale3.get_shard(i).item(), layer.glq_shard_sizes[i])
                for i in range(layer.glq_num_shards)]
        else:
            layer._glq_e8p_meta = [_meta(
                layer.Qidxs_e8p, layer.Qidxs2_e8p, layer.Qidxs2_e81b,
                layer.Qidxs3_e8p, layer.Qidxs3_e81b, layer.Qidxs4_e8p, layer.Qidxs4_e81b,
                layer.Wscale.item(), layer.inv_resid_scale.item(),
                layer.inv_resid_scale2.item(), layer.inv_resid_scale3.item(),
                layer.glq_out_features)]

        # Precompute the block-diagonal RHT tensors ONCE, here in
        # process_weights_after_loading — *before* torch.compile/cudagraph
        # capture — mirroring the shell block-diag path (``_glq_bd_meta``).
        # Building them lazily inside apply() would make dynamo trace the
        # ``torch.tensor(...)`` CPU allocation into the captured graph, and the
        # resulting CPU tensor triggers "Cannot copy between CPU and CUDA
        # tensors during CUDA graph capture". As stable layer-held constants the
        # inductor pass lifts them as frozen graph inputs instead. ``_bn``/``_bm``
        # stay on CPU (the C++ op reads block sizes host-side via data_ptr); the
        # packed ``_bnm``/``_bmm`` are GPU int32 (the multiblock kernel reads them).
        from glq.hadamard import _block_decompose as _bd
        from glq.quantized_linear import _pack_block_meta as _pbm
        for meta in layer._glq_e8p_meta:
            bn = _bd(meta['n_pad'])
            bm = _bd(meta['m_pad'])
            meta['_bn'] = torch.tensor(bn, dtype=torch.int64, device='cpu')
            meta['_bm'] = torch.tensor(bm, dtype=torch.int64, device='cpu')
            meta['_bnm'] = _pbm(bn).to(device)
            meta['_bmm'] = _pbm(bm).to(device)

        # Drop weight_loaders (function refs break vLLM v1 serialization).
        for _name, param in layer.named_parameters():
            try:
                if hasattr(param, 'weight_loader') and not isinstance(
                        type(param).__dict__.get('weight_loader'), property):
                    del param.weight_loader
            except (AttributeError, TypeError):
                pass

    def _setup_trellis_weights(self, layer, device):
        """Post-load setup for the QTIP-trellis path (mirrors _setup_e8p_weights).

        Simpler than e8p in two ways: there is no codebook OBJECT to cache (the fused op takes
        only the ``tlut`` tensor), and there is exactly one scalar (Wscale) and zero stage
        flags. Everything that could sync or allocate on the host is hoisted here, so apply()
        is pure tensor work and captures cleanly.
        """
        fused = getattr(layer, 'glq_is_fused', False)
        n_shards = layer.glq_num_shards if fused else 1

        # (1) Move data to the device IN PLACE. Re-binding ``layer.attr = nn.Parameter(...)``
        # would create a NEW object; vLLM still holds the CPU param it registered at build
        # time and effectively restores it after process_weights, so the move is lost and the
        # kernel aborts on a CPU tensor at capture. Mutating .data (or GLQShardedParameter's
        # private _shard_data list) preserves object identity, so the move sticks.
        for attr in ('trellis_packed', 'trellis_packed2', 'inv_resid_scale2',
                     'tlut', 'SU', 'SV', 'Wscale'):
            t = getattr(layer, attr, None)
            if t is None:
                continue
            if isinstance(t, GLQShardedParameter):
                for i, sd in enumerate(t._shard_data):
                    if sd.device != device:
                        t._shard_data[i] = sd.to(device)
            elif hasattr(t, 'device') and t.device != device:
                t.data = t.data.to(device)

        # (2) Hoist every host-sync scalar into per-shard metadata. The ONLY .item() in the
        # trellis path happens here, once — never in apply().
        in_f = layer.glq_in_features
        if fused:
            # 'loaded': gemma-4 E-series KV-shared layers have NO k/v weights in the
            # checkpoint, yet vLLM builds the full q/k/v QKVParallelLinear for every
            # layer — those shards stay at their sentinel init (numel-0 packed,
            # Wscale 0). apply() emits exact-zero columns for them (attention
            # discards those columns), mirroring the shell path's zeros semantics.
            # has_s2 and inv_rs2 resolve TOGETHER, in this one expression. The e8p stage-3/4
            # silent drop came from a flag that said "stage present" beside a scale still at
            # 0.0, resolved under a different condition — the stage then vanished with no
            # error. Keeping them in one place makes that state unrepresentable.
            layer._glq_trellis_meta = [{
                'wscale': float(layer.Wscale.get_shard(i).item()),
                'in': in_f,
                'out': int(layer.glq_shard_sizes[i]),
                'n_pad': int(layer.glq_n_pad),
                'm_pad': int(layer.glq_shard_sizes[i]),   # trellis never pads
                'loaded': layer.trellis_packed.get_shard(i).numel() > 0,
                'has_s2': layer.trellis_packed2.get_shard(i).numel() > 0,
                'inv_rs2': (float(layer.inv_resid_scale2.get_shard(i).item())
                            if layer.trellis_packed2.get_shard(i).numel() > 0 else 0.0),
            } for i in range(n_shards)]
        else:
            _has_s2 = layer.trellis_packed2.numel() > 0
            layer._glq_trellis_meta = [{
                'wscale': float(layer.Wscale.item()),
                'in': in_f,
                'out': int(layer.glq_out_features),
                'n_pad': int(layer.glq_n_pad),
                'm_pad': int(layer.glq_m_pad),
                'loaded': True,
                'has_s2': _has_s2,
                'inv_rs2': float(layer.inv_resid_scale2.item()) if _has_s2 else 0.0,
            }]

        # (2b) Load-time invariant: what the checkpoint carries must match the recipe the
        # buffers were sized from. vLLM has no dense fallback — unlike the HF path, which can
        # warn and decode in torch — so a layer that disagrees would silently serve
        # stage-1-only output at 4 bpw quality. Failing at load turns that whole class into an
        # error with a cause attached, and leaves has_s2 uniform across the loaded shards,
        # which the S4b gate in (3b) relies on. A zero scale beside a present buffer is the
        # same bug wearing a different mask, so check both directions and both fields.
        from glq.trellis import trellis_rvq_recipe
        _bpw = int(getattr(layer, 'glq_bpw', 2))
        _want_s2 = len(trellis_rvq_recipe(_bpw)) > 1
        for i, meta in enumerate(layer._glq_trellis_meta):
            if not meta.get('loaded', True):
                continue      # KV-shared shard: no weights at all, not a half-written one
            if _want_s2 and not meta['has_s2']:
                raise RuntimeError(
                    f"GLQ trellis {_bpw} bpw shard {i}: trellis_packed2 is missing, so the "
                    "residual stage would be dropped and the layer would serve 4 bpw quality. "
                    "Re-export the checkpoint with a glq that writes stacked-RVQ storage.")
            if _want_s2 and meta['inv_rs2'] == 0.0:
                raise RuntimeError(
                    f"GLQ trellis {_bpw} bpw shard {i}: trellis_packed2 is present but "
                    "inv_resid_scale2 is 0.0 — the residual would decode to nothing. The "
                    "checkpoint is half-written.")
            if not _want_s2 and meta['has_s2']:
                raise RuntimeError(
                    f"GLQ trellis {_bpw} bpw shard {i}: the checkpoint carries a "
                    "trellis_packed2 the recipe has no stage for. quantization_config bpw "
                    "and the stored stage layout disagree.")

        # (3) Precompute the block-diagonal RHT tensors ONCE, here — *before*
        # torch.compile/cudagraph capture. Building them lazily inside apply() would make
        # dynamo trace the ``torch.tensor(...)`` CPU allocation into the captured graph, and
        # the resulting CPU tensor triggers "Cannot copy between CPU and CUDA tensors during
        # CUDA graph capture". As stable layer-held constants inductor lifts them as frozen
        # graph inputs instead. _bn/_bm stay on CPU (the C++ op reads block sizes host-side
        # via data_ptr, purely to pick grid/threads/smem — no H2D, no sync); the packed
        # _bnm/_bmm are GPU int32 for the multiblock FHT kernel.
        from glq.hadamard import _block_decompose as _bd
        from glq.quantized_linear import _pack_block_meta as _pbm
        for meta in layer._glq_trellis_meta:
            bn = _bd(meta['n_pad'])
            bm = _bd(meta['m_pad'])
            meta['_bn'] = torch.tensor(bn, dtype=torch.int64, device='cpu')
            meta['_bm'] = torch.tensor(bm, dtype=torch.int64, device='cpu')
            meta['_bnm'] = _pbm(bn).to(device)
            meta['_bmm'] = _pbm(bm).to(device)

        # (3b) S4b shard-batched output RHT precompute (fused 3INST layers only): the
        # concatenated per-shard sub-block meta (global offsets + normalization override,
        # see _pack_shard_meta) and the concatenated SU sign vector. Frozen layer-held
        # constants for the same capture-safety reasons as (3). Trellis never pads, so
        # sum(m_pad) == sum(out) and y_rht offsets == output offsets.
        layer._glq_s4b = None
        if fused and layer.tlut.get_shard(0).numel() == 0:      # 3INST shards only
            # A stacked-RVQ layer additionally needs the _rvq2 y_rht entry to exist in THIS
            # build; without it S4b would take the 1-stage entry, which accepts every
            # argument it already has and silently drops the residual. Falling back to the
            # per-shard path costs launches, not correctness — and that path resolves its
            # own _rvq2 op and raises if that is missing too. (2b) has already made has_s2
            # uniform across the loaded shards, so any() is the layer's answer.
            has_s2 = any(m['has_s2'] for m in layer._glq_trellis_meta)
            # A wide shard additionally needs its largest sub-block to fit the batched
            # kernel's smem budget. One launch carries ONE smem size and one algorithm for
            # every shard in its grid, so unlike glq_output_rht_blockdiag_cuda — which
            # switches to an in-place single-buffer FHT and handles 16384 today — it cannot
            # adapt per shard, and its TORCH_CHECK would fire at the first forward instead.
            # gemma-4-31B is the first model to reach here: ffn 21504 decomposes to
            # [16384, 4096, 1024]. Every other gemma-4 lands at 8192 or below.
            shard_blocks = [_bd(meta['m_pad']) for meta in layer._glq_trellis_meta]
            max_bs = max(max(b) for b in shard_blocks)
            if (max_bs <= _S4B_MAX_OUT_BLOCK
                    and (not has_s2 or _trellis_yrht_rvq2_entry() is not None)):
                from glq.quantized_linear import _pack_shard_meta as _psm
                su_cat = torch.cat([
                    layer.SU.get_shard(i)[:meta['m_pad']].contiguous()
                    for i, meta in enumerate(layer._glq_trellis_meta)]).to(device)
                layer._glq_s4b = {
                    'shard_meta': _psm(shard_blocks).to(device),
                    'su_cat': su_cat,
                    'total_m': sum(meta['m_pad'] for meta in layer._glq_trellis_meta),
                    'max_bs': max_bs,
                    'has_s2': has_s2,
                }

        # (4) Drop weight_loaders (function refs break vLLM v1 msgpack serialization).
        for _name, param in layer.named_parameters():
            try:
                if hasattr(param, 'weight_loader') and not isinstance(
                        type(param).__dict__.get('weight_loader'), property):
                    del param.weight_loader
            except (AttributeError, TypeError):
                pass

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Mamba layers dequantized to dense — standard matmul
        if getattr(layer, '_glq_use_dense', False):
            return F.linear(x, layer.weight.to(x.dtype), bias)
        orig_shape = x.shape
        in_features = layer.glq_in_features
        x = x.reshape(-1, in_features)
        device = x.device
        cb, cb2 = _codebook, _codebook2_small

        if not x.is_cuda and not getattr(layer, 'glq_is_trellis', False):
            raise NotImplementedError(
                "GLQ on the CPU platform serves trellis-3INST checkpoints only — the "
                "e8p/shell decode kernels are CUDA-only. Re-quantize with "
                "--codebook trellis (the default since 0.8.8) for CPU serving.")
        if getattr(layer, 'glq_is_trellis', False):
            y = _glq_apply_trellis(x, layer)
            out_features = (sum(layer.glq_shard_sizes)
                            if getattr(layer, 'glq_is_fused', False)
                            else layer.glq_out_features)
        elif getattr(layer, 'glq_is_e8p', False):
            y = _glq_apply_e8p(x, layer)
            out_features = (sum(layer.glq_shard_sizes)
                            if getattr(layer, 'glq_is_fused', False)
                            else layer.glq_out_features)
        elif getattr(layer, 'glq_is_fused', False):
            # Fused QKV: dequant each shard independently, concatenate
            shard_outputs = []
            for i in range(layer.glq_num_shards):
                meta = layer._glq_shard_meta[i]
                n_stages = meta.get('n_stages', 2 if meta['has_stage2'] else 1)
                Qidxs3 = (layer.Qidxs3.get_shard(i)
                          if n_stages >= 3 and hasattr(layer, 'Qidxs3') else None)
                Qidxs4 = (layer.Qidxs4.get_shard(i)
                          if n_stages >= 4 and hasattr(layer, 'Qidxs4') else None)
                y_shard = _glq_apply_shard(
                    x, device, cb, cb2,
                    Qidxs=layer.Qidxs.get_shard(i),
                    SU=layer.SU.get_shard(i),
                    SV=layer.SV.get_shard(i),
                    wscale=meta['wscale'],
                    has_stage2=meta['has_stage2'],
                    inv_rs=meta['inv_rs'],
                    Qidxs2=layer.Qidxs2.get_shard(i) if meta['has_stage2'] else None,
                    out_features=meta['out'],
                    in_features=meta['in'],
                    m_pad=meta['m_pad'],
                    n_pad=meta['n_pad'],
                    log_n=meta['log_n'],
                    log_m=meta['log_m'],
                    Qidxs3=Qidxs3, inv_rs2=meta.get('inv_rs2', 0.0),
                    Qidxs4=Qidxs4, inv_rs3=meta.get('inv_rs3', 0.0),
                    block_diag_meta=meta.get('bd_meta'),
                )
                shard_outputs.append(y_shard)
            y = torch.cat(shard_outputs, dim=-1)
            out_features = sum(layer.glq_shard_sizes)
        else:
            # Standard: single dequant
            y = _glq_apply_single(x, layer, '', cb, cb2, device)
            out_features = layer.glq_out_features

        if bias is not None:
            y = y + bias.unsqueeze(0).to(y.dtype)

        return y.reshape(*orig_shape[:-1], out_features)
