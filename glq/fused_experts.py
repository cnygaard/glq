"""Drop-in replacement for `transformers.models.nemotron_h.modeling_nemotron_h.NemotronHExperts`.

The native HF implementation packs all `n_routed_experts` expert MLPs into
stacked tensors (`up_proj` shape `(num_experts, intermediate, hidden)` and
`down_proj`) and dispatches via a per-expert Python loop in `.forward`. GLQ's
quantized weights are stored per-expert (one set of `Qidxs/SU/SV/Wscale/...`
per expert), so we mirror the native interface but back it with a
`ModuleList` of per-expert `_ExpertPair`s. Each pair is two `E8RHTLinear`s,
one for `up_proj` and one for `down_proj`.

This keeps the native model's routing intact and lets each expert use the
full N-stage RVQ inference path that `E8RHTLinear` already supports
(`glq_fused_linear_cuda` handles 1–4 stages).

**Forward path selection** (in priority order):

1. ``glq_fused_moe_block_diag_cuda`` — single C++ call dispatching all active
   experts in one host-side step. Block-diagonal RHT, supports stages 1–3.
   Used when the kernel ext is available, the codebook(s) are attached,
   the block-decomposition metadata is on GPU, and no expert exceeds
   stage-3 (which holds for our 4.5bpw checkpoint).
2. Per-expert Python loop fallback — calls each expert's
   `_ExpertPair.{up,down}_proj` (each E8RHTLinear), which itself uses
   the well-optimized single-linear `glq_fused_linear_block_diag_cuda`.
   Always works; slower because of the per-expert dispatch overhead.

The internal child-module layout matches the trust-remote-code checkpoint
key layout exactly: `experts.{i}.up_proj.Qidxs`, `experts.{i}.down_proj.SU`,
etc., so HF's normal state-dict loader can install the buffers without any
key remapping.
"""
from __future__ import annotations

import math
import warnings

import torch
import torch.nn as nn

from .quantized_linear import E8RHTLinear

#: One-shot guard for the fused-CPU-MoE fallback warning: a 48-layer model would otherwise
#: emit the same line once per layer per forward.
_WARNED_HF_MOE_CPU_FALLBACK = False

#: Resolved `malloc_trim`, or False once we know this libc has none. See
#: :func:`_return_freed_heap_to_os`.
_MALLOC_TRIM = None


def _accumulate_expert_rows(dst: torch.Tensor, token_idx: torch.Tensor,
                            h: torch.Tensor) -> None:
    """Accumulate one expert's output rows into ``dst`` at ``token_idx``.

    ``dst.index_add_`` is the general form, but on CPU it dispatches to ``scatter_add_``,
    which **sorts the indices** (fbgemm ``radix_sort_parallel``) so that parallel
    accumulation is safe when indices collide. At batch-1 decode every routed expert sees
    exactly ONE token, so this is a 48-way parallel sort of a single index — and the loop
    runs it once per routed expert, ~480x per token on a 48-layer/top-10 model.

    Measured cost on a 48-core Sapphire Rapids box: ``radix_sort_parallel`` is 9.54% of all
    decode cycles (8.16 of those points its own team barrier) and **13.9% of a decode step's
    wall time** — more than the trellis matvec itself. It also scales *negatively* with
    thread count: 2.04x the 1-thread cost at 8 threads for a single index.

    A lone index cannot collide, so a direct row add is **bit-identical**, not merely close,
    and skips the sort entirely.

    **On by default**, unlike ``GLQ_HF_MOE_CPU_FUSED`` and ``GLQ_CPU_GDN``, and deliberately
    so: those two trade accuracy or memory for speed and therefore have to be opted into,
    whereas this one produces the same bytes. Measured end to end (see
    ``benchmarks/qwen_next_cpu_profile/``): **+16.8% at 48 threads** (3.597 -> 4.202 tok/s,
    disjoint ranges) and +2.9% at 16 threads, with ``radix_sort_parallel`` gone from the
    profile. ``GLQ_CPU_FAST_SCATTER=0`` remains as a kill switch, so a regression can be
    bisected without a rebuild.

    The win scales with thread count because what it removes is a parallel-region cost, so
    on a small machine expect single digits — that dependence is what confirmed the mechanism
    rather than a coincidental speedup.
    """
    import os

    if token_idx.numel() == 1 and os.environ.get("GLQ_CPU_FAST_SCATTER", "1") != "0":
        # .add_ on the selected row, not `dst[i] += v`: the latter is getitem -> iadd ->
        # setitem, which writes the already-updated view back over itself.
        dst[int(token_idx)].add_(h[0].to(dst.dtype))
        return
    dst.index_add_(0, token_idx, h.to(dst.dtype))


def _return_freed_heap_to_os() -> bool:
    """Ask glibc to hand back the pages the re-home just freed. Best effort.

    The re-home frees 512 per-expert buffers per layer and allocates one big destination.
    glibc keeps the freed blocks in its arena instead of returning them, so RSS shows the
    destination as pure growth even though the same bytes were released a moment earlier.

    Measured on a one-layer repro (512 experts, 900 MiB of packed codes), delta from the
    post-build baseline:

        sources contiguous   +320.4 MiB  ->  +20.5 MiB after a trim
        sources interleaved  +900.0 MiB  ->   +2.7 MiB after a trim

    The interleaved case is the real one -- a checkpoint load scatters other allocations
    between the experts -- and it is why Qwen3.8-Flash-Next grew ~47 GiB with the fused MoE
    path on. Note this is NOT the dynamic mmap threshold, which was tested and ruled out:
    the question is not whether the blocks were mmap'd but whether freed heap is trimmed.

    glibc-only and deliberately silent elsewhere: musl and macOS have no `malloc_trim`, and
    a missing one costs footprint, never correctness.
    """
    global _MALLOC_TRIM
    if _MALLOC_TRIM is False:
        return False
    if _MALLOC_TRIM is None:
        try:
            import ctypes
            import ctypes.util
            libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6")
            _MALLOC_TRIM = libc.malloc_trim          # AttributeError on musl
        except Exception:                            # noqa: BLE001 - best effort by design
            _MALLOC_TRIM = False
            return False
    try:
        _MALLOC_TRIM(0)
        return True
    except Exception:                                # noqa: BLE001
        _MALLOC_TRIM = False
        return False


def _is_relu2(act_fn) -> bool:
    """Heuristic: detect whether an activation is the relu² (squared-relu)
    that NemotronH uses in its non-gated MoE. Used to pick the kernel's
    activation_type=5 (relu2_no_mul) path."""
    name = type(act_fn).__name__.lower()
    return "relu2" in name or "relusquared" in name


def _nongated_activation_type(act_fn):
    """The fused kernel's activation id for this NON-GATED module, or ``None`` to decline.

    `glq_cuda.cu`'s table is 0/1/2 = silu / gelu-tanh / relu² **gated**, and 3/4/5 the same
    three **non-gated**. The dispatch used to read `5 if _is_relu2(act) else 0`, so any
    activation this helper did not recognise asked a *gated* kernel to evaluate a non-gated
    module — not a crash, just a different function computed with confidence.

    Declining instead sends the caller to its Python loop, which applies ``act_fn`` itself
    and is correct for every activation. Only relu² is mapped because only relu² has ever
    been run through the kernel; ids 3 and 4 exist but are unexercised, and guessing them
    here would re-create the same class of silent error one step along.

    Separate from `_try_fused_forward` so it can be tested without a GPU: that method
    returns ``None`` on a CPU tensor long before reaching this decision, which makes an
    end-to-end assertion on it pass for the wrong reason.
    """
    return 5 if _is_relu2(act_fn) else None


#: Names that mean exactly the activation the fused op implements. Matched EXACTLY, never
#: as substrings: ``nn.Tanh`` contains "tanh" and would otherwise read as gelu-tanh.
_SILU_NAMES = frozenset({"silu", "swish", "siluactivation"})
_GELU_TANH_NAMES = frozenset({"pytorchgelutanh", "gelutanh", "gelupytorchtanh"})


def _gated_activation_id(act_fn) -> int | None:
    """The fused MoE op's activation id — 0 silu, 1 gelu-tanh, 2 relu² — or None.

    None means "take the Python loop". Refusing is the safe direction and the only correct
    one: the op selects a branch on this integer and a wrong id does not fault, it returns
    finite plausible numbers from the wrong nonlinearity.

    ``nn.GELU`` is resolved by its ``approximate`` attribute rather than its name, because
    the op calls ``at::gelu(gate, "tanh")`` and the erf default is a different function.
    Activations that are *mathematically* the tanh approximation under another name
    (transformers' ``NewGELUActivation``) are deliberately not listed: an unrecognised
    activation costs speed, a mis-recognised one costs correctness.
    """
    if act_fn is None:
        return None
    if _is_relu2(act_fn):
        return 2
    import torch.nn as _nn
    if isinstance(act_fn, _nn.GELU):
        return 1 if getattr(act_fn, "approximate", "none") == "tanh" else None
    name = (getattr(act_fn, "__name__", None) or type(act_fn).__name__).lower()
    if name in _SILU_NAMES:
        return 0
    if name in _GELU_TANH_NAMES:
        return 1
    return None


class _ExpertPair(nn.Module):
    """Single MoE expert: up_proj -> activation -> down_proj. Non-gated."""

    def __init__(self, input_dim: int, intermediate_dim: int,
                 output_dim: int, block_diagonal: bool = True,
                 codebook_type: str = "e8_shell", packed: dict | None = None):
        super().__init__()
        # `codebook_type` must reach both projections. It used to be dropped here, so these
        # always registered e8_shell buffers (`Qidxs*`) while a trellis checkpoint carries
        # `trellis_packed` — and trellis is the DEFAULT codebook, so that was every
        # checkpoint the quantizer produces. It failed on shapes inside HF's loader with
        # nothing naming GLQ. `_GatedExpertPair` has always threaded it; this is the same.
        #
        # `packed` carries the true buffer shapes from the checkpoint header, so device-map
        # inference does not see a 13 GiB model as empty.
        packed = packed or {}
        self.up_proj = E8RHTLinear(
            input_dim, intermediate_dim,
            bias=False, block_diagonal=block_diagonal,
            codebook_type=codebook_type, packed_shape=packed.get("up_proj"),
        )
        self.down_proj = E8RHTLinear(
            intermediate_dim, output_dim,
            bias=False, block_diagonal=block_diagonal,
            codebook_type=codebook_type, packed_shape=packed.get("down_proj"),
        )


class E8RHTFusedExperts(nn.Module):
    """Mimics `NemotronHExperts.forward(hidden_states, top_k_index, top_k_weights)`.

    Per-expert `_ExpertPair`s live at the top level under integer-string
    keys (`self._modules["0"]`, `"1"`, ... `"127"`), so state-dict keys
    load straight as `experts.{i}.up_proj.Qidxs` matching the
    trust-remote-code checkpoint layout. We hand-populate `_modules` rather
    than subclassing `nn.ModuleList` because `nn.ModuleList`'s `__setattr__`
    auto-numbers any submodule attribute (including `act_fn`), which would
    collide with the expert indices.

    NemotronH's MoE is **non-gated** (only up_proj followed by activation
    followed by down_proj), unlike Mixtral.

    State-dict keys accepted (matched directly through HF's normal loader):

        {i}.up_proj.Qidxs / SU / SV / Wscale / Qidxs2 / inv_resid_scale / ...
        {i}.down_proj.Qidxs / SU / SV / Wscale / ...
    """

    def __init__(self, config, block_diagonal: bool = True,
                 codebook_type: str = "e8_shell", packed: dict | None = None):
        super().__init__()
        # Kept on the module because `_try_build_stacked` needs it: the fused MoE kernel
        # consumes e8 `Qidxs` tensors, which a trellis container does not have.
        self.codebook_type = codebook_type
        self.num_experts = int(config.n_routed_experts)
        self.hidden_dim = int(config.hidden_size)
        self.intermediate_dim = int(config.moe_intermediate_size)
        latent = getattr(config, "moe_latent_size", None)
        self.input_dim = int(latent) if latent is not None else self.hidden_dim
        self.output_dim = self.input_dim

        # Lazy-import to avoid hard-deps at unit-test time.
        from transformers.activations import ACT2FN
        # `act_fn` is a regular submodule attribute. Activations like
        # ReLUSquaredActivation are `nn.Module` instances but carry no
        # learnable parameters, so they don't add state-dict keys.
        self.act_fn = ACT2FN[config.mlp_hidden_act]

        # Populate `_modules` directly so the per-expert children appear
        # under integer-string keys at the top level. nn.Module's
        # __setattr__ machinery then exposes `self["0"]`-style access via
        # `__getattr__` (and we provide explicit `__getitem__` below).
        for i in range(self.num_experts):
            pair = _ExpertPair(
                self.input_dim, self.intermediate_dim, self.output_dim,
                block_diagonal=block_diagonal, codebook_type=codebook_type,
                packed=(packed or {}).get(i),
            )
            self._modules[str(i)] = pair

    def __getitem__(self, idx: int) -> _ExpertPair:
        return self._modules[str(idx)]  # type: ignore[return-value]

    def __iter__(self):
        for i in range(self.num_experts):
            yield self._modules[str(i)]

    def __len__(self) -> int:
        return self.num_experts

    # ------------------------------------------------------------------ fused-kernel path

    def _try_build_stacked(self) -> bool:
        """Lazily stack per-expert GLQ buffers into ``(E, ...)`` tensors that
        the fused MoE kernel consumes. Idempotent: rebuilds only on first
        call after weights are loaded.

        Returns True if the stacked buffers are ready.
        """
        if getattr(self, "_stacked_ready", False):
            return True
        # Trellis has no fused MoE path from here: everything below stacks `Qidxs*`, which a
        # trellis container does not register (it has `trellis_packed`). Reading it was an
        # AttributeError from inside a helper whose documented contract is "None on any
        # unsupported case (caller falls back to Python loop)".
        #
        # Declining is correct, not merely safe: `forward` then runs the per-expert loop,
        # which applies `act_fn` itself and dispatches each projection through
        # `E8RHTLinear._forward_trellis`. It is also SLOW — a Python loop over every routed
        # expert, per token — so HF trellis serving is a correctness path. The fast trellis
        # MoE path lives on the vLLM side (`glq_vllm/fused_moe_method.py`
        # `_create_weights_trellis`), and is not duplicated here.
        if getattr(self, "codebook_type", "e8_shell") == "trellis":
            return False
        # All per-expert E8RHTLinears must be on a CUDA device with codebook(s)
        # attached (set by GLQQuantizer._process_model_after_weight_loading).
        e0 = self[0]
        if e0.up_proj.codebook is None:
            return False
        if not e0.up_proj.Qidxs.is_cuda:
            return False

        device = e0.up_proj.Qidxs.device
        E = self.num_experts

        def _stack(attr: str, target_dtype=None):
            tensors = [getattr(self[i].up_proj, attr) for i in range(E)]
            return torch.stack(tensors).to(device=device).contiguous()

        def _stack_down(attr: str):
            tensors = [getattr(self[i].down_proj, attr) for i in range(E)]
            return torch.stack(tensors).to(device=device).contiguous()

        # w13 (= up_proj) stacked tensors
        self._w13_Qidxs = _stack("Qidxs")
        self._w13_SU = _stack("SU")
        self._w13_SV = e0.up_proj.SV.contiguous()  # shared across experts
        self._w13_Wscale = _stack("Wscale").float()
        self._w13_Qidxs2 = _stack("Qidxs2")
        self._w13_inv_resid_scale = _stack("inv_resid_scale").float()
        self._w13_Qidxs3 = _stack("Qidxs3")
        self._w13_inv_resid_scale2 = _stack("inv_resid_scale2").float()

        # w2 (= down_proj) stacked tensors
        self._w2_Qidxs = _stack_down("Qidxs")
        self._w2_SU = _stack_down("SU")
        self._w2_SV = e0.down_proj.SV.contiguous()  # shared across experts
        self._w2_Wscale = _stack_down("Wscale").float()
        self._w2_Qidxs2 = _stack_down("Qidxs2")
        self._w2_inv_resid_scale = _stack_down("inv_resid_scale").float()
        self._w2_Qidxs3 = _stack_down("Qidxs3")
        self._w2_inv_resid_scale2 = _stack_down("inv_resid_scale2").float()

        # Block-decomposition metadata — same for every expert in this layer
        # because the dims (in/out) match. Take from expert 0.
        self._w13_blocks_n = e0.up_proj._blocks_n_tensor
        self._w13_blocks_m = e0.up_proj._blocks_m_tensor
        self._w13_blocks_n_meta = e0.up_proj._blocks_n_meta_cpu.to(device, non_blocking=True)
        self._w13_blocks_m_meta = e0.up_proj._blocks_m_meta_cpu.to(device, non_blocking=True)
        self._w2_blocks_n = e0.down_proj._blocks_n_tensor
        self._w2_blocks_m = e0.down_proj._blocks_m_tensor
        self._w2_blocks_n_meta = e0.down_proj._blocks_n_meta_cpu.to(device, non_blocking=True)
        self._w2_blocks_m_meta = e0.down_proj._blocks_m_meta_cpu.to(device, non_blocking=True)

        # Padded dim cache (used to pick fused vs fallback path)
        self._n_pad_w13 = e0.up_proj.n_pad
        self._m_pad_w13 = e0.up_proj.m_pad
        self._n_pad_w2 = e0.down_proj.n_pad
        self._m_pad_w2 = e0.down_proj.m_pad

        # Codebook references — shared global instances attached by
        # _process_model_after_weight_loading on every E8RHTLinear.
        self._codebook = e0.up_proj.codebook
        self._codebook2 = e0.up_proj.codebook2  # may be None for pure 2bpw

        self._stacked_ready = True
        return True

    # Above this many tokens, the per-expert Python loop wins because it
    # batches all tokens routed to the same expert into one Tensor-Core
    # matmul (B=N), while the fused kernel iterates (token, top_k) pairs
    # sequentially with B=1. Empirically: kernel wins for B=1 decode,
    # loses on multi-token prefill (RTX PRO 6000 Blackwell, Cascade-2).
    _FUSED_KERNEL_MAX_TOKENS = 4

    def _try_fused_forward(self, hidden_states, top_k_index, top_k_weights):
        """Single-call kernel path. Returns the output tensor on success,
        ``None`` on any unsupported case (caller falls back to Python loop)."""
        if hidden_states.dim() != 2:
            return None
        if not hidden_states.is_cuda:
            return None
        # Skip the kernel for multi-token batches — see _FUSED_KERNEL_MAX_TOKENS.
        if hidden_states.shape[0] > self._FUSED_KERNEL_MAX_TOKENS:
            return None
        if not self._try_build_stacked():
            return None

        # Padded dims must be ≤ 16384 (kernel constraint).
        if max(self._n_pad_w13, self._m_pad_w13,
               self._n_pad_w2, self._m_pad_w2) > 16384:
            return None

        from . import inference_kernel as _ik
        if not _ik._try_load_cuda_ext():
            return None
        glq_cuda = _ik._glq_cuda
        if not hasattr(glq_cuda, "glq_fused_moe_block_diag_cuda"):
            return None

        activation_type = _nongated_activation_type(self.act_fn)
        if activation_type is None:
            return None

        # Codebook tensors — reuse shared E8 codebook for stages 1 & 3
        # (same convention as glq_fused_linear_cuda's stage-3 path).
        cb_half = self._codebook.codebook_half
        cb2_half = (self._codebook2.codebook_half
                    if self._codebook2 is not None else torch.empty(0, dtype=torch.float16, device=cb_half.device))
        # Stage-3 always uses the primary 65536-entry codebook.
        cb3_half = cb_half

        # Prefer torch.ops.glq.fused_moe_block_diag when registered (by
        # glq_vllm) so torch.compile can trace it as an opaque op.
        # Falls back to direct pybind11 binding otherwise.
        args = (
            hidden_states.half().contiguous(),
            top_k_index.contiguous(),
            top_k_weights.float().contiguous(),
            self._w13_Qidxs, self._w13_SU, self._w13_SV,
            self._w13_Wscale, self._w13_Qidxs2, self._w13_inv_resid_scale,
            self._w2_Qidxs, self._w2_SU, self._w2_SV,
            self._w2_Wscale, self._w2_Qidxs2, self._w2_inv_resid_scale,
            cb_half, cb2_half,
            self.input_dim, self.intermediate_dim, self.intermediate_dim,
            self._n_pad_w13, self._m_pad_w13,
            self._n_pad_w2, self._m_pad_w2,
            self._w13_blocks_n, self._w13_blocks_m,
            self._w13_blocks_n_meta, self._w13_blocks_m_meta,
            self._w2_blocks_n, self._w2_blocks_m,
            self._w2_blocks_n_meta, self._w2_blocks_m_meta,
            activation_type,
            self._w13_Qidxs3, self._w13_inv_resid_scale2,
            self._w2_Qidxs3, self._w2_inv_resid_scale2,
            cb3_half,
        )
        if (hasattr(torch.ops, "glq")
                and hasattr(torch.ops.glq, "fused_moe_block_diag")):
            return torch.ops.glq.fused_moe_block_diag(*args)
        return glq_cuda.glq_fused_moe_block_diag_cuda(*args)

    def forward(self, hidden_states: torch.Tensor,
                top_k_index: torch.Tensor,
                top_k_weights: torch.Tensor) -> torch.Tensor:
        """Mirror of `NemotronHExperts.forward`.

        hidden_states: ``(num_tokens, hidden_or_latent)``
        top_k_index:   ``(num_tokens, top_k)`` int64
        top_k_weights: ``(num_tokens, top_k)`` float — summed routing weights
        """
        # Try the fused single-call path first.
        fused_out = self._try_fused_forward(hidden_states, top_k_index, top_k_weights)
        if fused_out is not None:
            return fused_out.to(hidden_states.dtype)

        # ---------- Python per-expert fallback ----------
        final_hidden_states = torch.zeros_like(
            hidden_states, dtype=top_k_weights.dtype)

        # Build the same expert_mask the native impl uses:
        #   shape (num_experts, top_k, num_tokens)
        with torch.no_grad():
            expert_mask = nn.functional.one_hot(
                top_k_index, num_classes=self.num_experts)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(
                expert_mask.sum(dim=(-1, -2)), 0
            ).nonzero().squeeze(-1)

        for expert_idx_t in expert_hit:
            expert_idx = int(expert_idx_t)
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            if token_idx.numel() == 0:
                continue

            current_state = hidden_states[token_idx]
            pair = self[expert_idx]  # ModuleList __getitem__
            # up_proj -> activation -> down_proj. No gating.
            h = pair.up_proj(current_state)
            h = self.act_fn(h)
            h = pair.down_proj(h)

            # Apply this expert's routing weight per token.
            h = h * top_k_weights[token_idx, top_k_pos, None]

            _accumulate_expert_rows(final_hidden_states, token_idx, h)

        return final_hidden_states.to(hidden_states.dtype)


#: Versions of transformers this architecture family is known to work on.
#:
#: Floor for the VL wrapper: `nemotron_h_omni` landed in **5.18.0**; below that the wrapper
#: cannot be built at all. The text-only `NemotronHForCausalLM` has been native far longer and
#: does not inherit that floor.
#:
#: Ceiling: the installer pins 5.25.1, the version vLLM 0.35.0's CI runs (its own range is
#: `<5.26.0`), and nothing at or above 5.26.0 was validated here. A model that loads and
#: generates quietly wrong text is worse than one that refuses.
#:
#: Between 5.22.2 and 5.25.1, read from the two wheels (NemotronH is identical in 5.25.0):
#: `NemotronHExperts.forward` now accumulates in the hidden states' dtype instead of the
#: routing weights' (fp32), and skips an index equal to `num_experts`. Neither reaches
#: `E8RHTFusedExperts`: its fallback still accumulates in the routing weights' dtype, as the
#: 5.22.2 reference did, and NemotronH's top-k router only returns indices below
#: `num_experts`. The router's weight is now held in fp32 (`gate.weight` joined
#: `_keep_in_fp32_modules_strict`); the router already did its matmul in fp32. The Mamba mixer
#: was reorganised around new `causal_conv1d_forward` / `mamba2_scan_forward` helpers, and
#: `past_key_values` became `cache` (deprecated until 5.40). The experts' module path and
#: forward signature that `_replace_nemotron_h_experts` relies on are unchanged.
#:
#: Between 5.19.0 (validated through glq 0.8.40) and 5.22.2, read from the two wheels:
#: 5.21.0 gave the NemotronH config a tensor-parallel and an expert-parallel plan (#48780),
#: used only by a distributed load; the Mamba mixer's gated RMSNorm moved from zamba2 into
#: the model file with the same arithmetic; the Mamba cache is read through
#: `get_conv_state` / `get_recurrent_state`; logits slicing moved to `slice_logits_to_keep`.
#: The experts and the module paths `_replace_nemotron_h_experts` swaps are unchanged.
#: `nemotron_h_omni`'s config now builds its sub-configs through `SubConfigSpec` and no longer
#: copies `_attn_implementation` into its text config by hand; the base `PreTrainedConfig`
#: setter for it passes the value to every sub-config.
_TF_OMNI_FLOOR = "5.18.0"
_TF_CEILING = "5.26.0"
_TF_TESTED = "5.25.1"


def _require_tested_transformers(version: str | None = None, *, omni: bool = False) -> None:
    """Refuse a transformers outside the window this family was validated on.

    Compared with `packaging.version.Version`, never as strings: lexically ``"5.9.0" >
    "5.18.0"``, so a string comparison would refuse 5.9 and accept 5.21 — exactly backwards.
    """
    from packaging.version import Version

    if version is None:
        import transformers
        version = transformers.__version__
    v = Version(str(version).split("+")[0])

    if v >= Version(_TF_CEILING):
        raise RuntimeError(
            f"transformers {version} is outside the window GLQ's NemotronH support was "
            f"validated on (tested: {_TF_TESTED}; nothing at or above {_TF_CEILING} was). "
            f"A newer transformers can change the NemotronH module layout or its numerics, "
            f"which loads fine and generates quietly wrong text. "
            f"Pin transformers=={_TF_TESTED}.")
    if omni and v < Version(_TF_OMNI_FLOOR):
        raise RuntimeError(
            f"transformers {version} has no native `nemotron_h_omni`: the NemotronH Omni "
            f"vision-language wrapper landed in {_TF_OMNI_FLOOR}. Pin "
            f"transformers=={_TF_TESTED}.")


def _nongated_packed_shapes(prefix: str, n_exp: int, shapes: dict | None):
    """``{expert_idx: {"up_proj": shape, "down_proj": shape}}`` from checkpoint shapes.

    The non-gated sibling of `_fused_packed_shapes`, and simpler: with no fused ``[gate; up]``
    matrix there is nothing to stack, so each projection's shape is used as recorded.

    **The prefix needs translating.** `_collect_quantized_shapes` keys on the *checkpoint*
    key, which for this family is ``backbone.layers.N.mixer.experts.E.up_proj``, while
    ``named_modules()`` yields ``model.layers.N.mixer.experts`` — transformers renames the
    prefix as it loads (`install_nemotron_h_state_dict_renames`). Looking up the module
    spelling alone finds nothing, the map comes back empty, every buffer registers at shape
    ``[0]``, and the symptom is a bad device map rather than an error. Both spellings are
    tried because the renamer's own docstring notes it is a no-op on checkpoints already
    written with native prefixes.
    """
    if not shapes:
        return {}
    from .name_aliases import with_aliases
    candidates = with_aliases(prefix)

    out = {}
    for e in range(n_exp):
        ent = {}
        for leaf in ("up_proj", "down_proj"):
            for cand in candidates:
                base = f"{cand}.{e}." if cand else f"{e}."
                shp = (shapes.get(base + leaf) or {}).get("trellis_packed")
                if shp and len(shp) == 2:
                    ent[leaf] = tuple(shp)
                    break
        if ent:
            out[e] = ent
    return out


def _replace_nemotron_h_experts(model: nn.Module, block_diagonal: bool = True,
                                codebook_type: str = "e8_shell",
                                shapes: dict | None = None) -> int:
    """Walk `model` and replace each `NemotronHExperts` with `E8RHTFusedExperts`.

    Returns the number of substitutions performed. No-op if the native
    `nemotron_h` integration isn't installed (i.e. we're loading via
    `trust_remote_code` where experts are already individual `nn.Linear`s).
    """
    try:
        from transformers.models.nemotron_h.modeling_nemotron_h import (
            NemotronHExperts,
        )
    except Exception:
        return 0

    # Walk a snapshot since we'll mutate during iteration.
    targets = [(name, m) for name, m in model.named_modules()
               if isinstance(m, NemotronHExperts)]
    # Read the config only once there is something to build. This helper runs against every
    # model GLQ loads, and most of them are not NemotronH — including a bare `nn.Sequential`
    # in the HF-integration tests, which has no `.config` at all. The original code read
    # `model.config` inside the loop, so an empty `targets` never touched it; hoisting the
    # read out (to resolve the text config once) made it unconditional and turned the no-op
    # into an AttributeError.
    if not targets:
        return 0
    # The TEXT config, not the top-level one. On a vision-language wrapper
    # (`nemotron_h_omni`) the MoE geometry lives on `config.text_config` and the wrapper
    # exposes none of it: measured on transformers 5.20.1,
    # `hasattr(cfg, "n_routed_experts")` is False, so `E8RHTFusedExperts.__init__` raised
    # AttributeError and no substitution happened — surfacing only as the loader's "the
    # model will load DENSE in its original dtype". `get_text_config()` returns the config
    # itself for a text-only model, so the flat case is unchanged.
    cfg = model.config
    is_omni = getattr(model.config, "model_type", None) == "nemotron_h_omni"
    if hasattr(cfg, "get_text_config"):
        cfg = cfg.get_text_config()
    # Refuse a transformers that moved this architecture, before anything is built — the
    # failure it prevents is a model that loads and generates quietly wrong text.
    _require_tested_transformers(omni=is_omni)
    for name, _ in targets:
        # Build on meta: Lightning-30B is 23 MoE layers x 128 experts x 2 = 5,888
        # E8RHTLinears, and HF materializes them from the checkpoint immediately
        # afterwards. Matches `_replace_stacked_gated_experts` and
        # `replace_with_glq_embedding`.
        with torch.device("meta"):
            new_mod = E8RHTFusedExperts(
                cfg, block_diagonal=block_diagonal, codebook_type=codebook_type,
                packed=_nongated_packed_shapes(name, int(cfg.n_routed_experts), shapes))
        new_mod.requires_grad_(False)
        model.set_submodule(name, new_mod)
    return len(targets)


# ======================================================================================
# Stacked GATED experts (Qwen4Exp, Gemma-4) — the CPU/HF path
# ======================================================================================
#
# NemotronH's MoE above is non-gated, so `_ExpertPair` has only up/down. Qwen4Exp and
# Gemma-4 are gated and store the projection fused:
#
#     gate_up_proj  (E, 2I, H)        down_proj  (E, H, I)
#
# with the native forward chunking it -- `linear(x, gate_up_proj[e]).chunk(2, dim=-1)` --
# so **gate is rows 0:I and up is rows I:2I**. That is the same order the quantizer writes
# per-expert keys in (`_split_gate_up_arts(arts, inter, inter)`, quantize_model.py:2617),
# which is what lets the saved `experts.{e}.gate_proj.*` load with no remapping.
#
# There is no fused-kernel path here on purpose: `_try_fused_forward` above returns None
# for non-CUDA input anyway, and this exists to make CPU inference possible for
# architectures vLLM refuses (its Qwen4Exp is "CUDA and ROCm only").

#: The (gate, up, down) leaf names a gated expert checkpoint stores its halves under.
_DEFAULT_GATED_LEAVES = ("gate_proj", "up_proj", "down_proj")

#: Every spelling the loader recognises, the default first. LFM2-MoE keeps its source
#: checkpoint's ``w1``/``w3``/``w2`` (gate, up, down): vLLM's LFM2 loader reads experts by
#: exactly those names and skips any other spelling without an error.
_GATED_LEAF_SPELLINGS = (_DEFAULT_GATED_LEAVES, ("w1", "w3", "w2"))


def _detect_gated_leaves(prefix: str, shapes: dict | None) -> tuple[str, str, str]:
    """The leaf spelling this container's experts are stored under, read off the header.

    transformers 5.x assigns checkpoint tensors by key, so a landing pad under any other
    name leaves the tensor unexpected and the expert at its initial value. The checkpoint
    is the authority; without a readable header the default spelling is kept.
    """
    if shapes:
        base = f"{prefix}.0." if prefix else "0."
        for leaves in _GATED_LEAF_SPELLINGS:
            if base + leaves[0] in shapes:
                return leaves
    return _DEFAULT_GATED_LEAVES


class _GatedExpertPair(nn.Module):
    """One gated MoE expert: ``down(act(gate) * up)`` with gate/up FUSED.

    gate and up are ONE ``[2I, H]`` linear, not two ``[I, H]`` ones, because the decode
    applies a row-direction block-diagonal Hadamard over ``blocks_m`` (see
    ``quantized_linear.py``: ``y = block_diagonal_fht(y_rht, self.blocks_m) * self.SU``).
    ``blocks_m`` is derived from ``out_features``, and the quantizer quantized the fused
    ``[2I, H]`` matrix, so the stored codes live in a 2I-row RHT basis --
    ``_block_decompose(1408) = [1024, 256, 128]``. Decoding a 704-row half instead applies
    ``[512, 128, 64]``: everything loads, and the weights come out wrong. Measured on
    gemma-4-26B-A4B, max weight error 0.264 against a weight std of 0.026, and the model
    emitted pure garbage with a completely clean load report.

    vLLM does the same thing for the same reason -- ``fused_moe_method.py`` allocates
    ``w13_SU`` at ``2 * intermediate_size`` and decodes gate+up together.

    The checkpoint still stores the halves separately (``experts.{e}.gate_proj.*``), since
    the quantizer split the artifacts after quantizing them jointly, so a load pre-hook
    stitches them back together.

    ``leaves`` is the checkpoint's (gate, up, down) spelling (`_detect_gated_leaves`). The
    landing pads and the down projection are registered under it so the loader finds them;
    :meth:`fuse_gate_up` leaves ``gate_up_proj`` and ``down_proj`` whatever the spelling.
    """

    #: Artifacts split ROW-wise by the quantizer (``_is_row_art``) — re-concatenated here.
    _ROW_ARTS = ("trellis_packed", "trellis_packed2", "SU", "Qidxs", "Qidxs2",
                 "Qidxs3", "Qidxs_e8p", "inv_resid_scale", "inv_resid_scale2")

    def __init__(self, hidden_dim: int, intermediate_dim: int,
                 block_diagonal: bool = True, codebook_type: str = "e8_shell",
                 packed: dict | None = None,
                 leaves: tuple[str, str, str] = _DEFAULT_GATED_LEAVES):
        super().__init__()
        g_leaf, u_leaf, d_leaf = self._leaves = tuple(leaves)
        # Placement hints off the checkpoint header. Only the FUSED projection is sized:
        # the gate_proj/up_proj landing pads are transient (fuse_gate_up drops them after
        # load), so sizing all three would make accelerate count this expert twice.
        packed = packed or {}
        _gu = packed.get("gate_up_proj")
        _dn = packed.get("down_proj")
        # codebook_type is threaded through deliberately: `_ExpertPair` drops it and always
        # builds e8_shell buffers, so a trellis checkpoint would fail on shapes inside HF's
        # loader with nothing naming GLQ.
        self.gate_up_proj = E8RHTLinear(hidden_dim, 2 * intermediate_dim, bias=False,
                                        block_diagonal=block_diagonal,
                                        codebook_type=codebook_type,
                                        packed_shape=_gu)
        # The real down projection, under the checkpoint's name so its tensors land on it.
        setattr(self, d_leaf, E8RHTLinear(intermediate_dim, hidden_dim, bias=False,
                                          block_diagonal=block_diagonal,
                                          codebook_type=codebook_type,
                                          packed_shape=_dn))
        # Landing pads for the checkpoint's separate halves. transformers 5.x loads through
        # `convert_and_load_state_dict_in_model`, which assigns by key and never calls
        # `_load_from_state_dict` or its pre-hooks -- which is why the NemotronH path uses a
        # class-level `_checkpoint_conversion_mapping` rather than a hook. A regex cannot
        # merge two keys into one, so the halves land here and `fuse_gate_up()` stitches
        # them afterwards, from `_process_model_after_weight_loading`.
        setattr(self, g_leaf, E8RHTLinear(hidden_dim, intermediate_dim, bias=False,
                                          block_diagonal=block_diagonal,
                                          codebook_type=codebook_type))
        setattr(self, u_leaf, E8RHTLinear(hidden_dim, intermediate_dim, bias=False,
                                          block_diagonal=block_diagonal,
                                          codebook_type=codebook_type))
        self._fused = False

    def _pads(self):
        """``(gate, up)`` landing pads under the checkpoint's names; None once fused."""
        g_leaf, u_leaf, _ = self._leaves
        return self._modules.get(g_leaf), self._modules.get(u_leaf)

    def _down(self):
        """The down projection: under the checkpoint's name until fused, ``down_proj`` after."""
        d = self._modules.get("down_proj")
        return d if d is not None else self._modules.get(self._leaves[2])

    def fuse_gate_up(self, skip: tuple[str, ...] = ()) -> bool:
        """Concatenate the loaded gate/up halves into the fused projection, then drop them.

        Row artifacts concatenate gate-first (the native forward chunks the output, so gate
        is rows ``0:I`` -- the order ``_split_gate_up_arts(arts, inter, inter)`` wrote).
        Everything else is a shared artifact the splitter cloned to both halves, so gate's
        copy wins. Idempotent.

        ``skip`` names artifacts the caller has already placed itself.
        :meth:`GLQStackedGatedExperts.fuse_into_stacked` uses it for the packed codes: it
        copies the halves straight into the stacked buffer, and without the skip this would
        `cat` them into a fresh per-expert buffer first only to have it replaced and freed --
        exactly the allocation the direct path exists to avoid.
        """
        if self._fused:
            return False
        (g, u), f = self._pads(), self.gate_up_proj
        if g is None or getattr(g, "trellis_packed", None) is None:
            return False
        for name, gv in list(g.named_buffers(recurse=False)):
            if name in skip:
                continue
            uv = getattr(u, name, None)
            if gv is None or gv.numel() == 0 or uv is None:
                continue
            if name in self._ROW_ARTS and gv.dim() > 0:
                # `cat` already returns a fresh allocation; cloning it allocated every row
                # artifact TWICE at load and freed the first immediately -- 5.58 GiB of
                # transient for Qwen3.8-Flash-Next's w13.
                merged = torch.cat([gv, uv], dim=0)
            else:
                # Here `merged` IS the gate pad's own buffer, and the pad is dropped two
                # lines below -- so this clone is load-bearing, not symmetry.
                merged = gv.clone()
            setattr(f, name, merged)
        # Re-derive the row-block decomposition for the now-2I-row matrix; this is the
        # whole point of fusing (blocks_m for 2I != two blocks_m for I).
        if hasattr(f, "_refresh_block_meta"):
            f._refresh_block_meta()
        g_leaf, u_leaf, d_leaf = self._leaves
        setattr(self, g_leaf, None)
        setattr(self, u_leaf, None)
        if d_leaf != "down_proj":
            # Everything downstream (the forward, the stacked CPU build, the arena) reads
            # `down_proj`; the checkpoint-named module is that projection, so rename it.
            self.down_proj = self._modules.pop(d_leaf)
        self._fused = True
        return True

    @staticmethod
    def _merge_gate_up(module, state_dict, prefix, local_metadata, strict,
                       missing_keys, unexpected_keys, error_msgs):
        """Rewrite ``gate_proj.X`` + ``up_proj.X`` into ``gate_up_proj.X`` before loading.

        Row artifacts concatenate (gate first: the native forward chunks the output, so
        gate is rows ``0:I`` -- the same order ``_split_gate_up_arts(arts, inter, inter)``
        wrote them in). Everything else is a shared artifact the splitter cloned to both
        halves, so gate's copy is taken and up's discarded.
        """
        g_pre, u_pre = prefix + "gate_proj.", prefix + "up_proj."
        names = {k[len(g_pre):] for k in state_dict if k.startswith(g_pre)}
        for name in names:
            gk, uk = g_pre + name, u_pre + name
            if uk not in state_dict:
                continue
            gv, uv = state_dict.pop(gk), state_dict.pop(uk)
            if name in _GatedExpertPair._ROW_ARTS and gv.dim() > 0:
                state_dict[prefix + "gate_up_proj." + name] = torch.cat([gv, uv], dim=0)
            else:
                state_dict[prefix + "gate_up_proj." + name] = gv
        # Any gate-only leftovers (no up counterpart) still need re-pointing.
        for k in [k for k in list(state_dict) if k.startswith(g_pre)]:
            state_dict[prefix + "gate_up_proj." + k[len(g_pre):]] = state_dict.pop(k)


class GLQStackedGatedExperts(nn.Module):
    """Per-expert GLQ stand-in for a stacked **gated** expert container.

    Mirrors the native ``forward(hidden_states, top_k_index, top_k_weights)`` — the same
    signature NemotronH uses — so the surrounding router and MoE block are untouched.

    Children live in ``self._modules[str(i)]`` rather than an ``nn.ModuleList`` for the
    reason given on :class:`E8RHTFusedExperts`: ModuleList's ``__setattr__`` auto-numbers
    every submodule attribute, which would collide with the expert indices (``act_fn``
    would become expert ``0``).
    """

    def __init__(self, num_experts: int, hidden_dim: int, intermediate_dim: int,
                 act_fn, block_diagonal: bool = True,
                 codebook_type: str = "e8_shell", packed: dict | None = None,
                 swiglu_limit: float | None = None,
                 leaves: tuple[str, str, str] | None = None):
        super().__init__()
        self.num_experts = int(num_experts)
        self.hidden_dim = int(hidden_dim)
        self.intermediate_dim = int(intermediate_dim)
        self.act_fn = act_fn
        # GLM-5.3 clamps gate and up before the SwiGLU (`Glm5NextTextExperts._apply_gate`).
        # None for every other model, which keeps `_activate` exactly `act_fn(g) * u`.
        self.swiglu_limit = (float(swiglu_limit)
                             if swiglu_limit is not None and swiglu_limit > 0 else None)
        for i in range(self.num_experts):
            self._modules[str(i)] = _GatedExpertPair(
                self.hidden_dim, self.intermediate_dim,
                block_diagonal=block_diagonal, codebook_type=codebook_type,
                packed=(packed or {}).get(i),
                leaves=tuple(leaves or _DEFAULT_GATED_LEAVES))

    def __getitem__(self, idx: int) -> _GatedExpertPair:
        return self._modules[str(idx)]  # type: ignore[return-value]

    def __iter__(self):
        for i in range(self.num_experts):
            yield self._modules[str(i)]

    def __len__(self) -> int:
        return self.num_experts

    # ------------------------------------------------------------------ fused CPU MoE path

    def _glq_moe_cpu_weight_facts(self) -> dict:
        """The weight-derived half of the gate, resolved once and cached.

        Scanning 512 experts costs ~1k tensor reads and ~1k `torch.equal`s over the SV
        vectors. That is nothing at load and ruinous per forward, which is exactly where a
        REFUSED container would pay it: `_stacked_is_live()` short-circuits the accepted
        case, so only the refusal would be recomputed 48 times a token.

        Deliberately excludes the env switches — those are cheap to read and must stay live
        so a caller can toggle `GLQ_HF_MOE_CPU_FUSED` between forwards (which is how the
        A/B driver compares both paths against one set of loaded weights).
        """
        cached = getattr(self, "_moe_cpu_facts", None)
        if cached is not None:
            return cached
        e0 = self[0] if self.num_experts else None
        f = getattr(e0, "gate_up_proj", None) if e0 is not None else None
        d = getattr(e0, "down_proj", None) if e0 is not None else None
        if f is None or d is None or f.trellis_packed.numel() == 0:
            return {"loaded": False}           # not cached: it becomes true after loading

        # Read the whole container, not expert 0: a single divergent expert is exactly the
        # case that decodes to plausible garbage rather than failing.
        pairs = [(self[e].gate_up_proj, self[e].down_proj) for e in range(self.num_experts)]
        shape_ok = True
        for lin in (f, d):
            shape_ok = shape_ok and lin.m_pad % 32 == 0 and lin.n_pad % 64 == 0
            shape_ok = shape_ok and lin.m_pad <= 16384 and lin.n_pad <= 16384
            # The kernel's R ladder ends in a bare `else` that runs R=4, so an out-of-range
            # rate decodes a neighbour's bits rather than raising.
            r = lin.trellis_packed.shape[-1] // 16 if lin.trellis_packed.dim() == 2 else 0
            shape_ok = shape_ok and 2 <= r <= 4

        facts = {
            "loaded": True,
            "has_s2": any(lin.trellis_packed2.numel() > 0 for p in pairs for lin in p),
            "is_3inst": all(lin.tlut.numel() == 0 for p in pairs for lin in p),
            "sv_shared": all(torch.equal(g.SV, f.SV) and torch.equal(dn.SV, d.SV)
                             for g, dn in pairs),
            "shape_ok": shape_ok,
            # trellis never pads, so anything else means this is not a trellis layout.
            "unpadded": (f.n_pad == f.in_features and f.m_pad == f.out_features
                         and d.n_pad == d.in_features and d.m_pad == d.out_features),
            "activation": _gated_activation_id(self.act_fn),
        }
        self._moe_cpu_facts = facts
        return facts

    def _glq_moe_cpu_refusal(self) -> str | None:
        """Why the fused CPU MoE op cannot serve this container, or None if it can.

        Delegates to :func:`glq.moe_cpu_gate.moe_cpu_fused_refusal`, the same decision
        vLLM-CPU makes, so the two paths refuse the same layers for the same reasons.
        """
        import os

        from .moe_cpu_gate import moe_cpu_fused_refusal

        if self.num_experts == 0:
            return "no experts"
        facts = self._glq_moe_cpu_weight_facts()
        if not facts["loaded"]:
            return "expert weights are not loaded yet"

        from . import inference_kernel_cpu as _ikc
        ext = _ikc._glq_cpu if _ikc._try_load_cpu_ext() else None
        act = facts["activation"]
        return moe_cpu_fused_refusal(
            fused_shape_ok=facts["shape_ok"],
            has_stage2=facts["has_s2"],
            is_3inst=facts["is_3inst"],
            unpadded=facts["unpadded"],
            sv_shared=facts["sv_shared"],
            activation_type=act if act is not None else -1,
            ext_has_entry=(ext is not None
                           and hasattr(ext, "glq_fused_moe_trellis_3inst_cpu")),
            force_fallback=os.environ.get("GLQ_MOE_FORCE_FALLBACK", "0") != "0",
            cpu_fused_enabled=os.environ.get("GLQ_FUSED_TRELLIS_CPU", "1") != "0",
            swiglu_limit=self.swiglu_limit or 0.0)

    def _stacked_is_live(self) -> bool:
        """Do the stacked buffers still own the per-expert weights?

        The stacked tensors are plain attributes, not registered buffers -- a buffer would
        land in ``state_dict()`` and duplicate the whole expert set on re-save. The cost is
        that ``.to(device)`` moves the per-expert views and leaves these behind, so identity
        has to be checked rather than assumed. Pointer equality on expert 0 is enough: the
        build re-points every expert or none.
        """
        if getattr(self, "_w13_packed", None) is None:
            return False
        e0 = self[0]
        return (e0.gate_up_proj is not None
                and self._w13_packed[0].data_ptr() == e0.gate_up_proj.trellis_packed.data_ptr()
                and self._w2_packed[0].data_ptr() == e0.down_proj.trellis_packed.data_ptr())

    def _build_stacked_cpu(self) -> str | None:
        """Re-home the per-expert weights into contiguous ``(E, ...)`` buffers. Idempotent.

        Returns None on success, or the refusal reason.

        The op wants ``(E, tiles, 16R)``; GLQ stores one buffer per expert. The CUDA
        container (:meth:`E8RHTFusedExperts._try_build_stacked`) answers that with
        ``torch.stack``, which COPIES -- on Qwen3.8-Flash-Next that is a second 42 GiB.
        So allocate the destination, copy each expert in, and then point the expert's
        linear at ``stacked[e]``, dropping the standalone allocation as we go. Steady-state
        memory is unchanged; the transient is one layer (~900 MiB at 512 experts).

        Pointing at a slice rather than freeing it outright is deliberate: ``stacked[e]`` of
        a contiguous ``(E, ...)`` tensor is itself contiguous, so the per-expert dense path
        still works on it unchanged -- which keeps the Python loop available both as the
        fallback and as the A/B oracle this path is validated against.
        """
        if self._stacked_is_live():
            return None
        why = self._glq_moe_cpu_refusal()
        if why is not None:
            return why

        E = self.num_experts

        def _rehome(attr: str):
            ref = getattr(self[0], attr).trellis_packed
            dst = torch.empty((E, *ref.shape), dtype=ref.dtype)
            for e in range(E):
                lin = getattr(self[e], attr)
                dst[e].copy_(lin.trellis_packed)
                lin.trellis_packed = dst[e]     # the standalone buffer is freed here
            return dst

        self._w13_packed = _rehome("gate_up_proj")
        self._w2_packed = _rehome("down_proj")
        why = self._finish_stacked_metadata()
        if why is not None:
            return why
        _return_freed_heap_to_os()
        return None

    def _finish_stacked_metadata(self) -> str | None:
        """Everything the fused op needs besides the packed codes. Shared by both builders.

        :meth:`_build_stacked_cpu` and :meth:`fuse_into_stacked` differ only in how the
        packed bytes get into ``_w13_packed``/``_w2_packed``; this is the identical tail.
        Keeping it in one place is what makes "the two paths agree" a property of the code
        rather than of two copies staying in sync.
        """
        E = self.num_experts
        e0 = self[0]
        f0, d0 = e0.gate_up_proj, e0.down_proj
        # SU and Wscale are per-expert by the op's contract. They are small (a 512-expert
        # layer is ~1.3 MiB of SU), so stacking them is a copy rather than a re-home.
        self._w13_SU = torch.stack([self[e].gate_up_proj.SU for e in range(E)]).contiguous()
        self._w2_SU = torch.stack([self[e].down_proj.SU for e in range(E)]).contiguous()
        self._w13_Wscale = torch.stack(
            [self[e].gate_up_proj.Wscale.reshape(()) for e in range(E)]).float()
        self._w2_Wscale = torch.stack(
            [self[e].down_proj.Wscale.reshape(()) for e in range(E)]).float()
        # SV and the block metas are shared across experts -- one RHT basis per layer. The
        # refusal gate verifies that against the loaded weights rather than trusting the
        # fixed seed, so re-check it here: fuse_into_stacked runs BEFORE the pads are gone
        # and cannot call the gate, which reads the fused projection.
        if any(not torch.equal(self[e].gate_up_proj.SV, f0.SV)
               or not torch.equal(self[e].down_proj.SV, d0.SV) for e in range(1, E)):
            return ("SV differs across experts: the fused CPU MoE op applies one SV to "
                    "every expert, so this layer's experts do not share an RHT basis")
        self._w13_SV, self._w2_SV = f0.SV.contiguous(), d0.SV.contiguous()
        self._bn13, self._bm13 = f0._blocks_n_meta_cpu, f0._blocks_m_meta_cpu
        self._bn2, self._bm2 = d0._blocks_n_meta_cpu, d0._blocks_m_meta_cpu
        self._activation_id = _gated_activation_id(self.act_fn)
        return None

    def fuse_into_stacked(self) -> str | None:
        """Fuse gate/up straight into the stacked buffers, skipping the per-expert copy.

        Returns None on success, or a reason. The caller falls back to ``fuse_gate_up()``.

        ``fuse_gate_up()`` + :meth:`_build_stacked_cpu` reach the same end state but allocate
        the expert bytes twice on the way: once as a per-expert ``[2I, H]`` buffer and again
        as the row of the stacked one, with the first freed immediately. glibc does not hand
        those freed pages back on its own -- ``_return_freed_heap_to_os`` recovers ~72% of
        them (measured 7.98 GiB of stacked buffers costing +2.26 GiB of RSS on
        gemma-4-26B-A4B) -- so the remaining footprint is best removed by never allocating
        it. Copying the two halves into slices of the destination does that.

        The halves land in the same order ``fuse_gate_up`` concatenates them: gate occupies
        rows ``0:I``, up ``I:2I``. That is the order ``_split_gate_up_arts`` wrote and what
        ``_fused_packed_shapes`` sizes for, and it is the one thing here that must not be
        taken on trust -- swapping them loads cleanly, decodes finitely, and emits garbage.
        tests/test_hf_moe_cpu_fused.py gates it on byte identity against ``fuse_gate_up``.
        """
        if self._stacked_is_live():
            return None
        if self.num_experts == 0:
            return "no experts"
        e0 = self[0]
        g0, _ = e0._pads()
        if g0 is None or getattr(g0, "trellis_packed", None) is None:
            return "gate/up already fused or not loaded; use fuse_gate_up + _build_stacked_cpu"
        if g0.trellis_packed.numel() == 0:
            return "expert weights are not loaded yet"

        E = self.num_experts
        gref = g0.trellis_packed
        dref = e0._down().trellis_packed
        half = gref.shape[0]

        w13 = torch.empty((E, 2 * half, gref.shape[1]), dtype=gref.dtype)
        w2 = torch.empty((E, *dref.shape), dtype=dref.dtype)
        for e in range(E):
            pair = self[e]
            (g, u), d = pair._pads(), pair._down()
            w13[e][:half].copy_(g.trellis_packed)        # gate: rows 0:I
            w13[e][half:].copy_(u.trellis_packed)        # up:   rows I:2I
            w2[e].copy_(d.trellis_packed)
            # Everything that is NOT the packed codes still goes through the existing merge,
            # so the row-vs-shared artifact rules stay in one place. `skip` keeps it from
            # cat-ing a per-expert packed buffer we would immediately replace -- allocating
            # and freeing that 512 times a layer is what this path exists to avoid.
            pair.fuse_gate_up(skip=("trellis_packed",))
            pair.gate_up_proj.trellis_packed = w13[e]
            d.trellis_packed = w2[e]

        self._w13_packed, self._w2_packed = w13, w2
        why = self._finish_stacked_metadata()
        if why is not None:
            return why
        _return_freed_heap_to_os()
        return None

    def _try_fused_cpu(self, hidden_states: torch.Tensor,
                       top_k_index: torch.Tensor,
                       top_k_weights: torch.Tensor):
        """One extension call for the whole MoE block, or None to take the Python loop.

        Off by default while the win is being measured -- see ``GLQ_HF_MOE_CPU_FUSED``.
        """
        import os

        if os.environ.get("GLQ_HF_MOE_CPU_FUSED", "0") == "0":
            return None
        if hidden_states.is_cuda or hidden_states.dim() != 2:
            return None
        # Check eligibility on EVERY forward, not just the first. `_build_stacked_cpu`
        # short-circuits once the buffers are live, so when `fuse_into_stacked` has already
        # built them at load this is the only thing standing between an ineligible layer and
        # the op. The weight-derived half is cached, so it costs a dict lookup.
        why = self._glq_moe_cpu_refusal() or self._build_stacked_cpu()
        if why is not None:
            self._warn_moe_cpu_fallback(why)
            return None

        from . import inference_kernel_cpu as _ikc
        out = _ikc._glq_cpu.glq_fused_moe_trellis_3inst_cpu(
            hidden_states, top_k_index, top_k_weights,
            self._w13_packed, self._w13_SU, self._w13_SV, self._w13_Wscale,
            self._w2_packed, self._w2_SU, self._w2_SV, self._w2_Wscale,
            self.hidden_dim, self.intermediate_dim, 2 * self.intermediate_dim,
            self._bn13, self._bm13, self._bn2, self._bm2,
            self._activation_id)
        return out.to(hidden_states.dtype)

    def _warn_moe_cpu_fallback(self, why: str) -> None:
        """One-shot: a 48-layer model would otherwise emit this 48 times."""
        global _WARNED_HF_MOE_CPU_FALLBACK
        if _WARNED_HF_MOE_CPU_FALLBACK or why is None:
            return
        _WARNED_HF_MOE_CPU_FALLBACK = True
        warnings.warn(
            f"GLQ_HF_MOE_CPU_FUSED is set but this MoE is using the per-expert loop: "
            f"{why}. Correct, but slower than the fused CPU op.", RuntimeWarning)

    def forward(self, hidden_states: torch.Tensor,
                top_k_index: torch.Tensor,
                top_k_weights: torch.Tensor) -> torch.Tensor:
        fused = self._try_fused_cpu(hidden_states, top_k_index, top_k_weights)
        if fused is not None:
            return fused
        return self._loop_forward(hidden_states, top_k_index, top_k_weights)

    def _loop_forward(self, hidden_states: torch.Tensor,
                      top_k_index: torch.Tensor,
                      top_k_weights: torch.Tensor) -> torch.Tensor:
        """Per-expert Python loop: correct on any shape, and the oracle the fused CPU path
        is validated against. Note it rounds the fused projection's output to the
        activation dtype before the gated multiply, where the fused op stays fp32 -- so the
        two agree to a tolerance, not bit-exactly, and under bf16 the op is the more
        accurate of the pair."""
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = nn.functional.one_hot(
                top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
            expert_hit = torch.greater(
                expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            expert_idx = int(expert_idx[0])
            # The native loop carries this guard: routers may emit num_experts as a
            # "dropped token" sentinel, which is not a valid index.
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            if token_idx.numel() == 0:
                continue
            current_state = hidden_states[token_idx]
            pair = self[expert_idx]
            # One fused projection, then chunk — mirrors the native
            # `linear(x, gate_up_proj[e]).chunk(2, dim=-1)` and keeps the 2I-row RHT basis.
            gate, up = pair.gate_up_proj(current_state).chunk(2, dim=-1)
            h = pair.down_proj(self._activate(gate, up))
            h = h * top_k_weights[token_idx, top_k_pos, None]
            _accumulate_expert_rows(final_hidden_states, token_idx, h)

        return final_hidden_states

    def _activate(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        """``act_fn(gate) * up``, clamped first when the source module clamps.

        Mirrors transformers' ``Glm5NextTextExperts._apply_gate``: gate is clamped from
        above only, up on both sides.
        """
        if self.swiglu_limit is not None:
            gate = gate.clamp(max=self.swiglu_limit)
            up = up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        return self.act_fn(gate) * up


def _is_stacked_gated_experts(mod: nn.Module) -> bool:
    """Structural test: a 3-D ``gate_up_proj`` Parameter.

    Same rule as ``_collect_stacked_experts`` (glq/quantize_model.py:667), so quantize and
    load agree on what a stacked expert container is, and both cover Qwen4ExpTextExperts
    and Gemma4TextExperts without importing either. The 3-D check matters: an ordinary
    SwiGLU MLP also has a fused ``gate_up_proj``, but 2-D.
    """
    gup = getattr(mod, "gate_up_proj", None)
    return isinstance(gup, nn.Parameter) and gup.dim() == 3


def _fused_packed_shapes(prefix: str, n_exp: int, shapes: dict | None,
                         leaves: tuple[str, str, str] = _DEFAULT_GATED_LEAVES):
    """``{expert_idx: {"gate_up_proj": shape, "down_proj": shape}}`` from checkpoint shapes.

    The checkpoint stores gate and up separately because the quantizer split them, so the
    fused buffer's size is the two halves stacked: same columns, twice the rows. ``leaves``
    is the checkpoint's (gate, up, down) spelling; the result is keyed by role either way.
    """
    if not shapes:
        return {}
    g_leaf, _, d_leaf = leaves
    out = {}
    for e in range(n_exp):
        base = f"{prefix}.{e}." if prefix else f"{e}."
        g = (shapes.get(base + g_leaf) or {}).get("trellis_packed")
        d = (shapes.get(base + d_leaf) or {}).get("trellis_packed")
        ent = {}
        if g and len(g) == 2:
            ent["gate_up_proj"] = (g[0] * 2, g[1])
        if d and len(d) == 2:
            ent["down_proj"] = tuple(d)
        if ent:
            out[e] = ent
    return out


def _replace_stacked_gated_experts(model: nn.Module, block_diagonal: bool = True,
                                   codebook_type: str = "e8_shell",
                                   shapes: dict | None = None) -> int:
    """Swap every stacked gated expert container for :class:`GLQStackedGatedExperts`.

    Returns the number of substitutions. Without this the ``nn.Linear`` walk sees none of
    the expert weights -- on Qwen3.8-Flash-Next that is 67% of the model -- and
    transformers builds them dense in bf16.
    """
    targets = [(name, mod) for name, mod in model.named_modules()
               if _is_stacked_gated_experts(mod)]
    for name, mod in targets:
        n_exp, two_inter, hidden = mod.gate_up_proj.shape
        act_fn = getattr(mod, "act_fn", None)
        if act_fn is None:
            import torch.nn.functional as F
            act_fn = F.silu
        # Build on meta: a 512-expert, 48-layer model is 73,728 E8RHTLinears, and HF
        # materializes them from the checkpoint immediately afterwards. Matches what
        # replace_with_glq_embedding already does.
        leaves = _detect_gated_leaves(name, shapes)
        packed = _fused_packed_shapes(name, n_exp, shapes, leaves=leaves)
        with torch.device("meta"):
            new_mod = GLQStackedGatedExperts(
                n_exp, hidden, two_inter // 2, act_fn,
                block_diagonal=block_diagonal, codebook_type=codebook_type,
                packed=packed, swiglu_limit=getattr(mod, "swiglu_limit", None),
                leaves=leaves)
        new_mod.requires_grad_(False)
        model.set_submodule(name, new_mod)
    return len(targets)
