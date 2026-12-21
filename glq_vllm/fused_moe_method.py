"""GLQ FusedMoE method for vLLM — compressed MoE expert weights.

Stores per-expert GLQ compressed buffers (Qidxs, SU, SV, Wscale)
as 3D tensors (num_experts, padded_dim, n_blocks). Uses fused
dequant+matmul CUDA kernels (same as non-MoE layers) for each
active expert instead of materializing dense weights.
"""

import math
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)

from .linear_method import (
    _ensure_codebook, _glq_pad, _is_pow2, _make_glq_param, _glq_apply_shard,
    _detect_block_diag, _pack_block_meta,
)
from ._dispatch import _grouped_enabled, moe_swiglu_limit, swiglu_limit_refusal
from ._dispatch import trellis_moe_activation_ok as _trellis_moe_activation_ok

#: One-shot latch for the "CPU MoE took the per-expert loop" notice. A 26B-A4B has 30 MoE
#: layers and decodes one token at a time, so a per-call warning would be unreadable.
_WARNED_CPU_MOE_FALLBACK = False


def _round8(n: int) -> int:
    """Round up to a multiple of 8 (GLQ packs 8 weights per E8 block)."""
    return ((n + 7) // 8) * 8


def _apply_activation(h, activation, swiglu_limit=0.0):
    """Apply MoE activation function (gated or non-gated).

    activation can be a string (vLLM 0.16) or MoEActivation enum (vLLM 0.18+).
    ``swiglu_limit`` > 0 clamps gate from above and up on both sides before the gated silu,
    as vLLM's ``_swiglu_limit_torch`` does for GLM-5.3. vLLM only pairs it with silu.
    """
    act = activation.value if hasattr(activation, 'value') else str(activation) if activation else "silu"
    if swiglu_limit > 0 and act != "silu":
        raise ValueError(f"swiglu_limit={swiglu_limit:g} is defined for gated silu only, "
                         f"not {act!r}")

    # Gated activations: split input into gate and up projections
    if act == "silu":
        gate, up = h.chunk(2, dim=-1)
        if swiglu_limit > 0:
            gate = gate.clamp(max=swiglu_limit)
            up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
        return F.silu(gate) * up
    elif act in ("gelu", "gelu_tanh", "gelu_pytorch_tanh"):
        # gemma-4 experts use gelu_pytorch_tanh (vLLM names it "gelu_tanh").
        # Matching only the bare "gelu" string sent these to the non-gated
        # silu fallback below -> structurally wrong output (garbage).
        gate, up = h.chunk(2, dim=-1)
        approx = "tanh" if "tanh" in act else "none"
        return F.gelu(gate, approximate=approx) * up
    elif act == "relu2":
        gate, up = h.chunk(2, dim=-1)
        return F.relu(gate).square() * up

    # Non-gated activations
    elif act == "silu_no_mul":
        return F.silu(h)
    elif act == "gelu_no_mul":
        return F.gelu(h)
    elif act == "relu2_no_mul":
        return F.relu(h).square()

    # Fallback
    return F.silu(h)


#: Distinguishes "no arena was built for this layer" from "not yet decided". A plain None
#: cannot: the first apply must be able to tell a recorded refusal from an unasked question,
#: or every forward would retry the build.
_ARENA_UNSET = object()


class GLQFusedMoEMethod(FusedMoEMethodBase):
    """GLQ quantized FusedMoE method.

    Stores per-expert compressed GLQ buffers. On apply(), uses fused
    dequant+matmul CUDA kernels for active experts only.

    Weight naming convention (matches NemotronH expert_params_mapping):
    - w13_Qidxs: (num_experts, m_pad_w13, n_blocks) int16
    - w13_SU: (num_experts, m_pad_w13) fp16
    - w13_SV: (n_pad) fp16  — shared across experts
    - w13_Wscale: (num_experts,) fp32
    - w2_Qidxs, w2_SU, w2_SV, w2_Wscale: same pattern for down_proj
    """

    def __init__(self, quant_config, moe=None, prefix: str | None = None):
        super().__init__(moe)
        self.quant_config = quant_config
        # The layer's own name. `get_quant_method` has it; nothing downstream did, so a
        # routing trace could not tell two layers apart — and a residency table keyed on a
        # parsed index would collide decoder layer 0 with mtp.layers.0 (vLLM renumbers the
        # draft block, the checkpoint does not). Optional so older callers still construct.
        self.prefix = prefix
        # e8p MoE: register int64 TC-packed buffers + decode via the e8p path.
        # Loading is codebook-agnostic (vLLM's prefix expert-mapping carries the
        # `Qidxs_e8p` suffix; GLQ's shape-based _glq_weight_loader handles the
        # 16-row-tiled gate/up split), so only create_weights/process/apply differ.
        self.codebook_type = getattr(quant_config, 'codebook', 'e8_shell')

    def get_fused_moe_quant_config(self, layer):
        return None

    def create_weights(
        self,
        layer: nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        weight_loader = extra_weight_attrs.get("weight_loader")

        # HYB trellis MoE stays refused: the fused trellis entries take no tlut, so a HYB
        # checkpoint would decode against a codebook that never reached the kernel. 3INST is
        # supported below. (The old blanket trellis refusal is gone — falling through to the
        # SHELL branch was the danger, and _create_weights_trellis now claims the codebook
        # before that can happen.)
        if self.codebook_type == "trellis" and getattr(self.quant_config, "variant",
                                                       "hyb") != "3inst":
            raise ValueError(
                "GLQ trellis MoE supports only the 3inst variant — the fused trellis entries "
                "take no tlut, so a HYB checkpoint would decode against a codebook the kernel "
                "never sees. Re-quantize with GLQ_TRELLIS_VARIANT=3inst.")

        # GLM-5.3 clamps its SwiGLU, and vLLM passes the limit beside an activation still
        # named silu. Refuse here what no GLQ path for this layer could apply, rather than
        # serve the unclamped function; apply() reads the recorded limit.
        limit = moe_swiglu_limit(self.moe, layer)
        why = swiglu_limit_refusal(
            self.codebook_type,
            self._activation_type(getattr(self.moe, 'activation', None)), limit)
        if why is not None:
            raise ValueError(f"GLQ MoE {getattr(self, 'prefix', None) or ''}: {why}")
        layer.glq_swiglu_limit = limit

        # w13 = gate_up_proj (or just up_proj for non-gated)
        is_gated = getattr(self.moe, 'is_act_and_mul', None)
        if is_gated is None:
            is_gated = getattr(layer, 'is_act_and_mul', False)
        w13_out = 2 * intermediate_size_per_partition if is_gated else intermediate_size_per_partition

        if self.codebook_type == "e8p":
            self._create_weights_e8p(layer, num_experts, hidden_size,
                                     intermediate_size_per_partition, is_gated, w13_out)
            return

        if self.codebook_type == "trellis":
            self._create_weights_trellis(layer, num_experts, hidden_size,
                                         intermediate_size_per_partition, is_gated, w13_out)
            return

        # GLQ (post-v0.2.9) stores BLOCK-DIAGONAL artifacts: m_pad/n_pad equal the
        # TRUE out/in dims (n rounded to a multiple of 8), NOT padded to a power of
        # 2. Allocate the buffers at those true dims so (a) the gate/up loader's
        # `loaded*2 == slot` row-split lands correctly when 2*intermediate isn't a
        # power of 2 (e.g. gemma-4: 2*704=1408), and (b) the per-expert artifact
        # shapes match. (For power-of-2 MoE dims, e.g. sarvam, this is identical to
        # the old _glq_pad and the fast fused kernel still applies.)
        m_pad_w13 = w13_out
        n_pad_w13 = _round8(hidden_size)
        n_blocks_w13 = n_pad_w13 // 8

        # w2 = down_proj
        m_pad_w2 = hidden_size
        n_pad_w2 = _round8(intermediate_size_per_partition)
        n_blocks_w2 = n_pad_w2 // 8

        # Store metadata for apply()
        layer.glq_num_experts = num_experts
        layer.glq_hidden_size = hidden_size
        layer.glq_intermediate_size = intermediate_size_per_partition
        layer.glq_w13_out = w13_out
        layer.glq_is_gated = is_gated
        layer.glq_m_pad_w13 = m_pad_w13
        layer.glq_m_pad_w2 = m_pad_w2
        layer.glq_n_pad_w13 = n_pad_w13
        layer.glq_n_pad_w2 = n_pad_w2

        # w13 compressed buffers
        layer.w13_Qidxs = _make_glq_param(
            torch.zeros(num_experts, m_pad_w13, n_blocks_w13, dtype=torch.int16))
        layer.w13_SU = _make_glq_param(
            torch.ones(num_experts, m_pad_w13, dtype=torch.float16))
        layer.w13_SV = _make_glq_param(
            torch.ones(n_pad_w13, dtype=torch.float16))
        layer.w13_Wscale = _make_glq_param(
            torch.ones(num_experts, dtype=torch.float32))

        # w2 compressed buffers
        layer.w2_Qidxs = _make_glq_param(
            torch.zeros(num_experts, m_pad_w2, n_blocks_w2, dtype=torch.int16))
        layer.w2_SU = _make_glq_param(
            torch.ones(num_experts, m_pad_w2, dtype=torch.float16))
        layer.w2_SV = _make_glq_param(
            torch.ones(n_pad_w2, dtype=torch.float16))
        layer.w2_Wscale = _make_glq_param(
            torch.ones(num_experts, dtype=torch.float32))

        # Stage 2 buffers (3/4bpw)
        layer.w13_Qidxs2 = _make_glq_param(
            torch.zeros(num_experts, m_pad_w13, n_blocks_w13, dtype=torch.int16))
        layer.w13_inv_resid_scale = _make_glq_param(
            torch.zeros(num_experts, dtype=torch.float32))
        layer.w2_Qidxs2 = _make_glq_param(
            torch.zeros(num_experts, m_pad_w2, n_blocks_w2, dtype=torch.int16))
        layer.w2_inv_resid_scale = _make_glq_param(
            torch.zeros(num_experts, dtype=torch.float32))

        # Stage 3 buffers (5/6 bpw). Unlike the LINEAR path (which registers a tiny
        # sentinel resized on load by `_glq_weight_loader`), the MoE path loads each
        # expert through vLLM's FusedMoE default weight_loader, which writes
        # `param.data[expert_id] = loaded` WITHOUT resizing — so the slot must be
        # pre-sized at the full (E, m_pad, n_blocks) shape, exactly like Qidxs2 above.
        # A (E,1,1) sentinel here makes the loaded (m_pad, n_blocks) tensor land in a
        # 1-element slot, and the stage-3 kernel then reads out of bounds (illegal
        # memory access during the profiling forward). Only >4 bpw checkpoints carry
        # Qidxs3, so pre-allocate the full buffer only then; <=4 bpw keeps a tiny
        # placeholder whose zero inv_resid_scale2 makes the kernel skip stage 3
        # per-expert (and avoids the per-expert VRAM cost on 2-stage models). Stage 3
        # reuses the PRIMARY 65536-entry codebook (mirrors the linear path), not cb2.
        _has_stage3 = float(getattr(self.quant_config, 'bpw', 2)) > 4.0
        if _has_stage3:
            layer.w13_Qidxs3 = _make_glq_param(
                torch.zeros(num_experts, m_pad_w13, n_blocks_w13, dtype=torch.int16))
            layer.w2_Qidxs3 = _make_glq_param(
                torch.zeros(num_experts, m_pad_w2, n_blocks_w2, dtype=torch.int16))
        else:
            layer.w13_Qidxs3 = _make_glq_param(
                torch.zeros(num_experts, 1, 1, dtype=torch.int16))
            layer.w2_Qidxs3 = _make_glq_param(
                torch.zeros(num_experts, 1, 1, dtype=torch.int16))
        layer.w13_inv_resid_scale2 = _make_glq_param(
            torch.zeros(num_experts, dtype=torch.float32))
        layer.w2_inv_resid_scale2 = _make_glq_param(
            torch.zeros(num_experts, dtype=torch.float32))

    def _create_weights_e8p(self, layer, num_experts, hidden_size, inter, is_gated, w13_out):
        """e8p MoE buffers: int64 TC-packed Qidxs_e8p (+ RVQ residual stages) per expert,
        registered FULL-SIZE so vLLM's FusedMoE loader copies in-place per expert. Names
        carry the `_e8p`/`_e81b` suffixes so vLLM's prefix expert-mapping + the shape-based
        `_glq_weight_loader` route `gate_proj.Qidxs_e8p` -> `w13_Qidxs_e8p` (gate/up split on
        the per-expert slot's mp16 axis-0). Mirrors the single-linear e8p create_weights."""
        from .linear_method import _e8p_pad

        def _dims(out_sz, in_sz):
            m_pad, n_pad = _e8p_pad(out_sz, 16), _e8p_pad(in_sz, 64)
            return m_pad, n_pad, max(m_pad // 16, 1), max(n_pad // 64, 1)

        m_pad_w13, n_pad_w13, mp16_w13, nb64_w13 = _dims(w13_out, hidden_size)
        m_pad_w2, n_pad_w2, mp16_w2, nb64_w2 = _dims(hidden_size, inter)

        layer.glq_num_experts = num_experts
        layer.glq_hidden_size = hidden_size
        layer.glq_intermediate_size = inter
        layer.glq_w13_out = w13_out
        layer.glq_is_gated = is_gated
        layer.glq_m_pad_w13, layer.glq_n_pad_w13 = m_pad_w13, n_pad_w13
        layer.glq_m_pad_w2, layer.glq_n_pad_w2 = m_pad_w2, n_pad_w2
        layer.glq_is_e8p = True

        bpw = int(float(getattr(self.quant_config, 'bpw', 4)))
        # Residual stage codebook per stage k (0-indexed): E8P unless E81B-final of odd bpw.
        _nf = bpw // 2
        _st = [False] * _nf + ([True] if bpw % 2 == 1 else [])

        def _reg(prefix, mp16, nb64, m_pad, n_pad):
            setattr(layer, f"{prefix}_Qidxs_e8p", _make_glq_param(
                torch.zeros(num_experts, mp16, nb64, 8, 4, dtype=torch.int64)))
            setattr(layer, f"{prefix}_SU", _make_glq_param(
                torch.ones(num_experts, m_pad, dtype=torch.float16)))
            setattr(layer, f"{prefix}_SV", _make_glq_param(
                torch.ones(n_pad, dtype=torch.float16)))
            setattr(layer, f"{prefix}_Wscale", _make_glq_param(
                torch.ones(num_experts, dtype=torch.float32)))
            setattr(layer, f"{prefix}_inv_resid_scale", _make_glq_param(
                torch.zeros(num_experts, dtype=torch.float32)))
            setattr(layer, f"{prefix}_inv_resid_scale2", _make_glq_param(
                torch.zeros(num_experts, dtype=torch.float32)))
            setattr(layer, f"{prefix}_inv_resid_scale3", _make_glq_param(
                torch.zeros(num_experts, dtype=torch.float32)))
            # Residual stages k=1,2,3 -> Qidxs{k+1}_(e8p|e81b). Register the variant the
            # recipe uses at FULL (E,...) shape; the other variant + inactive stages are
            # (E,1,...) sentinels collapsed to numel-0 in process (the decode numel-gates them).
            for k in (1, 2, 3):
                active = len(_st) > k
                is_e81b = active and _st[k]
                e8p_t = (torch.zeros(num_experts, mp16, nb64, 8, 4, dtype=torch.int64)
                         if active and not is_e81b
                         else torch.zeros(num_experts, 1, 1, 1, 1, dtype=torch.int64))
                e81b_t = (torch.zeros(num_experts, m_pad, nb64, dtype=torch.int64)
                          if is_e81b
                          else torch.zeros(num_experts, 1, 1, dtype=torch.int64))
                setattr(layer, f"{prefix}_Qidxs{k + 1}_e8p", _make_glq_param(e8p_t))
                setattr(layer, f"{prefix}_Qidxs{k + 1}_e81b", _make_glq_param(e81b_t))

        _reg("w13", mp16_w13, nb64_w13, m_pad_w13, n_pad_w13)
        _reg("w2", mp16_w2, nb64_w2, m_pad_w2, n_pad_w2)

    def _create_weights_trellis(self, layer, num_experts, hidden_size, inter, is_gated,
                                w13_out):
        """Per-expert trellis buffers, registered FULL-SIZE so vLLM's FusedMoE loader
        ``copy_``s each expert in place (registering small and resizing is what broke the
        e8p cudagraph path — see the param_data revert).

        Shapes come from ``glq_vllm.moe_shapes.trellis_moe_shapes``, which derives the
        per-stage rates from ``trellis_rvq_recipe`` rather than a second table, and refuses
        a gate/up split that is not 32-row aligned.
        """
        from .moe_shapes import trellis_moe_shapes

        # Each projection at the layer's own rate. A mixed map's config.json `bpw` is the
        # parameter-weighted mean (4.62 -> int 4), so sizing from it would give a 5 bpw w13
        # no stage-2 buffer and a 3 bpw w2 a 4 bpw one. The global rate stays the fallback:
        # a uniform map resolves to it anyway, and a config without the lookup (or a method
        # built without a prefix) keeps today's sizing.
        bpw = w2_bpw = int(float(getattr(self.quant_config, 'bpw', 4)))
        lookup = getattr(self.quant_config, "moe_trellis_rates", None)
        prefix = getattr(self, "prefix", None)
        rates = lookup(prefix) if callable(lookup) and prefix else None
        if rates is not None:
            bpw = rates[0] if rates[0] is not None else bpw
            w2_bpw = rates[1] if rates[1] is not None else w2_bpw
        shapes = trellis_moe_shapes(num_experts, hidden_size, inter, w13_out, bpw, w2_bpw)

        layer.glq_num_experts = num_experts
        layer.glq_hidden_size = hidden_size
        layer.glq_intermediate_size = inter
        layer.glq_w13_out = w13_out
        layer.glq_is_gated = is_gated
        layer.glq_is_trellis = True
        layer.glq_bpw = bpw                  # w13 (gate/up)
        layer.glq_w2_bpw = w2_bpw            # w2 (down)
        # trellis never pads: m_pad/n_pad ARE the true dims (block-diagonal RHT).
        layer.glq_m_pad_w13, layer.glq_n_pad_w13 = w13_out, hidden_size
        layer.glq_m_pad_w2, layer.glq_n_pad_w2 = hidden_size, inter

        _i16 = torch.int16
        for pfx in ("w13", "w2"):
            setattr(layer, f"{pfx}_trellis_packed", _make_glq_param(
                torch.zeros(*shapes[f"{pfx}_trellis_packed"], dtype=_i16)))
            setattr(layer, f"{pfx}_trellis_packed2", _make_glq_param(
                torch.zeros(*shapes[f"{pfx}_trellis_packed2"], dtype=_i16)))
            setattr(layer, f"{pfx}_SU", _make_glq_param(
                torch.ones(*shapes[f"{pfx}_SU"], dtype=torch.float16)))
            setattr(layer, f"{pfx}_SV", _make_glq_param(
                torch.ones(*shapes[f"{pfx}_SV"], dtype=torch.float16)))
            setattr(layer, f"{pfx}_Wscale", _make_glq_param(
                torch.ones(*shapes[f"{pfx}_Wscale"], dtype=torch.float32)))
            setattr(layer, f"{pfx}_inv_resid_scale2", _make_glq_param(
                torch.zeros(*shapes[f"{pfx}_inv_resid_scale2"], dtype=torch.float32)))

    def _process_trellis(self, layer):
        """Post-load: block-diagonal RHT metadata per shard + the load-time invariant.

        The invariant mirrors ``linear_method._setup_trellis_weights``: vLLM has no dense
        fallback, so a checkpoint whose stage layout disagrees with the recipe would serve
        stage-1-only output at 4 bpw quality with no error. ``has_s2`` and ``inv_rs2``
        resolve in ONE expression for the same reason they do there — the e8p stage-3/4
        silent drop came from a flag and a scale resolved under different conditions.
        """
        from glq.hadamard import _block_decompose as _bd
        from glq.quantized_linear import _pack_block_meta as _pbm
        from glq.trellis import trellis_rvq_recipe

        dev = layer.w13_trellis_packed.device
        # Per projection: under a mixed map w13 and w2 of one layer can sit on opposite sides
        # of the 4/5 bpw stage boundary.
        rate = {"w13": int(layer.glq_bpw),
                "w2": int(getattr(layer, "glq_w2_bpw", layer.glq_bpw))}

        meta = {}
        for pfx in ("w13", "w2"):
            bpw = rate[pfx]
            want_s2 = len(trellis_rvq_recipe(bpw)) > 1
            packed2 = getattr(layer, f"{pfx}_trellis_packed2")
            has_s2 = packed2.numel() > getattr(layer, "glq_num_experts")   # > sentinel
            n_pad = getattr(layer, f"glq_n_pad_{pfx}")
            m_pad = getattr(layer, f"glq_m_pad_{pfx}")
            bn, bm = _bd(n_pad), _bd(m_pad)
            meta[pfx] = {
                'has_s2': has_s2,
                'n_pad': n_pad, 'm_pad': m_pad,
                # int64 on CPU: the C++ op reads block sizes host-side via data_ptr to pick
                # grid/threads/smem, and the schema types them Long. int32 here fails with
                # "expected scalar type Long but found Int" only once a real forward runs.
                '_bn': torch.tensor(bn, dtype=torch.int64, device='cpu'),
                '_bm': torch.tensor(bm, dtype=torch.int64, device='cpu'),
                # _pack_block_meta builds on CPU; move after, as linear_method does.
                '_bnm': _pbm(bn).to(dev), '_bmm': _pbm(bm).to(dev),
            }
            if want_s2 and not has_s2:
                raise RuntimeError(
                    f"GLQ trellis {bpw} bpw MoE {pfx}: trellis_packed2 is missing, "
                    "so the residual stage would be dropped and every expert would serve "
                    "4 bpw quality. Re-export with a glq that writes stacked-RVQ storage.")
            if not want_s2 and has_s2:
                raise RuntimeError(
                    f"GLQ trellis {bpw} bpw MoE {pfx}: the checkpoint carries a "
                    "trellis_packed2 the recipe has no stage for — quantization_config's "
                    "rate for this projection and the stored stage layout disagree.")
            if has_s2:
                irs = getattr(layer, f"{pfx}_inv_resid_scale2")
                if float(irs.abs().max().item()) == 0.0:
                    raise RuntimeError(
                        f"GLQ trellis {bpw} bpw MoE {pfx}: trellis_packed2 is "
                        "present but every inv_resid_scale2 is 0.0 — the residual would "
                        "decode to nothing. The checkpoint is half-written.")
        layer._glq_trellis_moe_meta = meta

        # Can the fused grouped op serve this layer? Everything here is a static property of
        # the WEIGHTS, so resolve it once at load rather than per forward. Each clause is a
        # hard requirement of glq_fused_moe_trellis_3inst_cuda, and failing the gate means
        # the eager per-expert loop — correct, just not capturable. The gated-activation
        # requirement is deliberately NOT folded in here: `layer.activation` is a runner
        # attribute that need not be set at load time, and a missing one would read as the
        # silu default. apply() checks it, as _apply_e8p's ladder does.
        ok = True
        for pfx in ("w13", "w2"):
            m = meta[pfx]
            ok = ok and m['m_pad'] % 32 == 0 and m['n_pad'] % 64 == 0
            ok = ok and m['m_pad'] <= 16384 and m['n_pad'] <= 16384
            # Stage-1 rate must be 2-4: the kernel's R ladder ends in a bare `else` that
            # runs R=4, which over narrower data decodes a neighbour's bits into plausible
            # garbage. R=1 is legal ONLY as the bpw-5 residual.
            r1 = getattr(layer, f"{pfx}_trellis_packed").shape[-1] // 16
            ok = ok and 2 <= r1 <= 4
            if m['has_s2']:
                r2 = getattr(layer, f"{pfx}_trellis_packed2").shape[-1] // 16
                ok = ok and 1 <= r2 <= 4
        layer.glq_trellis_fused_ok = bool(ok)
        self._record_offload_facts(layer)
        self._try_build_arena(layer)

    @staticmethod
    def _arena_report_every() -> int:
        """Eager calls between hit-rate reports; 0 (default) is silent. Evidence that the
        cache engaged, since a cache at a 0% hit rate still emits correct tokens."""
        import os as _os
        return int(_os.environ.get("GLQ_MOE_ARENA_REPORT_EVERY", "0"))

    @staticmethod
    def _arena_sources(layer) -> dict:
        """The per-expert tensors the arena pages. One definition, used by both the
        allocation and the later source binding, so the two cannot disagree about the set."""
        names = [f"{p}_{s}" for p in ("w13", "w2")
                 for s in ("trellis_packed", "trellis_packed2", "SU", "Wscale",
                           "inv_resid_scale2")]
        return {n: getattr(layer, n) for n in names if hasattr(layer, n)}

    @staticmethod
    def _record_offload_facts(layer) -> None:
        """Note how much is offloaded, WHILE the vLLM config context is still active.

        `get_current_vllm_config()` is backed by a context that model loading sets and a
        forward does not. Called from `apply` it raises AssertionError, and vLLM's own message
        names the case: *"a CustomOp was instantiated at module import time or model forward
        time when config is not set"*. An earlier version read it at first apply, swallowed
        that, and recorded 0.00 GiB offloaded against vLLM's own "Total CPU offloaded
        parameters: 41.48" — so the arena declined on every layer and a whole A/B measured the
        baseline twice.

        Tensor introspection is not an alternative: a UVA view reports `is_cuda=True` with
        host storage behind it, so is_cuda/is_pinned cannot distinguish it from a resident
        tensor. The config is the only unambiguous source, and this is the only place it can
        be read.
        """
        layer.glq_offload_gib = 0.0
        layer.glq_offload_params = None
        try:
            from vllm.config import get_current_vllm_config
            uva = getattr(getattr(get_current_vllm_config(), 'offload_config', None),
                          'uva', None)
            layer.glq_offload_gib = float(getattr(uva, 'cpu_offload_gb', 0) or 0)
            layer.glq_offload_params = getattr(uva, 'cpu_offload_params', None)
        except Exception:                             # noqa: BLE001 - read as no offload
            pass

    def _try_build_arena(self, layer):
        """Arena for this layer, built on the FIRST apply and cached. Returns it or None.

        ``_try_`` as in `inference_kernel._try_load_cuda_ext`: declining is an ordinary
        outcome, never an error, and it must not block a forward.

        **Built here rather than in `process_weights_after_loading`, for two measured
        reasons.** vLLM's UVA offload runs *after* weight processing — at that point the
        expert tensors are still on the device, so an offload check there reported 0.00 GiB
        against vLLM's own "Total CPU offloaded parameters: 41.48" and the arena declined on
        every layer. Worse, the tensor objects read then may be replaced by UVA views later,
        so a `sources` dict captured at load time can hold tensors the op no longer uses.
        Reading them at first apply gets their final form.

        It also allocates in the right place: the first apply happens inside vLLM's memory
        profiling forward, so the arena's footprint is counted before the KV pool is sized,
        rather than competing with a pool that has already been fixed.
        """
        import os as _os

        cached = getattr(layer, 'glq_arena', _ARENA_UNSET)
        if cached is not _ARENA_UNSET:
            # Allocated at load time. Bind the sources once, on the first forward, because
            # vLLM's UVA offload runs after weight processing and replaces what the op reads.
            if cached is not None and not getattr(layer, 'glq_arena_bound', False):
                layer.glq_arena_bound = True
                try:
                    cached.rebind_sources(self._arena_sources(layer))
                except Exception as e:                # noqa: BLE001
                    layer.glq_arena = None
                    print(f"glq[{self.prefix}]: expert arena disabled, source binding failed "
                          f"({type(e).__name__}: {e})", flush=True)
                    return None
            return cached
        layer.glq_arena = None               # a refusal is recorded, never retried

        try:
            from .expert_arena import ExpertArena, arena_decision_from_env
        except Exception as e:                        # noqa: BLE001
            print(f"glq: expert arena unavailable ({type(e).__name__}: {e})", flush=True)
            return None

        if not _os.environ.get("GLQ_MOE_EXPERT_CACHE", "").strip():
            return None                      # off by default; stay silent on the hot path

        sources = self._arena_sources(layer)
        if not sources:
            return None

        # Recorded at load time by `_record_offload_facts`; the config context this comes
        # from is not available here.
        off_gib = float(getattr(layer, 'glq_offload_gib', 0.0) or 0.0)
        off_params = getattr(layer, 'glq_offload_params', None)
        experts_offloaded = (not off_params) or ('experts' in set(off_params))
        offloaded = int(off_gib * 1024**3) if experts_offloaded else 0

        n_moe = len(getattr(self.quant_config, '_moe_containers', ()) or ()) or 1
        top_k = int(getattr(self.moe, 'experts_per_token', 0)
                    or getattr(layer, 'top_k', 0) or 0)
        if top_k <= 0:
            print(f"glq[{self.prefix}]: expert arena needs top_k and the layer reports none, "
                  f"so the simultaneity precondition cannot be checked; declining",
                  flush=True)
            return None

        d = arena_decision_from_env(
            _os.environ, n_layers=n_moe, n_experts=layer.glq_num_experts, top_k=top_k,
            hidden_size=layer.glq_hidden_size, inter=layer.glq_intermediate_size,
            w13_out=layer.glq_w13_out, bpw=layer.glq_bpw,
            w2_bpw=getattr(layer, 'glq_w2_bpw', None), offloaded_bytes=offloaded)
        print(f"glq[{self.prefix}]: {d.reason}", flush=True)
        if not d.enabled:
            return None
        try:
            layer.glq_arena = ExpertArena(d, sources, n_experts=layer.glq_num_experts)
            layer.glq_arena.warmup()        # compile Triton before cudagraph capture
        except Exception as e:                        # noqa: BLE001
            layer.glq_arena = None
            print(f"glq[{self.prefix}]: expert arena not built ({type(e).__name__}: {e})",
                  flush=True)
        return layer.glq_arena

    def _apply_trellis(self, layer, x, topk_weights, topk_ids):
        """Trellis MoE **fallback**: per-expert loop reusing ``E8RHTLinear._trellis_linear_apply``
        — the same staticmethod the single-linear vLLM path and HF both run, so all three
        share one validated decode.

        Eager and NOT cudagraph-capturable: the loop's `.unique()` and `.item()` are host
        syncs. ``torch.ops.glq.fused_moe_trellis_3inst`` is the capturable path and the
        default; this stays reachable for prefill (tokens > ``GLQ_MOE_BD_MAX_TOKENS``), for
        layers the fused gate rejects, and via ``GLQ_MOE_FORCE_FALLBACK=1`` — which is what
        makes it the A/B reference the fused path is validated against.
        """
        from glq.quantized_linear import E8RHTLinear
        _apply = E8RHTLinear._trellis_linear_apply

        dtype = x.dtype
        meta = layer._glq_trellis_moe_meta
        hidden, inter, w13_out = (layer.glq_hidden_size, layer.glq_intermediate_size,
                                  layer.glq_w13_out)
        activation = getattr(layer, 'activation', None)
        _empty = torch.empty(0, dtype=torch.int16, device=x.device)

        def _shard(pfx, xin, in_f, out_f, e):
            m = meta[pfx]
            p2 = getattr(layer, f"{pfx}_trellis_packed2")
            return _apply(
                xin, getattr(layer, f"{pfx}_SV"), getattr(layer, f"{pfx}_SU")[e],
                getattr(layer, f"{pfx}_trellis_packed")[e],
                None,                                   # tlut: 3INST only, never a tlut
                m['_bn'], m['_bm'], m['_bnm'], m['_bmm'],
                float(getattr(layer, f"{pfx}_Wscale")[e].item()),
                in_f, out_f, m['n_pad'], m['m_pad'],
                bias=None, out_dtype=torch.float16,
                trellis_packed2=(p2[e] if m['has_s2'] else _empty),
                inv_resid_scale2=(float(getattr(layer, f"{pfx}_inv_resid_scale2")[e].item())
                                  if m['has_s2'] else 0.0))

        out = torch.zeros(x.shape[0], hidden, dtype=dtype, device=x.device)
        for et in topk_ids.unique():
            e = int(et.item())
            mask = (topk_ids == e)
            token_mask = mask.any(dim=1)
            ew = (topk_weights * mask.float()).sum(dim=1)[token_mask]
            xt = x[token_mask].to(torch.float16)
            h = _shard("w13", xt, hidden, w13_out, e)
            h = _apply_activation(h, activation,
                                  swiglu_limit=getattr(layer, 'glq_swiglu_limit', 0.0))
            y = _shard("w2", h, inter, hidden, e)
            out[token_mask] += y.to(dtype) * ew.unsqueeze(-1)
        return out

    def _apply_trellis_cpu(self, layer, x, topk_weights, topk_ids, activation):
        """Fused CPU MoE decode — or None when this layer has to take the per-expert loop.

        ``glq_fused_moe_trellis_3inst_cpu`` does the whole block in one extension call
        (per-expert bracket, gated activation, fixed-k-order reduce) where ``_apply_trellis``
        runs a Python loop of dense-op calls. Measured at the 26B-A4B's shapes on an 8-vCPU
        Sapphire Rapids, T=1: 1.09-1.21x over the loop depending on ISA tier.

        The CUDA gate's token cap is deliberately not reused. There it exists so prefill
        skips a decode-shaped kernel; here the op switches to decompress+GEMM internally
        above ``glq_cpu::batch_max()``, and the loop it would fall back to bottoms out in
        the same CPU bracket — so a cap would only cost the grouping win.
        """
        import os as _os

        from glq import inference_kernel_cpu as _ikc

        from ._dispatch import moe_cpu_fused_refusal

        meta = layer._glq_trellis_moe_meta
        m13, m2 = meta['w13'], meta['w2']
        hidden, inter, w13_out = (layer.glq_hidden_size, layer.glq_intermediate_size,
                                  layer.glq_w13_out)
        ext = _ikc._glq_cpu if _ikc._try_load_cpu_ext() else None
        why = moe_cpu_fused_refusal(
            fused_shape_ok=bool(getattr(layer, 'glq_trellis_fused_ok', False)),
            has_stage2=bool(m13['has_s2'] or m2['has_s2']),
            # The op passes logical dims to its bracket, as the dense CPU entry does; both
            # rest on trellis' unpadded layout (block-diagonal RHT sized to the layer).
            unpadded=(m13['n_pad'] == hidden and m13['m_pad'] == w13_out
                      and m2['n_pad'] == inter and m2['m_pad'] == hidden),
            activation_type=self._activation_type(activation),
            ext_has_entry=(ext is not None
                           and hasattr(ext, 'glq_fused_moe_trellis_3inst_cpu')),
            force_fallback=_os.environ.get("GLQ_MOE_FORCE_FALLBACK", "0") != "0",
            cpu_fused_enabled=_os.environ.get("GLQ_FUSED_TRELLIS_CPU", "1") != "0",
            swiglu_limit=getattr(layer, 'glq_swiglu_limit', 0.0))
        if why is not None:
            global _WARNED_CPU_MOE_FALLBACK
            if not _WARNED_CPU_MOE_FALLBACK:
                _WARNED_CPU_MOE_FALLBACK = True
                warnings.warn(f"GLQ trellis MoE on CPU is using the per-expert loop: {why}. "
                              f"Correct, but slower than the fused CPU op.", RuntimeWarning)
            return None

        # The op takes activations in any float dtype (it casts to fp32 itself, which is
        # what the CPU decode runs in) and returns fp32.
        out = ext.glq_fused_moe_trellis_3inst_cpu(
            x, topk_ids, topk_weights,
            layer.w13_trellis_packed, layer.w13_SU, layer.w13_SV, layer.w13_Wscale,
            layer.w2_trellis_packed, layer.w2_SU, layer.w2_SV, layer.w2_Wscale,
            hidden, inter, w13_out,
            m13['_bnm'], m13['_bmm'], m2['_bnm'], m2['_bmm'],
            self._activation_type(activation))
        return out.to(x.dtype)

    def _process_e8p(self, layer):
        """e8p MoE: cache grids + block-diag RHT tensors + per-expert scalars; collapse
        unused residual sentinels to numel-0. Mirrors linear_method._setup_e8p_weights."""
        from .linear_method import _ensure_codebook, _try_load_cuda_ext
        from glq.hadamard import _block_decompose as _bd
        from glq.quantized_linear import _pack_block_meta as _pbm

        dev = layer.w13_Qidxs_e8p.device
        grid_cb, e81b_cb = _ensure_codebook(dev, max_bpw=8, codebook_type="e8p")
        _try_load_cuda_ext()
        layer._glq_e8p_grid = grid_cb.grid_packed_abs.to(dev)
        layer._glq_e81b_grid = e81b_cb.e81b_grid.to(dev) if e81b_cb is not None else None

        # Re-read padded dims from the loaded stage-0 buffers (pow2/block-diag agnostic).
        layer.glq_m_pad_w13 = layer.w13_Qidxs_e8p.shape[1] * 16
        layer.glq_n_pad_w13 = layer.w13_Qidxs_e8p.shape[2] * 64
        layer.glq_m_pad_w2 = layer.w2_Qidxs_e8p.shape[1] * 16
        layer.glq_n_pad_w2 = layer.w2_Qidxs_e8p.shape[2] * 64

        # Move e8p buffers to device IN PLACE (mutate .data — never reassign Parameter);
        # collapse residual sentinels (per-expert slot is 1 element) to numel-0 so the
        # decode's numel gate skips the inactive stage/variant.
        for prefix in ("w13", "w2"):
            for attr in [f"{prefix}_Qidxs_e8p", f"{prefix}_SU", f"{prefix}_SV",
                         f"{prefix}_Wscale", f"{prefix}_inv_resid_scale",
                         f"{prefix}_inv_resid_scale2", f"{prefix}_inv_resid_scale3"]:
                t = getattr(layer, attr, None)
                if t is not None and t.device != dev:
                    t.data = t.data.to(dev)
            for k in (2, 3, 4):
                for var in ("e8p", "e81b"):
                    t = getattr(layer, f"{prefix}_Qidxs{k}_{var}", None)
                    if t is None:
                        continue
                    if t.dim() >= 2 and t.shape[1] <= 1:           # sentinel -> numel-0
                        t.data = torch.empty(0, dtype=torch.int64, device=dev)
                    elif t.device != dev:
                        t.data = t.data.to(dev)

        # Block-diagonal RHT tensors — shared across experts (same shape per prefix).
        def _blocks(m_pad, n_pad):
            bn, bm = _bd(n_pad), _bd(m_pad)
            return {'_bn': torch.tensor(bn, dtype=torch.int64, device='cpu'),
                    '_bm': torch.tensor(bm, dtype=torch.int64, device='cpu'),
                    '_bnm': _pbm(bn).to(dev), '_bmm': _pbm(bm).to(dev)}
        layer._glq_e8p_blocks_w13 = _blocks(layer.glq_m_pad_w13, layer.glq_n_pad_w13)
        layer._glq_e8p_blocks_w2 = _blocks(layer.glq_m_pad_w2, layer.glq_n_pad_w2)

        # Per-expert scalars (avoid a GPU->CPU sync each forward).
        n = layer.glq_num_experts
        for pfx in ("w13", "w2"):
            setattr(layer, f"glq_{pfx}_wscale",
                    [getattr(layer, f"{pfx}_Wscale")[i].item() for i in range(n)])
            for s, attr in ((1, "inv_resid_scale"), (2, "inv_resid_scale2"), (3, "inv_resid_scale3")):
                setattr(layer, f"glq_{pfx}_inv_rs{'' if s == 1 else s}",
                        [getattr(layer, f"{pfx}_{attr}")[i].item() for i in range(n)])

        # Eligibility for the fused grouped-e8p op (v1 = 4bpw: E8P stage-0 + optional
        # E8P stage-1). The fused op consumes only Qidxs_e8p + Qidxs2_e8p; recipes with
        # an E81B stage or a stage-2/3 E8P residual (odd / 5-8 bpw) fall back to the
        # per-expert loop. Computed once at load (the sentinels are already collapsed).
        def _fused_ok(pfx):
            # Full N-stage (E8P stages 0-3 + an optional E81B residual) is fused.
            # The E81B grouped WMMA needs m_pad % 32 == 0 (E8P needs only 16); a layer
            # with an E81B stage whose m_pad isn't a multiple of 32 falls back to the
            # per-expert loop (correct, eager).
            has_e81b = any((getattr(layer, f"{pfx}_Qidxs{k}_e81b", None) is not None
                            and getattr(layer, f"{pfx}_Qidxs{k}_e81b").numel() > 0)
                           for k in (2, 3, 4))
            if has_e81b and getattr(layer, f"glq_m_pad_{pfx}") % 32 != 0:
                return False
            return True
        layer.glq_e8p_fused_ok = _fused_ok("w13") and _fused_ok("w2")

        for _name, param in layer.named_parameters():
            if hasattr(param, 'weight_loader'):
                del param.weight_loader

    def _apply_e8p(self, layer, x, topk_weights, topk_ids):
        """e8p MoE baseline: per-expert loop reusing E8RHTLinear._e8p_linear_apply (the
        proven single-linear e8p decode). Correct + compressed; eager (not cudagraph).
        The fused grouped-e8p op replaces this in Phase B."""
        from glq.quantized_linear import E8RHTLinear
        _apply = E8RHTLinear._e8p_linear_apply
        dtype, device = x.dtype, x.device
        grid, e81b_grid = layer._glq_e8p_grid, layer._glq_e81b_grid
        n = layer.glq_num_experts
        hidden, inter, w13_out = (layer.glq_hidden_size, layer.glq_intermediate_size,
                                  layer.glq_w13_out)
        activation = getattr(layer, 'activation', None)
        _empty = torch.empty(0, dtype=torch.int64, device=device)

        def _sl(buf, e):
            return buf[e] if (buf is not None and buf.numel() > 0 and buf.shape[0] == n) else _empty

        def _shard(pfx, xin, in_f, out_f, e):
            blk = getattr(layer, f"_glq_e8p_blocks_{pfx}")
            q2e, q2b = _sl(getattr(layer, f"{pfx}_Qidxs2_e8p"), e), _sl(getattr(layer, f"{pfx}_Qidxs2_e81b"), e)
            q3e, q3b = _sl(getattr(layer, f"{pfx}_Qidxs3_e8p"), e), _sl(getattr(layer, f"{pfx}_Qidxs3_e81b"), e)
            q4e, q4b = _sl(getattr(layer, f"{pfx}_Qidxs4_e8p"), e), _sl(getattr(layer, f"{pfx}_Qidxs4_e81b"), e)
            return _apply(
                xin, getattr(layer, f"{pfx}_SV"), getattr(layer, f"{pfx}_SU")[e],
                getattr(layer, f"{pfx}_Qidxs_e8p")[e], q2e, q2b, grid, e81b_grid,
                getattr(layer, f"glq_{pfx}_wscale")[e],
                getattr(layer, f"glq_{pfx}_inv_rs")[e],
                q2e.numel() > 0, q2b.numel() > 0,
                in_f, out_f, getattr(layer, f"glq_n_pad_{pfx}"), getattr(layer, f"glq_m_pad_{pfx}"),
                blk['_bn'], blk['_bm'], blk['_bnm'], blk['_bmm'],
                Qidxs3_e8p=q3e, Qidxs3_e81b=q3b, Qidxs4_e8p=q4e, Qidxs4_e81b=q4b,
                has_e8p3=q3e.numel() > 0, has_e81b3=q3b.numel() > 0,
                has_e8p4=q4e.numel() > 0, has_e81b4=q4b.numel() > 0,
                inv_rs2=getattr(layer, f"glq_{pfx}_inv_rs2")[e],
                inv_rs3=getattr(layer, f"glq_{pfx}_inv_rs3")[e],
                bias=None, out_dtype=torch.float16)

        out = torch.zeros(x.shape[0], hidden, dtype=dtype, device=device)
        for et in topk_ids.unique():
            e = int(et.item())
            mask = (topk_ids == e)
            token_mask = mask.any(dim=1)
            ew = (topk_weights * mask.float()).sum(dim=1)[token_mask]
            xt = x[token_mask].to(torch.float16)
            h = _shard("w13", xt, hidden, w13_out, e)
            h = _apply_activation(h, activation,
                                  swiglu_limit=getattr(layer, 'glq_swiglu_limit', 0.0))
            y = _shard("w2", h, inter, hidden, e)
            out[token_mask] += y.to(dtype) * ew.unsqueeze(-1)
        return out

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        """Ensure codebook is on device. Cache per-expert metadata for fast apply()."""
        if getattr(layer, 'glq_is_e8p', False):
            self._process_e8p(layer)
            return
        if getattr(layer, 'glq_is_trellis', False):
            self._process_trellis(layer)
            return
        device = layer.w13_Qidxs.device
        bpw = getattr(self.quant_config, 'bpw', 2)

        # Update PADDED dims from actual loaded weight shapes
        if layer.w13_Qidxs.dim() == 3 and layer.w13_Qidxs.shape[1] > 0:
            layer.glq_m_pad_w13 = layer.w13_Qidxs.shape[1]
            layer.glq_n_pad_w13 = layer.w13_Qidxs.shape[2] * 8
            if layer.glq_m_pad_w13 <= layer.glq_intermediate_size:
                layer.glq_is_gated = False
                layer.glq_w13_out = layer.glq_intermediate_size
        if layer.w2_Qidxs.dim() == 3 and layer.w2_Qidxs.shape[1] > 0:
            layer.glq_m_pad_w2 = layer.w2_Qidxs.shape[1]
            layer.glq_n_pad_w2 = layer.w2_Qidxs.shape[2] * 8

        # Check if any expert has stage2
        max_bpw = 2
        for i in range(layer.glq_num_experts):
            if layer.w13_inv_resid_scale[i].item() != 0.0:
                max_bpw = max(max_bpw, bpw)
                break

        _ensure_codebook(device, max_bpw=max_bpw)

        # Ensure all weight tensors are on GPU
        for attr in ['w13_Qidxs', 'w13_SU', 'w13_SV', 'w13_Wscale',
                     'w2_Qidxs', 'w2_SU', 'w2_SV', 'w2_Wscale',
                     'w13_Qidxs2', 'w13_inv_resid_scale',
                     'w2_Qidxs2', 'w2_inv_resid_scale',
                     'w13_Qidxs3', 'w13_inv_resid_scale2',
                     'w2_Qidxs3', 'w2_inv_resid_scale2']:
            t = getattr(layer, attr, None)
            if t is not None and t.device != device:
                setattr(layer, attr, torch.nn.Parameter(t.data.to(device), requires_grad=False))

        # Disable stage 3 on <=4 bpw layers. create_weights registers a (E,1,1)
        # Qidxs3 placeholder for 2-stage checkpoints (no Qidxs3 key in the
        # checkpoint, so it's never written). The C++ MoE entries gate stage 3 on
        # `Qidxs3.numel() > 0 && inv_resid_scale2.numel() > 0` — a (E,1,1) sentinel
        # has numel E>0, which would WRONGLY enable stage 3 and make the kernel read
        # qidxs3[m_row*N_BLOCKS+j] out of bounds of the 1-element-per-expert buffer
        # (illegal memory access). Collapse the sentinel to a numel-0 tensor so the
        # check is False. A real stage-3 buffer has shape (E, m_pad, n_blocks) with
        # m_pad>1, so it is left intact.
        for qn in ('w13_Qidxs3', 'w2_Qidxs3'):
            q = getattr(layer, qn, None)
            if q is not None and q.dim() == 3 and q.shape[1] <= 1:
                setattr(layer, qn, torch.nn.Parameter(
                    torch.empty(0, dtype=torch.int16, device=device), requires_grad=False))

        # Cache log2 values and per-expert scalars for fast apply().
        # CRITICAL: for non-power-of-2 (block-diagonal) dims the log is 0 — the
        # C++ RHT ops treat log==0 as the "decompose m_pad/n_pad into pow2 blocks"
        # sentinel. Passing int(log2(non_pow2)) (a truncated log) makes the op
        # index the buffer as if it were the smaller 2^log size -> out-of-bounds
        # illegal memory access. Mirror the linear path (linear_method.py:784).
        def _glog(p):
            return int(math.log2(p)) if _is_pow2(p) else 0
        layer.glq_log_n_w13 = _glog(layer.glq_n_pad_w13)
        layer.glq_log_m_w13 = _glog(layer.glq_m_pad_w13)
        layer.glq_log_n_w2 = _glog(layer.glq_n_pad_w2)
        layer.glq_log_m_w2 = _glog(layer.glq_m_pad_w2)

        # Block-diagonal metadata for non-pow2 dims. The per-expert fallback
        # `_glq_apply_shard` ONLY applies the (block-diagonal) Hadamard via the
        # fused_linear_block_diag op when this meta is supplied — without it the
        # legacy path runs with log==0 (= no transform) and the weights decode to
        # ~zero. Build it exactly like the non-MoE linear path (linear_method.py:775).
        def _bd_meta(m_pad, n_pad):
            is_bd, blocks_m, blocks_n = _detect_block_diag(m_pad, n_pad)
            if not is_bd:
                return None
            return {
                "blocks_n_tensor": torch.tensor(blocks_n, dtype=torch.int64, device='cpu'),
                "blocks_m_tensor": torch.tensor(blocks_m, dtype=torch.int64, device='cpu'),
                "blocks_n_meta_gpu": _pack_block_meta(blocks_n).to(device, non_blocking=True),
                "blocks_m_meta_gpu": _pack_block_meta(blocks_m).to(device, non_blocking=True),
            }
        layer.glq_bd_meta_w13 = _bd_meta(layer.glq_m_pad_w13, layer.glq_n_pad_w13)
        layer.glq_bd_meta_w2 = _bd_meta(layer.glq_m_pad_w2, layer.glq_n_pad_w2)

        n = layer.glq_num_experts
        layer.glq_w13_wscale = [layer.w13_Wscale[i].item() for i in range(n)]
        layer.glq_w2_wscale = [layer.w2_Wscale[i].item() for i in range(n)]
        layer.glq_w13_inv_rs = [layer.w13_inv_resid_scale[i].item() for i in range(n)]
        layer.glq_w2_inv_rs = [layer.w2_inv_resid_scale[i].item() for i in range(n)]
        layer.glq_w13_inv_rs2 = [layer.w13_inv_resid_scale2[i].item() for i in range(n)]
        layer.glq_w2_inv_rs2 = [layer.w2_inv_resid_scale2[i].item() for i in range(n)]

        # Remove weight_loader from params (prevents vLLM v1 serialization issues)
        for name, param in layer.named_parameters():
            if hasattr(param, 'weight_loader'):
                del param.weight_loader

    @staticmethod
    def _activation_type(activation) -> int:
        """Map activation string/enum to the integer the C++ kernels dispatch on.

        Delegates to `_dispatch.activation_id` so the table lives next to
        `trellis_moe_activation_ok`, the predicate that decides whether an id is safe to
        run fused. An activation GLQ does not implement comes back as
        `ACTIVATION_UNSUPPORTED`, which every guard refuses — see that function for why
        guessing one was a silent-corruption bug rather than a harmless default.
        """
        from ._dispatch import activation_id
        return activation_id(activation)

    @torch.compiler.disable
    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: nn.Module | None = None,
        shared_experts_input: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Fused dequant+matmul for active experts via CUDA kernels.

        ``shared_experts`` (vLLM >= 0.22 FusedMoE) is accepted but ignored: GLQ
        does not fuse the shared expert into the routed-expert kernel, so the
        runner computes it separately (its Linears are served by
        GLQLinearMethod via the layer_bpw whitelist). ``**kwargs`` absorbs any
        further runner-only kwargs added by newer vLLM versions.
        """
        # S0: record this forward's routing when asked. Inert by default — `active_trace`
        # returns None unless GLQ_MOE_TRACE_ROUTING names a path — and it never touches the
        # compute path, so a traced run and an untraced one produce identical tokens.
        from .expert_trace import active_trace as _active_trace
        _tr = _active_trace()
        if _tr is not None:
            _tr.record(self.prefix, topk_ids)

        if getattr(layer, 'glq_is_trellis', False):
            import os as _os
            from glq import inference_kernel as _ik
            activation = getattr(layer, 'activation', None)
            _bd_cap = int(_os.environ.get("GLQ_MOE_BD_MAX_TOKENS", "256"))
            # CPU platform: capturability is moot (vLLM's CPU backend is eager), so the
            # question is only which kernel runs. Returns None for layers outside the fused
            # CPU op's reach, and the per-expert loop below serves those.
            if x.device.type == 'cpu':
                out = self._apply_trellis_cpu(layer, x, topk_weights, topk_ids, activation)
                if out is not None:
                    return out
                return self._apply_trellis(layer, x, topk_weights, topk_ids)
            # Fused grouped-trellis op: device-side expert dispatch with no host sync, so
            # the whole MoE decode step is capturable under FULL cudagraph. That, not kernel
            # throughput, is the reason it exists — the fallback loop's topk_ids.unique()
            # forces --enforce-eager. GLQ_MOE_FORCE_FALLBACK=1 forces the loop (A/B
            # isolation); tokens > cap (prefill) also take the loop, which is eager anyway
            # and lets the per-expert dense path handle large batches.
            #
            # A clamped SwiGLU (GLM-5.3) takes its own op, a distinct name so the hasattr
            # probe is a real capability test against an older .so. Without it the loop
            # serves, clamp applied, but eager.
            limit = getattr(layer, 'glq_swiglu_limit', 0.0)
            if (getattr(layer, 'glq_trellis_fused_ok', False)
                    and _os.environ.get("GLQ_MOE_FORCE_FALLBACK", "0") == "0"
                    and x.shape[0] <= _bd_cap
                    # 0-5: the gated three AND the non-gated three. This used to be `< 3`,
                    # which sent NemotronH (non-gated relu2, id 5) to the loop below and so
                    # made the whole model unservable without --enforce-eager.
                    and _trellis_moe_activation_ok(self._activation_type(activation))
                    and _ik._try_load_cuda_ext()
                    and hasattr(_ik._glq_cuda, 'glq_fused_moe_trellis_3inst_cuda')
                    and hasattr(torch.ops, 'glq')
                    and hasattr(torch.ops.glq, 'fused_moe_trellis_3inst')
                    and (limit <= 0
                         or (hasattr(_ik._glq_cuda, 'glq_fused_moe_trellis_3inst_swiglu_cuda')
                             and hasattr(torch.ops.glq, 'fused_moe_trellis_3inst_swiglu')))):
                dtype = x.dtype
                meta = layer._glq_trellis_moe_meta
                m13, m2 = meta['w13'], meta['w2']
                # Expert arena: fill any missing routing into a slot, then read the arena
                # instead of the offloaded source. `ids` replaces topk_ids and `W` selects
                # the weight tensors; everything else is unchanged, which is what keeps this
                # bit-exact — the fused op's reduce is a fixed-order k loop, so substituting
                # slots changes only WHERE a routing's weights are read from.
                #
                # Gated on token count (static, so each captured graph takes one branch) and
                # on the simultaneity precondition already asserted at build time.
                arena = self._try_build_arena(layer)
                ids, W = topk_ids, layer
                if arena is not None and x.shape[0] <= arena.decision.max_tokens:
                    from .expert_arena import ArenaWeights as _ArenaWeights
                    from .expert_arena import plan_step as _plan_step
                    plan = _plan_step(arena.state, topk_ids)
                    arena.fill(plan)
                    ids = plan.slot_of.view(topk_ids.shape)
                    W = _ArenaWeights(arena.buffers, layer)
                    arena.maybe_report(self._arena_report_every())
                args = (
                    x.half().contiguous(),
                    ids.to(torch.int64),
                    topk_weights.float().contiguous(),
                    W.w13_trellis_packed, W.w13_trellis_packed2,
                    W.w13_SU, layer.w13_SV, W.w13_Wscale,
                    W.w13_inv_resid_scale2,
                    W.w2_trellis_packed, W.w2_trellis_packed2,
                    W.w2_SU, layer.w2_SV, W.w2_Wscale,
                    W.w2_inv_resid_scale2,
                    layer.glq_hidden_size, layer.glq_intermediate_size, layer.glq_w13_out,
                    m13['n_pad'], m13['m_pad'], m2['n_pad'], m2['m_pad'],
                    m13['_bn'], m13['_bm'], m13['_bnm'], m13['_bmm'],
                    m2['_bn'], m2['_bm'], m2['_bnm'], m2['_bmm'],
                    self._activation_type(activation),
                )
                if limit > 0:
                    output = torch.ops.glq.fused_moe_trellis_3inst_swiglu(*args, limit)
                else:
                    output = torch.ops.glq.fused_moe_trellis_3inst(*args)
                if dtype != torch.float16:
                    output = output.to(dtype)
                return output
            # Fallback: per-expert loop (Phase A baseline; eager, correct, compressed).
            return self._apply_trellis(layer, x, topk_weights, topk_ids)

        if getattr(layer, 'glq_is_e8p', False):
            import os as _os
            from glq import inference_kernel as _ik
            num_tokens_e8p = x.shape[0]
            activation = getattr(layer, 'activation', None)
            _bd_cap = int(_os.environ.get("GLQ_MOE_BD_MAX_TOKENS", "256"))
            # Fused grouped-e8p op: device-side expert dispatch (no host sync) so the
            # whole MoE decode step is capturable under FULL cudagraph; per-expert
            # tensor-core e8p decode. v1 = 4bpw (E8P stage-0 + optional E8P stage-1) —
            # `glq_e8p_fused_ok` is False for E81B/5-8bpw recipes, which take the loop.
            # GLQ_MOE_FORCE_FALLBACK=1 forces the loop (A/B isolation). Tokens > cap
            # (prefill) also take the loop, which is faster for many tokens (eager).
            if (getattr(layer, 'glq_e8p_fused_ok', False)
                    and _os.environ.get("GLQ_MOE_FORCE_FALLBACK", "0") == "0"
                    and num_tokens_e8p <= _bd_cap
                    and self._activation_type(activation) < 3
                    and _ik._try_load_cuda_ext()
                    and hasattr(_ik._glq_cuda, 'glq_fused_moe_e8p_cuda')
                    and hasattr(torch.ops, 'glq')
                    and hasattr(torch.ops.glq, 'fused_moe_e8p')
                    and layer.glq_n_pad_w13 <= 16384 and layer.glq_m_pad_w13 <= 16384
                    and layer.glq_n_pad_w2 <= 16384 and layer.glq_m_pad_w2 <= 16384):
                dtype = x.dtype
                blk13 = layer._glq_e8p_blocks_w13
                blk2 = layer._glq_e8p_blocks_w2
                e81b_grid = layer._glq_e8p_grid.new_empty(0) \
                    if getattr(layer, '_glq_e81b_grid', None) is None else layer._glq_e81b_grid
                output = torch.ops.glq.fused_moe_e8p(
                    x.half().contiguous(),
                    topk_ids.to(torch.int64),
                    topk_weights.float().contiguous(),
                    layer.w13_Qidxs_e8p, layer.w13_Qidxs2_e8p,
                    layer.w13_SU, layer.w13_SV, layer.w13_Wscale, layer.w13_inv_resid_scale,
                    layer.w2_Qidxs_e8p, layer.w2_Qidxs2_e8p,
                    layer.w2_SU, layer.w2_SV, layer.w2_Wscale, layer.w2_inv_resid_scale,
                    layer._glq_e8p_grid,
                    layer.glq_hidden_size, layer.glq_intermediate_size, layer.glq_w13_out,
                    layer.glq_n_pad_w13, layer.glq_m_pad_w13,
                    layer.glq_n_pad_w2, layer.glq_m_pad_w2,
                    blk13['_bn'], blk13['_bm'], blk13['_bnm'], blk13['_bmm'],
                    blk2['_bn'], blk2['_bm'], blk2['_bnm'], blk2['_bmm'],
                    self._activation_type(activation),
                    # E8P residual stages 2-3 (even bpw 6/8): numel-0 Qidxs / zero
                    # inv_rs for absent stages (4bpw); the op gates per-Qidxs-numel.
                    layer.w13_Qidxs3_e8p, layer.w13_Qidxs4_e8p,
                    layer.w13_inv_resid_scale2, layer.w13_inv_resid_scale3,
                    layer.w2_Qidxs3_e8p, layer.w2_Qidxs4_e8p,
                    layer.w2_inv_resid_scale2, layer.w2_inv_resid_scale3,
                    # E81B residual stage (odd bpw 5/7): per-stage Qidxs_e81b (numel-0
                    # if absent) + shared 256x8 grid (numel-0 placeholder if pure-E8P).
                    layer.w13_Qidxs2_e81b, layer.w13_Qidxs3_e81b, layer.w13_Qidxs4_e81b,
                    layer.w2_Qidxs2_e81b, layer.w2_Qidxs3_e81b, layer.w2_Qidxs4_e81b,
                    e81b_grid,
                )
                if dtype != torch.float16:
                    output = output.to(dtype)
                return output
            # Fallback: per-expert e8p decode loop (Phase A baseline; eager, correct,
            # compressed). Used for prefill (> cap), E81B/5-8bpw recipes, or forced A/B.
            return self._apply_e8p(layer, x, topk_weights, topk_ids)

        from . import linear_method as _lm
        from glq import inference_kernel as _ik

        cb = _lm._codebook
        cb2 = _lm._codebook2_small
        dtype = x.dtype
        device = x.device

        num_tokens, hidden = x.shape
        out_dim = hidden
        inter_dim = layer.glq_intermediate_size
        w13_out = layer.glq_w13_out
        activation = getattr(layer, 'activation', None)

        # Try fused C++ MoE path (GLQ_MOE_FORCE_FALLBACK=1 forces the per-expert
        # Python loop instead — used to A/B-isolate the fused kernel vs the
        # weight load during bring-up of a new MoE architecture).
        # The fused MoE kernel assumes power-of-2 padded dims (it shifts by
        # log2(pad)). Block-diagonal experts (non-pow2 true dims, e.g. gemma-4:
        # hidden 2816, 2*inter 1408, inter 704) must take the block-diag-capable
        # per-expert fallback (`_glq_apply_shard`, the same path the non-MoE GLQ
        # linears use for o_proj/down_proj). Fused-kernel block-diag is a perf TODO.
        import os as _os
        _pow2_dims = (_is_pow2(layer.glq_n_pad_w13) and _is_pow2(layer.glq_m_pad_w13)
                      and _is_pow2(layer.glq_n_pad_w2) and _is_pow2(layer.glq_m_pad_w2))
        if (_os.environ.get("GLQ_MOE_FORCE_FALLBACK", "0") == "0"
                and _pow2_dims
                and _ik._try_load_cuda_ext()
                and hasattr(_ik._glq_cuda, 'glq_fused_moe_cuda')
                and layer.glq_n_pad_w13 <= 16384
                and layer.glq_m_pad_w13 <= 16384
                and layer.glq_n_pad_w2 <= 16384
                and layer.glq_m_pad_w2 <= 16384):
            _empty_i16 = torch.empty(0, dtype=torch.int16, device=device)
            _empty_f16 = torch.empty(0, dtype=torch.float16, device=device)
            _empty_f32 = torch.empty(0, dtype=torch.float32, device=device)
            cb_half = cb.codebook_half if cb is not None else _empty_f16
            cb2_half = cb2.codebook_half if cb2 is not None else _empty_f16

            output = _ik._glq_cuda.glq_fused_moe_cuda(
                x.half().contiguous(),
                topk_ids.to(torch.int64),   # vLLM >=0.22 gives int32; kernel wants int64
                topk_weights,
                # w13
                layer.w13_Qidxs, layer.w13_SU, layer.w13_SV,
                layer.w13_Wscale, layer.w13_Qidxs2, layer.w13_inv_resid_scale,
                # w2
                layer.w2_Qidxs, layer.w2_SU, layer.w2_SV,
                layer.w2_Wscale, layer.w2_Qidxs2, layer.w2_inv_resid_scale,
                # Codebooks
                cb_half, cb2_half,
                # Dims
                hidden, inter_dim, w13_out,
                layer.glq_n_pad_w13, layer.glq_m_pad_w13,
                layer.glq_n_pad_w2, layer.glq_m_pad_w2,
                layer.glq_log_n_w13, layer.glq_log_m_w13,
                layer.glq_log_n_w2, layer.glq_log_m_w2,
                self._activation_type(activation),
                # stage-3 RVQ (5/6 bpw): real Qidxs3 + per-expert inv_resid_scale2;
                # codebook3 = PRIMARY codebook (cb_half). Kernel skips stage-3 per-expert
                # when inv_resid_scale2==0 (<=4 bpw), so the 2-stage path is unaffected.
                layer.w13_Qidxs3, layer.w13_inv_resid_scale2,
                layer.w2_Qidxs3, layer.w2_inv_resid_scale2, cb_half,
            )
            if dtype != torch.float16:
                output = output.to(dtype)
            return output

        # Block-diagonal fused path (non-pow2 expert dims, e.g. gemma-4: hidden
        # 2816, 2*inter 1408, inter 704). Single host call into the SAME
        # glq_fused_moe_block_diag_cuda kernel the HF E8RHTFusedExperts path uses,
        # routed through the registered torch.ops.glq.fused_moe_block_diag so it is
        # one opaque, host-sync-free op (no topk_ids.unique()/.item()/boolean-mask
        # loop). That sync-freedom is what lets vLLM's FULL cudagraph capture the
        # MoE decode step — the Python fallback below cannot be captured.
        #
        # The kernel iterates (token, expert) pairs at B=1, so it wins decode but
        # loses multi-token prefill (where the Python loop's per-expert batched
        # matmul is faster — see glq.fused_experts._FUSED_KERNEL_MAX_TOKENS). Gate
        # on a token cap (env-tunable) so larger batches take the per-expert
        # batched fallback while small-batch decode takes the fused op.
        # GLQ_MOE_FORCE_FALLBACK=1 disables this path entirely (A/B isolation).
        #
        # Default cap = 256 (>= vLLM's decode cudagraph capture sizes, which top
        # out at max_num_seqs). The Stage-2 kernel is device-dispatched (reads
        # routing on-device, no .cpu()), so under FULL cudagraph the whole decode
        # step — every captured batch size up to the cap — is captured and replays
        # at ~0 launch cost (this is the cudagraph win). Prefill (num_tokens > cap)
        # still takes the per-expert batched Python loop, which is faster for many
        # tokens and runs eager. For pure-eager serving (no cudagraph) at large
        # batch, set GLQ_MOE_BD_MAX_TOKENS=4 to restore the small-batch-only gate.
        _bd_cap = int(_os.environ.get("GLQ_MOE_BD_MAX_TOKENS", "256"))

        # Stage 3 grouped-GEMM path: sorts tokens by expert -> one batched
        # tensor-core GEMM per expert. This is the batched-decode/throughput win
        # (validated 26B-A4B: b32 6.9-8.4x over the per-(token,expert) block-diag
        # matvec; b1 ~1.15x). DEFAULT-ON for batched MoE; b1 stays on the block-diag
        # path below, which is bit-exact to the matvec oracle (grouped uses the TC
        # matmul -> numerically equivalent but not bit-identical to it, only
        # run-to-run deterministic). Gated activations only; non-gated falls through.
        #
        # GLQ_MOE_GROUPED tri-state:
        #   unset / "auto" (default): grouped when num_tokens >= GLQ_MOE_GROUPED_MIN
        #                             (default 2); block-diag keeps b1.
        #   "1"/"on"/"true"         : force grouped whenever the gate holds (incl. b1).
        #   "0"/"off"/"false"       : never grouped (force block-diag; A/B isolation).
        _want_grouped = _grouped_enabled(
            _os.environ.get("GLQ_MOE_GROUPED"),
            int(_os.environ.get("GLQ_MOE_GROUPED_MIN", "2")),
            num_tokens)
        if (_want_grouped
                and _os.environ.get("GLQ_MOE_FORCE_FALLBACK", "0") == "0"
                and not _pow2_dims
                and layer.glq_bd_meta_w13 is not None
                and layer.glq_bd_meta_w2 is not None
                and self._activation_type(activation) < 3
                and num_tokens <= _bd_cap
                and _ik._try_load_cuda_ext()
                and hasattr(_ik._glq_cuda, 'glq_fused_moe_grouped_gemm_cuda')
                and hasattr(torch.ops, 'glq')
                and hasattr(torch.ops.glq, 'fused_moe_grouped_gemm')
                and layer.glq_n_pad_w13 <= 16384
                and layer.glq_m_pad_w13 <= 16384
                and layer.glq_n_pad_w2 <= 16384
                and layer.glq_m_pad_w2 <= 16384):
            bd13 = layer.glq_bd_meta_w13
            bd2 = layer.glq_bd_meta_w2
            _empty_i16 = torch.empty(0, dtype=torch.int16, device=device)
            _empty_f16 = torch.empty(0, dtype=torch.float16, device=device)
            _empty_f32 = torch.empty(0, dtype=torch.float32, device=device)
            cb_half = cb.codebook_half if cb is not None else _empty_f16
            cb2_half = cb2.codebook_half if cb2 is not None else _empty_f16
            output = torch.ops.glq.fused_moe_grouped_gemm(
                x.half().contiguous(),
                topk_ids.to(torch.int64),
                topk_weights.float().contiguous(),
                layer.w13_Qidxs, layer.w13_SU, layer.w13_SV,
                layer.w13_Wscale, layer.w13_Qidxs2, layer.w13_inv_resid_scale,
                layer.w2_Qidxs, layer.w2_SU, layer.w2_SV,
                layer.w2_Wscale, layer.w2_Qidxs2, layer.w2_inv_resid_scale,
                cb_half, cb2_half,
                hidden, inter_dim, w13_out,
                layer.glq_n_pad_w13, layer.glq_m_pad_w13,
                layer.glq_n_pad_w2, layer.glq_m_pad_w2,
                bd13["blocks_n_tensor"], bd13["blocks_m_tensor"],
                bd13["blocks_n_meta_gpu"], bd13["blocks_m_meta_gpu"],
                bd2["blocks_n_tensor"], bd2["blocks_m_tensor"],
                bd2["blocks_n_meta_gpu"], bd2["blocks_m_meta_gpu"],
                self._activation_type(activation),
                layer.w13_Qidxs3, layer.w13_inv_resid_scale2,
                layer.w2_Qidxs3, layer.w2_inv_resid_scale2, cb_half,
            )
            if dtype != torch.float16:
                output = output.to(dtype)
            return output

        if (_os.environ.get("GLQ_MOE_FORCE_FALLBACK", "0") == "0"
                and not _pow2_dims
                and layer.glq_bd_meta_w13 is not None
                and layer.glq_bd_meta_w2 is not None
                and num_tokens <= _bd_cap
                and _ik._try_load_cuda_ext()
                and hasattr(_ik._glq_cuda, 'glq_fused_moe_block_diag_cuda')
                and hasattr(torch.ops, 'glq')
                and hasattr(torch.ops.glq, 'fused_moe_block_diag')
                and layer.glq_n_pad_w13 <= 16384
                and layer.glq_m_pad_w13 <= 16384
                and layer.glq_n_pad_w2 <= 16384
                and layer.glq_m_pad_w2 <= 16384):
            bd13 = layer.glq_bd_meta_w13
            bd2 = layer.glq_bd_meta_w2
            _empty_i16 = torch.empty(0, dtype=torch.int16, device=device)
            _empty_f16 = torch.empty(0, dtype=torch.float16, device=device)
            _empty_f32 = torch.empty(0, dtype=torch.float32, device=device)
            cb_half = cb.codebook_half if cb is not None else _empty_f16
            cb2_half = cb2.codebook_half if cb2 is not None else _empty_f16

            output = torch.ops.glq.fused_moe_block_diag(
                x.half().contiguous(),
                topk_ids.to(torch.int64),
                topk_weights.float().contiguous(),
                # w13
                layer.w13_Qidxs, layer.w13_SU, layer.w13_SV,
                layer.w13_Wscale, layer.w13_Qidxs2, layer.w13_inv_resid_scale,
                # w2
                layer.w2_Qidxs, layer.w2_SU, layer.w2_SV,
                layer.w2_Wscale, layer.w2_Qidxs2, layer.w2_inv_resid_scale,
                # Codebooks
                cb_half, cb2_half,
                # Dims
                hidden, inter_dim, w13_out,
                layer.glq_n_pad_w13, layer.glq_m_pad_w13,
                layer.glq_n_pad_w2, layer.glq_m_pad_w2,
                # Block-diagonal meta (CPU block-size tensors + GPU packed meta),
                # same dict the linear fallback already consumes successfully.
                bd13["blocks_n_tensor"], bd13["blocks_m_tensor"],
                bd13["blocks_n_meta_gpu"], bd13["blocks_m_meta_gpu"],
                bd2["blocks_n_tensor"], bd2["blocks_m_tensor"],
                bd2["blocks_n_meta_gpu"], bd2["blocks_m_meta_gpu"],
                self._activation_type(activation),
                # stage-3 RVQ (5/6 bpw): per-expert Qidxs3 + inv_resid_scale2;
                # zero-scale experts skip stage 3 in-kernel. codebook3 = PRIMARY.
                layer.w13_Qidxs3, layer.w13_inv_resid_scale2,
                layer.w2_Qidxs3, layer.w2_inv_resid_scale2, cb_half,
            )
            if dtype != torch.float16:
                output = output.to(dtype)
            return output

        # Fallback: Python expert loop (block-diag-capable via _glq_apply_shard).
        # Defensive: the shared SV vectors must be on the compute device (the
        # per-expert dequant kernel asserts sv.is_cuda).
        if layer.w13_SV.device != device:
            layer.w13_SV = nn.Parameter(layer.w13_SV.data.to(device), requires_grad=False)
        if layer.w2_SV.device != device:
            layer.w2_SV = nn.Parameter(layer.w2_SV.data.to(device), requires_grad=False)
        output = torch.zeros(num_tokens, out_dim, dtype=dtype, device=device)
        active_experts = topk_ids.unique()

        for expert_idx_t in active_experts:
            expert_idx = expert_idx_t.item()

            mask = (topk_ids == expert_idx)
            token_mask = mask.any(dim=1)
            expert_weights = (topk_weights * mask.float()).sum(dim=1)
            selected_tokens = x[token_mask]
            selected_weights = expert_weights[token_mask]

            inv_rs_w13 = layer.glq_w13_inv_rs[expert_idx]
            has_s2_w13 = inv_rs_w13 != 0.0
            # Stage 3 (5/6 bpw): per-expert inv_resid_scale2 != 0 ⇒ Qidxs3 present.
            # Stages 3-4 reuse the PRIMARY 65536-entry codebook (handled inside
            # _glq_apply_shard); cb2 is stage-2 only.
            inv_rs2_w13 = layer.glq_w13_inv_rs2[expert_idx]
            has_s3_w13 = inv_rs2_w13 != 0.0
            h = _glq_apply_shard(
                selected_tokens, device, cb, cb2,
                Qidxs=layer.w13_Qidxs[expert_idx],
                SU=layer.w13_SU[expert_idx],
                SV=layer.w13_SV,
                wscale=layer.glq_w13_wscale[expert_idx],
                has_stage2=has_s2_w13,
                inv_rs=inv_rs_w13,
                Qidxs2=layer.w13_Qidxs2[expert_idx] if has_s2_w13 else None,
                Qidxs3=layer.w13_Qidxs3[expert_idx] if has_s3_w13 else None,
                inv_rs2=inv_rs2_w13,
                out_features=w13_out, in_features=hidden,
                m_pad=layer.glq_m_pad_w13, n_pad=layer.glq_n_pad_w13,
                log_n=layer.glq_log_n_w13, log_m=layer.glq_log_m_w13,
                block_diag_meta=layer.glq_bd_meta_w13,
            )

            h = _apply_activation(h, activation)

            inv_rs_w2 = layer.glq_w2_inv_rs[expert_idx]
            has_s2_w2 = inv_rs_w2 != 0.0
            inv_rs2_w2 = layer.glq_w2_inv_rs2[expert_idx]
            has_s3_w2 = inv_rs2_w2 != 0.0
            h = _glq_apply_shard(
                h, device, cb, cb2,
                Qidxs=layer.w2_Qidxs[expert_idx],
                SU=layer.w2_SU[expert_idx],
                SV=layer.w2_SV,
                wscale=layer.glq_w2_wscale[expert_idx],
                has_stage2=has_s2_w2,
                inv_rs=inv_rs_w2,
                Qidxs2=layer.w2_Qidxs2[expert_idx] if has_s2_w2 else None,
                Qidxs3=layer.w2_Qidxs3[expert_idx] if has_s3_w2 else None,
                inv_rs2=inv_rs2_w2,
                out_features=out_dim, in_features=inter_dim,
                m_pad=layer.glq_m_pad_w2, n_pad=layer.glq_n_pad_w2,
                log_n=layer.glq_log_n_w2, log_m=layer.glq_log_m_w2,
                block_diag_meta=layer.glq_bd_meta_w2,
            )

            output[token_mask] += h.to(dtype) * selected_weights.unsqueeze(-1)

        return output
