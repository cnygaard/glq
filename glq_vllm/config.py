"""GLQ quantization config for vLLM plugin registration."""

from typing import Any

import torch
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)

from .linear_method import GLQLinearMethod
from .embedding_method import GLQEmbeddingMethod


#: Load-time stacked merges: vLLM's fused layer name -> the per-part checkpoint names
#: the whitelist actually stores. qkv/gate_up are the classic Llama-family pair;
#: in_proj_qkvz is Qwen3.5's GatedDeltaNet input projection (the checkpoint holds the
#: HF-side in_proj_qkv and in_proj_z matrices, quantized separately). in_proj_ba is
#: deliberately ABSENT: the quantizer skips b/a (16 rows — under the trellis out%32
#: floor), so the fused ba layer must resolve to nothing and load bf16.
#: kv_proj is Qwen4Exp's PLE key/value projection. vLLM **0.30.0** started merging it
#: (``packed_modules_mapping: "kv_proj": ["key_proj", "value_proj"]`` plus an
#: ``_EXTRA_WEIGHTS_MAPPER`` entry remapping ``ple.key_proj``/``ple.value_proj`` to shards
#: 0/1 of ``ple.kv_proj``); 0.29.0 built them as two separate linears, so a per-name lookup
#: sufficed and this entry was not needed. Without it the merged name resolves to nothing,
#: GLQ declines the layer, vLLM builds it dense bf16 with only a ``weight`` parameter -- and
#: then feeds it the checkpoint's SU/SV/Wscale/trellis_packed, which fails as
#: ``'MergedColumnParallelLinear' object has no attribute 'data'`` (vLLM's loader defaults a
#: missing parameter to the *module*, so the error names neither the weight nor the layer).
#: No ``_SHARD_GROUPS`` entry: this is a plain 2-part merge like gate_up_proj -- two vLLM
#: partitions, two checkpoint matrices, 1:1 -- unlike in_proj_qkvz's 4-to-2 case.
#: w13 is LFM2-MoE's dense MLP (the first `num_dense_layers`): vLLM merges the checkpoint's
#: `feed_forward.w1`/`w3` into `feed_forward.w13` as shards 0/1, another plain 1:1 merge.
_MERGE_MAP = {".qkv_proj": (".q_proj", ".k_proj", ".v_proj"),
              ".gate_up_proj": (".gate_proj", ".up_proj"),
              ".in_proj_qkvz": (".in_proj_qkv", ".in_proj_z"),
              ".kv_proj": (".key_proj", ".value_proj"),
              ".w13": (".w1", ".w3")}

def _backbone_forms(prefix: str) -> set[str]:
    """Alias spellings for NemotronH's ``backbone.`` root. ``-> {alternative forms}``

    vLLM renames the **weights** on the way in — `nemotron_h.py` carries
    ``hf_to_vllm_mapper = WeightsMapper(orig_to_new_prefix={"backbone": "model",
    "mtp": None})`` — but the quantization_config travels untouched, so ``layer_bpw`` keeps
    the checkpoint spelling (``backbone.*``, matching ``sd_prefix``) while
    ``get_quant_method`` is asked about ``model.*``.

    Without this every lookup missed, so the whitelist branch in `get_quant_method` handed
    each layer to `UnquantizedLinearMethod`, vLLM built dense linears expecting ``.weight``,
    and the GLQ buffers had nowhere to land. It surfaced as
    ``AttributeError: 'MergedColumnParallelLinear' object has no attribute 'data'`` from
    inside vLLM's own loader, naming nothing — measured on a 3 bpw Lightning-30B whose 6,004
    whitelist entries matched zero layers.

    Both directions, as the sibling aliases in `_lookup_bpw` are: a checkpoint written with
    native prefixes is equally legal, and an alias that matches nothing is free. The nested
    form covers the VL wrapper, whose ``sd_prefix`` is ``language_model.backbone.layers``.

    Delegates to `glq.name_aliases.backbone_aliases`, the one origin for this rename — the
    HF nn.Linear walk and the expert packed-shape lookup need the identical mapping, and
    while each kept its own inline copy they drifted: the expert one never gained the
    ``language_model.`` forms added here.
    """
    from glq.name_aliases import backbone_aliases
    return backbone_aliases(prefix)


#: Fused layers whose vLLM partition structure differs from the checkpoint's matrix
#: structure. Qwen3.5's in_proj_qkvz is a MergedColumnParallelLinear with FOUR output
#: partitions [key, key, value, value] whose weights-mapper attaches shard_id=(0, 1, 2)
#: to in_proj_qkv's buffers and shard_id=3 to in_proj_z's — but the checkpoint holds TWO
#: jointly-quantized matrices (qkv spans partitions 0-2 under one row-RHT and cannot be
#: split). Each group of vLLM partitions becomes one GLQ shard; GLQLinearMethod coalesces
#: sizes and normalizes the exotic shard ids through this structure.
_SHARD_GROUPS = {".in_proj_qkvz": ((0, 1, 2), (3,))}


class GLQvLLMConfig(QuantizationConfig):
    """vLLM quantization config for GLQ (E8 lattice codebook + RHT)."""

    def __init__(self, bpw: int = 2, layer_bpw: dict | None = None,
                 codebook: str = "e8_shell", block_diagonal: bool = True,
                 variant: str = "hyb", trellis_layout: str | None = None,
                 ple_codebook: str | None = None, ple_bpw: int | None = None):
        super().__init__()
        self.bpw = bpw
        self.layer_bpw = layer_bpw or {}
        # MoE containers that ARE quantized. `layer_bpw` enumerates stacked experts one
        # entry per expert per projection (`...mlp.experts.0.gate_proj`) and never the
        # container, but vLLM asks `get_quant_method` about the container. Precomputed once
        # because Flash-Next has 75,576 entries and 49 MoE layers would otherwise rescan
        # them all. See `_moe_is_quantized`.
        self._moe_containers = set()
        #: container -> the projection names its experts are stored under (`gate_proj`,
        #: `w1`, ...). vLLM's loader reads experts by the layer's own checkpoint names and
        #: skips any other spelling without an error; see `_check_expert_names`.
        self._moe_leaves = {}
        #: MTP layer indices present in `layer_bpw`. vLLM RENUMBERS the draft block — the
        #: checkpoint stores `mtp.layers.0.*` and vLLM places the head after the decoder's
        #: 0..47, asking about `mtp.layers.48.*` and rewriting the weight names to match.
        #: Without translating, every MTP lookup misses on the index alone.
        self._mtp_layer_indices = set()
        for _k in self.layer_bpw:
            _p = _k.split(".")
            if len(_p) >= 3 and _p[-2].isdigit():
                _c = ".".join(_p[:-2])
                self._moe_containers.add(_c)
                self._moe_leaves.setdefault(_c, set()).add(_p[-1])
            if len(_p) >= 3 and _p[0] == "mtp" and _p[1] == "layers" and _p[2].isdigit():
                self._mtp_layer_indices.add(_p[2])
        self.codebook = codebook
        # Codebook and rate of the per-layer-embedding table, which need not match the
        # weights': a 3 bpw model can carry a 4 bpw table, and a shell run can carry a
        # trellis one. create_weights registers embedding buffers before any checkpoint
        # tensor is visible, so this cannot be recovered from the tensor keys there — get it
        # wrong and the only symptom is a bare shape assertion inside vLLM's embedding
        # loader, with nothing pointing at GLQ. None means shell.
        self.ple_codebook = ple_codebook
        self.ple_bpw = ple_bpw
        # Trellis codebook variant. Both "hyb" (tlut kernels) and "3inst" (lookup-free
        # <R, IS_3INST> kernels) serve; anything else has no CUDA kernel and vLLM has no
        # pure-torch decode fallback, so refuse up front rather than serve garbage.
        self.variant = variant
        self.trellis_layout = trellis_layout
        if codebook == "trellis" and variant not in ("hyb", "3inst"):
            raise ValueError(
                f"GLQ trellis variant {variant!r} has no CUDA kernel and cannot be served on "
                f"vLLM (only 'hyb' and '3inst' can). Re-quantize with GLQ_TRELLIS_VARIANT=hyb "
                f"or 3inst.")
        # 3inst checkpoints from before the lookup-free kernel are stored in the NATURAL
        # layout (no trellis_layout marker) — the kernel would silently scramble them.
        if codebook == "trellis" and variant == "3inst" and trellis_layout != "kernel":
            raise ValueError(
                "This 3inst trellis checkpoint is stored in the pre-kernel NATURAL layout "
                "(config lacks trellis_layout: \"kernel\") and cannot be served. Re-quantize "
                "with glq >= 0.7 (GLQ_TRELLIS_VARIANT=3inst).")
        # RHT layout from the checkpoint: True (default) = block-diagonal padding,
        # False = legacy full pow2 Hadamard. Controls how the e8p weight buffers
        # are sized so the loader can copy in place. Absent in pre-0.6.7
        # checkpoints — default True matches the block-diagonal e8p default.
        self.block_diagonal = block_diagonal

    def get_name(self) -> str:
        return "glq"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        # float32 is for the CPU platform (its default dtype list is bf16-first, which
        # also works — the CPU fused path takes activations to fp32 internally).
        return [torch.float16, torch.bfloat16, torch.float32]

    @classmethod
    def get_min_capability(cls) -> int:
        return 70  # Volta+

    @staticmethod
    def get_config_filenames() -> list[str]:
        return ["quantize_config.json"]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "GLQvLLMConfig":
        return cls(
            bpw=config.get("bpw", 2),
            layer_bpw=config.get("layer_bpw", None),
            codebook=config.get("codebook", "e8_shell"),
            block_diagonal=config.get("block_diagonal", True),
            variant=config.get("variant", "hyb"),
            trellis_layout=config.get("trellis_layout", None),
            # PLE markers. Absent means shell, which is what every checkpoint written before
            # these keys existed implies — so older gemma-4 builds load unchanged.
            ple_codebook=config.get("ple_codebook", None),
            ple_bpw=config.get("ple_bpw", None),
        )

    def _mtp_forms(self, prefix: str) -> set[str]:
        """``prefix`` with the MTP layer index swapped for each index the checkpoint used.

        vLLM places the draft block after the decoder (``mtp.layers.48`` on a 48-layer
        model) while the checkpoint names it ``mtp.layers.0``, and the quantizer records
        `layer_bpw` under the checkpoint's name. Confined to the ``mtp.*`` tree on purpose:
        decoder layers genuinely differ from one another, so renumbering one of those would
        hand a layer another layer's bpw and size its buffers wrongly.

        Empty for a head that was not quantized, so an unquantized MTP head is still
        declined at every index.
        """
        parts = prefix.split(".")
        if len(parts) < 4 or parts[0] != "mtp" or parts[1] != "layers":
            return set()
        if not parts[2].isdigit():
            return set()
        rest = ".".join(parts[3:])
        return {f"mtp.layers.{i}.{rest}" for i in self._mtp_layer_indices}

    def _lookup_bpw(self, prefix: str) -> int | None:
        """Return the bpw for ``prefix`` from ``layer_bpw``, or None.

        vLLM rewrites checkpoint names twice on the way to the layer
        prefix passed here, so we try every form a checkpoint key
        could legally take:

        - Text-only Gemma-4 path collapses ``model.language_model.*`` to
          ``model.*`` (handled by adding the inverse form).
        - Multimodal Gemma-4 path (``Gemma4ForConditionalGeneration``)
          rewrites ``model.language_model.*`` to ``language_model.model.*``;
          translate it back so the checkpoint-form key still matches.
        - Stacked merge: q/k/v_proj into ``qkv_proj`` and
          gate/up_proj into ``gate_up_proj``. The whitelist lists the
          unmerged sublayers; the prefix here is the merged name.
        - A Qwen3.5 VL wrapper (clef-flash's ``ClefFlashForJointSchema``) builds
          its lm_head as ``language_model.lm_head``; the checkpoint key is
          ``lm_head``. Exactly that name: stripping ``language_model.`` in
          general would hand a wrapped decoder layer a plain checkpoint's
          ``model.layers.N`` entry.
        """
        if prefix in self.layer_bpw:
            return self.layer_bpw[prefix]
        forms = {prefix} | self._mtp_forms(prefix)
        if prefix == "language_model.lm_head":
            forms.add("lm_head")
        if prefix.startswith("model.") and ".language_model." not in prefix:
            forms.add("model.language_model." + prefix[len("model."):])
        if prefix.startswith("language_model.model."):
            forms.add("model.language_model."
                      + prefix[len("language_model.model."):])
        forms |= _backbone_forms(prefix)
        merge_map = _MERGE_MAP
        best = None
        for f in forms:
            for merged, parts in merge_map.items():
                if f.endswith(merged):
                    root = f[:-len(merged)]
                    for p in parts:
                        b = self.layer_bpw.get(root + p)
                        if b is not None:
                            best = max(best or 0, int(b))
            if f in self.layer_bpw:
                best = max(best or 0, int(self.layer_bpw[f]))
        return best

    def _moe_forms(self, prefix: str) -> set[str]:
        """Every spelling of an experts container ``prefix`` that `layer_bpw` could use."""
        forms = {prefix} | self._mtp_forms(prefix)
        if prefix.startswith("model.") and ".language_model." not in prefix:
            forms.add("model.language_model." + prefix[len("model."):])
        if prefix.startswith("language_model.model."):
            forms.add("model.language_model."
                      + prefix[len("language_model.model."):])
        if prefix.startswith("model.language_model."):
            forms.add("language_model.model."
                      + prefix[len("model.language_model."):])
            forms.add("model." + prefix[len("model.language_model."):])
        forms |= _backbone_forms(prefix)
        return forms

    def moe_trellis_rates(self, prefix: str) -> tuple[int | None, int | None] | None:
        """``(w13, w2)`` rates of the experts container ``prefix``, or None if not listed.

        A mixed trellis map gives each MoE layer, and within a layer gate/up and down, its own
        rate, while config.json's top-level ``bpw`` is the parameter-weighted mean. The fused
        op reads each projection's rate off its buffer shapes, so the registration must take
        the layer's own rates: sized from the mean, a 5-bpw w13 would get no stage-2 buffer
        and a 3-bpw w2 a 4-bpw one. Experts of one projection at two rates raise, naming the
        layer. Built on first use: shell and e8p checkpoints never ask.
        """
        from .moe_shapes import container_rates, moe_projection_rates
        if getattr(self, "_moe_rates", None) is None:
            self._moe_rates = container_rates(self.layer_bpw)
        merged: dict[str, dict[int, list[str]]] = {}
        for f in self._moe_forms(prefix):
            for leaf, by_rate in self._moe_rates.get(f, {}).items():
                dst = merged.setdefault(leaf, {})
                for r, ids in by_rate.items():
                    dst.setdefault(r, []).extend(ids)
        if not merged:
            return None
        rates = moe_projection_rates(merged, where=f"GLQ MoE {prefix}")
        return None if rates == (None, None) else rates

    def _check_expert_names(self, layer, prefix: str) -> None:
        """Refuse a container whose stored expert names the layer will not load.

        vLLM's experts layer maps checkpoint tensors by its own `ckpt_*_proj_name`s (LFM2-MoE:
        `w1`, `w2`, `w3`; most models: `gate_proj`, `down_proj`, `up_proj`) and skips every
        other name without an error. A GLQ checkpoint that stored its experts under different
        leaves would load nothing into them and serve uninitialised memory, with the
        footprint, the whitelist and the load all looking right. Skipped where the layer
        does not carry the names (vLLM <= 0.23, or a layer built without `__init__`).
        """
        names = [getattr(layer, a, None) for a in (
            "ckpt_gate_proj_name", "ckpt_up_proj_name", "ckpt_down_proj_name")]
        if not any(names):
            return
        wanted = {n for n in names if n}
        stored = set()
        for f in self._moe_forms(prefix):
            stored |= self._moe_leaves.get(f, set())
        extra = stored - wanted
        if extra:
            raise ValueError(
                f"GLQ MoE {prefix}: the checkpoint stores its experts as "
                f"{sorted(stored)}, but vLLM loads this layer's experts by "
                f"{sorted(wanted)} and would skip {sorted(extra)} without an error, serving "
                f"uninitialised experts. The quantizer's profile for this architecture must "
                f"save the experts under the checkpoint's own names (`expert_leaf_names`).")

    def _moe_is_quantized(self, prefix: str) -> bool:
        """Is this MoE container quantized in the checkpoint?

        Cannot reuse `_lookup_bpw`, and that mistake cost a full serve run. `layer_bpw`
        lists a stacked-expert MoE as one entry **per expert per projection** —
        ``...mlp.experts.0.gate_proj`` — and never the container, while vLLM asks about the
        container. So the linear lookup returns None for a perfectly quantized MoE layer,
        the layer gets declined, and vLLM installs its own unquantized method: bf16
        ``w13_weight``/``w2_weight``, **4.69 GiB per layer** on Flash-Next. The card is
        exhausted about twenty layers in, and the traceback points at vLLM's allocator with
        nothing naming the real cause.

        Matched on dotted SEGMENTS via the precomputed container set, so ``...mlp.expert``
        cannot match ``...mlp.experts.0.gate_proj`` the way ``startswith`` would.
        """
        if self._lookup_bpw(prefix) is not None:
            return True                      # a directly-enumerated (non-stacked) MoE
        return any(f in self._moe_containers for f in self._moe_forms(prefix))

    def _is_prefused(self, prefix: str) -> bool:
        """True iff ``prefix`` is a DIRECT layer_bpw entry — i.e. the checkpoint
        stores this fused linear as one jointly-quantized matrix (e.g.
        ``query_key_value``), rather than as separate per-shard weights merged
        at load (``qkv_proj``/``gate_up_proj``, whose q/k/v or gate/up
        sub-layers are the layer_bpw entries, reached via ``_lookup_bpw``'s
        merge_map). Such a matrix has a single row-direction Hadamard over all
        output rows and must be loaded/dequantized whole, not split into shards.
        """
        if not self.layer_bpw:
            return False
        forms = {prefix}
        if prefix.startswith("model.") and ".language_model." not in prefix:
            forms.add("model.language_model." + prefix[len("model."):])
        if prefix.startswith("language_model.model."):
            forms.add("model.language_model." + prefix[len("language_model.model."):])
        # NemotronH: layer_bpw keeps the checkpoint's `backbone.*` while vLLM asks about
        # `model.*`. `_lookup_bpw` got this alias first and this function did not —
        # and the asymmetry is the worst possible one. The layer RESOLVES as quantized (so
        # GLQ claims it, the whitelist check passes, the footprint is right) but is NOT
        # recognised as pre-fused, so Mamba2's in_proj — one jointly-quantized checkpoint
        # matrix that vLLM builds as a 5-partition merged linear [z, x, B, C, dt] — got
        # five shard slots and a one-matrix load with nowhere to land. Every Mamba layer
        # served a ZERO weight. Measured on Lightning-30B at 3 and 4 bpw:
        # SQNR(W_hf, W_vllm) = 0.00 dB for in_proj, 54.90 dB for the 1:1 out_proj.
        forms |= _backbone_forms(prefix)
        return any(f in self.layer_bpw for f in forms)

    def embedding_quant_method(self, prefix: str):
        """The GLQ method for a quantized embedding table at ``prefix``, or None when
        this checkpoint leaves that table unquantized.

        Split out of ``get_quant_method`` because one architecture's table never
        reaches it: vLLM builds Qwen4Exp's n-gram embedding with an explicitly passed
        ``quant_method`` from its own FP8-only helper, so ``glq_vllm._qwen4exp_ple``
        has to ask for the method by prefix alone, with no layer to dispatch on. Both
        callers must agree, hence one implementation rather than two.
        """
        bpw = self._lookup_bpw(prefix)
        if bpw is None:
            return None
        # ple_codebook marks a table coded differently from the run's codebook
        # (absent == shell, so existing checkpoints are unaffected). It has to come
        # from config.json: create_weights runs before any tensor key is visible.
        ple_cb = getattr(self, "ple_codebook", None) or "shell"
        ple_bpw = getattr(self, "ple_bpw", None) or bpw
        return GLQEmbeddingMethod(
            self, bpw=(ple_bpw if ple_cb == "trellis" else bpw),
            codebook=ple_cb, variant=self.variant)

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        if isinstance(layer, LinearBase):
            bpw = self._lookup_bpw(prefix)
            if self.layer_bpw and bpw is None:
                # Layer is bf16 in the checkpoint — return default so
                # vLLM loads `.weight` instead of expecting GLQ buffers.
                return UnquantizedLinearMethod()
            shard_groups = next(
                (g for sfx, g in _SHARD_GROUPS.items() if prefix.endswith(sfx)), None)
            return GLQLinearMethod(
                self, bpw=bpw if bpw is not None else self.bpw,
                pre_fused=self._is_prefused(prefix),
                codebook_type=self.codebook,
                block_diagonal=self.block_diagonal,
                variant=self.variant,
                shard_groups=shard_groups)

        # VocabParallelEmbedding (and subclasses, e.g. ParallelLMHead).
        # Quantized embedding tables (a PLE, or clef-flash's embed_tokens and
        # lm_head) are enumerated in layer_bpw at quant time. Tables absent
        # from the map fall through to UnquantizedEmbeddingMethod.
        if isinstance(layer, VocabParallelEmbedding):
            return (self.embedding_quant_method(prefix)
                    or UnquantizedEmbeddingMethod())

        # FusedMoE layers — lazy import to avoid circular deps. vLLM 0.25 split the
        # 0.23 `FusedMoE` nn.Module into a factory *function* (returns a MoERunner)
        # plus the weight-holding `RoutedExperts` layer that get_quant_method now
        # receives; `isinstance(layer, FusedMoE)` throws TypeError there. Detect
        # RoutedExperts on 0.25+, falling back to the FusedMoE class on <=0.23.
        try:
            try:
                from vllm.model_executor.layers.fused_moe.routed_experts import (
                    RoutedExperts as _MoELayer)  # vLLM 0.25+
            except ImportError:
                from vllm.model_executor.layers.fused_moe.layer import (
                    FusedMoE as _MoELayer)       # vLLM <= 0.23
            if isinstance(layer, _MoELayer):
                # Same guard the LinearBase branch above applies, and for the same reason: a
                # layer absent from `layer_bpw` was NOT quantized, so claiming it makes vLLM
                # look for GLQ buffers the checkpoint does not contain. Until MTP nothing
                # exercised an unquantized MoE layer, so this was missing here.
                #
                # The MTP head is the case: `quantize_model._is_nontext` classifies the whole
                # `mtp.*` segment as non-text and passes those tensors through untouched, so
                # with `--speculative-config '{"method":"mtp",...}'` vLLM builds the draft
                # model's MoE and died on
                #
                #   AttributeError: Layer mtp.layers.48.mlp.experts has no parameter
                #                   'w2_weight' for checkpoint weight '...experts.down_proj'
                #
                # Returning None lets vLLM install its own unquantized MoE method, which
                # creates the w13_weight/w2_weight its MTP loader expects. Guarded on
                # `self.layer_bpw` being non-empty so pre-layer_bpw checkpoints — which
                # enumerate nothing and quantize everything — keep being claimed.
                if self.layer_bpw and not self._moe_is_quantized(prefix):
                    return None
                self._check_expert_names(layer, prefix)
                from vllm.platforms import current_platform
                if getattr(current_platform, "device_type", "") == "cpu":
                    # Trellis MoE serves on CPU through the per-expert fallback
                    # (_apply_trellis -> E8RHTLinear._trellis_linear_apply, which has a
                    # CPU branch); the FUSED op stays CUDA-only and the gate in apply()
                    # already falls through when the extension is absent. e8p/shell have
                    # no CPU expert path at all, so they still refuse here rather than
                    # failing deep inside a forward pass.
                    from ._dispatch import moe_cpu_refusal
                    why = moe_cpu_refusal(self.codebook)
                    if why:
                        raise NotImplementedError(why)
                from .fused_moe_method import GLQFusedMoEMethod
                return GLQFusedMoEMethod(self, moe=layer.moe_config, prefix=prefix)
        except (ImportError, AttributeError):
            pass

        return None
