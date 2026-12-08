"""HuggingFace Transformers integration for GLQ quantization.

Usage:
    import glq.hf_integration  # registers the quantizer

    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained("path/to/glq-model")
"""

import os
from dataclasses import dataclass

import torch
import torch.nn as nn

from transformers.quantizers.auto import register_quantization_config, register_quantizer
from transformers.quantizers.base import HfQuantizer
from transformers.utils.quantization_config import QuantizationConfigMixin

from .quantized_linear import (E8RHTLinear, E8RHTEmbedding,
                               TrellisRHTEmbedding)
from .codebook import E8ShellCodebook


@register_quantization_config("glq")
@dataclass
class GLQConfig(QuantizationConfigMixin):
    """Quantization config for GLQ (Golay-Leech Quantization)."""

    def __init__(
        self,
        codebook: str = "e8_shell",
        codesz: int = 8,
        bpw=2,
        layer_bpw: dict = None,
        kv_cache_bits: int = 16,
        kv_quant_method: str = "int8",
        kv_n_stages: int = 1,
        trust_remote_code: bool = False,
        variant: str = "hyb",
        trellis_layout: str = None,
        ple_codebook: str = None,
        **kwargs,
    ):
        self.quant_method = "glq"
        self.codebook = codebook
        # Codebook of the per-layer-embedding table, when it differs from the run's.
        # vLLM's create_weights registers buffers BEFORE the checkpoint loads, and shell and
        # trellis need different ones, so the choice cannot be read off the tensor keys there.
        # None means shell, so checkpoints predating this keep an unchanged config.json.
        self.ple_codebook = ple_codebook
        # Trellis codebook variant (hyb/3inst); only meaningful when codebook=="trellis".
        self.variant = variant
        # Trellis storage-layout marker ("kernel"); absent on checkpoints from before the
        # 3inst CUDA kernel (which stored 3inst in the natural layout) — the loader guards.
        self.trellis_layout = trellis_layout
        self.codesz = codesz
        self.bpw = bpw
        self.layer_bpw = layer_bpw
        self.kv_cache_bits = kv_cache_bits
        # KV-cache compression method. ``"int8"`` (default) keeps the
        # original KIVI-style INT8 absmax path. ``"e8_strict"`` and
        # ``"e8_relaxed"`` route through ``glq.kv_e8.E8KVQuantizer`` —
        # see ``infra/kv-cache.md`` for the motivation. ``n_stages`` is
        # the codebook depth for the E8 paths: 1 = 2 bpw, 2 = 4 bpw.
        self.kv_quant_method = kv_quant_method
        self.kv_n_stages = kv_n_stages
        self.trust_remote_code = trust_remote_code

    def to_dict(self):
        d = {
            "quant_method": self.quant_method,
            "codebook": self.codebook,
            "codesz": self.codesz,
            "bpw": self.bpw,
        }
        if self.codebook == "trellis":
            d["variant"] = self.variant
            if self.trellis_layout is not None:
                d["trellis_layout"] = self.trellis_layout
        if self.ple_codebook is not None:
            d["ple_codebook"] = self.ple_codebook
        if self.layer_bpw:
            d["layer_bpw"] = self.layer_bpw
        if self.kv_cache_bits != 16:
            d["kv_cache_bits"] = self.kv_cache_bits
        if self.kv_quant_method != "int8":
            d["kv_quant_method"] = self.kv_quant_method
        if self.kv_n_stages != 1:
            d["kv_n_stages"] = self.kv_n_stages
        if self.trust_remote_code:
            d["trust_remote_code"] = True
        return d


MODULES_TO_NOT_CONVERT = ["lm_head"]


def _peek_qidxs_keys(pretrained_path):
    """Open the saved safetensors (single-file or sharded) and return every
    key ending in ``.Qidxs`` plus the shape of one such tensor.

    Returns (key_list, sample_shape) or ([], None) on failure.
    """
    from safetensors import safe_open
    from transformers.utils.hub import cached_file

    keys = []
    sample_shape = None
    # Try sharded layout first (model.safetensors.index.json + N shards),
    # fall back to single model.safetensors.
    try:
        idx_path = cached_file(
            pretrained_path, "model.safetensors.index.json",
            _raise_exceptions_for_missing_entries=False)
    except Exception:
        idx_path = None
    if idx_path is not None:
        try:
            import json
            with open(idx_path) as f:
                idx = json.load(f)
            seen_files = set()
            for k, fname in idx.get("weight_map", {}).items():
                if k.endswith(".Qidxs") or k.endswith(".Qidxs_e8p") or k.endswith(".trellis_packed"):
                    keys.append(k)
                    if sample_shape is None and fname not in seen_files:
                        seen_files.add(fname)
                        try:
                            shard_path = cached_file(
                                pretrained_path, fname,
                                _raise_exceptions_for_missing_entries=False)
                            if shard_path is not None:
                                with safe_open(shard_path, framework="pt") as st:
                                    if k in st.keys():
                                        sample_shape = st.get_tensor(k).shape
                        except Exception:
                            pass
            return keys, sample_shape
        except Exception:
            pass

    try:
        st_path = cached_file(
            pretrained_path, "model.safetensors",
            _raise_exceptions_for_missing_entries=False)
        if st_path is None:
            return [], None
        with safe_open(st_path, framework="pt") as st:
            for k in st.keys():
                if k.endswith(".Qidxs") or k.endswith(".Qidxs_e8p") or k.endswith(".trellis_packed"):
                    keys.append(k)
                    if sample_shape is None:
                        sample_shape = st.get_tensor(k).shape
    except Exception:
        pass
    return keys, sample_shape


#: Buffer suffixes that carry GLQ payload. Used to decide which tensors describe a
#: quantized module's footprint.
_GLQ_BUFFER_SUFFIXES = (
    "trellis_packed", "trellis_packed2", "Qidxs", "Qidxs2", "Qidxs3", "Qidxs_e8p",
    "SU", "SV", "Wscale", "inv_resid_scale", "inv_resid_scale2", "rht_blocks", "tlut",
)


def _collect_quantized_shapes(pretrained_path):
    """``{module_name: {buffer_name: shape}}`` for every GLQ buffer in the checkpoint.

    Read so the replaced modules can be registered at their TRUE size. transformers infers
    the device map from the model as it stands after ``preprocess_model``
    (``modeling_utils.py``), so a skeleton with 0-size buffers makes a 77 GiB checkpoint
    look empty and ``device_map="auto"`` puts everything on the GPU.

    Shapes come from the safetensors **headers** — ``get_slice(...).get_shape()`` reads no
    tensor data — rather than being re-derived from bpw. That avoids duplicating
    ``pack_layer``'s ``[(m//16)*(n//16), ceil(256*K/16)]`` (glq/trellis.py) and stays correct
    for whatever layout or rate a checkpoint actually carries.

    Returns ``None`` when the checkpoint cannot be peeked, so callers keep their previous
    behaviour.
    """
    if not pretrained_path:
        return None
    from safetensors import safe_open
    from transformers.utils.hub import cached_file

    def _shapes_from(path):
        out = {}
        with safe_open(path, framework="pt") as st:
            for k in st.keys():
                for sfx in _GLQ_BUFFER_SUFFIXES:
                    if k.endswith("." + sfx):
                        out.setdefault(k[: -len(sfx) - 1], {})[sfx] = list(
                            st.get_slice(k).get_shape())
                        break
        return out

    shapes = {}
    try:
        idx_path = cached_file(pretrained_path, "model.safetensors.index.json",
                               _raise_exceptions_for_missing_entries=False)
    except Exception:
        idx_path = None
    try:
        if idx_path is not None:
            import json
            with open(idx_path) as f:
                weight_map = json.load(f).get("weight_map", {})
            for fname in sorted(set(weight_map.values())):
                shard = cached_file(pretrained_path, fname,
                                    _raise_exceptions_for_missing_entries=False)
                if shard is not None:
                    for mod, bufs in _shapes_from(shard).items():
                        shapes.setdefault(mod, {}).update(bufs)
        else:
            single = cached_file(pretrained_path, "model.safetensors",
                                 _raise_exceptions_for_missing_entries=False)
            if single is None:
                return None
            shapes = _shapes_from(single)
    except Exception:
        return None
    return shapes or None


def _detect_block_diagonal(pretrained_path):
    """Peek at checkpoint to detect block-diagonal quantization."""
    _, sample_shape = _peek_qidxs_keys(pretrained_path)
    if sample_shape is None or sample_shape[0] <= 0:
        return False
    m = sample_shape[0]
    is_pow2 = (m & (m - 1)) == 0
    return not is_pow2


def _collect_quantized_layer_names(pretrained_path):
    """Return the set of nn.Linear module names that were GLQ-quantized.

    Reads the saved safetensors and strips ``.Qidxs`` from every key whose
    name ends that way. The resulting names match the dotted-path format
    used by ``model.named_modules()`` so the load-side replacer can scope
    its work to exactly the layers that have GLQ payload.

    Returns ``None`` if the safetensors can't be opened — caller should
    fall back to "replace everything" for backward compatibility with
    older callers that didn't rely on this scoping.
    """
    keys, _ = _peek_qidxs_keys(pretrained_path)
    if not keys:
        return None
    out = set()
    for k in keys:
        if k.endswith(".Qidxs_e8p"):
            suffix = ".Qidxs_e8p"
        elif k.endswith(".trellis_packed"):
            suffix = ".trellis_packed"
        else:
            suffix = ".Qidxs"
        out.add(k[:-len(suffix)])
    return out


def _collect_trellis_embedding_names(pretrained_path):
    """Names whose GLQ payload is trellis-coded (``.trellis_packed``) rather than shell.

    Which module replaces an nn.Embedding has to follow what the checkpoint actually stores,
    not the run's ``--codebook``: a PLE table can be trellis-coded in a shell run and vice
    versa, and the two layouts are not interchangeable — the shell module would look for a
    Qidxs that is absent, and would size a full-Hadamard buffer for an unpadded row.
    """
    keys, _ = _peek_qidxs_keys(pretrained_path)
    if not keys:
        return set()
    return {k[:-len(".trellis_packed")] for k in keys if k.endswith(".trellis_packed")}


def replace_with_glq_embedding(model, quantized_layers=None, trellis_layers=None,
                               shapes=None):
    """Replace nn.Embedding modules with a GLQ embedding when the checkpoint has payload.

    ``trellis_layers`` names the subset whose payload is trellis-coded; those become
    :class:`TrellisRHTEmbedding` and the rest :class:`E8RHTEmbedding`. Omitting it keeps
    every embedding on shell, which is what existing gemma-4 checkpoints expect.

    Used by Gemma-4 E2B/E4B where ``embed_tokens_per_layer`` (a [vocab × ~9k]
    table) gets right-side-only RHT-quantized to cut its 4 GB bf16 footprint
    to ~1 GB on disk and in GPU. ``quantized_layers`` is the set returned by
    ``_collect_quantized_layer_names`` and is matched verbatim against
    ``model.named_modules()`` paths.
    """
    if quantized_layers is None:
        return False
    has_replaced = False
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Embedding):
            continue
        if name not in quantized_layers:
            continue
        # Gemma4TextScaledWordEmbedding (and friends) multiply by an
        # ``embed_scale`` factor inside forward. Carry that scale through to
        # E8RHTEmbedding so the replacement produces the same magnitude.
        # Some implementations register embed_scale as a buffer (which lives
        # on meta during preprocess); recover the original constant from the
        # embedding_dim instead in that case (matches how Gemma-4 sets it).
        raw_scale = getattr(module, "embed_scale", 1.0)
        if isinstance(raw_scale, torch.Tensor):
            try:
                embed_scale = float(raw_scale.detach().cpu().item())
            except Exception:
                # Meta tensor or otherwise unreadable. Gemma4 PLE scale is
                # sqrt(hidden_size_per_layer_input) which equals
                # sqrt(embedding_dim / num_hidden_layers).
                tc = getattr(getattr(model, "config", None), "text_config", None)
                if tc is not None and getattr(tc, "hidden_size_per_layer_input", 0) > 0:
                    embed_scale = float(tc.hidden_size_per_layer_input) ** 0.5
                else:
                    embed_scale = 1.0
        else:
            embed_scale = float(raw_scale)
        is_trellis = bool(trellis_layers) and name in trellis_layers
        cls = TrellisRHTEmbedding if is_trellis else E8RHTEmbedding
        kw = {}
        if is_trellis:
            # Recover the table's RATE from the packed width rather than taking the
            # constructor default of 3: cols == ceil(embedding_dim*bpw/16). A 4 bpw table
            # built at 3 under-reports by 25%, which is how a 23.84 GiB PLE fit inside a
            # 20 GiB budget and then overran the card at load.
            cols = ((shapes or {}).get(name, {}) or {}).get("trellis_packed", [None, None])[-1]
            if cols:
                kw["bpw"] = max(1, round(cols * 16 / module.embedding_dim))
        with torch.device("meta"):
            new_module = cls(
                num_embeddings=module.num_embeddings,
                embedding_dim=module.embedding_dim,
                embed_scale=embed_scale,
                **kw,
            )
        new_module.requires_grad_(False)
        model.set_submodule(name, new_module)
        has_replaced = True
    return has_replaced


def replace_with_glq_linear(model, block_diagonal=False, quantized_layers=None,
                            codebook_type="e8_shell", shapes=None):
    """Replace nn.Linear modules with E8RHTLinear on meta device.

    When ``quantized_layers`` is provided, only ``nn.Linear`` modules whose
    fully-qualified name appears in the set are replaced. Modules outside
    the set (e.g. a multimodal model's vision encoder when only the
    language decoder was quantized) are left as plain ``nn.Linear`` so
    their bf16 weights load normally and the auxiliary capability
    (vision/audio/etc.) stays intact. ``None`` (the default) preserves the
    original behaviour of replacing every ``nn.Linear`` not in the
    ``MODULES_TO_NOT_CONVERT`` exclusion list — used as the fallback when
    the checkpoint can't be peeked.
    """
    from .name_aliases import with_aliases

    has_replaced = False
    for name, module in list(model.named_modules()):
        skip = any(excl in name for excl in MODULES_TO_NOT_CONVERT)
        if skip or not isinstance(module, nn.Linear):
            continue
        # `quantized_layers` and `shapes` are both keyed on the CHECKPOINT key, which for
        # NemotronH is `backbone.*`, while `named_modules()` yields `model.*` — transformers
        # renames the prefix on load. Matching the module spelling alone skipped every Mamba
        # mixer projection: they stayed plain nn.Linear, their GLQ payload never loaded, and
        # because the MoE experts (matched by TYPE, not name) dominate the footprint the miss
        # stayed inside any size tolerance. See `glq.name_aliases`.
        candidates = with_aliases(name)
        if quantized_layers is not None and not any(c in quantized_layers
                                                    for c in candidates):
            continue

        # True packed shape off the checkpoint header, so the meta skeleton weighs what
        # the model will actually weigh and device_map="auto" can place it.
        packed = next((s for c in candidates
                       if (s := ((shapes or {}).get(c, {}) or {}).get("trellis_packed"))),
                      None)
        with torch.device("meta"):
            new_module = E8RHTLinear(
                module.in_features,
                module.out_features,
                bias=module.bias is not None,
                block_diagonal=block_diagonal,
                codebook_type=codebook_type,
                packed_shape=packed,
            )
        new_module.requires_grad_(False)
        model.set_submodule(name, new_module)
        has_replaced = True

    return has_replaced


def _patch_nemotron_h_decode_cache(model):
    """Make `use_cache=True` actually thread the cache for NemotronH models.

    NVIDIA's `modeling_nemotron_h.py` (shipped via trust_remote_code) has five
    latent bugs that together force generate() to silently fall back to
    no-cache decode (re-prefill every step, O(N²) total work):

    1. `prepare_inputs_for_generation` returns the cache under key
       `past_key_values`, but `NemotronHForCausalLM.forward` accepts it as
       `cache_params=` — the value lands in `**kwargs` and is ignored.
    2. `NemotronHCausalLMOutput` exposes the cache as `cache_params`, but
       generate's `_extract_past_from_model_output` only looks for
       `past_key_values` — between-step threading breaks.
    3. `cuda_kernels_forward` and `torch_forward` reference
       `cache_params.conv_kernel_size`, which is not a field on
       `HybridMambaAttentionDynamicCache`.
    4. `cache.update_conv_state` and `cache.update_ssm_state` read
       `self.conv_states.device` / `self.ssm_states.device`, but those are
       Python lists of tensors, not tensors.
    5. `torch_forward` reads `cache_params.ssm_states.device` (same
       list-not-tensor issue) when allocating an intermediate buffer.

    All five are pure modeling-side bugs (independent of GLQ). Fixing them
    speeds up the bf16 baseline by ~2x and the GLQ build by ~2.2x on
    Nemotron-Cascade-2-30B-A3B at long-prompt decode (RTX PRO 6000 Blackwell,
    transformers 4.56). The patch is idempotent and silently no-ops on
    non-NemotronH models or on a future NVIDIA release that fixes any of
    these inline.
    """
    import sys
    import types
    import logging

    log = logging.getLogger(__name__)

    # Find the remote modeling module that provided this model's classes.
    cls_mod = type(model).__module__
    if "modeling_nemotron_h" not in cls_mod:
        return  # not a NemotronH variant — nothing to do
    nh = sys.modules.get(cls_mod)
    if nh is None or not hasattr(nh, "HybridMambaAttentionDynamicCache"):
        return

    HybridCache = nh.HybridMambaAttentionDynamicCache

    # ---- Bugs 3 + 4: cache class needs conv_kernel_size + per-layer device ----
    if not getattr(HybridCache, "_glq_patched", False):

        class _DeviceProxy(list):
            """List of cache tensors that also exposes a `.device` property."""
            @property
            def device(self):
                for t in self:
                    if isinstance(t, torch.Tensor):
                        return t.device
                return torch.device("cpu")

            def zero_(self):
                for t in self:
                    if isinstance(t, torch.Tensor) and t.numel() > 0:
                        t.zero_()
                return self

        _orig_init = HybridCache.__init__

        def _patched_init(self, config, batch_size, dtype=torch.float16, device=None):
            _orig_init(self, config, batch_size, dtype=dtype, device=device)
            self.conv_kernel_size = config.conv_kernel  # bug 3
            self.conv_states = _DeviceProxy(self.conv_states)  # bug 4 + 5
            self.ssm_states = _DeviceProxy(self.ssm_states)

        def _patched_update_conv_state(self, layer_idx, new_conv_state, cache_init=False):
            target_dev = self.conv_states[layer_idx].device
            if cache_init:
                self.conv_states[layer_idx] = new_conv_state.to(target_dev)
            else:
                self.conv_states[layer_idx] = self.conv_states[layer_idx].roll(shifts=-1, dims=-1)
                self.conv_states[layer_idx][:, :, -1] = new_conv_state[:, 0, :].to(target_dev)
            return self.conv_states[layer_idx]

        def _patched_update_ssm_state(self, layer_idx, new_ssm_state):
            self.ssm_states[layer_idx] = new_ssm_state.to(self.ssm_states[layer_idx].device)
            return self.ssm_states[layer_idx]

        HybridCache.__init__ = _patched_init
        HybridCache.update_conv_state = _patched_update_conv_state
        HybridCache.update_ssm_state = _patched_update_ssm_state
        HybridCache._glq_patched = True

    # ---- Bug 1: rename returned dict key past_key_values -> cache_params ----
    if not getattr(model, "_glq_prep_patched", False):
        _orig_prep = model.prepare_inputs_for_generation

        def _patched_prep(self, *args, **kwargs):
            out = _orig_prep(*args, **kwargs)
            if "past_key_values" in out and "cache_params" not in out:
                out["cache_params"] = out.pop("past_key_values")
            return out

        model.prepare_inputs_for_generation = types.MethodType(_patched_prep, model)
        model._glq_prep_patched = True

    # ---- Bug 2: alias cache_params -> past_key_values on forward output ----
    model_cls = type(model)
    if not getattr(model_cls, "_glq_fwd_patched", False):
        _orig_fwd = model_cls.forward

        def _patched_fwd(self, *args, **kwargs):
            out = _orig_fwd(self, *args, **kwargs)
            if hasattr(out, "cache_params") and getattr(out, "past_key_values", None) is None:
                try:
                    object.__setattr__(out, "past_key_values", out.cache_params)
                    if isinstance(out, dict):
                        out["past_key_values"] = out.cache_params
                except Exception:  # noqa: BLE001
                    pass
            return out

        model_cls.forward = _patched_fwd
        model_cls._glq_fwd_patched = True

    log.info(
        "glq: patched NemotronH decode-cache (5 bugs in NVIDIA modeling file). "
        "use_cache=True now threads cache across generate() steps."
    )


def _resolve_shell_codebook(pretrained_path):
    """Build the default E8 shell codebook (65536-entry) for shell-decoded
    weights: try the model dir's ``e8_codebook.pt``, then the bundled copy,
    then enumerate fresh. The enumeration is deterministic and matches the
    bundle, so any of the three paths yields the same table."""
    if pretrained_path:
        try:
            from transformers.utils.hub import cached_file
            cb_path = cached_file(
                pretrained_path, "e8_codebook.pt",
                _raise_exceptions_for_missing_entries=False)
            if cb_path is not None and os.path.exists(cb_path):
                return E8ShellCodebook.load(cb_path, device='cpu')
        except Exception:
            pass
    bundled = os.path.join(os.path.dirname(__file__), "e8_codebook.pt")
    if os.path.exists(bundled):
        return E8ShellCodebook.load(bundled, device='cpu')
    return E8ShellCodebook(device='cpu', verbose=False)


def _embedding_codebooks(cb_type, linear_cb, linear_cb2, shell_cb):
    """Codebooks for E8RHTEmbedding. Embeddings always decode via the shell E8
    lookup (no e8p tensor-core / trellis path), and an e8p or trellis model's
    PLE is shell-quantized (see quantize_model), so under those use the shell
    codebook here — with a full-shell stage-2, since the PLE is quantized at
    4 bpw (two full-shell stages). Shell/relaxed models reuse their linears'."""
    if cb_type in ("e8p", "trellis"):
        return shell_cb, shell_cb
    return linear_cb, linear_cb2


@register_quantizer("glq")
class GLQQuantizer(HfQuantizer):
    """HuggingFace quantizer for GLQ (E8 shell codebook + RHT)."""

    requires_calibration = False

    def __init__(self, quantization_config: GLQConfig, **kwargs):
        super().__init__(quantization_config, **kwargs)

    def validate_environment(self, *args, **kwargs):
        pass  # glq is bundled — no external deps beyond torch

    def param_needs_quantization(self, model, param_name: str, **kwargs) -> bool:
        """True for the buffers of a GLQ module on a pre-quantized load.

        Several of them are registered at a placeholder size and take the real one from the
        checkpoint: the gated-expert gate/up landing pads (size 0, see
        ``_GatedExpertPair``), ``trellis_packed2`` and ``tlut``. transformers 5.22 skipped
        the shape check whenever a quantizer was active. transformers main records a
        mismatch unless this method answers True (``set_param_for_module``), and
        ``from_pretrained`` then raises. bnb 4-bit and mxfp4 answer True for their packed
        tensors for the same reason. With ``pre_quantized`` set, transformers attaches no
        quantize op, so this changes only the shape check. ``bias`` and every non-GLQ
        tensor keep it.
        """
        if not self.pre_quantized:
            return False
        module_path, _, tensor_name = param_name.rpartition(".")
        try:
            module = model.get_submodule(module_path) if module_path else model
        except AttributeError:
            return False
        return (isinstance(module, (E8RHTLinear, E8RHTEmbedding, TrellisRHTEmbedding))
                and tensor_name != "bias")

    def _process_model_before_weight_loading(self, model, **kwargs):
        cfg = getattr(model, "config", None)
        pretrained_path = getattr(cfg, "_name_or_path", None) if cfg is not None else None
        block_diag = _detect_block_diagonal(pretrained_path) if pretrained_path else False
        # E8P checkpoints are stored pow2-padded (not block-diagonal); its linear
        # needs codebook_type="e8p" so the int64 tensor-core buffers are registered.
        cb_type = getattr(self.quantization_config, "codebook", "e8_shell")
        if cb_type == "e8p":
            block_diag = False
        # Scope the nn.Linear -> E8RHTLinear replacement to exactly the
        # layers that have GLQ payload in the saved safetensors. Multimodal
        # models (e.g. Gemma-4) only quantize the language decoder; vision
        # / audio towers stay as plain nn.Linear with their bf16 weights.
        # Falls back to "replace everything" if the safetensors can't be
        # peeked (older callers / non-pretrained loads).
        quantized_layers = (
            _collect_quantized_layer_names(pretrained_path) if pretrained_path else None
        )
        # Header-only peek of every GLQ buffer's true shape, so the modules below are
        # registered at the size they will actually occupy. Device-map inference runs
        # after this replacement, and budgets against whatever it finds.
        glq_shapes = _collect_quantized_shapes(pretrained_path) if pretrained_path else None
        # NemotronH on the native HF integration packs experts into stacked
        # tensors (see transformers/models/nemotron_h/modeling_nemotron_h.py
        # NemotronHExperts). Swap them for E8RHTFusedExperts before walking
        # nn.Linear so each per-expert E8RHTLinear gets installed and the
        # saved per-expert state-dict keys load straight in.
        from .fused_experts import (
            _replace_nemotron_h_experts,
            _replace_stacked_gated_experts,
        )
        from .state_dict_stacker import install_nemotron_h_state_dict_renames
        # codebook_type and shapes are the same two the gated call below passes, and for the
        # same reasons: without the codebook these experts always built e8_shell buffers, so
        # a trellis checkpoint — which is what the default codebook produces — failed on
        # shapes inside HF's loader; without the shapes every buffer registers at size 0 and
        # device-map inference sees an empty model.
        n_fused = _replace_nemotron_h_experts(
            model, block_diagonal=block_diag, codebook_type=cb_type, shapes=glq_shapes)
        if n_fused:
            install_nemotron_h_state_dict_renames(model)
        # Gated stacked experts (Qwen4Exp, Gemma-4): the same problem NemotronH has, but
        # gate/up fused into one 3-D Parameter. Without this the nn.Linear walk misses
        # them entirely — 67% of Qwen3.8-Flash-Next — and they load dense in bf16. No
        # state-dict rename is needed: these checkpoints already use native key names.
        n_gated = _replace_stacked_gated_experts(
            model, block_diagonal=block_diag, codebook_type=cb_type, shapes=glq_shapes)
        replaced = replace_with_glq_linear(
            model, block_diagonal=block_diag, quantized_layers=quantized_layers,
            codebook_type=cb_type, shapes=glq_shapes)
        # Gemma-4 PLE embedding (and any other quantized nn.Embedding) gets
        # swapped to E8RHTEmbedding when the saved checkpoint has its GLQ
        # payload. No-op for older single-modal checkpoints.
        replace_with_glq_embedding(
            model, quantized_layers=quantized_layers,
            trellis_layers=(_collect_trellis_embedding_names(pretrained_path)
                            if pretrained_path else None),
            shapes=glq_shapes)
        if not replaced and not n_fused and not n_gated:
            import logging
            logging.getLogger(__name__).warning(
                "GLQ: no nn.Linear, NemotronHExperts or stacked gated expert modules "
                "found to replace — the model will load DENSE in its original dtype")
        # DO NOT add Qidxs2 etc. to _keys_to_ignore_on_load_missing — HF's
        # _move_missing_keys_from_meta_to_cpu uses the missing_keys list to
        # reinitialize meta-device buffers, and "ignored" keys still get
        # overwritten with zeros. Instead, let _load_from_state_dict inject
        # zero defaults for truly missing keys.
        return model

    def _process_model_after_weight_loading(self, model, **kwargs):
        # Build the shared codebook and attach to all E8RHTLinear modules.
        # Search order:
        #   1) model directory (per-artifact codebook — required for non-
        #      default sizes like the 4 K shared-memory variant)
        #   2) bundled glq/e8_codebook.pt (default 65 536-entry)
        #   3) enumerate fresh (last-resort fallback)
        codebook = None
        cfg = getattr(model, "config", None)
        # Codebook variant selected at quantization time (round-trips via GLQConfig).
        # Algebraic variants are constructed deterministically (no bundled .pt).
        cb_type = getattr(self.quantization_config, "codebook", "e8_shell")
        if cb_type == "e8_relaxed":
            from .codebook_relaxed import E8RelaxedCodebook
            codebook = E8RelaxedCodebook(device='cpu', verbose=False)
        elif cb_type == "e8p":
            from .codebook_e8p import E8PCodebook
            codebook = E8PCodebook(device='cpu', verbose=False)
        elif cb_type == "trellis":
            # One shared TrellisCodebook rebuilt from the checkpoint: K from a packed
            # layer's shape (authoritative), tlut from its stored buffer, variant from cfg.
            from .trellis import TrellisCodebook
            variant = getattr(self.quantization_config, "variant", "hyb")
            # Layout guard: 3inst decodes with has_kernel=True (the <R, IS_3INST> CUDA
            # kernel's MMA-fragment layout). Checkpoints from before that kernel stored
            # 3inst in the NATURAL layout (no `trellis_layout` marker) — decoding them
            # in the kernel layout would silently scramble every weight, so refuse.
            layout = getattr(self.quantization_config, "trellis_layout", None)
            if variant == "3inst" and layout != "kernel":
                raise ValueError(
                    "This 3inst trellis checkpoint is stored in the pre-kernel NATURAL "
                    "layout (config.json lacks trellis_layout: \"kernel\") and cannot be "
                    "decoded by this glq version. Re-quantize with glq >= 0.7 "
                    "(--codebook trellis, variant 3inst).")
            tlut, K, K2 = None, 2, None
            trellis_codebook2 = None
            for _m in model.modules():
                if (isinstance(_m, E8RHTLinear) and getattr(_m, "_is_trellis", False)
                        and _m.trellis_packed.numel() > 0
                        and _m.trellis_packed.device.type != 'meta'):
                    K = max(_m.trellis_packed.shape[1] // 16, 1)
                    # Stacked RVQ (5-8 bpw): the residual stage's rate is self-describing
                    # from its OWN packed width, and the buffer's presence is the stage
                    # count — which is why no config.json key is needed for either.
                    _p2 = getattr(_m, "trellis_packed2", None)
                    if _p2 is not None and _p2.numel() > 0 and _p2.device.type != 'meta':
                        K2 = max(_p2.shape[1] // 16, 1)
                    if _m.tlut.numel() > 0:
                        tlut = _m.tlut.detach().to(torch.float32)
                    break
            codebook = TrellisCodebook(variant=variant, K=K, tlut=tlut, device='cpu')
            if K2 is not None:
                trellis_codebook2 = TrellisCodebook(variant=variant, K=K2, tlut=tlut,
                                                    device='cpu')
        pretrained_path = getattr(cfg, "_name_or_path", None) if cfg is not None else None
        if codebook is None:
            codebook = _resolve_shell_codebook(pretrained_path)

        # Secondary codebook for 3/4bpw
        # For mixed-precision models, use the max bpw to build the largest
        # codebook2 needed. Each E8RHTLinear auto-detects its actual bpw
        # from inv_resid_scale (zero = 2bpw, non-zero = 3/4bpw).
        layer_bpw = getattr(self.quantization_config, 'layer_bpw', None)
        global_bpw = getattr(self.quantization_config, 'bpw', 2)
        if layer_bpw:
            max_bpw = max(layer_bpw.values())
        else:
            max_bpw = int(global_bpw) if isinstance(global_bpw, (int, float)) else 2

        codebook2 = None
        if cb_type == "trellis":
            # 2-4 bpw is single-stage (bpw IS the trellis rate K), so codebook2 stays None.
            # 5-8 bpw stacks a K=(bpw-4) residual, built above from trellis_packed2's own
            # width. Either way this must be branched out of the shell arms below, which
            # reach for shell-only RVQ machinery (`make_small`, which TrellisCodebook has
            # no business owning) the moment K >= 3.
            codebook2 = trellis_codebook2
        elif cb_type == "e8p":
            # E8P RVQ: the E8P residual stages decode against the stage-0 grid
            # (`codebook`); `codebook2` only supplies the E81B grid for the E81B
            # residual stage — the final stage of any ODD bpw (3/5/7). Even bpw
            # (4/6/8) has no E81B stage, so codebook2 reuses the E8P codebook
            # (its e81b grid is never read).
            bpws = list(layer_bpw.values()) if layer_bpw else [max_bpw]
            if any(int(b) % 2 == 1 for b in bpws):
                from .codebook_e8p import E81BCodebook
                codebook2 = E81BCodebook(device='cpu', verbose=False)
            elif max_bpw >= 4:
                codebook2 = codebook
        elif max_bpw >= 4:
            codebook2 = codebook
        elif max_bpw >= 3:
            codebook2 = codebook.make_small(256)

        # Detect the compute dtype the rest of the model is using so the
        # E8RHTEmbedding output matches (Gemma-4 lm_head is bf16; F.linear
        # rejects mismatched dtypes). Some test mocks have no `config`.
        # `dtype` first: transformers 5 keeps `torch_dtype` only as a deprecated alias of it,
        # and every read logs "`torch_dtype` is deprecated! Use `dtype` instead!" (once per
        # HF load of any GLQ model). The alias is read only on a config with no `dtype`.
        cfg = getattr(model, "config", None)
        if cfg is None:
            compute_dtype = torch.bfloat16
        else:
            declared = (cfg.dtype if hasattr(cfg, "dtype")
                        else getattr(cfg, "torch_dtype", None))
            compute_dtype = declared or torch.bfloat16
        if isinstance(compute_dtype, str):
            compute_dtype = getattr(torch, compute_dtype, torch.bfloat16)

        # E8RHTEmbedding always decodes via the shell E8 lookup. Under e8p, and under
        # trellis for any architecture whose PLE descriptor asks for shell, the table is
        # shell-quantized (see quantize_model), so give those embeddings a shell codebook
        # (full-shell stage-2 for the 4bpw PLE) while the linears keep their own.
        # Shell/relaxed models reuse one codebook. A trellis-coded table is handled below.
        emb_shell_cb = (_resolve_shell_codebook(pretrained_path)
                        if cb_type in ("e8p", "trellis") else None)
        emb_cb, emb_cb2 = _embedding_codebooks(cb_type, codebook, codebook2, emb_shell_cb)
        # A trellis-coded embedding builds its own codebook from the rate recovered off the
        # packed width plus the stored tlut, so it needs the variant (3INST is lookup-free
        # and carries no tlut; HYB's is meaningless without knowing which it is) and the
        # compute dtype — but not the shell codebook above.
        emb_variant = getattr(self.quantization_config, "variant", "hyb")
        # Stitch each expert's gate/up halves into its fused [2I, H] projection BEFORE
        # codebooks are attached. The checkpoint stores the halves separately (the quantizer
        # split them after quantizing jointly), but the decode applies a row-direction
        # Hadamard over blocks_m derived from out_features -- so a 704-row half decodes
        # under [512,128,64] where the codes live in the 2I-row basis [1024,256,128], and
        # the weights come out wrong with a completely clean load report.
        from .fused_experts import GLQStackedGatedExperts, _GatedExpertPair
        # When the fused CPU MoE path is wanted, fuse STRAIGHT INTO the stacked buffers the
        # op needs. The two-step route (fuse per expert, then re-home into the stacked
        # buffer) reaches the same state but allocates the expert bytes twice on the way,
        # and glibc hands only ~72% of the freed half back -- measured +2.26 GiB of RSS on
        # gemma-4-26B-A4B. Falls through to the per-expert fuse on any refusal, so an
        # ineligible layer behaves exactly as before.
        n_stacked = 0
        if os.environ.get("GLQ_HF_MOE_CPU_FUSED", "0") != "0":
            for m in model.modules():
                if isinstance(m, GLQStackedGatedExperts) and m.fuse_into_stacked() is None:
                    n_stacked += 1
        n_fusedgu = sum(1 for m in model.modules()
                        if isinstance(m, _GatedExpertPair) and m.fuse_gate_up())
        if n_fusedgu or n_stacked:
            import logging
            logging.getLogger(__name__).debug(
                "GLQ: fused gate/up for %d experts; %d container(s) fused directly into "
                "their stacked buffers", n_fusedgu, n_stacked)
        for module in model.modules():
            if isinstance(module, TrellisRHTEmbedding):
                module.variant = emb_variant
                module._compute_dtype = compute_dtype
            elif isinstance(module, E8RHTEmbedding):
                module.set_codebook(emb_cb, codebook2=emb_cb2)
                module._compute_dtype = compute_dtype
            elif isinstance(module, E8RHTLinear):
                module.set_codebook(codebook, codebook2=codebook2)

        # Quantized KV cache: attach a factory so callers can build
        # fresh cache instances via ``cache = model._glq_kv_cache_factory()``
        # and pass them to ``model.generate(cache=cache, ...)`` (``past_key_values=``
        # before transformers 5.25).
        #
        # Activation conditions:
        #   - kv_cache_bits == 8 (legacy INT8 declaration), OR
        #   - kv_quant_method != "int8" (explicit E8 selection).
        # In all cases, ``kv_quant_method`` chooses the backend:
        # "int8" | "e8_strict" | "e8_relaxed".
        kv_bits = getattr(self.quantization_config, 'kv_cache_bits', 16)
        kv_method = getattr(self.quantization_config, 'kv_quant_method', 'int8')
        kv_n_stages = getattr(self.quantization_config, 'kv_n_stages', 1)
        if kv_bits == 8 or kv_method != "int8":
            from .kv_cache import GLQQuantizedCache
            config = model.config
            model._glq_kv_cache_factory = (
                lambda: GLQQuantizedCache(
                    config, quant_method=kv_method, n_stages=kv_n_stages))

        # NemotronH (Nemotron-Cascade, Nemotron-3-Nano, etc.) has 5 latent
        # bugs in NVIDIA's remote modeling file that silently force
        # use_cache=False at generate time. Patch them in-place if present.
        _patch_nemotron_h_decode_cache(model)

        # GatedDeltaNet decode on CPU: transformers runs a reference PyTorch rule that
        # walks the K x V recurrent state five times per token. Wrap it so eligible decode
        # steps take GLQ's fused kernel; everything else still calls what was there
        # before. No-op unless GLQ_CPU_GDN is set. See glq/gdn_cpu.py.
        from .gdn_cpu import install as _install_gdn_cpu
        n_gdn = _install_gdn_cpu(model)
        if n_gdn:
            import logging
            logging.getLogger(__name__).debug(
                "GLQ: wrapped the GatedDeltaNet recurrent rule in %d module(s)", n_gdn)

        return model

    @property
    def is_trainable(self) -> bool:
        return False

    def is_serializable(self):
        return True
