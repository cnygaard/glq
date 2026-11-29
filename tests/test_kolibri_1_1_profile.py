"""Kolibri-1.1 (`Aleph-Alpha/Kolibri-1.1`): the quantize profile and its calibration state.

What is new against Kolibri-1 (`test_kolibri_profile.py`), each read off the recorded
manifest `tests/models/kolibri_1_1.json` and transformers' own `Kolibri1_1DecoderLayer`:

* **Layers share K/V.** `kv_source_layers` makes layers 9, 14 and 49 read layer 4's keys and
  values, and 34, 39 and 44 read layer 29's. Those six layers have no `k_proj`, `v_proj` or
  `k_norm`, and their forward raises without `shared_kv_states[str(source)]`.
* **Indexers hand a key pool on.** `index_layers` [4, 14, 19, 29] select a pool of candidate
  keys that the following sparse layers reuse; the model resets it at each index layer.
* **Layers 0 and 1 are dense** (`mlp_only_layers`), the other 48 MoE.
* **FP8 source** (`test_fp8_source.py`).

Calibration runs one decoder layer at a time, so both pieces of cross-layer state have to be
carried by GLQ, per calibration sample, from the post-quantization forward of the layer that
produces them. The parity test below runs a tiny model whose index pool really differs from
the causal mask (32 tokens against a pool of 8), so dropping or misrouting either piece
changes the numbers.
"""
from __future__ import annotations

import os
import sys

import pytest
import torch

from glq import quantize_model as qm

sys.path.insert(0, os.path.dirname(__file__))

from model_shapes import load as load_shapes  # noqa: E402

SLUG = "kolibri_1_1"
ARCH = "Kolibri1_1ForCausalLM"
READERS = (9, 14, 34, 39, 44, 49)
SOURCES = {9: 4, 14: 4, 49: 4, 34: 29, 39: 29, 44: 29}
_DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "F8_E4M3": torch.float8_e4m3fn}


def _modeling():
    """transformers' kolibri1_1 module, or a skip naming the reason (no release has it yet:
    it is on transformers main since 2026-11-24)."""
    pytest.importorskip("transformers")
    try:
        from transformers.models.kolibri1_1 import modeling_kolibri1_1 as m
        from transformers.models.kolibri1_1.configuration_kolibri1_1 import Kolibri1_1Config
    except ImportError as exc:
        pytest.skip(f"transformers has no kolibri1_1: {exc}")
    return m, Kolibri1_1Config


def _real_config():
    """The published geometry, from the manifest's own model; built offline from the values
    `config.json` declares rather than fetched."""
    _, Kolibri1_1Config = _modeling()
    return Kolibri1_1Config(
        hidden_size=2560, num_hidden_layers=50, num_attention_heads=48,
        num_key_value_heads=4, head_dim=128, num_experts=384, num_experts_per_tok=6,
        moe_intermediate_size=512, shared_expert_intermediate_size=512,
        mlp_only_intermediate_size=3584, vocab_size=128000, sliding_window=513)


def _checkpoint_layer_state(layer_idx):
    """Layer `layer_idx`'s tensors at RECORDED shapes and dtypes, on meta."""
    ms = load_shapes(SLUG)
    prefix = f"model.layers.{layer_idx}."
    state = {}
    with torch.device("meta"):
        for key in ms.keys_under(prefix):
            state[key[len(prefix):]] = torch.empty(
                ms.shape_of(key), dtype=_DTYPES[ms.dtype_of(key)])
    assert state, "manifest has no layer tensors"
    return state


# --------------------------------------------------------------- the manifest

def test_manifest_records_the_six_kv_readers_without_k_and_v():
    ms = load_shapes(SLUG)
    for layer in range(50):
        has_k = f"model.layers.{layer}.self_attn.k_proj.weight" in set(
            ms.keys_under(f"model.layers.{layer}.self_attn."))
        assert has_k == (layer not in READERS), layer


def test_manifest_is_fp8_with_128_tiles():
    ms = load_shapes(SLUG)
    w = "model.layers.4.mlp.experts.0.gate_proj.weight"
    assert ms.dtype_of(w) == "F8_E4M3"
    assert tuple(ms.shape_of(w)) == (512, 2560)
    assert tuple(ms.shape_of(w + "_scale_inv")) == (4, 20)


# --------------------------------------------------------------- the profile

def test_profile_is_registered_with_kolibris_layout():
    p = qm._MODEL_PROFILES[ARCH]
    assert p["layers_attr"] == "model.layers"
    assert p["embed_attr"] == "model.embed_tokens"
    assert p["rotary_attr"] == "model.rotary_emb"
    assert p["sd_prefix"] == "model.layers"
    assert p.get("trust_remote_code") is False
    assert p.get("stacked_experts") is True
    assert p.get("convert_state") == "kolibri1", "same checkpoint spellings as Kolibri-1"
    assert p.get("causal_mask") is True, "the indexer raises without an explicit 4-D mask"


def test_profile_keeps_the_router_bias_fp32():
    """transformers keeps `e_score_correction_bias` fp32 (`_keep_in_fp32_modules_strict`);
    it is added to the sigmoid scores before top-k, so bf16 moves expert selection."""
    assert "e_score_correction_bias" in qm._MODEL_PROFILES[ARCH]["keep_fp32"]


def test_kolibri_1_profile_is_unchanged():
    """Kolibri-1's published build was calibrated with this profile; changing it changes
    its bytes."""
    p = qm._MODEL_PROFILES["Kolibri1ForCausalLM"]
    assert "keep_fp32" not in p and "cross_layer_state" not in p
    assert p["forward_kwargs"] == "default"


@pytest.mark.parametrize("layer_idx", [0, 4, 9])
def test_conversion_maps_the_recorded_checkpoint_onto_the_real_layer_exactly(layer_idx):
    """Dense (0), K/V source with experts (4) and K/V reader (9): FP8 dequant, then the
    Kolibri converter, then zero unexpected and zero missing keys, shape for shape."""
    m, _ = _modeling()
    state = qm._dequant_fp8_state(_checkpoint_layer_state(layer_idx), (128, 128))
    assert not [k for k in state if k.endswith("_scale_inv")]
    assert {v.dtype for v in state.values()} <= {torch.bfloat16, torch.float32}
    converted = qm._convert_layer_state(state, qm._MODEL_PROFILES[ARCH])
    with torch.device("meta"):
        sd = m.Kolibri1_1DecoderLayer(_real_config(), layer_idx).state_dict()
    assert set(converted) - set(sd) == set(), "checkpoint tensors with nowhere to go"
    assert set(sd) - set(converted) == set(), "module tensors the checkpoint never fills"
    for key, want in sd.items():
        assert tuple(converted[key].shape) == tuple(want.shape), key


# ------------------------------------------------- which linears are quantized

@pytest.mark.parametrize("layer_idx", [9, 14, 34, 39, 44, 49])
def test_kv_reader_q_proj_stays_unquantized(layer_idx):
    """aleph-alpha-inference's `NativeSparseAttention._query_projection` slices the raw q
    rows of `qkv_proj` on these layers and refuses any quantized weight but block FP8."""
    m, _ = _modeling()
    with torch.device("meta"):
        layer = m.Kolibri1_1DecoderLayer(_real_config(), layer_idx)
    names = set(qm._collect_linears(layer, qm._MODEL_PROFILES[ARCH]))
    assert "self_attn.q_proj" not in names
    assert "self_attn.o_proj" in names


@pytest.mark.parametrize("layer_idx", [0, 4, 29])
def test_other_layers_quantize_all_attention(layer_idx):
    m, _ = _modeling()
    with torch.device("meta"):
        layer = m.Kolibri1_1DecoderLayer(_real_config(), layer_idx)
    names = set(qm._collect_linears(layer, qm._MODEL_PROFILES[ARCH]))
    assert {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
            "self_attn.o_proj"} <= names


def test_dense_layers_quantize_their_mlp():
    m, _ = _modeling()
    with torch.device("meta"):
        layer = m.Kolibri1_1DecoderLayer(_real_config(), 0)
    names = set(qm._collect_linears(layer, qm._MODEL_PROFILES[ARCH]))
    assert {"mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"} <= names


# ------------------------------------------- calibration parity with the model

def _tiny(seed=0):
    m, Kolibri1_1Config = _modeling()
    cfg = Kolibri1_1Config(
        hidden_size=32, num_hidden_layers=6, num_attention_heads=2, num_key_value_heads=1,
        head_dim=16, num_experts=4, num_experts_per_tok=2, moe_intermediate_size=8,
        shared_expert_intermediate_size=8, vocab_size=64, sliding_window=4,
        layer_types=["sliding_attention", "indexed_attention", "sliding_attention",
                     "indexed_attention", "indexed_attention", "sliding_attention"],
        index_layers=[1, 4], kv_source_layers=[0, 1, 2, 1, 4, 5], mlp_only_layers=[0],
        mlp_only_intermediate_size=16, index_topk=4, index_num_sink_tokens=1,
        index_num_local_tokens=2, index_pool_size=8, index_compression=2, index_num_heads=1)
    torch.manual_seed(seed)
    return cfg, m.Kolibri1_1ForCausalLM(cfg).to(torch.float32).eval()


def _reference(model, ids):
    """Each layer's input and output inside the model's own forward."""
    seen = {}

    def hook(i):
        def f(_mod, args, kwargs, out):
            seen[i] = ((args[0] if args else kwargs["hidden_states"]).detach().clone(),
                       out[0].detach().clone())
        return f

    handles = [L.register_forward_hook(hook(i), with_kwargs=True)
               for i, L in enumerate(model.model.layers)]
    with torch.no_grad():
        model(ids)
    for h in handles:
        h.remove()
    return seen


def test_tiny_model_pool_is_not_the_causal_mask():
    """Guards the parity test below: with a pool equal to the mask, a dropped pool would
    pass it."""
    cfg, model = _tiny()
    ids = torch.randint(0, cfg.vocab_size, (1, 32))
    out = {}

    def keep_pool(_m, _a, o):
        out["pool"] = o[1]          # a hook that returns a value replaces the output

    model.model.layers[1].register_forward_hook(keep_pool)
    with torch.no_grad():
        model(ids)
    assert not torch.equal(out["pool"][0], torch.tril(torch.ones(32, 32, dtype=torch.bool)))


def test_layer_by_layer_calibration_reproduces_the_models_forward():
    """GLQ's per-layer calibration, sample by sample, with the cross-layer state it carries
    itself, equals the model's own forward on every layer: sliding, index source, K/V source,
    K/V reader using the previous pool, a new index layer, and a sliding layer after it."""
    cfg, model = _tiny()
    profile = qm._MODEL_PROFILES[ARCH]
    n_samples = 2
    ids = torch.randint(0, cfg.vocab_size, (n_samples, 32))
    refs = [_reference(model, ids[i:i + 1]) for i in range(n_samples)]
    state = qm._make_cross_layer_state(profile, cfg)
    assert state is not None

    for layer_idx, layer in enumerate(model.model.layers):
        for i in range(n_samples):
            h, want = refs[i][layer_idx]
            kwargs = qm._build_forward_kwargs(
                profile, h, model.model.rotary_emb, layer_idx=layer_idx, cfg=cfg,
                sample_idx=i, xlayer=state)
            with torch.no_grad():
                out = qm._calibration_layer_forward(layer, h, kwargs, state, layer_idx, i)
            delta = (out - want).abs().max().item()
            assert delta < 1e-5, f"layer {layer_idx} sample {i}: {delta:.3e}"


def test_the_reader_fails_without_the_shared_kv():
    """The control: without the carried K/V, the reader layer cannot run at all."""
    cfg, model = _tiny()
    h = torch.randn(1, 32, cfg.hidden_size)
    kwargs = qm._build_forward_kwargs(qm._MODEL_PROFILES["Kolibri1ForCausalLM"], h,
                                      model.model.rotary_emb, layer_idx=3, cfg=cfg)
    with pytest.raises((KeyError, TypeError)):
        with torch.no_grad():
            model.model.layers[3](h, **kwargs)


def test_the_pool_is_reset_at_index_layers():
    cfg, _ = _tiny()
    state = qm._make_cross_layer_state(qm._MODEL_PROFILES[ARCH], cfg)
    state.pools[0] = torch.ones(1, 32, 32, dtype=torch.bool)
    assert state.kwargs_for(4, 0, "cpu")["index_pool"] is None      # index layer: reset
    assert state.kwargs_for(5, 0, "cpu")["index_pool"] is not None  # sliding: passed on


def test_a_reader_before_its_source_was_captured_is_refused_by_name():
    """Layer 3 reads layer 1's K/V; asking for it before layer 1's post-quantization forward
    ran is an ordering bug, and the message has to say which layers."""
    cfg, _ = _tiny()
    state = qm._make_cross_layer_state(qm._MODEL_PROFILES[ARCH], cfg)
    with pytest.raises(RuntimeError, match="layer 3 reads layer 1"):
        state.kwargs_for(3, 0, "cpu")


def test_state_is_off_for_other_architectures():
    assert qm._make_cross_layer_state(qm._MODEL_PROFILES["Kolibri1ForCausalLM"], None) is None
    assert qm._make_cross_layer_state(qm._DEFAULT_PROFILE, None) is None


def test_mask_builder_gets_no_deprecated_kwarg(recwarn):
    """transformers main renamed `past_key_values` to `cache` in the mask builders
    (deprecated until 5.40); CLAUDE.md: fix deprecation warnings rather than ignore them."""
    cfg, model = _tiny()
    h = torch.randn(1, 8, cfg.hidden_size)
    for layer_idx in range(cfg.num_hidden_layers):
        qm._causal_mask_for(h, cfg, torch.arange(8)[None], layer_idx)
    assert not [w for w in recwarn if "past_key_values" in str(w.message)]
