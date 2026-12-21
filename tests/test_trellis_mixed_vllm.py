"""vLLM serves a mixed-bpw trellis MoE: each layer's gate/up (w13) and down (w2) at their own rates.

The fused MoE op takes one K per projection, read off the buffer shapes, so the registered
buffers must be sized from the layer's own `layer_bpw` entries. Sized from config.json's global
`bpw` (the parameter-weighted mean of a mixed map), vLLM's loader would resize each slot to the
checkpoint's tensor and the stage-2 check would refuse or miss the residual.
"""
from __future__ import annotations

import types

import pytest
import torch

pytest.importorskip("vllm.model_executor.layers.fused_moe", reason="no installed vllm")

from glq_vllm.config import GLQvLLMConfig  # noqa: E402

C = "model.layers.{}.feed_forward.experts"            # LFM2-MoE: experts stored as w1/w3/w2


def _layer_bpw(rates, n_experts=4):
    out = {"model.layers.0.conv.in_proj": 4}
    for layer, (b13, b2) in rates.items():
        for e in range(n_experts):
            out[f"{C.format(layer)}.{e}.w1"] = b13
            out[f"{C.format(layer)}.{e}.w3"] = b13
            out[f"{C.format(layer)}.{e}.w2"] = b2
    return out


def _cfg(layer_bpw, bpw=4.62):
    return GLQvLLMConfig(bpw=bpw, layer_bpw=layer_bpw, codebook="trellis", variant="3inst",
                         trellis_layout="kernel")


# ------------------------------------------------------------------------ the config lookup

def test_each_moe_layer_reads_its_own_w13_and_w2_rates():
    cfg = _cfg(_layer_bpw({1: (5, 3), 2: (6, 6)}))
    assert cfg.moe_trellis_rates(C.format(1)) == (5, 3)
    assert cfg.moe_trellis_rates(C.format(2)) == (6, 6)


def test_the_vllm_spelling_of_a_container_resolves():
    """gemma-4 stores `model.language_model.layers.N.experts.*`; vLLM asks without the wrapper."""
    lb = {f"model.language_model.layers.3.experts.{e}.{leaf}": b
          for e in range(2) for leaf, b in (("gate_proj", 5), ("up_proj", 5), ("down_proj", 4))}
    assert _cfg(lb).moe_trellis_rates("model.layers.3.experts") == (5, 4)


def test_a_non_gated_layer_reads_up_as_w13():
    """NemotronH: experts carry up_proj and down_proj only."""
    lb = {f"backbone.layers.1.mixer.experts.{e}.{leaf}": b
          for e in range(2) for leaf, b in (("up_proj", 6), ("down_proj", 4))}
    assert _cfg(lb).moe_trellis_rates("model.layers.1.mixer.experts") == (6, 4)


def test_experts_of_one_projection_at_two_rates_are_refused_naming_the_layer():
    lb = _layer_bpw({1: (5, 3)})
    lb[f"{C.format(1)}.2.w2"] = 4
    with pytest.raises(ValueError, match=r"layers\.1\.feed_forward\.experts.*w2"):
        _cfg(lb).moe_trellis_rates(C.format(1))


def test_a_container_layer_bpw_does_not_enumerate_gives_none():
    assert _cfg({"model.layers.0.conv.in_proj": 4}).moe_trellis_rates(C.format(1)) is None


# ---------------------------------------------------- registration and the load-time check

def _layer(cfg, prefix, num_experts=4, hidden=256, inter=128):
    from glq_vllm.fused_moe_method import GLQFusedMoEMethod
    m = GLQFusedMoEMethod.__new__(GLQFusedMoEMethod)     # FusedMoEMethodBase wants a live config
    m.codebook_type = "trellis"
    m.quant_config = cfg
    m.prefix = prefix
    m.moe = types.SimpleNamespace(is_act_and_mul=True)
    layer = torch.nn.Module()
    m.create_weights(layer, num_experts, hidden, inter, torch.float16,
                     weight_loader=lambda *a, **k: None)
    return m, layer


def test_buffers_are_sized_at_the_layers_own_rates():
    cfg = _cfg(_layer_bpw({1: (5, 3), 2: (4, 6)}))
    _, l1 = _layer(cfg, C.format(1))
    assert l1.w13_trellis_packed.shape[-1] == 64 and l1.w13_trellis_packed2.shape[-1] == 16
    assert l1.w2_trellis_packed.shape[-1] == 48 and tuple(l1.w2_trellis_packed2.shape) == (4, 1, 1)
    assert (l1.glq_bpw, l1.glq_w2_bpw) == (5, 3)
    _, l2 = _layer(cfg, C.format(2))
    assert tuple(l2.w13_trellis_packed2.shape) == (4, 1, 1)
    assert l2.w2_trellis_packed.shape[-1] == 64 and l2.w2_trellis_packed2.shape[-1] == 32


def test_a_uniform_checkpoint_registers_as_before():
    """No `moe_trellis_rates` on the config (older callers), or a uniform map: global bpw."""
    from glq_vllm.fused_moe_method import GLQFusedMoEMethod
    _, a = _layer(types.SimpleNamespace(variant="3inst", bpw=5), C.format(1))
    _, b = _layer(_cfg(_layer_bpw({1: (5, 5)}), bpw=5), C.format(1))
    for name in ("w13_trellis_packed", "w13_trellis_packed2", "w2_trellis_packed",
                 "w2_trellis_packed2"):
        assert getattr(a, name).shape == getattr(b, name).shape, name
    assert (a.glq_bpw, a.glq_w2_bpw) == (5, 5) == (b.glq_bpw, b.glq_w2_bpw)


def test_the_stage2_check_is_per_projection():
    m, layer = _layer(_cfg(_layer_bpw({1: (5, 3)})), C.format(1))
    layer.w13_inv_resid_scale2.data.fill_(0.75)
    m._process_trellis(layer)
    meta = layer._glq_trellis_moe_meta
    assert meta["w13"]["has_s2"] is True and meta["w2"]["has_s2"] is False
    assert layer.glq_trellis_fused_ok is True


def test_a_missing_residual_is_still_refused_on_the_projection_that_needs_it():
    m, layer = _layer(_cfg(_layer_bpw({1: (4, 6)})), C.format(1))
    layer.w2_trellis_packed2.data = torch.zeros(4, 1, 1, dtype=torch.int16)   # stage 2 lost
    with pytest.raises(RuntimeError, match=r"6 bpw MoE w2: trellis_packed2 is missing"):
        m._process_trellis(layer)


def test_the_arena_decision_prices_the_layer_at_its_own_rates(monkeypatch, capsys):
    """The per-layer decision line is the evidence a run reads; its MiB/slot must be the
    5/3 layer's, not a uniform 5 bpw slot's."""
    from glq_vllm.fused_moe_method import GLQFusedMoEMethod
    from glq_vllm.moe_shapes import bytes_per_slot

    def _offloaded(layer):                        # vLLM's UVA config is absent in a unit test
        layer.glq_offload_gib, layer.glq_offload_params = 8.0, None
    monkeypatch.setattr(GLQFusedMoEMethod, "_record_offload_facts", staticmethod(_offloaded))
    monkeypatch.setenv("GLQ_MOE_EXPERT_CACHE", "1")
    m, layer = _layer(_cfg(_layer_bpw({1: (5, 3)})), C.format(1))
    m.moe = types.SimpleNamespace(is_act_and_mul=True, experts_per_token=2)
    layer.w13_inv_resid_scale2.data.fill_(0.75)
    m._process_trellis(layer)
    line = next(ln for ln in capsys.readouterr().out.splitlines() if "MiB/slot" in ln)
    dims = dict(hidden_size=256, inter=128, w13_out=256)
    want = bytes_per_slot(bpw=5, w2_bpw=3, **dims) / 1024**2
    assert f"{want:.3f} MiB/slot" in line, line
    assert f"{bytes_per_slot(bpw=5, **dims) / 1024**2:.3f}" != f"{want:.3f}"
