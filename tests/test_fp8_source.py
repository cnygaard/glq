"""Quantizing from an FP8 checkpoint: block-scaled `weight_scale_inv`.

Kolibri-1.1 publishes only FP8 weights: routed experts, shared experts and the dense MLPs are
`F8_E4M3` with one fp32 `weight_scale_inv` per 128x128 tile (`weight_block_size` [128, 128]),
so a [2560, 512] expert carries a [20, 4] scale. The streaming loader's only FP8 path was
written for Devstral's per-tensor scale (`w.to(bf16) * scale`), which raises a shape error on
a tile grid.

These tests pin three things:

* the block dequantization equals transformers' own (`Fp8Dequantize`), bit for bit;
* the per-tensor path still computes exactly the old expression, so a Devstral-style source
  quantizes byte-identically;
* nothing FP8 can reach the output: an FP8 weight without its scale, a scale grid that does
  not tile its weight, FP8 parameters in the non-streaming model and FP8 tensors in the
  streaming save are all refused by name.
"""
from __future__ import annotations

import pytest
import torch
from safetensors.torch import save_file

from glq import quantize_model as qm

FP8 = torch.float8_e4m3fn


def _fp8(rows, cols, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(rows, cols, generator=g) * 4).to(FP8)


def _scales(s_rows, s_cols, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(s_rows, s_cols, generator=g, dtype=torch.float32) * 0.01 + 1e-4


def _reference_tiles(w, s, block):
    """Tile by tile, with no broadcasting tricks: the definition, not an implementation."""
    out = torch.empty(w.shape, dtype=torch.bfloat16)
    br, bc = block
    for i in range(s.shape[0]):
        for j in range(s.shape[1]):
            tile = w[i * br:(i + 1) * br, j * bc:(j + 1) * bc].to(torch.float32)
            out[i * br:(i + 1) * br, j * bc:(j + 1) * bc] = (tile * s[i, j]).to(torch.bfloat16)
    return out


# ------------------------------------------------------------------ the arithmetic

def test_block_dequant_equals_transformers_own():
    """transformers' `Fp8Dequantize` is what `from_pretrained(dequantize=True)` applies to
    this very checkpoint, so it is the reference the GLQ build is measured against."""
    fg = pytest.importorskip("transformers.integrations.finegrained_fp8")
    if not hasattr(fg, "Fp8Dequantize"):
        pytest.skip("this transformers has no Fp8Dequantize")
    w, s = _fp8(512, 2560), _scales(4, 20)            # a Kolibri-1.1 expert's gate_proj
    want = fg.Fp8Dequantize(None)._dequantize_one(w, s, output_dtype=torch.bfloat16)
    got = qm._dequant_fp8(w, s, block_size=(128, 128))
    assert got.dtype == torch.bfloat16
    assert torch.equal(got, want)


def test_block_dequant_matches_the_tile_definition():
    w, s = _fp8(256, 384), _scales(2, 3)
    assert torch.equal(qm._dequant_fp8(w, s, block_size=(128, 128)),
                       _reference_tiles(w, s, (128, 128)))


def test_partial_edge_tiles_are_cropped():
    """A dimension that is not a multiple of the block has a short last tile (DeepSeek-style
    checkpoints have them). 200 x 300 with 128 x 128 tiles is a 2 x 3 grid."""
    w, s = _fp8(200, 300), _scales(2, 3)
    assert torch.equal(qm._dequant_fp8(w, s, block_size=(128, 128)),
                       _reference_tiles(w, s, (128, 128)))


def test_block_size_is_derived_from_an_exact_grid_when_not_given():
    w, s = _fp8(256, 384), _scales(2, 3)
    assert torch.equal(qm._dequant_fp8(w, s), _reference_tiles(w, s, (128, 128)))


def test_a_grid_that_does_not_tile_the_weight_is_refused():
    """A wrong grid must not broadcast into something plausible."""
    w, s = _fp8(256, 384), _scales(3, 3)
    with pytest.raises(ValueError, match="tile"):
        qm._dequant_fp8(w, s, block_size=(128, 128))
    with pytest.raises(ValueError, match="tile"):
        qm._dequant_fp8(_fp8(201, 300), _scales(2, 3))   # no block size, 201 rows not exact


@pytest.mark.parametrize("shape", [(), (1,)])
def test_per_tensor_scale_is_the_old_expression(shape):
    """Devstral's path: byte-identical to what every existing FP8-sourced build used."""
    w = _fp8(64, 96)
    s = torch.tensor(0.0123, dtype=torch.float32).reshape(shape)
    old = (w.to(torch.bfloat16) * s).to(torch.bfloat16)
    assert torch.equal(qm._dequant_fp8(w, s), old)


# ------------------------------------------------------------------ the loader

def _write_layer(tmp_path, tensors):
    path = tmp_path / "model.safetensors"
    save_file(tensors, str(path))
    return {k: "model.safetensors" for k in tensors}, {"model.safetensors": str(path)}


def test_layer_loader_dequantizes_blocks_and_drops_the_scales(tmp_path):
    w, s = _fp8(256, 384), _scales(2, 3)
    norm = torch.ones(384, dtype=torch.bfloat16)
    weight_map, shards = _write_layer(tmp_path, {
        "model.layers.0.mlp.gate_proj.weight": w,
        "model.layers.0.mlp.gate_proj.weight_scale_inv": s,
        "model.layers.0.input_layernorm.weight": norm,
    })
    state = qm._load_layer_state(weight_map, shards, 0, "model.layers",
                                 fp8_block_size=(128, 128))
    assert set(state) == {"mlp.gate_proj.weight", "input_layernorm.weight"}, (
        "a leftover weight_scale_inv has no home in the module, and _assert_load_coverage "
        "stops the run on it")
    assert torch.equal(state["mlp.gate_proj.weight"], _reference_tiles(w, s, (128, 128)))
    assert torch.equal(state["input_layernorm.weight"], norm)


def test_an_fp8_weight_without_its_scale_is_refused(tmp_path):
    """Cast to bf16 without its scale it would load, and be wrong by the scale factor."""
    weight_map, shards = _write_layer(tmp_path, {
        "model.layers.0.mlp.gate_proj.weight": _fp8(256, 384)})
    with pytest.raises(ValueError, match="weight_scale_inv"):
        qm._load_layer_state(weight_map, shards, 0, "model.layers")


# ------------------------------------------------- nothing FP8 reaches the output

def test_non_streaming_refuses_fp8_parameters():
    """`from_pretrained` keeps transformers' `FP8Linear` (an nn.Linear subclass) on a GPU
    that runs FP8, and the nn.Linear walk would quantize its raw bytes without the scales."""
    m = torch.nn.Module()
    m.proj = torch.nn.Linear(8, 8, bias=False)
    m.proj.weight = torch.nn.Parameter(m.proj.weight.data.to(FP8), requires_grad=False)
    with pytest.raises(ValueError, match="--streaming"):
        qm._refuse_fp8_parameters(m)


def test_non_streaming_accepts_a_dequantized_model():
    m = torch.nn.Linear(8, 8, bias=False).to(torch.bfloat16)
    qm._refuse_fp8_parameters(m)


def test_streaming_save_refuses_an_fp8_passthrough():
    """An FP8 linear left unquantized would be copied raw under a config that now says
    `glq`, and no loader would apply its scale."""
    state = {"model.layers.0.mlp.gate_proj.weight": _fp8(8, 8),
             "model.layers.0.mlp.gate_proj.weight_scale_inv": _scales(1, 1)}
    with pytest.raises(ValueError, match="gate_proj"):
        qm._refuse_fp8_passthrough(state)


def test_streaming_save_accepts_bf16_passthrough():
    qm._refuse_fp8_passthrough({"model.norm.weight": torch.ones(4, dtype=torch.bfloat16)})


def test_block_size_comes_from_an_fp8_source_config():
    from types import SimpleNamespace
    qc = {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128]}
    assert qm._fp8_block_size(SimpleNamespace(quantization_config=qc)) == (128, 128)
    assert qm._fp8_block_size(SimpleNamespace(quantization_config=SimpleNamespace(**qc))) \
        == (128, 128)


def test_block_size_is_none_for_other_sources():
    from types import SimpleNamespace
    assert qm._fp8_block_size(SimpleNamespace()) is None
    assert qm._fp8_block_size(SimpleNamespace(quantization_config={"quant_method": "glq"})) is None
    assert qm._fp8_block_size(SimpleNamespace(quantization_config={"quant_method": "fp8"})) is None
