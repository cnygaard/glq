"""Trellis MoE buffer sizing (glq_vllm.fused_moe_method).

vLLM's FusedMoE loader `copy_`s each expert into a pre-registered slot, so a wrong shape
here is not a loud error — it is a resize that silently lands the weights somewhere else.
These tests pin the sizing math on its own, without needing vLLM installed, by exercising
the pure helper the registration path calls.

The numbers come from the storage layout: `pack_layer` emits
`[(m//16)*(n//16), ceil(256*K/16)]` int16 per matrix, and 5-8 bpw adds a second stage at
K = bpw-4 over the same tile grid.
"""
from __future__ import annotations

import pytest

# The helper is pure (ints in, shapes out) and must import without vllm present.
from glq_vllm.moe_shapes import trellis_moe_shapes

from glq.trellis import trellis_rvq_recipe


def test_single_stage_4bpw_gemma4_expert():
    """gemma-4-26B-A4B: hidden 2816, inter 2112, gated -> w13 out 4224."""
    s = trellis_moe_shapes(num_experts=128, hidden_size=2816, inter=2112,
                           w13_out=4224, bpw=4)
    # w13: (4224//16) * (2816//16) = 264 * 176 tiles, width 16*K = 64
    assert s["w13_trellis_packed"] == (128, 264 * 176, 64)
    # w2:  (2816//16) * (2112//16) = 176 * 132
    assert s["w2_trellis_packed"] == (128, 176 * 132, 64)
    assert s["w13_SU"] == (128, 4224) and s["w2_SU"] == (128, 2816)
    assert s["w13_SV"] == (2816,) and s["w2_SV"] == (2112,)
    assert s["w13_Wscale"] == (128,) and s["w2_Wscale"] == (128,)


def test_stage2_sentinel_below_5bpw():
    """Below 5 bpw there is no residual. Register a numel-tiny sentinel rather than
    omitting the buffer: the loader and the numel-gated decode both key off numel, and a
    missing attribute would be an AttributeError deep in apply()."""
    s = trellis_moe_shapes(num_experts=8, hidden_size=512, inter=256, w13_out=512, bpw=4)
    assert s["w13_trellis_packed2"] == (8, 1, 1)
    assert s["w2_trellis_packed2"] == (8, 1, 1)


@pytest.mark.parametrize("bpw,k1,k2", [(5, 4, 1), (6, 4, 2), (7, 4, 3), (8, 4, 4)])
def test_stacked_rvq_second_stage_width_follows_the_recipe(bpw, k1, k2):
    """5-8 bpw is [4, bpw-4] — stage widths must come from trellis_rvq_recipe, not from a
    second hand-written table that can drift out of step with it."""
    assert trellis_rvq_recipe(bpw) == [k1, k2]
    s = trellis_moe_shapes(num_experts=4, hidden_size=512, inter=256, w13_out=512, bpw=bpw)
    tiles13 = (512 // 16) * (512 // 16)
    assert s["w13_trellis_packed"] == (4, tiles13, 16 * k1)
    assert s["w13_trellis_packed2"] == (4, tiles13, 16 * k2)
    assert s["w13_inv_resid_scale2"] == (4,)


@pytest.mark.parametrize("bpw", [2, 3, 4])
def test_native_rates(bpw):
    assert trellis_rvq_recipe(bpw) == [bpw]
    s = trellis_moe_shapes(num_experts=2, hidden_size=256, inter=128, w13_out=256, bpw=bpw)
    assert s["w13_trellis_packed"][-1] == 16 * bpw


def test_gate_up_halves_are_32_row_aligned():
    """vLLM's loader splits w13 by halving axis 0, which for the row-block-major packed
    layout means splitting on a 16-row-block boundary. The MMA byte flip pairs those blocks,
    so the half must be 32-row aligned or gate and up bytes interleave (see
    split_trellis_packed). Refuse at registration, where the message can still be useful."""
    with pytest.raises(ValueError, match="32"):
        trellis_moe_shapes(num_experts=2, hidden_size=256, inter=144,  # 144 = 4.5*32
                           w13_out=288, bpw=4)


def test_dims_must_be_tileable():
    with pytest.raises(ValueError, match="16"):
        trellis_moe_shapes(num_experts=2, hidden_size=250, inter=128, w13_out=256, bpw=4)


# ---- a mixed-bpw map: gate/up (w13) and down (w2) of one layer at their own rates ----

@pytest.mark.parametrize("b13,b2", [(5, 4), (4, 6), (3, 5), (6, 6)])
def test_w13_and_w2_take_their_own_rates(b13, b2):
    s = trellis_moe_shapes(num_experts=4, hidden_size=512, inter=256, w13_out=512,
                           bpw=b13, w2_bpw=b2)
    for pfx, b in (("w13", b13), ("w2", b2)):
        want = trellis_moe_shapes(num_experts=4, hidden_size=512, inter=256, w13_out=512,
                                  bpw=b)
        for leaf in ("trellis_packed", "trellis_packed2", "SU", "SV", "Wscale",
                     "inv_resid_scale2"):
            assert s[f"{pfx}_{leaf}"] == want[f"{pfx}_{leaf}"], (pfx, leaf)


def test_an_arena_slot_is_sized_per_projection():
    from glq_vllm.moe_shapes import arena_shapes, bytes_per_slot
    dims = dict(hidden_size=512, inter=256, w13_out=512)
    a = arena_shapes(3, bpw=5, w2_bpw=4, **dims)
    assert a["w13_trellis_packed2"][-1] == 16 * 1 and a["w2_trellis_packed2"] == (3, 1, 1)
    mixed = bytes_per_slot(bpw=5, w2_bpw=4, **dims)
    five, four = bytes_per_slot(bpw=5, **dims), bytes_per_slot(bpw=4, **dims)
    assert four < mixed < five
    # exactly five's w13 bytes plus four's w2 bytes
    w13 = lambda b: sum(v for k, v in _slot_bytes(b, dims).items() if k.startswith("w13"))
    w2 = lambda b: sum(v for k, v in _slot_bytes(b, dims).items() if k.startswith("w2"))
    assert mixed == w13(5) + w2(4)


def _slot_bytes(bpw, dims):
    from glq_vllm.moe_shapes import _itemsize, arena_shapes
    import math
    return {k: math.prod(v) * _itemsize(k) for k, v in arena_shapes(1, bpw=bpw, **dims).items()}


# ---- rates per MoE container, read off a layer_bpw map (pure; glq.chat uses these too) ----

def _gated(container, rates, n=3, leaves=("gate_proj", "up_proj", "down_proj")):
    """`rates` = (w13, w2); `leaves` = the stored expert names, gate/up first."""
    *w13_leaves, w2_leaf = leaves
    out = {}
    for e in range(n):
        for leaf in w13_leaves:
            out[f"{container}.{e}.{leaf}"] = rates[0]
        out[f"{container}.{e}.{w2_leaf}"] = rates[1]
    return out


def test_container_rates_groups_expert_keys_by_container_and_leaf():
    from glq_vllm.moe_shapes import container_rates
    lb = {"model.layers.0.self_attn.q_proj": 4,
          **_gated("model.layers.1.mlp.experts", (5, 3), n=2)}
    got = container_rates(lb)
    assert set(got) == {"model.layers.1.mlp.experts"}
    assert got["model.layers.1.mlp.experts"] == {
        "gate_proj": {5: ["0", "1"]}, "up_proj": {5: ["0", "1"]}, "down_proj": {3: ["0", "1"]}}


@pytest.mark.parametrize("leaves,rates", [
    (("gate_proj", "up_proj", "down_proj"), (5, 3)),        # most models
    (("w1", "w3", "w2"), (6, 4)),                          # LFM2-MoE
    (("up_proj", "down_proj"), (4, 6)),                    # NemotronH: not gated
])
def test_projection_rates_read_w13_and_w2_from_every_leaf_spelling(leaves, rates):
    from glq_vllm.moe_shapes import container_rates, moe_projection_rates
    c = "model.layers.1.mlp.experts"
    entries = container_rates(_gated(c, rates, leaves=leaves))[c]
    assert moe_projection_rates(entries) == rates


def test_experts_of_one_projection_at_two_rates_are_refused_naming_both():
    from glq_vllm.moe_shapes import container_rates, moe_projection_rates
    c = "model.layers.1.mlp.experts"
    lb = _gated(c, (5, 3))
    lb[f"{c}.2.down_proj"] = 4
    with pytest.raises(ValueError, match=r"layer X.*w2.*\{3: \['0', '1'\], 4: \['2'\]\}"):
        moe_projection_rates(container_rates(lb)[c], where="layer X")


def test_gate_and_up_at_different_rates_are_refused_as_w13():
    """vLLM stacks gate and up into one w13 buffer, so they cannot differ either."""
    from glq_vllm.moe_shapes import container_rates, moe_projection_rates
    c = "model.layers.1.mlp.experts"
    lb = _gated(c, (5, 3))
    lb.update({f"{c}.{e}.up_proj": 4 for e in range(3)})
    with pytest.raises(ValueError, match=r"w13"):
        moe_projection_rates(container_rates(lb)[c])


def test_leaves_outside_the_expert_names_do_not_count():
    """`<x>.layers.<i>.<leaf>` also parses as a container (`<x>.layers`); it holds no expert
    leaf, so it gives no rates rather than a conflict."""
    from glq_vllm.moe_shapes import container_rates, moe_projection_rates
    lb = {"mtp.layers.0.eh_proj": 4, "mtp.layers.1.eh_proj": 6}
    assert moe_projection_rates(container_rates(lb)["mtp.layers"]) == (None, None)
