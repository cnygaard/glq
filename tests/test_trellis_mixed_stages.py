"""Per-call trellis stages: one run encodes layers at different rates.

A uniform run builds its stage codebooks once (`trellis_rvq_recipe(bpw)`, hung on the primary as
`.rvq_stages`). A mixed map needs each sublayer's own recipe: 2-4 bpw one native stage, 5-8 a K=4
primary plus a K=bpw-4 residual. `trellis_stage_codebooks` returns those stages, reusing the run's
own codebook objects where the K matches and building the others once per K.

The property that matters: a sublayer at rate b in a mixed run is encoded exactly as a uniform-b
run encodes it, given the same W and H. 3inst codebooks are a pure function of K, so this holds;
HYB fits a k-means tlut per codebook and is refused.
"""
import pytest
import torch

from glq.quantize_model import quantize_layer_e8_shell_rht
from glq.trellis import TrellisCodebook, trellis_stage_codebooks
from glq.trellis_recipe import trellis_rvq_recipe


def uniform(bpw, variant="3inst"):
    """A codebook exactly as the driver builds it for a uniform run at `bpw`."""
    cbs = [TrellisCodebook(variant=variant, K=k, device="cpu") for k in trellis_rvq_recipe(bpw)]
    cbs[0].rvq_stages = cbs
    return cbs[0]


def test_the_runs_own_rate_returns_its_own_stages():
    cb = uniform(4)
    assert trellis_stage_codebooks(cb, 4) == [cb]
    cb6 = uniform(6)
    assert trellis_stage_codebooks(cb6, 6) == cb6.rvq_stages


def test_other_rates_reuse_matching_stages_and_cache_the_rest():
    cb = uniform(4)
    s6 = trellis_stage_codebooks(cb, 6)
    assert [s.K for s in s6] == [4, 2] and s6[0] is cb
    assert trellis_stage_codebooks(cb, 6)[1] is s6[1]          # built once per K
    s5 = trellis_stage_codebooks(cb, 5)
    assert [s.K for s in s5] == [4, 1] and s5[0] is cb
    s3 = trellis_stage_codebooks(cb, 3)
    assert [s.K for s in s3] == [3]
    assert all(s.variant == "3inst" for s in s6 + s5 + s3)
    assert cb.rvq_stages == [cb]                               # the run's own recipe is untouched


def test_hyb_refuses_a_rate_it_was_not_built_for():
    pytest.importorskip("scipy", reason="the HYB codebook fits its tlut with scipy's k-means")
    cb = uniform(4, variant="hyb")
    assert trellis_stage_codebooks(cb, 4) == [cb]
    with pytest.raises(ValueError, match="3inst"):
        trellis_stage_codebooks(cb, 5)


@pytest.mark.parametrize("run_bpw,layer_bpw", [(4, 6), (5, 4), (4, 5), (6, 3)])
def test_a_layer_in_a_mixed_run_encodes_as_a_uniform_run_does(run_bpw, layer_bpw):
    torch.manual_seed(run_bpw * 10 + layer_bpw)
    W = torch.randn(32, 64)
    X = torch.randn(256, 64)
    H = X.T @ X / 256
    _, want, m_want = quantize_layer_e8_shell_rht(W, H, uniform(layer_bpw), bpw=layer_bpw)
    run_cb = uniform(run_bpw)
    _, got, m_got = quantize_layer_e8_shell_rht(
        W, H, run_cb, bpw=layer_bpw, trellis_stages=trellis_stage_codebooks(run_cb, layer_bpw))
    assert sorted(got) == sorted(want)
    for k in want:
        assert torch.equal(got[k], want[k]), k
    assert m_got["bpw"] == layer_bpw == m_want["bpw"]
