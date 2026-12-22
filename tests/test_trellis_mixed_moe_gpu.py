"""A mixed-rate trellis MoE layer through the fused CUDA op: gate/up (w13) and down (w2) at
their own rates, as a mixed `layer_bpw` map registers them.

The op reads each projection's stage-1 rate and stage-2 presence off its own buffer shapes
and launches the grouped kernel once per stage per projection, so the mechanism is visible
in the launches: a 5/3 layer must run `glq_trellis_matmul_kernel<R, true, true>` at R = 4 and
1 (w13's two stages) and R = 3 (w2), and nothing else. The layer is built the way vLLM builds
it (`create_weights` from a real config with a `layer_bpw` map), with random-but-valid 3INST
bytes: the decode is arithmetic, so any int16 pattern is a legal pack.

Needs a GPU, the glq CUDA extension and vLLM.
"""
from __future__ import annotations

import collections
import re
import types

import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
pytest.importorskip("vllm.model_executor.layers.fused_moe", reason="no installed vllm")

HIDDEN, INTER, E, TOP_K = 256, 128, 8, 2     # fused-op legal: m_pad % 32, n_pad % 64
PREFIX = "model.layers.1.mlp.experts"
PAIRS = [(5, 3), (4, 6), (6, 6), (2, 8)]
_GROUPED = re.compile(r"glq_trellis_matmul_kernel<(\d+)u?, true, true>")


def _stages(b):
    from glq.trellis import trellis_rvq_recipe
    return trellis_rvq_recipe(b)


def _ext_ok():
    from glq import inference_kernel as ik
    from glq_vllm.custom_ops import _ensure_registered
    ok = bool(ik._try_load_cuda_ext())
    _ensure_registered()
    return ok and hasattr(torch.ops, "glq") and hasattr(torch.ops.glq, "fused_moe_trellis_3inst")


def _cfg(b13, b2):
    from glq_vllm.config import GLQvLLMConfig
    lb = {"model.layers.0.self_attn.q_proj": 4}
    for e in range(E):
        lb.update({f"{PREFIX}.{e}.gate_proj": b13, f"{PREFIX}.{e}.up_proj": b13,
                   f"{PREFIX}.{e}.down_proj": b2})
    return GLQvLLMConfig(bpw=4.5, layer_bpw=lb, codebook="trellis", variant="3inst",
                         trellis_layout="kernel")


def _build(b13, b2, seed=0):
    from glq_vllm.fused_moe_method import GLQFusedMoEMethod
    m = GLQFusedMoEMethod.__new__(GLQFusedMoEMethod)
    m.codebook_type, m.quant_config, m.prefix = "trellis", _cfg(b13, b2), PREFIX
    m.moe = types.SimpleNamespace(is_act_and_mul=True, experts_per_token=TOP_K)
    layer = torch.nn.Module()
    m.create_weights(layer, E, HIDDEN, INTER, torch.float16)
    layer.activation = "silu"
    g = torch.Generator(device="cpu").manual_seed(seed)
    for pfx, b in (("w13", b13), ("w2", b2)):
        for name in (f"{pfx}_trellis_packed", f"{pfx}_trellis_packed2"):
            buf = getattr(layer, name)
            if buf.numel() > E:                      # a real stage, not the (E, 1, 1) sentinel
                buf.data.copy_(torch.randint(-32768, 32767, buf.shape, generator=g,
                                             dtype=torch.int16))
        for name in (f"{pfx}_SU", f"{pfx}_SV"):
            buf = getattr(layer, name)
            buf.data.copy_((torch.randint(0, 2, buf.shape, generator=g) * 2 - 1).half())
        getattr(layer, f"{pfx}_Wscale").data.copy_(
            0.01 + 0.002 * torch.arange(E, dtype=torch.float32))
        if len(_stages(b)) > 1:
            getattr(layer, f"{pfx}_inv_resid_scale2").data.copy_(
                0.2 + 0.01 * torch.arange(E, dtype=torch.float32))
    for p in layer.parameters():
        p.data = p.data.cuda()
    m._process_trellis(layer)
    return m, layer


def _inputs(n_tokens=4, seed=1):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.randn(n_tokens, HIDDEN, generator=g) * 0.1).half().cuda()
    ids = torch.stack([torch.randperm(E, generator=g)[:TOP_K] for _ in range(n_tokens)])
    w = torch.rand(n_tokens, TOP_K, generator=g)
    return x, ids.to(torch.int64).cuda(), (w / w.sum(1, keepdim=True)).cuda()


def _grouped_launches(fn):
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    names = [e.name for e in prof.events() if "glq_trellis_matmul_kernel" in e.name]
    return collections.Counter(int(m.group(1)) for n in names
                               if (m := _GROUPED.search(n))), sorted(set(names))


@pytest.fixture(autouse=True)
def _no_arena(monkeypatch):
    monkeypatch.delenv("GLQ_MOE_EXPERT_CACHE", raising=False)
    monkeypatch.delenv("GLQ_MOE_FORCE_FALLBACK", raising=False)


def test_the_fused_op_is_available():
    """A missing op would make every test below silently take the eager loop."""
    assert _ext_ok(), "glq CUDA extension or fused_moe_trellis_3inst missing"


@pytest.mark.parametrize("b13,b2", PAIRS)
def test_each_projection_is_registered_and_checked_at_its_own_rate(b13, b2):
    _, layer = _build(b13, b2)
    assert (layer.glq_bpw, layer.glq_w2_bpw) == (b13, b2)
    meta = layer._glq_trellis_moe_meta
    assert meta["w13"]["has_s2"] == (len(_stages(b13)) > 1)
    assert meta["w2"]["has_s2"] == (len(_stages(b2)) > 1)
    assert layer.glq_trellis_fused_ok is True


@pytest.mark.parametrize("b13,b2", PAIRS)
def test_the_grouped_kernel_runs_once_per_stage_at_each_projections_rate(b13, b2):
    """★ The mechanism: the launches ARE the per-projection stage ladders."""
    if not _ext_ok():
        pytest.skip("extension unavailable")
    m, layer = _build(b13, b2)
    x, ids, w = _inputs()
    m.apply(layer, x, w, ids)                       # warm: first call may build lazily
    got, names = _grouped_launches(lambda: m.apply(layer, x, w, ids))
    want = collections.Counter(_stages(b13)) + collections.Counter(_stages(b2))
    print(f"\n({b13},{b2}) grouped launches {dict(got)}; kernel names {names}")
    assert got == want, (f"({b13},{b2}): launched R {dict(got)}, the stage ladders give "
                         f"{dict(want)}. Kernel names seen: {names}")


@pytest.mark.parametrize("b13,b2", PAIRS)
def test_fused_matches_the_eager_loop_and_is_deterministic(b13, b2):
    if not _ext_ok():
        pytest.skip("extension unavailable")
    m, layer = _build(b13, b2)
    x, ids, w = _inputs()
    fused = m.apply(layer, x, w, ids)
    loop = m._apply_trellis(layer, x, w, ids)
    d = (fused.float() - loop.float()).abs().max().item()
    print(f"\n({b13},{b2}) fused vs loop max|d| {d:.3e}")
    assert torch.isfinite(fused).all()
    assert torch.allclose(fused.float(), loop.float(), rtol=2e-2, atol=2e-2), d
    assert torch.equal(fused, m.apply(layer, x, w, ids)), "repeated calls differ"


@pytest.mark.parametrize("b13,b2", PAIRS)
def test_every_residual_stage_reaches_the_output(b13, b2):
    """A control on the stage-2 path: dropping one projection's residual scale must move the
    output, or that projection's stage 2 is not being decoded."""
    if not _ext_ok():
        pytest.skip("extension unavailable")
    m, layer = _build(b13, b2)
    x, ids, w = _inputs()
    ref = m.apply(layer, x, w, ids)
    for pfx, b in (("w13", b13), ("w2", b2)):
        if len(_stages(b)) == 1:
            continue
        irs = getattr(layer, f"{pfx}_inv_resid_scale2")
        keep = irs.data.clone()
        irs.data.zero_()
        moved = m.apply(layer, x, w, ids)
        irs.data.copy_(keep)
        assert not torch.equal(ref, moved), f"({b13},{b2}) {pfx}: stage 2 never reached output"


@pytest.mark.parametrize("b13,b2", PAIRS)
def test_a_captured_graph_replays_the_eager_result(b13, b2):
    if not _ext_ok():
        pytest.skip("extension unavailable")
    m, layer = _build(b13, b2)
    x, ids, w = _inputs(n_tokens=1)
    eager = m.apply(layer, x, w, ids)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            m.apply(layer, x, w, ids)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = m.apply(layer, x, w, ids)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)


def test_the_arena_serves_a_mixed_layer_exactly(monkeypatch, capsys):
    """5/3 through the method's own arena path, priced at its own rates, against the same
    layer with no arena: byte-identical. Then a corrupted w13 stage-2 slot must move the
    output, so the arena's stage-2 buffer is the one read."""
    if not _ext_ok():
        pytest.skip("extension unavailable")
    from glq_vllm.fused_moe_method import GLQFusedMoEMethod
    from glq_vllm.moe_shapes import bytes_per_slot

    x, ids, w = _inputs(n_tokens=2)
    m0, l0 = _build(5, 3)
    off = m0.apply(l0, x, w, ids)

    def _offloaded(layer):
        layer.glq_offload_gib, layer.glq_offload_params = 8.0, None
    monkeypatch.setattr(GLQFusedMoEMethod, "_record_offload_facts", staticmethod(_offloaded))
    monkeypatch.setenv("GLQ_MOE_EXPERT_CACHE", "0.01")
    m1, l1 = _build(5, 3)
    line = next(ln for ln in capsys.readouterr().out.splitlines() if "MiB/slot" in ln)
    per = bytes_per_slot(hidden_size=HIDDEN, inter=INTER, w13_out=2 * INTER, bpw=5, w2_bpw=3)
    assert f"{per / 1024**2:.3f} MiB/slot" in line, line
    arena = m1._try_build_arena(l1)
    assert arena is not None
    on = m1.apply(l1, x, w, ids)
    assert arena.state.fills > 0, "the arena served the step without filling anything"
    assert torch.equal(off, on)

    slot = int(arena.state.residency[int(ids[0, 0])])
    assert 0 <= slot < arena.n_slots, slot
    arena.buffers["w13_trellis_packed2"][slot] += 1      # a resident expert: a hit, no refill
    assert not torch.equal(off, m1.apply(l1, x, w, ids)), (
        "corrupting the arena's w13 stage-2 did not move the output")
