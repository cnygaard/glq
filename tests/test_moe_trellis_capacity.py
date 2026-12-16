"""The fused trellis MoE sizes its expert-grouped buffers by the routings, not the experts.

`torch.ops.glq.fused_moe_trellis_3inst` sorts each step's routings by expert and pads every
expert's run to GLQ_MOE_GROUP_TILE (16) rows, so the grouped buffer needs a static,
host-known capacity (it runs inside a CUDA graph). The bound was `R + E * 16` (R = tokens ×
top_k, E = experts): at decode that is all experts' worth of padding. For Lightning at B=1
(E=128, top-6) it came to 2,056 rows for 6 routings, and the gather, both grouped RHTs, the
activation, the fp32→fp16 copies and the matmul grid all ran over every one of them.

Only experts that received a routing are padded, and at most min(R, E) can, so
`R + min(R, E) * 15` is just as static and holds every step. The per-row arithmetic does
not depend on the capacity (pad tiles return early; each row's RHT, activation and reduce
read only that row), so the output must not change by a single bit.

Needs a GPU and the glq CUDA extension.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from tests.test_expert_arena_exactness import (HIDDEN, INTER, W13_OUT,  # noqa: E402
                                               _build_layer, _call, _ext_available)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

TILE = 16


def _routing(n_tokens, top_k, n_experts, *, distinct):
    """Top-k ids per token. `distinct` puts every routing of the step on its own expert,
    which is the most padding the grouping can ever need (one 16-row run per routing)."""
    if distinct:
        perm = torch.randperm(n_experts, device="cuda")[:n_tokens * top_k]
        return perm.view(n_tokens, top_k)
    return torch.stack([torch.randperm(n_experts, device="cuda")[:top_k]
                        for _ in range(n_tokens)])


def _peak_bytes(fn):
    """Bytes allocated above the starting point while `fn` runs (the op's own buffers)."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - base, out


def test_the_grouped_buffers_scale_with_the_routings_not_the_expert_count():
    """B=1, top-2, 128 experts: 2 routings. The old bound allocated 2,056 grouped rows,
    the new one 32. Measured as the op's peak allocation, so it asserts the buffers
    actually shrank rather than that some number in the source changed."""
    if not _ext_available():
        pytest.skip("extension unavailable")
    n_experts, top_k = 128, 2
    torch.manual_seed(3)
    w, meta = _build_layer(n_experts=n_experts)
    x = torch.randn(1, HIDDEN, device="cuda", dtype=torch.float16)
    ids = _routing(1, top_k, n_experts, distinct=False)
    tw = torch.rand(1, top_k, device="cuda")
    _call(w, meta, x, ids, tw)                       # warm up outside the measurement

    peak, _ = _peak_bytes(lambda: _call(w, meta, x, ids, tw))

    # Bytes per grouped row: x_grouped, y_rht_w13 (fp32), h_w13, h_act, h_rht (fp32),
    # h_rht_half, y_rht_w2 (fp32), expert_out, plus m_indices and sorted_tk.
    per_row = (2 * HIDDEN + 4 * W13_OUT + 2 * W13_OUT + 2 * INTER + 4 * INTER + 2 * INTER
               + 4 * HIDDEN + 2 * HIDDEN + 8)
    R = top_k
    old_rows = (R + n_experts * TILE + 7) // 8 * 8                  # 2,056
    new_rows = (R + min(R, n_experts) * (TILE - 1) + 7) // 8 * 8    # 32
    assert peak < per_row * old_rows // 4, (
        f"the op allocated {peak:,} B at B=1 with {n_experts} experts — the grouped buffers "
        f"are still sized for every expert ({old_rows} rows ≈ {per_row * old_rows:,} B), "
        f"not for the {R} routings")
    # Per-token buffers, the per-expert counters and allocator rounding sit on top.
    assert peak <= per_row * new_rows + 64 * 1024, (
        f"peak {peak:,} B exceeds the {new_rows}-row capacity "
        f"({per_row * new_rows:,} B) by more than the per-token slack")


@pytest.mark.parametrize("n_tokens,top_k,n_experts", [
    (8, 2, 16),     # R == E: every expert used once — capacity is exactly R * 16
    (3, 4, 16),     # R < E, all distinct
    (32, 2, 16),    # R > E: the min(R, E) side of the bound
])
def test_a_batch_matches_its_tokens_run_one_at_a_time(n_tokens, top_k, n_experts):
    """★ The guard on the bound. Every row's arithmetic is independent of the other rows in
    the step, so a batch must equal its tokens run alone, byte for byte. A capacity that is
    too small would drop or overwrite routings in the batch and break this, and the
    all-distinct routing is the most padding a step can need."""
    if not _ext_available():
        pytest.skip("extension unavailable")
    torch.manual_seed(5)
    w, meta = _build_layer(n_experts=n_experts)
    distinct = n_tokens * top_k <= n_experts
    x = torch.randn(n_tokens, HIDDEN, device="cuda", dtype=torch.float16)
    ids = _routing(n_tokens, top_k, n_experts, distinct=distinct)
    tw = torch.rand(n_tokens, top_k, device="cuda")

    batch = _call(w, meta, x, ids, tw)
    alone = torch.cat([_call(w, meta, x[i:i + 1], ids[i:i + 1], tw[i:i + 1])
                       for i in range(n_tokens)])
    assert torch.isfinite(batch.float()).all()
    assert torch.equal(batch, alone), (
        f"batch of {n_tokens} differs from its tokens run alone: max|delta| = "
        f"{(batch.float() - alone.float()).abs().max().item():.3e}")
