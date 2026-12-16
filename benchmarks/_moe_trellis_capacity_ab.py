"""A/B of torch.ops.glq.fused_moe_trellis_3inst across two builds of the extension.

Builds a synthetic trellis MoE layer at a real model's MoE shape (random packed bytes, real
shapes and RHT metadata: the kernels decode any bits), runs the op at several batch sizes,
and either saves the outputs (`--save`, run on the old build) or compares them byte for
byte against a saved file (`--compare`, run on the new build). Also times each call with
CUDA events, eager, so the kernel-level change is visible before an end-to-end run.

    python _moe_trellis_capacity_ab.py --save   old.pt      (old tree on PYTHONPATH)
    python _moe_trellis_capacity_ab.py --compare old.pt     (new tree on PYTHONPATH)
"""
from __future__ import annotations

import argparse
import statistics

import torch

# Lightning-30B-A3B (NemotronH): hidden 2688, moe_intermediate 1856, 128 experts, top-6,
# non-gated relu2 (activation id 5), 4 bpw trellis 3INST.
SHAPES = {
    "lightning": dict(hidden=2688, inter=1856, gated=False, experts=128, top_k=6, bpw=4, act=5),
}


def build(shape, seed=0, device="cuda"):
    from glq.hadamard import _block_decompose as _bd
    from glq.quantized_linear import _pack_block_meta as _pbm
    from glq_vllm.moe_shapes import trellis_moe_shapes

    s = SHAPES[shape]
    w13_out = 2 * s["inter"] if s["gated"] else s["inter"]
    g = torch.Generator(device="cpu").manual_seed(seed)
    t = {}
    for name, shp in trellis_moe_shapes(s["experts"], s["hidden"], s["inter"], w13_out,
                                        s["bpw"]).items():
        if "trellis_packed" in name:
            t[name] = torch.randint(-32768, 32767, shp, dtype=torch.int16, generator=g)
        elif name.endswith("SU") or name.endswith("SV"):
            t[name] = torch.randint(0, 2, shp, generator=g).to(torch.float16) * 2 - 1
        elif name.endswith("Wscale"):
            t[name] = torch.rand(shp, generator=g) * 0.02 + 0.01
        else:
            t[name] = torch.zeros(shp, dtype=torch.float32)
        t[name] = t[name].to(device)
    meta = {}
    for pfx, n_pad, m_pad in (("w13", s["hidden"], w13_out), ("w2", s["inter"], s["hidden"])):
        bn, bm = _bd(n_pad), _bd(m_pad)
        meta[pfx] = dict(n_pad=n_pad, m_pad=m_pad,
                         _bn=torch.tensor(bn, dtype=torch.int64),
                         _bm=torch.tensor(bm, dtype=torch.int64),
                         _bnm=_pbm(bn).to(device), _bmm=_pbm(bm).to(device))
    return s, w13_out, t, meta


def call(s, w13_out, w, meta, x, ids, tw):
    m13, m2 = meta["w13"], meta["w2"]
    return torch.ops.glq.fused_moe_trellis_3inst(
        x, ids, tw,
        w["w13_trellis_packed"], w["w13_trellis_packed2"], w["w13_SU"], w["w13_SV"],
        w["w13_Wscale"], w["w13_inv_resid_scale2"],
        w["w2_trellis_packed"], w["w2_trellis_packed2"], w["w2_SU"], w["w2_SV"],
        w["w2_Wscale"], w["w2_inv_resid_scale2"],
        s["hidden"], s["inter"], w13_out,
        m13["n_pad"], m13["m_pad"], m2["n_pad"], m2["m_pad"],
        m13["_bn"], m13["_bm"], m13["_bnm"], m13["_bmm"],
        m2["_bn"], m2["_bm"], m2["_bnm"], m2["_bmm"], s["act"])


def time_us(fn, iters=200, warm=20):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1000.0)
    return statistics.median(ts), min(ts), max(ts)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--save")
    g.add_argument("--compare")
    ap.add_argument("--shape", default="lightning", choices=sorted(SHAPES))
    ap.add_argument("--batches", default="1,2,4,8,16,32")
    a = ap.parse_args()

    import glq
    from glq import inference_kernel as ik
    from glq_vllm.custom_ops import _ensure_registered
    assert ik._try_load_cuda_ext(), "glq CUDA extension did not load"
    _ensure_registered()
    print(f"glq {glq.__version__} from {glq.__file__}")

    s, w13_out, w, meta = build(a.shape)
    gen = torch.Generator(device="cpu").manual_seed(1)
    outs, ok = {}, True
    ref = torch.load(a.compare) if a.compare else None
    for B in [int(b) for b in a.batches.split(",")]:
        x = torch.randn(B, s["hidden"], generator=gen).half().cuda()
        ids = torch.stack([torch.randperm(s["experts"], generator=gen)[:s["top_k"]]
                           for _ in range(B)]).cuda()
        tw = torch.rand(B, s["top_k"], generator=gen).float().cuda()
        y = call(s, w13_out, w, meta, x, ids, tw)
        torch.cuda.synchronize()
        med, lo, hi = time_us(lambda: call(s, w13_out, w, meta, x, ids, tw))
        outs[B] = y.cpu()
        line = f"B={B:3d} op {med:8.1f} us (min {lo:.1f}, max {hi:.1f})"
        if ref is not None:
            same = torch.equal(ref[B], outs[B])
            ok &= same
            line += "  IDENTICAL" if same else (
                f"  DIFFERS max|d|={(ref[B].float() - outs[B].float()).abs().max():.3e}")
        print(line, flush=True)
    if a.save:
        torch.save(outs, a.save)
        print(f"saved {a.save}")
    else:
        print("AB_RESULT", "ALL_IDENTICAL" if ok else "MISMATCH")
        raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
