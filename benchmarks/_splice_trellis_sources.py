"""Splice two uniform trellis checkpoints into a TEST-ONLY mixed-rate one, for a serving check.

Every quantized sublayer (one `layer_bpw` key) is taken WHOLE from one source: its packed
stage(s), SU, SV, Wscale and residual scale all come from the same run, so the tensors are
self-consistent and the vLLM loader, the stage checks, the fused op and the arena see a real
mixed layout at full scale. This is NOT a mixed-bpw quantization: a real mixed run calibrates
each layer on the quantized outputs of the layers before it at THEIR rates, and a splice does
not. So the output is for serving tests only (load, footprint, decode speed, arena sizing),
is never uploaded, and no quality number is ever read off it.

The map ("moe-alternate"):
  * routed experts: even layers gate/up (w13) at the HIGH rate and down (w2) at the LOW rate,
    odd layers the other way round, so both projections cross the stage boundary;
  * self-attention q/k/v/o at HIGH (q/k/v are one merged group, so they stay tied);
  * everything else (the dense shared MLP) at LOW.
The non-quantized tensors (embeddings, norms, routers) must be identical in both sources, as
they are when both were quantized from the same base; the splice checks that.

    python benchmarks/_splice_trellis_sources.py --low <4bpw dir> --high <5bpw dir> --out <dir>

Prints the bytes the splice adds over the LOW source (read from the safetensors headers), so
run_model's --expect-gib can be the LOW source's measured load plus that.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from collections import defaultdict

_ITEMSIZE = {"BOOL": 1, "U8": 1, "I8": 1, "I16": 2, "F16": 2, "BF16": 2, "I32": 4, "F32": 4,
             "I64": 8, "F64": 8}


def _index(d):
    """{tensor key: shard file name} from the index, or the single model file."""
    idx = os.path.join(d, "model.safetensors.index.json")
    if os.path.exists(idx):
        with open(idx) as f:
            return json.load(f)["weight_map"]
    from safetensors import safe_open
    with safe_open(os.path.join(d, "model.safetensors"), "pt") as fh:
        return {k: "model.safetensors" for k in fh.keys()}


def splice_map(names, low, high):
    """The "moe-alternate" map over the `layer_bpw` keys `names`."""
    out = {}
    for p in names:
        parts = p.split(".")
        if "layers" not in parts:                     # outside the decoder stack
            out[p] = low
            continue
        layer = int(parts[parts.index("layers") + 1])
        if ".experts." in p:
            w13 = parts[-1] in ("gate_proj", "up_proj", "w1", "w3")
            out[p] = high if w13 == (layer % 2 == 0) else low
        elif ".self_attn." in p:
            out[p] = high
        else:
            out[p] = low
    return out


class _Src:
    """One checkpoint directory: lazily opened shards, header-only shapes."""

    def __init__(self, d):
        self.d, self.idx, self._h = d, _index(d), {}

    def _open(self, key):
        from safetensors import safe_open
        shard = self.idx[key]
        if shard not in self._h:
            self._h[shard] = safe_open(os.path.join(self.d, shard), "pt")
        return self._h[shard]

    def tensor(self, key):
        return self._open(key).get_tensor(key)

    def shape_bytes(self, key):
        sl = self._open(key).get_slice(key)
        shape = sl.get_shape()
        return shape, math.prod(shape) * _ITEMSIZE[sl.get_dtype()]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--low", required=True)
    ap.add_argument("--high", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    import torch
    from safetensors.torch import save_file

    if os.path.exists(args.out):
        sys.exit(f"refusing: {args.out} exists")
    cfg = {}
    for tag, d in (("low", args.low), ("high", args.high)):
        with open(os.path.join(d, "config.json")) as f:
            cfg[tag] = json.load(f)
    ql, qh = cfg["low"]["quantization_config"], cfg["high"]["quantization_config"]
    for k in ("codebook", "variant", "trellis_layout"):
        if ql.get(k) != qh.get(k):
            sys.exit(f"sources differ in {k}: {ql.get(k)} vs {qh.get(k)}")
    if set(ql["layer_bpw"]) != set(qh["layer_bpw"]):
        sys.exit("sources quantized different sublayers")
    rl, rh = set(ql["layer_bpw"].values()), set(qh["layer_bpw"].values())
    if len(rl) != 1 or len(rh) != 1:
        sys.exit(f"sources must be uniform; rates {rl} and {rh}")
    low, high = rl.pop(), rh.pop()
    names = set(ql["layer_bpw"])
    bmap = splice_map(sorted(names), low, high)
    L, H = _Src(args.low), _Src(args.high)

    def prefix_of(key):
        p = key.rsplit(".", 1)[0]
        return p if p in names else None

    keys = {"low": defaultdict(list), "high": defaultdict(list)}
    for tag, src in (("low", L), ("high", H)):
        for k in src.idx:
            keys[tag][prefix_of(k)].append(k)
    if sorted(keys["low"][None]) != sorted(keys["high"][None]):
        sys.exit("the sources' non-quantized tensor sets differ")

    # Each output shard follows a LOW shard; a sublayer swapped to HIGH lands, with its extra
    # stage, in the first LOW shard that held it.
    by_shard = defaultdict(list)
    for k, shard in L.idx.items():
        by_shard[shard].append(k)
    os.makedirs(args.out)
    weight_map, placed, n_checked = {}, set(), 0
    for shard in sorted(by_shard):
        out = {}
        for k in sorted(by_shard[shard]):
            p = prefix_of(k)
            if p is None:
                t = L.tensor(k)
                if not torch.equal(t, H.tensor(k)):
                    sys.exit(f"non-quantized tensor {k} differs between the sources")
                n_checked += 1
                out[k] = t
            elif bmap[p] == low:
                out[k] = L.tensor(k)
            elif p not in placed:
                placed.add(p)
                for kh in keys["high"][p]:
                    out[kh] = H.tensor(kh)
        save_file(out, os.path.join(args.out, shard), metadata={"format": "pt"})
        weight_map.update({k: shard for k in out})
        print(f"  {shard}: {len(out)} tensors", flush=True)
    assert placed == {p for p, r in bmap.items() if r == high}

    delta, n = 0, {}
    for p in names:
        if bmap[p] == high:
            delta += sum(H.shape_bytes(k)[1] for k in keys["high"][p])
            delta -= sum(L.shape_bytes(k)[1] for k in keys["low"][p])
        n[p] = L.shape_bytes(f"{p}.SU")[0][0] * L.shape_bytes(f"{p}.SV")[0][0]
    mean = round(sum(bmap[p] * n[p] for p in names) / sum(n.values()), 2)

    with open(os.path.join(args.out, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f, indent=2)
    c = cfg["low"]
    c["quantization_config"].update(layer_bpw=bmap, bpw=mean)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(c, f, indent=2)
    qc_path = os.path.join(args.low, "quantize_config.json")
    if os.path.exists(qc_path):
        with open(qc_path) as f:
            qc = json.load(f)
        qc.update(bpw=mean, spliced_test_only=True, spliced_from=[args.low, args.high])
        if "layer_bpw" in qc:
            qc["layer_bpw"] = bmap
        with open(os.path.join(args.out, "quantize_config.json"), "w") as f:
            json.dump(qc, f, indent=2)
    skip = {"config.json", "quantize_config.json", "model.safetensors.index.json", "README.md",
            "layer_metrics.json", "bpw_allocation.json"}
    for fn in os.listdir(args.low):
        src = os.path.join(args.low, fn)
        if (os.path.isfile(src) and fn not in skip and not fn.endswith(".safetensors")
                and not fn.endswith(".log")):
            shutil.copy2(src, os.path.join(args.out, fn))
    with open(os.path.join(args.out, "README.md"), "w") as f:
        f.write("TEST ONLY: spliced from two uniform trellis checkpoints for a vLLM serving "
                "check. Not a mixed-bpw quantization. Do not upload; no quality numbers.\n")

    share = defaultdict(int)
    for p in names:
        share[bmap[p]] += n[p]
    tot = sum(share.values())
    print(f"SPLICE_DONE {args.out}")
    print("  params at each rate: "
          + ", ".join(f"{r} bpw {100 * v / tot:.1f}%" for r, v in sorted(share.items())))
    print(f"  bpw (parameter-weighted mean) {mean}")
    print(f"  non-quantized tensors checked identical: {n_checked}")
    print(f"  bytes added over the LOW source: {delta:,} = {delta / 1024**3:.3f} GiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
