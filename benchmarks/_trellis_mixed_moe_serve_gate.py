"""Gate B: a mixed-bpw trellis MoE served end to end by vLLM under a captured CUDA graph.

A tiny LFM2-MoE (random weights, 4 layers: 0 dense, 1-3 MoE with 4 experts) is quantized on
the GPU twice: uniform 4 bpw, to learn the linear names, then with a mixed map in which MoE
layer 1 has gate/up (w13) at 5 bpw and down (w2) at 3, and layers 2-3 have both at 6.
`moe_intermediate_size` 64 and hidden 128 keep every MoE projection inside the fused op's
shape gate. The model is random, so the text is noise; what this run checks is how it is
served:

  * vLLM's loaded expert buffers equal the checkpoint, torch.equal (w13 = [gate; up]).
  * Per layer, `glq_bpw`/`glq_w2_bpw`, `has_s2` per projection and `glq_trellis_fused_ok`
    are what the map says.
  * `_apply_trellis` (the eager per-expert loop, which cannot be captured) runs 0 times
    during a B=1 greedy decode. The log must also carry vLLM's graph-capture line; the
    command below greps for it.

    VLLM_ENABLE_V1_MULTIPROCESSING=0 python benchmarks/_trellis_mixed_moe_serve_gate.py \\
        --workdir $N/mixed_moe_gate 2>&1 | tee $N/mixed_moe_gate.log
    grep -c "Graph capturing finished" $N/mixed_moe_gate.log

The tiny quantize uses one 64-token calibration sample (a fixed sentence); quality is not
under test. `VLLM_ENABLE_V1_MULTIPROCESSING=0` keeps the model in this process, so the counter
patch and `apply_model` see the layers that serve.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

TINY = dict(vocab_size=49152, hidden_size=128, intermediate_size=256,
            moe_intermediate_size=64, num_hidden_layers=4, num_attention_heads=2,
            num_key_value_heads=1, num_dense_layers=1, num_experts=4,
            num_experts_per_tok=2, max_position_embeddings=512,
            layer_types=["conv", "conv", "full_attention", "conv"])
CALIB = " ".join(
    ["The river runs past the old mill, and the town grows along its quiet banks."] * 40)
TOKENIZER = "HuggingFaceTB/SmolLM2-135M"
MOE_RATES = {1: (5, 3), 2: (6, 6), 3: (6, 6)}         # layer -> (w13, w2)


def _rate(p):
    """The mixed map: dense layer 0 by merged group, MoE experts per MOE_RATES, attention
    q/k/v at 6 (one merged group), everything else at 4."""
    layer, leaf = int(p.split(".")[2]), p.rsplit(".", 1)[1]
    if layer == 0:
        return {"in_proj": 5, "out_proj": 4, "w1": 4, "w3": 4, "w2": 5}[leaf]
    if ".experts." in p:
        b13, b2 = MOE_RATES[layer]
        return b2 if leaf == "w2" else b13
    if leaf in ("q_proj", "k_proj", "v_proj"):
        return 6
    return 4


def _tensors(d):
    import torch  # noqa: F401
    from safetensors import safe_open
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        with safe_open(f, "pt") as fh:
            for k in fh.keys():
                out[k] = fh.get_tensor(k)
    return out


def _quantize(src, out, bpw):
    from glq import quantize_model as qm
    qm._CALIB_CORPORA["wikitext"] = lambda _n: [("fixed", CALIB)]
    os.environ["GLQ_TRELLIS_VARIANT"] = "3inst"
    os.environ.pop("GLQ_RESUME_BUCKET", None)
    qm.quantize(model_name=src, output_dir=out, bpw=bpw, nsamples=1, seqlen=64,
                device="cuda", workers=1, streaming=True, codebook_type="trellis")
    return out


def build(workdir):
    import torch
    from transformers import AutoTokenizer, Lfm2MoeConfig
    from transformers.models.lfm2_moe import modeling_lfm2_moe as mod

    src = os.path.join(workdir, "src")
    if not os.path.exists(os.path.join(src, "config.json")):
        torch.manual_seed(0)
        cfg = Lfm2MoeConfig(**TINY)
        cfg.architectures = ["Lfm2MoeForCausalLM"]
        mod.Lfm2MoeForCausalLM(cfg).to(torch.bfloat16).save_pretrained(src)
        AutoTokenizer.from_pretrained(TOKENIZER).save_pretrained(src)
    u4 = os.path.join(workdir, "u4")
    if not os.path.exists(os.path.join(u4, "config.json")):
        _quantize(src, u4, 4)
    with open(os.path.join(u4, "config.json")) as f:
        names = sorted(json.load(f)["quantization_config"]["layer_bpw"])
    bmap = {p: _rate(p) for p in names}
    mixed = os.path.join(workdir, "mixed")
    if not os.path.exists(os.path.join(mixed, "config.json")):
        _quantize(src, mixed, bmap)
    with open(os.path.join(mixed, "config.json")) as f:
        got = json.load(f)["quantization_config"]["layer_bpw"]
    assert got == bmap, "config.json layer_bpw is not the map"
    return mixed


def _served_moe(model):
    """Every trellis MoE layer's state, copied to host: run inside the engine."""
    out = {}
    for name, mod in model.named_modules():
        if not getattr(mod, "glq_is_trellis", False) or not hasattr(mod, "glq_w2_bpw"):
            continue
        meta = mod._glq_trellis_moe_meta
        out[name] = {
            "rates": (int(mod.glq_bpw), int(mod.glq_w2_bpw)),
            "has_s2": (bool(meta["w13"]["has_s2"]), bool(meta["w2"]["has_s2"])),
            "fused_ok": bool(mod.glq_trellis_fused_ok),
            "bufs": {n: p.detach().cpu().clone() for n, p in mod.named_parameters()
                     if n.startswith(("w13_", "w2_"))},
        }
    return out


def check_buffers(served, ckpt, n_experts):
    import torch
    bad = []
    by_layer = {}
    for name, s in served.items():
        idx = [int(p) for p in name.split(".") if p.isdigit()]
        by_layer[idx[0]] = (name, s)
    assert sorted(by_layer) == sorted(MOE_RATES), f"served MoE layers {sorted(by_layer)}"
    for li, (b13, b2) in MOE_RATES.items():
        name, s = by_layer[li]
        pre = f"model.layers.{li}.feed_forward.experts"
        print(f"  layer {li} ({name}): rates {s['rates']}  has_s2 {s['has_s2']}  "
              f"fused_ok {s['fused_ok']}", flush=True)
        if s["rates"] != (b13, b2):
            bad.append(f"layer {li} rates {s['rates']} != {(b13, b2)}")
        if s["has_s2"] != (b13 >= 5, b2 >= 5):
            bad.append(f"layer {li} has_s2 {s['has_s2']}")
        if not s["fused_ok"]:
            bad.append(f"layer {li} fused_ok False")

        def g(e, leaf, buf):
            return ckpt[f"{pre}.{e}.{leaf}.{buf}"]
        n_cmp = 0
        for buf in ("trellis_packed", "trellis_packed2", "SU"):
            if f"{pre}.0.w1.{buf}" in ckpt:
                want = torch.stack([torch.cat([g(e, "w1", buf), g(e, "w3", buf)])
                                    for e in range(n_experts)])
                n_cmp += 1
                if not torch.equal(s["bufs"][f"w13_{buf}"], want):
                    bad.append(f"layer {li} w13_{buf} != checkpoint")
            if f"{pre}.0.w2.{buf}" in ckpt:
                want = torch.stack([g(e, "w2", buf) for e in range(n_experts)])
                n_cmp += 1
                if not torch.equal(s["bufs"][f"w2_{buf}"], want):
                    bad.append(f"layer {li} w2_{buf} != checkpoint")
        for pfx, leaf in (("w13", "w1"), ("w2", "w2")):
            n_cmp += 1
            if not torch.equal(s["bufs"][f"{pfx}_SV"], g(0, leaf, "SV")):
                bad.append(f"layer {li} {pfx}_SV != checkpoint")
            for buf in ("Wscale", "inv_resid_scale2"):
                if f"{pre}.0.{leaf}.{buf}" in ckpt:
                    n_cmp += 1
                    want = torch.stack([g(e, leaf, buf).reshape(()) for e in range(n_experts)])
                    if not torch.equal(s["bufs"][f"{pfx}_{buf}"], want):
                        bad.append(f"layer {li} {pfx}_{buf} != checkpoint")
        print(f"    {n_cmp} buffers compared with torch.equal", flush=True)
    return bad


def main(workdir):
    import torch
    from vllm import LLM, SamplingParams
    from glq_vllm.fused_moe_method import GLQFusedMoEMethod

    print(f"GPU {torch.cuda.get_device_name(0)}", flush=True)
    mixed = build(workdir)
    with open(os.path.join(mixed, "config.json")) as f:
        q = json.load(f)["quantization_config"]
    print(f"mixed checkpoint {mixed}: bpw {q['bpw']} (mean), rates "
          f"{sorted(set(q['layer_bpw'].values()))}", flush=True)

    calls = {"n": 0}
    orig = GLQFusedMoEMethod._apply_trellis

    def counted(self, *a, **k):
        calls["n"] += 1
        return orig(self, *a, **k)
    GLQFusedMoEMethod._apply_trellis = counted

    llm = LLM(model=mixed, quantization="glq", enforce_eager=False, max_model_len=256,
              gpu_memory_utilization=0.30, max_num_seqs=4, dtype="float16")
    print("=== engine up", flush=True)

    served = llm.apply_model(_served_moe)
    served = served[0] if isinstance(served, list) else served
    bad = check_buffers(served, _tensors(mixed), TINY["num_experts"])

    sp = SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True)
    llm.generate(["The river"], SamplingParams(temperature=0.0, max_tokens=4))  # warm
    calls["n"] = 0
    a = llm.generate(["The river runs past"], sp)[0].outputs[0].token_ids
    b = llm.generate(["The river runs past"], sp)[0].outputs[0].token_ids
    print(f"B=1 greedy decode: {len(a)} tokens; _apply_trellis entries {calls['n']}; "
          f"repeat identical {list(a) == list(b)}", flush=True)
    if calls["n"]:
        bad.append(f"eager loop entered {calls['n']}x during a B=1 decode")
    if list(a) != list(b):
        bad.append("two greedy runs differ")

    print("VERDICT:", "PASS" if not bad else "FAIL")
    for x in bad:
        print("  -", x)
    return 0 if not bad else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", required=True)
    args = ap.parse_args()
    os.makedirs(args.workdir, exist_ok=True)
    sys.exit(main(args.workdir))
