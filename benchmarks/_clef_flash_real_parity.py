"""Cloudflare/clef-flash: GLQ's layer-by-layer calibration forward against the model's own forward,
on the REAL first layers of its Qwen3.5-9B text tower (bf16 checkpoint).

clef-flash is `Qwen3_5ForConditionalGeneration` plus a joint schema head that vLLM loads from
`joint_head.safetensors`. GLQ quantizes the text tower only, with the existing Qwen3.5 profile. Its
layers are hybrid: per 4 layers, 3 Gated DeltaNet (linear-attention) blocks and 1 full-attention
block, with mRoPE (`Qwen3_5TextRotaryEmbedding` always expands to 3 position grids). That makes
the real-layer gate mandatory (quantize-new-model skill, step 3). With the default 8 layers:
0-2 and 4-6 linear attention, 3 and 7 full attention.

Both paths run the same loaded layers:
  reference  `Qwen3_5TextModel.forward` on the text config truncated to the first --layers layers;
  GLQ        the quantizer's own `_build_forward_kwargs` + `_calibration_layer_forward`, with the
             config, rotary and calibration ids `quantize()` hands them, chained from the
             embedding as `quantize()` chains it, with no quantization in between.
Each layer's output is compared with the reference output of that layer.

Adapted from `_kolibri11_real_parity.py` (feat/kolibri-1-1). One difference that matters: a
Qwen3.5 decoder layer returns a tensor, not a tuple, so the hook must not take `out[0]` (that
would be batch row 0).

  python benchmarks/_clef_flash_real_parity.py --layers 8 --nsamples 2 --dtype float32
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.nn as nn


def _first(out):
    return out[0] if isinstance(out, tuple) else out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="Cloudflare/clef-flash")
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--nsamples", type=int, default=2)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--dtype", default="float32", choices=("float32", "bfloat16"))
    ap.add_argument("--corpus", default=None,
                    help="calibration corpus (default: the quantizer's default)")
    ap.add_argument("--tol", type=float, default=None,
                    help="max relative output error per layer (default 1e-4 fp32, 2e-2 bf16)")
    ap.add_argument("--out", default=None, help="write the per-layer table as JSON here")
    a = ap.parse_args()
    tol = a.tol if a.tol is not None else (1e-4 if a.dtype == "float32" else 2e-2)

    import glq
    import glq.quantize_model as qm
    import transformers
    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.qwen3_5 import modeling_qwen3_5 as m

    dev, dtype, N = "cuda", getattr(torch, a.dtype), a.layers
    print(f"glq {glq.__version__} ({glq.__file__}), transformers {transformers.__version__}, "
          f"torch {torch.__version__}, {torch.cuda.get_device_name()}")
    t0 = time.perf_counter()
    snap = qm._download_snapshot(a.model)
    with open(os.path.join(snap, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    shard_paths = {s: os.path.join(snap, s) for s in set(weight_map.values())}
    full = AutoConfig.from_pretrained(snap)
    arch = full.architectures[0]
    profile = qm._MODEL_PROFILES[arch]
    is_mm = qm._is_multimodal_text(arch, profile)
    # As `quantize()` does: the meta model built from the full config is what gives the config
    # its attention implementation (in place), and is where the rotary class is discovered.
    with torch.device("meta"):
        meta_full = qm._meta_model_from_config(full, dtype=dtype, multimodal=is_mm)
    keep_fp32 = qm._keep_fp32_names(profile, meta_full)
    rotary_cls = qm._discover_rotary_cls(meta_full, profile)
    del meta_full
    block = qm._fp8_block_size(full)
    text_full = qm._text_config(full, is_mm)
    td = text_full.to_dict()
    td.update(num_hidden_layers=N, layer_types=td["layer_types"][:N])
    cfg = type(text_full).from_dict(td)
    sd_prefix = profile["sd_prefix"]
    corpus = a.corpus or qm.DEFAULT_CALIB_CORPUS
    print(f"snapshot {snap}\narch {arch} (multimodal text: {is_mm}), FP8 block {block}, first {N} "
          f"layers {cfg.layer_types}, {a.nsamples} x {a.seqlen} tokens of {corpus}, {a.dtype}")
    print(f"rotary class for GLQ: {rotary_cls}; mRoPE position ids: "
          f"{qm._uses_mrope(full, profile)}; skip_linears {profile.get('skip_linears')}")

    # ---- the quantizer's streaming load, layer by layer ----------------------------------
    with torch.device("meta"):
        model = m.Qwen3_5TextModel(cfg)
    print(f"attention implementation: quantize's text config {text_full._attn_implementation}, "
          f"reference model {cfg._attn_implementation}")
    if text_full._attn_implementation != cfg._attn_implementation:
        raise SystemExit("the two configs disagree on the attention implementation")
    for i in range(N):
        st = qm._load_layer_state(weight_map, shard_paths, i, sd_prefix, fp8_block_size=block)
        st = qm._convert_layer_state(st, profile)
        with torch.device("meta"):
            layer = m.Qwen3_5DecoderLayer(cfg, i)
        inc = layer.load_state_dict(st, strict=False, assign=True)
        qm._assert_load_coverage(i, inc, n_loaded=len(st), module=layer)
        qm._fill_bulk_from_shards(layer, weight_map, shard_paths, i, sd_prefix, dtype)
        qm._materialize_meta_params(layer, dtype)
        qm._move_layer_keeping_bulk_on_cpu(layer, dev, dtype, keep_fp32=keep_fp32)
        layer.eval()
        model.layers[i] = layer
        del st
    ew = qm._load_tensor_from_shards(weight_map, shard_paths,
                                     qm._streaming_embed_key(weight_map, profile))
    # Run the embedding in the run dtype on both paths (the Kolibri-1.1 lesson: a bf16
    # embedding makes the reference's first RMSNorm and its cos/sin bf16 in an fp32 run).
    print(f"embedding stored as {ew.dtype}, both paths run it as {dtype}")
    model.embed_tokens = nn.Embedding(ew.shape[0], ew.shape[1], _weight=ew.to(dtype)).to(dev)
    model.norm = m.Qwen3_5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps).to(dev, dtype)
    model.rotary_emb = m.Qwen3_5TextRotaryEmbedding(config=cfg).to(dev)
    model.eval()
    t_load = time.perf_counter() - t0
    fp32 = sorted({n.split(".")[-1] for n, t in model.layers.named_parameters()
                   if t.dtype == torch.float32})
    print(f"loaded in {t_load:.0f}s; keep_fp32 {keep_fp32}; fp32 params {fp32}; "
          f"GPU {torch.cuda.memory_allocated() / 2**30:.1f} GiB")

    tok = AutoTokenizer.from_pretrained(snap)
    ids, counts = qm._load_calib_ids(corpus, tok, a.nsamples, a.seqlen)
    print(f"calibration chunks: {counts}")

    # ---- reference: the model's own forward, one sample at a time -------------------------
    refs = []
    for s in range(ids.shape[0]):
        seen = {}

        def hook(i):
            def f(_mod, args, kwargs, out):
                h = args[0] if args else kwargs["hidden_states"]
                if s == 0 and i == 0:
                    cos = kwargs["position_embeddings"][0]
                    print(f"reference layer 0 input {h.dtype}, cos/sin {cos.dtype} "
                          f"{tuple(cos.shape)}, layer position_ids "
                          f"{tuple(kwargs['position_ids'].shape) if kwargs.get('position_ids') is not None else None}, "
                          f"mask {type(kwargs.get('attention_mask')).__name__}")
                seen[i] = (h.detach().float().cpu(), _first(out).detach().float().cpu())
            return f

        hs = [L.register_forward_hook(hook(i), with_kwargs=True)
              for i, L in enumerate(model.layers)]
        with torch.no_grad():
            model(input_ids=ids[s:s + 1].to(dev), use_cache=False)
        for h in hs:
            h.remove()
        refs.append(seen)

    # ---- GLQ: the quantizer's calibration path, chained from the embedding ----------------
    rot = rotary_cls(config=text_full).to(dev)
    xlayer = qm._make_cross_layer_state(profile, full)
    hidden = torch.cat([model.embed_tokens(ids[s:s + 1].to(dev))
                        for s in range(ids.shape[0])], dim=0).to(dtype)
    rows, ok = [], True
    for li in range(N):
        outs, din, dout, scale = [], 0.0, 0.0, 0.0
        for s in range(ids.shape[0]):
            h = hidden[s:s + 1]
            kw = qm._build_forward_kwargs(profile, h, rot, layer_idx=li, cfg=full,
                                          sample_idx=s, calib_ids=ids, xlayer=xlayer)
            if li == 0 and s == 0:
                cos = kw["position_embeddings"][0]
                print(f"GLQ layer 0 kwargs {sorted(kw)}; position_ids "
                      f"{tuple(kw['position_ids'].shape)}; cos/sin {cos.dtype} {tuple(cos.shape)}")
            with torch.no_grad():
                out = qm._calibration_layer_forward(model.layers[li], h, kw, xlayer, li, s)
            r_in, r_out = refs[s][li]
            din = max(din, (h.float().cpu() - r_in).abs().max().item())
            dout = max(dout, (out.float().cpu() - r_out).abs().max().item())
            scale = max(scale, r_out.abs().max().item())
            outs.append(out)
        hidden = torch.cat(outs, dim=0)
        rel = dout / scale if scale else float("inf")
        good = rel <= tol
        ok &= good
        rows.append({"layer": li, "role": cfg.layer_types[li], "max_abs_in": din,
                     "max_abs_out": dout, "ref_max": scale, "rel_out": rel, "pass": good})
        print(f"  layer {li:2d}  {cfg.layer_types[li]:<18s} |d_in| {din:.3e}  |d_out| {dout:.3e}"
              f"  rel {rel:.3e}  {'PASS' if good else 'FAIL'}")

    print(f"tolerance {tol:g} relative; total {time.perf_counter() - t0:.0f}s; "
          f"peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    print("PARITY_OK" if ok else "PARITY_FAIL")
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"model": a.model, "layers": N, "nsamples": a.nsamples, "corpus": corpus,
                       "seqlen": a.seqlen, "dtype": a.dtype, "tol": tol, "rows": rows,
                       "glq": glq.__version__, "transformers": transformers.__version__,
                       "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
                       "pass": ok}, f, indent=1)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
