"""Byte-identity gate for moving the PLE encode out of quantize() into _quantize_lookup_table.

Builds a tiny random gemma-4 that has a PLE table (49,152 x 64: three 16,384-row chunks, so
the chunk assembly is exercised), then quantizes it with whichever glq is first on
PYTHONPATH. Run the quant step once per tree and compare the outputs with
benchmarks/_ckpt_bytecmp.py. GLQ_PLE_CODEBOOK=trellis takes the trellis table branch; unset,
the shell branch, which is the gemma-4 default.

    python _ple_refactor_gate.py build --src DIR
    PYTHONPATH=<tree> python _ple_refactor_gate.py quant --src DIR --out DIR
"""
import argparse
import os
import sys


def build(src):
    import torch
    from transformers import AutoTokenizer, Gemma4Config, Gemma4ForConditionalGeneration

    torch.manual_seed(0)
    text = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                num_attention_heads=2, num_key_value_heads=1, head_dim=32,
                vocab_size=49152, vocab_size_per_layer_input=49152,
                hidden_size_per_layer_input=32, sliding_window=32,
                layer_types=["sliding_attention", "full_attention"],
                max_position_embeddings=256)
    cfg = Gemma4Config(text_config=text)
    cfg.architectures = ["Gemma4ForConditionalGeneration"]
    model = Gemma4ForConditionalGeneration(cfg).to(torch.bfloat16)
    model.save_pretrained(src, max_shard_size="2MB")
    # vocab 49,152 matches this tokenizer, so calibration ids stay inside both tables.
    AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M").save_pretrained(src)
    ple = [n for n, p in model.named_parameters() if "embed_tokens_per_layer" in n]
    print("built", src, "PLE params:", ple,
          [tuple(p.shape) for n, p in model.named_parameters() if n in ple])


def quant(src, out, device):
    import glq
    from glq.quantize_model import quantize
    print("glq from", glq.__file__, "GLQ_PLE_CODEBOOK =", os.environ.get("GLQ_PLE_CODEBOOK"),
          flush=True)
    quantize(model_name=src, output_dir=out, bpw=2, nsamples=1, seqlen=64, device=device,
             workers=1, streaming=True, codebook_type="trellis")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["build", "quant"])
    ap.add_argument("--src", required=True)
    ap.add_argument("--out")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.step == "build":
        build(a.src)
    else:
        if not a.out:
            sys.exit("--out is required for quant")
        quant(a.src, a.out, a.device)


if __name__ == "__main__":
    main()
