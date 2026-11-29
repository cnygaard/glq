"""A tiny Kolibri-1.1, published the way the real one is, through `quantize()` end to end.

The source is built by transformers' own `Kolibri1_1ForCausalLM.save_pretrained`, which writes
the release's spellings (per-expert `mlp.experts.{e}.*`, `moe.router.expert_bias`,
`post_attn_norm`), then converted to what Aleph Alpha publishes: the MLPs, shared experts and
routed experts as `F8_E4M3` with one fp32 `weight_scale_inv` per tile (16x16 here, 128x128 in
the release), attention, routers and norms in bf16, and an `fp8` `quantization_config`.

Checked on the output: nothing FP8 survives, the six-reader rule leaves exactly the reader's
`q_proj` bf16, every other matrix is quantized under its checkpoint name, and the cross-layer
state was actually used (a run that silently fell back would still finish).
"""
from __future__ import annotations

import glob
import json
import os

import pytest
import torch

from glq import quantize_model as qm

ARCH = "Kolibri1_1ForCausalLM"
BLOCK = 16
#: Layer 0: sliding, dense MLP. 1: index layer, K/V source. 2: sliding. 3: reads layer 1's K/V
#: and pool. 4: a new index layer. 5: sliding after it.
TINY = dict(
    vocab_size=49152, hidden_size=64, num_hidden_layers=6, num_attention_heads=2,
    num_key_value_heads=1, head_dim=32, num_experts=4, num_experts_per_tok=2,
    moe_intermediate_size=32, shared_expert_intermediate_size=32,
    mlp_only_intermediate_size=128, sliding_window=8, max_position_embeddings=256,
    layer_types=["sliding_attention", "indexed_attention", "sliding_attention",
                 "indexed_attention", "indexed_attention", "sliding_attention"],
    index_layers=[1, 4], kv_source_layers=[0, 1, 2, 1, 4, 5], mlp_only_layers=[0],
    index_topk=4, index_num_sink_tokens=1, index_num_local_tokens=2, index_pool_size=8,
    index_compression=2, index_num_heads=1)
READER = 3

_CALIB_TEXT = " ".join(
    ["The river runs past the old mill, and the town grows along its quiet banks."] * 40)


def _modeling():
    pytest.importorskip("transformers")
    try:
        from transformers.models.kolibri1_1 import modeling_kolibri1_1 as m
        from transformers.models.kolibri1_1.configuration_kolibri1_1 import Kolibri1_1Config
    except ImportError as exc:
        pytest.skip(f"transformers has no kolibri1_1: {exc}")
    return m, Kolibri1_1Config


def _tensors(d):
    from safetensors.torch import load_file
    found = {}
    for f in glob.glob(os.path.join(d, "*.safetensors")):
        found.update(load_file(f))
    return found


def _is_fp8_in_release(key):
    """The release's FP8 set: every MLP projection, dense, shared or routed."""
    return key.endswith("_proj.weight") and ".mlp." in key


def _to_fp8_blocks(w):
    rows, cols = w.shape
    tiles = w.float().reshape(rows // BLOCK, BLOCK, cols // BLOCK, BLOCK)
    scale = tiles.abs().amax(dim=(1, 3)).clamp(min=1e-12) / 448.0
    q = (tiles / scale[:, None, :, None]).reshape(rows, cols).to(torch.float8_e4m3fn)
    return q, scale


@pytest.fixture(scope="module")
def quantized(tmp_path_factory):
    from safetensors.torch import save_file
    from transformers import AutoTokenizer
    m, Kolibri1_1Config = _modeling()
    torch.manual_seed(0)
    cfg = Kolibri1_1Config(**TINY)
    cfg.architectures = [ARCH]
    model = m.Kolibri1_1ForCausalLM(cfg).to(torch.bfloat16)
    src = str(tmp_path_factory.mktemp("kolibri11_tiny_src"))
    model.save_pretrained(src)
    # The bf16 original, before the FP8 conversion below: the HF test's reference model.
    src_bf16 = str(tmp_path_factory.mktemp("kolibri11_tiny_bf16"))
    model.save_pretrained(src_bf16)

    shard = os.path.join(src, "model.safetensors")
    state = _tensors(src)
    fp8 = {}
    for key, val in state.items():
        if _is_fp8_in_release(key):
            q, s = _to_fp8_blocks(val)
            fp8[key], fp8[key + "_scale_inv"] = q, s
        else:
            fp8[key] = val
    assert "model.layers.1.moe.router.expert_bias" in fp8, "not the release's spellings"
    save_file(fp8, shard, metadata={"format": "pt"})
    with open(os.path.join(src, "config.json")) as f:
        conf = json.load(f)
    conf["quantization_config"] = {"quant_method": "fp8", "activation_scheme": "dynamic",
                                   "weight_block_size": [BLOCK, BLOCK]}
    with open(os.path.join(src, "config.json"), "w") as f:
        json.dump(conf, f)
    AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M").save_pretrained(src)

    calls = []
    real = qm._KvSourceAndPoolState.kwargs_for

    def spy(self, layer_idx, sample_idx, device):
        kw = real(self, layer_idx, sample_idx, device)
        calls.append((layer_idx, sorted(kw["shared_kv_states"]), kw["index_pool"] is not None))
        return kw

    out = str(tmp_path_factory.mktemp("kolibri11_tiny_glq"))
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(qm._CALIB_CORPORA, "wikitext", lambda _n: [("fixed", _CALIB_TEXT)])
        mp.setenv("GLQ_TRELLIS_VARIANT", "3inst")
        mp.setattr(qm._KvSourceAndPoolState, "kwargs_for", spy)
        avg = qm.quantize(model_name=src, output_dir=out, bpw=2, nsamples=2, seqlen=64,
                          device="cpu", workers=1, streaming=True, codebook_type="trellis")
    return src, out, avg, calls, src_bf16


def _roots(keys):
    return {k[: -len(".trellis_packed")] for k in keys if k.endswith(".trellis_packed")}


@pytest.mark.slow
def test_nothing_fp8_reaches_the_output(quantized):
    _, out, avg, _, _ = quantized
    assert avg > 0
    tensors = _tensors(out)
    assert not [k for k, t in tensors.items() if t.dtype == torch.float8_e4m3fn]
    assert not [k for k in tensors if k.endswith(("_scale_inv", ".activation_scale"))]
    with open(os.path.join(out, "config.json")) as f:
        qc = json.load(f)["quantization_config"]
    assert qc["quant_method"] == "glq"


@pytest.mark.slow
def test_the_calibration_corpus_is_recorded(quantized):
    """Kolibri-1's published quantize_config.json does not say which corpus it was
    calibrated on; every build from here on does."""
    _, out, _, _, _ = quantized
    with open(os.path.join(out, "quantize_config.json")) as f:
        assert json.load(f)["calib_corpus"] == "wikitext"


@pytest.mark.slow
def test_only_the_readers_q_proj_stays_bf16(quantized):
    _, out, _, _, _ = quantized
    tensors = _tensors(out)
    roots = _roots(tensors)
    reader_q = f"model.layers.{READER}.self_attn.q_proj"
    assert reader_q not in roots
    assert tensors[reader_q + ".weight"].dtype == torch.bfloat16
    for layer in range(TINY["num_hidden_layers"]):
        projs = ("q_proj", "o_proj") if layer == READER else ("q_proj", "k_proj", "v_proj",
                                                              "o_proj")
        for p in projs:
            if layer == READER and p == "q_proj":
                continue
            assert f"model.layers.{layer}.self_attn.{p}" in roots, (layer, p)
    with open(os.path.join(out, "config.json")) as f:
        layer_bpw = json.load(f)["quantization_config"]["layer_bpw"]
    assert reader_q not in layer_bpw


@pytest.mark.slow
def test_every_mlp_matrix_is_quantized_under_its_checkpoint_name(quantized):
    _, out, _, _, _ = quantized
    roots = _roots(_tensors(out))
    for p in ("gate_proj", "up_proj", "down_proj"):
        assert f"model.layers.0.mlp.{p}" in roots
        for layer in range(1, TINY["num_hidden_layers"]):
            assert f"model.layers.{layer}.mlp.shared_experts.{p}" in roots
            for e in range(TINY["num_experts"]):
                assert f"model.layers.{layer}.mlp.experts.{e}.{p}" in roots


@pytest.mark.slow
def test_the_cross_layer_state_was_used(quantized):
    """Assert the mechanism, not just a finished run: the reader got layer 1's K/V on every
    call, and the pool reached it (and the sliding layers after layer 1)."""
    _, _, _, calls, _ = quantized
    reader = [c for c in calls if c[0] == READER]
    assert reader, "the reader layer never asked for its shared state"
    assert all(shared == ["1"] and has_pool for _, shared, has_pool in reader)
    assert all(not has_pool for layer, _, has_pool in calls if layer in (1, 4))
    assert all(has_pool for layer, _, has_pool in calls if layer in (2, 5))


# ------------------------------------------- the transformers load path, end to end

def _artifacts_by_root(out):
    arts = {}
    for k, v in _tensors(out).items():
        root, _, leaf = k.rpartition(".")
        if leaf in ("trellis_packed", "SU", "SV", "Wscale"):
            arts.setdefault(root, {})[leaf] = v
    return {r: a for r, a in arts.items() if "trellis_packed" in a}


def _dequantized_reference(src_bf16, out):
    """The bf16 original with every quantized weight replaced by its value decoded from the
    checkpoint BY NAME, independently of the HF module wiring under test. Routed gate and up
    were quantized as one [2I, H] matrix, so their halves are re-joined before decoding."""
    from transformers import AutoModelForCausalLM

    from glq.resume import dequantize_artifacts
    from glq.trellis import TrellisCodebook

    arts = _artifacts_by_root(out)
    K = next(iter(arts.values()))["trellis_packed"].shape[1] // 16
    cb = TrellisCodebook(variant="3inst", K=K, device="cpu")
    ref = AutoModelForCausalLM.from_pretrained(src_bf16, dtype=torch.float32)

    def deq(a, n_in, n_out):
        return dequantize_artifacts(a, n_in, n_out, "trellis", codebook=cb)

    for root, a in arts.items():
        pre, _, leaf = root.rpartition(".")
        if ".mlp.experts." not in root:
            lin = ref.get_submodule(root)
            lin.weight.data = deq(a, lin.in_features, lin.out_features)
            continue
        if leaf == "up_proj":
            continue                                    # joined with its gate_proj below
        container, _, e = pre.rpartition(".")
        experts, e = ref.get_submodule(container), int(e)
        if leaf == "gate_proj":
            up = arts[f"{pre}.up_proj"]
            fused = {k: (torch.cat([v, up[k]]) if k in ("trellis_packed", "SU") else v)
                     for k, v in a.items()}
            _, two_i, h = experts.gate_up_proj.shape
            experts.gate_up_proj.data[e] = deq(fused, h, two_i)
        else:                                           # down_proj
            _, h, i = experts.down_proj.shape
            experts.down_proj.data[e] = deq(a, i, h)
    return ref


@pytest.mark.slow
def test_hf_loads_every_glq_tensor_and_matches_the_dequantized_reference(quantized):
    """No checkpoint tensor unexpected, no GLQ buffer left unloaded, the reader's bf16
    `q_proj` loaded as a plain weight, and the logits are the reference's."""
    import glq.hf_integration  # noqa: F401 -- registers the quantizer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    src, out, _, _, src_bf16 = quantized
    model, info = AutoModelForCausalLM.from_pretrained(
        out, dtype=torch.float32, output_loading_info=True)
    assert not info["unexpected_keys"], sorted(info["unexpected_keys"])[:6]
    glq_bufs = ("trellis_packed", "SU", "SV", "Wscale")
    unloaded = [k for k in info["missing_keys"]
                if k.rpartition(".")[2] in glq_bufs and ".gate_up_proj." not in k]
    assert not unloaded, unloaded[:6]
    assert type(model.model.layers[READER].self_attn.q_proj) is torch.nn.Linear
    assert not [k for k in info["missing_keys"] if k.endswith("q_proj.weight")]

    ids = AutoTokenizer.from_pretrained(src)(
        _CALIB_TEXT[:200], return_tensors="pt").input_ids[:, :48]
    with torch.no_grad():
        got = model(ids).logits
        want = _dequantized_reference(src_bf16, out)(ids).logits
        unquantized = AutoModelForCausalLM.from_pretrained(
            src_bf16, dtype=torch.float32)(ids).logits
    err = (got - want).abs().max().item()
    gap = (unquantized - want).abs().max().item()
    print(f"\nHF GLQ vs dequantized reference: max |dlogit| {err:.3e}; "
          f"unquantized vs reference: {gap:.3e}")
    assert err < 0.02 * gap, (err, gap)
