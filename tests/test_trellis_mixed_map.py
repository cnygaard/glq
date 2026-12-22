"""A trellis quantize takes a per-linear map of integer rates (`--bpw-map`).

Each sublayer is encoded at its own rate: 2-4 bpw one native stage, 5-8 a K=4 primary plus a
K=bpw-4 residual (`trellis_rvq_recipe`). The rate is self-describing in the checkpoint (16*K
packed columns per stage), so config.json's `layer_bpw` must equal both the map and the packing.

The map is checked before any model is loaded:
  * integer rates 2-8 only (a fractional map is the e8_shell allocator's job);
  * linears vLLM merges into one layer take one rate (q/k/v, gate/up, w1/w3, ...), because a
    merged trellis layer has one K;
  * all routed experts of one projection in a layer take one rate, because the fused MoE op
    takes one K per projection.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import pytest
import torch

from glq import quantize_model as qm

sys.path.insert(0, os.path.dirname(__file__))

A = "model.layers.3.self_attn"
E = "model.layers.5.mlp.experts"


# --------------------------------------------------------------------------- the map alone

def test_integer_rates_are_accepted_and_normalised():
    m = qm.validate_trellis_bpw_map({f"{A}.o_proj": 5.0, f"{A}.q_proj": 4, "default": 6})
    assert m == {f"{A}.o_proj": 5, f"{A}.q_proj": 4, "default": 6}
    assert all(type(v) is int for v in m.values())


@pytest.mark.parametrize("rate", [1, 9, 4.5, True, "4", None])
def test_a_rate_trellis_has_no_recipe_for_is_refused_by_name(rate):
    with pytest.raises(ValueError, match=r"o_proj"):
        qm.validate_trellis_bpw_map({f"{A}.o_proj": rate, f"{A}.q_proj": 4})


@pytest.mark.parametrize("a,b", [("q_proj", "k_proj"), ("k_proj", "v_proj"),
                                 ("gate_proj", "up_proj"), ("w1", "w3"),
                                 ("in_proj_qkv", "in_proj_z")])
def test_linears_vllm_merges_must_share_a_rate(a, b):
    with pytest.raises(ValueError, match=rf"{a}.*{b}|{b}.*{a}"):
        qm.validate_trellis_bpw_map({f"{A}.{a}": 4, f"{A}.{b}": 5})
    qm.validate_trellis_bpw_map({f"{A}.{a}": 5, f"{A}.{b}": 5})


def test_the_same_leaf_in_two_layers_may_differ():
    qm.validate_trellis_bpw_map({"model.layers.0.self_attn.q_proj": 4,
                                 "model.layers.0.self_attn.k_proj": 4,
                                 "model.layers.1.self_attn.q_proj": 6,
                                 "model.layers.1.self_attn.k_proj": 6})


def test_routed_experts_of_one_projection_must_share_a_rate():
    m = {f"{E}.{e}.down_proj": 4 for e in range(4)}
    m[f"{E}.2.down_proj"] = 5
    with pytest.raises(ValueError, match=r"model\.layers\.5\.mlp\.experts.*down_proj"):
        qm.validate_trellis_bpw_map(m)


def test_expert_gate_and_up_are_one_projection_across_experts():
    m = {f"{E}.{e}.{leaf}": 5 for e in range(4) for leaf in ("gate_proj", "up_proj")}
    m[f"{E}.3.up_proj"] = 4                      # expert 3's up disagrees with the others' gate
    with pytest.raises(ValueError, match=r"experts"):
        qm.validate_trellis_bpw_map(m)


def test_expert_gate_up_and_down_may_differ():
    m = {f"{E}.{e}.{leaf}": 5 for e in range(4) for leaf in ("w1", "w3")}
    m.update({f"{E}.{e}.w2": 4 for e in range(4)})
    assert qm.validate_trellis_bpw_map(m) == m


def test_the_tied_leaves_are_the_ones_the_vllm_plugin_merges():
    pytest.importorskip("vllm")
    from glq_vllm.config import _MERGE_MAP
    want = {frozenset(p.lstrip(".") for p in parts) for parts in _MERGE_MAP.values()}
    assert set(qm._TRELLIS_TIED_LEAVES) == want


def test_fractional_and_range_runs_are_still_refused():
    with pytest.raises(ValueError, match="e8_shell"):
        qm._reject_mixed_trellis(codebook_type="trellis", mixed_precision=True,
                                 bpw=3.5, bpw_map=None, has_range=False)
    with pytest.raises(ValueError, match="e8_shell"):
        qm._reject_mixed_trellis(codebook_type="trellis", mixed_precision=True,
                                 bpw=3, bpw_map=None, has_range=True)
    qm._reject_mixed_trellis(codebook_type="trellis", mixed_precision=True,
                             bpw={f"{A}.o_proj": 4}, bpw_map={f"{A}.o_proj": 4}, has_range=False)


def test_a_map_is_refused_before_any_model_is_loaded(tmp_path):
    with pytest.raises(ValueError, match="o_proj"):
        qm.quantize(model_name="x/y", output_dir=str(tmp_path),
                    bpw={f"{A}.o_proj": 4.5}, codebook_type="trellis")


def test_a_sublayer_a_trellis_map_does_not_cover_is_refused_not_encoded_at_2():
    p = f"{A}.o_proj"
    with pytest.raises(ValueError, match=r"no rate for.*o_proj"):
        qm._map_rate({f"{A}.q_proj": 4}, p, [p], missing=None)
    assert qm._map_rate({"default": 5}, p, [p], missing=None) == 5
    assert qm._map_rate({}, p, [p]) == 2                          # e8p/shell: unchanged


def test_a_mixed_map_on_the_hyb_variant_is_refused_up_front(tmp_path, monkeypatch):
    monkeypatch.setenv("GLQ_TRELLIS_VARIANT", "hyb")
    with pytest.raises(ValueError, match="3inst"):
        qm.quantize(model_name="x/y", output_dir=str(tmp_path),
                    bpw={f"{A}.o_proj": 4, f"{A}.q_proj": 5, f"{A}.k_proj": 5,
                         f"{A}.v_proj": 5}, codebook_type="trellis")


def test_the_mtp_head_needs_its_own_rate_under_a_map():
    with pytest.raises(ValueError, match="--mtp-bpw"):
        qm.resolve_mtp_bpw(0, {f"{A}.o_proj": 4})
    assert qm.resolve_mtp_bpw(5, {f"{A}.o_proj": 4}) == 5
    assert qm.resolve_mtp_bpw(0, 4) == 4                          # uniform: unchanged


def test_the_rate_is_read_off_the_packing():
    t = torch.zeros
    assert qm._trellis_artifact_bpw({"trellis_packed": t(6, 64, dtype=torch.int16)}) == 4
    assert qm._trellis_artifact_bpw({"trellis_packed": t(6, 64, dtype=torch.int16),
                                     "trellis_packed2": t(6, 16, dtype=torch.int16)}) == 5
    assert qm._trellis_artifact_bpw({"Qidxs": t(4, 4, dtype=torch.int16)}) is None


# ------------------------------------------------------------- CUDA-graph prewarm per stage

class _Lin:
    def __init__(self, rows):
        self.weight = type("W", (), {"data": torch.zeros(rows, 16)})()


def _fake_prewarm(monkeypatch):
    calls = []
    from glq import trellis as tr
    monkeypatch.setattr(tr, "prewarm_codebook",
                        lambda cb, T, B, device: calls.append((cb, T, B)))
    return calls


def test_uniform_prewarm_is_unchanged(monkeypatch):
    calls = _fake_prewarm(monkeypatch)
    linears = {"experts.0.w2": _Lin(64), "experts.1.w2": _Lin(64), "experts.0.w13": _Lin(128)}
    qm._prewarm_expert_graphs(linears, list(linears), "CB", "cuda:0")
    assert calls == [("CB", 256, 4), ("CB", 256, 8)]


def test_a_mixed_map_prewarms_every_stage_each_shape_uses(monkeypatch):
    calls = _fake_prewarm(monkeypatch)

    class Stage:
        def __init__(self, k):
            self.K, self.cb = k, f"inner{k}"

    s4, s1, s3 = Stage(4), Stage(1), Stage(3)
    stages = {"experts.0.w13": [s4, s1], "experts.1.w13": [s4, s1],
              "experts.0.w2": [s3], "experts.1.w2": [s3]}
    linears = {"experts.0.w13": _Lin(128), "experts.1.w13": _Lin(128),
               "experts.0.w2": _Lin(64), "experts.1.w2": _Lin(64)}
    qm._prewarm_expert_graphs(linears, list(linears), "CB", "cuda:0", stages_of=stages.get)
    # each stage alone (its inner codebook, so a primary's other stages are not dragged in),
    # once per tile count it is used at
    assert sorted(calls) == sorted([("inner4", 256, 8), ("inner1", 256, 8), ("inner3", 256, 4)])


# ------------------------------------------------------- end to end: a tiny LFM2-MoE quantize

def _tensors(d):
    from safetensors import safe_open
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        with safe_open(f, "pt") as fh:
            for k in fh.keys():
                out[k] = fh.get_tensor(k)
    return out


def _qcfg(d):
    with open(os.path.join(d, "config.json")) as f:
        return json.load(f)["quantization_config"]


@pytest.fixture(scope="module")
def tiny_src(tmp_path_factory):
    from transformers import AutoTokenizer
    import test_lfm2_moe_profile as lf             # layer 0 dense, 1-3 MoE (4 experts), 2 attention
    Lfm2MoeConfig, mod = lf._lfm2()
    torch.manual_seed(0)
    cfg = Lfm2MoeConfig(**lf.TINY)
    cfg.architectures = [lf.ARCH]
    model = mod.Lfm2MoeForCausalLM(cfg).to(torch.bfloat16)
    src = str(tmp_path_factory.mktemp("lfm2_tiny_src"))
    model.save_pretrained(src, max_shard_size="2MB")
    AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M").save_pretrained(src)
    return src, lf._CALIB_TEXT


def _quantize(src, text, out, bpw, **kw):
    with pytest.MonkeyPatch.context() as mp, \
            pytest.warns(UserWarning, match="nsamples=1 is low"):     # deliberate: 1 x 64 tokens
        mp.setitem(qm._CALIB_CORPORA, "wikitext", lambda _n: [("fixed", text)])
        mp.setenv("GLQ_TRELLIS_VARIANT", "3inst")
        mp.delenv("GLQ_RESUME_BUCKET", raising=False)                  # local store only
        qm.quantize(model_name=src, output_dir=out, bpw=bpw, nsamples=1, seqlen=64,
                    device="cpu", workers=1, streaming=True, codebook_type="trellis", **kw)
    return out


def _rate(rate_of_leaf, p):
    layer, leaf = int(p.split(".")[2]), p.rsplit(".", 1)[1]
    return rate_of_leaf(layer, leaf, ".experts." in p)


def _mixed_map(names):
    def rate(layer, leaf, expert):
        if layer == 0:                               # dense: one rate per merged group
            return {"in_proj": 5, "out_proj": 4, "w1": 4, "w3": 4, "w2": 5}[leaf]
        if expert:
            return {"w1": 5, "w3": 5, "w2": 3}[leaf] if layer == 1 else 6
        if leaf in ("q_proj", "k_proj", "v_proj"):
            return 6
        return 4
    return {p: _rate(rate, p) for p in names}


@pytest.fixture(scope="module")
def runs(tiny_src, tmp_path_factory):
    src, text = tiny_src
    base = tmp_path_factory.mktemp("trellis_mixed")
    u4 = _quantize(src, text, str(base / "u4"), 4)
    u5 = _quantize(src, text, str(base / "u5"), 5)
    names = sorted(_qcfg(u4)["layer_bpw"])
    bmap = _mixed_map(names)
    mixed = _quantize(src, text, str(base / "mixed"), bmap)
    return {"u4": u4, "u5": u5, "mixed": mixed, "map": bmap}


@pytest.mark.slow
def test_config_layer_bpw_is_the_map(runs):
    assert _qcfg(runs["mixed"])["layer_bpw"] == runs["map"]
    assert set(runs["map"].values()) == {3, 4, 5, 6}


@pytest.mark.slow
def test_every_linear_is_packed_at_its_map_rate(runs):
    t = _tensors(runs["mixed"])
    got = {}
    for p in runs["map"]:
        k = t[f"{p}.trellis_packed"].shape[1] // 16
        if f"{p}.trellis_packed2" in t:
            k += t[f"{p}.trellis_packed2"].shape[1] // 16
        got[p] = k
    assert got == runs["map"]


@pytest.mark.slow
def test_config_bpw_is_the_parameter_weighted_average(runs):
    t = _tensors(runs["mixed"])
    n = {p: t[f"{p}.trellis_packed"].numel() * 16 // (t[f"{p}.trellis_packed"].shape[1] // 16)
         for p in runs["map"]}
    want = round(sum(runs["map"][p] * n[p] for p in n) / sum(n.values()), 2)
    assert _qcfg(runs["mixed"])["bpw"] == want
    with open(os.path.join(runs["mixed"], "quantize_config.json")) as f:
        assert json.load(f)["bpw"] == want


@pytest.mark.slow
def test_layer0_encodes_exactly_as_a_uniform_run_at_each_rate(runs):
    """Layer 0 sees the same activations in every run (quantized outputs only reach the NEXT
    layer), so each of its linears must be byte-identical to the uniform run at its rate."""
    mixed, ref = _tensors(runs["mixed"]), {4: _tensors(runs["u4"]), 5: _tensors(runs["u5"])}
    layer0 = [p for p in runs["map"] if p.split(".")[2] == "0"]
    assert {runs["map"][p] for p in layer0} == {4, 5}
    checked = 0
    for p in layer0:
        want = ref[runs["map"][p]]
        keys = sorted(k for k in want if k.startswith(p + "."))
        assert keys and keys == sorted(k for k in mixed if k.startswith(p + "."))
        for k in keys:
            assert torch.equal(mixed[k], want[k]), k
            checked += 1
    assert checked >= 4 * len(layer0)                # SU, SV, Wscale, packed at least


@pytest.mark.slow
def test_a_resumed_mixed_run_equals_a_straight_one(runs, tiny_src, tmp_path, capsys):
    """Replay decodes each checkpointed layer at its own rate (read off the packing), so the
    calibration forward after a resume sees what the straight run saw."""
    from glq import resume as rs
    src, text = tiny_src
    out = str(tmp_path / "resumed")
    real = rs.ResumeStore.save_layer

    class Interrupted(BaseException):
        """Stands in for the run being stopped (a reclaim, a kill). A BaseException, because
        the driver treats a failed checkpoint save as a warning (`except Exception`)."""

    def stop_after_layer_1(self, idx, *a, **kw):
        real(self, idx, *a, **kw)
        if idx == 1:
            raise Interrupted("stop after layer 1")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(rs.ResumeStore, "save_layer", stop_after_layer_1)
        with pytest.raises(Interrupted):
            _quantize(src, text, out, runs["map"], resume=True)
    capsys.readouterr()
    _quantize(src, text, out, runs["map"], resume=True)
    log = capsys.readouterr().out
    assert "resume: 2 layer(s) checkpointed, replaying to layer 2" in log, log[-2000:]
    assert log.count("replayed from checkpoint") == 2
    got, want = _tensors(out), _tensors(runs["mixed"])
    assert sorted(got) == sorted(want)
    for k in want:
        assert torch.equal(got[k], want[k]), k
    assert _qcfg(out)["layer_bpw"] == runs["map"]


@pytest.mark.slow
def test_vllm_loads_each_moe_layer_at_its_own_rates_in_place(runs, monkeypatch):
    """The serving side of the mixed map: layer 1 at w13 5 / w2 3, layers 2-3 at 6/6.

    Each MoE layer's buffers are created from the checkpoint's own quantization_config, every
    stored expert tensor goes through the plugin's loader as vLLM feeds it, and nothing may be
    re-allocated: vLLM's loader resizes a mis-sized stacked buffer on its first expert, so a
    slot sized at the mean rate would load and serve the wrong layout without an error."""
    pytest.importorskip("vllm.model_executor.layers.fused_moe", reason="no installed vllm")
    import types
    from glq_vllm.config import GLQvLLMConfig
    from glq_vllm.fused_moe_method import GLQFusedMoEMethod

    monkeypatch.delenv("GLQ_MOE_EXPERT_CACHE", raising=False)
    d = runs["mixed"]
    with open(os.path.join(d, "config.json")) as f:
        cfg = json.load(f)
    qcfg = GLQvLLMConfig.from_config(cfg["quantization_config"])
    t = _tensors(d)
    E = cfg["num_experts"]
    shard = {"w1": ("w13", "w1"), "w3": ("w13", "w3"), "w2": ("w2", "w2")}
    for li, (b13, b2) in ((1, (5, 3)), (2, (6, 6)), (3, (6, 6))):
        prefix = f"model.layers.{li}.feed_forward.experts"
        assert qcfg.moe_trellis_rates(prefix) == (b13, b2)
        m = GLQFusedMoEMethod.__new__(GLQFusedMoEMethod)
        m.codebook_type, m.quant_config, m.prefix = "trellis", qcfg, prefix
        m.moe = types.SimpleNamespace(is_act_and_mul=True)
        layer = torch.nn.Module()
        m.create_weights(layer, E, cfg["hidden_size"], cfg["moe_intermediate_size"],
                         torch.float16)
        params = dict(layer.named_parameters())
        before = {n: (p.data_ptr(), tuple(p.shape)) for n, p in params.items()}

        stored = sorted(k for k in t if k.startswith(prefix + "."))
        assert stored
        for k in stored:
            e, leaf, buf = k[len(prefix) + 1:].split(".", 2)
            pfx, sid = shard[leaf]
            p = params.get(f"{pfx}_{buf}")
            assert p is not None, f"{k} has no buffer to land in; vLLM would skip it"
            p.weight_loader(p, t[k], k, shard_id=sid, expert_id=int(e))
        after = {n: (p.data_ptr(), tuple(p.shape)) for n, p in params.items()}
        assert after == before, {n: (before[n], after[n]) for n in before if before[n] != after[n]}

        # The buffers hold the checkpoint: w13 = [gate; up] per expert, w2 = down.
        def g(e, leaf, buf):
            return t[f"{prefix}.{e}.{leaf}.{buf}"]
        for buf in ("trellis_packed", "trellis_packed2", "SU"):
            if f"{prefix}.0.w1.{buf}" in t:
                want = torch.stack([torch.cat([g(e, "w1", buf), g(e, "w3", buf)]) for e in range(E)])
                assert torch.equal(params[f"w13_{buf}"].data, want), (li, "w13", buf)
            if f"{prefix}.0.w2.{buf}" in t:
                want = torch.stack([g(e, "w2", buf) for e in range(E)])
                assert torch.equal(params[f"w2_{buf}"].data, want), (li, "w2", buf)
        for pfx, leaf in (("w13", "w1"), ("w2", "w2")):
            assert torch.equal(params[f"{pfx}_SV"].data, g(0, leaf, "SV")), (li, pfx, "SV")
            for buf in ("Wscale", "inv_resid_scale2"):
                if f"{prefix}.0.{leaf}.{buf}" in t:
                    want = torch.stack([g(e, leaf, buf).reshape(()) for e in range(E)])
                    assert torch.equal(params[f"{pfx}_{buf}"].data, want), (li, pfx, buf)

        m._process_trellis(layer)
        meta = layer._glq_trellis_moe_meta
        assert (meta["w13"]["has_s2"], meta["w2"]["has_s2"]) == (b13 >= 5, b2 >= 5), li


@pytest.mark.slow
def test_the_serving_splice_takes_each_sublayer_whole_from_one_source(runs, tmp_path):
    """`benchmarks/_splice_trellis_sources.py` builds the test-only mixed checkpoint the
    full-scale serving check runs on. Every sublayer must come whole from the source its rate
    names (packed stages, SU, SV, Wscale and residual scale together), the rest must be the
    shared non-quantized tensors, and the config must carry the map and its weighted mean."""
    import importlib.util
    path = os.path.join(os.path.dirname(__file__), "..", "benchmarks",
                        "_splice_trellis_sources.py")
    spec = importlib.util.spec_from_file_location("_splice_trellis_sources", path)
    sp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sp)
    out = str(tmp_path / "spliced")
    assert sp.main(["--low", runs["u4"], "--high", runs["u5"], "--out", out]) == 0

    bmap = _qcfg(out)["layer_bpw"]
    assert set(bmap) == set(_qcfg(runs["u4"])["layer_bpw"]) and set(bmap.values()) == {4, 5}
    for li, (b13, b2) in ((1, (4, 5)), (2, (5, 4)), (3, (4, 5))):    # odd/even alternate
        c = f"model.layers.{li}.feed_forward.experts"
        assert {bmap[f"{c}.{e}.{leaf}"] for e in range(4) for leaf in ("w1", "w3")} == {b13}
        assert {bmap[f"{c}.{e}.w2"] for e in range(4)} == {b2}

    got, src = _tensors(out), {4: _tensors(runs["u4"]), 5: _tensors(runs["u5"])}
    owned = set()
    for p, r in bmap.items():
        want = sorted(k for k in src[r] if k.rsplit(".", 1)[0] == p)
        assert want and want == sorted(k for k in got if k.rsplit(".", 1)[0] == p), p
        for k in want:
            assert torch.equal(got[k], src[r][k]), k
        owned.update(want)
    rest = sorted(set(got) - owned)
    assert rest and rest == sorted(k for k in src[4] if k.rsplit(".", 1)[0] not in bmap)
    for k in rest:
        assert torch.equal(got[k], src[4][k]), k

    n = {p: got[f"{p}.SU"].numel() * got[f"{p}.SV"].numel() for p in bmap}
    assert _qcfg(out)["bpw"] == round(sum(bmap[p] * n[p] for p in n) / sum(n.values()), 2)
