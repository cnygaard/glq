"""A per-linear bpw map reaches the routed experts.

The quantizer runs a routed expert's gate/up as ONE matrix under a virtual name
(`experts.{e}.gate_up_proj`) and stores it split, under the checkpoint's own leaf names
(`gate_proj`/`up_proj`, or `w1`/`w3` on LFM2, whose down projection is stored as `w2`). A map is
keyed by the stored names: they are config.json's `layer_bpw` keys, which is what every map tool
reads and writes. The rate lookup used the virtual name, found nothing, and fell back to the
map's `default` or to 2 bpw, while config.json still advertised the map's rate. Nothing raised.

`_map_rate` resolves a sublayer's rate through its stored names. Every stored name of one
matrix must get the same rate (gate == up). The virtual name, then `default`, then 2 stay as
fallbacks, so a map that worked before resolves as before.
"""
from __future__ import annotations

import json
import os
import sys

import pytest
import torch

from glq import quantize_model as qm

sys.path.insert(0, os.path.dirname(__file__))

L = "model.layers.1.feed_forward.experts.0"


# ----------------------------------------------------------------------- the resolver alone

def test_a_plain_linear_resolves_as_before():
    p = "model.layers.0.self_attn.q_proj"
    assert qm._map_rate({p: 5}, p, [p]) == 5
    assert qm._map_rate({"default": 3}, p, [p]) == 3
    assert qm._map_rate({}, p, [p]) == 2


def test_a_joint_gate_up_takes_its_stored_names_rate():
    m = {f"{L}.w1": 4, f"{L}.w3": 4}                 # split keys only, no default
    assert qm._map_rate(m, f"{L}.gate_up_proj", [f"{L}.w1", f"{L}.w3"]) == 4


def test_a_renamed_down_takes_its_stored_names_rate():
    assert qm._map_rate({f"{L}.w2": 6}, f"{L}.down_proj", [f"{L}.w2"]) == 6


def test_gate_and_up_must_agree():
    m = {f"{L}.w1": 4, f"{L}.w3": 5}
    with pytest.raises(ValueError, match=r"w1.*w3|w3.*w1"):
        qm._map_rate(m, f"{L}.gate_up_proj", [f"{L}.w1", f"{L}.w3"])


def test_a_stored_name_missing_from_the_map_falls_back_and_must_still_agree():
    # up is absent: it falls back to `default`, which disagrees with gate's entry
    with pytest.raises(ValueError, match="gate_up_proj"):
        qm._map_rate({f"{L}.w1": 4, "default": 2}, f"{L}.gate_up_proj", [f"{L}.w1", f"{L}.w3"])
    assert qm._map_rate({f"{L}.w1": 4, "default": 4}, f"{L}.gate_up_proj", [f"{L}.w1", f"{L}.w3"]) == 4


def test_a_map_keyed_by_the_virtual_name_still_resolves():
    """sensitivity.allocate_bpw keys its output by the virtual names it profiled."""
    m = {f"{L}.gate_up_proj": 3}
    assert qm._map_rate(m, f"{L}.gate_up_proj", [f"{L}.w1", f"{L}.w3"]) == 3


# ------------------------------------------------------- end to end: a tiny LFM2-MoE quantize

def _artifact_roots(d):
    import glob
    from safetensors import safe_open
    keys = set()
    for f in glob.glob(os.path.join(d, "*.safetensors")):
        with safe_open(f, "pt") as fh:
            keys |= set(fh.keys())
    return keys


@pytest.fixture(scope="module")
def tiny_src(tmp_path_factory):
    from transformers import AutoTokenizer
    import test_lfm2_moe_profile as lf             # tiny LFM2-MoE: stacked experts stored as w1/w3/w2
    Lfm2MoeConfig, mod = lf._lfm2()
    torch.manual_seed(0)
    cfg = Lfm2MoeConfig(**lf.TINY)
    cfg.architectures = [lf.ARCH]
    model = mod.Lfm2MoeForCausalLM(cfg).to(torch.bfloat16)
    src = str(tmp_path_factory.mktemp("lfm2_tiny_src"))
    model.save_pretrained(src, max_shard_size="2MB")
    AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M").save_pretrained(src)
    return src, lf._CALIB_TEXT


def _quantize(src, text, out, bpw):
    with pytest.MonkeyPatch.context() as mp, \
            pytest.warns(UserWarning, match="nsamples=1 is low"):     # deliberate: 1 x 64 tokens
        mp.setitem(qm._CALIB_CORPORA, "wikitext", lambda _n: [("fixed", text)])
        qm.quantize(model_name=src, output_dir=out, bpw=bpw, nsamples=1, seqlen=64,
                    device="cpu", workers=1, streaming=True, codebook_type="e8_shell")
    with open(os.path.join(out, "config.json")) as f:
        return json.load(f)["quantization_config"]["layer_bpw"]


@pytest.mark.slow
def test_a_split_keyed_map_reaches_every_expert(tiny_src, tmp_path):
    src, text = tiny_src
    names = _quantize(src, text, str(tmp_path / "uniform2"), 2)      # the stored names
    experts = sorted(p for p in names if ".experts." in p)
    assert {p.rsplit(".", 1)[1] for p in experts} == {"w1", "w3", "w2"}, experts[:6]

    out = str(tmp_path / "map4")
    layer_bpw = _quantize(src, text, out, {p: 4 for p in names})       # no default key
    assert layer_bpw == {p: 4 for p in names}
    keys = _artifact_roots(out)
    # e8_shell stores Qidxs2 from 3 bpw up; at the 2 bpw fallback it stores Qidxs alone
    at2 = [p for p in names if f"{p}.Qidxs" in keys and f"{p}.Qidxs2" not in keys]
    assert not at2, f"{len(at2)} linear(s) encoded at 2 bpw under a 4 bpw map: {at2[:4]}"
