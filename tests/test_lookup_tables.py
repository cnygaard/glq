"""Opt-in GLQ lookup tables for a model's ``embed_tokens`` and ``lm_head``.

Cloudflare/clef-flash reads ``lm_head`` only as a row lookup: vLLM's
``ClefFlashForJointSchema._embed_lexical`` gathers rows of it for the joint schema head and
never multiplies by it. So both 248,320 x 4096 tables (1.89 GiB each in bf16, together more
than half of the 4 bpw build's 8.16 GiB) can be coded the way the Flash-Next PLE table
already is: per-row trellis, block-diagonal right-only RHT, per-row scale.

The same ``Qwen3_5ForConditionalGeneration`` architecture is a generative model elsewhere
(Arete-27B), where ``lm_head`` is a per-token matmul that a lookup table cannot serve
(``GLQEmbeddingMethod.apply`` raises). So the tables are opt-in by flag, and the flags are
refused unless the source declares the joint head (``joint_head_config.json``).
"""
from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from glq.quantize_model import (  # noqa: E402
    _quantize_lookup_table, _quantize_ple_chunk_trellis, lookup_table_specs)
from glq.quantized_linear import _dequant_embedding_rows_trellis  # noqa: E402

EMBED_KEY = "model.language_model.embed_tokens.weight"
WEIGHT_MAP = {
    EMBED_KEY: "model-00001.safetensors",
    "lm_head.weight": "model-00002.safetensors",
    "model.language_model.layers.0.mlp.down_proj.weight": "model-00001.safetensors",
}


def _source(tmp_path, joint_head=True):
    if joint_head:
        (tmp_path / "joint_head_config.json").write_text("{}")
    return str(tmp_path)


def _specs(tmp_path, weight_map=WEIGHT_MAP, joint_head=True, **kw):
    return lookup_table_specs(weight_map, _source(tmp_path, joint_head),
                              embed_key=EMBED_KEY, **kw)


# ---- which tables, and when they are refused ----

def test_without_the_flags_there_are_no_tables(tmp_path):
    """The default path: a run without the flags must not change at all."""
    assert _specs(tmp_path, joint_head=False) == []
    assert _specs(tmp_path, joint_head=True) == []


def test_both_tables_on_a_joint_head_model(tmp_path):
    specs = _specs(tmp_path, embed_bpw=4, lm_head_bpw=3)
    assert [(s["prefix"], s["bpw"]) for s in specs] == [
        ("model.language_model.embed_tokens", 4), ("lm_head", 3)]
    for s in specs:
        # The Flash-Next PLE recipe: trellis rows need the unpadded block-diagonal RHT.
        assert s["codebook"] == "trellis" and s["block_diagonal"] is True
        assert not s.get("shards"), "one tensor per table, not shard_K pieces"


@pytest.mark.parametrize("flag, prefix", [("embed_bpw", "model.language_model.embed_tokens"),
                                          ("lm_head_bpw", "lm_head")])
def test_one_table_alone(tmp_path, flag, prefix):
    specs = _specs(tmp_path, **{flag: 2})
    assert [(s["prefix"], s["bpw"]) for s in specs] == [(prefix, 2)]


@pytest.mark.parametrize("flag", ["embed_bpw", "lm_head_bpw"])
def test_refused_without_a_joint_head(tmp_path, flag):
    """On a generative model lm_head is a matmul; a lookup table there cannot serve."""
    with pytest.raises(ValueError, match="joint_head_config.json"):
        _specs(tmp_path, joint_head=False, **{flag: 4})


def test_a_tied_lm_head_is_refused(tmp_path):
    """No ``lm_head.weight`` means vLLM ties it to embed_tokens: there is no table to code."""
    wm = {k: v for k, v in WEIGHT_MAP.items() if k != "lm_head.weight"}
    with pytest.raises(ValueError, match="lm_head.weight"):
        _specs(tmp_path, weight_map=wm, lm_head_bpw=4)


@pytest.mark.parametrize("bad", [0, 1, 9])
def test_a_rate_outside_2_to_8_is_refused(tmp_path, bad):
    with pytest.raises(ValueError, match="2-8"):
        _specs(tmp_path, embed_bpw=bad)


def test_refused_beside_a_ple_table(tmp_path):
    """config.json carries one table-codebook marker; a PLE plus these would share it."""
    ple = {"prefix": "model.language_model.embed_tokens_per_layer", "codebook": "shell",
           "bpw": 4, "block_diagonal": False}
    with pytest.raises(ValueError, match="PLE"):
        _specs(tmp_path, embed_bpw=4, ple_spec=ple)


def test_refused_without_streaming(tmp_path):
    """Only the streaming save path reads the table from the shards row by row."""
    with pytest.raises(ValueError, match="--streaming"):
        _specs(tmp_path, lm_head_bpw=4, streaming=False)


# ---- encoding a table ----

def _table(rows=300, width=64, seed=0):
    torch.manual_seed(seed)
    return torch.randn(rows, width) * 0.02


def _reader(table):
    return table.shape[0], table.shape[1], lambda r0, r1: table[r0:r1]


def _spec(bpw=3, codebook="trellis"):
    return {"prefix": "lm_head", "codebook": codebook, "bpw": bpw,
            "block_diagonal": codebook == "trellis"}


def test_a_chunked_trellis_table_equals_one_pass():
    """Rows are independent sequences and the RHT seed is fixed, so splitting the table
    into chunks must not change a single byte. 300 rows in chunks of 128 crosses two
    boundaries and ends on a short chunk."""
    W = _table()
    arts, _ = _quantize_lookup_table(_spec(), _reader(W), device="cpu", codebook=None,
                                     chunk_rows=128)
    ref, _ = _quantize_ple_chunk_trellis(W, bpw=3, device="cpu")
    assert torch.equal(arts["trellis_packed"], ref["trellis_packed"])
    assert torch.equal(arts["Wscale"], ref["Wscale"])
    assert torch.equal(arts["SV"], ref["SV"])
    assert arts["rht_blocks"].tolist() == list(ref["_blocks_n"])
    assert arts["trellis_packed"].shape == (300, 64 * 3 // 16)


def test_the_encoded_table_decodes_to_the_source_rows():
    """The mechanism, not just the shapes: gathering rows back gives the source table."""
    W = _table()
    arts, avg_sqnr = _quantize_lookup_table(_spec(bpw=4), _reader(W), device="cpu",
                                            codebook=None, chunk_rows=128)
    from glq.trellis import TrellisCodebook
    cb = TrellisCodebook(variant=os.environ.get("GLQ_TRELLIS_VARIANT", "3inst"), K=4,
                         device="cpu")
    got = _dequant_embedding_rows_trellis(
        torch.arange(W.shape[0]), arts["trellis_packed"], arts["SV"], arts["Wscale"], cb,
        arts["rht_blocks"].tolist(), W.shape[1]).float()
    sqnr = 10 * torch.log10(W.pow(2).sum() / (W - got).pow(2).sum())
    assert sqnr > 15, f"decoded table SQNR {sqnr:.1f} dB: not the source table"
    assert abs(float(sqnr) - avg_sqnr) < 1.0
