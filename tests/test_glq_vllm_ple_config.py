"""The vLLM quant config must carry the PLE markers, not just the weight ones.

There are two GLQConfig classes — glq.hf_integration's (which writes config.json) and
glq_vllm.config's GLQvLLMConfig (which reads it). Adding a field to the writer does nothing
for the reader, and the failure is indirect: get_quant_method falls back to "shell",
create_weights registers Qidxs [vocab, n_pad/8], and the mismatch only surfaces much later
as a bare `assert param.data.shape == loaded_weight.shape` inside vLLM's embedding loader
with no mention of GLQ at all. Observed exactly that on an L40S.
"""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

config = pytest.importorskip("glq_vllm.config",
                             reason="vLLM not installed (CPU dev box)")


def _cfg(**over):
    # trellis_layout="kernel" is required: a 3inst config without it is rejected as a
    # pre-kernel natural-layout checkpoint, which is a separate guard from anything here.
    base = {"bpw": 4, "codebook": "trellis", "variant": "3inst", "layer_bpw": {},
            "trellis_layout": "kernel"}
    base.update(over)
    return config.GLQvLLMConfig.from_config(base)


def test_the_ple_markers_round_trip_from_config_json():
    c = _cfg(ple_codebook="trellis", ple_bpw=4)
    assert getattr(c, "ple_codebook", None) == "trellis"
    assert getattr(c, "ple_bpw", None) == 4


def test_absent_markers_mean_shell():
    """Every published gemma-4 checkpoint predates these keys and must keep loading."""
    c = _cfg()
    assert getattr(c, "ple_codebook", None) in (None, "shell")


def test_the_ple_bpw_is_independent_of_the_weight_bpw():
    """A 3 bpw model can carry a 4 bpw table. Reusing the weight bpw would size the packed
    buffer wrongly, which surfaces as an opaque shape assertion in vLLM's loader."""
    c = _cfg(bpw=3, ple_codebook="trellis", ple_bpw=4)
    assert c.bpw == 3 and getattr(c, "ple_bpw", None) == 4


# ---- clef-flash: embed_tokens and lm_head as GLQ lookup tables ----
#
# vLLM builds clef-flash (ClefFlashForJointSchema, a Qwen3_5ForConditionalGeneration) with its
# language model under `language_model`, so it asks about `language_model.lm_head` and
# `language_model.model.embed_tokens`. The checkpoint, and so `layer_bpw`, spells them `lm_head`
# and `model.language_model.embed_tokens` (vLLM's weight mapper renames `lm_head.` to
# `language_model.lm_head.`). A miss is not an error anywhere: the table gets
# UnquantizedEmbeddingMethod, which expects `.weight`, and the GLQ tensors have nowhere to go.

CLEF_TABLES = {"lm_head": 3, "model.language_model.embed_tokens": 4,
               "model.language_model.layers.0.mlp.down_proj": 4}


def test_a_clef_lm_head_resolves_to_its_checkpoint_name():
    c = _cfg(ple_codebook="trellis", layer_bpw=dict(CLEF_TABLES))
    assert c._lookup_bpw("language_model.lm_head") == 3
    assert c._lookup_bpw("language_model.model.embed_tokens") == 4


def test_each_clef_table_gets_its_own_rate():
    """No `ple_bpw` in a clef config: each table's rate is its own `layer_bpw` entry, so the
    two tables may sit on different rungs."""
    c = _cfg(ple_codebook="trellis", layer_bpw=dict(CLEF_TABLES))
    lm = c.embedding_quant_method("language_model.lm_head")
    em = c.embedding_quant_method("language_model.model.embed_tokens")
    assert (lm.codebook, lm.bpw) == ("trellis", 3)
    assert (em.codebook, em.bpw) == ("trellis", 4)


def test_an_unquantized_lm_head_stays_unquantized():
    """Every existing checkpoint: lm_head bf16, so vLLM must keep its own method for it."""
    c = _cfg(layer_bpw={"model.language_model.layers.0.mlp.down_proj": 4})
    assert c._lookup_bpw("language_model.lm_head") is None
    assert c.embedding_quant_method("language_model.lm_head") is None


def test_the_lm_head_alias_reaches_nothing_else():
    """The alias is for `language_model.lm_head` alone. Stripping `language_model.` in general
    would let a wrapped decoder layer pick up a plain checkpoint's `model.layers.N` entry."""
    c = _cfg(layer_bpw={"model.layers.0.mlp.down_proj": 4, "lm_head": 4})
    assert c._lookup_bpw("language_model.model.layers.0.mlp.down_proj") is None
    assert c._lookup_bpw("language_model.lm_head_extra") is None
