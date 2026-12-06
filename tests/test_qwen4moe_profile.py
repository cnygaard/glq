"""Qwen4 MoE (Qwen/Qwen4-35B-A3B, model_type ``qwen4_moe``): the quantize profile.

transformers 5.26 implements ``Qwen4MoeForConditionalGeneration`` as subclasses of the Qwen4Exp
classes with no overridden layers, and vLLM main serves it with its Qwen4Exp model class. So the
module tree, the stacked experts, the sparse-attention indexer, mRoPE, the hyper-connections and
the PLE n-gram table are the ones the Qwen4Exp profile already handles; these tests pin that the
new architecture name reaches the same machinery, and check the parts that differ against the
real checkpoint's shapes (``tests/models/qwen4_35b_a3b.json``, read from its safetensors headers).

Without a profile the walk falls back to the default: it finds no stacked experts (57% of the
model), never quantizes the PLE table (36%), and the run still reports success.
"""
from __future__ import annotations

import json
import os
import re
from types import SimpleNamespace

import pytest

from glq import quantize_model as qm

ARCH = "Qwen4MoeForConditionalGeneration"
QWEN4EXP = "Qwen4ExpForConditionalGeneration"
MANIFEST = os.path.join(os.path.dirname(__file__), "models", "qwen4_35b_a3b.json")


def _shapes():
    with open(MANIFEST) as f:
        return json.load(f)["shapes"]


def test_profile_is_registered():
    assert ARCH in qm._MODEL_PROFILES, "no profile: the walk falls back to the default"


@pytest.mark.parametrize("key", [
    "layers_attr", "embed_attr", "rotary_attr", "sd_prefix", "trust_remote_code",
    "forward_kwargs", "multimodal_text", "stacked_experts", "causal_mask", "skip_linears",
])
def test_shares_the_qwen4exp_machinery(key):
    """Same classes underneath, so the same module paths, the same experts container, the same
    indexer mask and the same skip set (vLLM builds the same layers unquantized)."""
    assert qm._MODEL_PROFILES[ARCH].get(key) == qm._MODEL_PROFILES[QWEN4EXP].get(key)


def test_streaming_is_mandatory():
    """transformers drops ``mtp.*`` on load here too (``_keys_to_ignore_on_load_unexpected``),
    so only the streaming path keeps the 1.60 GiB MTP head."""
    p = qm._MODEL_PROFILES[ARCH]
    with pytest.raises(ValueError, match="streaming"):
        qm._require_streaming_for_wrapper(ARCH, p, streaming=False)
    qm._require_streaming_for_wrapper(ARCH, p, streaming=True)


def test_stacked_experts_are_enabled():
    """The routed experts are 60 GiB of the 105.8 GiB checkpoint, stored as 3-D parameters."""
    assert qm._stacked_experts_enabled(ARCH, qm._MODEL_PROFILES[ARCH]) is True


# ---- the PLE n-gram table, checked against the real checkpoint ---------------------------

def _spec():
    return qm._ple_embed_spec(ARCH, qm._MODEL_PROFILES[ARCH],
                              SimpleNamespace(text_config=SimpleNamespace()))


def test_ple_descriptor_names_the_real_table(monkeypatch):
    """Every shard the descriptor will read must exist in the checkpoint, on the layer it names.

    A wrong layer index or shard count is silent: the PLE step quantizes nothing (or fails hours
    in), and the 38 GiB table ships bf16."""
    monkeypatch.delenv("GLQ_PLE_BPW", raising=False)
    spec = _spec()
    assert spec is not None
    m = re.fullmatch(r"(.*\.layers\.)(\d+)(\..*)", spec["prefix"])
    assert m, spec["prefix"]
    layer = int(m.group(2))
    shapes = _shapes()
    pattern = f"{m.group(1)}{{i}}{m.group(3)}"
    shard_keys = {k: v for k, v in shapes.items() if k.startswith(pattern + ".shard_")}
    assert len(shard_keys) == spec["shards"] == 128
    for k, v in shard_keys.items():
        assert v["ranges"] == [[layer, layer]], f"{k} lives on {v['ranges']}, not layer {layer}"
        assert v["shape"] == [1250028, 128]


def test_ple_table_is_trellis_at_4_bpw(monkeypatch):
    """The table is 36% of the checkpoint, so its rate is chosen here rather than inherited:
    4 bpw (Flash-Next's real rows measured 17.5 dB at 3 bpw against ~23.3 dB at 4). Rows are
    128 wide, so block-diagonal RHT pads nothing; trellis needs it either way."""
    monkeypatch.delenv("GLQ_PLE_BPW", raising=False)
    spec = _spec()
    assert spec["codebook"] == "trellis"
    assert spec["block_diagonal"] is True
    assert spec["bpw"] == 4


def test_the_qwen4exp_ple_default_is_unchanged(monkeypatch):
    """Flash-Next re-quantizes must stay byte-identical: its descriptor keeps 3 bpw."""
    monkeypatch.delenv("GLQ_PLE_BPW", raising=False)
    spec = qm._ple_embed_spec(QWEN4EXP, qm._MODEL_PROFILES[QWEN4EXP],
                              SimpleNamespace(text_config=SimpleNamespace()))
    assert spec["bpw"] == 3


# ---- the skip set against the real shapes --------------------------------------------------

def _decoder_matrices():
    """Every 2-D ``.weight`` inside a decoder layer, as ``(sublayer name, out rows)``."""
    out = {}
    for key, v in _shapes().items():
        m = re.fullmatch(r"model\.language_model\.layers\.\{i\}\.(.+)\.weight", key)
        if m and len(v["shape"]) == 2 and "ngram_embedding" not in key:
            out[m.group(1)] = v["shape"][0]
    return out


def test_every_unservable_matrix_is_skipped():
    """Trellis decodes output rows in groups of 32, so a matrix whose row count is not a multiple
    of 32 cannot serve. In this checkpoint that is ``shared_expert_gate`` [1, 2048] and
    ``block_inject_weight`` [4, 8192]."""
    skip = qm._MODEL_PROFILES[ARCH]["skip_linears"]
    bad = {n: rows for n, rows in _decoder_matrices().items()
           if rows % 32 and not qm._skip_match(n, skip)}
    assert not bad, f"would be quantized but cannot serve: {bad}"


def test_the_large_matrices_are_still_quantized():
    """The skip set must not reach the attention, GDN, shared-expert or PLE projections."""
    skip = qm._MODEL_PROFILES[ARCH]["skip_linears"]
    for name in ("self_attn.q_proj", "self_attn.o_proj", "linear_attn.in_proj_qkv",
                 "linear_attn.out_proj", "mlp.shared_expert.down_proj", "ple.key_proj",
                 "ple.value_proj"):
        assert name in _decoder_matrices(), f"{name} is not in the checkpoint"
        assert not qm._skip_match(name, skip), f"{name} would be left bf16"


# ---- the tokenizer -------------------------------------------------------------------------

def test_calibration_uses_the_compat_tokenizer():
    """The repo's root tokenizer is ``Qwen4Tokenizer`` from ``tokenization_qwen4.py`` (remote
    code, tiktoken). Its ``tokenizer-compat/`` folder holds a standard tokenizer.json with the
    same vocabulary, which loads without running the repo's code."""
    assert qm._MODEL_PROFILES[ARCH].get("tokenizer_subfolder") == "tokenizer-compat"


def _repo_like_qwen4(root):
    """A local repo laid out like Qwen4-35B-A3B's: the root names a tokenizer class transformers
    does not have and carries no tokenizer.json, and ``tokenizer-compat/`` holds a standard one."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    vocab = {"<unk>": 0, "hello": 1, "world": 2}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>").save_pretrained(
        str(root / "tokenizer-compat"))
    (root / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "Qwen4Tokenizer"}))


def test_the_compat_tokenizer_loads_where_the_root_cannot(tmp_path):
    pytest.importorskip("transformers")
    from transformers import AutoTokenizer
    _repo_like_qwen4(tmp_path)
    with pytest.raises(Exception):
        AutoTokenizer.from_pretrained(str(tmp_path))   # the failure the profile avoids
    tok = qm._load_tokenizer(str(tmp_path), qm._MODEL_PROFILES[ARCH], trust_remote_code=False)
    assert tok("hello world").input_ids == [1, 2]


def test_tokenizer_source_follows_the_profile():
    p = qm._MODEL_PROFILES[ARCH]
    assert qm._tokenizer_subfolder(p, trust_remote_code=False) == "tokenizer-compat"
    # With remote code allowed, the repo's own tokenizer is the one to use.
    assert qm._tokenizer_subfolder(p, trust_remote_code=True) is None
    # Every other profile keeps the root, as before.
    assert qm._tokenizer_subfolder(qm._MODEL_PROFILES[QWEN4EXP], trust_remote_code=False) is None
    assert qm._tokenizer_subfolder({}, trust_remote_code=False) is None
