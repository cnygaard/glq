"""Calibration kwargs that follow what the installed transformers' own model forward builds.

transformers 5.26.0 changed two things the per-layer calibration forward has to reproduce:

* LFM2-MoE's rotary module moved from ``model.pos_emb`` to ``model.rotary_emb`` (same class,
  same call), so a profile may name more than one path.
* Layers of type ``indexed_attention`` (Kolibri 1.1, GLM-5, Qwen4Exp) get
  ``create_compression_mask(...)`` -- a long ``[B, S+1]`` of cumulative token counts -- where
  5.25 gave a bool mask. The indexer does arithmetic on it, so a bool mask raises. 5.26's
  ``masking_utils.LAYER_PATTERN_TO_MASK_FUNCTION_MAPPING["indexed_attention"]`` names the
  function; 5.25's names ``create_causal_mask``.

The mapping is simulated with monkeypatch, so both versions are tested whichever transformers
is installed. The real-model parity tests (`test_kolibri_1_1_profile.py`,
`test_glm5_next_profile.py`, `test_lfm2_moe_profile.py`) check the result against the model.
"""
from __future__ import annotations

import types

import pytest
import torch

from glq import quantize_model as qm

mu = pytest.importorskip("transformers.masking_utils")

S = 6


# ------------------------------------------------------------------------------ rotary

def _tree(**leaves):
    """text_model.model.<leaf> for each leaf given."""
    return types.SimpleNamespace(model=types.SimpleNamespace(**leaves))


def test_a_tuple_rotary_attr_takes_the_first_path_that_resolves():
    new, old = object(), object()
    prof = {"rotary_attr": ("model.rotary_emb", "model.pos_emb"), "layers_attr": "model.layers"}
    assert qm.get_rotary_emb(_tree(rotary_emb=new), prof) is new        # transformers >= 5.26
    assert qm.get_rotary_emb(_tree(pos_emb=old), prof) is old           # <= 5.25
    assert qm.get_rotary_emb(_tree(rotary_emb=new, pos_emb=old), prof) is new


def test_a_tuple_rotary_attr_names_every_path_when_none_resolves():
    prof = {"rotary_attr": ("model.rotary_emb", "model.pos_emb"), "layers_attr": "model.layers"}
    with pytest.raises(AttributeError, match="model.rotary_emb.*model.pos_emb"):
        qm.get_rotary_emb(_tree(other=1), prof)


def test_a_string_rotary_attr_resolves_as_before():
    rot = object()
    assert qm.get_rotary_emb(_tree(rotary_emb=rot), {"rotary_attr": "model.rotary_emb"}) is rot
    with pytest.raises(AttributeError):
        qm.get_rotary_emb(_tree(pos_emb=rot), {"rotary_attr": "model.rotary_emb"})


# ------------------------------------------------------------------------------ masks

def _cfg(layer_types):
    return types.SimpleNamespace(layer_types=list(layer_types), sliding_window=3)


class _Rotary:
    def __call__(self, h, position_ids=None):
        return torch.zeros(1), torch.zeros(1)


def _kwargs(profile, layer_types, layer_idx):
    h = torch.zeros(1, S, 8)
    return qm._build_forward_kwargs(profile, h, _Rotary(), layer_idx=layer_idx,
                                    cfg=_cfg(layer_types))


KOLIBRI_1_1 = qm._MODEL_PROFILES["Kolibri1_1ForCausalLM"]
GLM5 = qm._MODEL_PROFILES["Glm5NextForConditionalGeneration"]
QWEN4EXP = qm._MODEL_PROFILES["Qwen4ExpForConditionalGeneration"]


@pytest.fixture
def new_mapping(monkeypatch):
    """transformers >= 5.26: indexed_attention -> create_compression_mask. Recorded, so the
    test sees exactly what glq asked for."""
    calls = []

    def create_compression_mask(config, inputs_embeds, attention_mask, cache=None, **kw):
        calls.append(dict(config=config, inputs_embeds=inputs_embeds,
                          attention_mask=attention_mask, cache=cache, **kw))
        b, s = inputs_embeds.shape[:2]
        return torch.arange(s + 1).expand(b, -1).contiguous()

    monkeypatch.setattr(mu, "create_compression_mask", create_compression_mask, raising=False)
    mapping = dict(getattr(mu, "LAYER_PATTERN_TO_MASK_FUNCTION_MAPPING", {}))
    mapping["indexed_attention"] = create_compression_mask
    monkeypatch.setattr(mu, "LAYER_PATTERN_TO_MASK_FUNCTION_MAPPING", mapping, raising=False)
    return calls


@pytest.fixture
def old_mapping(monkeypatch):
    """transformers <= 5.25: indexed_attention -> a causal mask, and no compression mask."""
    mapping = dict(getattr(mu, "LAYER_PATTERN_TO_MASK_FUNCTION_MAPPING", {}))
    mapping["indexed_attention"] = getattr(mu, "create_causal_mask")
    monkeypatch.setattr(mu, "LAYER_PATTERN_TO_MASK_FUNCTION_MAPPING", mapping, raising=False)
    monkeypatch.delattr(mu, "create_compression_mask", raising=False)


@pytest.mark.parametrize("profile", [KOLIBRI_1_1, GLM5, QWEN4EXP],
                         ids=["kolibri_1_1", "glm5_next", "qwen4exp"])
def test_an_indexed_layer_gets_the_compression_mask(new_mapping, profile):
    kw = _kwargs(profile, ["sliding_attention", "indexed_attention"], 1)
    m = kw["attention_mask"]
    assert m.dtype == torch.long and tuple(m.shape) == (1, S + 1)
    assert torch.equal(m[0], torch.arange(S + 1))
    (call,) = new_mapping
    assert call["attention_mask"] is None and call["cache"] is None
    assert call["inputs_embeds"].shape[:2] == (1, S)


def test_the_real_compression_mask_is_the_cumulative_count():
    """On a transformers that has it, the real helper gives what the fake above returns."""
    build = getattr(mu, "create_compression_mask", None)
    if build is None or mu.LAYER_PATTERN_TO_MASK_FUNCTION_MAPPING.get("indexed_attention") \
            is not build:
        pytest.skip("this transformers builds no compression mask (<= 5.25)")
    kw = _kwargs(KOLIBRI_1_1, ["sliding_attention", "indexed_attention"], 1)
    assert torch.equal(kw["attention_mask"], torch.arange(S + 1)[None])


def test_with_the_old_mapping_an_indexed_layer_keeps_its_old_mask(old_mapping):
    kw = _kwargs(KOLIBRI_1_1, ["sliding_attention", "indexed_attention"], 1)
    assert kw["attention_mask"].dtype == torch.bool and kw["attention_mask"].dim() == 4
    kw = _kwargs(GLM5, ["linear_attention", "indexed_attention"], 1)
    assert torch.equal(kw["attention_mask"], torch.ones(1, S, dtype=torch.bool))


@pytest.mark.parametrize("mapping", ["new_mapping", "old_mapping"])
def test_sliding_and_linear_layers_keep_their_masks(request, mapping):
    request.getfixturevalue(mapping)
    sliding = _kwargs(KOLIBRI_1_1, ["sliding_attention", "indexed_attention"], 0)["attention_mask"]
    assert sliding.dtype == torch.bool and sliding.dim() == 4
    linear = _kwargs(GLM5, ["linear_attention", "indexed_attention"], 0)["attention_mask"]
    assert torch.equal(linear, torch.ones(1, S, dtype=torch.bool))
    if mapping == "new_mapping":
        assert request.getfixturevalue("new_mapping") == []    # never asked for a non-indexed layer


def test_glq_never_passes_the_deprecated_torch_dtype_keyword():
    """transformers 5 renamed `from_pretrained(torch_dtype=...)` to `dtype=` and logs
    "`torch_dtype` is deprecated! Use `dtype` instead!" on every load that uses the old name
    (seen in every SmolLM2 quantize log, on 5.19 and 5.26). Scans the source, so a call that
    only runs on a GPU box or a real checkpoint is covered too."""
    import ast
    import pathlib
    root = pathlib.Path(qm.__file__).resolve().parents[1]
    found = []
    for pkg in ("glq", "glq_vllm"):
        for path in sorted((root / pkg).rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
                if isinstance(node, ast.Call) and any(k.arg == "torch_dtype"
                                                      for k in node.keywords):
                    found.append(f"{path.relative_to(root)}:{node.lineno}")
    assert not found, f"calls passing torch_dtype=: {found}"


def test_an_indexed_layer_gets_the_compression_mask_whatever_the_profile(new_mapping):
    """Keyed on the layer type, not on a profile flag: a layer of type `indexed_attention` gets
    the compression mask even on a profile that passes no mask, because that is what the
    model's own forward hands every such layer on this transformers."""
    kw = _kwargs({}, ["indexed_attention"], 0)
    assert kw["attention_mask"].dtype == torch.long


# ------------------------------------------------------------------------------ the cache keyword

class _Gemma4Rotary:
    def __call__(self, h, position_ids=None, layer_type=None):
        return torch.zeros(1), torch.zeros(1)


def test_gemma4_calibration_passes_no_cache_keyword():
    """transformers 5.25 renamed the decoder layers' `past_key_values` to `cache`, and its
    `deprecate_kwarg` warns (FutureWarning) whenever the old name is passed, even as None:
    once per layer per calibration sample. Both names default to None on 5.22.2 and 5.25.1,
    so calibration leaves the cache out instead of picking a name."""
    cfg = types.SimpleNamespace(text_config=types.SimpleNamespace(
        layer_types=["sliding_attention", "full_attention"]))
    kw = qm._build_forward_kwargs({"forward_kwargs": "gemma4"}, torch.zeros(1, S, 8),
                                  _Gemma4Rotary(), layer_idx=1, cfg=cfg)
    assert "past_key_values" not in kw and "cache" not in kw, sorted(kw)
