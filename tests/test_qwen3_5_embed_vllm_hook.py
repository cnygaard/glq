"""Routing GLQ into Qwen3.5's token embedding under vLLM (clef-flash's --embed-bpw).

Every other quantized layer reaches GLQ through ``QuantizationConfig.get_quant_method``.
Qwen3.5's ``embed_tokens`` does not: vLLM 0.33's ``Qwen3_5Model.__init__`` builds it as

    self.embed_tokens = VocabParallelEmbedding(self.vocab_size, config.hidden_size)

with no ``quant_config`` and no ``prefix`` (Llama and Qwen3 pass both). So the layer gets
``UnquantizedEmbeddingMethod`` and a clef-flash checkpoint with a GLQ embedding table fails at
load: "There is no module or parameter named 'embed_tokens.SV' in Qwen3_5Model". The same
shape of problem as Qwen4Exp's PLE table (``tests/test_qwen4exp_ple_vllm_hook.py``), but with no
helper to wrap, so the hook wraps the constructor.

These assert the mechanism -- which kwargs reach the embedding constructor, and that the
module is left as found -- because "the model loaded" says nothing about a checkpoint whose
embedding was never quantized.
"""
from __future__ import annotations

import os
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

pytest.importorskip("vllm", reason="vLLM not installed (CPU dev box)")

from glq_vllm import _qwen3_5_embed as hook  # noqa: E402
from glq_vllm import config  # noqa: E402


def _glq(layer_bpw):
    return config.GLQvLLMConfig.from_config(
        {"bpw": 4, "codebook": "trellis", "variant": "3inst", "trellis_layout": "kernel",
         "layer_bpw": dict(layer_bpw), "ple_codebook": "trellis"})


CLEF = {"model.language_model.embed_tokens": 4, "lm_head": 4,
        "model.language_model.layers.0.mlp.down_proj": 4}
#: What vLLM passes Qwen3_5Model inside Qwen3_5ForConditionalGeneration.
PREFIX = "language_model.model"


class _Recorder:
    """Stands in for VocabParallelEmbedding: records how it was constructed."""
    calls: list = []

    def __init__(self, *args, **kwargs):
        _Recorder.calls.append((args, kwargs))


def _fake_model_module():
    """A module whose model class builds embed_tokens exactly as vLLM 0.33's Qwen3_5Model."""
    mod = types.ModuleType("fake_qwen3_5")
    mod.VocabParallelEmbedding = _Recorder

    class Model:
        def __init__(self, *, vllm_config, prefix=""):
            self.embed_tokens = mod.VocabParallelEmbedding(248320, 4096)

    mod.Model = Model
    return mod


def _vllm_config(quant_config):
    return types.SimpleNamespace(quant_config=quant_config)


def setup_function(_):
    _Recorder.calls = []


def test_a_glq_embedding_table_gets_the_quant_config_and_its_prefix():
    mod = _fake_model_module()
    assert hook.install(cls=mod.Model, module=mod)
    qc = _glq(CLEF)
    mod.Model(vllm_config=_vllm_config(qc), prefix=PREFIX)
    (args, kwargs), = _Recorder.calls
    assert args == (248320, 4096)
    assert kwargs == {"quant_config": qc, "prefix": f"{PREFIX}.embed_tokens"}


def test_the_routing_is_reported_in_the_serve_log(capsys):
    """One ``glq[<prefix>]:`` line, like the expert arena's, so a serve log shows the hook
    engaged instead of leaving it to be inferred from the footprint."""
    mod = _fake_model_module()
    hook.install(cls=mod.Model, module=mod)
    mod.Model(vllm_config=_vllm_config(_glq(CLEF)), prefix=PREFIX)
    out = capsys.readouterr().out
    assert f"glq[{PREFIX}.embed_tokens]: " in out
    mod.Model(vllm_config=_vllm_config(_glq({"lm_head": 4})), prefix=PREFIX)
    assert "embed_tokens" not in capsys.readouterr().out


def test_an_unquantized_embedding_is_built_as_vllm_builds_it():
    """Every existing checkpoint (Arete, the published clef builds): embed_tokens is bf16, so
    the constructor call must be byte-for-byte vLLM's own."""
    mod = _fake_model_module()
    hook.install(cls=mod.Model, module=mod)
    mod.Model(vllm_config=_vllm_config(_glq({"lm_head": 4})), prefix=PREFIX)
    (_, kwargs), = _Recorder.calls
    assert kwargs == {}


def test_another_quantization_is_left_alone():
    mod = _fake_model_module()
    hook.install(cls=mod.Model, module=mod)
    mod.Model(vllm_config=_vllm_config(object()), prefix=PREFIX)
    mod.Model(vllm_config=_vllm_config(None), prefix=PREFIX)
    assert [kw for _, kw in _Recorder.calls] == [{}, {}]


def test_the_module_name_is_restored_even_when_construction_fails():
    mod = _fake_model_module()

    class Boom:
        def __init__(self, *, vllm_config, prefix=""):
            mod.VocabParallelEmbedding(1, 1)
            raise RuntimeError("boom")

    hook.install(cls=Boom, module=mod)
    with pytest.raises(RuntimeError, match="boom"):
        Boom(vllm_config=_vllm_config(_glq(CLEF)), prefix=PREFIX)
    assert mod.VocabParallelEmbedding is _Recorder


def test_an_explicit_quant_config_is_not_overridden():
    """If vLLM starts passing quant_config itself, its call wins: no double injection."""
    mod = _fake_model_module()

    class Fixed:
        def __init__(self, *, vllm_config, prefix=""):
            mod.VocabParallelEmbedding(10, 4, quant_config="theirs", prefix="their.prefix")

    hook.install(cls=Fixed, module=mod)
    Fixed(vllm_config=_vllm_config(_glq(CLEF)), prefix=PREFIX)
    (_, kwargs), = _Recorder.calls
    assert kwargs == {"quant_config": "theirs", "prefix": "their.prefix"}


def test_an_omitted_vllm_config_is_read_from_the_ambient_one(monkeypatch):
    """vLLM's @support_torch_compile __init__ takes ``vllm_config=None`` and falls back to
    ``get_current_vllm_config()``; the hook must accept the same call and decide on the same
    config, then pass the call through unchanged."""
    import vllm.config
    qc = _glq(CLEF)
    monkeypatch.setattr(vllm.config, "get_current_vllm_config", lambda: _vllm_config(qc))
    mod = types.ModuleType("fake_qwen3_5")
    mod.VocabParallelEmbedding = _Recorder
    seen = {}

    class Model:
        def __init__(self, *, vllm_config=None, prefix=""):
            seen["vllm_config"] = vllm_config
            self.embed_tokens = mod.VocabParallelEmbedding(248320, 4096)

    hook.install(cls=Model, module=mod)
    Model(prefix=PREFIX)
    (_, kwargs), = _Recorder.calls
    assert kwargs == {"quant_config": qc, "prefix": f"{PREFIX}.embed_tokens"}
    assert seen["vllm_config"] is None


def test_install_is_idempotent_and_keeps_the_original():
    mod = _fake_model_module()
    original = mod.Model.__init__
    assert hook.install(cls=mod.Model, module=mod)
    wrapped = mod.Model.__init__
    assert hook.install(cls=mod.Model, module=mod)
    assert mod.Model.__init__ is wrapped
    assert wrapped._glq_wrapped and wrapped._glq_original is original


def test_the_real_vllm_seam_is_hooked():
    """The real class, after the plugin's install(): wrapped, and the call it relies on is still
    in vLLM's constructor. A vLLM that renames the class or stops calling
    VocabParallelEmbedding there turns this hook into a no-op; that must fail here, not as a
    load error naming embed_tokens.SV.

    The class source, not ``_glq_original``'s: ``@support_torch_compile`` replaces
    ``__init__`` with its own wrapper and keeps the model's constructor in a closure. The
    hook sits outside that wrapper, so the swap covers the whole construction."""
    import inspect
    qwen3_5 = pytest.importorskip("vllm.model_executor.models.qwen3_5")
    hook.install()
    init = qwen3_5.Qwen3_5Model.__init__
    assert getattr(init, "_glq_wrapped", False)
    src = inspect.getsource(qwen3_5.Qwen3_5Model)
    assert "self.embed_tokens = VocabParallelEmbedding(" in src
    assert hasattr(qwen3_5, "VocabParallelEmbedding")
