"""Tests for HuggingFace Transformers integration."""

import logging

import pytest
import torch
import torch.nn as nn

# Skip all tests if transformers is not installed
transformers = pytest.importorskip("transformers")

from glq.hf_integration import GLQConfig, GLQQuantizer, replace_with_glq_linear
from glq.quantized_linear import E8RHTLinear


class TestGLQConfig:
    def test_defaults(self):
        cfg = GLQConfig()
        assert cfg.quant_method == "glq"
        assert cfg.codebook == "e8_shell"
        assert cfg.codesz == 8
        assert cfg.bpw == 2

    def test_custom_bpw(self):
        cfg = GLQConfig(bpw=4)
        assert cfg.bpw == 4

    def test_to_dict(self):
        cfg = GLQConfig(bpw=3)
        d = cfg.to_dict()
        assert d == {
            "quant_method": "glq",
            "codebook": "e8_shell",
            "codesz": 8,
            "bpw": 3,
        }


class TestReplaceWithGLQLinear:
    def test_replaces_linear(self):
        model = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
        )
        replaced = replace_with_glq_linear(model)
        assert replaced is True
        assert isinstance(model[0], E8RHTLinear)
        assert isinstance(model[2], E8RHTLinear)

    def test_preserves_non_linear(self):
        model = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.LayerNorm(32),
        )
        replace_with_glq_linear(model)
        assert isinstance(model[1], nn.ReLU)
        assert isinstance(model[2], nn.LayerNorm)

    def test_skips_lm_head(self):
        """Modules with 'lm_head' in name should not be replaced."""
        class ToyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.hidden = nn.Linear(64, 32)
                self.lm_head = nn.Linear(32, 1000)

        model = ToyModel()
        replace_with_glq_linear(model)
        assert isinstance(model.hidden, E8RHTLinear)
        assert isinstance(model.lm_head, nn.Linear)  # NOT replaced

    def test_preserves_dimensions(self):
        model = nn.Sequential(nn.Linear(48, 33))
        replace_with_glq_linear(model)
        layer = model[0]
        assert isinstance(layer, E8RHTLinear)
        assert layer.in_features == 48
        assert layer.out_features == 33

    def test_returns_false_when_nothing_replaced(self):
        model = nn.Sequential(nn.ReLU(), nn.LayerNorm(32))
        replaced = replace_with_glq_linear(model)
        assert replaced is False

    def test_nested_modules(self):
        """Replaces linear layers inside nested submodules."""
        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.attn = nn.Linear(64, 64)
                self.mlp = nn.Linear(64, 256)

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.block = Block()
                self.lm_head = nn.Linear(64, 1000)

        model = Model()
        replaced = replace_with_glq_linear(model)
        assert replaced is True
        assert isinstance(model.block.attn, E8RHTLinear)
        assert isinstance(model.block.mlp, E8RHTLinear)
        assert isinstance(model.lm_head, nn.Linear)  # skipped


class TestGLQConfigTrustRemoteCode:
    def test_to_dict_includes_trust_remote_code(self):
        cfg = GLQConfig(trust_remote_code=True)
        d = cfg.to_dict()
        assert d["trust_remote_code"] is True

    def test_to_dict_omits_trust_remote_code_when_false(self):
        cfg = GLQConfig(trust_remote_code=False)
        d = cfg.to_dict()
        assert "trust_remote_code" not in d


class TestGLQQuantizer:
    def test_init(self):
        cfg = GLQConfig()
        q = GLQQuantizer(cfg)
        assert q.quantization_config is cfg

    def test_validate_environment(self):
        q = GLQQuantizer(GLQConfig())
        q.validate_environment()  # should not raise

    def test_is_trainable(self):
        q = GLQQuantizer(GLQConfig())
        assert q.is_trainable is False

    def test_is_serializable(self):
        q = GLQQuantizer(GLQConfig())
        assert q.is_serializable() is True

    def test_process_before_loading_replaces(self):
        """_process_model_before_weight_loading replaces nn.Linear with E8RHTLinear."""
        model = nn.Sequential(nn.Linear(64, 32), nn.ReLU())
        q = GLQQuantizer(GLQConfig())
        result = q._process_model_before_weight_loading(model)
        assert result is model
        assert isinstance(model[0], E8RHTLinear)

    def test_process_before_loading_warns_no_replace(self, caplog):
        """Warns when no nn.Linear modules found."""
        model = nn.Sequential(nn.ReLU(), nn.LayerNorm(32))
        q = GLQQuantizer(GLQConfig())
        with caplog.at_level(logging.WARNING):
            q._process_model_before_weight_loading(model)
        assert "no nn.Linear" in caplog.text and "modules found" in caplog.text

    def test_process_after_loading_2bpw(self):
        """Attaches codebook to E8RHTLinear modules (2bpw, no codebook2)."""
        model = nn.Sequential(nn.Linear(64, 32))
        q = GLQQuantizer(GLQConfig(bpw=2))
        q._process_model_before_weight_loading(model)
        q._process_model_after_weight_loading(model)
        layer = model[0]
        assert isinstance(layer, E8RHTLinear)
        assert layer.codebook is not None
        assert layer.codebook2 is None

    def test_process_after_loading_3bpw(self):
        """3bpw attaches a small (256-entry) secondary codebook."""
        model = nn.Sequential(nn.Linear(64, 32))
        q = GLQQuantizer(GLQConfig(bpw=3))
        q._process_model_before_weight_loading(model)
        q._process_model_after_weight_loading(model)
        layer = model[0]
        assert layer.codebook is not None
        assert layer.codebook2 is not None
        assert layer.codebook2.CODEBOOK_SIZE == 256

    def test_process_after_loading_4bpw(self):
        """4bpw uses the full codebook as codebook2."""
        model = nn.Sequential(nn.Linear(64, 32))
        q = GLQQuantizer(GLQConfig(bpw=4))
        q._process_model_before_weight_loading(model)
        q._process_model_after_weight_loading(model)
        layer = model[0]
        assert layer.codebook is not None
        assert layer.codebook2 is layer.codebook


class TestCheckpointShapedBuffers:
    """GLQ registers several buffers at a placeholder size and takes the real one from the
    checkpoint: gate/up expert landing pads (size 0), ``trellis_packed2`` and ``tlut`` (size
    0 until a 5-8 bpw build fills them). transformers 5.22 accepted any shape while a
    quantizer was active. transformers main (5.25.0.dev0, ``set_param_for_module``) records
    a mismatch unless ``param_needs_quantization`` says the tensor is a quantized one, and
    then ``from_pretrained`` raises. bnb 4-bit and mxfp4 answer True for their packed
    tensors for the same reason."""

    @staticmethod
    def _model():
        from glq.quantized_linear import TrellisRHTEmbedding
        m = nn.Module()
        m.proj = E8RHTLinear(64, 32, bias=True, codebook_type="trellis")
        m.embed = TrellisRHTEmbedding(8, 32, bpw=3)
        m.norm = nn.LayerNorm(32)
        m.plain = nn.Linear(4, 4)
        return m

    @pytest.mark.parametrize("key", ["proj.trellis_packed", "proj.trellis_packed2",
                                     "proj.tlut", "proj.SU", "proj.Wscale",
                                     "embed.trellis_packed"])
    def test_glq_buffers_are_quantized_params(self, key):
        q = GLQQuantizer(GLQConfig(codebook="trellis"))
        assert q.pre_quantized
        assert q.param_needs_quantization(self._model(), key) is True

    @pytest.mark.parametrize("key", ["proj.bias", "norm.weight", "plain.weight"])
    def test_other_tensors_keep_the_shape_check(self, key):
        """A wrong shape anywhere else is still a real error worth reporting."""
        q = GLQQuantizer(GLQConfig(codebook="trellis"))
        assert q.param_needs_quantization(self._model(), key) is False

    def test_nothing_is_quantized_on_load(self):
        """GLQ cannot quantize at load time: with pre_quantized False, answering True would
        ask transformers for a quantize op GLQ does not have."""
        q = GLQQuantizer(GLQConfig(codebook="trellis"), pre_quantized=False)
        assert q.param_needs_quantization(self._model(), "proj.trellis_packed") is False

    def test_the_loader_fills_a_size_zero_pad(self):
        """transformers' own per-tensor setter, on the shape that failed: a [8, 32] payload
        into a pad registered at size 0."""
        cml = pytest.importorskip("transformers.core_model_loading")
        from transformers.utils.loading_report import LoadStateDictInfo
        import dataclasses
        kinds = {f.name: f.type for f in dataclasses.fields(LoadStateDictInfo)}
        info = LoadStateDictInfo(**{
            n: ({} if "dict" in str(t) else [] if "list" in str(t) else set())
            for n, t in kinds.items()})
        model = self._model()
        assert model.proj.trellis_packed.numel() == 0
        payload = torch.arange(8 * 32, dtype=torch.int16).reshape(8, 32)
        cml.set_param_for_module(model, "proj.trellis_packed", payload, info,
                                 GLQQuantizer(GLQConfig(codebook="trellis")))
        assert not info.mismatched_keys, info.mismatched_keys
        assert torch.equal(model.proj.trellis_packed, payload)


class _ConfigWithDeprecatedAlias:
    """A model config shaped like transformers 5.x: `dtype` is the field, and `torch_dtype`
    is a deprecated alias whose every read logs "`torch_dtype` is deprecated! Use `dtype`
    instead!". Reading it here fails the test, so the warning cannot come back unnoticed."""

    def __init__(self, dtype):
        self.dtype = dtype

    @property
    def torch_dtype(self):
        raise AssertionError("read the deprecated config.torch_dtype alias")


class TestComputeDtype:
    def test_loading_does_not_read_the_deprecated_torch_dtype(self):
        model = nn.Sequential(nn.Linear(64, 32))
        model.config = _ConfigWithDeprecatedAlias(torch.float16)
        q = GLQQuantizer(GLQConfig(bpw=2))
        q._process_model_before_weight_loading(model)
        q._process_model_after_weight_loading(model)
        assert model[0].codebook is not None

    @pytest.mark.parametrize("declared, expected", [
        (torch.float16, torch.float16), ("float16", torch.float16),
        ("bfloat16", torch.bfloat16), (None, torch.bfloat16)])
    def test_an_embedding_computes_in_the_configs_dtype(self, declared, expected):
        from glq.quantized_linear import E8RHTEmbedding
        model = nn.Sequential(E8RHTEmbedding(num_embeddings=64, embedding_dim=32,
                                             embed_scale=1.0))
        model.config = _ConfigWithDeprecatedAlias(declared)
        q = GLQQuantizer(GLQConfig(bpw=2))
        q._process_model_after_weight_loading(model)
        assert model[0]._compute_dtype == expected
