"""Routing GLQ into Qwen4Exp's per-layer-embedding table under vLLM.

Every other quantized layer reaches us through
``QuantizationConfig.get_quant_method``. Qwen4Exp's n-gram table does not: vLLM builds
it with an **explicitly passed** method,

    self.ngram_embedding = PLEVocabParallelEmbedding(
        padded_vocab_size, self.head_dim, ...,
        quant_method=_get_ple_embedding_quant_method(quant_config, f"{prefix}.ngram_embedding"))

and that helper accepts exactly one quantization::

    \"\"\"Select global-scale FP8 only for quantized PLE checkpoint shards.\"\"\"
    if not isinstance(quant_config, Fp8Config):
        return None

So GLQ's config is never consulted, ``VocabParallelEmbedding.__init__`` falls back to
``UnquantizedEmbeddingMethod``, and the table is built **dense in bf16**. For
Qwen3.8-Flash-Next that is a single ``torch.empty(320_001_536, 160)`` = **95.37 GiB**,
which OOMs a 94.97 GiB card at load with a traceback that never mentions GLQ.

These pin the wrapper that fixes it. They assert the *mechanism* — which method class
comes back — because "the model loaded" is exactly what a silent fall-through to dense
bf16 also looks like, right up until the allocator gives out.

vLLM 0.30.0 MOVED this dispatch point: the helper above was deleted and replaced by
``Qwen4ExpPLEEmbeddingMethod.from_quant_config`` in a new ``ngram_embedding`` module, and
the decline path changed from "return None so vLLM falls back" to "raise
NotImplementedError for any non-Fp8Config". So these tests resolve the dispatch point at
import time rather than naming one — hardcoding either version is the exact brittleness
that let the rename go unnoticed.
"""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# vLLM is absent from the torch-only CI environment, and the Qwen4Exp PLE module only
# exists on builds new enough to ship that architecture.
pytest.importorskip("vllm", reason="vLLM not installed")
ple_layer = pytest.importorskip(
    "vllm.models.qwen4_exp.nvidia.ple_layer",
    reason="this vLLM build has no Qwen4Exp PLE layer")

from glq_vllm import _qwen4exp_ple  # noqa: E402
from glq_vllm.config import GLQvLLMConfig  # noqa: E402
from glq_vllm.embedding_method import GLQEmbeddingMethod  # noqa: E402

# ---- resolve whichever dispatch point this vLLM exposes ------------------------------
LEGACY = hasattr(ple_layer, "_get_ple_embedding_quant_method")
if LEGACY:
    API = "<=0.29.0 ple_layer._get_ple_embedding_quant_method"

    def _call(*a, **k):
        return ple_layer._get_ple_embedding_quant_method(*a, **k)

    def _save():
        return ple_layer._get_ple_embedding_quant_method

    def _restore(fn):
        ple_layer._get_ple_embedding_quant_method = fn
else:
    _ne = pytest.importorskip(
        "vllm.models.qwen4_exp.nvidia.ngram_embedding",
        reason="no legacy helper and no ngram_embedding module — unknown vLLM layout")
    _CLS = getattr(_ne, "Qwen4ExpPLEEmbeddingMethod", None)
    if _CLS is None or not hasattr(_CLS, "from_quant_config"):
        pytest.skip("neither PLE dispatch point present", allow_module_level=True)
    API = ">=0.30.0 Qwen4ExpPLEEmbeddingMethod.from_quant_config"

    def _call(*a, **k):
        return _CLS.from_quant_config(*a, **k)

    def _save():
        return _CLS.from_quant_config

    def _restore(fn):
        _CLS.from_quant_config = staticmethod(fn)

#: The prefix vLLM actually passes. The chain is
#: ``language_model`` -> ``.model`` -> ``.layers.{i}`` -> ``.ple`` -> ``.ple_embedding``
#: -> ``.ngram_embedding``, and ``i`` is the layer whose ``layer_idx + 1`` is in
#: ``ple_layer_ids`` (``[2]`` for Qwen3.8-Flash-Next, so layer 1). It is NOT the
#: checkpoint form: ``_lookup_bpw`` has to translate ``language_model.model.*`` back to
#: ``model.language_model.*`` for the lookup to hit.
VLLM_PREFIX = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding"
CKPT_KEY = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"


def _glq_config(**kw):
    """A config shaped like a real trellis-PLE checkpoint's quantization_config."""
    # trellis_layout="kernel" is not optional: GLQvLLMConfig refuses a 3inst checkpoint
    # without it (pre-kernel NATURAL layout would be silently scrambled).
    base = dict(bpw=3, codebook="trellis", variant="3inst", trellis_layout="kernel",
                layer_bpw={CKPT_KEY: 4}, ple_codebook="trellis", ple_bpw=4)
    base.update(kw)
    return GLQvLLMConfig(**base)


#: The pinned-host embedding class, on builds that have one. ``install()`` patches this
#: module attribute too, so the fixture below has to restore it or the shim leaks into every
#: later test. Resolved, not hardcoded, for the same reason as the dispatch point.
_NE_MOD = None if LEGACY else _ne
HAS_PINNED = _NE_MOD is not None and hasattr(_NE_MOD, "Qwen4ExpPLEPinnedHostEmbedding")
requires_pinned = pytest.mark.skipif(
    not HAS_PINNED, reason="this vLLM build has no Qwen4ExpPLEPinnedHostEmbedding")


@pytest.fixture(autouse=True)
def _installed():
    """Install once per test and restore, so a failure cannot leak the patch into the
    rest of the suite (it mutates a third-party package)."""
    original = _save()
    pinned = (getattr(_NE_MOD, "Qwen4ExpPLEPinnedHostEmbedding", None)
              if HAS_PINNED else None)
    _qwen4exp_ple.install()
    yield
    _restore(original)
    if HAS_PINNED:
        _NE_MOD.Qwen4ExpPLEPinnedHostEmbedding = pinned


def test_the_suite_is_pinned_to_a_known_dispatch_point():
    """Names which API is under test, so a green run on an unknown vLLM cannot be mistaken
    for coverage. If a future release moves it again, the module-level resolution skips and
    this never runs."""
    assert API.startswith(("<=0.29.0", ">=0.30.0")), API


# ---- the routing itself -------------------------------------------------------------

def test_a_glq_config_now_yields_the_glq_embedding_method():
    """The whole point. Without this the table is built dense and OOMs at 95.37 GiB."""
    assert isinstance(_call(_glq_config(), VLLM_PREFIX), GLQEmbeddingMethod)


def test_the_method_carries_the_tables_own_codebook_and_rate():
    """``ple_codebook``/``ple_bpw`` describe the TABLE, not the run. A 3 bpw trellis
    checkpoint carries a 4 bpw table, and create_weights registers buffers sized from
    these before any tensor key is visible — get them wrong and the only symptom is a
    shape assertion deep inside vLLM's loader."""
    method = _call(_glq_config(), VLLM_PREFIX)
    assert method.codebook == "trellis"
    assert method.bpw == 4, "took the run's 3 bpw instead of the table's 4"
    assert method.variant == "3inst"


def test_the_checkpoint_form_prefix_also_resolves():
    """Belt and braces: if a future vLLM names the module in checkpoint form, the
    lookup must still land rather than silently returning None."""
    assert isinstance(_call(_glq_config(), CKPT_KEY), GLQEmbeddingMethod)


def test_the_glq_method_satisfies_the_0_30_dequantize_contract():
    """0.30.0 SPLIT the lookup: ``embedding()`` returns raw rows and ``dequantize()``
    converts them. GLQ's ``embedding()`` already decodes to params_dtype, so dequantize is
    a pass-through — but it must EXIST, or the PLE forward dies with AttributeError on a
    path no unit test would otherwise reach."""
    import torch
    method = _call(_glq_config(), VLLM_PREFIX)
    rows = torch.zeros(4, 8, dtype=torch.bfloat16)
    assert method.dequantize(None, rows, torch.bfloat16) is rows, "should not copy"
    assert method.dequantize(None, rows, torch.float32).dtype == torch.float32


# ---- what it must NOT do ------------------------------------------------------------

def test_a_table_absent_from_layer_bpw_is_left_alone():
    """A GLQ checkpoint that left its PLE in bf16 must NOT acquire a GLQ method that would
    then find no buffers to load.

    The two vLLM versions express "not ours" differently — 0.29.0 returns None, 0.30.0
    returns its unquantized method — so assert on what actually matters: it is not a GLQ
    method, and it did not raise. On 0.30.0 delegating to the original here WOULD raise,
    which is why the hook answers with the unquantized method itself."""
    cfg = _glq_config(layer_bpw={"model.language_model.layers.0.mlp.gate_proj": 3})
    result = _call(cfg, VLLM_PREFIX)
    assert not isinstance(result, GLQEmbeddingMethod)
    if LEGACY:
        assert result is None


def test_a_non_glq_config_still_reaches_the_original():
    """We wrap, we do not replace. A config we do not recognise must get vLLM's own answer,
    whatever this vLLM's answer is. That answer changed under us: 0.30.0 raised
    NotImplementedError, 0.34.0 logs "Falling back to unquantized PLE embedding" and returns
    its unquantized method. So the wrapper is compared with the original it wraps, rather than
    with one release's behaviour."""
    assert not isinstance(_call(None, VLLM_PREFIX), GLQEmbeddingMethod)
    if LEGACY:
        assert _call(object(), VLLM_PREFIX) is None
        return
    original = _save()._glq_original

    def outcome(fn):
        try:
            return type(fn(object(), VLLM_PREFIX))
        except Exception as exc:   # vLLM's refusal is an answer too
            return type(exc)

    assert outcome(_call) is outcome(original)
    assert not issubclass(outcome(_call), GLQEmbeddingMethod)


def test_a_shell_ple_is_routed_as_shell():
    """Absent ``ple_codebook`` means shell — the gemma-4 default. Routing it as trellis
    would register the wrong buffers entirely."""
    cfg = _glq_config(ple_codebook=None, ple_bpw=None, codebook="e8_shell",
                      layer_bpw={CKPT_KEY: 4})
    method = _call(cfg, VLLM_PREFIX)
    assert isinstance(method, GLQEmbeddingMethod)
    assert method.codebook == "shell"


# ---- the patch mechanics ------------------------------------------------------------

def test_installing_twice_does_not_nest_the_wrapper():
    """``register()`` runs in every vLLM process and can be re-entered. A second wrap
    would still work but would make the delegation chain grow without bound."""
    first = _save()
    _qwen4exp_ple.install()
    assert _save() is first


def test_the_wrapper_is_identifiable_and_keeps_the_original():
    """A patch of a private third-party symbol has to be greppable when a future vLLM
    release renames or removes it."""
    hook = _save()
    assert getattr(hook, "_glq_wrapped", False) is True
    assert callable(getattr(hook, "_glq_original", None))


def test_install_is_a_noop_when_the_module_is_absent(monkeypatch):
    """vLLM builds without Qwen4Exp must import glq_vllm without raising — ``register()``
    calls this unconditionally in every process."""
    import builtins
    real_import = builtins.__import__

    def _no_qwen4exp(name, *args, **kw):
        if "qwen4_exp" in name:
            raise ImportError("no Qwen4Exp in this build")
        return real_import(name, *args, **kw)

    monkeypatch.setattr(builtins, "__import__", _no_qwen4exp)
    _qwen4exp_ple.install()          # must not raise


def test_an_unknown_vllm_layout_warns_instead_of_silently_doing_nothing(monkeypatch):
    """The failure that motivated all of this: the 0.29.0 helper was renamed, install()
    returned silently, and the only symptom was an OOM (0.29.0) or a NotImplementedError
    (0.30.0) with nothing naming GLQ. A build with Qwen4Exp but no recognised dispatch
    point must now say so."""
    monkeypatch.setattr(_qwen4exp_ple, "_install_legacy", lambda _m: False)
    monkeypatch.setattr(_qwen4exp_ple, "_install_modern", lambda: False)
    with pytest.warns(RuntimeWarning, match="neither PLE quant-method dispatch point"):
        _qwen4exp_ple.install()


# ---- PLE CPU offload (VLLM_PLE_CPU_OFFLOAD, vLLM >= 0.30.0) --------------------------
#
# vLLM defaults this ON. GLQ used to refuse it outright; a trellis table at ETP=1 is now
# served from pinned host memory, which takes 23.842 GiB of `trellis_packed` off the card
# (measured from the Qwen3.8-Flash-Next checkpoint header: [320_001_536, 40] int16).
#
# These assert the *dispatch*, not "it loaded": a silent fall-through to the resident table
# also produces correct tokens, and only the footprint distinguishes it — which is why the
# end-to-end gate is `--expect-gib`, not the sample text.

def _offloading(monkeypatch, etp=1):
    """Pretend Engram CPU offload is on, without needing an ambient vLLM config."""
    monkeypatch.setattr(_qwen4exp_ple, "_cpu_offload_requested", lambda: True)
    monkeypatch.setattr(_qwen4exp_ple, "_etp_world_size", lambda: etp)


def test_offload_with_a_trellis_ple_is_no_longer_refused(monkeypatch):
    """The regression guard for this feature: this call raised NotImplementedError before
    the offload path existed, which is what made VLLM_PLE_CPU_OFFLOAD=0 mandatory."""
    _offloading(monkeypatch)
    assert isinstance(_call(_glq_config(), VLLM_PREFIX), GLQEmbeddingMethod)


def test_offload_with_a_shell_ple_is_refused_naming_the_setting(monkeypatch):
    """Shell PLE stores Qidxs/Qidxs2/inv_resid_scale at power-of-two row width and has no
    offload path. Refuse with the remedy in the message rather than decoding nonsense."""
    _offloading(monkeypatch)
    with pytest.raises(NotImplementedError, match="VLLM_PLE_CPU_OFFLOAD=0"):
        _call(_glq_config(ple_codebook="shell"), VLLM_PREFIX)


def test_offload_above_etp_1_is_refused_because_glq_does_not_mask_the_vocab(monkeypatch):
    """vLLM's dense pinned kernel masks out-of-range rows with
    org_vocab_start_index/org_vocab_end_index; GLQ's row decode does not, so a sharded
    table would decode foreign rows *silently*. That must fail, not approximate."""
    _offloading(monkeypatch, etp=2)
    with pytest.raises(NotImplementedError, match="ETP=2"):
        _call(_glq_config(), VLLM_PREFIX)


def test_not_offloading_leaves_every_config_alone(monkeypatch):
    """The refusal must key on the setting, not on the codebook: a shell PLE is perfectly
    serviceable when it is staying resident."""
    monkeypatch.setattr(_qwen4exp_ple, "_cpu_offload_requested", lambda: False)
    assert isinstance(_call(_glq_config(ple_codebook="shell"), VLLM_PREFIX),
                      GLQEmbeddingMethod)


@requires_pinned
def test_the_pinned_host_class_is_patched_and_keeps_the_original():
    """Same identifiability contract as the quant-method wrapper: the shim is labelled and
    the original is retrievable, so a later release's rename is detectable rather than
    silently turning this into a no-op."""
    shim = _NE_MOD.Qwen4ExpPLEPinnedHostEmbedding
    assert getattr(shim, "_glq_shim", False)
    assert getattr(shim, "_glq_original", None) is not None


@requires_pinned
def test_the_shim_routes_only_glq_methods_to_glqs_class(monkeypatch):
    """The dispatch itself, with a fake base so no GPU, UVA or distributed state is needed.
    A non-GLQ method must reach vLLM's own class untouched — offload for FP8 and unquantized
    PLE tables has nothing to do with GLQ and must not regress."""
    built = []

    class FakeBase:
        def __init__(self, *a, **kw):
            built.append(type(self).__name__)

    monkeypatch.setattr(_NE_MOD, "Qwen4ExpPLEPinnedHostEmbedding", FakeBase)
    _qwen4exp_ple._install_pinned_host()
    shim = _NE_MOD.Qwen4ExpPLEPinnedHostEmbedding
    assert shim is not FakeBase

    glq_method = _call(_glq_config(), VLLM_PREFIX)
    assert isinstance(glq_method, GLQEmbeddingMethod)
    shim(1, 2, embedding_method=glq_method)
    assert built[-1] == "GLQQwen4ExpPLEPinnedHostEmbedding"

    shim(1, 2, embedding_method=object())        # not GLQ's
    assert built[-1] == "FakeBase"


@requires_pinned
def test_glqs_pinned_class_overrides_only_the_lookup_seam():
    """`__init__` is deliberately inherited: it builds _uva_weight/_prefetch_stream/
    _prefetch_buffer, and reimplementing it would hardcode vLLM internals a release can
    change. Only `_lookup` — the one place the dense Triton gather lives — is replaced."""
    base = _NE_MOD.Qwen4ExpPLEPinnedHostEmbedding
    base = getattr(base, "_glq_original", base)
    cls = _qwen4exp_ple._glq_pinned_host_cls(base)
    assert issubclass(cls, base)
    assert cls._lookup is not base._lookup
    assert "__init__" not in cls.__dict__


@requires_pinned
def test_the_shim_is_a_class_so_vllm_mains_issubclass_check_holds():
    """vLLM main (0.35.0rc1.dev358, `nvidia/ngram_embedding.py:451`) picks the class and then
    asks ``issubclass(embedding_cls, Qwen4ExpPLEPinnedHostEmbedding)`` -- both names resolve
    to this module attribute, i.e. to the shim. A function shim stopped Qwen4-35B-A3B at
    model construction with ``TypeError: issubclass() arg 1 must be a class``."""
    shim = _NE_MOD.Qwen4ExpPLEPinnedHostEmbedding
    original = shim._glq_original
    assert isinstance(shim, type), f"shim is {type(shim).__name__}, not a class"
    assert issubclass(shim, shim)
    assert issubclass(shim, original)


@requires_pinned
def test_the_shim_builds_each_layer_once_and_as_vllms_class(monkeypatch):
    """A class shim that returns another class's instance from ``__new__`` is where a double
    ``__init__`` hides (Python re-runs it when the result is an instance of the shim). vLLM's
    ``__init__`` allocates the pinned buffers, so twice would mean twice the host memory."""
    built = []

    class FakeBase:
        def __init__(self, *a, **kw):
            built.append(type(self).__name__)

    monkeypatch.setattr(_NE_MOD, "Qwen4ExpPLEPinnedHostEmbedding", FakeBase)
    _qwen4exp_ple._install_pinned_host()
    shim = _NE_MOD.Qwen4ExpPLEPinnedHostEmbedding

    glq_layer = shim(1, 2, embedding_method=_call(_glq_config(), VLLM_PREFIX))
    other = shim(1, 2, embedding_method=object())
    assert built == ["GLQQwen4ExpPLEPinnedHostEmbedding", "FakeBase"], built
    assert isinstance(glq_layer, FakeBase) and isinstance(other, FakeBase)
    assert type(other) is FakeBase, "a non-GLQ table must get vLLM's own class unchanged"


def test_glqs_method_answers_vllms_lookup_dtype_seam():
    """vLLM 0.33.0 onward sizes the pinned prefetch buffer with
    ``self.embedding_method.lookup_dtype(self)`` in ``start_prefetch``, before any lookup runs.
    The buffer receives what GLQ's ``embedding()`` returns, which is ``glq_out_dtype``. That
    normally equals the placeholder ``weight``'s dtype; they differ here so the test shows the
    answer follows the decoded rows."""
    import torch
    method = _call(_glq_config(), VLLM_PREFIX)
    layer = type("L", (), {"glq_out_dtype": torch.bfloat16,
                           "weight": torch.empty(1, dtype=torch.float16)})()
    assert method.lookup_dtype(layer) == torch.bfloat16


# ------------------------------------------- out-of-range PLE ids must not fault

# Measured on an RTX PRO 6000 (vLLM 0.30.0, glq 0.8.23): serving Flash-Next with PLE offload
# stops at startup during PIECEWISE CUDA-graph capture with
#
#   IndexKernelUtils.cu:19: vectorized_gather_kernel ... Assertion `ind >= 0 &&
#   ind < ind_dim_size && "vectorized gather kernel index out of bounds"` failed
#
# and CUDA_LAUNCH_BLOCKING=1 put the launching call in GLQ's own code:
#   ngram_embedding.py:506 -> _qwen4exp_ple._lookup -> embedding_method.embedding
#   -> quantized_linear._dequant_embedding_row  (trellis_packed.index_select)
#
# vLLM's own pinned kernel is written for exactly this: it computes
#   in_range  = (id >= tp_vocab_start) & (id < tp_vocab_end)
#   local_idx = where(in_range, id - tp_vocab_start, 0)
#   values    = load(..., mask=load_mask, other=0.0)
# so an id outside the shard yields a ZERO row and never faults. GLQ passed global ids
# straight to index_select on a shard-local table, so the same id is a hard fault.
#
# This was half-known: `test_offload_above_etp_1_is_refused_because_glq_does_not_mask_the
# _vocab` documents the missing mask and refuses ETP>1 because of it. What it did not
# anticipate is out-of-range ids arriving at ETP=1 as well.

def _fake_pinned_class(monkeypatch, start=0, end=1000):
    """GLQ's pinned-host class over a fake base, with a recording embedding method."""
    import torch

    seen = {}

    class FakeBase:
        embedding_dim = 4

        def __init__(self):
            self.shard_indices = type("S", (), {"org_vocab_start_index": start,
                                                "org_vocab_end_index": end})()
            self.embedding_method = self

        def embedding(self, layer, input_ids):
            seen["ids"] = input_ids.clone()
            # One distinguishable non-zero row per gathered index, so a zeroed row is
            # visibly different from a gathered one.
            base = (input_ids.reshape(-1).float() + 1.0).unsqueeze(-1)
            return (base * torch.ones(1, self.embedding_dim)).reshape(
                *input_ids.shape, self.embedding_dim)

    cls = _qwen4exp_ple._glq_pinned_host_cls(FakeBase)
    return cls(), seen


def test_an_out_of_range_id_yields_a_zero_row_instead_of_faulting(monkeypatch):
    """The startup failure, as a unit test: id 5000 is past the table's 1000 rows."""
    import torch
    layer, seen = _fake_pinned_class(monkeypatch, start=0, end=1000)
    out = layer._lookup(torch.tensor([7, 5000, 11]))

    assert torch.equal(out[1], torch.zeros(4)), f"out-of-range row not zeroed: {out[1]}"
    assert not torch.equal(out[0], torch.zeros(4)), "an in-range row was zeroed"
    assert seen["ids"].max().item() < 1000, (
        f"id {seen['ids'].max().item()} was handed to the gather — this is the index that "
        f"asserts on a real table")


def test_a_negative_id_is_also_made_safe(monkeypatch):
    """`index_select` rejects negatives just as hard, and the assert names both bounds."""
    import torch
    layer, seen = _fake_pinned_class(monkeypatch, start=0, end=1000)
    out = layer._lookup(torch.tensor([-1, 3]))
    assert torch.equal(out[0], torch.zeros(4))
    assert seen["ids"].min().item() >= 0


def test_in_range_ids_are_gathered_exactly_as_before(monkeypatch):
    """The fix must be invisible to every id that already worked — this path serves a
    measured AIME run at 99.58%, and a mask that perturbs valid rows would be far worse
    than the startup failure it fixes."""
    import torch
    layer, seen = _fake_pinned_class(monkeypatch, start=0, end=1000)
    ids = torch.tensor([[0, 1], [500, 999]])
    out = layer._lookup(ids)
    assert torch.equal(seen["ids"], ids)
    assert out.shape == (2, 2, 4)
    assert (out != 0).all()


def test_the_shard_offset_is_subtracted_like_vllms_kernel(monkeypatch):
    """`local_idx = global_idx - tp_vocab_start`. A no-op at ETP=1 (start is 0), but
    getting it backwards would decode foreign rows silently the moment sharding is allowed
    — which is the failure the ETP>1 refusal exists to prevent."""
    import torch
    layer, seen = _fake_pinned_class(monkeypatch, start=100, end=200)
    layer._lookup(torch.tensor([150]))
    assert seen["ids"].tolist() == [50], seen["ids"].tolist()


def test_the_output_keeps_the_dtype_and_shape_the_prefetch_buffer_expects(monkeypatch):
    """`_lookup` writes into `_prefetch_buffer` via `output.copy_`, which is shape- and
    dtype-checked by vLLM. Masking must not promote the dtype."""
    import torch
    layer, _ = _fake_pinned_class(monkeypatch, start=0, end=1000)
    rows = layer._lookup(torch.tensor([1, 5000]))
    out = torch.empty_like(rows)
    layer._lookup(torch.tensor([1, 5000]), output=out)
    assert out.dtype == rows.dtype
    assert torch.equal(out, rows)
