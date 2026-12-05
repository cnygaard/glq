"""Route GLQ into Qwen3.5's token embedding (clef-flash built with ``--embed-bpw``).

Every other quantized layer reaches GLQ through ``QuantizationConfig.get_quant_method``.
Qwen3.5's ``embed_tokens`` does not: vLLM 0.33's ``Qwen3_5Model.__init__`` builds it as

    self.embed_tokens = VocabParallelEmbedding(
        self.vocab_size,
        config.hidden_size,
    )

with no ``quant_config`` and no ``prefix`` (Llama and Qwen3 pass both). The layer therefore
gets ``UnquantizedEmbeddingMethod``, and a checkpoint whose embedding is a GLQ table fails at
load with "There is no module or parameter named 'embed_tokens.SV' in Qwen3_5Model".

This is not GLQ-specific. vLLM's own compressed-tensors embedding scheme
(``CompressedTensorsEmbeddingWNA16Int``, what llm-compressor's embedding example produces)
is reached the same way, through the ``quant_config`` the model passes, so it cannot load on
Qwen3.5 either. The right fix is upstream: pass ``quant_config`` and
``prefix=f"{prefix}.embed_tokens"`` there, as ``llama.py`` does.

Until then there is no helper to wrap (unlike ``_qwen4exp_ple``), so this wraps the
constructor. While the original ``__init__`` runs, and only when this checkpoint's
``layer_bpw`` claims ``{prefix}.embed_tokens``, the module-level ``VocabParallelEmbedding``
name in ``qwen3_5`` is pointed at a factory that adds ``quant_config`` and ``prefix``. The
name is restored in ``finally``. Every other checkpoint, GLQ or not, constructs the layer
exactly as vLLM does. ``_glq_original`` is kept and ``tests/test_qwen3_5_embed_vllm_hook.py``
asserts on the real class, so a vLLM that renames the class or stops calling
``VocabParallelEmbedding`` there fails that test rather than turning this into a no-op.

The swap is a module attribute, so it is visible to anything else resolving
``qwen3_5.VocabParallelEmbedding`` during that constructor. vLLM builds a model on one thread
per process, and nothing else in ``qwen3_5`` constructs an embedding.

The MTP head's ``embed_tokens`` (``qwen3_5_mtp.py``) has the same gap. clef-flash has no MTP
head, and no GLQ checkpoint quantizes an MTP embedding, so it is not hooked.
"""

from __future__ import annotations

import functools
import warnings

#: Where vLLM keeps the model class; a rename is reported by ``install()``.
_MODULE = "vllm.model_executor.models.qwen3_5"
_CLASS = "Qwen3_5Model"


def _claims_embedding(quant_config, prefix: str) -> bool:
    """Does this GLQ checkpoint carry a quantized ``{prefix}.embed_tokens``?"""
    from .config import GLQvLLMConfig
    if not isinstance(quant_config, GLQvLLMConfig):
        return False
    return quant_config._lookup_bpw(f"{prefix}.embed_tokens") is not None


def _quant_config(vllm_config):
    """The quant config this construction will see.

    ``@support_torch_compile``'s ``__init__`` accepts ``vllm_config=None`` and then reads
    ``get_current_vllm_config()``, so an omitted config is resolved the same way here.
    """
    if vllm_config is None:
        try:
            from vllm.config import get_current_vllm_config
            vllm_config = get_current_vllm_config()
        except Exception:
            return None
    return getattr(vllm_config, "quant_config", None)


def _wrap(cls, module):
    original = cls.__init__
    if getattr(original, "_glq_wrapped", False):
        return

    @functools.wraps(original)
    def __init__(self, *args, vllm_config=None, prefix: str = "", **kwargs):
        qc = _quant_config(vllm_config)
        if not _claims_embedding(qc, prefix):
            return original(self, *args, vllm_config=vllm_config, prefix=prefix, **kwargs)

        vocab_cls = module.VocabParallelEmbedding
        table_prefix = f"{prefix}.embed_tokens"

        def _quantized_embedding(*a, **kw):
            if "quant_config" not in kw:
                kw["quant_config"] = qc
                kw.setdefault("prefix", table_prefix)
                print(f"glq[{table_prefix}]: GLQ lookup table (vLLM's Qwen3.5 builds "
                      "embed_tokens without quant_config; routed by glq_vllm._qwen3_5_embed)",
                      flush=True)
            return vocab_cls(*a, **kw)

        module.VocabParallelEmbedding = _quantized_embedding
        try:
            return original(self, *args, vllm_config=vllm_config, prefix=prefix, **kwargs)
        finally:
            module.VocabParallelEmbedding = vocab_cls

    __init__._glq_wrapped = True
    __init__._glq_original = original
    cls.__init__ = __init__


def install(cls=None, module=None) -> bool:
    """Wrap ``Qwen3_5Model.__init__`` (or ``cls.__init__`` with ``module``, for tests).

    Returns True when the hook is in place. Silent when this vLLM has no Qwen3.5, since
    ``register()`` calls this in every process; loud when Qwen3.5 is present but the seam
    is gone, because the only other symptom would be a load error naming ``embed_tokens.SV``.
    """
    if cls is None:
        import importlib
        try:
            module = importlib.import_module(_MODULE)
        except ImportError:
            return False
        cls = getattr(module, _CLASS, None)
        if cls is None or not hasattr(module, "VocabParallelEmbedding"):
            warnings.warn(
                f"GLQ: {_MODULE} has no {_CLASS} or no VocabParallelEmbedding name, so a "
                "GLQ-quantized Qwen3.5 embed_tokens (clef-flash --embed-bpw) cannot be "
                "routed to GLQ and will fail to load. This vLLM version needs a new hook in "
                "glq_vllm/_qwen3_5_embed.py.", RuntimeWarning, stacklevel=2)
            return False
    _wrap(cls, module)
    return True
