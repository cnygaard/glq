"""run_model asks for its CUDA graphs without vLLM's deprecated ``cudagraph_capture_sizes``.

vLLM 0.34.0 split that one list into prefill token counts
(``prefill_cudagraph_capture_token_sizes``) and decode request counts
(``decode_cudagraph_capture_request_sizes``), and warns when only the old key is set; vLLM main
(0.35.0rc1.dev358) does the same. vLLM 0.33.0 has only the old key. So run_model translates its
sizes into the new keys when vLLM has them, exactly as vLLM itself translates the old key, so
the same graphs are captured and only the warning goes away:

    prefill token counts  = the sizes
    decode request counts = {min(ceil(s / q), max_num_seqs) : ceil(s / q) * q <= max(sizes)}

with ``q = 1 + num_speculative_tokens``. Dynamic speculative decoding has several query lengths
that only vLLM can derive, so there (and on 0.33.0) the old key stays.
"""
from __future__ import annotations

import importlib.util
import json
import types
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parent.parent / "benchmarks" / "run_model.py"
_spec = importlib.util.spec_from_file_location("glq_run_model_capture", _SRC)
rm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rm)

CAPS = [1, 2, 4, 8, 16, 32]


# ------------------------------------------------------------------ the decode query length

@pytest.mark.parametrize("spec,expect", [
    (None, 1),
    (json.dumps({"method": "mtp", "num_speculative_tokens": 3}), 4),
    (json.dumps({"method": "dspark", "num_speculative_tokens": 4}), 5),
    # vLLM derives the count from the model when it is left out; run_model cannot.
    (json.dumps({"method": "mtp"}), None),
    # Several query lengths, one per batch-size band.
    (json.dumps({"method": "mtp", "num_speculative_tokens": 3,
                 "num_speculative_tokens_per_batch_size": [[1, 3], [8, 1]]}), None),
])
def test_decode_query_len(spec, expect):
    assert rm.decode_query_len(spec) == expect


# ---------------------------------------------------------------- the compilation_config keys

def test_vllm_without_the_split_keys_gets_the_old_key():
    """vLLM 0.33.0: the only way to ask for these graphs."""
    assert rm.capture_sizes_config(CAPS, split_keys=False, max_num_seqs=1, query_len=1) == {
        "cudagraph_capture_sizes": CAPS}


def test_an_unknown_query_length_keeps_the_old_key():
    assert rm.capture_sizes_config(CAPS, split_keys=True, max_num_seqs=1, query_len=None) == {
        "cudagraph_capture_sizes": CAPS}


@pytest.mark.parametrize("seqs,q,decode", [
    (1, 1, [1]),                       # the B=1 smoke: one decode graph
    (32, 1, [1, 2, 4, 8, 16, 32]),     # every benched batch size gets its graph
    (32, 4, [1, 2, 4, 8]),             # MTP k=3: 4 tokens per request, at most 32 tokens
    (1, 4, [1]),
])
def test_the_split_keys_carry_the_same_graphs(seqs, q, decode):
    out = rm.capture_sizes_config(CAPS, split_keys=True, max_num_seqs=seqs, query_len=q)
    assert out == {"prefill_cudagraph_capture_token_sizes": CAPS,
                   "decode_cudagraph_capture_request_sizes": decode}
    assert "cudagraph_capture_sizes" not in out, "both forms together is a ValueError in vLLM"


# ------------------------------------------- against vLLM's own translation of the old key

def _vllm_split():
    pytest.importorskip("vllm", reason="vLLM not installed")
    from vllm.config import CompilationConfig, VllmConfig
    if not rm.vllm_has_split_capture_sizes():
        pytest.skip("this vLLM has no split capture-size keys")
    split = getattr(VllmConfig, "_split_cudagraph_capture_sizes", None)
    if split is None:
        pytest.skip("this vLLM resolves capture sizes somewhere else")
    return CompilationConfig, split


def _resolve(compilation, split, seqs, q, tokens=2048):
    """Run vLLM's resolver on a stand-in config holding only what it reads."""
    cc = compilation
    legacy = cc.cudagraph_capture_sizes is not None
    if not legacy:   # vLLM fills these with its default grid before splitting
        cc.cudagraph_capture_sizes, cc.max_cudagraph_capture_size = [1, 2, 4, 8], 8
    fake = types.SimpleNamespace(
        compilation_config=cc, performance_mode="throughput", speculative_config=None,
        scheduler_config=types.SimpleNamespace(max_num_seqs=seqs, max_num_batched_tokens=tokens),
        get_draft_decode_cudagraph_request_sizes=lambda: [], uniform_decode_query_len=q)
    split(fake, legacy, {q: seqs})
    return cc.prefill_cudagraph_capture_token_sizes, cc.decode_cudagraph_capture_request_sizes


@pytest.mark.parametrize("caps", [CAPS, [1, 2, 4, 8, 16, 32, 48], [1, 3, 256]])
@pytest.mark.parametrize("seqs", [1, 8, 32, 48])
@pytest.mark.parametrize("q", [1, 2, 4, 5])
def test_vllm_resolves_both_forms_to_the_same_graphs(caps, seqs, q):
    CompilationConfig, split = _vllm_split()
    old = CompilationConfig(cudagraph_mode="FULL", cudagraph_capture_sizes=caps)
    old.max_cudagraph_capture_size = max(caps)
    new = CompilationConfig(cudagraph_mode="FULL", **rm.capture_sizes_config(
        caps, split_keys=True, max_num_seqs=seqs, query_len=q))
    assert _resolve(new, split, seqs, q) == _resolve(old, split, seqs, q)


def test_the_new_form_is_not_the_deprecated_form():
    """vLLM warns when ``cudagraph_capture_sizes`` or ``max_cudagraph_capture_size`` was set
    by the caller; the new form leaves both unset."""
    CompilationConfig, _ = _vllm_split()
    cc = CompilationConfig(cudagraph_mode="FULL", **rm.capture_sizes_config(
        CAPS, split_keys=True, max_num_seqs=1, query_len=1))
    assert cc.cudagraph_capture_sizes is None and cc.max_cudagraph_capture_size is None


def test_this_vllm_is_detected_correctly():
    """The detection reads vLLM's CompilationConfig fields, so it follows the installed
    version: True on 0.34.0 and main, False on 0.33.0."""
    pytest.importorskip("vllm", reason="vLLM not installed")
    import dataclasses
    from vllm.config import CompilationConfig
    names = {f.name for f in dataclasses.fields(CompilationConfig)}
    assert rm.vllm_has_split_capture_sizes() == (
        "decode_cudagraph_capture_request_sizes" in names)
