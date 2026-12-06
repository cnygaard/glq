"""``--tokenizer-mode`` has to reach the engine.

vLLM main sets ``tokenizer_mode="qwen4"`` for ``Qwen4MoeForConditionalGeneration``
(`ModelConfig`, when the mode is ``auto``). That mode's renderer accepts only the checkpoint's
own ``Qwen4Tokenizer`` (repo code: tiktoken plus ``tokenization_qwen4.py``) and refuses a Jinja
chat template, so every ``llm.chat`` against a build carrying the repo's ``tokenizer-compat/``
tokenizer stops with "The qwen4 tokenizer mode requires native chat encoding". run_model's
coherence sample is an ``llm.chat`` call, so smoke-testing such a build needs
``tokenizer_mode="hf"``, and it has to show in the printed CONFIG so the run records it.
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(__file__)
DRIVER = os.path.join(HERE, "..", "benchmarks", "run_model.py")


def _load(tag):
    sys.path.insert(0, os.path.join(HERE, ".."))
    spec = importlib.util.spec_from_file_location(f"run_model_tm_{tag}", DRIVER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_flag_is_documented():
    r = subprocess.run([sys.executable, DRIVER, "--help"], capture_output=True, text=True)
    assert "--tokenizer-mode" in r.stdout + r.stderr


@pytest.mark.parametrize("src,expect", [
    (["--tokenizer-mode", "hf"], {"tokenizer_mode": "hf"}),
    ([], {}),
])
def test_it_reaches_the_engine_kwargs_only_when_given(src, expect):
    """Unset leaves vLLM's own per-architecture choice alone, which every recorded run used."""
    mod = _load("kw")
    args = mod.build_parser().parse_args(["--model", "m"] + src)
    assert mod.tokenizer_kwargs(args) == expect
