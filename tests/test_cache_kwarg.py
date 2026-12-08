"""`glq.cuda_graph.cache_kwarg`: the keyword a transformers forward takes its KV cache under.

transformers 5.25 renamed `past_key_values` to `cache` across its models and in `generate`
(`deprecate_kwarg`, kept until 5.40 / 6.0). The old name still works there, but every call that
passes it, even as None, raises a FutureWarning; releases up to 5.24 take only the old name.
"""
from __future__ import annotations

import warnings

import pytest
import torch

from glq.cuda_graph import cache_kwarg

deprecation = pytest.importorskip("transformers.utils.deprecation")


def test_a_forward_that_takes_past_key_values_gets_that_name():
    def forward(input_ids, past_key_values=None, use_cache=None, **kwargs):
        return None
    assert cache_kwarg(forward) == "past_key_values"


def test_a_forward_that_takes_cache_gets_that_name():
    def forward(input_ids, cache=None, use_cache=None, **kwargs):
        return None
    assert cache_kwarg(forward) == "cache"


def test_transformers_own_deprecation_wrapper_is_seen_through():
    """5.25's forwards are wrapped in `deprecate_kwarg("past_key_values", ..., new_name="cache")`;
    the name has to come from the wrapped signature, and calling with it must not warn."""
    class M(torch.nn.Module):
        @deprecation.deprecate_kwarg("past_key_values", "5.40.0", new_name="cache")
        def forward(self, input_ids, cache=None, **kwargs):
            return cache

    m = M()
    name = cache_kwarg(m.forward)
    assert name == "cache"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert m(torch.zeros(1), **{name: "c"}) == "c"


def test_a_forward_with_only_kwargs_gets_the_old_name():
    """Older remote-code models take the cache through **kwargs under its old name."""
    def forward(*args, **kwargs):
        return None
    assert cache_kwarg(forward) == "past_key_values"
