"""
Quantize a HuggingFace model with GLQ (E8 Shell + RHT + LDLQ).

Usage:
    python -m glq.quantize_model \
        --model mistralai/Ministral-3-3B-Reasoning-2512 \
        --output ./ministral-glq-2bpw \
        --bpw 2 --nsamples 128

Python API:
    from glq.quantize_model import quantize
    quantize("model_name", "output_dir", bpw=2)
"""

import argparse
import gc
import inspect
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import torch
import torch.nn as nn

from .codebook import E8ShellCodebook
from .rht import RHT
from .ldlq import quantize_ldlq_codebook, quantize_ldlq_codebook_2stage


# ---- parallel worker state ----

_worker_codebook = None


def _init_worker(cb_tensor, cb_opt_scale, cb_resid_scale, n_threads):
    """Initialize codebook in each worker process (called once per worker)."""
    global _worker_codebook
    torch.set_num_threads(n_threads)
    _worker_codebook = E8ShellCodebook.from_precomputed(
        cb_tensor, cb_opt_scale, cb_resid_scale, device='cpu')


def _quantize_sublayer(args):
    """Worker function: quantize one sublayer."""
    name, W, H, bpw, tune_iters = args
    W_hat, artifacts, metrics = quantize_layer_e8_shell_rht(
        W, H, _worker_codebook, bpw=bpw, tune_iters=tune_iters)
    return name, W_hat, {k: v.cpu() for k, v in artifacts.items()}, metrics


# ---- Hessian capture ----

class HessianCapture:
    """Hook-based Hessian (X^T X) accumulator for a linear layer."""

    def __init__(self, layer: nn.Linear):
        self.n_samples = 0
        self.H = None
        self._hook = layer.register_forward_pre_hook(self._hook_fn)

    def _hook_fn(self, module, inp):
        x = inp[0]
        if x.dim() == 3:
            x = x.reshape(-1, x.shape[-1])
        x = x.float()
        n = x.shape[0]
        if self.H is None:
            self.H = torch.zeros(x.shape[1], x.shape[1], dtype=torch.float32,
                                 device=x.device)
        self.H.addmm_(x.T, x)
        self.n_samples += n

    def finalize(self):
        self._hook.remove()
        if self.H is not None and self.n_samples > 0:
            self.H /= self.n_samples
        return self.H


# ---- padding helpers ----

def pad_to_multiple(W, block_size=8):
    n = W.shape[1]
    pad = (block_size - n % block_size) % block_size
    if pad > 0:
        W = torch.cat([W, torch.zeros(W.shape[0], pad, dtype=W.dtype, device=W.device)], dim=1)
    return W, n, pad


def pad_hessian(H, block_size=8):
    n = H.shape[0]
    pad = (block_size - n % block_size) % block_size
    if pad > 0:
        H_pad = torch.zeros(n + pad, n + pad, dtype=H.dtype, device=H.device)
        H_pad[:n, :n] = H
        for i in range(n, n + pad):
            H_pad[i, i] = 1e-6
        return H_pad
    return H


#: First path segment of a head a text-only serve does not load. MTP is the
#: multi-token-prediction (speculative) head: 31 tensors, 4.856 GiB on Qwen3.8-Flash-Next.
_NONTEXT_HEAD_SEGMENTS = ("mtp",)

#: Non-text towers, deliberately NOT counted. `--language-model-only` is supposed to skip
#: them, but the measurement says otherwise: on Qwen3.8-Flash-Next, disk minus the offloaded
#: PLE table is 53.72 GiB and `Model loading took 48.65 GiB`, so 5.07 GiB is genuinely absent
#: — while MTP (4.856) + vision (0.836) sums to 5.692. Some of the tower is accounted for
#: regardless of the flag, so claiming it over-states the saving by ~0.62 GiB, and
#: over-claiming here under-states resident. That is the direction that makes a card look able
#: to hold a model it cannot: this 0.62 GiB was half of a 1.97 GiB shortfall that stopped a
#: real serve at 262144. Kept as a named tuple rather than deleted so the reason survives.
_NONTEXT_TOWER_SEGMENTS_NOT_CLAIMED = ("visual", "vision_tower", "audio_tower")


def _is_nontext(name: str) -> bool:
    """Is this tensor outside the text decoder, i.e. never loaded by a text-only serve?

    Only the MTP head qualifies — it is definitively not loaded without speculative decoding.
    See `_NONTEXT_TOWER_SEGMENTS_NOT_CLAIMED` for why the vision tower is excluded even though
    a text-only serve nominally skips it.

    Matched on dotted SEGMENTS, not substrings: `model.layers.0.mtpool.weight` contains
    "mtp" and is an ordinary text weight, and dropping it from the resident estimate would
    under-state the footprint — the direction that promises a card it cannot hold.
    """
    return name.split(".")[0] in _NONTEXT_HEAD_SEGMENTS


#: Stacked routed-expert tensors, which arrive as one `[num_experts, ...]` parameter rather
#: than a 2-D matrix and must be unstacked per expert before quantizing — the same shape the
#: main decoder's MoE path already handles.
_STACKED_EXPERT_LEAVES = ("gate_up_proj", "down_proj")


def resolve_mtp_bpw(flag, model_bpw) -> int:
    """Bits per weight for the MTP draft head.

    Defaults to the model's own bpw: one rung for the whole checkpoint keeps `layer_bpw`, the
    config and the footprint accounting simple. The flag exists because the draft's fidelity
    sets the ACCEPTANCE RATE, which is the entire payoff of speculation — a more faithful
    drafter accepts more tokens — so the tradeoff against its footprint is worth sweeping.
    Unquantized the head is 4.69 GiB (512 experts, bf16); at 3 bpw it is roughly 0.6 GiB, so
    even 8 bpw is a large saving.

    Rounded DOWN for a fractional model bpw: that figure is a per-layer *average* for the
    decoder, but the head is one layer on one rung, and trellis takes uniform integer bpw only
    (2-4 native, 5-8 stacked RVQ). Down also errs toward the smaller draft, which is the safe
    direction on the card that motivated this work.

    A per-layer map has no single rate to inherit, so it needs the flag.
    """
    if flag:
        return int(flag)
    if isinstance(model_bpw, dict):
        raise ValueError("a per-layer bpw map has no single rate for the MTP draft head; "
                         "pass --mtp-bpw N")
    return int(model_bpw)


#: Trellis stores 16x16 tiles and the decoder reads output rows in groups of 32, so a matrix
#: whose row count is not a multiple of 32 cannot serve however it is named. The decoder
#: enforces this per architecture through ``skip_linears``; applying it structurally here
#: means a future head gets the right answer under a name no skip list anticipated.
_TRELLIS_OUT_MULTIPLE = 32


def mtp_sublayer_weights(keys, *, shape_of=None, skip=()) -> dict[str, list[str]]:
    """Quantizable MTP-head weights, grouped by sublayer prefix: ``{prefix: [keys]}``.

    The MTP head is a **vLLM-only** structure. HF's Qwen4Exp discards it on load
    (``_keys_to_ignore_on_load_unexpected = [r"^mtp.*"]``) and ships no block class for it, so
    there is no HF module to construct and no forward to hook. The quantizer therefore works on
    the tensors directly, and this function is the discovery half: it says what there is to
    quantize without needing a model at all.

    Matched on the leading dotted SEGMENT, like `_is_nontext` — `model.layers.0.mtpool.weight`
    contains "mtp" and is an ordinary text weight, and quantizing it as if it were the draft
    head would corrupt the decoder.

    Three filters, in order, and **none of them is a name rule for norms** — that was the
    first version of this function and it was wrong. Measured against the real head:

    1. ``shape_of`` — **1-D tensors are never quantized.** The head spells its norms
       ``hc_norm``, ``k_norm``, ``q_norm``, ``pre_fc_norm_embedding``, ``pre_fc_norm_hidden``
       and ``q_layernorm``; a rule keyed on "layernorm" catches two of nine, and quantizing a
       norm as a matrix corrupts the head. Shape is the property that actually matters, and it
       cannot drift with an architecture's naming.
    2. ``skip`` — the architecture's own ``skip_linears``, passed in rather than restated, so
       the head inherits the decoder's policy. For Qwen4Exp that covers ``shared_expert_gate``
       [1, 2560] and ``block_inject_weight`` [4, 10240], which fail the serving gate below,
       plus ``.indexer.`` — skipped on principle because it selects which tokens attend at all,
       so perturbing it changes the sparse pattern rather than adding weight noise.
    3. ``_TRELLIS_OUT_MULTIPLE`` — a structural backstop for anything the skip list misses.

    The router (``mlp.gate``) is excluded by name and must be: it is 2-D, passes the serving
    gate, and appears in no skip list, but its argmax decides which expert runs.

    ``shape_of`` is optional only so a caller holding bare key names can still group them;
    without it the shape filters cannot run, so `quantize_mtp_head` always supplies one.
    """
    out: dict[str, list[str]] = {}
    for key in keys:
        parts = key.split(".")
        if parts[0] != "mtp":
            continue
        leaf = parts[-1]
        if leaf in _STACKED_EXPERT_LEAVES:
            # Stacked [E, ...]: hand back the whole tensor; the caller unstacks per expert.
            prefix = ".".join(parts[:-1])
        elif leaf == "weight" and len(parts) >= 3:
            prefix = ".".join(parts[:-1])
            if parts[-2] in ("gate",):
                continue                  # the router: see the docstring
            if "norm" in parts[-2]:
                # Defence in depth, NOT the norm filter. `shape_of` is the filter, because
                # names drift; this only means a caller holding bare key names still drops
                # the obvious ones instead of silently selecting a norm to quantize.
                continue
        else:
            continue                      # biases, scales, anything else: untouched

        if skip and _skip_match(prefix, tuple(skip)):
            continue

        if shape_of is not None:
            shape = shape_of(key)
            if shape is None:
                continue
            stacked = leaf in _STACKED_EXPERT_LEAVES
            if len(shape) != (3 if stacked else 2):
                continue                  # norms (1-D), and anything unexpectedly shaped
            # Rows of the matrix that will actually be encoded: for a stacked expert that
            # is the per-expert slice, not the expert count.
            rows = shape[1] if stacked else shape[0]
            if rows % _TRELLIS_OUT_MULTIPLE:
                continue
        out.setdefault(prefix, []).append(key)
    return out


def ple_reuse_decision(prefix, declared_bpw, all_artifacts, all_layer_metrics) -> bool:
    """Can the PLE table restored by resume be reused instead of re-quantized?

    Reuse is **exactly** correct, not an approximation: PLE quantization builds an identity
    Hessian and the block frees ``hidden_states`` before it starts ("we only need the embed"),
    so it does not depend on calibration at all. The stored artifacts are bit-for-bit what
    this run would recompute at the same rung.

    Worth doing because the work is large and entirely redundant: on Qwen3.8-Flash-Next the
    table is 19,532 chunks at 0.876 s each — **4.75 hours**, measured — and every arm of an
    ``--mtp-bpw`` sweep would pay it again.

    Refuses rather than guesses in three cases, because each produces a checkpoint that loads
    wrong hours later with nothing pointing back here:

    * **rung mismatch.** vLLM sizes ``trellis_packed`` from ``layer_bpw``, so 4 bpw artifacts
      declared as 3 are a wrong buffer. This is live, not hypothetical: the published
      Flash-Next checkpoint is ``ple_bpw: 4`` while this descriptor defaults to 3.
    * **no recorded rung.** Silence is not agreement — an unverifiable reuse fails the same
      way as a wrong one, only later.
    * **incomplete artifacts.** A trellis table without ``rht_blocks`` cannot be decoded at a
      non-power-of-two width, and that was the real state of the first store built here.
    """
    arts = all_artifacts.get(prefix)
    if not arts:
        return False

    stored_bpw = (all_layer_metrics.get(prefix) or {}).get("bpw")
    if stored_bpw is None:
        raise ValueError(
            f"resume restored the PLE table {prefix!r} but recorded no bpw for it, so its "
            f"rung cannot be checked against the declared {declared_bpw}. Re-shard with a "
            "checkpoint whose config.json carries ple_bpw, or set GLQ_PLE_BPW to assert the "
            "rung deliberately.")
    if int(stored_bpw) != int(declared_bpw):
        raise ValueError(
            f"PLE rung disagreement: the resumed artifacts for {prefix!r} are "
            f"{int(stored_bpw)} bpw but this run declares {int(declared_bpw)}. vLLM sizes "
            f"trellis_packed from the declaration, so this would load wrong. Set "
            f"GLQ_PLE_BPW={int(stored_bpw)} to match the checkpoint you are extending.")

    if "trellis_packed" in arts and "rht_blocks" not in arts:
        raise ValueError(
            f"the resumed PLE table {prefix!r} has trellis_packed but no rht_blocks, so the "
            "inverse RHT cannot be rebuilt for a non-power-of-two width. The store is "
            "incomplete — re-shard it with a glq that captures every artifact leaf.")
    return True


def _layers_beyond_decoder(weight_map, sd_prefix: str, n_layers: int) -> tuple[str, ...]:
    """Prefixes of ``{sd_prefix}.N.`` stacks with ``N >= n_layers``, sorted.

    A DeepSeek-style MTP head is a further decoder-shaped layer appended after the last one,
    rather than an ``mtp.*`` tree: GLM-5.3-Flash stores it as ``layers.45`` of a 45-layer
    model. The layer loop never visits it and the segment rule in `_is_nontext` cannot see
    it, so it would otherwise be accounted as text weights, its experts as offloadable.
    """
    lead = f"{sd_prefix}."
    found = set()
    for key in weight_map:
        if not key.startswith(lead):
            continue
        idx = key[len(lead):].split(".", 1)[0]
        if idx.isdigit() and int(idx) >= n_layers:
            found.add(int(idx))
    return tuple(f"{sd_prefix}.{i}." for i in sorted(found))


def _offloadable_bytes(state_dict: dict, mtp_is_loaded: bool = False,
                       nontext_prefixes: tuple = ()) -> tuple[int, int, int]:
    """(ple_offload_bytes, expert_offload_bytes, nontext_bytes) — bytes not resident in VRAM.

    ``mtp_is_loaded`` says the draft head was quantized in this run, so a serve can and will
    load it: its bytes are resident and must not be subtracted. Passed in rather than inferred
    from the names, which begin with ``mtp`` whether or not the head is usable.

    Recorded in ``quantization_config`` so the installer can size a card from the *resident*
    footprint instead of the file size. Without it `recommend.rank` gates on total safetensors
    bytes and judges a PLE checkpoint unservable on every card: Qwen3.8-Flash-Next is 72.2 GiB
    of weights but only 49.53 GiB resident with the n-gram table offloaded, and 12.15 GiB with
    the experts offloaded too (measured, RTX PRO 6000 / vLLM 0.30.0).

    Computed here rather than read back later because this is the only place the exact tensor
    sizes are free. `huggingface_hub.get_safetensors_metadata` cannot substitute: a Flash-Next
    header is 39.45 MB against its 25 MB cap. Deriving from config.json dimensions was tried
    and could not reproduce the real row count, so it is not relied on.

    **PLE counts `trellis_packed` only, not the whole PLE group.** That is what actually leaves
    VRAM: resident went 73.3 -> 49.53 GiB, a 23.77 GiB drop matching `trellis_packed`
    (23.842 GiB), which is how we know `Wscale` (0.596 GiB) stays resident. Summing the group
    would over-promise, and over-promising means a model that loads and then cannot serve.
    Shell-coded PLE tables are excluded deliberately: GLQ's offload path refuses them, so
    claiming their bytes would advertise a configuration that does not run.

    **`nontext_bytes` is a third, different thing** and must not be confused with the other
    two: those bytes move to host RAM, these are never loaded at all, so they need no pinned
    memory. Without them "resident = size - ple - experts" still overstated VRAM, because vLLM
    loads only the text decoder. Measured on Flash-Next at a 38 GiB expert budget: the
    arithmetic predicted 15.72 GiB and `Model loading took` reported **10.1 GiB**. On a 24 GB
    card that gap is two window tiers — 32768 against the 131072 the hardware affords.

    It is only valid for a **text-only serve**: the MTP head does load if speculative decoding
    is enabled. `glq-chat` and `glq-code` never enable it, which is what makes the subtraction
    sound for the consumers that exist.

    **The three categories are mutually exclusive, non-text first.** Two tensors on Flash-Next
    (`mtp.layers.0.mlp.experts.{down_proj,gate_up_proj}`) match both "experts" and the MTP
    head; counting them twice is how `expert_offload_bytes` came to read 47.31 GiB against
    42.63 GiB of real expert tensors, and a consumer subtracting both would under-state
    resident — the dangerous direction.

    ``nontext_prefixes`` names MTP layers appended to the decoder stack, which no name rule
    can recognise (see `_layers_beyond_decoder`).
    """
    ple = expert = nontext = 0
    nontext_prefixes = tuple(nontext_prefixes)
    for name, t in state_dict.items():
        try:
            nbytes = t.numel() * t.element_size()
        except AttributeError:                                        # not a tensor
            continue
        if _is_nontext(name) or (nontext_prefixes and name.startswith(nontext_prefixes)):
            if not mtp_is_loaded:
                nontext += nbytes
        elif "experts" in name:
            expert += nbytes
        elif "ngram_embedding" in name and name.endswith("trellis_packed"):
            ple += nbytes
    return ple, expert, nontext


def _map_rate(bpw_map: dict, virtual_prefix: str, stored_prefixes, missing=2) -> int:
    """A sublayer's rate from a per-linear ``bpw_map``.

    A map is keyed by the STORED names, config.json's ``layer_bpw`` keys. A routed expert's
    gate/up is quantized as one matrix under a virtual name (``experts.{e}.gate_up_proj``)
    and stored as two (``gate_proj``/``up_proj``, ``w1``/``w3``); some checkpoints store the
    down projection under another leaf too (``w2``). So each stored name is looked up, then
    the virtual name (sensitivity.allocate_bpw keys its output that way), then ``default``,
    then ``missing`` (2), and every stored name of the one matrix must come out at the same
    rate. ``missing=None`` refuses a sublayer the map does not cover instead."""
    fallback = bpw_map.get(virtual_prefix, bpw_map.get('default', missing))
    rates = {p: bpw_map.get(p, fallback) for p in stored_prefixes}
    if None in rates.values():
        raise ValueError(
            f"the bpw map has no rate for {sorted(p for p, r in rates.items() if r is None)} "
            f"(nor for {virtual_prefix}, nor a 'default')")
    if len(set(rates.values())) > 1:
        raise ValueError(
            f"{virtual_prefix} is quantized as one matrix, stored as {sorted(rates)}, but the "
            f"bpw map gives them different rates {rates}; a jointly quantized gate/up takes "
            f"one rate")
    return next(iter(rates.values()))


#: Sibling linears the vLLM plugin merges into one layer (``glq_vllm.config._MERGE_MAP``; a
#: test pins the two together). A merged trellis layer has one K, so a map gives them one rate.
_TRELLIS_TIED_LEAVES = (frozenset({"q_proj", "k_proj", "v_proj"}),
                        frozenset({"gate_proj", "up_proj"}),
                        frozenset({"in_proj_qkv", "in_proj_z"}),
                        frozenset({"key_proj", "value_proj"}),
                        frozenset({"w1", "w3"}))

_ROUTED_EXPERT_KEY = re.compile(r"^(?P<root>.+\.experts)\.(?P<e>\d+)\.(?P<leaf>[^.]+)$")
_EXPERT_GATE_UP_LEAVES = frozenset({"gate_proj", "up_proj", "w1", "w3"})


def _show(keys, n=6):
    keys = sorted(keys)
    return ", ".join(keys[:n]) + (f" (+{len(keys) - n} more)" if len(keys) > n else "")


def validate_trellis_bpw_map(bpw_map: dict) -> dict:
    """A per-linear trellis map, checked before any model is loaded; returns it with int rates.

    * Every rate is an integer 2-8: 2-4 is one native stage, 5-8 a K=4 primary plus a K=bpw-4
      residual (``trellis_rvq_recipe``). A fractional rate has no recipe.
    * Linears the vLLM plugin merges (`_TRELLIS_TIED_LEAVES`) take one rate: the merged layer
      has one K.
    * All routed experts of one projection in a layer take one rate (gate and up count as one
      projection): the fused MoE op takes one K per projection.

    Errors name the offending keys. Completeness against the model is checked per sublayer as
    the run reaches it (`_map_rate` with ``missing=None``).
    """
    def ok(v):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return False
        if isinstance(v, float) and not v.is_integer():
            return False
        return 2 <= v <= 8

    bad = {k: v for k, v in bpw_map.items() if not ok(v)}
    if bad:
        raise ValueError(
            "a trellis bpw map takes integer rates 2-8 (2-4 native, 5-8 stacked as "
            f"4+(bpw-4)); got {_show(f'{k}={v!r}' for k, v in bad.items())}. A fractional map "
            "needs --codebook e8_shell (or e8p).")
    out = {k: int(v) for k, v in bpw_map.items()}

    tied = {}
    experts = {}
    for k, v in out.items():
        parent, _, leaf = k.rpartition(".")
        for group in _TRELLIS_TIED_LEAVES:
            if leaf in group:
                tied.setdefault((parent, group), {})[k] = v
        m = _ROUTED_EXPERT_KEY.match(k)
        if m:
            proj = "gate/up" if m["leaf"] in _EXPERT_GATE_UP_LEAVES else m["leaf"]
            experts.setdefault((m["root"], proj), {})[k] = v
    split = [rates for rates in tied.values() if len(set(rates.values())) > 1]
    if split:
        raise ValueError(
            "linears vLLM merges into one layer take one trellis rate (a merged layer has one "
            "K); the map splits " + "; ".join(
                _show(f"{k}={v}" for k, v in rates.items()) for rates in split[:4]))
    split = {key: rates for key, rates in experts.items() if len(set(rates.values())) > 1}
    if split:
        lines = []
        for (root, proj), rates in list(split.items())[:4]:
            by_rate = {}
            for k, v in rates.items():
                by_rate.setdefault(v, []).append(int(_ROUTED_EXPERT_KEY.match(k)["e"]))
            lines.append(f"{root}.*.{proj}: " + ", ".join(
                f"{v} bpw on experts {sorted(es)[:8]}" for v, es in sorted(by_rate.items())))
        raise ValueError(
            "all routed experts of one projection in a layer take one trellis rate (the fused "
            "MoE op has one K per projection); the map splits " + "; ".join(lines))
    return out


def _trellis_artifact_bpw(arts: dict):
    """The rate a trellis artifact was encoded at, read off its packing (16*K int16 columns per
    stage: ``trellis_packed`` plus the residual's ``trellis_packed2``); None if not trellis."""
    p1 = arts.get('trellis_packed')
    if p1 is None:
        return None
    p2 = arts.get('trellis_packed2')
    return int(p1.shape[1]) // 16 + (int(p2.shape[1]) // 16 if p2 is not None else 0)


def _artifact_padded_weights(arts: dict) -> int:
    """Padded weight count (m_pad * n_pad) for a quantized sublayer's artifact dict.

    Codebook-aware: the shell codebook stores int16 ``Qidxs`` of shape
    ``(m_pad, n_pad//8)`` (one group index per 8 weights), so the padded weight
    count is ``s0 * s1 * 8``. The e8p codebook stores int64 TC-packed
    ``Qidxs_e8p`` of shape ``(m_pad//16, n_pad//64, 8, 4)``, so the count is
    ``s0*16 * s1*64``. Every quantized entry carries exactly one of the two keys
    (the e8p PLE embedding edge case is handled upstream), so this resolves any
    mix of shell + e8p layers — e.g. a mixed-bpw e8p run whose PLE embedding is
    shell — without assuming a single codebook.
    """
    qt = arts.get('trellis_packed')
    if qt is not None:
        # packed [(m//16)*(n//16), ceil(256*K/16)==16K]; padded weights m*n == numel*16/K.
        K = max(qt.shape[1] // 16, 1)
        return int(qt.numel() * 16 // K)
    qe = arts.get('Qidxs_e8p')
    if qe is not None:
        return qe.shape[0] * 16 * qe.shape[1] * 64
    q = arts['Qidxs']
    return q.shape[0] * q.shape[1] * 8


def _e8p_stage_is_e81b(bpw):
    """Per-stage codebook type for the e8p N-stage RVQ recipe (bpw 2-8).

    True = E81B (256-entry, +1 bpw) residual; False = E8P (65536, +2 bpw).
    Each E8P stage adds 2 bpw and an E81B stage adds 1 bpw, so an odd bpw ends
    in a single E81B stage and an even bpw is all E8P — mirroring the shell
    full/small256 recipe. Single source of truth for both the quantize recipe
    and the artifact-storage naming so the two can never diverge.
    """
    if not (2 <= bpw <= 8):
        raise ValueError(f"e8p codebook supports bpw 2-8, got {bpw}")
    n_full = bpw // 2
    return [False] * n_full + ([True] if bpw % 2 == 1 else [])


def _e8p_rvq_recipe(bpw, e8p_cb, dev):
    """``(codebooks, resid_scales)`` for the e8p N-stage RVQ at ``bpw`` (2-8).

    Residual scales reuse the validated QuIP# constants: 3.45 (E8P->E8P) and
    2.04 (E8P->E81B). The scale between stage k-1 and k is set by stage k's
    codebook (the preceding stage is always E8P). Mirrors how the shell recipe
    reuses ``rs_self``/``rs_to_small`` across stages.
    """
    RS_E8P, RS_E81B = 3.45, 2.04
    stage_is_e81b = _e8p_stage_is_e81b(bpw)
    e81b_cb = None
    if any(stage_is_e81b):
        from .codebook_e8p import E81BCodebook
        e81b_cb = E81BCodebook(device=dev, verbose=False)
    codebooks = [e81b_cb if t else e8p_cb for t in stage_is_e81b]
    resid_scales = [RS_E81B if stage_is_e81b[k] else RS_E8P
                    for k in range(1, len(codebooks))]
    return codebooks, resid_scales


# ---- model profiles ----
# Each profile encapsulates architecture-specific paths for layer access,
# embedding access, state dict key prefix, and forward kwargs.

_MODEL_PROFILES = {
    'NemotronHForCausalLM': {
        # The whole Nemotron-3 / 3.5 TEXT family: Lightning-30B-A3B, Super-120B-A12B,
        # Nano-30B-A3B. Hybrid tower — Mamba-2 / MoE / attention interleaved per
        # `layers_block_type` — with the same non-gated `NemotronHExperts` the VL wrapper
        # nests. Verified on a meta `NemotronHForCausalLM` (transformers 5.19.0), against
        # the real Lightning-30B config: 52 blocks = 23 mamba + 23 moe + 6 attention,
        # experts `up_proj` [128, 1856, 2688] / `down_proj` [128, 2688, 1856].
        #
        # MODULE path, not the checkpoint's. transformers' own conversion mapping renames
        # `backbone.` -> `model.` on load (`conversion_mapping.py`, the `nemotron_h` entry),
        # so these two were written for the pre-native trust-remote-code tree and resolved
        # nothing on 5.17+ — which is an empty quantize, not an error.
        'layers_attr': 'model.layers',
        'embed_attr': 'model.embeddings',       # not embed_tokens
        'rotary_attr': None,       # NemotronHAttention applies no rotary (NoPE)
        # ...and this one IS the checkpoint spelling, which is why it does not change.
        'sd_prefix': 'backbone.layers',
        # CHECKPOINT spelling again, for the same reason sd_prefix is: the module is
        # `model.embeddings` but the file says `backbone.embeddings.weight`.
        'embed_key': 'backbone.embeddings.weight',
        'trust_remote_code': False,   # native since transformers 5.3; 5.18+ for the VL wrapper
        # NOT 'nemotron_h'. That branch passes `cache_params=None`, and NemotronHBlock.forward
        # has no such parameter — it passes `cache_params=past_key_values` to the mixer itself
        # and forwards `**kwargs`, so they collide on every Mamba block. It also forces eager
        # attention, whose causality here comes only from a mask the per-layer calibration
        # forward does not pass. See the Omni entry below for the same reasoning.
        'forward_kwargs': 'default',
        # `NemotronHExperts` holds two bare 3-D nn.Parameters with no nn.Linear children, so
        # nothing walks them without this: 54.7 of 61.3 GiB (89.2%) on Lightning-30B.
        'stacked_experts': True,
        # ...and the checkpoint stores them one 2-D tensor per expert, which the streaming
        # path's own `load_state_dict` does not reconcile. See `_convert_state_nemotron_h`.
        'convert_state': 'nemotron_h',
    },
    'NemotronH_Omni_Reasoning_V3': {
        # NVIDIA-Nemotron-3.5-Super-VL-120B-A12B (model_type `nemotron_h_omni`): a RADIO
        # vision tower + projector wrapped around an ordinary `NemotronHForCausalLM`, which
        # the wrapper builds itself from `config.text_config`. 88 blocks, measured from the
        # tensors and from the config: **40 linear_attention (Mamba-2) + 40 moe + 8
        # full_attention**. No audio tower in this checkpoint (`sound_config: null`) despite
        # the "omni" name. 231.8 GiB over 43,079 tensors in 63 shards.
        #
        # Every path below was read off a meta-instantiated model on transformers 5.20.1,
        # because the CHECKPOINT and the MODULE disagree by design and only one of them is
        # right for each field. transformers' own conversion mapping for `nemotron_h`
        # (conversion_mapping.py) renames `backbone.` -> `model.` and merges the per-expert
        # tensors, so:
        #   layers_attr / embed_attr  are MODULE paths   -> language_model.model.*
        #   sd_prefix                 is the CHECKPOINT prefix -> language_model.backbone.*
        # Using `backbone.layers` as layers_attr (as the older NemotronHForCausalLM entry
        # still does) resolves nothing on tf 5.20; using `model.layers` as sd_prefix matches
        # zero tensors, which is an empty quantize rather than an error.
        'layers_attr': 'language_model.model.layers',
        'embed_attr': 'language_model.model.embeddings',   # NOT embed_tokens
        # NemotronHAttention applies no rotary at all (NoPE), like the text-only entry below.
        'rotary_attr': None,
        'sd_prefix': 'language_model.backbone.layers',
        'embed_key': 'language_model.backbone.embeddings.weight',
        # Native since transformers 5.18, so no remote code is needed and none is fetched;
        # 5.14-5.17 have `nemotron_h` but not the wrapper and do need `--trust-remote-code`.
        # The text tower is the same class either way. One serving-side caveat, irrelevant to
        # quantization: the native port names the projector `multi_modal_projector` while the
        # checkpoint spells it `mlp1.*`. Streaming copies those bytes by checkpoint key and
        # never builds the module, so the saved spelling is preserved.
        'trust_remote_code': False,
        # NOT 'nemotron_h'. That branch supplies `cache_params=None`, and NemotronHBlock.forward
        # does not take `cache_params` — it passes `cache_params=past_key_values` to the mixer
        # itself and forwards **kwargs, so the two collide with "got multiple values for
        # keyword argument 'cache_params'" on every one of the 40 Mamba blocks. The branch also
        # forces `_attn_implementation = "eager"`, and this model's eager path applies causality
        # only through a mask that the per-layer calibration forward does not pass — measured,
        # perturbing later tokens moved earlier outputs under eager/no-mask and not at all
        # under sdpa/no-mask, so the 8 attention layers would calibrate bidirectionally.
        # `default` keeps sdpa, which is causal with no mask.
        'forward_kwargs': 'default',
        # No `causal_mask`: a 4-D mask reaches the Mamba mixer's padding-state helper and
        # raises on the sequence dimension. sdpa with no mask already matches the model.
        #
        # No `skip_linears`: every quantizable matrix clears the gates. The nn.Linear walk
        # sees only mamba in_proj [18560,4096] / out_proj [4096,8192]; MoE
        # shared_experts.up/down_proj [5376,4096]/[4096,5376] and fc1/fc2_latent_proj
        # [1024,4096]/[4096,1024]; attention q/o [4096,4096] and k/v [256,4096]. All out-dims
        # are 32-divisible. The router needs no entry because `NemotronHTopkRouter` holds a
        # bare nn.Parameter plus an fp32 buffer rather than an nn.Linear, so the walk never
        # sees it — structurally excluded, like sarvam's gate.
        'multimodal_text': True,
        # Mandatory, and it earns its place twice: it forces --streaming, and the wrapper
        # declares `_keys_to_ignore_on_load_unexpected = [r"mtp\."]` and builds no MTP module
        # at all, so a non-streaming save would silently drop the 5.40 GiB head — the Qwen3.5
        # failure. It also makes the streaming path derive sd_prefix from the real keys.
        #
        # `NemotronHExperts` holds two 3-D nn.Parameters, `up_proj` [512,2688,1024] and
        # `down_proj` [512,1024,2688], with **no gate** — the forward is up -> relu**2 ->
        # down, and the input width is the LATENT (1024), since the experts sit behind
        # fc1_latent_proj. Those parameters have no nn.Linear children, so without this flag
        # nothing walks them and a run skips 210.0 of 231.8 GiB (90.6%) while reporting
        # success. `_make_nongated_expert_hook` and `_expand_nongated_experts` handle the
        # missing gate; `_require_supported_expert_layout` still refuses a stacked container
        # whose profile omits this flag.
        'stacked_experts': True,
        # ...and the CHECKPOINT stores those experts one 2-D tensor per expert per
        # projection, which transformers reconciles with a `MergeModulelist` conversion that
        # the streaming path's own `load_state_dict` never runs. See
        # `_convert_state_nemotron_h`.
        'convert_state': 'nemotron_h',
    },
    'Gemma4ForConditionalGeneration': {
        # Multimodal — language decoder lives at model.language_model. The
        # streaming branch in `quantize()` drives the right block class
        # (Gemma4TextDecoderLayer) and overrides `sd_prefix` directly, so
        # the layers_attr / embed_attr / sd_prefix entries here are the
        # non-streaming defaults that we don't currently exercise on the
        # 31B model (it doesn't fit). Kept correct for future small Gemma
        # 4 variants.
        'layers_attr': 'model.language_model.layers',
        'embed_attr': 'model.language_model.embed_tokens',
        'rotary_attr': 'model.language_model.rotary_emb',
        'sd_prefix': 'model.language_model.layers',
        'trust_remote_code': False,
        'forward_kwargs': 'gemma4',
    },
    'Gemma4UnifiedForConditionalGeneration': {
        # gemma-4-12B-it (model_type `gemma4_unified`): a vision+audio
        # multimodal wrapper around a DENSE Gemma-4 text decoder. Same module
        # layout as Gemma4ForConditionalGeneration (decoder at
        # model.language_model.*), but dense — hidden_size_per_layer_input == 0
        # (no PLE) and num_kv_shared_layers == 0 (no KV sharing), so those
        # gemma4 code paths auto-skip. Streaming branch overrides sd_prefix and
        # picks the Gemma4Unified* classes by arch/model_type.
        'layers_attr': 'model.language_model.layers',
        'embed_attr': 'model.language_model.embed_tokens',
        'rotary_attr': 'model.language_model.rotary_emb',
        'sd_prefix': 'model.language_model.layers',
        'trust_remote_code': False,
        'forward_kwargs': 'gemma4',
    },
    'MuseGlimmerForConditionalGeneration': {
        # Muse-Glimmer-30B (model_type `muse_glimmer`): a vision+text multimodal
        # wrapper around a DENSE causal decoder, same module layout as the
        # Gemma-4 entries above (decoder at model.language_model.*). 52 layers,
        # hidden 6656 / intermediate 19968 — non-power-of-2, which is exactly
        # where trellis beats e8p (e8p's pow2 padding inflated the 31B by 2.1x).
        # Every linear is 16-divisible on both axes, so the 16x16 trellis tiles fit.
        #
        # sd_prefix MUST be the language_model path: `model.layers.*` (the default)
        # matches ZERO tensors here, and _load_layer_state would then find nothing
        # per layer — an empty quantize rather than a clean error. The vision tower
        # is 806 of 1436 tensors and stays bf16; the streaming branch already skips
        # it by keying on "language_model".
        #
        # Note self_attn.gate_proj (4096x6656, one per layer) — an extra attention
        # gating projection not present in the gemma-4 blocks. It is an ordinary
        # nn.Linear so the quantizer picks it up, but serving must map it too.
        'layers_attr': 'model.language_model.layers',
        'embed_attr': 'model.language_model.embed_tokens',
        'rotary_attr': 'model.language_model.rotary_emb',
        'sd_prefix': 'model.language_model.layers',
        'trust_remote_code': False,     # repo ships no auto_map, and policy forbids it
        'forward_kwargs': 'default',
        'multimodal_text': True,
    },
    'Qwen3_5ForConditionalGeneration': {
        # Qwen3.5 (model_type `qwen3_5`, e.g. Qwen/Qwen3.5-0.8B): a vision+text
        # multimodal wrapper around a HYBRID text tower — per 4 layers, 3
        # GatedDeltaNet (linear-attention) blocks + 1 full-attention block —
        # plus an MTP head and tied embeddings over a 248k vocab. Decoder at
        # model.language_model.* like the entries above; vision tower, mtp.*
        # and embeddings stream through bf16 verbatim and the layer_bpw
        # whitelist keeps them unquantized at serve time.
        #
        # skip_linears: the GDN blocks carry two 16-row projections
        # (in_proj_b / in_proj_a) that parameterize the delta-rule dynamics.
        # 16 rows is below the trellis kernel's out%32 floor, so a quantized
        # b/a could never serve — and they are the likeliest place to wreck
        # the recurrence. ~0.03M params total; kept bf16. conv1d is not an
        # nn.Linear and never enters the walk.
        #
        # STREAMING IS MANDATORY for this arch: the non-streaming save
        # iterates named_parameters() on a class that has no mtp.* modules
        # (transformers drops them via _keys_to_ignore_on_load_unexpected),
        # silently losing the MTP head. _require_streaming_for_wrapper
        # enforces this with a clear error.
        'layers_attr': 'model.language_model.layers',
        'embed_attr': 'model.language_model.embed_tokens',
        'rotary_attr': 'model.language_model.rotary_emb',
        'sd_prefix': 'model.language_model.layers',
        'trust_remote_code': False,
        'forward_kwargs': 'default',
        'multimodal_text': True,
        # Qwen3_5TextRotaryEmbedding expands to 3 rope grids unconditionally, without the
        # config declaring mrope_section, so the 3-D position_ids cannot be detected from
        # rope_parameters the way Qwen4Exp's are.
        'mrope_position_ids': True,
        'skip_linears': ('.in_proj_b', '.in_proj_a'),
    },
    'Qwen4ExpForConditionalGeneration': {
        # Qwen3.8-Flash-Next (model_type `qwen4_exp`): a vision+text multimodal wrapper
        # around a hybrid text tower — 36 `linear_attention` blocks and 12
        # `qwen_sparse_attention` blocks (note: there is no `full_attention` layer type
        # despite the config's `full_attention_interval`) — plus an MTP head, a sparse
        # attention indexer, hyper-connections, and a PLE n-gram table.
        #
        # Mass, measured from the safetensors headers: 225 GiB of fused MoE experts (67%),
        # 96 GiB of PLE n-gram embeddings (29%), ~14 GiB everything else. The experts are
        # stacked 3-D Parameters, hence `stacked_experts` — without it the walk misses
        # two thirds of the model and says nothing. The n-gram table is an Embedding and
        # stays bf16, so a 4 bpw run lands near 166 GiB, not 84.
        #
        # skip_linears — every one measured on the meta-instantiated model, and every one
        # fails the trellis out%32 serving gate, so a quantized version could never serve:
        #   .in_proj_b / .in_proj_a   [48, 2560]    GDN delta-rule dynamics (48%32=16).
        #                                           Qwen3.5's are 16 rows; this arch's are
        #                                           48, so the number is not transferable.
        #   .shared_expert_gate       [1, 2560]     MoE shared-expert router.
        #   .block_inject_weight      [4, 10240]    hyper-connection injection.
        # `.indexer.` is skipped for a different reason: at [640, 2560] it would quantize
        # fine, but it selects which tokens attend at all, and perturbing that changes the
        # sparse pattern rather than merely adding weight noise. ~20M params total.
        # `mlp.gate` needs no entry — it is not an nn.Linear, so the walk never sees it.
        #
        # STREAMING IS MANDATORY: `mtp` is absent from the meta-instantiated class
        # (transformers drops it via _keys_to_ignore_on_load_unexpected), so a
        # non-streaming save would silently drop the MTP head — the Qwen3.5 failure.
        'layers_attr': 'model.language_model.layers',
        'embed_attr': 'model.language_model.embed_tokens',
        'rotary_attr': 'model.language_model.rotary_emb',
        'sd_prefix': 'model.language_model.layers',
        'trust_remote_code': False,
        'forward_kwargs': 'default',
        'multimodal_text': True,
        'stacked_experts': True,
        # The 12 qwen_sparse_attention layers run an indexer that dereferences
        # attention_mask unconditionally ("the mask is never None here", per its own
        # comment), so calling a layer directly with None raises. The model builds it with
        # create_causal_mask(allow_is_causal_skip=False); we must supply the same thing.
        'causal_mask': True,
        # The n-gram table: 128 shards of [2500012, 160] = [320001536, 160] bf16 = 95.4 GiB,
        # 60% of a 4 bpw checkpoint on its own. Trellis rather than shell because 160 is not
        # a power of two: shell's full Hadamard would pad every row to 256 (a 1.6x tax),
        # while block-diagonal RHT leaves 160 exactly. Measured on real rows, the tiling
        # choice costs nothing in quality (17.49 dB row-tiled per-row vs 17.39 dB 16x16 —
        # benchmarks/_ple_tiling_sqnr.py), and a gathered row decodes in 0.049 ms against
        # shell's 0.079 ms.
        'ple_embed': {
            'prefix': ('model.language_model.layers.1.ple.ple_embedding'
                       '.ngram_embedding'),
            'codebook': 'trellis',
            'bpw': 3,
            'block_diagonal': True,
            'shards': 128,
        },
        # `.input_mix_weight_down` / `_up` [320, 10240] are the hyper-connection mixers —
        # they decide how the residual streams combine, the role a router plays. Two
        # independent reasons they stay bf16:
        #   quality:     worst-reconstructing group in the 3 bpw run, mean SQNR 15.33 dB
        #                against a 15.91 dB model mean and a 12.82 dB worst matrix
        #                (routed experts 15.90, shared expert 16.74). 0.35% of params,
        #                so quantizing them buys 0.95 GiB of 77.5 for the largest
        #                per-matrix error in the file.
        #   servability: vLLM builds both with `quant_config=None` — down is merged with
        #                `.block_inject_weight` into one MergedColumnParallelLinear, up is
        #                a ReplicatedLinear — so `get_quant_method` is never called and a
        #                quantized one fails weight loading outright. Upstream FP8
        #                checkpoints leave them bf16 too. `.block_inject_weight`, the
        #                third shard of that merged linear, was already skipped; these
        #                complete the set, which has to be all-or-nothing because one
        #                parameter cannot mix GLQ and bf16 shards.
        'skip_linears': ('.in_proj_b', '.in_proj_a', '.shared_expert_gate',
                         '.block_inject_weight', '.indexer.',
                         '.input_mix_weight_down', '.input_mix_weight_up'),
    },
    'SarvamMoEForCausalLM': {
        # sarvam-30b (model_type `sarvam_moe`, trust_remote_code): a dense-text
        # MoE. Standard `model.layers.*` layout; embeddings at
        # `model.word_embeddings`; global rotary at `model.rotary_emb`. Each
        # SarvamMoEDecoderLayer self-selects dense-vs-MoE MLP by layer_idx
        # (first_k_dense_replace). Experts are per-expert nn.Linear in a
        # ModuleList (+ a shared expert) so the nn.Linear quant loop picks them
        # up; the router (SarvamMoEGate) is an nn.Parameter so it is skipped and
        # stays dense. The attention requires precomputed position_embeddings,
        # so the streaming path builds the rotary from `rotary_attr`.
        'layers_attr': 'model.layers',
        'embed_attr': 'model.word_embeddings',
        'rotary_attr': 'model.rotary_emb',
        'sd_prefix': 'model.layers',
        'trust_remote_code': True,
        'forward_kwargs': 'default',
        # Routed MoE experts feed vLLM's FusedMoE, whose fused dequant kernel
        # takes a SINGLE input rotation (w13_SV) for the stacked gate+up (w13).
        # gate_proj/up_proj quantized separately each carry their OWN random
        # Hadamard SV, so they cannot be stacked under one SV (the fused-QKV
        # shared-SV trap). Fusing gate+up into one ``gate_up_proj`` matrix
        # BEFORE quantization yields one shared SV/SU/Wscale/inv_resid_scale —
        # matching FusedMoE's w13 layout exactly (same pattern as a fused QKV).
        # Applies to routed experts only; the dense (first_k_dense) MLP and the
        # shared expert stay split and use vLLM's per-shard merged-linear path.
        'fuse_expert_gate_up': True,
    },
    'Kolibri1ForCausalLM': {
        # Kolibri-1 (Aleph Alpha, model_type `kolibri1`, transformers >= 5.20.0): a
        # text-only MoE, 78B total / 3.46B active. 50 layers, 384 routed experts of
        # intermediate size 512 with sigmoid top-6 routing, plus one shared expert.
        # Standard `model.layers.*`; all three attribute paths verified on a
        # meta-instantiated Kolibri1ForCausalLM rather than assumed.
        #
        # 96.7% of the parameters are routed experts, which makes every silent
        # under-quantization failure mode maximally expensive here: a run that misses them
        # produces a "3 bpw" checkpoint still weighing ~146 GiB of 145.48.
        'layers_attr': 'model.layers',
        'embed_attr': 'model.embed_tokens',
        'rotary_attr': 'model.rotary_emb',
        'sd_prefix': 'model.layers',
        'trust_remote_code': False,
        # The decoder layer takes exactly the default branch's kwargs, and needs no
        # per-layer-type rotary: Kolibri1Attention applies RoPE only when its own
        # `is_sliding` is set (RoPE lives in the sliding-window layers only) and passes
        # `sliding_window` to the attention interface itself, keyed on layer_idx.
        'forward_kwargs': 'default',
        # 40 of the 50 layers are sliding-window (513), and the model's attention passes
        # `sliding_window=` to the attention interface — which `sdpa`, the default, ignores
        # in favour of the mask. With no mask those layers calibrate against the whole
        # sequence instead of a 513-token window, and the MoE block downstream inherits the
        # error. `_causal_mask_for` picks the sliding builder per layer_idx.
        'causal_mask': True,
        # Experts are 3-D nn.Parameters (`experts.gate_up_proj` [384,1024,2560],
        # `experts.down_proj` [384,2560,512]) that the nn.Linear walk cannot see. Also
        # required for serving, not just for coverage: vLLM's FusedMoE gives the stacked
        # gate+up a SINGLE per-expert Wscale, so the two must be quantized jointly.
        'stacked_experts': True,
        # ...but the CHECKPOINT stores them one tensor per expert, and spells three keys
        # differently from transformers, which declares no conversion for them. See
        # `_convert_state_kolibri1`.
        'convert_state': 'kolibri1',
    },
    'Kolibri1_1ForCausalLM': {
        # Kolibri-1.1 (Aleph Alpha, model_type `kolibri1_1`; transformers main since
        # 2026-11-24, in no release up to 5.24.1). Kolibri-1's layout and checkpoint
        # spellings, published as FP8 only (128x128 `weight_scale_inv`, see `_dequant_fp8`),
        # with three changes read off `tests/models/kolibri_1_1.json` and a meta-built layer:
        # layers 0-1 have a dense MLP (`mlp_only_layers`); the 10 `indexed_attention` layers
        # (NoPE, sparse) share K/V (`kv_source_layers`: 9, 14, 49 read layer 4; 34, 39, 44
        # read layer 29) and the key pool of the preceding index layer (`index_layers`).
        'layers_attr': 'model.layers',
        'embed_attr': 'model.embed_tokens',
        'rotary_attr': 'model.rotary_emb',
        'sd_prefix': 'model.layers',
        'trust_remote_code': False,
        'forward_kwargs': 'default',
        # Sliding layers need their window; the indexer raises without an explicit 4-D mask.
        'causal_mask': True,
        'stacked_experts': True,
        'convert_state': 'kolibri1',
        # `_keep_in_fp32_modules_strict`: added to the sigmoid router scores before top-k.
        'keep_fp32': ('e_score_correction_bias',),
        # Calibration runs one layer at a time, so GLQ carries the shared K/V and the index
        # pool between layers itself (`_KvSourceAndPoolState`).
        'cross_layer_state': 'kv_source_and_index_pool',
        # The six reader layers keep `q_proj` bf16: aleph-alpha-inference's
        # `NativeSparseAttention._query_projection` slices the raw q rows of `qkv_proj` there
        # and refuses any quantized weight but block FP8. Readers are found structurally (an
        # attention with `q_proj` and no `k_proj`), see `_collect_linears`.
        'kv_reader_q_unquantized': True,
    },
    'Lfm2MoeForCausalLM': {
        # LFM2-8B-A1B (Liquid AI, model_type `lfm2_moe`): a hybrid text MoE, 8.3B total. Each
        # layer is a gated short convolution or full attention (`layer_types`; 18 conv + 6
        # attention), then a dense SwiGLU MLP (`feed_forward.w1/w3/w2`, the first
        # `num_dense_layers`) or a sparse block of 32 experts, top 4, with sigmoid routing and
        # an fp32 `expert_bias`. Paths read off a meta-built `Lfm2MoeForCausalLM`.
        'layers_attr': 'model.layers',
        'embed_attr': 'model.embed_tokens',
        # transformers <= 5.25 names the rotary `model.pos_emb`, where the heuristic finds
        # nothing, and the attention layers unpack `cos, sin = position_embeddings` from what
        # it passes. 5.26 renamed it `model.rotary_emb` (same class, same call). The first
        # path that resolves wins, so on <= 5.25 it is still `pos_emb`.
        'rotary_attr': ('model.rotary_emb', 'model.pos_emb'),
        'sd_prefix': 'model.layers',
        'trust_remote_code': False,
        # The layer takes the default kwargs whichever operator it holds. No `causal_mask`:
        # the conv layers apply the mask as a 2-D padding mask, and sdpa with no mask is
        # already causal for the attention layers.
        'forward_kwargs': 'default',
        # Experts are 3-D Parameters (`experts.gate_up_proj` [32, 3584, 2048],
        # `experts.down_proj` [32, 2048, 1792]); the checkpoint stores them per expert.
        'stacked_experts': True,
        'convert_state': 'lfm2_moe',
        # ...as `experts.{e}.w1|w3|w2`, and the GLQ checkpoint keeps those names: vLLM's
        # LFM2-MoE loader reads experts by `ckpt_names=("w1", "w2", "w3")` and skips any other
        # spelling without an error. Order is gate, up, down.
        'expert_leaf_names': ('w1', 'w3', 'w2'),
        # An fp32 buffer transformers keeps fp32 in a bf16 model. It is added to the sigmoid
        # scores before top-k, so a bf16 copy changes which experts a token reaches near a tie.
        'keep_fp32': ('expert_bias',),
    },
    'Glm5NextForConditionalGeneration': {
        # GLM-5.3-Flash (model_type `glm5_next`, text `glm5_next_text`, transformers >= 5.17):
        # 314B total. A vision tower wrapped around a 45-layer hybrid decoder, 34 KDA (Kimi
        # linear attention) and 11 MLA layers with a DeepSeek sparse-attention indexer, every
        # layer carrying 4 hyper-connection streams. Layers 0-2 have a dense MLP; 3-44 have
        # 288 routed experts (top 8, inter 2048) plus one shared expert, and the routed
        # experts are 97% of the parameters. The MTP head is a 46th layer, `layers.45`,
        # outside the decoder loop, and is copied as-is.
        #
        # Module and checkpoint paths agree here, verified on a meta-built model.
        'layers_attr': 'model.language_model.layers',
        'embed_attr': 'model.language_model.embed_tokens',
        'rotary_attr': None,       # NoPE: qk_rope_head_dim is 0 and no rotary is built
        'sd_prefix': 'model.language_model.layers',
        'embed_key': 'model.language_model.embed_tokens.weight',
        'trust_remote_code': False,
        'forward_kwargs': 'default',
        'multimodal_text': True,
        # Experts are 3-D Parameters (`gate_up_proj` [288, 4096, 4096], `down_proj`
        # [288, 4096, 2048]); the checkpoint stores them per expert, and spells the
        # hyper-connection, forget-gate and short-conv tensors differently from the module.
        'stacked_experts': True,
        'convert_state': 'glm5_next',
        # The indexer reads `attention_mask` as a 2-D [B, S] boolean padding mask and raises
        # on None. Causality comes from the indexer itself, so all-visible is what the model
        # passes for an unpadded batch.
        'bool_attention_mask': True,
        # `_keep_in_fp32_modules_strict` of the model through transformers 5.22.2; a newer
        # transformers' additions are taken from the model itself (`_keep_fp32_names`). A
        # bf16 router bias changes which experts each calibration token reaches.
        'keep_fp32': ('e_score_correction_bias', 'conv1d', 'dt_bias', 'A_log'),
        # Every attention projection, KDA, MLA and indexer alike. vLLM 0.32 builds all of
        # them with `quant_config=None`, so a quantized one could not load. They are 3% of
        # the model.
        'skip_linears': ('.self_attn.',),
    },
}

# Qwen4 MoE (Qwen/Qwen4-35B-A3B, model_type `qwen4_moe`, transformers >= 5.26). transformers
# implements it as the Qwen4Exp classes with no overridden layer, and vLLM main serves it with
# its Qwen4Exp model, so it takes Qwen4Exp's profile: the same module paths, stacked experts,
# indexer mask and skip set. Two things differ:
#   ple_embed            the n-gram table is 128 shards of [1250028, 128] on layer index 1,
#                        38.15 GiB, 36% of the checkpoint. 4 bpw rather than Qwen4Exp's 3: on
#                        Flash-Next's real rows 3 bpw measured 17.5 dB against ~23.3 dB at 4.
#   tokenizer_subfolder  the root tokenizer is `Qwen4Tokenizer` from the repo's own
#                        tokenization_qwen4.py (tiktoken, remote code). `tokenizer-compat/`
#                        holds a standard tokenizer.json with the same vocabulary.
_MODEL_PROFILES['Qwen4MoeForConditionalGeneration'] = {
    **_MODEL_PROFILES['Qwen4ExpForConditionalGeneration'],
    'ple_embed': {
        **_MODEL_PROFILES['Qwen4ExpForConditionalGeneration']['ple_embed'],
        'bpw': 4,
    },
    'tokenizer_subfolder': 'tokenizer-compat',
}

_DEFAULT_PROFILE = {
    'layers_attr': None,   # use heuristic
    'embed_attr': None,    # use heuristic
    'rotary_attr': None,   # use heuristic
    'sd_prefix': 'model.layers',
    'trust_remote_code': False,
    'forward_kwargs': 'default',
}


def _detect_profile(config):
    """Detect model profile from config architecture."""
    arch = (config.architectures or [""])[0] if hasattr(config, 'architectures') else ""
    return _MODEL_PROFILES.get(arch, _DEFAULT_PROFILE)


def _tokenizer_subfolder(profile, trust_remote_code):
    """The repo subfolder to load the tokenizer from, or None for the root.

    A profile names one when the root tokenizer needs the repo's own code; with
    ``--trust-remote-code`` the root is used as before.
    """
    if trust_remote_code:
        return None
    return (profile or {}).get('tokenizer_subfolder')


def _load_tokenizer(model_name, profile, trust_remote_code):
    """The calibration tokenizer, from the subfolder the profile names (if any)."""
    from transformers import AutoTokenizer
    sub = _tokenizer_subfolder(profile, trust_remote_code)
    if sub:
        print(f"  tokenizer: {model_name}/{sub} (the root tokenizer needs the repo's own code)")
    return AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=trust_remote_code, **({'subfolder': sub} if sub else {}))


def _is_multimodal_text(arch, profile=None):
    """True when the decoder to quantize is nested under a multimodal wrapper.

    Such checkpoints also carry vision/audio tower stacks with their own ``.layers.0.*``
    keys, so the streaming branch must derive ``sd_prefix`` from a key containing
    "language_model" instead of matching a bare ``.layers.0.``. Mistral3 and Gemma-4 were
    detected by substring; new archs opt in with ``'multimodal_text': True`` in their
    profile so the check stays declarative rather than accreting name patterns.
    """
    if profile and profile.get('multimodal_text'):
        return True
    if "Mistral3" in arch:
        return True
    return "Gemma4" in arch and "ForConditionalGeneration" in arch


def _has_segment(key: str, segment: str) -> bool:
    """Is ``segment`` a whole dotted component of ``key``?

    Substring and prefix matching are each wrong in one direction here:
    ``model.layers.0.mtpool.weight`` *contains* "mtp" and is an ordinary text weight, while
    Nemotron's MTP keys are spelled ``language_model.mtp.layers.…`` and so do not *start*
    with it. Same rule as `_is_nontext`, applied at any depth.
    """
    return segment in key.split(".")


#: Checkpoint spellings of a text decoder's input embedding. ``embed_tokens`` is the
#: transformers convention; NemotronH calls its own ``embeddings``, so a multimodal wrapper
#: around one spells the key ``language_model.backbone.embeddings.weight`` and a lookup for
#: ``embed_tokens.weight`` alone finds nothing.
_EMBED_KEY_SUFFIXES = ("embed_tokens.weight", "embeddings.weight")


def _streaming_wrapper_keys(weight_map, is_gemma4=False):
    """``(embed_key, sd_prefix)`` for a multimodal wrapper, derived from the real keys.

    Derived rather than taken from the profile because the checkpoint layout moves under us:
    transformers <5.10 saved the Mistral3 text decoder under ``language_model.model.*`` and
    >=5.10 (with gemma-4) uses ``model.language_model.*``. ``sd_prefix`` is ``None`` when
    nothing matched, leaving the caller's profile value in place.

    Two things this must not do, both measured against
    NVIDIA-Nemotron-3.5-Super-VL-120B-A12B:

    * **pick the MTP head.** A speculative-decoding head is its own ``.layers.N.*`` stack
      under the same ``language_model`` namespace — 8 matching keys against the backbone's 9 —
      so the bare match is decided by shard ordering. It happens to land on the backbone in
      that model's index today; a re-sharded or resumed checkpoint flips it, and quantizing a
      1-layer stack as if it were an 88-layer decoder is the kind of wrong that finishes.
    * **miss the embedding.** That model's is ``…backbone.embeddings.weight``, which matches
      no ``embed_tokens`` lookup, and the old fallback was a hardcoded guess.

    Ambiguity raises. Several distinct non-MTP decoder stacks in one checkpoint is not
    something to resolve by iteration order.
    """
    embed_key = next(
        (k for k in weight_map
         if k.endswith(_EMBED_KEY_SUFFIXES)
         and "vision" not in k and "per_layer" not in k
         and not _has_segment(k, "mtp")), None)
    if embed_key is None:
        embed_key = ("model.language_model.embed_tokens.weight" if is_gemma4
                     else "language_model.model.embed_tokens.weight")

    prefixes = sorted({k.split(".layers.")[0] + ".layers" for k in weight_map
                       if ".layers.0." in k and "language_model" in k
                       and not _has_segment(k, "mtp")})
    if len(prefixes) > 1:
        raise ValueError(
            f"ambiguous text-decoder prefix: {prefixes} all look like language-model layer "
            f"stacks. Picking one by iteration order would quantize whichever the shards "
            f"happen to list first; declare the right one in the profile's sd_prefix.")
    return embed_key, (prefixes[0] if prefixes else None)


def _streaming_embed_key(weight_map, profile, derived=None):
    """The CHECKPOINT key holding the text decoder's input embedding.

    A third spelling problem of the same family as ``sd_prefix`` vs ``layers_attr``. The
    streaming path used ``profile['embed_attr'] + ".weight"`` — a MODULE path — which was
    fine while every architecture spelled the two the same. NemotronH does not:
    transformers renames ``backbone.`` to ``model.`` on load, so the module is
    ``model.embeddings`` while the checkpoint keeps ``backbone.embeddings.weight``. Measured
    on Nemotron-3.5-Lightning-30B: 6,242 keys under ``backbone.``, **zero** under
    ``model.``. The old code therefore raised ``KeyError: 'model.embeddings.weight'`` four
    frames down inside the shard loader, naming neither the profile nor the real key.

    Resolution order, most specific first:

    1. the profile's declared ``embed_key``, when the checkpoint actually has it;
    2. ``derived`` — what the multimodal branch found by scanning the real keys;
    3. ``embed_attr + ".weight"``, which is still right for every architecture whose module
       and checkpoint spellings agree (Kolibri-1, sarvam, the default profile).

    A declared key that is absent is a miss, not an error: a re-sharded or already-converted
    checkpoint may legitimately use the module spelling. Only exhausting all three raises,
    and it names what it looked for.
    """
    declared = (profile or {}).get('embed_key')
    attr = (profile or {}).get('embed_attr') or 'model.embed_tokens'
    fallback = f"{attr}.weight"
    for cand in (declared, derived, fallback):
        if cand and cand in weight_map:
            return cand
    tried = [c for c in (declared, derived, fallback) if c]
    nearby = sorted(k for k in weight_map if 'embed' in k)[:5]
    raise ValueError(
        f"no embedding tensor in the checkpoint. Tried {tried}; keys containing 'embed' "
        f"are {nearby or '(none)'}. Set the profile's `embed_key` to the CHECKPOINT "
        f"spelling — it is not always `embed_attr` + '.weight', because transformers may "
        f"rename the module path on load.")


def _text_config(cfg, is_multimodal):
    """The config describing the TEXT decoder — the wrapper itself if not multimodal.

    Rotary classes read ``max_position_embeddings`` / ``rope_theta``, which on a
    multimodal wrapper live on ``cfg.text_config``, not the top level — passing the
    wrapper raises AttributeError *after* layer discovery has already succeeded. The
    gemma-4 branch has always used ``cfg.text_config`` explicitly; this is the same rule
    for the generic path. Falls back to the wrapper if there is no text_config.
    """
    if is_multimodal:
        return getattr(cfg, 'text_config', None) or cfg
    return cfg


def _meta_model_from_config(cfg, trust_remote_code=False, dtype=None, multimodal=False):
    """Instantiate a model from config, falling back to the multimodal auto-class.

    ``AutoModelForCausalLM.from_config`` raises ValueError for a multimodal wrapper
    (e.g. MuseGlimmerConfig), which killed the whole quantize run in ~2s. Vision-language
    models whose text half is an ordinary causal transformer load fine through
    ``AutoModelForImageTextToText``; the caller then descends to the text tower. If
    neither class accepts the config the original error propagates — an arch nothing can
    build must fail loudly, not yield a silently empty model.

    ``multimodal=True`` skips the CausalLM probe entirely: what that mapping does with a
    wrapper config varies by transformers version — 5.2 raises AttributeError, 5.14
    SUCCEEDS and returns the bare text tower (no language_model/visual, wrong state-dict
    prefix), which an exception-based fallback cannot distinguish from the real thing.
    """
    from transformers import AutoModelForCausalLM
    if multimodal:
        try:
            from transformers import AutoModelForImageTextToText
            return AutoModelForImageTextToText.from_config(
                cfg, trust_remote_code=trust_remote_code, dtype=dtype)
        except (ImportError, ValueError):
            pass  # safety net below: the historical CausalLM-then-fallback path
    try:
        return AutoModelForCausalLM.from_config(
            cfg, trust_remote_code=trust_remote_code, dtype=dtype)
    # ValueError: the auto-mapping rejects the config outright (MuseGlimmer).
    # AttributeError: the mapping RESOLVES — qwen3_5 maps to Qwen3_5ForCausalLM
    # "for VLM compatibility" — and then fails reading text-only attributes
    # (config.vocab_size) off the multimodal wrapper. Same required outcome.
    except (ValueError, AttributeError):
        try:
            from transformers import AutoModelForImageTextToText
        except ImportError:
            raise
        return AutoModelForImageTextToText.from_config(
            cfg, trust_remote_code=trust_remote_code, dtype=dtype)


class _ExpertProgress:
    """Throttled progress for routed-MoE expert quantization.

    Routed experts dominate a MoE layer — Qwen3.8-Flash-Next is 512 experts x 2 matrices =
    1024 quantizations per layer, ~2.5B parameters against ~34M for every other sublayer
    combined — and the expert branches report only a summary when all of them finish. That
    left a layer looking hung for minutes, with the incidental "no activations" notices the
    only output: those are emitted BEFORE quantization and only for unrouted experts, so
    they read like progress without being it.

    Periodic rather than per-expert: one line each would be ~49,000 lines for that model.
    No carriage returns either — these runs are nohup'd to a file, where a redrawing bar is
    unreadable.

    ``clock`` and ``emit`` are injected so the throttling and ETA arithmetic are testable
    without sleeping. Call ``update`` only from the collecting thread; calling it from
    workers would interleave output.
    """

    def __init__(self, total, interval=None, clock=None, emit=None, label="experts"):
        if interval is None:
            try:
                interval = float(os.environ.get("GLQ_QUANT_PROGRESS_SEC", "30"))
            except ValueError:
                interval = 30.0
        self.total = total
        self.interval = max(0.0, interval)
        self._clock = clock or time.perf_counter
        self._emit = emit or (lambda line: print(line, flush=True))
        self.label = label
        self.done = 0
        self._sqnr_sum = 0.0
        self._sqnr_n = 0
        self._t0 = self._clock()
        self._last = self._t0

    def update(self, sqnr=None, n=1):
        """Record ``n`` finished experts; emit a line if the interval has elapsed."""
        self.done += n
        if sqnr is not None:
            self._sqnr_sum += float(sqnr)
            self._sqnr_n += 1
        if not self.interval:
            return
        now = self._clock()
        if now - self._last >= self.interval and self.done < self.total:
            self._last = now
            self._emit(self._line(now))

    def finish(self):
        """Emit the closing line, so a layer shorter than one interval is not silent."""
        if self.interval and self.done:
            self._emit(self._line(self._clock()))

    def _line(self, now):
        elapsed = now - self._t0
        pct = (100.0 * self.done / self.total) if self.total else 100.0
        eta = ""
        if self.done and self.done < self.total:
            remaining = (elapsed / self.done) * (self.total - self.done)
            eta = f"  ETA {_fmt_secs(remaining)}"
        avg = ""
        if self._sqnr_n:
            avg = f"  avg SQNR {self._sqnr_sum / self._sqnr_n:.1f}dB"
        return (f"  {self.label} {self.done}/{self.total} ({pct:.0f}%)  "
                f"{elapsed:.1f}s elapsed{eta}{avg}")


def _fmt_secs(sec: float) -> str:
    """h/m/s duration, matching glq/bench/progress.py:_fmt. Duplicated rather than imported
    because glq.bench pulls the benchmarking stack, which the quantize path does not need."""
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else (f"{m}m{s:02d}s" if m else f"{s}s")


def _prewarm_expert_graphs(linears, expert_names, codebook, device, stages_of=None):
    """Capture one trellis CUDA graph per distinct expert shape, single-threaded.

    Must run before the ThreadPoolExecutor is constructed, not merely before the first
    submit: capture is process-global, and any worker kernel in flight invalidates it.

    ``stages_of(name)`` (a mixed-bpw map) gives an expert's own stage codebooks; each stage
    is then prewarmed alone, once per tile count it is used at.
    """
    from glq import trellis as _tr
    prewarm = getattr(_tr, "prewarm_codebook", None)
    if prewarm is None or str(device).startswith("cpu"):
        return
    # The captured shape is NOT the weight's transpose. LDLQ feeds the codebook TILES:
    # trellis_ldlq does `tiles = WXWX.reshape(m // TD, TD * TD)` with TD=16, so every
    # capture is (T=256, B=rows//16) — traced live as ('pair', 256, 80) for a 1280-row
    # expert and ('pair', 256, 160) for a 2560-row one. Enumerating weight shapes instead
    # prewarmed keys nothing ever replays while the real ones still captured inside the
    # pool, which is the bug this exists to remove.
    from glq.trellis import TD
    seen = set()
    for name in expert_names:
        mod = linears.get(name)
        if mod is None:
            continue
        rows = int(mod.weight.data.shape[0])
        b_tiles = rows // TD
        if b_tiles <= 0:
            continue
        if stages_of is not None:
            for stage in stages_of(name):
                inner = getattr(stage, "cb", stage)     # this stage alone, not its siblings
                if (id(inner), b_tiles) not in seen:
                    seen.add((id(inner), b_tiles))
                    prewarm(inner, TD * TD, b_tiles, device=device)
            continue
        if b_tiles in seen:
            continue
        seen.add(b_tiles)
        prewarm(codebook, TD * TD, b_tiles, device=device)


def _cuda_index(device):
    """The card a CUDA device string names; an unindexed ``"cuda"`` is the current one."""
    d = torch.device(device)
    return d.index if d.index is not None else torch.cuda.current_device()


def _same_card(a, b):
    if str(a) == str(b):
        return True
    return (str(a).startswith("cuda") and str(b).startswith("cuda")
            and _cuda_index(a) == _cuda_index(b))


def _resolve_expert_devices(spec, main_device, codebook_type):
    """The devices routed experts are quantized on: ``--expert-devices``, resolved.

    Without the flag, the main device alone, as before it existed. There is deliberately no
    environment variable: two quantizes pinned to one card each with CUDA_VISIBLE_DEVICES are
    an equally good use of a two-card box, and a variable both jobs inherit would put each on
    the other's card. ``auto`` is every *visible* card of the main device's model, so it
    cannot reach a card the process was not given.

    A split must leave the checkpoint byte-identical to a one-card run, so every card has to
    be the main device's model (cuBLAS kernels and the L2-sized Viterbi chunks follow the
    model), and only the trellis expert path takes part.
    """
    if spec is None:
        return [main_device]
    if not str(main_device).startswith("cuda"):
        raise ValueError("--expert-devices needs --device cuda; the experts are already "
                         f"quantized on {main_device}")
    n = torch.cuda.device_count()
    main = _cuda_index(main_device)

    def model(i):
        return torch.cuda.get_device_name(i), tuple(torch.cuda.get_device_capability(i))

    if spec.strip() == "auto":
        idx = [i for i in range(n) if model(i) == model(main)]
    else:
        idx = []
        for tok in (t.strip() for t in spec.split(",")):
            d = torch.device(tok)
            if d.type != "cuda" or d.index is None:
                raise ValueError(f"--expert-devices takes CUDA devices such as "
                                 f"cuda:0,cuda:1, got {tok!r}")
            if d.index >= n:
                raise ValueError(f"{tok} is not visible: this process sees {n} CUDA "
                                 f"device(s) (check CUDA_VISIBLE_DEVICES)")
            if d.index in idx:
                raise ValueError(f"{tok} is listed twice in --expert-devices")
            idx.append(d.index)
        other = sorted({model(i) for i in idx} - {model(main)})
        if other:
            raise ValueError(
                f"--expert-devices must all be the same GPU model as {main_device} "
                f"({model(main)[0]}), got {', '.join(name for name, _ in other)}: the "
                "encoded bytes must not depend on which card took an expert")
    if idx != [main] and codebook_type != "trellis":
        raise ValueError(f"--expert-devices splits experts only with --codebook trellis, "
                         f"not {codebook_type}")

    devices = [f"cuda:{i}" for i in idx]
    mem = {d: torch.cuda.mem_get_info(i) for d, i in zip(devices, idx)}
    print("  expert devices: " + ", ".join(
        f"{d} ({free / 2**30:.1f} GiB free)" for d, (free, _) in mem.items()))
    for d, (free, total) in mem.items():
        used = total - free
        if used > 2 * 2**30:
            print(f"  WARNING: {d} has {used / 2**30:.1f} GiB in use; another job may be "
                  "running there")
    return devices


def _quantize_experts_parallel(names, quantize_one, collect, devices, workers_per_device):
    """Quantize ``names`` with ``workers_per_device`` threads on each device.

    ``quantize_one(name, dev)`` runs in a worker with ``dev`` current, and its result goes to
    ``collect(*result)`` on the calling thread, in arrival order. The queue is shared, so a
    faster card takes more experts. A result is dropped as soon as it is collected, so each
    expert's W_hat is freed after its writeback rather than at the end of the layer. The
    first error, from a worker or from ``collect``, stops the other workers and is raised
    once they have finished. Returns how many experts each device quantized.
    """
    import queue
    import threading
    from .trellis import cuda_device_scope

    work = queue.SimpleQueue()
    for name in names:
        work.put(name)
    done = queue.SimpleQueue()
    stop = threading.Event()

    def _worker(dev):
        try:
            with cuda_device_scope(dev):
                while not stop.is_set():
                    try:
                        name = work.get_nowait()
                    except queue.Empty:
                        return
                    result = quantize_one(name, dev)
                    done.put((dev, result, None))
                    result = None
        except BaseException as e:      # noqa: BLE001 - re-raised on the calling thread
            stop.set()
            done.put((dev, None, e))

    per_device = max(1, min(workers_per_device, len(names)))
    # Interleaved, so no card's threads all start before another card's first one.
    threads = [threading.Thread(target=_worker, args=(dev,), name=f"glq-expert-{dev}-{i}",
                                daemon=True)
               for i in range(per_device) for dev in devices]
    counts = dict.fromkeys(devices, 0)
    for t in threads:
        t.start()
    try:
        for _ in range(len(names)):
            dev, result, err = done.get()
            if err is not None:
                raise err
            counts[dev] += 1
            collect(*result)
            result = None
    finally:
        stop.set()
        for t in threads:
            t.join()
    return counts


def _free_trellis_graphs(codebooks):
    """Release the Viterbi CUDA-graph pools held by these codebooks and all their RVQ stages."""
    seen = set()
    for top in codebooks:
        # plus the stages a mixed-bpw map built for other rates (trellis_stage_codebooks)
        stages = list(getattr(top, 'rvq_stages', None) or [top]) + \
            list(getattr(top, '_stage_cache', {}).values())
        for stage in stages:
            for obj in (stage, getattr(stage, 'cb', None)):
                free = getattr(obj, 'free_viterbi_graphs', None)
                if free is not None and id(obj) not in seen:
                    seen.add(id(obj))
                    free()


def _stacked_experts_enabled(arch, profile=None):
    """True when this architecture stores routed MoE experts as stacked 3-D Parameters.

    Those tensors are invisible to the ``nn.Linear`` walk, so an architecture that has them
    and does not opt in here is silently under-quantized: the run finishes, reports success,
    and leaves the experts bf16. On Qwen4Exp that is 67% of a 335 GiB model — a "4 bpw"
    checkpoint still weighing ~290 GiB, with nothing raising.

    Gemma-4 was detected by substring and keeps working that way; new architectures opt in
    with ``'stacked_experts': True`` in their profile, the same declarative route
    ``_is_multimodal_text`` uses, so this stays a capability rather than a list of names.
    """
    if profile and profile.get('stacked_experts'):
        return True
    return "Gemma4" in arch and "ForConditionalGeneration" in arch


#: Gemma-4's PLE settings, previously four literals inline in the streaming save path.
#: Kept here verbatim so the descriptor refactor cannot drift published checkpoints:
#: shell codebook, fixed 4 bpw (2 stages, ~half the disk of 2 bpw for noticeably better
#: SQNR), full Hadamard.
_GEMMA4_PLE = {
    'prefix': 'model.language_model.embed_tokens_per_layer',
    'codebook': 'shell',
    'bpw': 4,
    'block_diagonal': False,
}


def _ple_embed_spec(arch, profile=None, cfg=None):
    """How to quantize this architecture's per-layer-embedding table, or None.

    A PLE table is an ``nn.Embedding``, so the ``nn.Linear`` walk never sees it and it is
    left bf16 unless something asks for it explicitly. That is not a rounding error:
    Qwen3.8-Flash-Next's n-gram table is 95.4 GiB — 60% of its own 4 bpw checkpoint, the
    difference between needing one 96 GiB card and two.

    Returns ``{prefix, codebook, bpw, block_diagonal, shards}``. ``shards`` is set when the
    checkpoint stores the table as N ``shard_K`` tensors rather than one (Qwen4Exp splits
    [320001536, 160] across 128 of them).

    ``codebook`` is not cosmetic. Shell decodes a row through a full Hadamard, which pads to
    the next power of two — free for gemma-4, whose PLE width already is one, but a 1.6x tax
    on a 160-wide row. That padding is also exactly why 0.7.2 had to route trellis runs' PLE
    to shell: the trellis layout forbids the padded RHT. Block-diagonal RHT leaves 160 alone,
    which is what lets Qwen4Exp use trellis here.
    """
    spec = (profile or {}).get('ple_embed')
    declared = spec is not None
    if spec is None and "Gemma4" in arch and "ForConditionalGeneration" in arch:
        spec = _GEMMA4_PLE
    if spec is None:
        return None
    # The hidden_size_per_layer_input check applies ONLY to the gemma-4 fallback, where it
    # excludes gemma4_unified: that model shares gemma-4's module layout but is dense, and
    # quantizing a table it does not have would fail deep inside the save path.
    #
    # It must NOT gate an explicitly declared descriptor. The attribute is gemma-4's; other
    # architectures have a PLE by a different mechanism and never set it — Qwen4Exp's is an
    # n-gram embedding, and its config has no such field. Requiring it there returned None,
    # so the PLE step was skipped without a word: an 11-hour run reported success and wrote a
    # 169 GiB checkpoint with the table still bf16, instead of 72 GiB.
    if not declared:
        text_cfg = getattr(cfg, 'text_config', None) if cfg is not None else None
        if not getattr(text_cfg, 'hidden_size_per_layer_input', 0):
            return None
    spec = dict(spec)

    # Opt-in override. Two uses: exercising the trellis serving path on a small model in
    # minutes instead of after a multi-hour run, and the footprint itself — gemma-4's PLE is
    # 8960 wide, which shell's full Hadamard pads to 16384 (1.83x), while block-diagonal
    # splits 8960 exactly as [8192, 512, 256]. Deliberately NOT the default: changing it
    # would alter every published gemma-4 checkpoint.
    override = os.environ.get('GLQ_PLE_CODEBOOK')
    if override:
        if override not in ('shell', 'trellis'):
            raise ValueError(
                f"GLQ_PLE_CODEBOOK={override!r}: expected 'shell' or 'trellis'. Ignoring a "
                f"typo here would quietly produce the other codebook, and the difference "
                f"only shows up as footprint.")
        spec['codebook'] = override
        if override == 'trellis':
            # Not independent knobs: the trellis layout cannot use a padded full-Hadamard
            # RHT, and the quantize path asserts on precisely that. Flipping one without the
            # other would fail deep into a run rather than here.
            spec['block_diagonal'] = True

    # The table's rate, independently of --bpw. On Qwen4Exp the PLE is 60% of the checkpoint,
    # so this is the dominant footprint lever: 3 bpw measured 17.5 dB on real rows against
    # ~23.3 dB at 4, for 6 GiB more. An override rather than a new default because no quality
    # evidence separates the rungs yet — only SQNR — and changing a descriptor's declared bpw
    # would silently alter what existing commands produce.
    bpw_override = os.environ.get('GLQ_PLE_BPW')
    if bpw_override:
        try:
            v = int(bpw_override)
        except ValueError:
            raise ValueError(
                f"GLQ_PLE_BPW={bpw_override!r}: expected an integer 2-8") from None
        if not 2 <= v <= 8:
            raise ValueError(f"GLQ_PLE_BPW={v}: expected 2-8")
        spec['bpw'] = v
    return spec


#: A source file whose presence says the model reads ``lm_head`` row by row. vLLM picks
#: ``ClefFlashForJointSchema`` for a Qwen3.5 checkpoint because this file is in the repo, and
#: that class gathers lm_head rows for its joint schema head instead of multiplying by it.
JOINT_HEAD_CONFIG = "joint_head_config.json"


def _check_table_flags(embed_bpw, lm_head_bpw, streaming):
    """Refuse an impossible ``--embed-bpw`` / ``--lm-head-bpw`` before any work is done."""
    for name, v in (("--embed-bpw", embed_bpw), ("--lm-head-bpw", lm_head_bpw)):
        if v is not None and not 2 <= int(v) <= 8:
            raise ValueError(f"{name} {v}: expected an integer 2-8 (the trellis rates)")
    if (embed_bpw is not None or lm_head_bpw is not None) and not streaming:
        raise ValueError(
            "--embed-bpw / --lm-head-bpw need --streaming: the tables are read from the "
            "shards row by row after the layer loop, the way the PLE table is")


def lookup_table_specs(weight_map, model_dir, *, embed_key, embed_bpw=None,
                       lm_head_bpw=None, ple_spec=None, streaming=True):
    """GLQ lookup tables for the token embedding and ``lm_head``, opt-in by flag. ``-> [spec]``

    Each spec has the shape `_ple_embed_spec` returns, so the PLE save path encodes it:
    per-row trellis, right-only block-diagonal RHT, per-row scale, decoded by
    ``GLQEmbeddingMethod`` on a gather. A row lookup is all such a table can serve.

    That is why both flags are refused unless the source has `JOINT_HEAD_CONFIG`.
    Cloudflare/clef-flash only ever gathers ``lm_head`` rows (vLLM's
    ``ClefFlashForJointSchema._embed_lexical``), but the same architecture,
    ``Qwen3_5ForConditionalGeneration``, is a generative model elsewhere (Arete-27B), where
    lm_head is a per-token matmul and ``GLQEmbeddingMethod.apply`` raises. The embedding
    alone would be a valid lookup on any untied model, but no other model has been served
    with it, so it shares the gate until one has.

    Also refused: a tied ``lm_head`` (no ``lm_head.weight`` to code), and a model that also
    has a PLE table, because config.json carries one table-codebook marker
    (``ple_codebook``) and every table in the checkpoint is read with it.

    Not part of the resume run key, like ``GLQ_PLE_BPW``: the tables are encoded after the
    layer loop from the source shards, never enter the resume store, and do not change a
    single decoder-layer byte.
    """
    _check_table_flags(embed_bpw, lm_head_bpw, streaming)
    if embed_bpw is None and lm_head_bpw is None:
        return []
    if not (model_dir and os.path.exists(os.path.join(model_dir, JOINT_HEAD_CONFIG))):
        raise ValueError(
            f"--embed-bpw / --lm-head-bpw: {model_dir} has no {JOINT_HEAD_CONFIG}. The "
            "tables are coded for row lookup only, which is how a joint-schema model "
            "(Cloudflare/clef-flash) reads lm_head; a generative model multiplies by "
            "lm_head for every token, and a lookup table cannot serve that.")
    if ple_spec is not None:
        raise ValueError(
            f"--embed-bpw / --lm-head-bpw on a model with a PLE table "
            f"({ple_spec['prefix']}): config.json has one table-codebook marker "
            "(ple_codebook), so the tables cannot be coded independently of the PLE.")
    specs = []
    if embed_bpw is not None:
        if not embed_key or embed_key not in weight_map:
            raise ValueError(f"--embed-bpw: no embedding tensor {embed_key!r} in the shards")
        specs.append({'prefix': embed_key[:-len(".weight")], 'codebook': 'trellis',
                      'bpw': int(embed_bpw), 'block_diagonal': True})
    if lm_head_bpw is not None:
        if "lm_head.weight" not in weight_map:
            raise ValueError(
                "--lm-head-bpw: the shards have no lm_head.weight, so lm_head is tied to the "
                "embedding (or absent) and there is no separate table to code")
        specs.append({'prefix': 'lm_head', 'codebook': 'trellis',
                      'bpw': int(lm_head_bpw), 'block_diagonal': True})
    return specs


def _collect_stacked_experts(layer):
    """[(module_name, module)] for every fused-expert container in the block.

    Detected by structure — a 3-D ``gate_up_proj`` Parameter — not by name, so it covers
    Gemma4TextExperts and Qwen4Exp's container without knowing either.

    Gated containers only. A container whose experts have no gate projection carries a 3-D
    ``up_proj`` instead and is invisible here, which is what `_require_supported_expert_layout`
    exists to refuse rather than silently skip.
    """
    out = []
    for mn, mod in layer.named_modules():
        gup = getattr(mod, 'gate_up_proj', None)
        if isinstance(gup, nn.Parameter) and gup.dim() == 3:
            out.append((mn, mod))
    return out


def _collect_nongated_stacked_experts(layer):
    """[(module_name, module, param_name, shape)] for 3-D expert containers with NO gate.

    The mirror of `_collect_stacked_experts`, and structural for the same reason. NemotronH's
    `NemotronHExperts` holds two bare 3-D Parameters — ``up_proj`` [E, I, H] and ``down_proj``
    [E, H, I] — and runs ``up -> relu**2 -> down`` with no gate projection at all. A container
    is non-gated when it has the 3-D ``up_proj`` and lacks the 3-D ``gate_up_proj`` the rest of
    the stacked-expert path is written against.

    Both projections are required, so an unrelated module that happens to own a 3-D parameter
    named ``up_proj`` is not reported. This feeds a refusal, and a refusal's false positives
    block architectures that would otherwise quantize correctly.
    """
    out = []
    for mn, mod in layer.named_modules():
        up = getattr(mod, 'up_proj', None)
        dwn = getattr(mod, 'down_proj', None)
        gup = getattr(mod, 'gate_up_proj', None)
        if not (isinstance(up, nn.Parameter) and up.dim() == 3):
            continue
        if not (isinstance(dwn, nn.Parameter) and dwn.dim() == 3):
            continue
        if isinstance(gup, nn.Parameter) and gup.dim() == 3:
            continue                       # gated: the supported layout
        out.append((mn, mod, 'up_proj', tuple(up.shape)))
    return out


def _gated_expert_intermediate(emod, gate_up_out):
    """The down projection's input for a gated container: activation(gate) * up.

    ``act_fn(gate) * up`` where the container has an ``act_fn`` — gemma-4, Qwen4Exp and
    Kolibri-1 do, and their checkpoints must not move. GLM-5.3-Flash's container has none:
    it clamps first (gate <= swiglu_limit, |up| <= swiglu_limit) inside its own
    ``_apply_gate``, so that is used instead. Calling the module's own method rather than
    restating the clamp means the Hessian sees exactly what the model feeds the down
    projection.
    """
    act = getattr(emod, 'act_fn', None)
    if act is not None:
        g, u = gate_up_out.chunk(2, dim=-1)
        return act(g) * u
    apply_gate = getattr(emod, '_apply_gate', None)
    if apply_gate is None:
        raise AttributeError(
            f"{type(emod).__name__} has neither act_fn nor _apply_gate, so the input of its "
            f"down projection cannot be reconstructed for its Hessian")
    return apply_gate(gate_up_out)


def _make_gated_expert_hook(mn, emod, token_counts, hessians):
    """A forward hook capturing per-expert input Grams for a GATED 3-D expert container.

    gate+up share the routed input, so one Gram serves the fused ``gate_up_proj``; the down
    projection's Gram comes from `_gated_expert_intermediate`. ``token_counts`` and
    ``hessians`` are mutated in place, keyed ``(module_name, expert)`` and
    ``{module_name}.{expert}.{projection}`` like the non-gated hook below.
    """
    n_exp = emod.gate_up_proj.shape[0]

    def _hook(module, args, kwargs, output):
        hs = kwargs.get('hidden_states', args[0] if args else None)
        ti = kwargs.get('top_k_index',
                        args[1] if len(args) > 1 else None)
        if hs is None or ti is None:
            return
        hs = hs.reshape(-1, hs.shape[-1])
        ti = ti.reshape(-1, ti.shape[-1])
        for e in range(n_exp):
            sel = (ti == e).any(dim=-1)
            n_sel = int(sel.sum())
            # Counted even when zero: a never-routed expert is the single most
            # useful thing to know about a calibration run, and the identity
            # fallback that handles it is otherwise reported only in passing.
            token_counts[(mn, e)] = token_counts.get((mn, e), 0) + n_sel
            if not n_sel:
                continue
            xs = hs[sel]
            xf = xs.float()
            gk = f"{mn}.{e}.gate_up_proj"
            hessians[gk] = hessians.get(gk, 0) + xf.t() @ xf
            with torch.no_grad():
                go = nn.functional.linear(
                    xs.to(emod.gate_up_proj.dtype),
                    emod.gate_up_proj[e])
                di = _gated_expert_intermediate(emod, go).float()
            dk = f"{mn}.{e}.down_proj"
            hessians[dk] = hessians.get(dk, 0) + di.t() @ di
    return _hook


def _make_nongated_expert_hook(mn, emod, token_counts, hessians):
    """A forward hook capturing per-expert input Grams for a NON-GATED expert container.

    The gated sibling lives inside `quantize()` as a closure; this one is module-level so it
    can be unit-tested against a real `NemotronHExperts` rather than only through a full
    quantize run.

    One difference from the gated hook, and it is the whole point: the down-projection's
    Hessian is built from that expert's **own** up output through the activation,
    ``act(up(x))``, where a gated container uses ``act(gate) * up``. Getting this wrong
    produces a plausible-looking Hessian for a distribution the model never sees, which no
    SQNR or coverage check can detect.

    ``token_counts`` and ``hessians`` are mutated in place, keyed exactly as the gated path
    keys them — ``(module_name, expert)`` and ``{module_name}.{expert}.{projection}`` — so
    everything downstream (the routing report, the identity-Hessian fallback, artifact
    naming) needs no special case.
    """
    n_exp = emod.up_proj.shape[0]

    def _hook(module, args, kwargs, output):
        hs = kwargs.get('hidden_states', args[0] if args else None)
        ti = kwargs.get('top_k_index', args[1] if len(args) > 1 else None)
        if hs is None or ti is None:
            return
        hs = hs.reshape(-1, hs.shape[-1])
        ti = ti.reshape(-1, ti.shape[-1])
        for e in range(n_exp):
            sel = (ti == e).any(dim=-1)
            n_sel = int(sel.sum())
            # Counted even when zero: a never-routed expert falls back to an identity
            # Hessian — plain nearest-neighbour, no error feedback — and that is the single
            # most useful thing to know about a calibration run.
            token_counts[(mn, e)] = token_counts.get((mn, e), 0) + n_sel
            if not n_sel:
                continue
            xs = hs[sel]
            xf = xs.float()
            uk = f"{mn}.{e}.up_proj"
            hessians[uk] = hessians.get(uk, 0) + xf.t() @ xf
            with torch.no_grad():
                di = emod.act_fn(nn.functional.linear(
                    xs.to(emod.up_proj.dtype), emod.up_proj[e])).float()
            dk = f"{mn}.{e}.down_proj"
            hessians[dk] = hessians.get(dk, 0) + di.t() @ di
    return _hook


def _expand_nongated_experts(nongated, linears, moe_writeback, dropped_stacked_keys,
                             sd_prefix, layer_idx):
    """Expand non-gated 3-D expert stacks into per-expert virtual `nn.Linear`s.

    The module-level sibling of the gated expansion in `quantize()`, and deliberately
    simpler: with no fused `[gate; up]` matrix there is nothing to row-split, so these take
    the ordinary single-matrix path and need **no** `moe_gate_up` entry.

    The names matter beyond this function. ``{mn}.{e}.up_proj`` plus ``.weight`` *is* the
    source checkpoint key, which is what lets the save side drop the original through its
    generic `param_prefix in quantized_prefixes` rule with no special case — and it is the
    layout vLLM's NemotronH expert mapping reads back (`ckpt_names=("up_proj","down_proj","")`).

    The weight is **copied**, not aliased: the quant loop reads `linears[name].weight.data`
    while writeback assigns into `param.data[e]`, so a view would let quantizing expert e
    change the very weights its own Hessian was built from.
    """
    for mn, emod in nongated:
        up, dwn = emod.up_proj, emod.down_proj
        for e in range(up.shape[0]):
            un, dn = f"{mn}.{e}.up_proj", f"{mn}.{e}.down_proj"
            vup = nn.Linear(up.shape[2], up.shape[1], bias=False,
                            device=up.device, dtype=up.dtype)
            vup.weight.data = up.data[e].clone()
            vdn = nn.Linear(dwn.shape[2], dwn.shape[1], bias=False,
                            device=dwn.device, dtype=dwn.dtype)
            vdn.weight.data = dwn.data[e].clone()
            linears[un] = vup
            linears[dn] = vdn
            moe_writeback[un] = (up, e)
            moe_writeback[dn] = (dwn, e)
        dropped_stacked_keys.add(f"{sd_prefix}.{layer_idx}.{mn}.up_proj")
        dropped_stacked_keys.add(f"{sd_prefix}.{layer_idx}.{mn}.down_proj")


def _require_supported_expert_layout(layers, arch, profile=None):
    """Refuse an architecture whose routed experts would be silently skipped.

    Stacked routed experts — gated or not — are bare 3-D ``nn.Parameter``s with no
    ``nn.Linear`` children, so the ordinary weight walk cannot see them and only the
    stacked path can. That path is **opt-in**, through ``'stacked_experts': True`` in the
    profile. An architecture that has such a container and does *not* declare the flag gets
    its experts quantized by nobody, and the run still reports success: `layer_metrics.json`
    lists the sublayers that were done, and the checkpoint loads.

    The cost is the whole model. On NVIDIA-Nemotron-3.5-Super-VL-120B-A12B the routed experts
    are 40,960 tensors and **210.0 of 231.8 GiB, 90.6%** — a "3 bpw" output heavier than the
    bf16 input it came from. Qwen4Exp paid a smaller version of this bill at 67%.

    Non-gated containers used to be refused outright, because every stacked-expert site was
    written against a gated ``gate_up_proj``; they are supported now
    (`_make_nongated_expert_hook`, `_expand_nongated_experts`), so the check narrows to the
    thing still worth refusing: a container nothing will walk.

    Called during meta discovery — before the weights are downloaded — because the
    alternative is finding out after a 232 GiB pull. Scans every layer, not just the first:
    a hybrid tower interleaves block types, and Nemotron's layer 0 is a Mamba block with no
    experts in it at all.
    """
    if _stacked_experts_enabled(arch, profile):
        return                      # the stacked path will walk them
    for layer_idx, layer in enumerate(layers):
        found = (_collect_nongated_stacked_experts(layer)
                 or [(mn, m, 'gate_up_proj', tuple(m.gate_up_proj.shape))
                     for mn, m in _collect_stacked_experts(layer)])
        if not found:
            continue
        mn, _mod, pname, shape = found[0]
        raise ValueError(
            f"{arch}: routed experts at layers.{layer_idx}.{mn} are STACKED "
            f"({pname} is a 3-D {list(shape)} Parameter, so it has no nn.Linear children), "
            f"but this architecture's profile does not set 'stacked_experts': True. The "
            f"weight walk cannot see them and the stacked path is not enabled, so every "
            f"routed expert — the overwhelming majority of this model's weights — would be "
            f"skipped and the run would still report success. Add 'stacked_experts': True "
            f"to the profile.")


def _restore_replayed_weights(layer, arts_map, prefix, codebook_type, codebook,
                              dequantize_fn=None, expert_leaf_names=None,
                              joint_expert_gate_up=False):
    """Put the dequantized weights back into a replayed layer. ``-> n_restored``.

    Not optional and not bookkeeping: layer N's Hessians come from activations that passed
    through the quantized layers 0..N-1, so a replayed layer must carry its *quantized*
    weights into the calibration forward. Restoring nothing calibrates every later layer
    against a distribution the finished checkpoint never produces, and nothing raises.

    Both weight layouts, because an ``isinstance(mod, nn.Linear)`` walk covers only one:

    * plain ``nn.Linear`` — attention and the dense MLP;
    * **stacked routed experts**, 3-D ``nn.Parameter``s with no nn.Linear children. On
      Flash-Next, gemma-4 26B-A4B and Qwen4Exp these are the overwhelming majority of a
      layer's weights, so missing them is not a rounding detail. It is also invisible from a
      dense model, which is why `tests/test_resume_replay_experts.py` builds a stacked layer.

    ``expert_leaf_names`` is the profile's (gate, up, down) spelling of a gated expert's
    artifacts (`_expert_leaf_names`); None is the default gate_proj/up_proj/down_proj.

    A gate/up pair the quantizer quantized as one matrix is decoded as one matrix
    (`_join_gate_up_arts`): always for stacked experts, and for per-expert ``nn.Linear``
    experts when the profile set ``fuse_expert_gate_up`` (``joint_expert_gate_up``).
    """
    if dequantize_fn is None:
        from .resume import dequantize_artifacts as dequantize_fn   # noqa: PLC0415
    g_leaf, u_leaf, d_leaf = tuple(expert_leaf_names or _DEFAULT_EXPERT_LEAVES)

    n_restored = 0
    linears = {name: mod for name, mod in layer.named_modules()
               if isinstance(mod, nn.Linear)}
    joint_done = set()
    if joint_expert_gate_up:
        # The same pairing the quantizer fused (`gate_up_fusion`): routed experts only.
        for name, gmod in linears.items():
            if (not name.endswith('.gate_proj') or '.experts.' not in name
                    or 'shared' in name):
                continue
            up_name = name[:-len('.gate_proj')] + '.up_proj'
            umod = linears.get(up_name)
            g = arts_map.get(f"{prefix}.{name}")
            u = arts_map.get(f"{prefix}.{up_name}")
            if umod is None or g is None or u is None:
                continue
            W_hat = dequantize_fn(_join_gate_up_arts(g, u), gmod.in_features,
                                  gmod.out_features + umod.out_features, codebook_type,
                                  codebook=codebook)
            for mod, rows in ((gmod, W_hat[:gmod.out_features]),
                              (umod, W_hat[gmod.out_features:])):
                mod.weight.data = rows.to(mod.weight.dtype).to(mod.weight.device)
            joint_done |= {name, up_name}
            n_restored += 2

    for name, mod in linears.items():
        if name in joint_done:
            continue
        arts = arts_map.get(f"{prefix}.{name}")
        if arts is None:
            continue                    # e.g. a whitelisted bf16-only linear
        W_hat = dequantize_fn(arts, mod.in_features, mod.out_features, codebook_type,
                              codebook=codebook)
        mod.weight.data = W_hat.to(mod.weight.dtype).to(mod.weight.device)
        n_restored += 1

    for mn, emod in _collect_stacked_experts(layer):
        gup, dwn = emod.gate_up_proj, emod.down_proj
        n_exp, two_inter, hdim = gup.shape
        inter = two_inter // 2
        for e in range(n_exp):
            # gate+up were quantized jointly and stored split: join the artifacts back
            # (gate rows first, the layout the forward and the save-side split share) and
            # decode the [2I, H] matrix that was actually quantized.
            g = arts_map.get(f"{prefix}.{mn}.{e}.{g_leaf}")
            u = arts_map.get(f"{prefix}.{mn}.{e}.{u_leaf}")
            if g is not None and u is not None:
                W_hat = dequantize_fn(_join_gate_up_arts(g, u), hdim, two_inter,
                                      codebook_type, codebook=codebook)
                with torch.no_grad():
                    gup.data[e] = W_hat.to(dtype=gup.dtype, device=gup.device)
                n_restored += 1
            d = arts_map.get(f"{prefix}.{mn}.{e}.{d_leaf}")
            if d is not None:
                dw = dequantize_fn(d, dwn.shape[2], dwn.shape[1], codebook_type,
                                   codebook=codebook)
                with torch.no_grad():
                    dwn.data[e] = dw.to(dtype=dwn.dtype, device=dwn.device)
                n_restored += 1

    # ...and non-gated stacked experts (NemotronH), which the loop above cannot see: it keys
    # on a 3-D `gate_up_proj`, so a replayed MoE layer would silently carry bf16 experts into
    # calibration and every later layer would be fitted against a distribution the finished
    # checkpoint never produces. At 52-88 layers on a spot box, resume will exercise this.
    for mn, emod, _pname, _shape in _collect_nongated_stacked_experts(layer):
        up, dwn = emod.up_proj, emod.down_proj
        for e in range(up.shape[0]):
            for param, leaf in ((up, 'up_proj'), (dwn, 'down_proj')):
                arts = arts_map.get(f"{prefix}.{mn}.{e}.{leaf}")
                if arts is None:
                    continue
                W_hat = dequantize_fn(arts, param.shape[2], param.shape[1], codebook_type,
                                      codebook=codebook)
                with torch.no_grad():
                    param.data[e] = W_hat.to(dtype=param.dtype, device=param.device)
                n_restored += 1
    return n_restored


def _collect_linears(layer, profile):
    """Every nn.Linear in the block, minus the profile's ``skip_linears`` suffixes.

    The walk itself is the historical rule — isinstance(nn.Linear), nothing name-based —
    so unknown archs keep flowing through untouched. ``skip_linears`` exists for layers
    that must never be quantized AND cannot be (Qwen3.5's 16-row GDN b/a projections fail
    the trellis out%32 serving gate); skipped layers simply have no artifacts, so the
    save path copies their plain weights and the serve-side whitelist loads them bf16.
    """
    linears = {}
    for name, mod in layer.named_modules():
        if isinstance(mod, nn.Linear):
            linears[name] = mod
    skip = tuple(profile.get('skip_linears') or ())
    if skip:
        for name in [n for n in linears if _skip_match(n, skip)]:
            del linears[name]
    # Per layer, so not expressible as a `skip_linears` suffix: an attention block that reads
    # another layer's K/V has a `q_proj` and no `k_proj` (Kolibri-1.1's readers).
    if profile.get('kv_reader_q_unquantized'):
        for name in [n for n in linears if n.endswith('.q_proj')]:
            attn = layer.get_submodule(name[:-len('.q_proj')])
            if not hasattr(attn, 'k_proj'):
                del linears[name]
    return linears


def _skip_match(name, skip):
    """True when ``name`` is excluded by one of the ``skip_linears`` entries.

    Two forms, because profiles already use both:

    ``'.o_proj'``      suffix — the sublayer itself.
    ``'.indexer.'``    namespace — everything beneath it.

    The namespace form needs its own rule: no module name ends in a dot, so a plain
    ``endswith`` matched it never. Qwen4Exp's profile has declared ``'.indexer.'`` skipped
    since the arch was added, and its 12 ``index_qk_proj`` matrices were quantized anyway
    — a documented exclusion that silently did nothing.
    """
    for s in skip:
        if s.endswith('.'):
            if s in name or name.startswith(s[1:] if s.startswith('.') else s):
                return True
        elif name.endswith(s):
            return True
    return False


def _drop_skipped_artifacts(mapping, profile):
    """Return ``mapping`` without entries the profile's ``skip_linears`` excludes.

    ``--resume`` replays a bank instead of re-quantizing, and does so with a bare
    ``all_artifacts.update(arts_map)`` — ``_collect_linears``, the only reader of
    ``skip_linears``, runs on the branch resume skips. So a bank produced *before* a
    matrix joined the skip list keeps supplying it, and the re-saved checkpoint stays
    quantized exactly where the profile now says it must not be.

    Qwen4Exp's hyper-connection mixers were banked by an 11-hour run and only afterwards
    found to be both unservable (vLLM builds them with ``quant_config=None``) and the
    worst-reconstructing group in the file. The profile is the authority; the bank is a
    cache.

    Returns a new dict — ``load_layer`` hands back three parallel maps (artifacts,
    metrics, losses) and they must be filtered by the same rule, so mutating in place
    would let layer_metrics.json describe matrices the checkpoint no longer quantizes.
    """
    skip = tuple(profile.get('skip_linears') or ())
    if not skip:
        return mapping
    return {k: v for k, v in mapping.items() if not _skip_match(k, skip)}


def _require_streaming_for_wrapper(arch, profile, streaming):
    """Multimodal wrappers must quantize with --streaming.

    The non-streaming save iterates ``named_parameters()`` on the instantiated class;
    for a wrapper that drops auxiliary weights at load (qwen3_5 ignores ``mtp.*``), the
    checkpoint would silently lose them. The streaming save copies every non-quantized
    source key byte-for-byte, which is exactly what vision towers and MTP heads need.
    """
    if streaming or not _is_multimodal_text(arch, profile):
        return
    raise ValueError(
        f"{arch} is a multimodal wrapper; quantize it with --streaming. The "
        f"non-streaming save would silently drop auxiliary weights (vision tower / "
        f"MTP head) that only the streaming byte-for-byte copy preserves.")


def _resolve_attr(obj, dotted_path):
    """Resolve 'a.b.c' to obj.a.b.c."""
    for part in dotted_path.split('.'):
        obj = getattr(obj, part)
    return obj


# ---- model structure helpers ----

def get_decoder_layers(text_model, profile=None):
    if profile and profile.get('layers_attr'):
        return _resolve_attr(text_model, profile['layers_attr'])
    if hasattr(text_model, 'layers'):
        return text_model.layers
    if hasattr(text_model, 'model') and hasattr(text_model.model, 'layers'):
        return text_model.model.layers
    if hasattr(text_model, 'backbone') and hasattr(text_model.backbone, 'layers'):
        return text_model.backbone.layers
    raise ValueError("Cannot find transformer layers")


def get_embed(text_model, profile=None):
    if profile and profile.get('embed_attr'):
        return _resolve_attr(text_model, profile['embed_attr'])
    if hasattr(text_model, 'embed_tokens'):
        return text_model.embed_tokens
    if hasattr(text_model, 'model') and hasattr(text_model.model, 'embed_tokens'):
        return text_model.model.embed_tokens
    # NemotronH and similar use 'embeddings' instead of 'embed_tokens'
    if hasattr(text_model, 'embeddings'):
        return text_model.embeddings
    if hasattr(text_model, 'model') and hasattr(text_model.model, 'embeddings'):
        return text_model.model.embeddings
    raise ValueError("Cannot find embedding layer")


def get_rotary_emb(text_model, profile=None):
    """The model's rotary module, per the profile's ``rotary_attr``, else the standard layout.

    ``rotary_attr`` is a dotted path, or a tuple of them when transformers versions disagree
    on the name (LFM2-MoE's `pos_emb` became `rotary_emb` in 5.26): the first that resolves
    wins, and when none does the AttributeError names every path tried.
    """
    if profile and profile.get('rotary_attr'):
        paths = profile['rotary_attr']
        if isinstance(paths, str):
            return _resolve_attr(text_model, paths)
        for path in paths:
            try:
                return _resolve_attr(text_model, path)
            except AttributeError:
                continue
        raise AttributeError(
            f"{type(text_model).__name__} has none of the rotary paths {', '.join(paths)}")
    if profile and profile.get('rotary_attr') is None and profile.get('layers_attr'):
        # Profile explicitly says no rotary (e.g. NemotronH)
        return None
    if hasattr(text_model, 'rotary_emb'):
        return text_model.rotary_emb
    if hasattr(text_model, 'model') and hasattr(text_model.model, 'rotary_emb'):
        return text_model.model.rotary_emb
    return None


def _discover_rotary_cls(meta_model, profile):
    """Class of the rotary module this architecture uses, or None.

    Streaming never fully builds the model, so the calibration forward re-instantiates the
    rotary off-meta *by class* (a meta model's rotary has meta-tensor ``inv_freq``). This is
    how that class is found.

    Delegates to `get_rotary_emb` rather than re-deriving, so the two paths cannot disagree —
    including its deliberate "this architecture has no rotary" case (``rotary_attr`` None
    with ``layers_attr`` set, e.g. NemotronH), which must keep returning None.

    The capture used to be gated on ``profile['rotary_attr']``, which only the NAMED arch
    profiles set. A default-profile arch — Llama, SmolLM2, SmolLM3 — got no rotary, so the
    forward passed no ``position_embeddings`` and transformers 5.x attention raised. That
    made ``--streaming`` unusable on exactly the small dense models worth dry-running on.
    """
    try:
        rot = get_rotary_emb(meta_model, profile)
    except (AttributeError, KeyError):
        # A profile can name an attribute a newer transformers moved. The standard layout is
        # a better answer than ending a multi-hour quantize on a failed lookup.
        rot = get_rotary_emb(meta_model, None)
    return type(rot) if rot is not None else None


def _uses_mrope(cfg, profile=None) -> bool:
    """True when the rotary expects 3-D (multi-axis) position_ids.

    Two routes, because the config alone is not sufficient:

    * ``rope_parameters.mrope_section`` — the honest signal, and what Qwen4Exp declares.
      Preferred, since any arch adopting mRoPE gets the right treatment for free.
    * ``'mrope_position_ids': True`` on the profile — for models that need 3-D position_ids
      while declaring no mrope_section at all. Qwen3.5 is one: its rope_parameters are a
      plain ``{partial_rotary_factor, rope_theta, rope_type: 'default'}``, but
      ``Qwen3_5TextRotaryEmbedding.forward`` expands unconditionally
      (``inv_freq[None, None, :, None].expand(3, position_ids.shape[1], -1, 1)``) because,
      in its own words, "Qwen3_5Text has different position ids for the grids".

    Missing the second route is not cosmetic: on transformers >= 5.16 a Qwen3.5 streaming
    quantize dies with "too many indices for tensor of dimension 2" before the first layer.
    Since qwen4_exp needs >= 5.16, without this no single environment quantizes both.
    """
    if profile and profile.get('mrope_position_ids'):
        return True
    if cfg is None:
        return False
    inner = getattr(cfg, "text_config", cfg)
    rp = getattr(inner, "rope_parameters", None) or getattr(inner, "rope_scaling", None)
    if rp is None:
        return False
    section = rp.get("mrope_section") if isinstance(rp, dict) else getattr(
        rp, "mrope_section", None)
    return bool(section)


def _apply_hc_expansion(hidden_states, cfg):
    """Widen calibration activations to the model's parallel residual streams.

    Qwen4Exp carries ``hc_count`` hyper-connection streams: the text model does
    ``hidden_states.repeat(1, 1, config.hc_count)`` between the embedding and the decoder
    loop, and every block then consumes ``hc_count * hidden_size`` features. Feeding plain
    embeddings raises

        ValueError: Expected 10240 hyper-connection features, got 2560.

    Driven off the config, so architectures without ``hc_count`` are untouched — this is a
    property of the model, not of its name.

    GLM-5.3-Flash spells it ``hc_mult`` and keeps the streams on their own axis: its text
    model does ``inputs_embeds.unsqueeze(2).expand(-1, -1, hc_mult, -1).contiguous()``, so
    every block takes ``[B, S, hc_mult, D]``. Contiguous because the block views it as
    ``[B, S, hc_mult * D]``, which an expanded tensor cannot be.
    """
    inner = getattr(cfg, "text_config", cfg) if cfg is not None else None
    hc_mult = getattr(inner, "hc_mult", 1) or 1
    if hc_mult > 1:
        return hidden_states.unsqueeze(2).expand(-1, -1, hc_mult, -1).contiguous()
    hc = getattr(inner, "hc_count", 1) or 1
    if hc <= 1:
        return hidden_states
    return hidden_states.repeat(1, 1, hc)


def _is_sliding_layer(cfg, layer_idx):
    """True when `layer_idx` uses sliding-window attention, per the config's layer_types."""
    if layer_idx is None:
        return False
    inner = getattr(cfg, "text_config", cfg) if cfg is not None else None
    types = getattr(inner, "layer_types", None) or ()
    return (layer_idx < len(types)
            and types[layer_idx] == "sliding_attention"
            and getattr(inner, "sliding_window", None))


def _layer_type(cfg, layer_idx):
    """The config's ``layer_types`` entry for ``layer_idx``, or None when it has none."""
    if layer_idx is None or cfg is None:
        return None
    inner = getattr(cfg, "text_config", cfg)
    types = getattr(inner, "layer_types", None) or ()
    return types[layer_idx] if layer_idx < len(types) else None


def _compression_mask_builder():
    """transformers' ``create_compression_mask`` when this release builds the masks of
    ``indexed_attention`` layers with it, else None.

    transformers 5.26 switched Kolibri 1.1, GLM-5 and Qwen4Exp's indexed layers from a bool
    mask to cumulative token counts, and its ``LAYER_PATTERN_TO_MASK_FUNCTION_MAPPING`` says
    so (``"indexed_attention": create_compression_mask``). 5.25 maps that layer type to
    ``create_causal_mask`` and has no compression mask. Reading the mapping, rather than a
    version number, keeps glq on whichever format the installed transformers' models use.
    """
    try:
        from transformers import masking_utils
    except ImportError:
        return None
    build = getattr(masking_utils, "create_compression_mask", None)
    mapping = getattr(masking_utils, "LAYER_PATTERN_TO_MASK_FUNCTION_MAPPING", None) or {}
    return build if build is not None and mapping.get("indexed_attention") is build else None


def _compression_mask_for(h, cfg):
    """The mask an ``indexed_attention`` layer gets from its model's own forward on
    transformers >= 5.26, or None on a transformers that does not build one.

    Calibration batches are unpadded and run without a cache, so the model passes
    ``attention_mask=None`` and no cache, and gets back ``[B, S+1]`` long counts
    ``0, 1, ..., S`` per row. The indexer subtracts from these, which is why a bool mask
    raises ("Subtraction, the `-` operator, with a bool tensor is not supported").
    """
    build = _compression_mask_builder()
    if build is None:
        return None
    inner = getattr(cfg, "text_config", cfg) if cfg is not None else None
    params = inspect.signature(build).parameters
    cache_kw = ({"cache": None} if "cache" in params
                else {"past_key_values": None} if "past_key_values" in params else {})
    return build(config=inner, inputs_embeds=h, attention_mask=None, **cache_kw)


def _causal_mask_for(h, cfg, position_ids, layer_idx=None):
    """A 4-D causal mask shaped as the sparse-attention indexer expects.

    Uses transformers' ``create_causal_mask`` with ``allow_is_causal_skip=False``, which is
    exactly what the model's own forward does -- the skip is disabled there deliberately
    "due to the indexer", and a skipped (None) mask is what crashes it. Falls back to an
    explicit lower-triangular bool mask if that helper is unavailable, which is the same
    thing the sdpa branch consumes.

    **Sliding-window layers get a sliding mask.** On a hybrid architecture the mask is not
    a per-model constant: Kolibri-1 is 4 sliding layers to 1 full, and its attention module
    forwards `sliding_window=` to the attention interface, which `sdpa` ignores — it honours
    the mask instead. Calibrating those layers without one shows them the whole sequence
    where inference shows them `sliding_window` tokens, and since the MoE block sits
    downstream of attention, every routed-expert Hessian inherits the error. Measured on a
    tiny model with window 4 and T=16: max |calibration - model's own forward| was 3.3 on a
    sliding layer, and 0 once this mask is supplied.
    """
    inner = getattr(cfg, "text_config", cfg) if cfg is not None else None
    # The mask builder wants the 2-D text positions, not the 3-D mRoPE stack.
    pos = position_ids[0] if position_ids is not None and position_ids.dim() == 3 \
        else position_ids
    try:
        if _is_sliding_layer(cfg, layer_idx):
            from transformers.masking_utils import create_sliding_window_causal_mask
            build = create_sliding_window_causal_mask
        else:
            from transformers.masking_utils import create_causal_mask
            build = create_causal_mask
        # transformers main renamed `past_key_values` to `cache` (deprecated until 5.40) and
        # warns on the old name; releases up to 5.24 take only the old one. None either way.
        cache_kw = ("cache" if "cache" in inspect.signature(build).parameters
                    else "past_key_values")
        m = build(config=inner, inputs_embeds=h, attention_mask=None,
                  position_ids=pos, allow_is_causal_skip=False, **{cache_kw: None})
    except Exception:                                        # noqa: BLE001
        m = None
    if m is not None:
        return m
    # create_causal_mask returns None whenever it judges the mask skippable — measured
    # against the real Qwen4Exp config, it does so even with allow_is_causal_skip=False.
    # That is fine for attention kernels that infer causality themselves, and fatal for the
    # indexer, which indexes the mask directly. So build it explicitly: lower-triangular
    # bool is what the sdpa branch consumes, True = visible.
    seq = h.shape[1]
    return torch.tril(torch.ones(seq, seq, dtype=torch.bool,
                                 device=h.device))[None, None]


def _kv_sharing_dict():
    """transformers' `KVSharingDict` where it exists (it moves with `.to()`), else a dict."""
    try:
        from transformers.cache_utils import KVSharingDict
    except ImportError:
        return {}
    return KVSharingDict()


class _KvSourceAndPoolState:
    """The cross-layer calibration state of Kolibri-1.1, carried per calibration sample.

    Calibration runs one decoder layer at a time, so what the model passes between layers
    inside one forward has to be carried by GLQ, taken from the POST-quantization forward of
    the layer that produces it (the same forward that produces the next layer's inputs):

    * **shared K/V.** A layer whose `kv_source_layers` entry is another layer reads that
      layer's keys and values from `shared_kv_states[str(source)]` and has no `k_proj` or
      `v_proj` of its own; the source writes them there during its forward.
    * **the index pool.** Indexed-attention layers return `(hidden, index_pool)`; an index
      layer selects a new pool, every other layer passes on the one it was given, and the
      model drops the pool before each index layer (`Kolibri1_1Model.forward`).

    Kept on the CPU, as the gemma-4 shared K/V is: at 128 x 2048 tokens that is about 1 GiB
    of K/V for two sources and 512 MiB of pools. Resume replay runs the same post-quantization
    forward, so a resumed run rebuilds both.
    """

    def __init__(self, cfg):
        inner = getattr(cfg, "text_config", cfg)
        self.sources = list(inner.kv_source_layers)
        self.stores = {s for i, s in enumerate(self.sources) if s != i}
        self.index_layers = set(inner.index_layers)
        self.kv = {}      # source layer -> {sample: (K, V)}, CPU
        self.pools = {}   # sample -> index pool after the latest captured layer, CPU

    def kwargs_for(self, layer_idx, sample_idx, device):
        shared = _kv_sharing_dict()
        src = self.sources[layer_idx]
        if src != layer_idx:
            try:
                k, v = self.kv[src][sample_idx]
            except KeyError:
                raise RuntimeError(
                    f"layer {layer_idx} reads layer {src}'s K/V, which was not captured for "
                    f"sample {sample_idx}: layer {src}'s post-quantization forward has not "
                    f"run") from None
            shared[str(src)] = (k.to(device), v.to(device))
        pool = None if layer_idx in self.index_layers else self.pools.get(sample_idx)
        return {"shared_kv_states": shared,
                "index_pool": None if pool is None else pool.to(device)}

    def capture(self, layer_idx, sample_idx, kwargs, out):
        if layer_idx in self.stores:
            k, v = kwargs["shared_kv_states"][str(layer_idx)]
            self.kv.setdefault(layer_idx, {})[sample_idx] = (k.cpu(), v.cpu())
        pool = out[1] if isinstance(out, tuple) and len(out) > 1 else None
        if pool is None:
            self.pools.pop(sample_idx, None)
        elif pool is not kwargs.get("index_pool"):     # passed through unchanged: keep it
            self.pools[sample_idx] = pool.cpu()


_CROSS_LAYER_STATES = {"kv_source_and_index_pool": _KvSourceAndPoolState}


def _make_cross_layer_state(profile, cfg):
    """The profile's cross-layer calibration state, or None (every other architecture)."""
    name = (profile or {}).get("cross_layer_state")
    return _CROSS_LAYER_STATES[name](cfg) if name else None


def _calibration_layer_forward(layer, h, kwargs, xlayer, layer_idx, sample_idx):
    """One sample through one layer after its quantization, capturing what later layers
    read (`_KvSourceAndPoolState`). Returns the new hidden states."""
    out = layer(h, **kwargs)
    if xlayer is not None:
        xlayer.capture(layer_idx, sample_idx, kwargs, out)
    return out[0] if isinstance(out, tuple) else out


def _build_forward_kwargs(profile, h, rotary_emb, layer_idx=None, cfg=None,
                          per_layer_inputs=None, sample_idx=None,
                          shared_kv_cache=None, calib_ids=None, xlayer=None):
    """Build layer forward kwargs based on model profile.

    For Gemma 4, the rotary embedding is per-layer-type ("sliding_attention" vs
    "full_attention"), so we look up the layer's type from ``cfg.text_config.layer_types``
    and pass it to ``rotary_emb`` to get the right ``(cos, sin)`` tuple.

    For E2B/E4B (``hidden_size_per_layer_input > 0``) the caller passes a
    pre-computed ``per_layer_inputs`` tensor of shape
    ``[n_samples, T, num_layers, ple_dim]`` plus the current ``sample_idx`` so we
    can slice ``per_layer_inputs[sample_idx:sample_idx+1, :, layer_idx, :]``.
    For the 31B variant (``hidden_size_per_layer_input == 0``) ``per_layer_inputs``
    stays ``None`` and ``per_layer_input`` is passed as ``None``.

    For E2B/E4B (``num_kv_shared_layers > 0``) reader layers expect a populated
    ``shared_kv_states[kv_shared_layer_index]``. The caller maintains
    ``shared_kv_cache: dict[producer_idx, list[(K, V) per sample]]`` populated by
    earlier producer-layer forwards; we look up the entry for ``sample_idx`` and
    pass it in. For 31B (``num_kv_shared_layers == 0``) no readers exist so an
    empty dict is fine.
    """
    seq_len = h.shape[1]
    cache_position = torch.arange(seq_len, device=h.device)

    if profile.get('forward_kwargs') == 'nemotron_h':
        return dict(cache_params=None, cache_position=cache_position)

    if profile.get('forward_kwargs') == 'gemma4':
        position_ids = cache_position.unsqueeze(0)
        layer_type = cfg.text_config.layer_types[layer_idx]
        # Per-Layer Embedding: slice the precomputed per_layer_inputs tensor.
        if per_layer_inputs is not None and sample_idx is not None:
            ple = per_layer_inputs[sample_idx:sample_idx+1, :, layer_idx, :]
        else:
            ple = None  # 31B: hidden_size_per_layer_input == 0, layer ignores it
        # KV sharing: hand each reader layer the cached K/V from its producer.
        # The dict is also writable so producer-layer forwards populate it
        # (we extract those entries after the call to refresh the cache).
        shared_kv = {}
        if shared_kv_cache is not None and sample_idx is not None:
            for producer_idx, samples in shared_kv_cache.items():
                if sample_idx < len(samples):
                    # transformers >=5.10 keys shared_kv_states by layer_type
                    # ('full_attention'/'sliding_attention'), not producer index
                    # (the reader does ``shared_kv_states[self.layer_type]``).
                    # Producer's layer_type == its reader's, so this resolves.
                    shared_kv[cfg.text_config.layer_types[producer_idx]] = samples[sample_idx]
        return dict(
            position_ids=position_ids,
            position_embeddings=rotary_emb(h, position_ids=position_ids,
                                          layer_type=layer_type),
            shared_kv_states=shared_kv,
            per_layer_input=ple,
            # No cache keyword: the layer defaults it to None under either name, and
            # transformers 5.25 (`cache`) warns on the old `past_key_values` even as None.
        )

    position_ids = cache_position.unsqueeze(0)
    # mRoPE (Qwen4Exp and other multimodal Qwen variants) splits rope across three axes —
    # temporal/height/width, `mrope_section` — and its forward does
    # `position_ids[:, :, None, :]`, so a 2-D tensor raises "too many indices for tensor of
    # dimension 2". Text-only calibration has no image grid, so all three axes carry the
    # same positions. Driven off the rope config where the model declares mrope_section,
    # and off a profile flag where it does not (Qwen3.5 expands to 3 grids regardless).
    if _uses_mrope(cfg, profile):
        position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
    kwargs = dict(position_ids=position_ids, cache_position=cache_position,
                  use_cache=False)
    # On transformers >= 5.26 an `indexed_attention` layer (Kolibri 1.1, GLM-5, Qwen4Exp)
    # gets cumulative token counts from `create_compression_mask`, whatever the profile says,
    # because that is what the model's own forward hands it there. On <= 5.25 there is no such
    # mask and the profile's mask below applies, as before.
    cmask = (_compression_mask_for(h, cfg)
             if _layer_type(cfg, layer_idx) == "indexed_attention" else None)
    if cmask is not None:
        kwargs['attention_mask'] = cmask
    else:
        # Sparse-attention layers need a real 4-D causal mask on transformers <= 5.25 (and
        # sliding layers need theirs on every version). Built with the model's own
        # create_causal_mask rather than a hand-rolled tril so the semantics match exactly --
        # and CAUSAL, not all-visible: an all-visible mask does not raise, it silently lets
        # the indexer select future tokens, so every downstream Hessian would be fitted to
        # activations the model never produces at inference.
        if profile and profile.get('causal_mask'):
            kwargs['attention_mask'] = _causal_mask_for(h, cfg, position_ids, layer_idx)
        # A 2-D [B, S] boolean padding mask, as GLM-5.3-Flash's text model builds it for
        # every layer on transformers <= 5.25 (on 5.26 still for its linear-attention layers,
        # where the model passes None for an unpadded batch and all-visible is the same):
        # the indexer reads the mask unconditionally and applies causality itself.
        # Calibration batches are unpadded, so every position is visible.
        if profile and profile.get('bool_attention_mask'):
            kwargs['attention_mask'] = torch.ones(h.shape[0], h.shape[1], dtype=torch.bool,
                                                  device=h.device)
    # Token-lookup layers need the ids, not just the hidden states: Qwen4Exp's PLE layer
    # does `self.ple_embedding(ple_input_ids, ...)` -> `.long()`, an AttributeError on None.
    # The decoder layer's parameter is `ple_input_ids`; passing `input_ids` is silently
    # swallowed by **kwargs and the PLE still sees its default None. Only sent when the
    # caller supplies calib_ids, so architectures without such a layer get no extra kwarg.
    if calib_ids is not None and sample_idx is not None:
        kwargs['ple_input_ids'] = calib_ids[sample_idx:sample_idx + 1].to(h.device)
    if rotary_emb is not None:
        kwargs['position_embeddings'] = rotary_emb(h, position_ids=position_ids)
    # Kolibri-1.1: the shared K/V and index pool this layer reads (`_KvSourceAndPoolState`).
    if xlayer is not None:
        kwargs.update(xlayer.kwargs_for(layer_idx, sample_idx, h.device))
    return kwargs


# ---- per-layer quantization ----

def quantize_layer_e8_shell_rht(W, H, codebook, bpw=2, tune_iters=0,
                                apply_left=True, block_diagonal=True, trellis_stages=None):
    """
    Quantize a single linear layer with E8 Shell + RHT + LDLQ.

    A trellis codebook encodes at its own stages (``codebook.rvq_stages``) and ignores
    ``bpw``; a mixed-bpw map passes the sublayer's stages explicitly as ``trellis_stages``
    (`glq.trellis.trellis_stage_codebooks`).

    When ``apply_left=False`` the row-direction RHT is skipped (SU=1, no
    left FHT). Used by the embedding-quant path so each row stays
    independent and per-row dequant at lookup is trivial.

    ``block_diagonal`` controls whether non-pow2 dimensions are split into
    a sum of pow2 FHT blocks (saves storage but the per-row kernel must
    match) or padded to the next power of 2 (~simpler, small storage cost
    on most shapes).

    Returns:
        W_hat: dequantized weight matrix (for error propagation to next layer)
        artifacts: dict with Qidxs, SU, SV, Wscale (for saving)
        metrics: dict with sqnr, bpw
    """
    if getattr(codebook, 'is_trellis', False):
        # QTIP trellis: block-diagonal RHT + tile-trellis LDLQ (glq/trellis.py). Returns
        # the SAME (W_hat, artifacts, metrics) contract; artifacts carry trellis_packed +
        # SU/SV/Wscale/tlut, which the driver stores generically. H is the RAW captured
        # Hessian (quantize_layer_trellis_rht damps internally, like the validated scratch).
        import math as _math
        from .trellis import quantize_layer_trellis_rht as _qtr
        stages = list(trellis_stages) if trellis_stages is not None else \
            (getattr(codebook, "rvq_stages", None) or [codebook])
        W_hat, artifacts = _qtr(W, H, trellis_stages if trellis_stages is not None else codebook,
                                block_diagonal=block_diagonal)
        d = W.float().to(W_hat.device) - W_hat.float()
        mse = d.pow(2).mean().item()
        sig = W.float().pow(2).mean().item()
        sqnr = 10 * _math.log10(sig / mse) if mse > 0 else 99.0
        # Hessian-weighted proxy tr(ΔW·H·ΔWᵀ)/m — same metric the shell path reports, so
        # sensitivity/mixed-bpw allocation stays consistent across codebooks.
        proxy = ((d @ H.float().to(d.device)) * d).sum().item() / W.shape[0]
        # bpw is the SUM over RVQ stages (5-8 bpw = K4 primary + K(bpw-4) residual), not
        # the primary's K — reporting codebook.K would advertise every stacked rate as 4.
        _stage_bpw = sum(c.K for c in stages)
        return W_hat, artifacts, {"sqnr": sqnr, "bpw": _stage_bpw,
                                  "Wscale": float(artifacts["Wscale"]), "proxy_loss": proxy}
    dev = codebook.device
    m, n = W.shape
    W_f = W.float().to(dev)
    H_f = H.float().to(dev)

    # E8P's tensor-core decode packs weights as (m_pad//16, n_pad//64, 8, 4), so the RHT
    # must keep n_pad a multiple of 64 (cols) and m_pad a multiple of 16 (rows). RHT(e8p=True)
    # uses a block-diagonal decomposition floored to those multiples — minimal padding instead
    # of padding the whole dim to the next power of 2 (e.g. gemma-4-31B "3bpw" 27GB -> ~11GB).
    is_e8p = getattr(codebook, 'is_e8p', False)

    # Dampen Hessian diagonal for numerical stability
    damp = 0.01 * torch.mean(torch.diag(H_f))
    diag = torch.arange(H_f.shape[-1], device=dev)
    H_f[diag, diag] += damp

    rht = RHT(m, n, device=dev, block_diagonal=block_diagonal, apply_left=apply_left, e8p=is_e8p)
    W_tilde = rht.transform_weights(W_f)
    H_tilde = rht.transform_hessian(H_f)

    n_tilde = W_tilde.shape[1]
    W_pad, _, _ = pad_to_multiple(W_tilde, 8)
    H_pad = pad_hessian(H_tilde, 8)

    def _run_ldlq(W_p, H_p):
        from .ldlq import quantize_ldlq_codebook_nstage
        if is_e8p:
            # E8P always uses the generic N-stage LDLQ so every bpw returns the
            # same (all_indices, cum_inv_rs) contract. RVQ recipe (E8P=+2bpw,
            # E81B=+1bpw final stage of odd bpw) + fixed QuIP# residual scales
            # (3.45 E8P->E8P, 2.04 E8P->E81B). bpw 2-8; see _e8p_rvq_recipe.
            codebooks, resid_scales = _e8p_rvq_recipe(bpw, codebook, dev)
            return quantize_ldlq_codebook_nstage(
                W_p, H_p, codebooks=codebooks, resid_scales=resid_scales,
                tune_iters=tune_iters)
        # ``resid_scale`` between two stages must be tuned for the actual
        # (primary, secondary) pair. ``codebook.resid_scale`` was tuned for
        # self-self (= 4/6/8 bpw uniform recipes). For 3/5/7 bpw recipes
        # the last stage uses ``make_small(256)``, which has a different
        # opt_scale and residual-error profile, so derive its rs directly
        # against that pair. Both ``cb_small`` and ``rs_to_small`` are
        # constants for the whole run, but ~10 ms × ~200 layers is
        # trivial so we recompute here rather than thread state.
        rs_self = codebook.resid_scale
        if bpw == 2:
            return quantize_ldlq_codebook(W_p, H_p, codebook, tune_iters=tune_iters)
        elif bpw == 3:
            cb_small = codebook.make_small(256)
            rs_to_small = codebook.compute_paired_resid_scale(cb_small)
            return quantize_ldlq_codebook_2stage(
                W_p, H_p, codebook, cb_small,
                resid_scale=rs_to_small, tune_iters=tune_iters)
        elif bpw == 4:
            return quantize_ldlq_codebook_2stage(
                W_p, H_p, codebook, codebook,
                resid_scale=rs_self, tune_iters=tune_iters)
        elif bpw == 5:
            cb_small = codebook.make_small(256)
            rs_to_small = codebook.compute_paired_resid_scale(cb_small)
            return quantize_ldlq_codebook_nstage(
                W_p, H_p,
                codebooks=[codebook, codebook, cb_small],
                resid_scales=[rs_self, rs_to_small],
                tune_iters=tune_iters)
        elif bpw == 6:
            return quantize_ldlq_codebook_nstage(
                W_p, H_p,
                codebooks=[codebook, codebook, codebook],
                resid_scales=[rs_self, rs_self],
                tune_iters=tune_iters)
        elif bpw == 7:
            cb_small = codebook.make_small(256)
            rs_to_small = codebook.compute_paired_resid_scale(cb_small)
            return quantize_ldlq_codebook_nstage(
                W_p, H_p,
                codebooks=[codebook, codebook, codebook, cb_small],
                resid_scales=[rs_self, rs_self, rs_to_small],
                tune_iters=tune_iters)
        elif bpw == 8:
            return quantize_ldlq_codebook_nstage(
                W_p, H_p,
                codebooks=[codebook] * 4,
                resid_scales=[rs_self] * 3,
                tune_iters=tune_iters)
        else:
            raise ValueError(f"Unsupported bpw: {bpw}. Use 2, 3, 4, 5, 6, 7, or 8.")

    # 3-tier Cholesky error handling for sparse/degenerate Hessians
    # (e.g. MoE experts with few calibration tokens)
    try:
        result = _run_ldlq(W_pad, H_pad)
    except torch._C._LinAlgError:
        heavy_damp = 0.1 * torch.mean(torch.diag(H_pad)).clamp(min=1e-6)
        diag_idx = torch.arange(H_pad.shape[0], device=dev)
        H_pad[diag_idx, diag_idx] += heavy_damp
        try:
            result = _run_ldlq(W_pad, H_pad)
        except torch._C._LinAlgError:
            H_pad = torch.eye(H_pad.shape[0], device=dev, dtype=torch.float32)
            result = _run_ldlq(W_pad, H_pad)

    # Dequantize for error propagation
    W_hat_tilde = result['W_hat'][:, :n_tilde]
    W_hat = rht.inverse_transform_weights(W_hat_tilde)

    # SQNR
    diff = W_f - W_hat
    sqnr = 10 * torch.log10(W_f.pow(2).sum() / diff.pow(2).sum().clamp(min=1e-20)).item()

    # Artifacts for saving (these go into safetensors)
    artifacts = {
        'SU': rht.su.half(),                           # (m_pad,)
        'SV': rht.sv.half(),                           # (n_pad,)
        'Wscale': torch.tensor(result['Wscale'], dtype=torch.float32),  # scalar
    }

    if is_e8p:
        # E8P stores int64 tensor-core-packed weights (not the shell's int16 Qidxs),
        # one buffer per RVQ stage (bpw 2-8 → 1-4 stages; see _e8p_rvq_recipe):
        #   Qidxs_e8p                  (m_pad//16, n_pad//64, 8, 4)  — stage-0 E8P
        #   Qidxs{k+1}_e8p  (same)     — E8P residual stage k (decode_matvec_e8p)
        #   Qidxs{k+1}_e81b (m_pad, n_pad//64)  — E81B residual stage k (final, odd bpw)
        # inv_resid_scale{k} = cum_inv_rs[k] (cumulative 1/Πrs); stage k=1 drops the suffix.
        from .codebook_e8p import E81BCodebook
        all_idx = result['all_indices']
        cum_inv_rs = result['cum_inv_rs']
        m_pad = all_idx[0].shape[0]
        n_pad = all_idx[0].shape[1] * 8
        stage_is_e81b = _e8p_stage_is_e81b(bpw)

        def _pack_e8p(idx):
            return codebook.maybe_pack_idxs(idx.to(torch.int64)).view(
                m_pad // 16, n_pad // 64, 8, 4).contiguous()

        artifacts['Qidxs_e8p'] = _pack_e8p(all_idx[0])  # stage 0 is always E8P
        for k in range(1, len(all_idx)):
            name = f'Qidxs{k + 1}'
            if stage_is_e81b[k]:
                artifacts[f'{name}_e81b'] = E81BCodebook.pack_e81b(all_idx[k].to(torch.int64))
            else:
                artifacts[f'{name}_e8p'] = _pack_e8p(all_idx[k])
            scale_name = 'inv_resid_scale' if k == 1 else f'inv_resid_scale{k}'
            artifacts[scale_name] = torch.tensor(cum_inv_rs[k], dtype=torch.float32)
    elif bpw == 2:
        artifacts['Qidxs'] = result['indices'].to(torch.int16)
        # Don't store Qidxs2/inv_resid_scale at 2bpw — they're all zeros.
        # E8RHTLinear._load_from_state_dict handles missing keys.
    elif bpw <= 4:
        artifacts['Qidxs'] = result['indices1'].to(torch.int16)
        artifacts['Qidxs2'] = result['indices2'].to(torch.int16)
        artifacts['inv_resid_scale'] = torch.tensor(
            1.0 / result['resid_scale'], dtype=torch.float32)
    else:
        # N-stage (bpw 5-8): store all_indices and cumulative inv_resid_scales
        all_idx = result['all_indices']
        cum_inv_rs = result['cum_inv_rs']
        artifacts['Qidxs'] = all_idx[0].to(torch.int16)
        for i in range(1, len(all_idx)):
            suffix = f'Qidxs{i + 1}'
            artifacts[suffix] = all_idx[i].to(torch.int16)
        # Store cumulative inverse resid_scales (stage 2 onward)
        for i in range(1, len(cum_inv_rs)):
            suffix = 'inv_resid_scale' if i == 1 else f'inv_resid_scale{i}'
            artifacts[suffix] = torch.tensor(cum_inv_rs[i], dtype=torch.float32)

    metrics = {'sqnr': sqnr, 'bpw': result['bpw'], 'Wscale': result['Wscale'],
               'proxy_loss': result['proxy_loss']}
    return W_hat, artifacts, metrics


def split_trellis_packed(packed, gate_rows, up_rows, n):
    """Row-split a jointly-quantized ``[gate; up]`` trellis buffer into its two halves.

    ``pack_layer`` produces ``[(m//16)*(n//16), ...]`` — axis 0 is a FLATTENED
    (row-block, col-block) index, row-block-major, so the rows of one 16-row block are
    ``n//16`` consecutive entries rather than one.

    The 32-row alignment is not a convenience: ``kernel_tile_flip`` reshapes to
    ``(m//16//2, 2, n//16//2, 2, 32, K)`` and permutes to ``(rb2, cb2, 32, 2, 2, K)``,
    which makes a PAIR of 16-row blocks one self-contained, contiguous unit whose internal
    permutation depends only on (n, K). Cutting on a pair boundary therefore yields exactly
    what re-packing that half would produce; cutting inside a pair interleaves gate and up
    bytes, and the result still loads and still decodes — to the wrong weights.
    """
    tiles_per_block = n // 16
    assert gate_rows % 32 == 0 and up_rows % 32 == 0, (
        f"trellis gate_up split: rows ({gate_rows},{up_rows}) must be multiples of 32 — "
        f"the MMA byte flip pairs 16-row blocks, so a cut inside a pair mixes gate and up")
    g = (gate_rows // 16) * tiles_per_block
    u = (up_rows // 16) * tiles_per_block
    assert g + u == packed.shape[0], (
        f"trellis gate_up split: (gate+up) tiles {g + u} != axis-0 {packed.shape[0]} "
        f"(n={n} disagrees with the packed shape, or the m-dim is RHT-padded)")
    return packed[:g].clone(), packed[g:g + u].clone()


# Output-row-indexed artifacts get row-split between gate/up; the rest
# (input-side SV, scalar Wscale/inv_resid_scale) are shared -> duplicated.
# E8P stores TC-packed Qidxs*_e8p whose axis-0 is in 16-row mma tiles
# (m_pad//16), so those split at rows//16; shell Qidxs/SU and *_e81b are
# one entry per row. SV/Wscale/inv_resid_scale* are shared (input-side/scalar).
_ROW_ARTS = {'Qidxs', 'Qidxs2', 'Qidxs3', 'SU'}
_SHARED_ARTS = {'SV', 'Wscale', 'inv_resid_scale', 'inv_resid_scale2'}


# trellis: `tlut` is the codebook LUT (hyb only) — one table for the whole layer,
# so both halves get a copy, exactly like SV/Wscale.
def _is_shared_art(k):
    return k in _SHARED_ARTS or k.startswith('inv_resid_scale') or k == 'tlut'


def _is_row_art(k):
    return k in _ROW_ARTS or k.endswith('_e8p') or k.endswith('_e81b')


def _split_gate_up_arts(arts, gate_rows, up_rows):
    """Row-split jointly-quantized [gate; up] artifacts into per-proj dicts.
    e8p TC-packed ``*_e8p`` buffers are tiled in 16-row mma tiles (axis-0 =
    rows//16); shell Qidxs/SU and ``*_e81b`` are one entry per row. Asserts
    the gate/up boundary is tile-aligned and the split covers the buffer.

    Module-level rather than nested in the quantize loop so the MTP post-pass
    (`quantize_mtp_head`) can reuse it: the draft head's experts are stacked the same way
    and need the identical tile-aligned split, which is too subtle to have two copies of.
    """
    gate_arts, up_arts = {}, {}
    # n for the trellis split comes from the shared RHT column signs — the only
    # artifact that carries the input width. The size assert inside the splitter is
    # what catches it being wrong.
    _n = int(arts['SV'].numel()) if 'SV' in arts else None
    for k, v in arts.items():
        if _is_shared_art(k):
            gate_arts[k] = v.clone()
            up_arts[k] = v.clone()
        elif k.startswith('trellis_packed'):
            assert _n is not None, "trellis gate_up split needs SV to recover n"
            gate_arts[k], up_arts[k] = split_trellis_packed(
                v, gate_rows, up_rows, _n)
        elif _is_row_art(k):
            t = 16 if k.endswith('_e8p') else 1
            assert gate_rows % t == 0 and up_rows % t == 0, (
                f"gate_up split: rows ({gate_rows},{up_rows}) not multiples "
                f"of mma tile {t} for {k!r}")
            g, u = gate_rows // t, up_rows // t
            assert g + u == v.shape[0], (
                f"gate_up split for {k!r}: (gate+up)//{t}={g + u} != axis-0 "
                f"{v.shape[0]} (non-16-aligned or RHT-padded m-dim)")
            gate_arts[k] = v[:g].clone()
            up_arts[k] = v[g:g + u].clone()
        else:
            raise ValueError(
                f"gate_up split: unhandled artifact key {k!r}; classify it "
                f"in _is_row_art / _is_shared_art")
    return gate_arts, up_arts


def _join_gate_up_arts(gate_arts, up_arts):
    """The inverse of :func:`_split_gate_up_arts`: one [gate; up] artifact set again.

    Row artifacts concatenate gate first (every split is a cut on axis 0, so ``cat`` restores
    the bytes); shared ones are the copy the splitter gave both halves, so gate's is taken.

    Decoding needs this. The pair was quantized as ONE [2I, H] matrix, and the decode applies
    a row Hadamard over blocks of the full 2I rows, so a half decoded on its own inverts a
    different transform: measured on random trellis weights, a max error of 0.33-0.38 against
    a weight std of 0.05, where the joined decode reproduces the quantizer's W_hat exactly.
    """
    out = {}
    for k, gv in gate_arts.items():
        if _is_shared_art(k):
            out[k] = gv
        elif k.startswith('trellis_packed') or _is_row_art(k):
            out[k] = torch.cat([gv, up_arts[k]], dim=0)
        else:
            raise ValueError(
                f"gate_up join: unhandled artifact key {k!r}; classify it "
                f"in _is_row_art / _is_shared_art")
    return out


def codebook_bpw(codebook):
    """Bits per weight this codebook object encodes at, or None if it does not say.

    For trellis the rate lives **in the codebook**, not in any argument:
    ``quantize_layer_trellis_rht(W, H, cb, ...)`` has no ``bpw`` parameter. Stacked RVQ
    (5-8 bpw) is K=4 plus a residual stage, so the rate is the SUM over ``rvq_stages`` —
    reading ``codebook.K`` alone would report every stacked rate as 4.

    Returns None for shell/e8p, which carry their rate elsewhere. None means "cannot tell",
    and a wrong number would be worse than none: the caller's guard would then reject runs
    that are actually correct.
    """
    if not getattr(codebook, "is_trellis", False):
        return None
    stages = getattr(codebook, "rvq_stages", None) or [codebook]
    try:
        return sum(int(c.K) for c in stages)
    except (AttributeError, TypeError, ValueError):
        return None


class _ShardTensorView:
    """Read-only lazy ``{key: tensor}`` view over safetensors shards.

    Lets the MTP post-pass take the same mapping interface as an in-memory state dict, so it
    reads only the keys it actually quantizes instead of the whole 77 GiB weight map.

    It does **not** stream within a tensor: the caller holds one stacked expert parameter
    (3.125 GiB for ``gate_up_proj``) for the duration of its per-expert loop. Fixing that
    needs a `get_slice` read per expert, which is worth doing only if host RAM turns out to
    bind — on the box that quantizes a model this size it does not, and the footprint this
    work exists to fix is GPU-side at serve time.
    """

    def __init__(self, weight_map, shard_paths):
        self._weight_map = weight_map
        self._shard_paths = shard_paths

    def keys(self):
        return self._weight_map.keys()

    def __contains__(self, key):
        return key in self._weight_map

    def __getitem__(self, key):
        return _load_tensor_from_shards(self._weight_map, self._shard_paths, key)

    def get(self, key, default=None):
        return self[key] if key in self._weight_map else default

    def shape_of(self, key):
        """Shape from the safetensors HEADER — no tensor data is read.

        Lets the MTP filter reject a 1-D norm without paying to load it, which matters
        because the filter runs over every `mtp.*` key.
        """
        from safetensors import safe_open                # noqa: PLC0415
        shard = self._weight_map.get(key)
        if shard is None:
            return None
        with safe_open(self._shard_paths[shard], framework="pt") as fh:
            return tuple(fh.get_slice(key).get_shape())


def quantize_mtp_head(state_dict, codebook, bpw, *, hessians=None, skip=(),
                      quantize_fn=None, block_diagonal=True, verbose=True):
    """Quantize the multi-token-prediction draft head. ``-> (artifacts, metrics, superseded)``.

    Runs as a post-pass over the raw ``mtp.*`` tensors rather than inside the decoder loop,
    because the head is a **vLLM-only** structure: the decoder loop walks
    ``profile['layers_attr']`` (e.g. ``model.layers``), and ``mtp.layers.48`` is a separate
    module tree it never visits. HF cannot help here either — Qwen4Exp discards the head
    (``_keys_to_ignore_on_load_unexpected = [r"^mtp.*"]``) and ships no block class for it, so
    there is nothing to construct and no forward to hook.

    **Why this exists:** unquantized the head is 4.69 GiB (512 experts, bf16 — measured from
    vLLM's own ``FusedMoEConfig``), and ``--cpu-offload-gb`` cannot avoid it, because
    ``uva.py:_maybe_offload_to_cpu`` does ``p.data.to("cpu")`` — the parameter has to exist on
    the device before it can be moved off, so the peak is paid in ``create_weights`` regardless
    of the budget. 42, 48 and 50 GiB all failed identically. Quantized, speculative decoding
    fits on a 24 GB-class card.

    **Hessians are identity unless supplied.** The decoder's calibration is sequential — layer
    N's Hessian comes from activations that already passed through quantized layers 0..N-1 —
    and reproducing that for the head would mean reimplementing its forward (including the
    512-way routing that decides which expert sees which token) with no HF module to borrow.
    Identity makes LDLQ fall back to nearest-neighbour, the same fallback the decoder path
    already uses for an expert no calibration token happened to route to. The cost is bounded
    and one-directional: speculation is **verified**, so a less faithful draft lowers the
    acceptance rate and never changes an output token. ``hessians`` is the seam for doing
    better later; it is not wired to a calibration source yet, so do not report an
    identity-Hessian run as calibrated.
    """
    def _shape_of(key):
        """Shape without materialising the tensor where the mapping can do that."""
        if hasattr(state_dict, "shape_of"):
            return state_dict.shape_of(key)
        t = state_dict.get(key)
        return None if t is None else tuple(t.shape)

    # `skip` is the architecture's own skip_linears, so the head inherits the decoder's
    # policy instead of a second copy of it maintained here.
    groups = mtp_sublayer_weights(state_dict.keys(), shape_of=_shape_of, skip=skip)
    if not groups:
        # No draft head: contribute nothing and touch nothing. Every published checkpoint
        # except Flash-Next takes this branch, which is what keeps them byte-identical.
        return {}, {}, set()

    # The requested rate has to BE the codebook's rate, because the trellis encoder takes
    # it from the codebook and ignores any `bpw` argument. Mismatched, the head would be
    # encoded at the model's rung and declared at this one: it quantizes, saves and uploads
    # clean, then fails at serve time on a buffer size, pointing nowhere near here.
    _cb_bpw = codebook_bpw(codebook)
    if _cb_bpw is not None and _cb_bpw != int(bpw):
        raise ValueError(
            f"MTP head requested at {int(bpw)} bpw but the codebook encodes at {_cb_bpw}. "
            "The trellis encoder reads its rate from the codebook, so this would silently "
            "produce a mis-declared head. Build a codebook for the requested bpw "
            "(trellis_rvq_recipe(bpw) -> TrellisCodebook per stage) and pass that.")

    if quantize_fn is None:
        quantize_fn = quantize_layer_e8_shell_rht
    hessians = hessians or {}
    artifacts, metrics, superseded = {}, {}, set()

    def _quant(name, W):
        """Encode one 2-D matrix, reusing the decoder's exact per-sublayer entry point so the
        head lands on the same codebook, scales and layout as the model it drafts for."""
        H = hessians.get(name)
        if H is None:
            H = torch.eye(W.shape[1], dtype=torch.float32)
        _, arts, met = quantize_fn(W, H, codebook, bpw=bpw,
                                   block_diagonal=block_diagonal)
        met = dict(met)
        met["bpw"] = bpw
        return arts, met

    for prefix in sorted(groups):
        leaves = {k.rsplit(".", 1)[1] for k in groups[prefix]}
        stacked = leaves & set(_STACKED_EXPERT_LEAVES)
        if not stacked:
            W = state_dict[groups[prefix][0]]
            arts, met = _quant(prefix, W.float())
            artifacts[prefix], metrics[prefix] = arts, met
            continue

        # Routed experts, stacked as [E, ...] exactly like the decoder's MoE path. Unstack
        # per expert and store under `experts.{e}.{gate,up,down}_proj` — the naming read off
        # a published checkpoint's layer_metrics.json, which is what lets GLQFusedMoEMethod
        # load the draft with no second expert mapping.
        gup = state_dict.get(f"{prefix}.gate_up_proj")
        dwn = state_dict.get(f"{prefix}.down_proj")
        n_exp = (gup if gup is not None else dwn).shape[0]
        if verbose:
            print(f"  mtp: {prefix} -> {n_exp} experts at {bpw} bpw")
        for e in range(n_exp):
            if gup is not None:
                # [gate; up] share one input, so they are quantized jointly (one Wscale)
                # and the result row-split back, same as the decoder.
                arts, met = _quant(f"{prefix}.{e}.gate_up_proj", gup[e].float())
                inter = gup.shape[1] // 2
                gate_arts, up_arts = _split_gate_up_arts(arts, inter, inter)
                artifacts[f"{prefix}.{e}.gate_proj"] = gate_arts
                artifacts[f"{prefix}.{e}.up_proj"] = up_arts
                metrics[f"{prefix}.{e}.gate_proj"] = dict(met)
                metrics[f"{prefix}.{e}.up_proj"] = dict(met)
            if dwn is not None:
                arts, met = _quant(f"{prefix}.{e}.down_proj", dwn[e].float())
                artifacts[f"{prefix}.{e}.down_proj"] = arts
                metrics[f"{prefix}.{e}.down_proj"] = met
        for leaf in stacked:
            # The stacked originals are replaced, not supplemented: shipping both would add
            # the full bf16 head back to the file while vLLM loaded the quantized copy.
            superseded.add(f"{prefix}.{leaf}")

    return artifacts, metrics, superseded


def quantize_experts_e8_shell_rht_batched(W_stack, H_stack, codebook, bpw=2,
                                          tune_iters=0, apply_left=True,
                                          block_diagonal=True):
    """Batched expert quant: ``quantize_layer_e8_shell_rht`` over a leading E dim.

    Quantizes E identically-shaped MoE experts in one stacked pass. Every expert
    shares the RHT (the seed is fixed, so all experts get the same SU/SV — exactly
    what the per-expert path produces with its default seed), so a single RHT and
    one batched N-stage LDLQ serve the whole group, eliminating the per-expert
    launch-overhead bottleneck. Returns a list of E per-expert
    ``(W_hat, artifacts, metrics)`` tuples matching ``quantize_layer_e8_shell_rht``'s
    contract, so the existing store/writeback path is unchanged.

    Only the e8p codebook path is implemented (the MoE decode-speed target).

    Args:
        W_stack: (E, m, n) stacked expert weights (identical shape).
        H_stack: (E, n, n) stacked per-expert Hessians.
        codebook: an E8PCodebook (``is_e8p`` True).
        bpw, tune_iters, apply_left, block_diagonal: as in the single-expert path.

    Returns:
        list of (W_hat_e (m,n) on device, artifacts_e dict, metrics_e dict).
    """
    is_e8p = getattr(codebook, 'is_e8p', False)
    assert is_e8p, "batched expert quant currently supports only the e8p codebook"
    assert tune_iters == 0, "batched expert quant does not support tune_iters>0"
    from .ldlq import quantize_ldlq_codebook_nstage_batched
    from .codebook_e8p import E81BCodebook

    dev = codebook.device
    assert W_stack.dim() == 3 and H_stack.dim() == 3
    E, m, n = W_stack.shape
    W_f = W_stack.float().to(dev)
    H_f = H_stack.float().to(dev)

    # One shared RHT (fixed seed -> identical SU/SV for every expert).
    rht = RHT(m, n, device=dev, block_diagonal=block_diagonal,
              apply_left=apply_left, e8p=is_e8p)
    W_tilde = rht.transform_weights_batched(W_f)        # (E, m_pad, n_pad)
    H_tilde = rht.transform_hessian_batched(H_f)        # (E, n_pad, n_pad)

    n_tilde = W_tilde.shape[-1]
    # e8p RHT keeps n_pad a multiple of 64 (>= codesz 8) and m_pad a multiple of
    # 16, so no further pad-to-codesz is needed (unlike the single shell path).
    assert n_tilde % codebook.codesz == 0, \
        f"e8p n_pad={n_tilde} must be divisible by codesz {codebook.codesz}"

    codebooks, resid_scales = _e8p_rvq_recipe(bpw, codebook, dev)
    result = quantize_ldlq_codebook_nstage_batched(
        W_tilde, H_tilde, codebooks=codebooks, resid_scales=resid_scales,
        tune_iters=tune_iters)

    # Batched inverse transform for error propagation / writeback.
    W_hat_tilde = result['W_hat'][:, :, :n_tilde]
    W_hat = rht.inverse_transform_weights_batched(W_hat_tilde)   # (E, m, n)

    # Per-expert SQNR.
    num = W_f.pow(2).flatten(1).sum(dim=1)
    den = (W_f - W_hat).pow(2).flatten(1).sum(dim=1).clamp(min=1e-20)
    sqnr = 10 * torch.log10(num / den)                  # (E,)

    all_idx = result['all_indices']                     # list of (E, m_pad, num_blocks)
    cum_inv_rs = result['cum_inv_rs']
    Wscale = result['Wscale']                           # (E,)
    proxy_loss = result['proxy_loss']                   # (E,)
    m_pad = all_idx[0].shape[1]
    n_pad = all_idx[0].shape[2] * 8
    stage_is_e81b = _e8p_stage_is_e81b(bpw)

    # SU/SV are shared across the whole group (one RHT); read-only downstream.
    su_h = rht.su.half()
    sv_h = rht.sv.half()

    def _pack_e8p_one(idx2d):
        return codebook.maybe_pack_idxs(idx2d.to(torch.int64)).view(
            m_pad // 16, n_pad // 64, 8, 4).contiguous()

    results = []
    for e in range(E):
        artifacts = {
            'SU': su_h,
            'SV': sv_h,
            'Wscale': Wscale[e].to(torch.float32),
        }
        artifacts['Qidxs_e8p'] = _pack_e8p_one(all_idx[0][e])
        for k in range(1, len(all_idx)):
            name = f'Qidxs{k + 1}'
            if stage_is_e81b[k]:
                artifacts[f'{name}_e81b'] = E81BCodebook.pack_e81b(
                    all_idx[k][e].to(torch.int64))
            else:
                artifacts[f'{name}_e8p'] = _pack_e8p_one(all_idx[k][e])
            scale_name = 'inv_resid_scale' if k == 1 else f'inv_resid_scale{k}'
            artifacts[scale_name] = torch.tensor(cum_inv_rs[k], dtype=torch.float32)

        metrics = {'sqnr': sqnr[e].item(), 'bpw': result['bpw'],
                   'Wscale': Wscale[e].item(), 'proxy_loss': proxy_loss[e].item()}
        results.append((W_hat[e], artifacts, metrics))

    return results


# ---- main quantization pipeline ----

#: Tensors that are never quantized but ARE read by the calibration forward, and are large
#: enough that the default handling breaks. Qwen4Exp's PLE n-gram table is 128 shards of
#: [2500012, 160] bf16 = 95.4 GiB (190.7 GiB once nn.Embedding builds it at the default
#: fp32, which killed a run at layer 1 of 47 on a 128 GiB box).
#:
#: It cannot be skipped: layer 1's forward is `hidden_states + self.ple(...)`, and the PLE
#: hashes token ids into the full 320,001,536 rows. Empty storage yields an IndexError or
#: garbage, and dropping the term would silently change the calibration activations for
#: every one of the 46 downstream layers.
#:
#: So it is loaded for real, to CPU, and held there: `ple_embedding(...)` is a sparse
#: gather (a 128 x 2048 calibration set touches ~262k rows, ~80 MB), so the cost is one
#: host-side gather per forward instead of 95.4 GiB of VRAM the card does not have.
_UNQUANTIZED_BULK = (".ngram_embedding.",)


def _install_cpu_gather_bridge(module, device):
    """Let a CPU-resident module be called with tensors that live on `device`."""
    if str(device).startswith("cpu"):
        return module

    def _pre(mod, args, kwargs):
        args = tuple(a.to("cpu") if torch.is_tensor(a) else a for a in args)
        kwargs = {k: (v.to("cpu") if torch.is_tensor(v) else v)
                  for k, v in kwargs.items()}
        return args, kwargs

    def _post(mod, args, kwargs, output):
        if torch.is_tensor(output):
            return output.to(device)
        if isinstance(output, tuple):
            return tuple(o.to(device) if torch.is_tensor(o) else o for o in output)
        return output

    module.register_forward_pre_hook(_pre, with_kwargs=True)
    module.register_forward_hook(_post, with_kwargs=True)
    return module


def _is_bulk_module_name(name: str) -> bool:
    """True for submodules holding tensors too large to put on the GPU.

    Matches both forms the n-gram table takes: the model builds one
    `ple_embedding.ngram_embedding.weight` while the checkpoint stores 128 `shard_N`
    tensors under the same path.
    """
    return any(marker.strip(".") in name for marker in _UNQUANTIZED_BULK)


def _keep_fp32_names(profile, model) -> tuple:
    """The tensor names a streaming quantize keeps fp32 through the device move.

    A profile with `keep_fp32` names the model's `_keep_in_fp32_modules_strict` as it stood
    when the profile was written, and also takes whatever the installed transformers marks
    strict on ``model``: the meta instance's merged set, which is what transformers upcasts
    when it loads the model. transformers 5.23.0 added GLM-5.3's hyper-connection
    `attn_hc`/`ffn_hc` `base` and `scale` to the four it listed through 5.22.2; a hard-coded
    list would round them to bf16 through calibration while the model keeps them fp32.

    The profile's names come first, in their order, and additions follow sorted, so where
    transformers adds nothing (5.19.0, the installer's pin, through 5.22.2) the tuple is the
    profile's own and calibration is byte-identical. A profile without `keep_fp32` stays
    empty: every other architecture's checkpoints were calibrated with every float cast.
    """
    keep = tuple(profile.get('keep_fp32', ()) or ())
    if not keep:
        return ()
    strict = getattr(model, "_keep_in_fp32_modules_strict", None) or ()
    return keep + tuple(sorted(set(strict) - set(keep)))


def _move_layer_keeping_bulk_on_cpu(layer, device, dtype, keep_fp32=()):
    """Move a layer to `device`, leaving bulk tensors on CPU.

    Qwen4Exp's PLE n-gram table is 95.37 GiB, so `layer.to(device)` OOMs a 95 GiB card.
    It cannot simply be dropped: layer 1's forward does
    `hidden_states = hidden_states + self.ple(...)`, and skipping that would silently change
    the calibration activations for every downstream layer.

    It does not need to be on the GPU either. `ple_embedding(input_ids, ...)` is a sparse
    lookup — 128 samples x 2048 tokens gathers ~262k rows of 160 (~80 MB) — so keeping the
    table in CPU RAM costs one host-side gather per forward instead of 95 GiB of VRAM.

    ``keep_fp32`` names parameters and buffers (by substring) that stay fp32 instead of
    taking ``dtype``: the model's own `_keep_in_fp32_modules_strict`. Taken before the cast,
    so they arrive at full precision rather than rounded through ``dtype``. Empty by default,
    which is the historical behaviour every published checkpoint was calibrated with.
    """
    keep = tuple(keep_fp32)
    saved = {}
    if keep:
        saved = {n: t.detach().to(torch.float32)
                 for n, t in (*layer.named_parameters(), *layer.named_buffers())
                 if t.is_floating_point() and any(s in n for s in keep)}
    bulk = [(n, m) for n, m in layer.named_modules() if _is_bulk_module_name(n)]
    detached = []
    for name, mod in bulk:
        parent = layer
        *path, leaf = name.split(".")
        for part in path:
            parent = getattr(parent, part)
        detached.append((parent, leaf, mod))
        setattr(parent, leaf, torch.nn.Identity())
    layer.to(device, dtype=dtype)
    for parent, leaf, mod in detached:
        # Back in place, still on CPU, cast to the compute dtype so the gathered rows match.
        # dtype= would cast integer tables too; move device only and let floating
        # submodules keep whatever dtype they already carry.
        mod = mod.to("cpu")
        # An Embedding gathers on ITS OWN device, so cuda indices into a cpu table raise
        # "Expected all tensors to be on the same device". Bridge it: indices down to CPU,
        # gathered rows back up. Only the rows the batch touches cross the bus — ~262k x 160
        # for a 128 x 2048 calibration set, ~80 MB, against 95 GiB of resident table.
        _install_cpu_gather_bridge(mod, device)
        setattr(parent, leaf, mod)
    for name, t in saved.items():
        *path, leaf = name.split(".")
        parent = layer
        for part in path:
            parent = getattr(parent, part)
        current = getattr(parent, leaf)
        if isinstance(current, nn.Parameter):
            setattr(parent, leaf, nn.Parameter(t.to(current.device),
                                               requires_grad=current.requires_grad))
        else:
            parent.register_buffer(leaf, t.to(current.device),
                                   persistent=leaf not in parent._non_persistent_buffers_set)
    return layer


def _fill_bulk_from_shards(layer, weight_map, shard_paths, layer_idx, sd_prefix, dtype):
    """Load the skipped bulk tensors into the meta-constructed layer, one shard at a time.

    The model builds ONE `ngram_embedding.weight` of [320001536, 160] while the checkpoint
    stores 128 shards of [2500012, 160]; 128 x 2500012 == 320001536, so the shards ARE that
    tensor, in order. Allocating the destination once and copying each shard into its row
    range keeps the peak at (table + one shard) rather than (table + all shards), which on a
    124 GiB box with 95.4 GiB of table is the difference between fitting and an OOM with no
    swap to absorb it.
    """
    from safetensors import safe_open

    prefix = f"{sd_prefix}.{layer_idx}."
    bulk_keys = sorted(
        (k for k in weight_map
         if k.startswith(prefix) and not _should_load_for_quantize(k)),
        key=lambda k: int(k.rsplit("shard_", 1)[1].split(".")[0])
        if "shard_" in k else 0)
    if not bulk_keys:
        return

    by_module = {}
    for key in bulk_keys:
        local = key[len(prefix):]
        # ".../ngram_embedding.shard_7.weight" -> the module holding the real tensor
        mod_path = local.rsplit(".shard_", 1)[0] if ".shard_" in local else \
            local.rsplit(".", 1)[0]
        by_module.setdefault(mod_path, []).append(key)

    for mod_path, keys in by_module.items():
        target = layer
        for part in mod_path.split("."):
            target = getattr(target, part)
        dest = target.weight
        if dest.is_meta:
            dest = torch.nn.Parameter(
                torch.empty(dest.shape, dtype=dtype, device="cpu"),
                requires_grad=False)
            target.weight = dest
        row = 0
        for key in keys:
            shard_file = shard_paths[weight_map[key]]
            with safe_open(shard_file, framework="pt") as f:
                t = f.get_tensor(key)
            n = t.shape[0]
            dest.data[row:row + n].copy_(t.to(dtype))
            row += n
            del t
        print(f"    loaded {mod_path}: {row:,} rows "
              f"({dest.numel() * dest.element_size() / 2**30:.1f} GiB, CPU)", flush=True)


def _materialize_meta_params(module, dtype):
    """Replace any still-meta parameter/buffer with empty real storage.

    A backstop for tensors the checkpoint does not supply at all. Bulk tensors are filled by
    `_fill_bulk_from_shards` before this runs, so anything reaching here is genuinely absent
    rather than deliberately skipped.
    """
    for name, param in list(module.named_parameters(recurse=True)):
        if not param.is_meta:
            continue
        parent = module
        *path, leaf = name.split(".")
        for part in path:
            parent = getattr(parent, part)
        # Keep the parameter's OWN dtype: casting everything to the compute dtype turned
        # integer n-gram tables into bfloat16, and the PLE's hash then died with
        # `"bitwise_xor_cuda" not implemented for 'BFloat16'`. Only floating-point tensors
        # take the compute dtype.
        p_dtype = dtype if param.dtype.is_floating_point else param.dtype
        setattr(parent, leaf, torch.nn.Parameter(
            torch.empty(param.shape, dtype=p_dtype, device="cpu"),
            requires_grad=False))
    for name, buf in list(module.named_buffers(recurse=True)):
        if not buf.is_meta:
            continue
        parent = module
        *path, leaf = name.split(".")
        for part in path:
            parent = getattr(parent, part)
        b_dtype = dtype if buf.dtype.is_floating_point else buf.dtype
        parent.register_buffer(leaf, torch.empty(buf.shape, dtype=b_dtype, device="cpu"))


def _should_load_for_quantize(key: str) -> bool:
    """False for tensors that are neither quantized nor needed by calibration."""
    return not any(marker in key for marker in _UNQUANTIZED_BULK)


def _module_has_path(module, dotted):
    """True when `dotted` names a real attribute of `module` (param, buffer or submodule).

    Used to tell a genuinely homeless checkpoint tensor from one the module owns but does
    not persist — `rotary_emb.inv_freq` is the standard example: transformers registers it
    non-persistent and recomputes it from config, so checkpoints that still carry it report
    it as "unexpected" while nothing has actually been lost.
    """
    obj = module
    for part in dotted.split("."):
        if not hasattr(obj, part):
            return False
        obj = getattr(obj, part)
    return True


def _assert_load_coverage(layer_idx, incompatible, *, n_loaded, module=None):
    """Fail when a checkpoint tensor found no home in the module it was loaded into.

    The streaming path must call `load_state_dict(strict=False)` — bulk tensors are held out
    of `layer_state` on purpose (`_UNQUANTIZED_BULK`) and streamed in afterwards — and that
    tolerance is what makes a missing key-conversion *silent*. `_materialize_meta_params`
    then hands the orphaned parameter `torch.empty` storage, so calibration runs against
    uninitialized memory, every SQNR is computed against noise, and the run reports success.

    This repo has paid for that class of bug repeatedly: Qwen4Exp's 3-D experts were walked
    past for want of an opt-in and produced a "4 bpw" checkpoint still weighing ~290 GiB of
    335; its PLE table came back from the resume store undecodable because a hand-kept
    whitelist omitted `rht_blocks`. In both cases nothing raised.

    An **unexpected** key is always a defect: the checkpoint supplied a tensor and the module
    has nowhere to put it, which means a conversion or rename is missing. That is fatal here.
    **Missing** keys are only reported: a meta-constructed block legitimately lacks tensors no
    checkpoint supplies, and turning those into errors would break architectures that work
    today. The asymmetry is deliberate — the unexpected side is sufficient to catch a dropped
    conversion, because a tensor that fails to land is a tensor the module did not want.
    """
    unexpected = list(getattr(incompatible, "unexpected_keys", ()) or ())
    missing = list(getattr(incompatible, "missing_keys", ()) or ())

    # A key the module genuinely owns but does not persist (non-persistent buffers such as
    # `rotary_emb.inv_freq`, recomputed from config) is reported as unexpected while nothing
    # has been lost. Keep those out of the fatal set, or this guard would reject real
    # checkpoints for architectures that work today.
    if module is not None and unexpected:
        non_persistent = [k for k in unexpected if _module_has_path(module, k)]
        if non_persistent:
            unexpected = [k for k in unexpected if k not in set(non_persistent)]
            print(f"  layer {layer_idx}: {len(non_persistent)} checkpoint tensor(s) are "
                  f"non-persistent in the module and were not adopted: "
                  f"{', '.join(non_persistent[:4])}"
                  f"{', ...' if len(non_persistent) > 4 else ''}")

    if missing:
        head = ", ".join(missing[:4])
        print(f"  layer {layer_idx}: {len(missing)} module tensor(s) not in the checkpoint "
              f"(will be materialized empty): {head}"
              f"{', ...' if len(missing) > 4 else ''}")

    if unexpected:
        head = "\n    ".join(unexpected[:8])
        raise ValueError(
            f"layer {layer_idx}: {len(unexpected)} of {n_loaded} checkpoint tensors did not "
            f"load — the module has no parameter of that name, so they were silently "
            f"dropped and the corresponding weights would be quantized from uninitialized "
            f"memory.\n  First few:\n    {head}"
            f"{chr(10) + '    ...' if len(unexpected) > 8 else ''}\n"
            f"  This means a key conversion is missing for this architecture (stacked "
            f"experts, a renamed norm, a fused projection). Add it to the profile's "
            f"`convert_state` rather than relaxing this check.")


#: Kolibri-1: checkpoint name -> the name transformers' `Kolibri1DecoderLayer` uses.
#: Both sides are recorded fact, not inference: the left from the shape manifest
#: `tests/models/kolibri_1_bf16.json` (safetensors headers), the right from a
#: meta-instantiated layer. transformers declares NO conversion mapping for any of these.
_KOLIBRI1_RENAMES = {
    "post_attn_norm.weight": "post_self_attn_layernorm.weight",
    "post_ffn_norm.weight": "post_mlp_layernorm.weight",
    # The sigmoid router's load-balancing bias. This is the damaging one to lose: it is
    # added to the router logits before top-k, so dropping it changes WHICH experts each
    # token selects, and therefore every per-expert Hessian, while leaving the expert
    # weights themselves perfectly intact. Nothing downstream would look wrong.
    "moe.router.expert_bias": "mlp.gate.e_score_correction_bias",
}

_KOLIBRI1_EXPERT = re.compile(
    r"^(?P<pre>.*experts)\.(?P<idx>\d+)\.(?P<leaf>gate_proj|up_proj|down_proj)\.weight$")


_DEFAULT_EXPERT_LEAVES = ("gate_proj", "up_proj", "down_proj")


def _expert_leaf_names(profile):
    """(gate, up, down): what a routed expert's projections are called in the checkpoint.

    The GLQ checkpoint stores each expert's artifacts under these, so the save drops the
    source tensors by prefix and the serving loader finds them by its own names. Every
    architecture but LFM2-MoE uses the default; LFM2's checkpoint says `w1`/`w3`/`w2`.
    """
    return tuple((profile or {}).get('expert_leaf_names') or _DEFAULT_EXPERT_LEAVES)


def _stack_gated_experts(experts, out, leaves=_DEFAULT_EXPERT_LEAVES):
    """Stack ``{prefix: {expert: {gate, up, down}}}`` into ``out``.

    ``leaves`` names the (gate, up, down) projections as the checkpoint spells them. Writes
    ``{prefix}.gate_up_proj`` [E, 2I, H], gate rows first, and ``{prefix}.down_proj``
    [E, H, I] — the layout transformers' `MergeModulelist` + `Concatenate(dim=1)` produce.
    Experts are popped as they are consumed rather than stacked with `torch.stack`, which
    would hold every source tensor and the result at the same time.
    """
    g_leaf, u_leaf, d_leaf = leaves
    for prefix, per_idx in experts.items():
        idxs = sorted(per_idx)
        if idxs != list(range(len(idxs))):
            missing = sorted(set(range(max(idxs) + 1)) - set(idxs))
            raise ValueError(
                f"{prefix}: expert indices are not contiguous from 0 — missing "
                f"{missing[:8]}{'...' if len(missing) > 8 else ''}. Stacking would put "
                f"weights at the wrong expert index, which routing cannot detect.")
        for e in idxs:
            have = set(per_idx[e])
            if have != set(leaves):
                raise ValueError(
                    f"{prefix}.{e}: expected {g_leaf}/{u_leaf}/{d_leaf}, got "
                    f"{sorted(have)}")

        g0, u0, d0 = (per_idx[0][k] for k in leaves)
        n_gate = g0.shape[0]
        gate_up = torch.empty((len(idxs), n_gate + u0.shape[0], g0.shape[1]),
                              dtype=g0.dtype, device=g0.device)
        down = torch.empty((len(idxs), *d0.shape), dtype=d0.dtype, device=d0.device)
        for e in idxs:
            leaf = per_idx.pop(e)
            gate_up[e, :n_gate] = leaf.pop(g_leaf)
            gate_up[e, n_gate:] = leaf.pop(u_leaf)
            down[e] = leaf.pop(d_leaf)
        out[f"{prefix}.gate_up_proj"] = gate_up
        out[f"{prefix}.down_proj"] = down


def _convert_state_kolibri1(state):
    """Stack Kolibri-1's per-expert tensors and apply its three renames.

    The checkpoint stores experts one tensor per expert per projection — 1,152 of them per
    layer — while transformers stores them as two 3-D parameters:

        mlp.experts.{e}.gate_proj.weight  \\
        mlp.experts.{e}.up_proj.weight     -> mlp.experts.gate_up_proj  [E, 2I, H]
        mlp.experts.{e}.down_proj.weight   -> mlp.experts.down_proj     [E, H, I]

    `from_pretrained` reconciles that with its own conversion ops; the streaming path does
    its own `load_state_dict` and does not, so without this every expert key is dropped
    silently and 96.7% of this model would be quantized from uninitialized memory.

    Row order within `gate_up_proj` is gate-then-up, from the module's own forward:
    `linear(x, gate_up_proj[e]).chunk(2, dim=-1)` yields `(gate, up)`.

    Experts are moved out of `state` as they are consumed rather than stacked with
    `torch.stack`, which would hold the 1,152 source tensors and the 3 GiB result at the
    same time — the same reason transformers' own `MergeModulelist` pre-allocates.
    """
    out, experts = {}, {}
    for key, val in state.items():
        m = _KOLIBRI1_EXPERT.match(key)
        if m:
            experts.setdefault(m.group("pre"), {}) \
                   .setdefault(int(m.group("idx")), {})[m.group("leaf")] = val
        else:
            out[_KOLIBRI1_RENAMES.get(key, key)] = val

    _stack_gated_experts(experts, out)

    # The model declares this buffer fp32-strict (`_keep_in_fp32_modules_strict`), and
    # `assign=True` would otherwise adopt the checkpoint's bf16 and quietly lower the
    # precision of a comparison that decides expert selection.
    bias_key = _KOLIBRI1_RENAMES["moe.router.expert_bias"]
    if bias_key in out:
        out[bias_key] = out[bias_key].float()
    return out


_NEMOTRON_H_EXPERT = re.compile(
    r"^(?P<pre>.*experts)\.(?P<idx>\d+)\.(?P<leaf>up_proj|down_proj|gate_proj)\.weight$")


def _convert_state_nemotron_h(state):
    """Stack NemotronH's per-expert tensors into the two 3-D parameters the module wants.

    The same shape of problem as `_convert_state_kolibri1`, with the gate removed. The
    checkpoint stores experts one tensor per expert per projection — 1,024 of them per MoE
    layer on the 120B — while transformers stores them as two 3-D parameters:

        mixer.experts.{e}.up_proj.weight    -> mixer.experts.up_proj    [E, I, H]
        mixer.experts.{e}.down_proj.weight  -> mixer.experts.down_proj  [E, H, I]

    `from_pretrained` reconciles that with its own `MergeModulelist` conversion
    (`transformers/conversion_mapping.py`, the `nemotron_h` entry); the streaming path does
    its own `load_state_dict` and does not, so without this every expert key is "unexpected",
    `_assert_load_coverage` raises, and 90.6% of the model would otherwise have been
    quantized from uninitialized memory.

    There is **no gate and no concatenation** here — the forward is `down(act(up(x)))` with
    `act = relu**2`. A `gate_proj` in the input therefore means this is not the architecture
    this converter is for, and it raises rather than stacking up/down and dropping the gate,
    which would load cleanly and be wrong.

    Experts are moved out of `state` as they are consumed rather than stacked with
    `torch.stack`, which would hold all 512 source tensors and the 5.4 GiB result at the same
    time — the same reason transformers' own `MergeModulelist` pre-allocates.
    """
    out, experts = {}, {}
    for key, val in state.items():
        m = _NEMOTRON_H_EXPERT.match(key)
        if m:
            experts.setdefault(m.group("pre"), {}) \
                   .setdefault(int(m.group("idx")), {})[m.group("leaf")] = val
        else:
            out[key] = val

    for prefix, per_idx in experts.items():
        idxs = sorted(per_idx)
        if idxs != list(range(len(idxs))):
            missing = sorted(set(range(max(idxs) + 1)) - set(idxs))
            raise ValueError(
                f"{prefix}: expert indices are not contiguous from 0 — missing "
                f"{missing[:8]}{'...' if len(missing) > 8 else ''}. Stacking would put "
                f"weights at the wrong expert index, which routing cannot detect.")
        for e in idxs:
            have = set(per_idx[e])
            if "gate_proj" in have:
                raise ValueError(
                    f"{prefix}.{e}: has a gate_proj, so these experts are GATED and this "
                    f"converter is the wrong one — it would stack up/down and silently drop "
                    f"the gate. Use the gated path (a 3-D gate_up_proj container).")
            if have != {"up_proj", "down_proj"}:
                raise ValueError(
                    f"{prefix}.{e}: expected up_proj/down_proj, got {sorted(have)}")

        u0, d0 = (per_idx[0][k] for k in ("up_proj", "down_proj"))
        up = torch.empty((len(idxs), *u0.shape), dtype=u0.dtype, device=u0.device)
        down = torch.empty((len(idxs), *d0.shape), dtype=d0.dtype, device=d0.device)
        for e in idxs:
            leaves = per_idx.pop(e)
            up[e] = leaves.pop("up_proj")
            down[e] = leaves.pop("down_proj")
        out[f"{prefix}.up_proj"] = up
        out[f"{prefix}.down_proj"] = down
    return out


#: GLM-5.3-Flash: checkpoint name -> module name, per layer. Mirrors the `glm5_next` entry
#: of transformers' `conversion_mapping.py`, which `from_pretrained` applies and the
#: streaming path's `load_state_dict` does not.
_GLM5_NEXT_RENAMES = {
    "self_attn.f_a_proj.weight": "self_attn.forget_gate.f_a_proj.weight",
    "self_attn.f_b_proj.weight": "self_attn.forget_gate.f_b_proj.weight",
    "self_attn.dt_bias": "self_attn.forget_gate.dt_bias",
    "self_attn.A_log": "self_attn.forget_gate.A_log",
    "hc_attn_fn": "attn_hc.fn",
    "hc_attn_base": "attn_hc.base",
    "hc_attn_scale": "attn_hc.scale",
    "hc_ffn_fn": "ffn_hc.fn",
    "hc_ffn_base": "ffn_hc.base",
    "hc_ffn_scale": "ffn_hc.scale",
}

#: The KDA short conv: three checkpoint tensors, concatenated in this order on dim 0.
_GLM5_NEXT_CONV1D = ("self_attn.q_conv1d.weight", "self_attn.k_conv1d.weight",
                     "self_attn.v_conv1d.weight")


def _convert_state_glm5_next(state):
    """Map one GLM-5.3-Flash checkpoint layer onto `Glm5NextTextDecoderLayer`'s names.

    Three conversions, all from transformers' own `glm5_next` mapping:

    * renames for the forget gate (`self_attn.f_a_proj` -> `self_attn.forget_gate.f_a_proj`,
      likewise `f_b_proj`, `dt_bias`, `A_log`) and the hyper-connections
      (`hc_attn_fn` -> `attn_hc.fn`, and so on for base/scale and the ffn side);
    * `q/k/v_conv1d.weight` concatenated on dim 0 into `self_attn.conv1d.weight`;
    * per-expert `mlp.experts.{e}.{gate,up,down}_proj.weight` stacked into the two 3-D
      parameters, gate rows first (`_stack_gated_experts`).

    The tests check the order against transformers' own `save_pretrained` round trip, which
    is the only thing that catches a wrong concat order: it loads cleanly either way.
    """
    out, experts, conv = {}, {}, {}
    for key, val in state.items():
        m = _KOLIBRI1_EXPERT.match(key)
        if m:
            experts.setdefault(m.group("pre"), {}) \
                   .setdefault(int(m.group("idx")), {})[m.group("leaf")] = val
        elif key in _GLM5_NEXT_CONV1D:
            conv[key] = val
        else:
            out[_GLM5_NEXT_RENAMES.get(key, key)] = val

    if conv:
        missing = [k for k in _GLM5_NEXT_CONV1D if k not in conv]
        if missing:
            raise ValueError(
                f"KDA short conv is partial: have {sorted(conv)}, missing {missing}. "
                f"conv1d.weight is q, k and v concatenated, so it cannot be built from part "
                f"of them.")
        out["self_attn.conv1d.weight"] = torch.cat(
            [conv.pop(k) for k in _GLM5_NEXT_CONV1D], dim=0)

    _stack_gated_experts(experts, out)
    return out


_LFM2_MOE_EXPERT = re.compile(
    r"^(?P<pre>.*experts)\.(?P<idx>\d+)\.(?P<leaf>w1|w2|w3)\.weight$")


def _convert_state_lfm2_moe(state):
    """Stack LFM2-MoE's per-expert tensors into the two 3-D parameters the module wants.

        feed_forward.experts.{e}.w1.weight  (gate) \\
        feed_forward.experts.{e}.w3.weight  (up)    -> feed_forward.experts.gate_up_proj [E, 2I, H]
        feed_forward.experts.{e}.w2.weight  (down)  -> feed_forward.experts.down_proj    [E, H, I]

    transformers' `lfm2_moe` conversion mapping does this inside `from_pretrained` (w1 then
    w3, concatenated on dim 1); the streaming path's own `load_state_dict` does not. The dense
    MLP of the first layers (`feed_forward.w1/w2/w3`, no `experts.`) and the fp32
    `expert_bias` pass through unchanged.
    """
    out, experts = {}, {}
    for key, val in state.items():
        m = _LFM2_MOE_EXPERT.match(key)
        if m:
            experts.setdefault(m.group("pre"), {}) \
                   .setdefault(int(m.group("idx")), {})[m.group("leaf")] = val
        else:
            out[key] = val
    _stack_gated_experts(experts, out, leaves=("w1", "w3", "w2"))
    return out


#: Profiles select a converter by name, the way `forward_kwargs` selects a kwargs branch.
_STATE_CONVERTERS = {
    "kolibri1": _convert_state_kolibri1,
    "nemotron_h": _convert_state_nemotron_h,
    "glm5_next": _convert_state_glm5_next,
    "lfm2_moe": _convert_state_lfm2_moe,
}


def _convert_layer_state(state, profile):
    """Apply the profile's declared checkpoint->module key conversion, if any."""
    name = (profile or {}).get("convert_state")
    if not name:
        return state
    try:
        convert = _STATE_CONVERTERS[name]
    except KeyError:
        raise ValueError(
            f"profile declares convert_state={name!r}, which is not registered in "
            f"_STATE_CONVERTERS (have: {sorted(_STATE_CONVERTERS)})") from None
    return convert(state)


def _dequant_fp8(weight, scale_inv, block_size=None):
    """An FP8 weight times its `weight_scale_inv`, as bf16.

    Two layouts are in use:

    * **one scale per tensor** (Devstral): `w.to(bf16) * scale`, the expression every FP8-sourced
      build so far was quantized from. Kept verbatim, so those builds stay byte-identical.
    * **one scale per tile** (Kolibri-1.1, DeepSeek-style; `weight_block_size` [128, 128] in
      the source's `quantization_config`): a [2560, 512] expert carries a [20, 4] scale. Each
      scale covers a `block_size` tile, the last tile of a dimension that is not a multiple of
      the block is short, and the product is taken in fp32, as transformers' `Fp8Dequantize`
      does, so the two agree bit for bit.

    ``block_size`` comes from the source config. Without it the tile is derived from the grid,
    which is only unambiguous when the grid divides the weight exactly; anything else, and a
    grid that does not tile the weight, raises rather than broadcast into something plausible.
    """
    if scale_inv.numel() == 1:
        return (weight.to(torch.bfloat16) * scale_inv).to(torch.bfloat16)
    rows, cols = weight.shape[-2:]
    s_rows, s_cols = scale_inv.shape[-2:]
    if block_size:
        br, bc = (int(b) for b in block_size)
    elif rows % s_rows == 0 and cols % s_cols == 0:
        br, bc = rows // s_rows, cols // s_cols
    else:
        raise ValueError(
            f"FP8 scale grid {tuple(scale_inv.shape)} does not tile a weight of "
            f"{tuple(weight.shape)} evenly, and the source config gives no weight_block_size")
    if (-(-rows // br), -(-cols // bc)) != (s_rows, s_cols):
        raise ValueError(
            f"FP8 scale grid {tuple(scale_inv.shape)} does not tile a weight of "
            f"{tuple(weight.shape)} with {br}x{bc} blocks")
    scale = (scale_inv.to(torch.float32)
             .repeat_interleave(br, dim=-2)[..., :rows, :]
             .repeat_interleave(bc, dim=-1)[..., :cols])
    return (weight.to(torch.float32) * scale).to(torch.bfloat16)


def _dequant_fp8_state(state, block_size=None):
    """Dequantize every FP8 `*.weight` in ``state`` in place, and drop the scale tensors.

    A leftover `weight_scale_inv` has no home in the module, and `_assert_load_coverage`
    stops the run on it. An FP8 weight WITHOUT its scale is refused: cast to bf16 alone it
    would load cleanly and be off by the scale factor. `activation_scale` (static activation
    quantization) is not needed to quantize weights and is dropped.
    """
    for wkey in [k for k in state if k.endswith('.weight')
                 and state[k].dtype == torch.float8_e4m3fn]:
        scale_key = wkey[:-len('.weight')] + '.weight_scale_inv'
        if scale_key not in state:
            raise ValueError(
                f"{wkey} is FP8 but has no {scale_key}: without its scale it cannot be "
                f"dequantized")
        state[wkey] = _dequant_fp8(state[wkey], state.pop(scale_key), block_size)
    for k in [k for k in state if k.endswith('.activation_scale')]:
        del state[k]
    return state


def _fp8_block_size(cfg):
    """`weight_block_size` of an FP8 source's `quantization_config`, or None."""
    qc = getattr(cfg, "quantization_config", None)
    if qc is None:
        return None
    get = qc.get if isinstance(qc, dict) else (lambda k: getattr(qc, k, None))
    if get("quant_method") != "fp8":
        return None
    bs = get("weight_block_size")
    return tuple(bs) if bs else None


def _refuse_fp8_parameters(module):
    """Refuse a model whose parameters are still FP8 after `from_pretrained`.

    On a GPU that runs FP8, transformers keeps its FineGrainedFP8 `FP8Linear`, an `nn.Linear`
    subclass, and the nn.Linear walk would quantize the raw FP8 bytes without their scales.
    The streaming path dequantizes each layer with its scales (`_dequant_fp8_state`).
    """
    fp8 = [n for n, p in module.named_parameters()
           if p.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)]
    if fp8:
        raise ValueError(
            f"{len(fp8)} parameters are FP8 (first: {fp8[0]}): quantize an FP8 checkpoint "
            f"with --streaming, which applies each weight's scale before quantizing")


def _refuse_fp8_passthrough(state_dict):
    """Refuse to save FP8 tensors or their scales next to GLQ artifacts.

    The output's `quantization_config` says `glq`, so no loader would apply an FP8 scale: an
    FP8 linear left unquantized would load as its raw bytes.
    """
    bad = [k for k, t in state_dict.items()
           if t.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
           or k.endswith(('.weight_scale_inv', '.activation_scale'))]
    if bad:
        raise ValueError(
            f"{len(bad)} FP8 tensors would be copied unquantized into a GLQ checkpoint "
            f"(first: {', '.join(bad[:4])}). Quantize those linears, or leave the model's "
            f"FP8 parts out of the skip list.")


def _load_layer_state(weight_map, shard_paths, layer_idx, sd_prefix, fp8_block_size=None):
    """Load all tensors for a single layer from sharded safetensors.

    FP8 weights (Devstral: one scale per tensor; Kolibri-1.1: one per 128x128 tile) are
    dequantized to bf16 with their `weight_scale_inv`, which is then dropped
    (`_dequant_fp8_state`). ``fp8_block_size`` is the source's `weight_block_size`.
    """
    from collections import defaultdict
    from safetensors import safe_open

    prefix = f"{sd_prefix}.{layer_idx}."
    layer_keys = [k for k in weight_map
                  if k.startswith(prefix) and _should_load_for_quantize(k)]

    state = {}
    shard_to_keys = defaultdict(list)
    for key in layer_keys:
        shard_to_keys[weight_map[key]].append(key)

    for shard, keys in shard_to_keys.items():
        with safe_open(shard_paths[shard], framework="pt") as f:
            for key in keys:
                local_key = key[len(prefix):]
                state[local_key] = f.get_tensor(key)

    return _dequant_fp8_state(state, fp8_block_size)


def _load_tensor_from_shards(weight_map, shard_paths, key):
    """Load a single tensor from sharded safetensors."""
    from safetensors import safe_open
    shard = weight_map[key]
    with safe_open(shard_paths[shard], framework="pt") as f:
        return f.get_tensor(key)


def _quantize_ple_chunk_trellis(chunk, bpw, device, codebook=None, rht=None):
    """Encode one row-chunk of a PLE table with the trellis codebook.

    Laid out so each **row** is an independent tail-biting sequence: ``quantize(X)``
    transposes, so passing (rows, width) makes the width the sequence length and the rows
    the batch. A gathered row then decodes on its own — unlike the 16x16 weight tiling,
    where one row is entangled with the fifteen beside it.

    Block-diagonal RHT, right-side only: ``apply_left=False`` keeps rows independent, and
    block-diagonal leaves a 160-wide row unpadded where a full Hadamard would round it to
    256 (a 1.6x tax, and the layout the trellis path cannot use at all).

    Scale is per row rather than per chunk. On real PLE rows that measured 17.49 dB against
    17.39 dB for the 16x16/scalar status quo — not a difference worth chasing on its own,
    but it costs 2 B/row at fp16 and matches how E8RHTEmbedding already stores scales.

    Returns ``(artifacts, W_hat)``. Keys starting with ``_`` are runtime handles (the
    codebook, the RHT block sizes), not checkpoint tensors.
    """
    from .rht import RHT
    from .trellis import TrellisCodebook

    m, n = chunk.shape
    cb = codebook or TrellisCodebook(
        variant=os.environ.get('GLQ_TRELLIS_VARIANT', '3inst'), K=bpw, device=device)
    rht = rht or RHT(m, n, device=device, block_diagonal=True,
                     apply_left=False, e8p=False)
    W_t = rht.transform_weights(chunk.to(device=device, dtype=torch.float32))
    assert W_t.shape == (m, n), (
        f"RHT padded {n} -> {W_t.shape[1]}: block-diagonal failed, and the trellis layout "
        f"cannot use a padded row")

    per_row = W_t.pow(2).mean(dim=1, keepdim=True).sqrt() * cb.opt_scale
    hat_t, state = cb.cb.quantize(W_t / per_row)
    arts = {
        'trellis_packed': cb.cb.pack_trellis(state).cpu(),
        # fp16: fp32 per-row scales would add 1.19 GiB over 320M rows for no measured gain.
        'Wscale': per_row.squeeze(-1).to(torch.float16).cpu(),
        'SV': rht.sv.to(torch.float16).cpu(),
        '_codebook': cb,
        '_blocks_n': rht.blocks_n,
    }
    return arts, rht.inverse_transform_weights(hat_t.float() * per_row)


#: A per-expert artifact key: ``....experts.<e>.gate_proj`` and friends. The original these
#: replace is the STACKED ``....experts.gate_up_proj`` / ``.down_proj``, which shares no
#: prefix with them.
_EXPERT_PROJ_RE = re.compile(
    r"^(?P<base>.+\.experts)\.\d+\.(?:gate_proj|up_proj|down_proj)$")


def _superseded_original_keys(all_artifacts, weight_map, ple_spec):
    """Checkpoint keys whose content is now carried by a quantized artifact under a
    DIFFERENT key, so ``param_prefix in quantized_prefixes`` cannot see the relationship.

    Two layouts need this, and getting it wrong is silent — the save simply writes both
    copies. Measured on a real Qwen3.8-Flash-Next run: 396.9 GiB instead of ~72, larger than
    the 335 GiB bf16 source, from 229.7 GiB of stacked experts plus 96.0 GiB of PLE shards
    written beside a correct 67.3 GiB of payload.

    Derived from the artifacts rather than recorded while quantizing. The previous
    stacked-expert drop set was filled inside the unstacking loop, so a ``--resume`` run that
    skips quantization left it empty and wrote every original.
    """
    drop: set[str] = set()
    for key in all_artifacts:
        m = _EXPERT_PROJ_RE.match(key)
        if m:
            base = m.group("base")
            drop.add(f"{base}.gate_up_proj")
            drop.add(f"{base}.down_proj")
    if ple_spec and ple_spec.get("shards") and ple_spec.get("prefix") in all_artifacts:
        shard_root = f"{ple_spec['prefix']}.shard_"
        drop.update(k for k in (weight_map or {}) if k.startswith(shard_root))
    return drop


def _ple_row_reader(weight_map, shard_paths, spec):
    """``(n_rows, width, read(r0, r1))`` for a PLE table, without holding it in RAM.

    ``_load_tensor_from_shards`` calls ``get_tensor``, which materializes the whole tensor.
    That is fine for gemma-4's ~4 GB PLE and fatal for Qwen4Exp's 95.4 GiB: an earlier run
    died exactly there, and with no swap the box became unreachable rather than raising. So
    rows are read through ``get_slice``, which touches only the requested range of the
    mmap'd file, and the peak is one chunk rather than the table.

    Handles both layouts behind one interface: a single tensor (gemma-4), and N ``shard_K``
    tensors that concatenate, in index order, into the table the model builds (Qwen4Exp
    stores [320001536, 160] as 128 x [2500012, 160]).
    """
    from safetensors import safe_open

    prefix = spec['prefix']
    n_shards = spec.get('shards')
    keys = ([f"{prefix}.shard_{i}.weight" for i in range(n_shards)] if n_shards
            else [f"{prefix}.weight"])

    # (key, first_global_row, n_rows). One open per shard to read the header; safe_open is
    # a handle onto the mmap, so this does not read the payload.
    parts, total, width = [], 0, None
    handles = {}
    for key in keys:
        path = shard_paths[weight_map[key]]
        if path not in handles:
            handles[path] = safe_open(path, framework="pt")
        shape = handles[path].get_slice(key).get_shape()
        parts.append((path, key, total, shape[0]))
        total += shape[0]
        width = shape[1]

    def read(r0, r1):
        out = []
        for path, key, start, n in parts:
            lo, hi = max(r0, start), min(r1, start + n)
            if lo < hi:
                out.append(handles[path].get_slice(key)[lo - start:hi - start, :])
        if not out:
            return torch.empty(0, width)
        return out[0] if len(out) == 1 else torch.cat(out, dim=0)

    return total, width, read


def _quantize_lookup_table(spec, rows, *, device, codebook, chunk_rows=16384,
                           label="PLE embedding"):
    """Encode one row-lookup table (a PLE, or clef-flash's embedding / lm_head). ``-> (arts, avg_sqnr)``

    ``rows`` is ``(n_rows, width, read(r0, r1))`` from `_ple_row_reader`. ``codebook`` is the
    run's own, used only by a shell-coded table. Moved out of ``quantize()`` unchanged so
    several tables share it; the PLE output is byte-identical to the inline version.
    """
    use_gpu = str(device).startswith("cuda")
    ple_embed_bpw = spec['bpw']
    vocab_size_ple, embed_dim_ple, ple_read = rows
    print(f"\nQuantizing {label} ({vocab_size_ple:,}, {embed_dim_ple}) "
          f"at {ple_embed_bpw}bpw via {spec['codebook']}, "
          f"{'block-diagonal' if spec['block_diagonal'] else 'full-Hadamard'} RHT "
          f"({vocab_size_ple * embed_dim_ple * 2 / 2**30:.1f} GiB bf16) ...")
    # Rows are independent (apply_left=False) so we chunk by rows to bound
    # GPU memory: a chunk of 16k rows × 16k embed × fp32 = ~1 GB. Each
    # chunk's LDLQ calibrates its own Wscale + inv_resid_scale; we save
    # both as per-row tensors so E8RHTEmbedding applies the right scale
    # to each row at lookup (using a single chunk[0] scalar would alias
    # rows from later chunks and ~destroy embedding quality).
    ple_qidxs_chunks = []
    ple_qidxs2_chunks = []
    ple_packed_chunks = []          # trellis path
    ple_blocks_n = None
    H_id = torch.eye(embed_dim_ple, dtype=torch.float32, device=device)
    ple_sv = None  # SV is RHT-seeded identically for every chunk
    ple_su = None
    ple_wscale_per_row = torch.empty(vocab_size_ple, dtype=torch.float32)
    ple_inv_rs_per_row = torch.empty(vocab_size_ple, dtype=torch.float32)
    ple_sqnr_chunks = []
    # Which codebook decodes a gathered row, per the profile descriptor.
    #
    # 'shell': E8RHTEmbedding decodes per-row via the shell E8 lookup, so quantize with
    # a shell codebook even under --codebook e8p or trellis — the e8p path stores
    # 'Qidxs_e8p' (the shell-key assembly below KeyErrors) and the trellis path asserts
    # on the padded full-Hadamard RHT its no-padding layout forbids. Shell/relaxed runs
    # reuse the global codebook unchanged (it is already shell-decodable).
    #
    # 'trellis': only reachable with block_diagonal=True, which is what removes that
    # padding and lets the trellis layout apply to a 160-wide row.
    if spec['codebook'] == 'trellis':
        assert spec['block_diagonal'], (
            "trellis PLE requires block-diagonal RHT: the padded full-Hadamard layout "
            "is exactly what the trellis path asserts against")
        # Imported here, not at module scope: the main trellis import sits inside the
        # --codebook trellis branch of quantize(), and a shell/e8p run with a trellis PLE
        # would otherwise NameError at the end of a multi-hour quantize.
        from .trellis import TrellisCodebook
        ple_codebook = TrellisCodebook(
            variant=os.environ.get('GLQ_TRELLIS_VARIANT', '3inst'),
            K=ple_embed_bpw, device=device)
    else:
        ple_codebook = (E8ShellCodebook(device=device)
                        if (getattr(codebook, 'is_e8p', False)
                            or type(codebook).__name__ == "TrellisCodebook")
                        else codebook)
    _ple_t0 = time.perf_counter()
    for r0 in range(0, vocab_size_ple, chunk_rows):
        r1 = min(r0 + chunk_rows, vocab_size_ple)
        chunk = ple_read(r0, r1).to(device=device, dtype=torch.float32)
        if spec['codebook'] == 'trellis':
            # Row-wise: each row is its own tail-biting sequence, so a gathered row
            # decodes without touching its neighbours. Scale is genuinely per row here
            # (the shell path below calibrates per chunk and stores it per row).
            arts_chunk, hat_chunk = _quantize_ple_chunk_trellis(
                chunk, bpw=ple_embed_bpw, device=device, codebook=ple_codebook)
            ple_packed_chunks.append(arts_chunk['trellis_packed'])
            ple_wscale_per_row[r0:r1] = arts_chunk['Wscale'].float()
            if ple_sv is None:
                ple_sv = arts_chunk['SV']
                ple_blocks_n = arts_chunk['_blocks_n']
            err = (chunk - hat_chunk.to(chunk.dtype)).pow(2).sum()
            ple_sqnr_chunks.append(float(
                10 * torch.log10(chunk.pow(2).sum() / err.clamp_min(1e-30))))
            # Progress, because this step can run for many minutes and used to print
            # nothing until it finished. Viterbi is O(T) sequential per call and the
            # chunk cap shrinks B as the table widens, so cost grows roughly with
            # width^2: gemma-4's 8960-wide PLE is ~1150x the sequential work of a
            # 160-wide one. Silence there is indistinguishable from a hang.
            _done, _total = len(ple_sqnr_chunks), -(-vocab_size_ple // chunk_rows)
            _el = time.perf_counter() - _ple_t0
            print(f"    {label} chunk {_done}/{_total}  SQNR {ple_sqnr_chunks[-1]:.2f} dB  "
                  f"{_el:.0f}s elapsed  ETA {_el / _done * (_total - _done):.0f}s",
                  flush=True)
            del chunk, hat_chunk, arts_chunk
            if use_gpu:
                torch.cuda.empty_cache()
            continue
        _, arts_chunk, met_chunk = quantize_layer_e8_shell_rht(
            chunk, H_id, ple_codebook,
            bpw=ple_embed_bpw, tune_iters=0,
            apply_left=False, block_diagonal=spec['block_diagonal'])
        ple_qidxs_chunks.append(arts_chunk['Qidxs'].cpu())
        if 'Qidxs2' in arts_chunk:
            ple_qidxs2_chunks.append(arts_chunk['Qidxs2'].cpu())
        ple_wscale_per_row[r0:r1] = arts_chunk['Wscale'].cpu().float()
        ple_inv_rs_per_row[r0:r1] = (
            arts_chunk['inv_resid_scale'].cpu().float()
            if 'inv_resid_scale' in arts_chunk
            else torch.zeros(()))
        if ple_sv is None:
            ple_sv = arts_chunk['SV']
            ple_su = arts_chunk['SU']
        ple_sqnr_chunks.append(met_chunk['sqnr'])
        del chunk
        if use_gpu:
            torch.cuda.empty_cache()
    if spec['codebook'] == 'trellis':
        ple_arts = {
            'SV': ple_sv,
            # fp16: fp32 over 320M rows would add 1.19 GiB for no measured gain.
            'Wscale': ple_wscale_per_row.to(torch.float16),
            'trellis_packed': torch.cat(ple_packed_chunks, dim=0),
            # The decoder rebuilds the codebook from the tlut deterministically — no
            # kmeans at load. 3INST is lookup-free and carries none, hence the guard.
            **({'tlut': ple_codebook.cb.tlut.cpu()}
               if getattr(ple_codebook.cb, 'tlut', None) is not None else {}),
            # Block sizes the inverse RHT needs. A real tensor, not a runtime handle:
            # the save loop writes every artifact value straight into the state dict, and
            # the loader must not have to re-derive the decomposition of a non-pow2 width.
            'rht_blocks': torch.tensor(ple_blocks_n, dtype=torch.int32),
        }
    else:
        ple_arts = {
            'SV': ple_sv,
            'SU': ple_su,
            'Wscale': ple_wscale_per_row,           # [vocab] not scalar
            'Qidxs': torch.cat(ple_qidxs_chunks, dim=0),
        }
        if ple_qidxs2_chunks:
            ple_arts['Qidxs2'] = torch.cat(ple_qidxs2_chunks, dim=0)
            ple_arts['inv_resid_scale'] = ple_inv_rs_per_row  # [vocab]
    avg_chunk_sqnr = sum(ple_sqnr_chunks) / len(ple_sqnr_chunks)
    print(f"  {label} avg SQNR={avg_chunk_sqnr:.2f} dB "
          f"({len(ple_sqnr_chunks)} chunks, per-row Wscale)")
    del H_id, ple_qidxs_chunks, ple_qidxs2_chunks, ple_packed_chunks, ple_codebook
    gc.collect()
    if use_gpu:
        torch.cuda.empty_cache()
    return ple_arts, avg_chunk_sqnr


def _download_snapshot(model_id):
    """Download model and return snapshot directory path.

    If ``model_id`` is already a local directory (e.g. a checkpoint fetched
    via ``hf download --local-dir``), return it as-is instead of passing it to
    ``snapshot_download`` (which rejects non-repo-id paths).
    """
    import os
    if os.path.isdir(model_id):
        return model_id
    from huggingface_hub import snapshot_download
    return snapshot_download(model_id)


def _restore_source_layer_types(config_dict, model_name):
    """Write back the ``layer_types`` the source repo declared, before we serialize.

    ``config.json`` is written from ``save_cfg.to_dict()`` — the config as *transformers
    loaded it*, not as the source repo declared it. Usually identical; for Qwen4Exp it is
    not. transformers 5.17's ``Qwen4ExpTextConfig`` rewrites ``"full_attention"`` to
    ``"qwen_sparse_attention"`` on load whenever ``indexer_n_heads`` is set, and that name
    is internal to transformers: vLLM's Qwen4Exp accepts only ``"linear_attention"`` and
    ``"full_attention"`` and otherwise raises ``ValueError: Invalid layer_type`` during
    layer construction — before a single weight is read.

    So a checkpoint saved from the loaded config cannot be served at all, quantized or
    not; a bf16 copy saved the same way fails the same way. Measured on
    Qwen3.8-Flash-Next, whose source declares 36 ``linear_attention`` + 12
    ``full_attention``.

    Best-effort by design: this runs at the end of a multi-hour quantize, so an
    unreadable or absent source config leaves the dict alone rather than losing the run.
    """
    import json
    import os
    try:
        if os.path.isdir(model_name):
            path = os.path.join(model_name, "config.json")
        else:
            # ONE file, not ``_download_snapshot``: that fetches the whole repo, which
            # for Qwen3.8-Flash-Next is 335 GiB pulled to read a 5 MB config.
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(model_name, "config.json")
        with open(path) as f:
            raw = json.load(f)
    except Exception:  # noqa: BLE001 — never fail a finished run over a config nicety
        return
    source = raw.get("layer_types") or (raw.get("text_config") or {}).get("layer_types")
    if not source:
        return
    for holder in (config_dict, config_dict.get("text_config")):
        if not isinstance(holder, dict):
            continue
        current = holder.get("layer_types")
        # Only override a list of the same length: a different length describes a
        # different model, and copying it would mis-declare which layers hold KV.
        if current and len(current) == len(source) and list(current) != list(source):
            holder["layer_types"] = list(source)


#: The historical calibration corpus. It is the default and must stay byte-identical:
#: every published checkpoint was calibrated with it, and the `_ckpt_bytecmp.py` exactness
#: gate only means something if the default path does not move. New corpora are opt-in.
DEFAULT_CALIB_CORPUS = "wikitext"


def _calib_segments_wikitext(_tokens_needed):
    """English WikiText-2 — the shipped default, one segment."""
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    return [("wikitext-en", "\n\n".join(ds["text"]))]


def _stream_wikipedia(config, target_chars):
    """Concatenate streamed Wikipedia articles until `target_chars` is reached.

    Streaming: the German dump alone is tens of GB and the calibration set needs a few MB.
    """
    from datasets import load_dataset
    ds = load_dataset("wikimedia/wikipedia", config, split="train", streaming=True)
    parts, total = [], 0
    for row in ds:
        text = (row.get("text") or "").strip()
        if not text:
            continue
        parts.append(text)
        total += len(text) + 2
        if total >= target_chars:
            break
    return "\n\n".join(parts)


def _calib_segments_wikipedia_de_en(tokens_needed):
    """German + English Wikipedia, an equal share of the token budget each.

    For a bilingual model with fine-grained expert routing, the calibration corpus does not
    merely shift the Hessians — it decides which experts get a Hessian at all. With top-6 of
    384 routing, a monolingual corpus leaves any language-specialised expert at the identity
    fallback, which prints one line and is otherwise invisible. Both halves are requested
    with a generous character budget (~8 chars/token; German compounds run long) and the
    shortfall is raised rather than silently under-filling.
    """
    per_lang = max(1, tokens_needed // 2)
    return [("wikipedia-de", _stream_wikipedia("20231101.de", per_lang * 8)),
            ("wikipedia-en", _stream_wikipedia("20231101.en", per_lang * 8))]


_CALIB_CORPORA = {
    "wikitext": _calib_segments_wikitext,
    "wikipedia-de-en": _calib_segments_wikipedia_de_en,
}


def _load_calib_ids(corpus, tokenizer, nsamples, seqlen):
    """``(calib_ids [n, seqlen], {segment: n_chunks})``.

    A single-segment corpus takes exactly the historical path — concatenate, tokenize, slice
    the first ``nsamples * seqlen`` tokens — so `wikitext` stays byte-identical. Multiple
    segments split the chunk budget evenly and then **interleave**, so a run that is cut
    short still saw every language rather than all of the first one.
    """
    try:
        build = _CALIB_CORPORA[corpus]
    except KeyError:
        raise ValueError(
            f"unknown --calib-corpus {corpus!r}; choose from "
            f"{sorted(_CALIB_CORPORA)}") from None

    segments = build(nsamples * seqlen)

    if len(segments) == 1:
        label, text = segments[0]
        input_ids = tokenizer(text, return_tensors="pt").input_ids[0]
        n_chunks = min(nsamples, input_ids.shape[0] // seqlen)
        return input_ids[:n_chunks * seqlen].reshape(n_chunks, seqlen), {label: n_chunks}

    want = nsamples // len(segments)
    per_segment, counts = [], {}
    for label, text in segments:
        ids = tokenizer(text, return_tensors="pt").input_ids[0]
        got = min(want, ids.shape[0] // seqlen)
        if got < want:
            raise ValueError(
                f"calibration segment {label!r} yielded {got} chunks of {seqlen} tokens, "
                f"wanted {want}. Raise the character budget in the corpus builder rather "
                f"than accepting an unbalanced mix — an under-filled language is the exact "
                f"failure this corpus exists to avoid.")
        per_segment.append(ids[:got * seqlen].reshape(got, seqlen))
        counts[label] = got

    interleaved = torch.stack(
        [per_segment[s][i] for i in range(want) for s in range(len(per_segment))])
    return interleaved, counts


def _report_expert_routing(token_counts, expert_modules, emit=None):
    """One line per MoE container: how many calibration token-rows each expert really saw.

    A routed expert's Hessian is only as good as its slice of the corpus, and with top-k of
    several hundred experts that slice is thin. Kolibri-1's top-6 of 384 gives each expert
    ~1.6% of the tokens, so the house `nsamples 128 / seqlen 2048` leaves ~4096 rows against
    a 2560-wide Hessian: 1.6x over-determined *on average*, with the tail of any
    language-specialised expert below that. An expert that sees nothing at all falls back to
    an identity Hessian — plain nearest-neighbour, no error feedback.

    None of this was observable before. The identity-fallback notice is printed per expert
    *before* quantizing, which reads like progress rather than a warning, and nothing
    reported the distribution — so a corpus that starved a whole family of experts looked
    exactly like a healthy run. Reported rather than enforced: what counts as too thin
    depends on the model, and a hard floor here would block legitimate runs.
    """
    if not token_counts:
        return
    emit = emit or (lambda line: print(line))
    for name, emod in expert_modules:
        counts = sorted(v for (mn, _e), v in token_counts.items() if mn == name)
        if not counts:
            continue
        # The first projection's Hessian width, whichever projection the container has:
        # `gate_up_proj` when the experts are gated, `up_proj` when they are not (NemotronH).
        # Reading `gate_up_proj` unconditionally is an AttributeError on a non-gated
        # container, and this runs on every stacked-expert layer AFTER calibration — so it
        # would crash the run with that layer's Hessians already computed and discarded.
        first = getattr(emod, 'gate_up_proj', None)
        if first is None:
            first = emod.up_proj
        width = first.shape[-1]
        zeros = sum(1 for c in counts if c == 0)
        median = counts[len(counts) // 2]
        p01 = counts[max(0, len(counts) // 100)]
        emit(f"  {name}: routed rows/expert over {len(counts)} experts — "
             f"min {counts[0]}, p1 {p01}, median {median}, max {counts[-1]}; "
             f"median/width {median / width:.2f}x (Hessian is {width} wide)"
             + (f"; {zeros} expert(s) saw NOTHING -> identity Hessian" if zeros else ""))
        if median < width:
            emit(f"    note: the median expert is under-determined "
                 f"({median} rows < {width}); consider a larger --nsamples or a corpus "
                 f"that matches this model's languages")


def _copy_generation_config(model_name: str, output_dir: str) -> bool:
    """Copy the source model's generation_config.json into the output, byte for byte.

    The file carries the model's stop tokens and recommended sampling. Without it, vLLM and
    transformers fall back to config.json's `eos_token_id` and their own sampling defaults.
    gemma-4 then misses stop id 50 (`<|tool_response>`): in glq-code it wrote its own tool
    result instead of waiting for the real one. 41 of 47 published GLQ repos shipped without
    the file until it was backfilled from each base model (2026-11-14).

    Copied unchanged, not re-serialized through GenerationConfig, so it matches the base
    model's file. Some models have none, so its absence is a note, not an error. This runs
    after the weights are saved, so a failed download warns instead of raising: the run's
    output is already complete and only this file needs adding by hand.
    """
    import shutil
    dst = os.path.join(output_dir, "generation_config.json")
    if os.path.isdir(model_name):
        src = os.path.join(model_name, "generation_config.json")
        if not os.path.isfile(src):
            print(f"  no generation_config.json in {model_name}; none written")
            return False
    else:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import EntryNotFoundError
        try:
            src = hf_hub_download(model_name, "generation_config.json")
        except EntryNotFoundError:
            print(f"  {model_name} has no generation_config.json; none written")
            return False
        except Exception as e:  # noqa: BLE001 - the weights are saved; do not lose the run
            print(f"  WARNING: could not fetch generation_config.json from {model_name} "
                  f"({type(e).__name__}: {e}). Without it the checkpoint uses vLLM's default "
                  f"stop tokens and sampling; copy the file from {model_name} before uploading.")
            return False
    shutil.copyfile(src, dst)
    print(f"  copied generation_config.json from {model_name}")
    return True


#: Top-level files a licence may require every derivative to carry. Matched
#: case-sensitively, the way the Hub stores them.
_LICENSE_FILE_PATTERNS = ("LICENSE*", "LICENCE*", "NOTICE*")


def _copy_license_files(model_name: str, output_dir: str) -> list[str]:
    """Copy the source repo's licence files into the output, byte for byte. ``-> names``.

    Some licences require it: the LFM Open License v1.0 (LiquidAI/LFM2-*) asks that a copy
    travel with any redistributed derivative, and its card's ``license_link: LICENSE`` is a
    relative link that resolves only when the file sits in the same repo. The model card
    inherits the base's licence fields, so without the file a published card links nowhere.

    Top level only (a ``docs/LICENSE`` belongs to something else), copied unchanged. Same
    failure policy as :func:`_copy_generation_config`: absence is a note, and a failed
    listing or download warns rather than raising, because the weights are already saved.
    """
    import fnmatch
    import shutil

    def _wanted(names):
        return sorted(n for n in names
                      if "/" not in n
                      and any(fnmatch.fnmatchcase(n, p) for p in _LICENSE_FILE_PATTERNS))

    copied = []
    try:
        if os.path.isdir(model_name):
            for name in _wanted(os.listdir(model_name)):
                src = os.path.join(model_name, name)
                if os.path.isfile(src):
                    shutil.copyfile(src, os.path.join(output_dir, name))
                    copied.append(name)
        else:
            from huggingface_hub import HfApi, hf_hub_download
            for name in _wanted(HfApi().list_repo_files(model_name)):
                shutil.copyfile(hf_hub_download(model_name, name),
                                os.path.join(output_dir, name))
                copied.append(name)
    except Exception as e:  # noqa: BLE001 - the weights are saved; do not lose the run
        print(f"  WARNING: could not copy the licence files from {model_name} "
              f"({type(e).__name__}: {e}). If its licence requires a copy with every "
              f"derivative, add it from {model_name} before uploading.")
        return copied
    if copied:
        print(f"  copied {', '.join(copied)} from {model_name}")
    else:
        print(f"  no LICENSE/NOTICE file in {model_name}; none written")
    return copied


def quantize(
    model_name: str,
    output_dir: str,
    bpw=2,
    min_bpw: int = None,
    max_bpw: int = None,
    tune_iters: int = 0,
    nsamples: int = 128,
    seqlen: int = 2048,
    device: str = "cuda",
    dtype=torch.bfloat16,
    trust_remote_code: bool = False,
    streaming: bool = False,
    workers: int = 0,
    codebook_size: int = None,
    codebook_type: str = "e8_shell",
    resume: bool = False,
    resume_bucket: str = None,
    resume_prefix: str = None,
    mtp_bpw: int = None,
    calib_corpus: str = DEFAULT_CALIB_CORPUS,
    expert_devices: str = None,
    embed_bpw: int = None,
    lm_head_bpw: int = None,
):
    """
    Quantize a HuggingFace model with GLQ and save to output_dir.

    Args:
        model_name: HF model ID or local path
        output_dir: where to save quantized model
        bpw: bits per weight. int (2,3,4) for uniform, float (e.g. 2.5)
            for mixed-precision auto-allocation, or dict for explicit
            per-layer assignment {layer_prefix: bpw}.
        tune_iters: LDLQ refinement passes
        nsamples: calibration samples from WikiText-2
        seqlen: calibration sequence length
        device: 'cuda' or 'cpu'
        dtype: model dtype for loading
        trust_remote_code: allow custom model code from HF Hub
        streaming: load weights from safetensors one layer at a time
            (required for models that exceed system RAM)
        workers: parallel workers for CPU quantization
            (0=auto, 1=sequential, ignored on GPU)
        mtp_bpw: quantize the multi-token-prediction draft head at this bpw, or 0 to
            match the model's own. None (default) leaves it as it is. Opt-in because it
            changes the output of a checkpoint that has such a head, and the flag is
            what carries that into the resume run key. See `quantize_mtp_head`.
        expert_devices: quantize each MoE layer's routed experts on several identical
            GPUs: ``"auto"`` (every visible card of the main device's model) or a list such
            as ``"cuda:0,cuda:1"``. None (default) keeps them on ``device``. Trellis only;
            the checkpoint is byte-identical either way, so the resume run key ignores it.
            ``GLQ_QUANT_EXPERT_WORKERS`` is then per device. See `_resolve_expert_devices`.
        embed_bpw, lm_head_bpw: code the token embedding / ``lm_head`` as GLQ row-lookup
            tables at this bpw (trellis, 2-8). None (default) leaves them bf16. Only for a
            model that reads lm_head row by row (its source has ``joint_head_config.json``,
            as Cloudflare/clef-flash does), and streaming only. See `lookup_table_specs`.
    """
    from transformers import AutoConfig, AutoModelForCausalLM

    os.makedirs(output_dir, exist_ok=True)

    # Parse bpw: int (uniform), float (mixed-precision target), or dict (explicit)
    # Mixed-precision is triggered by: fractional bpw, explicit map, or min/max range
    has_range = (min_bpw is not None or max_bpw is not None)
    if isinstance(bpw, dict):
        bpw_map = bpw
        mixed_precision = True
        avg_target = None
        print(f"GLQ Quantization: {model_name} -> {output_dir}")
        print(f"  mixed-precision (explicit map), tune_iters={tune_iters}, nsamples={nsamples}")
    elif has_range or (isinstance(bpw, float) and not float(bpw).is_integer()):
        avg_target = float(bpw)
        min_bpw = min_bpw if min_bpw is not None else 2
        max_bpw = max_bpw if max_bpw is not None else 4
        mixed_precision = True
        bpw_map = None  # will be computed after profiling pass
        print(f"GLQ Quantization: {model_name} -> {output_dir}")
        print(f"  target avg bpw={avg_target}, range [{min_bpw}, {max_bpw}], "
              f"tune_iters={tune_iters}, nsamples={nsamples}")
    else:
        bpw = int(bpw)
        mixed_precision = False
        bpw_map = None
        avg_target = None
        print(f"GLQ Quantization: {model_name} -> {output_dir}")
        print(f"  bpw={bpw}, tune_iters={tune_iters}, nsamples={nsamples}")

    # The trellis carries its rate in its codebook objects (``TrellisCodebook.K`` per stage).
    # A uniform run builds them once; a per-layer map hands each sublayer the stages of its
    # own rate (`trellis_stage_codebooks`), so the packing (16*K columns per stage) is the
    # map's rate and config.json's ``layer_bpw`` is read back off it. Trellis has no
    # allocator, so a fractional or ranged target is refused; a map is checked here, before
    # any model is loaded.
    if codebook_type == "trellis":
        _reject_mixed_trellis(codebook_type=codebook_type, mixed_precision=mixed_precision,
                              bpw=bpw, bpw_map=bpw_map, has_range=has_range)
        if bpw_map is not None:
            from .trellis_recipe import trellis_rvq_recipe as _recipe
            bpw = bpw_map = validate_trellis_bpw_map(bpw_map)
            if (default_trellis_variant() != "3inst"
                    and len({tuple(_recipe(v)) for v in bpw_map.values()}) > 1):
                raise ValueError(
                    f"a mixed trellis map needs the 3inst variant (GLQ_TRELLIS_VARIANT is "
                    f"{default_trellis_variant()!r}): its codebooks are a function of K alone, "
                    "while each HYB codebook fits its own tlut")
        # 2-4 is a single native-rate trellis; 5-8 stacks a K=4 primary with a
        # K=(bpw-4) residual (``trellis_rvq_recipe``). Every stage stays at R<=4 because
        # the CUDA kernel packs each decode chunk into a uint32 of width 8*R, so a native
        # K>=5 has no kernel at all. Beyond 8 there is no recipe.
        elif not 2 <= bpw <= 8:
            raise ValueError(
                f"trellis codebook supports bpw 2-8, got {bpw} (2-4 native, 5-8 RVQ "
                "stacked as 4+(bpw-4))."
            )

    if nsamples < 64:
        import warnings
        warnings.warn(
            f"nsamples={nsamples} is low — Hessian estimates may be noisy, "
            f"degrading quantization quality. Use nsamples>=128 for best results.",
            UserWarning,
        )
    if streaming:
        print(f"  streaming=True (layer-by-layer safetensors loading)")
    # Before the download and the layer loop: a refusal here costs seconds, not a run.
    _check_table_flags(embed_bpw, lm_head_bpw, streaming)
    lookup_specs = []
    expert_devices = _resolve_expert_devices(expert_devices, device, codebook_type)

    # ---- Load config and detect profile ----
    cfg = AutoConfig.from_pretrained(
        model_name, trust_remote_code=trust_remote_code)
    profile = _detect_profile(cfg)
    arch = cfg.architectures[0] if cfg.architectures else ""
    # An FP8 source's tile size (Kolibri-1.1: 128x128), for `_load_layer_state`.
    fp8_block = _fp8_block_size(cfg)

    # Apply config fixups (e.g. NemotronH needs _attn_implementation="eager")
    if profile.get('forward_kwargs') == 'nemotron_h':
        cfg._attn_implementation = "eager"

    tokenizer = _load_tokenizer(model_name, profile, trust_remote_code)

    # ---- Load model or prepare streaming ----
    print(f"\nLoading model ...")
    t0 = time.perf_counter()

    model = None
    text_model = None
    weight_map = None
    shard_paths = None
    BlockClass = None
    keep_fp32 = ()      # streaming: the profile's fp32-strict names plus transformers'
    _rotary_cls = None  # generic-streaming rotary class (built off-meta in the rotary section)
    is_mistral3 = "Mistral3" in arch  # Mistral3ForConditionalGeneration (multimodal 24B)
    # Pure-text Ministral3 (123B Devstral-2) uses its own LM class but the same
    # Ministral3RotaryEmbedding as the multimodal variant. Careful: "Mistral3"
    # is NOT a substring of "Ministral3" (the latter has an extra 'n').
    is_ministral3_text = arch == "Ministral3ForCausalLM"
    # Gemma 4 is multimodal (Gemma4ForConditionalGeneration, and the newer
    # Gemma4UnifiedForConditionalGeneration used by gemma-4-12B-it). The
    # language decoder lives at `model.language_model` and saved keys are
    # prefixed `model.language_model.layers.…`. We quantize the text decoder
    # only. Both share the same module layout; the only differences the
    # streaming path cares about are the model + rotary class names.
    is_gemma4 = "Gemma4" in arch and "ForConditionalGeneration" in arch
    # Any multimodal wrapper whose decoder sits under model.language_model. Mistral3 and
    # Gemma-4 keep their bespoke meta-instantiation branches below (they name the class
    # directly); newer archs opt in via the profile and take the generic path.
    is_mm_text = _is_multimodal_text(arch, profile)
    _require_streaming_for_wrapper(arch, profile, streaming)
    is_gemma4_unified = "Gemma4Unified" in arch

    if streaming:
        # Streaming mode: don't load model into RAM. Instead, instantiate
        # on meta device to discover the block class, then load weights
        # one layer at a time from safetensors.
        if is_mistral3:
            from transformers import Mistral3ForConditionalGeneration
            with torch.device("meta"):
                _model = Mistral3ForConditionalGeneration(cfg)
            _text = _model.model.language_model
            _layers = get_decoder_layers(_text, profile)
            sd_prefix = "language_model.model.layers"
        elif is_gemma4:
            import transformers as _tf
            # arch is 'Gemma4ForConditionalGeneration' or
            # 'Gemma4UnifiedForConditionalGeneration' — both are exported at the
            # transformers top level and both expose model.language_model.
            gemma_cls = getattr(_tf, arch)
            with torch.device("meta"):
                _model = gemma_cls(cfg)
            _text = _model.model.language_model
            _layers = list(_text.layers)
            sd_prefix = "model.language_model.layers"
        else:
            with torch.device("meta"):
                _model = _meta_model_from_config(
                    cfg, trust_remote_code=trust_remote_code, dtype=dtype,
                    multimodal=is_mm_text)
            if profile.get('layers_attr'):
                _layers = _resolve_attr(_model, profile['layers_attr'])
            else:
                _layers = get_decoder_layers(_model, profile)
            # Capture the rotary class so the calibration forward can build a real
            # (off-meta) rotary later — attentions that hard-unpack position_embeddings
            # (sarvam_moe) require it, and transformers 5.x Llama attention needs it at all.
            _rotary_cls = _discover_rotary_cls(_model, profile)
        BlockClass = type(_layers[0])
        n_layers = len(_layers)
        # Here, not after the download: the meta model is the first and cheapest place the
        # real expert layout is visible, and the alternative is a 232 GiB pull followed by a
        # run that skips 90% of the weights without saying so.
        _require_supported_expert_layout(_layers, arch, profile)
        # Read off the meta model while it exists: the installed transformers' strict-fp32
        # set joins the profile's own (see `_keep_fp32_names`).
        keep_fp32 = _keep_fp32_names(profile, _model)
        del _model, _layers

        # Download model (if needed) and build weight map
        model_dir = _download_snapshot(model_name)
        idx_path = os.path.join(model_dir, "model.safetensors.index.json")
        single_path = os.path.join(model_dir, "model.safetensors")
        if os.path.exists(idx_path):
            with open(idx_path) as f:
                index = json.load(f)
            weight_map = index["weight_map"]
            shard_files = sorted(set(weight_map.values()))
            shard_paths = {s: os.path.join(model_dir, s) for s in shard_files}
        elif os.path.exists(single_path):
            from safetensors import safe_open
            with safe_open(single_path, framework="pt") as sf:
                weight_map = {k: "model.safetensors" for k in sf.keys()}
            shard_paths = {"model.safetensors": single_path}
        else:
            raise FileNotFoundError(f"No safetensors found in {model_dir}")
        print(f"  Streaming from {model_dir} ({len(weight_map)} tensors)")
    else:
        # Standard mode: load full model to CPU
        if "Mistral3" in arch:
            from transformers import Mistral3ForConditionalGeneration
            model = Mistral3ForConditionalGeneration.from_pretrained(
                model_name, dtype=dtype, device_map="cpu",
                low_cpu_mem_usage=True,
                trust_remote_code=trust_remote_code,
            )
            text_model = model.model.language_model
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_name, dtype=dtype, device_map="cpu",
                low_cpu_mem_usage=True,
                trust_remote_code=trust_remote_code,
            )
            text_model = model
        _refuse_fp8_parameters(text_model)

        n_params_f = sum(p.numel() for p in text_model.parameters()) / 1e9
        print(f"  {n_params_f:.2f}B params in {time.perf_counter() - t0:.1f}s")

    # ---- Calibration data ----
    print(f"\nLoading calibration data ({calib_corpus}) ...")
    calib_ids, calib_counts = _load_calib_ids(
        calib_corpus, tokenizer, nsamples, seqlen)
    n_chunks = calib_ids.shape[0]
    print(f"  {n_chunks} sequences of length {seqlen}")
    if len(calib_counts) > 1:
        print("  " + ", ".join(f"{k}: {v}" for k, v in calib_counts.items()))

    # ---- Build codebook ----
    print(f"\nBuilding {codebook_type} codebook ...")
    if codebook_type == "e8_relaxed":
        from .codebook_relaxed import E8RelaxedCodebook
        codebook = E8RelaxedCodebook(device=device, target_size=codebook_size)
    elif codebook_type == "e8p":
        from .codebook_e8p import E8PCodebook
        codebook = E8PCodebook(device=device)         # QuIP# padded-D̂8, TC-GEMV decode (2-8 bpw RVQ)
    elif codebook_type == "trellis":
        from .trellis import TrellisCodebook, trellis_rvq_recipe  # QTIP TCQ — dim-256 trellis
        _variant = default_trellis_variant()
        # The guard above leaves a uniform int or a validated map of ints here. 2-4 is one
        # native-rate codebook (the shipped, byte-identical path); 5-8 stacks [K=4, K=bpw-4].
        # The residual stage rides on the PRIMARY codebook as `.rvq_stages` rather than
        # replacing `codebook` with a list, so every `is_trellis` / `codebook.K` duck-type
        # in this driver keeps working untouched. A map's run is built for its highest
        # rate; each sublayer then takes its own rate's stages from `trellis_stage_codebooks`
        # (3inst codebooks are a function of K alone, so which rate the run holds is moot).
        _run_rate = max(bpw_map.values()) if bpw_map is not None else int(bpw)
        _cbs = [TrellisCodebook(variant=_variant, K=_k, device=device)
                for _k in trellis_rvq_recipe(_run_rate)]
        codebook = _cbs[0]
        codebook.rvq_stages = _cbs
    else:
        codebook = E8ShellCodebook(device=device, target_size=codebook_size)
    # a per-layer trellis map: each sublayer is encoded at its own rate's stages
    trellis_map = codebook_type == "trellis" and bpw_map is not None
    # One codebook per expert device: each card needs its own Viterbi graphs and lock, and
    # the main device keeps the original.
    expert_codebooks = {}
    for _d in expert_devices:
        if _same_card(_d, device):
            expert_codebooks[_d] = codebook
        else:
            from .trellis import replicate_trellis_codebook
            expert_codebooks[_d] = replicate_trellis_codebook(codebook, _d)

    # ---- Setup for layer-by-layer quantization ----
    use_gpu = str(device).startswith("cuda")
    # Mistral3 / Gemma4 streaming overrides sd_prefix in the streaming block above
    if not (streaming and (is_mistral3 or is_gemma4)):
        sd_prefix = profile['sd_prefix']
    rotary_emb = None

    if streaming:
        # Load embedding from safetensors. Auto-detect the checkpoint key layout
        # from the weight_map instead of pinning a transformers version:
        # transformers <5.10 saved the Mistral3 text decoder under
        # ``language_model.model.*``; >=5.10 (and gemma4) use
        # ``model.language_model.*``. Deriving embed_key + sd_prefix from the
        # actual keys keeps streaming robust across both layouts.
        if is_mm_text:
            # Target the LANGUAGE-MODEL decoder layers specifically. Multimodal
            # Gemma-4 / Mistral3 also expose ``*_tower.layers.0.*`` (vision AND
            # audio encoders), so matching a bare ``.layers.0.`` would pick a
            # tower prefix (e.g. ``model.audio_tower.layers``) and quantize the
            # wrong stack. The text decoder key always contains "language_model"
            # (``model.language_model.layers.*`` on tf>=5.10, ``language_model.
            # model.layers.*`` on tf<5.10), so key on that — and exclude the MTP
            # head, which is a second such stack. See `_streaming_wrapper_keys`.
            _mm_embed, _derived = _streaming_wrapper_keys(weight_map, is_gemma4=is_gemma4)
            if _derived:
                sd_prefix = _derived
            embed_key = _streaming_embed_key(weight_map, profile, derived=_mm_embed)
        else:
            embed_key = _streaming_embed_key(weight_map, profile)
        # The joint-head check needs the downloaded snapshot, so this is the first place
        # it can run; still long before the layer loop.
        lookup_specs = lookup_table_specs(
            weight_map, model_dir, embed_key=embed_key, embed_bpw=embed_bpw,
            lm_head_bpw=lm_head_bpw, ple_spec=_ple_embed_spec(arch, profile, cfg))
        for _ls in lookup_specs:
            print(f"  lookup table: {_ls['prefix']} at {_ls['bpw']} bpw "
                  f"({_ls['codebook']}, after the layer loop)")
        embed_weight = _load_tensor_from_shards(weight_map, shard_paths, embed_key)
        vocab_size = embed_weight.shape[0]
        hidden_size = embed_weight.shape[1]
        embed = nn.Embedding(vocab_size, hidden_size, _weight=embed_weight)
        if use_gpu:
            embed.to(device)

        # Create rotary embedding for streaming mode
        if is_mistral3 or is_ministral3_text:
            # Mistral3ForConditionalGeneration exposes its text config under
            # cfg.text_config; Ministral3ForCausalLM (text-only) uses cfg directly.
            text_cfg = cfg.text_config if is_mistral3 else cfg
            from transformers.models.ministral3.modeling_ministral3 import Ministral3RotaryEmbedding
            rotary_emb = Ministral3RotaryEmbedding(config=text_cfg)
            if use_gpu:
                rotary_emb.to(device)
        elif is_gemma4:
            # Gemma4 text decoder needs a Gemma4-specific rotary embedding
            # (per-layer sliding/full type). The unified variant ships its own
            # copy under modeling_gemma4_unified.
            if is_gemma4_unified:
                from transformers.models.gemma4_unified.modeling_gemma4_unified import (
                    Gemma4UnifiedTextRotaryEmbedding as _GemmaRotary)
            else:
                from transformers.models.gemma4.modeling_gemma4 import (
                    Gemma4TextRotaryEmbedding as _GemmaRotary)
            rotary_emb = _GemmaRotary(config=cfg.text_config)
            if use_gpu:
                rotary_emb.to(device)
        elif _rotary_cls is not None:
            # Generic custom arch (e.g. sarvam_moe): build the rotary off-meta
            # from the class captured during meta discovery, so the calibration
            # forward can pass position_embeddings to attentions that require them
            # (sarvam attention hard-unpacks `cos, sin = position_embeddings`).
            rotary_emb = _rotary_cls(config=_text_config(cfg, is_mm_text))
            if use_gpu:
                rotary_emb.to(device)
    else:
        decoder_layers = get_decoder_layers(text_model, profile)
        embed = get_embed(text_model, profile)
        rotary_emb = get_rotary_emb(text_model, profile)
        n_layers = len(decoder_layers)
        # The same refusal as the streaming branch. Later here than there — this path has
        # already loaded the weights to CPU, and there is no earlier point at which the real
        # module tree exists — but a gate on one of two paths is a gate that the next person
        # routes around by dropping a flag.
        _require_supported_expert_layout(decoder_layers, arch, profile)
        if use_gpu:
            embed.to(device)
            if rotary_emb is not None:
                rotary_emb.to(device)

    # Embed calibration data
    print(f"\nEmbedding calibration data ...")
    hidden_states = []
    with torch.no_grad():
        for i in range(calib_ids.shape[0]):
            hidden_states.append(embed(calib_ids[i:i+1].to(device)))
    # Match the calibration activations to the compute dtype: streaming loads
    # the raw embedding (fp32 for fp32-stored checkpoints like sarvam_moe) while
    # the decoder layers are cast to `dtype` — without this the first layer's
    # matmul hits a float-vs-bf16 dtype mismatch. No-op for bf16/fp16 models.
    hidden_states = torch.cat(hidden_states, dim=0).to(dtype)
    # Architectures with parallel residual streams (Qwen4Exp's hyper-connections) expect
    # hc_count * hidden_size into the first block; no-op everywhere else.
    hidden_states = _apply_hc_expansion(hidden_states, cfg)

    # ---- Gemma-4 Per-Layer Embedding (PLE) precomputation ----
    # E2B / E4B have hidden_size_per_layer_input > 0 and feed each decoder
    # layer a per-layer slice of an embedding tensor that depends on
    # input_ids and inputs_embeds. The 31B variant has it set to 0 so this
    # block is a no-op there. We compute the full
    # [n_samples, T, num_layers, ple_dim] tensor once and slice per-layer in
    # _build_forward_kwargs.
    per_layer_inputs = None
    if is_gemma4 and getattr(cfg.text_config, "hidden_size_per_layer_input", 0) > 0:
        from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
        text_cfg = cfg.text_config
        ple_dim = text_cfg.hidden_size_per_layer_input
        n_layers_cfg = text_cfg.num_hidden_layers
        # Load the three top-of-language_model PLE submodules from safetensors.
        ptl_w = _load_tensor_from_shards(
            weight_map, shard_paths,
            "model.language_model.embed_tokens_per_layer.weight")
        # Gemma4TextScaledWordEmbedding multiplies by sqrt(embed_dim) on lookup.
        # The weight dim is num_layers * ple_dim.
        embed_per_layer = nn.Embedding(
            ptl_w.shape[0], ptl_w.shape[1], _weight=ptl_w).to(device)
        embed_per_layer_scale = ple_dim ** 0.5

        proj_w = _load_tensor_from_shards(
            weight_map, shard_paths,
            "model.language_model.per_layer_model_projection.weight")
        per_layer_proj = nn.Linear(
            proj_w.shape[1], proj_w.shape[0], bias=False).to(device)
        per_layer_proj.weight.data = proj_w.to(device)

        norm_w = _load_tensor_from_shards(
            weight_map, shard_paths,
            "model.language_model.per_layer_projection_norm.weight")
        per_layer_norm = Gemma4RMSNorm(ple_dim, eps=text_cfg.rms_norm_eps).to(device)
        per_layer_norm.weight.data = norm_w.to(device)

        # Per modeling_gemma4: scales used to combine token-identity + context.
        proj_scale = text_cfg.hidden_size ** -0.5  # 1/sqrt(hidden_size)
        input_scale = 2.0 ** -0.5  # 1/sqrt(2) — half of (token + context)

        per_layer_inputs_chunks = []
        with torch.no_grad():
            for i in range(calib_ids.shape[0]):
                ids = calib_ids[i:i+1].to(device)
                emb_in = hidden_states[i:i+1]
                # token-identity component
                ple_token = embed_per_layer(ids) * embed_per_layer_scale
                ple_token = ple_token.reshape(
                    *ids.shape, n_layers_cfg, ple_dim)
                # context component (depends on inputs_embeds)
                ple_ctx = per_layer_proj(emb_in) * proj_scale
                ple_ctx = ple_ctx.reshape(
                    *emb_in.shape[:-1], n_layers_cfg, ple_dim)
                ple_ctx = per_layer_norm(ple_ctx)
                ple = (ple_ctx + ple_token) * input_scale
                per_layer_inputs_chunks.append(ple)
        per_layer_inputs = torch.cat(per_layer_inputs_chunks, dim=0)
        print(f"  PLE precomputed: {tuple(per_layer_inputs.shape)} "
              f"(n_samples × T × num_layers × ple_dim)")
        del embed_per_layer, per_layer_proj, per_layer_norm, ptl_w, proj_w, norm_w
        gc.collect()
        if use_gpu:
            torch.cuda.empty_cache()

    # ---- Gemma-4 KV-sharing cache ----
    # E2B / E4B have num_kv_shared_layers > 0: layers from
    # first_kv_shared_layer_idx onward are READERS that look up K/V from an
    # earlier same-type PRODUCER layer via shared_kv_states[producer_idx].
    # We populate this cache during each producer layer's post-quantization
    # propagation forward, then replay into reader-layer forwards.
    shared_kv_cache = None
    producer_layer_indices = set()
    if is_gemma4 and getattr(cfg.text_config, "num_kv_shared_layers", 0) > 0:
        text_cfg = cfg.text_config
        first_kv_shared = text_cfg.num_hidden_layers - text_cfg.num_kv_shared_layers
        # Producers' kv_shared_layer_index is the most recent earlier same-type
        # layer. Replicate Gemma4TextAttention.__init__ logic to find them.
        for reader_idx in range(first_kv_shared, text_cfg.num_hidden_layers):
            prev_layers = text_cfg.layer_types[:reader_idx]
            if not prev_layers:
                continue
            same_type = text_cfg.layer_types[reader_idx]
            # last index of same_type in prev_layers
            try:
                producer_idx = (len(prev_layers) - 1
                                - prev_layers[::-1].index(same_type))
            except ValueError:
                continue
            producer_layer_indices.add(producer_idx)
        shared_kv_cache = {}  # {producer_idx: list[(K, V) per sample]}
        print(f"  KV-sharing: {len(producer_layer_indices)} producer layers, "
              f"{text_cfg.num_kv_shared_layers} reader layers")

    # Kolibri-1.1's shared K/V and index pool (`_KvSourceAndPoolState`); None elsewhere.
    xlayer = _make_cross_layer_state(profile, cfg)
    if xlayer is not None:
        print(f"  cross-layer state: K/V of layers {sorted(xlayer.stores)} shared, "
              f"index pool reset at layers {sorted(xlayer.index_layers)}")

    if streaming:
        del embed, embed_weight
        gc.collect()
        if use_gpu:
            torch.cuda.empty_cache()

    # ---- resume store ------------------------------------------------------
    # Checkpoint each layer as it completes so a spot reclaim costs one layer, not the
    # whole run. run_key covers everything that changes the output, so a manifest from a
    # different config is refused rather than silently blended into this checkpoint.
    resume_store = None
    if resume:
        from . import resume as _resume
        from . import __version__ as _glq_version
        run_key = _resume.compute_run_key(
            model=model_name, codebook=codebook_type, bpw=bpw, nsamples=nsamples,
            seqlen=seqlen, variant=default_trellis_variant(),
            sd_prefix=sd_prefix, version=_glq_version,
            bpw_map=bpw_map if isinstance(bpw_map, dict) else None,
            mtp_bpw=None if mtp_bpw is None else resolve_mtp_bpw(mtp_bpw, bpw),
            calib_corpus=calib_corpus)
        resume_store = _resume.ResumeStore(
            local_dir=os.path.join(output_dir, "_resume"), run_key=run_key,
            bucket=resume_bucket or os.environ.get("GLQ_RESUME_BUCKET") or None,
            prefix=resume_prefix or f"{os.path.basename(output_dir)}/{run_key}")
        # Printed because it is the only way to tell whether a prepared store will be
        # accepted: the key hashes model/codebook/bpw/nsamples/seqlen/variant AND the glq
        # version, and a mismatch is refused rather than blended. `python -m glq.resume`
        # reports the key it derived, so the two can be compared before the run commits.
        print(f"  resume run_key = {run_key}")
        _done = resume_store.completed_layers()
        _start = resume_store.next_layer()
        print(f"  resume: {len(_done)} layer(s) checkpointed, replaying to layer {_start}"
              if _done else "  resume: no prior checkpoint, starting fresh")

    all_artifacts = {}  # layer_name -> {Qidxs, SU, SV, Wscale}
    all_sqnr = []
    all_proxy_losses = {}  # layer_prefix -> proxy_loss (for sensitivity profiling)
    # layer_prefix -> full per-matrix metrics. Previously only avg SQNR survived a run
    # (quantize_config.json) and proxy_loss was kept in memory purely to drive mixed-bpw
    # allocation — so "which layers does 2 bpw actually hurt?" could not be answered
    # afterwards without re-quantizing. Written to layer_metrics.json; costs a few KB and
    # does not touch any weight tensor, so checkpoints stay byte-identical.
    all_layer_metrics = {}
    # Gemma-4 MoE: original stacked expert tensors (experts.gate_up_proj /
    # experts.down_proj) are replaced by per-expert GLQ artifacts, so they must
    # NOT be re-streamed verbatim into the saved checkpoint (would double size +
    # confuse the loader). Full source keys collected here are skipped at save.
    dropped_stacked_keys: set[str] = set()
    t_start = time.perf_counter()

    # ---- Set up parallel worker pool for CPU quantization ----
    pool = None
    if not use_gpu and workers != 1:
        import multiprocessing
        n_workers = workers if workers > 0 else min(os.cpu_count() or 1, 16)
        n_threads = max(1, (os.cpu_count() or 1) // n_workers)
        pool = ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=multiprocessing.get_context('spawn'),
            initializer=_init_worker,
            initargs=(codebook.codebook.cpu(), codebook.opt_scale,
                      codebook.resid_scale, n_threads),
        )
        print(f"  Using {n_workers} parallel workers for CPU quantization")

    def _forward_calibration(layer, hidden_states, layer_idx):
        """Push the calibration batch through ``layer`` and return the new activations.

        Defined once and used by BOTH the main loop and resume-replay. Two copies would
        drift, and the symptom would be a resumed run quantizing later layers against
        subtly different activations — with nothing raising. Also repopulates
        ``shared_kv_cache`` for Gemma-4 producer layers, which is why replay gets that
        state back for free.
        """
        new_hidden = []
        is_producer = (shared_kv_cache is not None
                       and layer_idx in producer_layer_indices)
        if is_producer and layer_idx not in shared_kv_cache:
            shared_kv_cache[layer_idx] = []
        with torch.no_grad():
            for i in range(hidden_states.shape[0]):
                h = hidden_states[i:i+1]
                kwargs = _build_forward_kwargs(
                    profile, h, rotary_emb, layer_idx=layer_idx, cfg=cfg,
                    per_layer_inputs=per_layer_inputs, sample_idx=i,
                    shared_kv_cache=shared_kv_cache, calib_ids=calib_ids, xlayer=xlayer)
                new_hidden.append(_calibration_layer_forward(
                    layer, h, kwargs, xlayer, layer_idx, i))
                # Capture K/V from a producer layer's post-quantization forward.
                # transformers >=5.10 Gemma4TextAttention writes
                # ``shared_kv_states[self.layer_type] = (K, V)`` for non-reader layers
                # (store_full_length_kv), so the dict we passed in now holds that entry.
                # Move to CPU to bound GPU memory.
                if is_producer:
                    producer_type = cfg.text_config.layer_types[layer_idx]
                    if producer_type in kwargs['shared_kv_states']:
                        K, V = kwargs['shared_kv_states'][producer_type]
                        shared_kv_cache[layer_idx].append((K.cpu(), V.cpu()))
        return torch.cat(new_hidden, dim=0)

    for layer_idx in range(n_layers):
        t_layer = time.perf_counter()
        print(f"\n--- Layer {layer_idx}/{n_layers-1} ---")
        _prefixes_before = set(all_artifacts)

        if streaming:
            layer_state = _load_layer_state(
                weight_map, shard_paths, layer_idx, sd_prefix, fp8_block_size=fp8_block)
            layer_cfg = _text_config(cfg, is_mm_text)
            # Construct on meta: `BlockClass(...)` allocates every parameter eagerly at the
            # default dtype, and Qwen4Exp's PLE n-gram embedding is 190.7 GiB that way — the
            # module build, not the weight load, is what --streaming does not cover. The
            # same pattern is used for whole-model construction above. `assign=True` then
            # adopts the loaded tensors rather than copying into (meta) storage.
            # Checkpoint names do not always match the module's: an architecture may store
            # experts per-expert where transformers stores them stacked, or spell a norm
            # differently. `from_pretrained` reconciles that with its own conversion ops;
            # this path must do it explicitly, and then prove it worked.
            layer_state = _convert_layer_state(layer_state, profile)
            with torch.device("meta"):
                layer = BlockClass(layer_cfg, layer_idx)
            _incompat = layer.load_state_dict(layer_state, strict=False, assign=True)
            _assert_load_coverage(layer_idx, _incompat, n_loaded=len(layer_state),
                                  module=layer)
            # Anything still on meta was deliberately not loaded (see _UNQUANTIZED_BULK) or
            # is absent from this checkpoint; give it real storage so the forward does not
            # trip over a meta tensor.
            # Bulk tensors were held out of layer_state (they would have been read into
            # RAM twice); stream them straight into the meta layer's storage instead.
            _fill_bulk_from_shards(layer, weight_map, shard_paths, layer_idx,
                                   sd_prefix, dtype)
            _materialize_meta_params(layer, dtype)
            del layer_state
            # The dtype cast must happen on CPU too: BlockClass() builds fp32 params,
            # load_state_dict casts the bf16 checkpoint UP into them, and the calibration
            # hidden states are bf16 — F.linear then dies on the dtype mismatch. Only the
            # device move is GPU-conditional.
            _move_layer_keeping_bulk_on_cpu(
                layer, device if use_gpu else "cpu", dtype, keep_fp32=keep_fp32)
            layer.eval()
        else:
            layer = decoder_layers[layer_idx]
            if use_gpu:
                layer.to(device)

        # ---- resume replay -------------------------------------------------
        # This layer was quantized by an earlier run. Restore its artifacts, put the
        # DEQUANTIZED weights back, and advance hidden_states with the same forward the
        # main loop uses. The forward is not optional: layer N's Hessians come from
        # activations that passed through quantized layers 0..N-1, so skipping it would
        # calibrate every remaining layer against a distribution the finished checkpoint
        # never produces — silently, with no error anywhere.
        if resume_store is not None and layer_idx in _done:
            from .resume import dequantize_artifacts
            arts_map, metrics_map, losses_map = resume_store.load_layer(layer_idx)
            # The bank may predate a change to the profile's skip list, and resume never
            # reaches _collect_linears. Drop what the profile now excludes, so a resumed
            # run and a fresh one produce the same set of quantized matrices.
            arts_map = _drop_skipped_artifacts(arts_map, profile)
            metrics_map = _drop_skipped_artifacts(metrics_map, profile)
            losses_map = _drop_skipped_artifacts(losses_map, profile)
            all_artifacts.update(arts_map)
            all_layer_metrics.update(metrics_map)
            all_proxy_losses.update(losses_map)
            n_restored = _restore_replayed_weights(
                layer, arts_map, f"{sd_prefix}.{layer_idx}", codebook_type, codebook,
                dequantize_fn=dequantize_artifacts,
                expert_leaf_names=_expert_leaf_names(profile),
                joint_expert_gate_up=bool(profile.get('fuse_expert_gate_up')))
            hidden_states = _forward_calibration(layer, hidden_states, layer_idx)
            print(f"  replayed from checkpoint ({n_restored} matrices restored) "
                  f"{time.perf_counter() - t_layer:.1f}s")
            if streaming:
                del layer
            elif use_gpu:
                layer.to("cpu")
            gc.collect()
            if use_gpu:
                torch.cuda.empty_cache()
            continue

        # Collect linear sublayers (minus the profile's skip_linears, if any)
        linears = _collect_linears(layer, profile)

        # Gemma-4 MoE: the routed experts live in a Gemma4TextExperts module as
        # stacked 3D nn.Parameters (gate_up_proj [E,2I,H], down_proj [E,H,I]), so
        # the nn.Linear walk above misses them. Detect those modules and install a
        # forward hook to capture per-expert input Hessians during calibration
        # (gate+up share the routed input; down sees act(gate)*up). Also drop the
        # tiny router projection from quantization — it's routing-critical and
        # negligible in size, so we keep it bf16.
        gemma4_experts = []        # list of (module_name, experts_module) — GATED
        nongated_experts = []      # list of (module_name, experts_module) — NON-GATED
        moe_expert_hessians = {}   # virtual_name -> accumulated input Gram (GPU)
        moe_expert_tokens = {}     # (module_name, expert) -> routed token-row count
        moe_hooks = []
        # Capability, not a name: architectures with stacked experts opt in through the
        # profile (see _stacked_experts_enabled). Gated on `is_gemma4` alone, Qwen4Exp
        # walked straight past 67% of its own weights and reported success.
        if _stacked_experts_enabled(arch, profile):
            linears = {n: m for n, m in linears.items()
                       if not n.endswith('router.proj')}
            gemma4_experts = _collect_stacked_experts(layer)
            # NemotronH's container has no gate, so the gated collector cannot see it —
            # 90.6% of that model. Normalised to (name, module) pairs so everything below
            # treats the two kinds alike.
            nongated_experts = [(mn, mod) for mn, mod, _p, _s
                                in _collect_nongated_stacked_experts(layer)]

            # Module-level (`_make_gated_expert_hook`) so it can be tested against a real
            # container; it keys both dicts exactly as the non-gated hook below does.
            for mn, emod in gemma4_experts:
                moe_hooks.append(emod.register_forward_hook(
                    _make_gated_expert_hook(
                        mn, emod, moe_expert_tokens, moe_expert_hessians),
                    with_kwargs=True))
            # The non-gated hook is module-level (`_make_nongated_expert_hook`) rather than a
            # closure, so it can be unit-tested against a real NemotronHExperts instead of
            # only through a full quantize run. It keys `moe_expert_tokens` and
            # `moe_expert_hessians` identically, so nothing downstream branches.
            for mn, emod in nongated_experts:
                moe_hooks.append(emod.register_forward_hook(
                    _make_nongated_expert_hook(
                        mn, emod, moe_expert_tokens, moe_expert_hessians),
                    with_kwargs=True))

        # Install Hessian hooks
        captures = {}
        for name, mod in linears.items():
            captures[name] = HessianCapture(mod)

        # Forward calibration (hooks capture inputs)
        with torch.no_grad():
            for i in range(hidden_states.shape[0]):
                h = hidden_states[i:i+1]
                kwargs = _build_forward_kwargs(
                    profile, h, rotary_emb, layer_idx=layer_idx, cfg=cfg,
                    per_layer_inputs=per_layer_inputs, sample_idx=i,
                    shared_kv_cache=shared_kv_cache, calib_ids=calib_ids, xlayer=xlayer)
                layer(h, **kwargs)

        # Finalize Hessians to CPU to free GPU for quantization
        hessians = {}
        for name, cap in captures.items():
            H = cap.finalize()
            if H is not None:
                hessians[name] = H.cpu()
                del H
        del captures

        # Gemma-4 MoE: tear down the expert hooks, fold their per-expert Grams
        # into `hessians`, and expand each stacked experts module into per-expert
        # virtual nn.Linears so the standard quant loop handles them. The fused
        # gate_up matrix (already [gate; up]) is row-split at store time into
        # gate_proj/up_proj (one shared SV/Wscale) — vLLM's expert mapping reads
        # those back as w13. Writeback puts the dequant into the 3D slice so the
        # post-quant forward reflects quantization; original stacked tensors are
        # dropped from the save.
        for h in moe_hooks:
            h.remove()
        _report_expert_routing(moe_expert_tokens, gemma4_experts + nongated_experts)
        # Popped one at a time rather than iterated, so each GPU Gram is freed as soon as its
        # CPU copy exists. Iterating the dict held every one of them on the device until the
        # `del` below, which on the 120B is 15.8 GiB of GPU Hessians coexisting with 15.8 GiB
        # of host copies — the peak of the whole run, for no reason. Byte-identical output.
        for k in list(moe_expert_hessians):
            H = moe_expert_hessians.pop(k)
            hessians[k] = H.cpu()
            del H
        del moe_expert_hessians
        moe_writeback = {}   # virtual_name -> (param3d, expert_idx)
        moe_gate_up = {}     # gate_up virtual_name -> (gate_name, up_name, inter)
        # The checkpoint's names for a gated expert's projections. The virtual names (and the
        # Hessian keys the expert hook writes) stay `gate_up_proj`/`down_proj`; only the
        # stored artifacts take the checkpoint spelling.
        g_leaf, u_leaf, d_leaf = _expert_leaf_names(profile)
        moe_save_name = {}   # down_proj virtual_name -> stored name, where they differ
        for mn, emod in gemma4_experts:
            gup, dwn = emod.gate_up_proj, emod.down_proj
            n_exp, two_inter, hdim = gup.shape
            inter = two_inter // 2
            for e in range(n_exp):
                gu, dn = f"{mn}.{e}.gate_up_proj", f"{mn}.{e}.down_proj"
                vgu = nn.Linear(hdim, two_inter, bias=False,
                                device=gup.device, dtype=gup.dtype)
                vgu.weight.data = gup.data[e].clone()
                vdn = nn.Linear(dwn.shape[2], dwn.shape[1], bias=False,
                                device=dwn.device, dtype=dwn.dtype)
                vdn.weight.data = dwn.data[e].clone()
                linears[gu] = vgu
                linears[dn] = vdn
                moe_writeback[gu] = (gup, e)
                moe_writeback[dn] = (dwn, e)
                moe_gate_up[gu] = (f"{mn}.{e}.{g_leaf}", f"{mn}.{e}.{u_leaf}", inter)
                if d_leaf != "down_proj":
                    moe_save_name[dn] = f"{mn}.{e}.{d_leaf}"
            dropped_stacked_keys.add(f"{sd_prefix}.{layer_idx}.{mn}.gate_up_proj")
            dropped_stacked_keys.add(f"{sd_prefix}.{layer_idx}.{mn}.down_proj")
        # Non-gated stacks take the same route, minus the gate/up row-split: with no fused
        # matrix there is nothing to split, so these get no `moe_gate_up` entry and flow
        # through the ordinary single-matrix store path.
        _expand_nongated_experts(nongated_experts, linears, moe_writeback,
                                 dropped_stacked_keys, sd_prefix, layer_idx)

        gc.collect()
        if use_gpu:
            torch.cuda.empty_cache()

        # ---- Jointly quantize routed-expert gate+up, store split ----
        # vLLM's FusedMoE stacks gate+up into w13 with ONE per-expert Wscale.
        # gate_proj/up_proj quantized SEPARATELY get different Wscale (the
        # magnitude lives entirely in the scalar Wscale; SU is ±1 signs), so
        # they can't share a single w13 scale. Quantizing the concatenated
        # [gate; up] matrix JOINTLY yields one Wscale (and one SU/SV) for the
        # whole w13. We then store the result split back under the original
        # gate_proj/up_proj keys (Qidxs/Qidxs2/SU row-split; SV/Wscale/
        # inv_resid_scale shared -> duplicated) so vLLM's native expert mapping
        # (gate->w1, up->w3) reassembles an exact w13 with no model patch.
        # Routed experts only; the dense (first_k_dense) MLP and the shared
        # expert keep the per-shard merged-linear path.
        gate_up_fusion = {}  # fused_name -> (gate_mod, up_mod, gate_out, g_name, u_name)
        if profile.get('fuse_expert_gate_up'):
            pairs = []
            for name in list(linears):
                if not name.endswith('.gate_proj'):
                    continue
                if '.experts.' not in name or 'shared' in name:
                    continue  # routed experts only
                up_name = name[:-len('.gate_proj')] + '.up_proj'
                if up_name in linears:
                    pairs.append((name, up_name))
            for gate_name, up_name in pairs:
                fused_name = gate_name[:-len('.gate_proj')] + '.gate_up_proj'
                real_gate, real_up = linears[gate_name], linears[up_name]
                gate_out = real_gate.weight.data.shape[0]
                fused = nn.Linear(
                    real_gate.in_features,
                    gate_out + real_up.weight.data.shape[0],
                    bias=False, device=real_gate.weight.device,
                    dtype=real_gate.weight.dtype)
                with torch.no_grad():
                    fused.weight.copy_(torch.cat(
                        [real_gate.weight.data, real_up.weight.data], dim=0))
                linears[fused_name] = fused
                # gate & up share the expert input -> identical Hessian; reuse
                # whichever was captured (un-routed experts -> identity fallback).
                H = hessians.pop(gate_name, None)
                H_up = hessians.pop(up_name, None)
                if H is None:
                    H = H_up
                if H is not None:
                    hessians[fused_name] = H
                del linears[gate_name], linears[up_name]
                gate_up_fusion[fused_name] = (
                    real_gate, real_up, gate_out, gate_name, up_name)
            if pairs:
                print(f"  joint-quant {len(pairs)} expert gate+up (one Wscale), "
                      f"stored split as gate_proj/up_proj")

        def _writeback(name, W_hat):
            """Store the dequantized weight back into the live module(s) so the
            post-quant calibration forward reflects quantization. A fused
            gate_up_proj splits back into its real gate/up modules."""
            if name in moe_writeback:
                param3d, e = moe_writeback[name]
                param3d.data[e] = W_hat.to(dtype=param3d.dtype,
                                           device=param3d.device)
                return
            if name in gate_up_fusion:
                real_gate, real_up, gate_out, _, _ = gate_up_fusion[name]
                real_gate.weight.data = W_hat[:gate_out].to(
                    dtype=real_gate.weight.dtype, device=real_gate.weight.device)
                real_up.weight.data = W_hat[gate_out:gate_out + real_up.weight.data.shape[0]].to(
                    dtype=real_up.weight.dtype, device=real_up.weight.device)
            else:
                mod = linears[name]
                mod.weight.data = W_hat.to(dtype=mod.weight.dtype,
                                           device=mod.weight.device)

        def _store_artifacts(name, arts):
            """Record quantized artifacts under their checkpoint prefix(es).
            A jointly-quantized gate_up result is split row-wise back into the
            gate_proj/up_proj prefixes vLLM's expert mapping expects."""
            if name in moe_gate_up:
                # Gemma-4 routed expert: the stacked gate_up matrix is already
                # [gate; up]; row-split into per-expert gate_proj/up_proj (dup the
                # shared SV/Wscale) so vLLM's FusedMoE w13 mapping reassembles it.
                gate_name, up_name, inter = moe_gate_up[name]
                gate_arts, up_arts = _split_gate_up_arts(arts, inter, inter)
                all_artifacts[f"{sd_prefix}.{layer_idx}.{gate_name}"] = gate_arts
                all_artifacts[f"{sd_prefix}.{layer_idx}.{up_name}"] = up_arts
                return
            if name not in gate_up_fusion:
                stored = moe_save_name.get(name, name)
                all_artifacts[f"{sd_prefix}.{layer_idx}.{stored}"] = arts
                return
            real_gate, real_up, gate_out, gate_name, up_name = gate_up_fusion[name]
            up_out = real_up.weight.data.shape[0]
            gate_arts, up_arts = _split_gate_up_arts(arts, gate_out, up_out)
            all_artifacts[f"{sd_prefix}.{layer_idx}.{gate_name}"] = gate_arts
            all_artifacts[f"{sd_prefix}.{layer_idx}.{up_name}"] = up_arts

        def _stored_names(name):
            """The checkpoint prefixes `_store_artifacts` writes `name` under."""
            if name in moe_gate_up:
                stored = moe_gate_up[name][:2]
            elif name in gate_up_fusion:
                stored = gate_up_fusion[name][3:5]
            else:
                stored = (moe_save_name.get(name, name),)
            return [f"{sd_prefix}.{layer_idx}.{s}" for s in stored]

        # Quantize each linear sublayer
        # Filter to quantizable sublayers
        quant_names = []
        for name in linears:
            if linears[name].weight.data.shape[1] < 8:
                print(f"  {name}: in={linears[name].weight.data.shape[1]} < 8, skipping")
                continue
            if name not in hessians:
                # No activations (e.g., MoE expert never routed during calibration).
                # Use identity Hessian so LDLQ falls back to simple nearest-neighbor.
                n_cols = linears[name].weight.data.shape[1]
                hessians[name] = torch.eye(n_cols, dtype=torch.float32)
                print(f"  {name}: no activations, using identity Hessian")
            quant_names.append(name)

        if pool is not None and len(quant_names) > 1:
            # Parallel quantization (CPU only)
            tasks = [
                (name, linears[name].weight.data.clone(),
                 hessians[name], bpw, tune_iters)
                for name in quant_names
            ]
            t0 = time.perf_counter()
            results = list(pool.map(_quantize_sublayer, tasks))
            dt_batch = time.perf_counter() - t0

            for name, W_hat, artifacts, metrics in results:
                _store_artifacts(name, artifacts)
                _writeback(name, W_hat)
                all_sqnr.append(metrics['sqnr'])

            # Print summary
            n_done = len(results)
            avg = sum(r[3]['sqnr'] for r in results) / n_done if n_done else 0
            print(f"  {n_done} sublayers in {dt_batch:.1f}s (parallel) "
                  f"avg SQNR={avg:.1f}dB")
        else:
            # Split into experts (parallelizable) and non-experts (sequential).
            # Match both nested (`mlp.experts.0.`) and top-level (`experts.0.`,
            # Gemma-4) routed-expert names.
            expert_names = [n for n in quant_names
                            if ('.experts.' in n or n.startswith('experts.'))
                            and 'shared' not in n]
            non_expert_names = [n for n in quant_names if n not in expert_names]

            def _sub_bpw(name):
                """A sublayer's target bpw: from the map through its stored names (a joint
                expert gate/up is stored as two), 2 on a profiling pass, else the uniform rate."""
                if bpw_map is not None:
                    # a trellis map must cover every sublayer: its rate is its packing
                    return _map_rate(bpw_map, f"{sd_prefix}.{layer_idx}.{name}",
                                     _stored_names(name),
                                     missing=None if trellis_map else 2)
                if mixed_precision:
                    return 2
                return bpw

            def _stages_of(name, cb):
                """The trellis stage codebooks for ``name`` under a map, else None (the
                run's own stages)."""
                if not trellis_map:
                    return None
                from .trellis import trellis_stage_codebooks
                return trellis_stage_codebooks(cb, _sub_bpw(name))

            def _quantize_one(name, dev=device):
                """Quantize a single sublayer on ``dev``. Returns (name, W_hat, artifacts,
                metrics); W stays where it is, the trellis quantizer copies it to its
                codebook's device."""
                mod = linears[name]
                W = mod.weight.data
                sub_bpw = _sub_bpw(name)
                cb = expert_codebooks.get(dev, codebook)
                H_gpu = hessians[name].to(dev)
                W_hat, artifacts, metrics = quantize_layer_e8_shell_rht(
                    W, H_gpu, cb, bpw=sub_bpw, tune_iters=tune_iters,
                    trellis_stages=_stages_of(name, cb))
                del H_gpu
                artifacts_cpu = {k: v.cpu() for k, v in artifacts.items()}
                return name, W_hat, artifacts_cpu, metrics

            def _collect_result(name, W_hat, artifacts_cpu, metrics):
                """Store result from a quantized sublayer."""
                layer_prefix = f"{sd_prefix}.{layer_idx}.{name}"
                _store_artifacts(name, artifacts_cpu)
                _writeback(name, W_hat)
                all_sqnr.append(metrics['sqnr'])
                all_proxy_losses[layer_prefix] = metrics['proxy_loss']
                rec = {k: (round(float(v), 6) if isinstance(v, (int, float)) else v)
                       for k, v in metrics.items()}
                # MoE expert call sites (:1676, :1701) pass names that are not in
                # `linears`; a KeyError here would kill a 40-minute quantize run for the
                # sake of a reporting field, so shape is best-effort.
                mod = linears.get(name)
                if mod is not None:
                    rec['shape'] = list(mod.weight.shape)
                all_layer_metrics[layer_prefix] = rec

            # Non-experts: sequential (few, large, may share GPU resources)
            for name in non_expert_names:
                t0 = time.perf_counter()
                name, W_hat, artifacts_cpu, metrics = _quantize_one(name)
                _collect_result(name, W_hat, artifacts_cpu, metrics)
                dt = time.perf_counter() - t0
                sub_bpw_label = f"{_sub_bpw(name)}b" if mixed_precision else ""
                print(f"  {name:30s} {str(tuple(linears[name].weight.shape)):20s} "
                      f"SQNR={metrics['sqnr']:5.1f}dB  "
                      f"Ws={metrics['Wscale']:.3f}  {sub_bpw_label}  {dt:.1f}s")
                gc.collect()
                if use_gpu:
                    torch.cuda.empty_cache()

            # Experts.
            if expert_names:
                t0_experts = time.perf_counter()
                expert_sqnrs = []

                if getattr(codebook, 'is_e8p', False):
                    # e8p: the 128 identically-shaped, independent experts share
                    # the RHT, so quantize each (shape, bpw) group in one stacked
                    # batched LDLQ pass. The per-expert loop was GIL/launch-bound
                    # (GPU ~22%, millions of 1-12us kernels); batching gives one
                    # GPU-filling kernel per op. Chunk to bound memory.
                    from collections import OrderedDict
                    groups = OrderedDict()           # (shape, bpw) -> [names]
                    for name in expert_names:
                        key = (tuple(linears[name].weight.data.shape), _sub_bpw(name))
                        groups.setdefault(key, []).append(name)

                    chunk = max(1, int(os.environ.get("GLQ_QUANT_EXPERT_BATCH", "32")))
                    print(f"  quantizing {len(expert_names)} experts "
                          f"(batched, chunk={chunk}) ...", flush=True)
                    progress = _ExpertProgress(len(expert_names))
                    n_batches = 0
                    for (_shape, sub_bpw), names in groups.items():
                        for i in range(0, len(names), chunk):
                            sub = names[i:i + chunk]
                            W_stack = torch.stack(
                                [linears[nm].weight.data.to(device) for nm in sub])
                            H_stack = torch.stack(
                                [hessians[nm].to(device) for nm in sub])
                            batch = quantize_experts_e8_shell_rht_batched(
                                W_stack, H_stack, codebook, bpw=sub_bpw,
                                tune_iters=tune_iters)
                            del W_stack, H_stack
                            for nm, (W_hat, artifacts, metrics) in zip(sub, batch):
                                artifacts_cpu = {k: v.cpu() for k, v in artifacts.items()}
                                _collect_result(nm, W_hat, artifacts_cpu, metrics)
                                expert_sqnrs.append(metrics['sqnr'])
                                progress.update(sqnr=metrics['sqnr'])
                            del batch
                            n_batches += 1
                            if use_gpu:
                                torch.cuda.empty_cache()

                    progress.finish()
                    dt_experts = time.perf_counter() - t0_experts
                    avg_sqnr = sum(expert_sqnrs) / len(expert_sqnrs)
                    print(f"  {len(expert_names)} experts in {dt_experts:.1f}s "
                          f"(batched, {n_batches} groups×chunks, chunk={chunk}) "
                          f"avg SQNR={avg_sqnr:.1f}dB")
                else:
                    # Shell and trellis: a pool of per-expert threads on each expert device.
                    # The shell keeps it until a shell quantize_fast-batches parity test lands.
                    n_parallel = min(int(os.environ.get("GLQ_QUANT_EXPERT_WORKERS", "8")),
                                     len(expert_names))
                    n_dev = len(expert_devices)
                    x_dev = f" x {n_dev} devices" if n_dev > 1 else ""
                    print(f"  quantizing {len(expert_names)} experts "
                          f"({n_parallel} workers{x_dev}) ...", flush=True)
                    # Capture the CUDA graphs BEFORE the pool exists, on every device.
                    # Capture is process-global and exclusive, so a sibling worker's
                    # RHT/LDLQ kernel invalidates one in flight
                    # (cudaErrorStreamCaptureInvalidated) — which is what killed capture on
                    # the first expert of a 1024-expert layer — and with two cards, either
                    # card's workers can. Experts in a group share a shape, so one capture
                    # per device serves all of them and the pool then only replays, which IS
                    # safe concurrently. Under a map, every stage each expert's rate uses is
                    # built (and cached) here too, so no worker builds or captures one.
                    for _d in expert_devices:
                        _xcb = expert_codebooks.get(_d, codebook)
                        _prewarm_expert_graphs(
                            linears, expert_names, _xcb, _d,
                            stages_of=((lambda n, _cb=_xcb: _stages_of(n, _cb))
                                       if trellis_map else None))
                    progress = _ExpertProgress(len(expert_names))

                    # Collected in arrival order; _collect_result is keyed by name, so the
                    # order does not affect what is stored.
                    def _collect_expert(name, W_hat, artifacts_cpu, metrics):
                        _collect_result(name, W_hat, artifacts_cpu, metrics)
                        expert_sqnrs.append(metrics['sqnr'])
                        progress.update(sqnr=metrics['sqnr'])

                    counts = _quantize_experts_parallel(expert_names, _quantize_one,
                                                        _collect_expert, expert_devices,
                                                        n_parallel)
                    progress.finish()

                    dt_experts = time.perf_counter() - t0_experts
                    avg_sqnr = sum(expert_sqnrs) / len(expert_sqnrs)
                    split = ""
                    if n_dev > 1:
                        split = f"{x_dev}; " + ", ".join(f"{d} {n}" for d, n in counts.items())
                    print(f"  {len(expert_names)} experts in {dt_experts:.1f}s "
                          f"({n_parallel} parallel{split}) avg SQNR={avg_sqnr:.1f}dB")

        del hessians

        # Forward calibration through quantized layer (shared with resume-replay)
        hidden_states = _forward_calibration(layer, hidden_states, layer_idx)

        if streaming:
            del layer
        elif use_gpu:
            layer.to("cpu")

        dt_layer = time.perf_counter() - t_layer
        elapsed = time.perf_counter() - t_start
        remaining = elapsed / (layer_idx + 1) * (n_layers - layer_idx - 1)
        # Checkpoint this layer before moving on. Only the prefixes added by THIS
        # iteration: _store_artifacts fans one linear out to several prefixes for fused
        # gate/up and MoE experts, so a name-based filter would miss some.
        if resume_store is not None:
            _new = set(all_artifacts) - _prefixes_before
            try:
                resume_store.save_layer(
                    layer_idx,
                    {p: all_artifacts[p] for p in _new},
                    metrics={p: all_layer_metrics[p] for p in _new
                             if p in all_layer_metrics},
                    proxy_losses={p: all_proxy_losses[p] for p in _new
                                  if p in all_proxy_losses})
            except Exception as e:
                # A failed checkpoint must not abort a run that is otherwise fine — the
                # layer simply stays not-done and is re-quantized on resume.
                print(f"  WARNING: resume checkpoint for layer {layer_idx} failed: "
                      f"{type(e).__name__}: {e}")

        print(f"  Layer time: {dt_layer:.0f}s  |  "
              f"Elapsed: {elapsed/60:.1f}m  |  "
              f"ETA: {remaining/60:.1f}m remaining")

        # Release this layer before the next one loads. Some of these locals are only rebound
        # after the next layer's calibration forward, so until then they held this layer alive
        # through it: on GLM-5.3 the last W_hat and the stacked expert parameters behind
        # gup/dwn/moe_writeback (13.5 GiB) helped run the next layer's forward out of GPU
        # memory, next to the expert pool's futures, which held every expert's fp32 W_hat
        # (27 GiB) before `_quantize_experts_parallel` replaced them.
        W_hat = gup = dwn = vgu = vdn = emod = None
        moe_writeback, gate_up_fusion, linears = {}, {}, {}
        gemma4_experts, nongated_experts = [], []
        gc.collect()
        if use_gpu:
            torch.cuda.empty_cache()
            for _d in expert_devices:
                if not _same_card(_d, device):
                    with torch.cuda.device(_d):
                        torch.cuda.empty_cache()

    if pool is not None:
        pool.shutdown()

    # Mixed-precision auto-allocation: if avg_target was set and no bpw_map,
    # we just completed a 2bpw profiling pass. Compute allocation and report.
    if avg_target is not None and bpw_map is None:
        from .sensitivity import allocate_bpw, print_allocation_summary
        layer_sizes = {}
        for prefix, arts in all_artifacts.items():
            # Codebook-aware padded weight count (shell ``Qidxs`` vs e8p
            # ``Qidxs_e8p``) — same helper the effective-bpw reporting uses,
            # so the sensitivity allocator no longer KeyErrors on an e8p
            # profiling pass (which has no shell ``Qidxs`` buffer).
            layer_sizes[prefix] = _artifact_padded_weights(arts)
        bpw_map = allocate_bpw(all_proxy_losses, layer_sizes, avg_target,
                              min_bpw=min_bpw, max_bpw=max_bpw)
        print_allocation_summary(bpw_map, layer_sizes, all_proxy_losses)

        # Save the allocation as a JSON for use with --bpw-map
        alloc_path = os.path.join(output_dir, "bpw_allocation.json")
        with open(alloc_path, "w") as f:
            json.dump(bpw_map, f, indent=2)
        print(f"\nSaved bpw allocation to {alloc_path}")
        print(f"Re-run with --bpw-map {alloc_path} to quantize with mixed precision.")

        total_time = time.perf_counter() - t_start
        print(f"\nProfiling pass completed in {total_time/60:.1f}m")
        return 0

    # ---- Per-layer-embedding (PLE) quantization ----
    # A [vocab × ple_width] embedding the nn.Linear walk never sees, so it stays bf16 unless
    # quantized here explicitly. Small on gemma-4 E2B/E4B (~4.4 GB) and decisive on
    # Qwen4Exp (95.4 GiB, 60% of its own checkpoint). Done after the main loop because the
    # table has to stay bf16 while the calibration forward runs through it. Right-only RHT
    # keeps rows independent so a per-row gather at inference is trivial.
    # Skipped on profiling passes (they uniformly use 2 bpw and exit early before here).
    ple_spec = _ple_embed_spec(arch, profile, cfg) if streaming else None
    if ple_spec is not None and ple_reuse_decision(
            ple_spec['prefix'], ple_spec['bpw'], all_artifacts, all_layer_metrics):
        # Restored by resume replay, and provably identical to what re-quantizing would
        # produce — see ple_reuse_decision. Skips 19,532 chunks / ~4.7 h on Qwen4Exp.
        print(f"  PLE embed: reusing {len(all_artifacts[ple_spec['prefix']])} artifacts at "
              f"{ple_spec['bpw']} bpw from the resume checkpoint (skipping re-quantization)")
        ple_spec = None
    # clef-flash's embed_tokens / lm_head, when asked for: the same row-lookup encode as the
    # PLE, after it. Every table is read from the shards, so none needs the activations.
    table_specs = ([ple_spec] if ple_spec is not None else []) + list(lookup_specs)
    if table_specs:
        # Free hidden_states + per_layer_inputs since we only need the embed
        # weight from disk for this final step. KV cache is already on CPU.
        del hidden_states
        if per_layer_inputs is not None:
            del per_layer_inputs
        # Release the Viterbi CUDA-graph pools built up over the layer loop. They are keyed
        # by (T, B) shapes the PLE step will never reuse — its sequence length is the table
        # width, not a 16x16 tile — and torch does not reclaim a graph's private pool while
        # the graph is alive. Measured on an L40S quantizing gemma-4's PLE: 20.8 GiB of a
        # 44 GiB card still held by those pools when the embedding step began, on top of
        # which it then tried to allocate from_state. Every RVQ stage and every expert
        # device's copy holds its own.
        _free_trellis_graphs([codebook, *expert_codebooks.values()])
        gc.collect()
        if use_gpu:
            torch.cuda.empty_cache()
    for _tspec in table_specs:
        # Lazy row reader, not a whole-tensor load: Qwen4Exp's table is 95.4 GiB across
        # 128 shards and will not fit in the RAM of a box that can otherwise quantize the
        # model. gemma-4's single tensor goes through the same interface.
        _tarts, _tsqnr = _quantize_lookup_table(
            _tspec, _ple_row_reader(weight_map, shard_paths, _tspec), device=device,
            codebook=codebook,
            label=("PLE embedding" if _tspec is ple_spec
                   else f"lookup table {_tspec['prefix']}"))
        all_artifacts[_tspec['prefix']] = _tarts
        all_sqnr.append(_tsqnr)
        del _tarts

    total_time = time.perf_counter() - t_start
    avg_sqnr = sum(all_sqnr) / len(all_sqnr) if all_sqnr else 0
    print(f"\n{'='*60}")
    if all_sqnr:
        print(f"Quantized {len(all_sqnr)} sublayers in {total_time/60:.1f}m")
        print(f"Average SQNR = {avg_sqnr:.2f} dB")
    else:
        # Every layer came from the resume store, so this run encoded nothing in the loop.
        # Printed as its own case because the old wording — "Quantized 0 sublayers" with
        # "Average SQNR = 0.00 dB" — reads like a catastrophic result on a run that
        # succeeded, and a fully-replayed run is the normal shape of a resumed one.
        print(f"Replayed all {n_layers} layers from the resume checkpoint in "
              f"{total_time/60:.1f}m — nothing re-encoded in the layer loop")
        print("Average SQNR: n/a (no new encodes; see layer_metrics.json for the "
              "restored values)")
    print(f"{'='*60}")

    # ---- Save ----
    if not streaming:
        if use_gpu:
            embed.to("cpu")
            if rotary_emb is not None:
                rotary_emb.to("cpu")
            torch.cuda.empty_cache()

    print(f"\nSaving to {output_dir} ...")

    from safetensors.torch import save_file
    from safetensors import safe_open

    # ---- MTP draft head ----
    # After the decoder loop, because `mtp.layers.N` is a separate module tree the loop (which
    # walks profile['layers_attr']) never visits. Streaming-only by construction: HF discards
    # `mtp.*` on load, so in the non-streaming path there is no such tensor to find and
    # `quantize_mtp_head` returns empty. That is also the only mode a 77 GiB model fits in.
    mtp_layer_bpw: dict[str, int] = {}
    if mtp_bpw is not None and streaming:
        _mtp_bpw = resolve_mtp_bpw(mtp_bpw, bpw)
        print(f"\nQuantizing MTP draft head at {_mtp_bpw} bpw ...")
        # A trellis codebook IS its rate, so a head on a different rung than the decoder
        # needs its own — reusing the model's would encode at the model's bpw while
        # layer_bpw declared the head's. `quantize_mtp_head` refuses the mismatch; this
        # builds the codebook that satisfies it.
        # Imported here rather than reusing the names bound in the trellis branch above:
        # those are branch-local, and depending on them would turn a refactor into a
        # NameError hours into a run.
        _mtp_cb = codebook
        if codebook_bpw(codebook) not in (None, _mtp_bpw):
            from .trellis import TrellisCodebook as _TCB, trellis_rvq_recipe as _recipe
            _mtp_stages = [_TCB(variant=default_trellis_variant(), K=_k, device=device)
                           for _k in _recipe(int(_mtp_bpw))]
            _mtp_cb = _mtp_stages[0]
            _mtp_cb.rvq_stages = _mtp_stages
        _mtp_arts, _mtp_metrics, _mtp_superseded = quantize_mtp_head(
            _ShardTensorView(weight_map, shard_paths), _mtp_cb, _mtp_bpw,
            skip=tuple(profile.get('skip_linears') or ()),
            block_diagonal=not (codebook_type == "e8p"
                                and bool(os.environ.get("GLQ_E8P_POW2"))))
        all_artifacts.update(_mtp_arts)
        all_layer_metrics.update(_mtp_metrics)
        dropped_stacked_keys |= _mtp_superseded
        # The head rides its own rung, so it cannot inherit the loop's `int(bpw)` default
        # below: vLLM sizes `trellis_packed` at 16*layer_bpw[p], and a wrong entry here is a
        # wrong buffer size at load, not a quality question.
        mtp_layer_bpw = {p: _mtp_bpw for p in _mtp_arts}
        print(f"  MTP head: {len(_mtp_arts)} matrices, "
              f"{len(_mtp_superseded)} stacked originals superseded")
    elif mtp_bpw is not None:
        print("\n--mtp-bpw ignored: the MTP head only reaches the checkpoint via "
              "--streaming (HF discards `mtp.*` on load)")

    quantized_prefixes = set(all_artifacts.keys())
    superseded_keys = _superseded_original_keys(
        all_artifacts, weight_map if streaming else {},
        _ple_embed_spec(arch, profile, cfg))
    # The set recorded while unstacking experts is kept as a belt-and-braces union: it is
    # authoritative for anything the derivation cannot see, and empty on a resumed run.
    superseded_keys |= dropped_stacked_keys
    state_dict = {}

    # Add quantized layer artifacts
    for layer_prefix, arts in all_artifacts.items():
        for key, tensor in arts.items():
            state_dict[f"{layer_prefix}.{key}"] = tensor.cpu()

    if streaming:
        # Stream non-quantized parameters from source safetensors
        for key in weight_map:
            # Originals whose replacement lives under a different key: stacked MoE
            # experts and a sharded PLE table. Derived from the artifacts, so a --resume
            # run (which never enters the unstacking loop that used to record them) drops
            # them too. See _superseded_original_keys.
            if key in superseded_keys:
                continue
            param_prefix = key.rsplit(".", 1)[0] if "." in key else ""
            if param_prefix in quantized_prefixes:
                continue
            state_dict[key] = _load_tensor_from_shards(
                weight_map, shard_paths, key)
    else:
        # Add non-quantized parameters from loaded model
        is_wrapped = text_model is not model
        key_prefix = "model." if is_wrapped else ""
        for name, param in text_model.named_parameters():
            full_name = f"{key_prefix}{name}"
            param_prefix = full_name.rsplit(".", 1)[0] if "." in full_name else ""
            if param_prefix in quantized_prefixes:
                continue
            state_dict[full_name] = param.data.cpu()

        # For wrapped models, also save lm_head
        if is_wrapped and hasattr(model, "lm_head"):
            embed_key = f"{key_prefix}embed_tokens.weight"
            lm_w = model.lm_head.weight
            tied = (embed_key in state_dict
                    and lm_w.data_ptr() == state_dict[embed_key].data_ptr())
            if not tied:
                state_dict["lm_head.weight"] = lm_w.data.cpu()

    # Streaming multimodal Mistral3: promote to a text-only Ministral3ForCausalLM
    # layout — strip the ``language_model.`` wrapper and drop the vision tower /
    # projector so the checkpoint reloads as a pure text model (``model.layers.*``),
    # matching the non-streaming path. Without this the checkpoint saves as
    # Mistral3ForConditionalGeneration and glq's HF quantizer doesn't substitute
    # the nested ``language_model.layers`` on reload (Qidxs come back UNEXPECTED
    # -> GLQ weights silently not loaded -> garbage output).
    promote_text_only = streaming and is_mistral3
    if promote_text_only:
        _DROP = ("vision_tower.", "multi_modal_projector.",
                 "model.vision_tower.", "model.multi_modal_projector.")
        remapped = {}
        for _k, _v in state_dict.items():
            if _k.startswith(_DROP):
                continue
            _nk = _k[len("language_model."):] if _k.startswith("language_model.") else _k
            remapped[_nk] = _v
        print(f"  promoted to text-only (stripped language_model. wrapper, "
              f"dropped {len(state_dict) - len(remapped)} vision/projector tensors)")
        state_dict = remapped

    # An FP8 source's unquantized FP8 tensors cannot ride along under a glq config.
    _refuse_fp8_passthrough(state_dict)

    # A quantized checkpoint that is not smaller than its source is not a checkpoint, it is
    # a bug wearing one's markers. The Qwen4Exp run that prompted this guard wrote 396.9 GiB
    # against a 335 GiB bf16 source and reported success: quant_method, bpw, ple_bpw and
    # ple_codebook were all correct, every shard was present, and the only wrong thing was
    # the size -- which was the only thing nothing asserted. Cheap, and it fires before the
    # hours are spent uploading.
    _written = sum(t.numel() * t.element_size() for t in state_dict.values())
    _source = 0
    if streaming:
        for _sp in set(shard_paths.values()):
            try:
                _source += os.path.getsize(_sp)
            except OSError:
                _source = 0
                break
    if _source and _written >= _source:
        raise RuntimeError(
            f"refusing to write a checkpoint no smaller than its source: "
            f"{_written / 2**30:.1f} GiB written vs {_source / 2**30:.1f} GiB of source "
            f"weights. Quantized payload is present but originals were not dropped — the "
            f"usual cause is a tensor whose replacement lives under a different key "
            f"(stacked MoE experts, a sharded PLE table); see _superseded_original_keys.")
    print(f"  writing {_written / 2**30:.2f} GiB"
          + (f" (source {_source / 2**30:.1f} GiB, "
             f"{_source / max(_written, 1):.2f}x smaller)" if _source else ""))

    save_file(state_dict, os.path.join(output_dir, "model.safetensors"))

    # 2. Save codebook. Trellis has no separate .pt — its tlut is stored per-layer in the
    # safetensors and the loader rebuilds the shared codebook from it (+ config variant).
    if hasattr(codebook, "save"):
        codebook.save(os.path.join(output_dir, "e8_codebook.pt"))

    # 3. Save config.json with quantization_config
    if not streaming:
        is_wrapped = text_model is not model
        save_cfg = text_model.config if is_wrapped else cfg
    elif promote_text_only:
        # Promoted text-only checkpoint: save the text decoder config and let
        # the ``architectures`` get rewritten to the matching *ForCausalLM below.
        save_cfg = cfg.text_config
        is_wrapped = True
    else:
        save_cfg = cfg
        is_wrapped = False
    config_dict = save_cfg.to_dict()
    config_dict["use_cache"] = True  # Restore KV cache for inference
    # to_dict() serializes the config as transformers LOADED it, which is not always what
    # the source declared — and a renamed layer_type makes the checkpoint unservable.
    _restore_source_layer_types(config_dict, model_name)
    if is_wrapped:
        from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING
        causal_cls = MODEL_FOR_CAUSAL_LM_MAPPING.get(type(save_cfg), None)
        if causal_cls is not None:
            config_dict["architectures"] = [causal_cls.__name__]
    # Compute effective average bpw
    if bpw_map is not None:
        # Codebook-aware padded weight count per sublayer (shell ``Qidxs`` vs
        # e8p ``Qidxs_e8p``) so a mixed-bpw e8p run reports a real average bpw
        # instead of KeyError-ing on the absent shell ``Qidxs`` key.
        total_w = sum(_artifact_padded_weights(all_artifacts[p]) for p in all_artifacts)
        total_bits = sum(
            bpw_map.get(p, 2) * _artifact_padded_weights(all_artifacts[p])
            for p in all_artifacts)
        effective_bpw = round(total_bits / total_w, 2) if total_w > 0 else 2
    else:
        effective_bpw = bpw

    # Always emit `layer_bpw` (even uniform-bpw) so vLLM/sglang's GLQ
    # whitelist can distinguish quantized linears from bf16-only siblings
    # (e.g. Gemma-4 ``per_layer_model_projection``). Without it, the
    # plugin defaults to "quantize everything that's a Linear", which
    # silently zero-fills bf16 layers it has no GLQ buffers for.
    #
    # The layer_bpw map MUST cover every entry in ``all_artifacts`` —
    # any quantized layer absent from the map causes vLLM to load the
    # layer as bf16 (UnquantizedLinear / UnquantizedEmbedding) and trip a
    # KeyError on Qidxs at safetensors load. Two layer types can be in
    # ``all_artifacts`` but absent from a user-supplied ``bpw_map``:
    #   - ``model.language_model.embed_tokens_per_layer`` (Gemma-4 PLE,
    #     quantized at a fixed ``ple_embed_bpw=4`` in the streaming path,
    #     never seen by the sensitivity allocator).
    #   - any layer the allocator hadn't profiled yet (defensive).
    # Default the bpw for those to ``ple_embed_bpw=4`` for the embedding
    # and to the global ``bpw`` for everything else.
    # The PLE entry, whatever this architecture calls it and whatever bpw its descriptor
    # asked for. Hardcoding gemma-4's name and 4 here would leave Qwen4Exp's table out of the
    # map, and a quantized layer absent from it loads as bf16 and KeyErrors on its indices.
    _ple_sp = _ple_embed_spec(arch, profile, cfg)
    PLE_PREFIX = _ple_sp['prefix'] if _ple_sp else None
    # Each lookup table on its own rung: vLLM sizes a table's trellis_packed from its
    # layer_bpw entry, and clef-flash's two tables need not share one.
    _table_bpw = {_ls['prefix']: int(_ls['bpw']) for _ls in lookup_specs}
    layer_bpw_out: dict[str, int] = {}
    for p in all_artifacts.keys():
        if p in mtp_layer_bpw:
            layer_bpw_out[p] = int(mtp_layer_bpw[p])
        elif (trellis_map and p != PLE_PREFIX and p not in _table_bpw
              and _trellis_artifact_bpw(all_artifacts[p]) is not None):
            # A trellis artifact's rate IS its packing; write that, and refuse a packing the
            # map disagrees with rather than advertise a rate the buffers do not have.
            layer_bpw_out[p] = _trellis_artifact_bpw(all_artifacts[p])
            if p in bpw_map and bpw_map[p] != layer_bpw_out[p]:
                raise RuntimeError(
                    f"{p} is packed at {layer_bpw_out[p]} bpw but the map gives {bpw_map[p]}")
        elif bpw_map is not None and p in bpw_map:
            layer_bpw_out[p] = int(bpw_map[p])
        elif PLE_PREFIX is not None and p == PLE_PREFIX:
            layer_bpw_out[p] = int(_ple_sp['bpw'])
        elif p in _table_bpw:
            layer_bpw_out[p] = _table_bpw[p]
        else:
            layer_bpw_out[p] = int(bpw)
    if trellis_map:
        # The parameter-weighted mean of the rates actually packed. A trellis linear's own
        # rate is in layer_bpw, which serving reads per layer.
        _n = {p: _artifact_padded_weights(all_artifacts[p]) for p in all_artifacts}
        effective_bpw = (round(sum(layer_bpw_out[p] * _n[p] for p in _n) / sum(_n.values()), 2)
                         if sum(_n.values()) else effective_bpw)
    # Record the RHT layout so the runtime sizes the weight buffers correctly.
    # e8p quantizes block-diagonally by default; GLQ_E8P_POW2 forces the legacy
    # full power-of-two Hadamard (one block spanning the pow2-padded dim). Shell
    # and relaxed are always block-diagonal. block_diagonal=False tells the vLLM
    # loader to size the e8p buffers to pow2 instead of the block-diagonal dims.
    block_diagonal = not (codebook_type == "e8p" and bool(os.environ.get("GLQ_E8P_POW2")))
    # Trellis groups 16×16=256-element tiles → codesz 16 (shell/e8p use 8).
    _codesz = 16 if codebook_type == "trellis" else 8
    config_dict["quantization_config"] = {
        "quant_method": "glq",
        "codebook": codebook_type,
        "block_diagonal": block_diagonal,
        "codesz": _codesz,
        "bpw": effective_bpw,
        "layer_bpw": layer_bpw_out,
    }
    if codebook_type == "trellis":
        # HYB vs 3inst variant round-trips so the loader rebuilds the right codebook.
        config_dict["quantization_config"]["variant"] = getattr(codebook, "variant", "hyb")
        # Storage-layout marker. Both variants now store the kernel (MMA-fragment) layout;
        # 3inst checkpoints from before the <R, IS_3INST> CUDA kernel were natural-layout and
        # would silently scramble under a kernel-layout decoder — the loader guards on this.
        config_dict["quantization_config"]["trellis_layout"] = (
            "kernel" if getattr(codebook, "has_kernel", True) else "natural")
    if _ple_sp is not None and _ple_sp['codebook'] != 'shell':
        # The serving side registers embedding buffers before the checkpoint loads, so it
        # cannot read the codebook off the tensor keys. Emitted only when it differs from
        # shell, so existing gemma-4 checkpoints keep an unchanged config.json.
        config_dict["quantization_config"]["ple_codebook"] = _ple_sp['codebook']
        config_dict["quantization_config"]["ple_bpw"] = int(_ple_sp['bpw'])
    if lookup_specs:
        # The same marker tells vLLM how the lookup tables are coded (lookup_table_specs
        # refuses a model that also has a PLE, so the two never disagree). No ple_bpw: the
        # plugin then takes each table's rate from its own layer_bpw entry.
        _tcbs = {_ls['codebook'] for _ls in lookup_specs}
        assert len(_tcbs) == 1, f"lookup tables on several codebooks: {_tcbs}"
        if _tcbs != {'shell'}:
            config_dict["quantization_config"]["ple_codebook"] = _tcbs.pop()
    if trust_remote_code:
        config_dict["quantization_config"]["trust_remote_code"] = True
    # Bytes the serving side can keep in host RAM, so the installer sizes a card from the
    # resident footprint rather than the file size. Emitted only when non-zero, so a dense
    # checkpoint's config.json is unchanged. Absent means "assume resident" downstream, which
    # is the pre-existing behaviour and cannot over-promise.
    _ple_off, _expert_off, _nontext = _offloadable_bytes(
        state_dict, mtp_is_loaded=bool(mtp_layer_bpw),
        nontext_prefixes=(_layers_beyond_decoder(weight_map, sd_prefix, n_layers)
                          if streaming else ()))
    if _ple_off:
        config_dict["quantization_config"]["ple_offload_bytes"] = int(_ple_off)
    if _expert_off:
        config_dict["quantization_config"]["expert_offload_bytes"] = int(_expert_off)
    if _nontext:
        # Not host-offloaded — not loaded at all by a text-only serve. Kept separate because
        # these bytes need no pinned RAM, unlike the two above.
        config_dict["quantization_config"]["nontext_bytes"] = int(_nontext)
    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(config_dict, f, indent=2)

    # 4. Save quantize_config.json (metadata)
    quant_meta = {
        "quant_method": "glq",
        "codebook": codebook_type,
        "block_diagonal": block_diagonal,
        "codesz": _codesz,
        "bpw": effective_bpw,
        "tune_iters": tune_iters,
        "nsamples": nsamples,
        "seqlen": seqlen,
        # Recorded so a build says what it was calibrated on (Kolibri-1's does not), and so
        # `resume.derive_run_key` can rebuild a non-default corpus's key.
        "calib_corpus": calib_corpus,
        "avg_sqnr_db": round(avg_sqnr, 2),
        "n_quantized_layers": len(all_sqnr),
        "total_time_s": round(total_time, 1),
        "source_model": model_name,
    }
    with open(os.path.join(output_dir, "quantize_config.json"), "w") as f:
        json.dump(quant_meta, f, indent=2)

    # 4b. Per-layer quality breakdown (sqnr / Hessian-weighted proxy_loss / bpw / shape).
    # The average alone hides which matrices a low bpw actually destroys — at 2 bpw the
    # damage is very unevenly distributed, and that distribution is what decides whether
    # mixed-bpw is worth trying. Written unconditionally: it is small and a run that
    # didn't record it cannot be asked afterwards.
    if all_layer_metrics:
        with open(os.path.join(output_dir, "layer_metrics.json"), "w") as f:
            json.dump(all_layer_metrics, f, indent=2, sort_keys=True)
        print(f"  wrote layer_metrics.json ({len(all_layer_metrics)} matrices)")

    # 5a. Save processor for multimodal models (e.g. Gemma-4 needs
    # processor_config.json so vLLM/sglang can load via the gemma4_mm
    # path). AutoProcessor.from_pretrained raises for pure text models;
    # swallow that — non-multimodal models legitimately have no
    # processor.
    #
    # Order matters: save the processor BEFORE the tokenizer fixup
    # block below. ``Processor.save_pretrained`` writes its bundled
    # tokenizer files, which we then overwrite with the corrected
    # tokenizer.json (preserving the source pre_tokenizer/decoder).
    try:
        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(model_name)
        processor.save_pretrained(output_dir)
        print(f"  saved processor ({type(processor).__name__})")
    except (ValueError, OSError, ImportError, KeyError):
        # ValueError: model has no processor (typical for text-only LMs)
        # OSError:    no processor_config.json on hub
        # ImportError/KeyError: AutoProcessor can't infer the class
        pass

    # 5b. Save tokenizer, preserving the original tokenizer.json
    # pre_tokenizer and decoder which save_pretrained may corrupt (e.g.
    # Sequence(ByteLevel) can be flattened to plain ByteLevel or
    # replaced with Metaspace).
    src_tok_json = None
    try:
        from huggingface_hub import hf_hub_download
        src_path = hf_hub_download(model_name, "tokenizer.json",
                                   subfolder=_tokenizer_subfolder(profile, trust_remote_code))
        with open(src_path) as f:
            src_tok_json = json.load(f)
    except Exception:
        pass

    tokenizer.save_pretrained(output_dir)

    # Restore pre_tokenizer and decoder from the source tokenizer.json
    tok_json_path = os.path.join(output_dir, "tokenizer.json")
    if src_tok_json and os.path.exists(tok_json_path):
        with open(tok_json_path) as f:
            saved_tok = json.load(f)
        saved_tok["pre_tokenizer"] = src_tok_json["pre_tokenizer"]
        saved_tok["decoder"] = src_tok_json["decoder"]
        with open(tok_json_path, "w") as f:
            json.dump(saved_tok, f, ensure_ascii=False)

    # Strip tokenizer_class only if it references an external library class
    # (e.g., "TokenizersBackend" from the tokenizers lib, not transformers).
    # Keep known-good classes like GPT2Tokenizer, GPT2TokenizerFast, etc.
    _KEEP_TOKENIZER_CLASSES = {
        "GPT2Tokenizer", "GPT2TokenizerFast",
        "LlamaTokenizer", "LlamaTokenizerFast",
        "PreTrainedTokenizerFast",
    }
    tc_path = os.path.join(output_dir, "tokenizer_config.json")
    if os.path.exists(tc_path):
        with open(tc_path) as f:
            tc = json.load(f)
        tok_cls = tc.get("tokenizer_class")
        if tok_cls and tok_cls not in _KEEP_TOKENIZER_CLASSES:
            tc.pop("tokenizer_class")
            with open(tc_path, "w") as f:
                json.dump(tc, f, indent=2)

    # 5c. The base model's stop tokens and sampling, and any licence text its licence
    # requires derivatives to carry, all unchanged (see the helpers for why).
    _copy_generation_config(model_name, output_dir)
    _copy_license_files(model_name, output_dir)

    print(f"Done! Saved to {output_dir}")
    print(f"  model.safetensors: {os.path.getsize(os.path.join(output_dir, 'model.safetensors')) / 1e6:.1f} MB")
    print(f"  config.json: quantization_config.quant_method = 'glq'")

    return avg_sqnr


# ---- CLI ----

#: What `glq-quantize` produces when the user names no codebook. Trellis (QTIP TCQ) has been
#: the recommended path since v0.7 and is stronger where bits are scarcest — SmolLM3-3B at
#: 2 bpw is PPL 11.94 against 13.79 for the lattice. It takes uniform integer bit-rates only;
#: fractional and per-layer mixed precision remain an e8_shell/e8p feature.
DEFAULT_CODEBOOK = "trellis"

#: 3INST, not `hyb`. The fused CUDA kernels consume a 3INST checkpoint; a hyb one serves
#: through the pure-torch decode — "correct but materially slower" — so defaulting to hyb
#: while defaulting to trellis would ship checkpoints with no fast path. Quality is a wash:
#: 3INST-4 matches HYB-4 on SQNR and PPL.
DEFAULT_TRELLIS_VARIANT = "3inst"


def default_trellis_variant() -> str:
    """The trellis variant to encode with. `GLQ_TRELLIS_VARIANT` still overrides."""
    return os.environ.get("GLQ_TRELLIS_VARIANT") or DEFAULT_TRELLIS_VARIANT


def _reject_mixed_trellis(*, codebook_type, mixed_precision, bpw, bpw_map, has_range):
    """Trellis takes a uniform integer rate or an explicit per-layer map of integer rates; it
    has no allocator for a fractional or ranged target. Say so, and say what does.

    This matters more now that trellis is the default: `--bpw 3.5` used to work without any
    flag, so the refusal has to name the codebook that still supports it or it reads as a
    lost feature.
    """
    if codebook_type != "trellis" or not mixed_precision or isinstance(bpw, dict):
        return     # a per-layer map of integer rates: validate_trellis_bpw_map checks it
    raise ValueError(
        "--codebook trellis requires a uniform integer bpw (2-8) or a per-layer map of "
        f"integer rates (--bpw-map); got {bpw!r}{' with min/max range' if has_range else ''}. "
        "A fractional or ranged target needs the sensitivity allocator, which only the "
        "lattice codebooks have: use --codebook e8_shell (or e8p), or write the map yourself."
    )


def build_parser():
    """The `glq-quantize` CLI.

    Split out of main() so the defaults can be asserted without running a
    quantization — which is how the codebook default is pinned in tests.
    """
    parser = argparse.ArgumentParser(description="Quantize a model with GLQ")
    parser.add_argument("--model", type=str, required=True,
                        help="HuggingFace model ID or local path")
    parser.add_argument("--output", type=str, required=True,
                        help="Output directory for quantized model")
    parser.add_argument("--bpw", type=float, default=2,
                        help="Bits per weight: 2, 3, 4 (uniform) or "
                             "fractional like 2.5 (auto mixed-precision)")
    parser.add_argument("--mtp-bpw", type=int, default=None,
                        help="quantize the multi-token-prediction draft head at this bpw "
                             "(0 = the model's own); omit to leave it alone. Needs "
                             "--streaming, the only mode the head reaches the checkpoint in. "
                             "Quantizing it is what makes vLLM --speculative-config loadable: "
                             "unquantized the head is 4.69 GiB of bf16 experts that must be "
                             "materialised on the GPU before any --cpu-offload-gb can move "
                             "it. Raising this trades footprint for draft acceptance rate")
    parser.add_argument("--embed-bpw", type=int, default=None,
                        help="code the token embedding as a GLQ row-lookup table at this "
                             "bpw (trellis, 2-8); omit to keep it bf16. Only for a model "
                             "whose source has joint_head_config.json (Cloudflare/"
                             "clef-flash), and needs --streaming")
    parser.add_argument("--lm-head-bpw", type=int, default=None,
                        help="code lm_head as a GLQ row-lookup table at this bpw (trellis, "
                             "2-8); omit to keep it bf16. Only for a model that reads "
                             "lm_head row by row instead of multiplying by it: its source "
                             "has joint_head_config.json (Cloudflare/clef-flash). Needs "
                             "--streaming")
    parser.add_argument("--bpw-map", type=str, default=None,
                        help="JSON file with per-layer bpw assignment "
                             "(overrides --bpw)")
    parser.add_argument("--min-bpw", type=int, default=None, choices=[2, 3, 4, 5, 6, 7, 8],
                        help="Minimum per-layer bpw for mixed-precision "
                             "(triggers auto-allocation)")
    parser.add_argument("--max-bpw", type=int, default=None, choices=[2, 3, 4, 5, 6, 7, 8],
                        help="Maximum per-layer bpw for mixed-precision "
                             "(triggers auto-allocation)")
    parser.add_argument("--tune-iters", type=int, default=0,
                        help="LDLQ refinement iterations")
    parser.add_argument("--nsamples", type=int, default=128,
                        help="Number of calibration samples (default 128; <64 may degrade quality)")
    parser.add_argument("--seqlen", type=int, default=2048,
                        help="Calibration sequence length")
    parser.add_argument("--calib-corpus", type=str, default=DEFAULT_CALIB_CORPUS,
                        choices=sorted(_CALIB_CORPORA),
                        help="Calibration corpus (default %(default)s, English). "
                             "'wikipedia-de-en' splits the budget evenly between German "
                             "and English — for a bilingual MoE, the corpus decides which "
                             "experts get a real Hessian at all")
    parser.add_argument("--device", type=str, default="cuda",
                        choices=["cuda", "cpu"])
    parser.add_argument("--trust-remote-code", action="store_true",
                        help="Allow custom model code from HF Hub")
    parser.add_argument("-r", "--resume", action="store_true",
                        help="Resume from per-layer checkpoints: skip layers already "
                             "quantized, replaying the calibration forward through them. "
                             "Refuses a checkpoint written with different settings.")
    parser.add_argument("--resume-bucket", type=str, default=None,
                        help="Private S3 bucket for per-layer checkpoints (default "
                             "$GLQ_RESUME_BUCKET). Credentials come from the instance "
                             "profile; never pass a key here. Omit for local-only.")
    parser.add_argument("--resume-prefix", type=str, default=None,
                        help="Key prefix within the bucket (default <output>/<run_key>).")
    parser.add_argument("--streaming", action="store_true",
                        help="Load weights layer-by-layer from safetensors "
                             "(for models exceeding system RAM)")
    parser.add_argument("--workers", type=int, default=0,
                        help="Parallel workers for CPU quantization "
                             "(0=auto, 1=sequential, ignored on GPU)")
    parser.add_argument("--expert-devices", type=str, default=None,
                        help="quantize MoE routed experts on several identical GPUs: 'auto' "
                             "(every visible card of the --device model) or a list such as "
                             "cuda:0,cuda:1. Off by default, so two quantizes pinned with "
                             "CUDA_VISIBLE_DEVICES never share a card. Trellis only; the "
                             "checkpoint is byte-identical to a one-GPU run, and "
                             "GLQ_QUANT_EXPERT_WORKERS becomes per device")
    parser.add_argument("--codebook", type=str, default=DEFAULT_CODEBOOK,
                        choices=["e8_shell", "e8_relaxed", "e8p", "trellis"],
                        help="Codebook variant: e8_shell (optimal ball; the only path for "
                             "fractional/mixed bpw), "
                             "e8_relaxed (D~8 for KV), e8p (QuIP# padded-D̂8 + RVQ, "
                             "tensor-core decode, bpw 2-8), trellis (QTIP TCQ — dim-256 "
                             "trellis, THE DEFAULT, best low-bpw quality, uniform integer bpw only; "
                             "GLQ_TRELLIS_VARIANT=hyb|3inst, default 3inst).")
    parser.add_argument("--codebook-size", type=int, default=None,
                        help="E8 codebook entry count. Default 65 536 "
                             "(shells 0-5 in full + 8 655 from shell 6). "
                             "Use 4096 for v0.5 shared-memory-resident "
                             "attention kernel (64 KB fp16 fits Blackwell "
                             "per-CTA smem). Truncation is shell-sorted "
                             "(smaller values drop high-norm vectors).")
    return parser


def main():
    # Quantizing a 3B takes 30-40 min and its only progress signal is these prints. When
    # stdout is a pipe (every box run redirects to a log) Python block-buffers at ~8 KB, so
    # the log sits empty for many minutes and then dumps in bursts — indistinguishable from
    # a hung job, which matters when spot boxes get reclaimed mid-run. `stdbuf -oL` does NOT
    # fix this: it adjusts libc buffering, below Python's own layer. Line-buffering here
    # fixes all 42 print() sites at once and works no matter how the caller invokes us.
    try:
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):        # non-TextIO stdout (pytest capture etc.)
        pass

    parser = build_parser()
    args = parser.parse_args()

    # Determine bpw: explicit map, fractional target, or uniform int
    if args.bpw_map:
        with open(args.bpw_map) as f:
            bpw_arg = json.load(f)
    elif args.bpw != int(args.bpw):
        bpw_arg = args.bpw  # fractional → auto mixed-precision
    else:
        bpw_arg = int(args.bpw)

    quantize(
        model_name=args.model,
        output_dir=args.output,
        bpw=bpw_arg,
        min_bpw=args.min_bpw,
        max_bpw=args.max_bpw,
        tune_iters=args.tune_iters,
        nsamples=args.nsamples,
        seqlen=args.seqlen,
        device=args.device,
        trust_remote_code=args.trust_remote_code,
        streaming=args.streaming,
        workers=args.workers,
        codebook_size=args.codebook_size,
        codebook_type=args.codebook,
        resume=args.resume,
        resume_bucket=args.resume_bucket,
        resume_prefix=args.resume_prefix,
        mtp_bpw=args.mtp_bpw,
        calib_corpus=args.calib_corpus,
        expert_devices=args.expert_devices,
        embed_bpw=args.embed_bpw,
        lm_head_bpw=args.lm_head_bpw,
    )


if __name__ == "__main__":
    main()
