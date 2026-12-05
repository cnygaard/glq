"""glq-code review mode's separate rater: clef-flash beside the worker on cards above 24 GiB.

On a card of 24 GiB or less the worker rates its own answers, as before. Above that a second
vLLM server runs a clef-flash GLQ build as the rater, and the worker is planned around its
measured footprint (`VllmSupervisor(reserved_bytes=...)`). The largest build the worker still
fits beside is used; when none fits, `auto` falls back to self-rating.

Pure planning, no GPU and no network.
"""
from __future__ import annotations

import pytest

from glq import fit
from glq import switchyard_rater as swrt
from glq.supervisor import _MAX_UTILIZATION, VllmSupervisor, WINDOW_OFFLOAD_MAX_EXTRA_GIB
from glq.tooling import judge_request, preferred_dtype, tool_serve_args

GIB = 1024 ** 3
#: As `tests/test_fit_preflight.py` records it: the Hub's safetensors bytes.
ARETE = dict(model="xv0y5ncu/Arete-27B-GLQ-trellis-3inst-4bpw", weights_bytes=18_236_907_824,
             model_max_len=262144)
SMOL = dict(model="xv0y5ncu/SmolLM3-3B-trellis-3inst-4bpw-kernel", weights_bytes=1_935_670_232,
            model_max_len=65536)
#: nvidia-smi `memory.total` as GiB: L4, 24 GB desktop cards, RTX 5090, RTX PRO 4500, a
#: 48 GB card, RTX PRO 6000.
SMALL = (22.49, 23.6, 23.99, 24.0)
LARGE = (31.4, 31.86, 47.4, 95.6)


def _worker(vram_gib, reserved=0, **facts):
    """The worker as glq-code plans it (`code.main`)."""
    return VllmSupervisor(device="cuda", serve=False, vram_bytes=int(vram_gib * GIB),
                          ram_bytes=64 * GIB, max_model_len_floor=16384, max_num_seqs=1,
                          window_concurrency=1,
                          window_offload_extra_gib=WINDOW_OFFLOAD_MAX_EXTRA_GIB,
                          reserved_bytes=reserved, **facts)


def _judge(sup):
    return fit.check_fit(sup, ram_bytes=64 * GIB, swap_bytes=0, floor=16384)


def _choose(vram_gib, facts, choice="auto"):
    builds, _ = swrt.candidates(choice, vram_bytes=int(vram_gib * GIB), serve=True,
                                util_given=False)
    return swrt.choose(builds, lambda r: _worker(vram_gib, r, **facts), _judge)


# ---- which cards get a separate rater ------------------------------------------------------

@pytest.mark.parametrize("vram_gib", SMALL)
def test_a_card_of_24_gib_or_less_rates_with_the_worker(vram_gib):
    builds, note = swrt.candidates("auto", vram_bytes=int(vram_gib * GIB), serve=True,
                                   util_given=False)
    assert builds == ()
    assert "24 GiB" in note


@pytest.mark.parametrize("vram_gib", LARGE)
def test_a_larger_card_tries_clef_largest_build_first(vram_gib):
    builds, note = swrt.candidates("auto", vram_bytes=int(vram_gib * GIB), serve=True,
                                   util_given=False)
    assert builds == swrt.RATER_BUILDS and note == ""
    assert [b.bpw for b in builds] == sorted((b.bpw for b in builds), reverse=True)
    assert all("clef-flash" in b.repo for b in builds)


@pytest.mark.parametrize("kw,word", [
    (dict(serve=False, util_given=False, vram_bytes=96 * GIB), "--no-serve"),
    (dict(serve=True, util_given=True, vram_bytes=None), "--gpu-memory-utilization"),
    (dict(serve=True, util_given=False, vram_bytes=None), "could not read"),
])
def test_without_a_plan_for_two_servers_the_worker_rates_itself(kw, word):
    builds, note = swrt.candidates("auto", **kw)
    assert builds == () and word in note


def test_self_always_rates_with_the_worker():
    builds, note = swrt.candidates("self", vram_bytes=96 * GIB, serve=True, util_given=False)
    assert builds == () and "--switchyard-rater self" in note


def test_clef_is_tried_on_a_24_gib_card_when_asked_for():
    builds, _ = swrt.candidates("clef", vram_bytes=int(23.6 * GIB), serve=True,
                                util_given=False)
    assert builds == swrt.RATER_BUILDS


def test_an_unknown_choice_is_refused():
    with pytest.raises(ValueError):
        swrt.candidates("judge", vram_bytes=96 * GIB, serve=True, util_given=False)


# ---- the reservation -----------------------------------------------------------------------

def test_each_build_reserves_its_measured_peak_plus_a_margin():
    for b in swrt.RATER_BUILDS:
        assert b.reserved_bytes == b.peak_bytes + swrt.RESERVE_MARGIN_BYTES
        assert b.peak_bytes > b.loaded_bytes > 0


def test_a_smaller_build_reserves_less():
    reserved = [b.reserved_bytes for b in swrt.RATER_BUILDS]
    assert reserved == sorted(reserved, reverse=True)


@pytest.mark.parametrize("vram_gib", LARGE)
def test_the_rater_s_fraction_covers_its_reservation_with_no_floor(vram_gib):
    vram = int(vram_gib * GIB)
    for b in swrt.RATER_BUILDS:
        util = swrt.rater_utilization(b, vram)
        assert util * vram >= b.reserved_bytes
        assert util == round(util, 3)
        assert util < 0.45 or vram_gib < 30


# ---- choosing a build ----------------------------------------------------------------------

@pytest.mark.parametrize("vram_gib", LARGE)
def test_arete_4bpw_rates_with_the_4bpw_build_on_every_larger_card(vram_gib):
    """glq-code's default pick from 24 GB up. On 32 GB its window drops to the 16,384 floor
    beside the rater (65,536 alone)."""
    build, worker, refused = _choose(vram_gib, ARETE)
    assert build is swrt.RATER_BUILDS[0] and refused == []
    assert worker.reserved_bytes == build.reserved_bytes
    if vram_gib < 32:
        assert (_worker(vram_gib, **ARETE).max_model_len, worker.max_model_len) == \
            (65536, 16384)


def test_a_smaller_build_is_used_when_the_largest_leaves_the_worker_short():
    """17 GiB of dense weights on an RTX PRO 4500: 7.80 GiB of KV headroom alone, 1.00 beside
    the 4 bpw rater (short of the 2 GiB floor), 3.13 beside the 2 bpw one."""
    facts = dict(model="example-org/dense-27b-GLQ-trellis-3inst-4bpw", weights_bytes=17 * GIB,
                 model_max_len=262144)
    build, worker, refused = _choose(31.86, facts)
    assert [b for b, _ in refused] == [swrt.RATER_BUILDS[0]]
    assert refused[0][1].reason == "vram"
    assert build is swrt.RATER_BUILDS[1]
    assert _judge(worker).fits is True


def test_no_build_when_the_worker_fits_beside_none():
    """Arete-27B 5 bpw on an RTX PRO 4500: it fits alone, beside no clef build."""
    facts = dict(ARETE, model="xv0y5ncu/Arete-27B-GLQ-trellis-3inst-5bpw",
                 weights_bytes=21_277_885_240)
    build, worker, refused = _choose(31.86, facts)
    assert build is None and worker is None
    assert [b for b, _ in refused] == list(swrt.RATER_BUILDS)
    assert _judge(_worker(31.86, **facts)).fits is True


def test_an_unsized_worker_gets_no_second_server():
    """Unknown weights cannot be planned beside anything: `check_fit` says None, not True."""
    facts = dict(model=ARETE["model"], weights_bytes=None, model_max_len=262144)
    build, _, _ = _choose(95.6, facts)
    assert build is None


@pytest.mark.parametrize("vram_gib", LARGE)
@pytest.mark.parametrize("facts", (ARETE, SMOL), ids=("arete", "smollm3"))
def test_the_two_servers_never_ask_for_more_than_the_card_allows(vram_gib, facts):
    build, worker, _ = _choose(vram_gib, facts)
    if build is None:
        return
    vram = int(vram_gib * GIB)
    argv = worker.argv()
    util = float(argv[argv.index("--gpu-memory-utilization") + 1])
    assert util * vram + build.reserved_bytes <= _MAX_UTILIZATION * vram + 1
    alone = _worker(vram_gib, **facts)
    assert worker.max_model_len <= alone.max_model_len


# ---- the rater's server --------------------------------------------------------------------

def _rater(build=None, vram_gib=31.86, port=8123, tmp_path=None):
    return swrt.rater_supervisor(build or swrt.RATER_BUILDS[0], vram_bytes=int(vram_gib * GIB),
                                 port=port, log_path=tmp_path / "vllm-rater.log"
                                 if tmp_path else None, device="cuda")


def _flag(argv, name):
    return argv[argv.index(name) + 1]


def test_the_rater_serves_one_short_request_at_a_time_in_bf16(tmp_path):
    sup = _rater(tmp_path=tmp_path)
    argv = sup.argv()
    assert argv[2] == swrt.RATER_BUILDS[0].repo
    assert _flag(argv, "--dtype") == "bfloat16"
    assert _flag(argv, "--max-model-len") == str(swrt.RATER_MAX_MODEL_LEN)
    assert _flag(argv, "--max-num-seqs") == "1"
    assert _flag(argv, "--kv-cache-memory-bytes") == swrt.RATER_KV_CACHE
    assert _flag(argv, "--max-num-batched-tokens") == str(swrt.RATER_PREFILL_TOKENS)
    assert _flag(argv, "--limit-mm-per-prompt") == '{"image": 0, "video": 0}'
    assert float(_flag(argv, "--gpu-memory-utilization")) == \
        swrt.rater_utilization(swrt.RATER_BUILDS[0], int(31.86 * GIB))
    assert "--tool-call-parser" not in argv and "--enable-auto-tool-choice" not in argv


def test_the_rater_has_its_own_port_and_log(tmp_path):
    sup = _rater(port=8123, tmp_path=tmp_path)
    assert _flag(sup.argv(), "--port") == "8123"
    assert sup.base_url == "http://127.0.0.1:8123/v1"
    assert sup.log_path == tmp_path / "vllm-rater.log"


def test_the_rater_s_log_defaults_beside_the_worker_s(monkeypatch, tmp_path):
    monkeypatch.setenv("GLQ_HOME", str(tmp_path))
    assert _rater().log_path == tmp_path / "vllm-rater.log"


def test_a_free_port_is_not_the_worker_s():
    port = swrt.free_port(avoid=(8000,))
    assert port != 8000 and 1024 <= port <= 65535


# ---- the clef profile ----------------------------------------------------------------------

@pytest.mark.parametrize("build", swrt.RATER_BUILDS, ids=lambda b: f"{b.bpw}bpw")
def test_clef_is_served_bf16_with_reasoning_off_and_never_as_a_worker(build):
    assert preferred_dtype(build.repo, "cuda") == "bfloat16"
    assert judge_request(build.repo)[0] == swrt.THINKING_OFF
    assert tool_serve_args(build.repo) is None
