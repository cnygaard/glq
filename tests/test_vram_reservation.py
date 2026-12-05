"""A second server on the same card: the planner sizes the first one around a reservation.

glq-code's review mode can run a separate rater (clef-flash) beside the worker. vLLM sizes each
server from `--gpu-memory-utilization`, a fraction of the WHOLE card, and refuses to start when
less than that fraction is free. So the worker must be planned as if the rater's bytes were
already gone: its KV headroom, its window, its expert offload and arena, its pool, and the fit
check that refuses it. `reserved_bytes` is that figure; 0 leaves every plan as it was.

Pure planning, no GPU and no network.
"""
from __future__ import annotations

import pytest

from glq import fit
from glq.installer.discovery import Checkpoint
from glq.supervisor import (_MAX_UTILIZATION, VllmSupervisor, _fraction_arg,
                            kv_headroom_bytes, max_utilization, plan_gpu_memory_utilization)

GIB = 1024 ** 3
#: A reservation of the size a clef-flash rater needs; the exact figure lives in
#: `glq.switchyard_rater` and is not what these tests are about.
R = 9 * GIB
#: A dense model with no profile, so every figure is the envelope one.
DENSE = "example-org/dense-27b-GLQ-trellis-3inst-4bpw"
#: Lightning 4 bpw, as `tests/test_hardware_grid.py` records it: MoE with offloadable experts.
LIGHTNING = dict(model="xv0y5ncu/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GLQ-trellis-3inst-4bpw",
                 weights_bytes=19588131448, expert_offload_bytes=14971017400,
                 nontext_bytes=2670652160, model_max_len=262144)


def _code_sup(vram_gib, reserved=0, **facts):
    """A supervisor as glq-code builds it: one stream, a 16,384 floor."""
    kw = dict(model=DENSE, weights_bytes=int(17 * GIB), model_max_len=262144)
    kw.update(facts)
    return VllmSupervisor(device="cuda", serve=False, vram_bytes=int(vram_gib * GIB),
                          ram_bytes=64 * GIB, max_model_len_floor=16384, max_num_seqs=1,
                          window_concurrency=1, reserved_bytes=reserved, **kw)


def _argv_fraction(sup):
    argv = sup.argv()
    return float(argv[argv.index("--gpu-memory-utilization") + 1])


# ---- the arithmetic ------------------------------------------------------------------------

@pytest.mark.parametrize("vram_gib", (24, 31.4, 48, 95.6))
@pytest.mark.parametrize("resident_gib", (2, 15, 30))
def test_the_headroom_drops_by_exactly_the_reservation(vram_gib, resident_gib):
    resident, vram = int(resident_gib * GIB), int(vram_gib * GIB)
    for overhead in (None, int(1.5 * GIB)):
        alone = kv_headroom_bytes(resident, vram, overhead)
        assert kv_headroom_bytes(resident, vram, overhead, reserved_bytes=R) == alone - R


def test_a_zero_reservation_is_the_plan_without_one():
    assert kv_headroom_bytes(15 * GIB, 32 * GIB, reserved_bytes=0) == \
        kv_headroom_bytes(15 * GIB, 32 * GIB)
    assert plan_gpu_memory_utilization(weights_bytes=15 * GIB, vram_bytes=32 * GIB,
                                       reserved_bytes=0) == \
        plan_gpu_memory_utilization(weights_bytes=15 * GIB, vram_bytes=32 * GIB)
    assert max_utilization(32 * GIB) == _MAX_UTILIZATION
    assert max_utilization(None, R) == _MAX_UTILIZATION


def test_the_cap_is_what_the_card_allows_less_the_reservation():
    assert max_utilization(32 * GIB, R) == pytest.approx(_MAX_UTILIZATION - 9 / 32)


def test_the_pool_never_reaches_into_the_reservation():
    """A plan that wants the whole card gets what is left beside the second server."""
    vram = 32 * GIB
    util = plan_gpu_memory_utilization(weights_bytes=20 * GIB, vram_bytes=vram,
                                       kv_bytes=10 * GIB, reserved_bytes=R)
    assert util * vram + R <= _MAX_UTILIZATION * vram + 1


def test_the_045_floor_yields_to_the_cap():
    """0.45 is a floor for a model alone on the card. Beside a reservation that leaves less than
    that, the floor would make vLLM refuse to start, so the cap wins."""
    vram = 24 * GIB
    util = plan_gpu_memory_utilization(weights_bytes=2 * GIB, vram_bytes=vram,
                                       reserved_bytes=14 * GIB)
    assert util == pytest.approx(_MAX_UTILIZATION - 14 / 24)
    assert util < 0.45


def test_the_command_line_fraction_never_rounds_past_the_cap():
    """`_fraction_arg` rounds up to three decimals; against a cap that is not itself a
    three-decimal number, rounding up would ask for a few MB of the reservation."""
    cap = max_utilization(32 * GIB, R)          # 0.63875
    arg = _fraction_arg(cap, cap)
    assert float(arg) <= cap
    assert arg == "0.638"
    # Unchanged without one.
    assert _fraction_arg(0.35) == "0.35"
    assert _fraction_arg(0.99) == "0.92"


# ---- the supervisor ------------------------------------------------------------------------

def test_the_supervisor_keeps_the_reservation_and_serves_inside_what_is_left():
    vram = 31.4 * GIB
    sup = _code_sup(31.4, R)
    assert sup.reserved_bytes == R
    assert sup.gpu_memory_utilization <= max_utilization(int(vram), R) + 1e-12
    assert _argv_fraction(sup) * vram + R <= _MAX_UTILIZATION * vram + 1


def test_the_window_is_planned_beside_the_reservation():
    """14 GiB on a 31.4 GiB card: alone, the headroom (10.47 GiB) holds a 262,144 window;
    9 GiB less (1.47 GiB) holds 32,768."""
    facts = dict(weights_bytes=14 * GIB)
    alone, beside = _code_sup(31.4, **facts), _code_sup(31.4, R, **facts)
    assert alone.max_model_len == 262144
    assert beside.max_model_len == 32768


def test_a_bigger_reservation_never_grows_the_window_or_the_pool():
    prev = None
    for gib in (0, 4, 8, 12):
        sup = _code_sup(48, gib * GIB)
        cur = (sup.max_model_len, sup.gpu_memory_utilization)
        if prev is not None:
            assert cur[0] <= prev[0] and cur[1] <= prev[1] + 1e-12, (gib, prev, cur)
        prev = cur


def test_moe_offload_deepens_to_make_room_for_the_reservation():
    """Lightning 4 bpw is 16.92 GiB resident: alone on 31.4 GiB nothing leaves the card; beside
    9 GiB, experts go to host so the floor window still fits."""
    alone = _code_sup(31.4, **LIGHTNING)
    beside = _code_sup(31.4, R, **LIGHTNING)
    assert alone.expert_offload_gib == 0
    assert beside.expert_offload_gib > 0
    r = fit.check_fit(beside, ram_bytes=64 * GIB, swap_bytes=0, floor=16384)
    assert r.fits is True, (r.reason, r.vram_short_bytes / GIB)
    assert _argv_fraction(beside) * 31.4 * GIB + R <= _MAX_UTILIZATION * 31.4 * GIB + 1


# ---- the fit check and the menu ------------------------------------------------------------

def test_the_fit_check_judges_the_worker_beside_the_reservation():
    """21 GiB of dense weights fits a 31.4 GiB card alone (3.26 GiB of KV headroom against a
    2 GiB floor), and is refused beside 9 GiB, with the shortfall the reservation caused."""
    facts = dict(weights_bytes=21 * GIB)
    alone = fit.check_fit(_code_sup(31.4, **facts), ram_bytes=64 * GIB, swap_bytes=0,
                          floor=16384)
    beside = fit.check_fit(_code_sup(31.4, R, **facts), ram_bytes=64 * GIB, swap_bytes=0,
                           floor=16384)
    assert alone.fits is True
    assert beside.fits is False and beside.reason == "vram"
    assert beside.headroom_bytes == alone.headroom_bytes - R
    assert beside.vram_short_bytes == beside.kv_floor_bytes - beside.headroom_bytes
    assert beside.reserved_bytes == R


def test_a_refusal_names_the_reservation():
    beside = fit.check_fit(_code_sup(31.4, R, weights_bytes=21 * GIB),
                           ram_bytes=64 * GIB, swap_bytes=0, floor=16384)
    text = "\n".join(fit.refusal_lines(beside))
    assert "9.00 GiB reserved" in text


def test_the_menu_judges_with_the_reservation():
    ck = Checkpoint("example-org/dense-21b-GLQ-trellis-3inst-4bpw", 21 * GIB, True,
                    False, 0, 0, 0)
    kw = dict(vram_bytes=int(31.4 * GIB), ram_bytes=64 * GIB, swap_bytes=0, concurrency=1,
              floor=16384, device="cuda")
    [alone] = fit.fit_ranked([ck], **kw)
    [beside] = fit.fit_ranked([ck], reserved_bytes=R, **kw)
    assert alone.fits is True
    assert beside.fits is False and not beside.recommended
