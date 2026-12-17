"""Per-model serving settings: what every lookup answers, frozen, so a refactor cannot move it.

`glq/tooling.py` held seven family tables, each with its own substring loop (tool parser,
text-only load, thinks-by-default, plugin, DSpark drafter, sampling, fp16 denylist), and
`supervisor.kv_cost` an eighth. A model's settings were spread over all of them, and glq-chat
and glq-code each assembled their own subset by hand.

`tests/fixtures/serve_profiles_golden.json` records, for every case below, the answer of every
public lookup as the code gave it on main 3f80b7e, BEFORE those tables became one. The test
asserts each answer is unchanged. Regenerate only for a deliberate behaviour change, and name
the change in the commit:

    python tests/test_serve_profiles.py --regen
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

GOLDEN = Path(__file__).parent / "fixtures" / "serve_profiles_golden.json"

#: Hub ids (and ids that look like box paths but do not exist, which match on the name alone).
IDS = [
    # gemma-4
    "xv0y5ncu/gemma-4-26B-A4B-it-GLQ-trellis-3inst-4bpw",
    "xv0y5ncu/gemma-4-E2B-it-GLQ-trellis-3inst-4bpw",
    "google/gemma-4-26B-A4B-it",
    "XV0Y5NCU/Gemma-4-26B-A4B-IT-GLQ-4BPW",
    # Qwen
    "xv0y5ncu/Qwen3.5-0.8B-GLQ-trellis-3inst-4bpw",
    "xv0y5ncu/Qwen3.8-27B-GLQ-trellis-3inst-4bpw",
    "xv0y5ncu/Qwen3.8-Flash-Next-GLQ-trellis-3inst-3bpw-ple4",
    "Qwen/Qwen3.8-27B",
    # Arete-27B: a Qwen3.8-27B fine-tune whose name does not say so
    "xv0y5ncu/Arete-27B-GLQ-trellis-3inst-5bpw",
    "NousResearch/Arete-27B",
    "/opt/dlami/nvme/Arete-27B-GLQ-trellis-3inst-5bpw",
    "NousResearch/Arete-9B",
    # SmolLM
    "xv0y5ncu/SmolLM3-3B-trellis-3inst-6bpw",
    "HuggingFaceTB/SmolLM3-3B",
    "xv0y5ncu/SmolLM2-360M-Instruct-trellis-3inst-4bpw",
    # Kolibri
    "xv0y5ncu/Kolibri-1-GLQ-trellis-3inst-3bpw",
    "Aleph-Alpha/Kolibri-1",
    "someorg/Kolibri-2-Preview",
    # Kolibri 1.1: its own line (`kolibri-1` is a substring of its name)
    "xv0y5ncu/Kolibri-1.1-GLQ-trellis-3inst-3bpw",
    "Aleph-Alpha/Kolibri-1.1",
    # Nemotron 3.5 and its neighbours
    "xv0y5ncu/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GLQ-trellis-3inst-4bpw",
    "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
    "xv0y5ncu/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GLQ-trellis-3inst-3bpw",
    "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B",
    "someorg/Nemotron-3.5-Nano-VL-8B",
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
    "nvidia/Llama-3_3-Nemotron-Super-49B-v1_5",
    # GLM
    "xv0y5ncu/GLM-5.3-Flash-GLQ-trellis-3inst-4bpw",
    "zai-org/GLM-5.3-Flash",
    "nvidia/GLM-5.3-Flash-NVFP4",
    "someorg/glm5-local-name",
    "zai-org/GLM-4.7",
    "THUDM/glm-4-9b-chat",
    # Mistral (dtype only)
    "mistralai/Ministral-3-3B-Reasoning-2512",
    "mistralai/Devstral-Small-2-24B-Instruct-2512",
    "xv0y5ncu/Ministral-3-3B-GLQ-trellis-3inst-4bpw",
    "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
    # LFM2 (LiquidAI)
    "xv0y5ncu/LFM2-8B-A1B-GLQ-trellis-3inst-4bpw",
    "LiquidAI/LFM2-8B-A1B",
    # unknown
    "someorg/BrandNewArch-9B-GLQ-4bpw",
    "",
]

#: Local checkpoints, named by whoever copied them: `(dir name, config.json or None)`. The names
#: carry no family on purpose, so only the config can tell (a None config means no file; a
#: string is written verbatim, to cover an unreadable one).
LOCAL = {
    "lightning30b-glq-3bpw": {"model_type": "nemotron_h",
                              "architectures": ["NemotronHForCausalLM"]},
    "flash-box-copy": {"model_type": "glm5_next",
                       "architectures": ["Glm5NextForConditionalGeneration"]},
    "q27-copy": {"model_type": "qwen3_5", "architectures": ["Qwen3_5ForConditionalGeneration"]},
    "g4-local": {"model_type": "gemma4", "architectures": ["Gemma4ForConditionalGeneration"]},
    "liquid-box-copy": {"model_type": "lfm2_moe", "architectures": ["Lfm2MoeForCausalLM"]},
    "k11-box-copy": {"model_type": "kolibri1_1", "architectures": ["Kolibri1_1ForCausalLM"]},
    "my-nemotron-build": None,
    "plain-build": None,
    "broken-config": "{not json",
}


def _make_local(root: Path, name: str) -> str:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    cfg = LOCAL[name]
    if isinstance(cfg, dict):
        (d / "config.json").write_text(json.dumps(cfg))
    elif isinstance(cfg, str):
        (d / "config.json").write_text(cfg)
    return str(d)


def _snapshot(model_id: str, templates_dir: Path) -> dict:
    """Every public per-model lookup's answer for `model_id`, as JSON-able values."""
    from glq import tooling as T
    from glq.supervisor import kv_cost

    tdir = str(templates_dir)

    def norm(v):
        if isinstance(v, (list, tuple)):
            return [norm(x) for x in v]
        if isinstance(v, dict):
            return {k: norm(x) for k, x in v.items()}
        if isinstance(v, str):
            return v.replace(tdir, "<T>")
        return v

    return norm({
        "tool_serve_args": T.tool_serve_args(model_id, templates_dir=templates_dir),
        "text_only_serve_args": T.text_only_serve_args(model_id),
        "reasoning_serve_args": T.reasoning_serve_args(model_id),
        "required_plugin": T.required_plugin(model_id),
        "plugin_vllm": T.plugin_vllm(model_id),
        "serving_gpus": T.serving_gpus(model_id),
        "dspark_drafter": T.dspark_drafter(model_id),
        "sampling_serve_args": T.sampling_serve_args(model_id),
        "recommended_sampling": T.recommended_sampling(model_id),
        "preferred_dtype": {d: T.preferred_dtype(model_id, d) for d in ("cuda", "cpu", "rocm")},
        "kv_cost": kv_cost(model_id),
        "pi_adapter": _adapter_fields(T.pi_adapter(model_id)),
        "judge_request": T.judge_request(model_id),
    })


def _adapter_fields(a):
    import dataclasses
    return None if a is None else dataclasses.asdict(a)


def _case_ids():
    return [f"id:{m}" for m in IDS] + [f"local:{n}" for n in LOCAL]


def _model_for(case: str, root: Path) -> str:
    kind, _, val = case.partition(":")
    return val if kind == "id" else _make_local(root, val)


def _all_snapshots(root: Path) -> dict:
    tdir = root / "templates"
    return {case: _snapshot(_model_for(case, root), tdir) for case in _case_ids()}


# ---- the gate ------------------------------------------------------------------------------

def test_the_golden_file_covers_exactly_these_cases():
    """A case added here without regenerating would be checked against nothing."""
    assert sorted(json.loads(GOLDEN.read_text())) == sorted(_case_ids())


@pytest.mark.parametrize("case", _case_ids())
def test_every_lookup_answers_as_before(case, tmp_path):
    want = json.loads(GOLDEN.read_text())[case]
    got = _snapshot(_model_for(case, tmp_path), tmp_path / "templates")
    assert got == want


# ---- the table: one record per family ------------------------------------------------------

def _name_for_key(key) -> str:
    return "org/" + ("-".join(key) if isinstance(key, tuple) else key)


def test_every_profile_is_reached_by_its_own_first_key():
    """The table is first-match over an ordered tuple, so a broad key listed too early would
    hide a narrower profile behind it (nemotron before nemotron-3.5, kolibri before
    kolibri-1) and nothing else would fail."""
    from glq.tooling import PROFILES, profile_for
    for p in PROFILES:
        assert profile_for(_name_for_key(p.match[0]), "arch") is p, p.family


def test_every_plugin_names_the_vllm_it_pins():
    """glq-code's missing-plugin refusal prints the pin; a plugin without one would print
    "None" where the user needs the version."""
    from glq.tooling import PROFILES
    for p in PROFILES:
        if p.plugin:
            assert p.plugin_vllm, p.family


def test_family_names_are_unique():
    from glq.tooling import PROFILES
    names = [p.family for p in PROFILES]
    assert len(names) == len(set(names)), names


def test_a_template_lookup_never_reads_config_json(tmp_path):
    """Two scopes, on purpose. A fine-tune can change its chat template, so the parsers and the
    sampling follow the checkpoint's NAME (plus the aliases of the ones that were compared);
    an architecture fact (dtype) also reads config.json, because a box copy is named by
    whoever copied it."""
    from glq.tooling import profile_for
    d = _make_local(tmp_path, "flash-box-copy")
    assert profile_for(d, "template") is None
    assert profile_for(d, "arch").family == "glm-5"


def test_a_fine_tune_alias_reaches_its_family():
    from glq.tooling import profile_for
    assert profile_for("NousResearch/Arete-27B", "template").family == "qwen3.8-27b"
    assert profile_for("NousResearch/Arete-9B", "template") is None


# ---- Bienenelfe: Aleph Alpha's new name for Kolibri ----------------------------------------

#: `{new name: old name}`. The Hub redirects each old id to its new one (same repo, same
#: commits), so a Bienenelfe id must get exactly what its Kolibri id gets, in every lookup.
_RENAMED = {
    "xv0y5ncu/Bienenelfe-1.1-GLQ-trellis-3inst-3bpw": "xv0y5ncu/Kolibri-1.1-GLQ-trellis-3inst-3bpw",
    "xv0y5ncu/Bienenelfe-1.1-GLQ-trellis-3inst-2bpw": "xv0y5ncu/Kolibri-1.1-GLQ-trellis-3inst-2bpw",
    "Aleph-Alpha/Bienenelfe-1.1": "Aleph-Alpha/Kolibri-1.1",
    "/opt/dlami/nvme/Bienenelfe-1.1-GLQ-trellis-3inst-3bpw":
        "/opt/dlami/nvme/Kolibri-1.1-GLQ-trellis-3inst-3bpw",
    "Aleph-Alpha/Bienenelfe-1": "Aleph-Alpha/Kolibri-1",
    "Aleph-Alpha/Bienenelfe-1-BF16": "Aleph-Alpha/Kolibri-1-BF16",
}


@pytest.mark.parametrize("new, old", _RENAMED.items())
def test_a_bienenelfe_name_serves_as_its_kolibri_name(new, old, tmp_path):
    from glq.tooling import profile_for
    assert profile_for(old, "template") is not None, old
    assert _snapshot(new, tmp_path / "templates") == _snapshot(old, tmp_path / "templates")


def test_the_bienenelfe_alias_keeps_1_1_off_kolibri_1s_line():
    """`bienenelfe-1` is a substring of `bienenelfe-1.1`, as `kolibri-1` is of `kolibri-1.1`."""
    from glq.tooling import dspark_drafter, profile_for
    assert profile_for("Aleph-Alpha/Bienenelfe-1.1", "template").family == "kolibri-1.1"
    assert dspark_drafter("Aleph-Alpha/Bienenelfe-1.1") is None
    assert profile_for("Aleph-Alpha/Bienenelfe-1", "template").family == "kolibri-1"


def test_a_bienenelfe_model_with_no_kolibri_name_stays_unknown():
    """Bienenelfe-Mini-Base never had a Kolibri name, so nothing says which settings it takes."""
    from glq.tooling import profile_for
    assert profile_for("Aleph-Alpha/Bienenelfe-Mini-Base", "template") is None


# ---- the dense Qwen3.8-27B line: a measured KV cost of its own ------------------------------

_GIB = 1024 ** 3

#: Every id spelling of the line: the base, the fine-tune (by its alias), a GLQ build, a box copy.
_QWEN38_27B_IDS = [
    "Qwen/Qwen3.8-27B",
    "xv0y5ncu/Qwen3.8-27B-GLQ-trellis-3inst-4bpw",
    "NousResearch/Arete-27B",
    "xv0y5ncu/Arete-27B-GLQ-trellis-3inst-5bpw",
    "/opt/dlami/nvme/Arete-27B-GLQ-trellis-3inst-5bpw",
]

#: KV figures from vLLM's own log lines (bf16 KV, GLQ builds of Arete-27B, whose KV dimensions
#: equal Qwen3.8-27B's), as (vLLM, kind, window, GiB). Kinds:
#:   need     a startup refusal, quoting what one request at `window` needs
#:   largest  a pool of GiB, and the largest window vLLM said it could serve from it
#:   ratio    pool / "Maximum concurrency" at `window` (two rounded figures)
_QWEN38_27B_KV_MEASURED = (
    # vLLM 0.32.0, RTX PRO 4500 (32 GB), 5 bpw, 2026-11-07
    ("0.32.0", "need", 262_144, 16.32),
    ("0.32.0", "largest", 83_888, 5.42),          # util 0.9
    ("0.32.0", "largest", 162_288, 10.22),        # 12 GiB offloaded
    # vLLM 0.32.0, RTX PRO 6000, the AIME runs at 36,864
    ("0.32.0", "ratio", 36_864, 63.48 / 24.56),   # 4 bpw
    ("0.32.0", "ratio", 36_864, 60.37 / 23.35),   # 5 bpw
    ("0.32.0", "ratio", 36_864, 57.61 / 22.28),   # 6 bpw
    ("0.32.0", "ratio", 36_864, 32.15 / 12.43),   # bf16
    # vLLM 0.33.0, RTX PRO 4500 (32 GB), 5 bpw, glq-chat 0.8.36, 2026-11-15
    ("0.33.0", "need", 131_072, 8.48),
    ("0.33.0", "largest", 110_656, 7.22),
)

#: How each vLLM pages this model, as every figure above fits it: (tokens per block, extra
#: blocks per request). A block is 16 full-attention layers x tokens x 4 KiB. The block size is
#: vLLM's own log line ("Setting attention block size to 832 tokens"); the extra blocks are
#: read from the fit.
_VLLM_LAYOUT = {"0.32.0": (784, 6), "0.33.0": (832, 9)}


def _vllm_need_bytes(window, vllm):
    """What vLLM asks of this model for one request at `window`."""
    block, extra = _VLLM_LAYOUT[vllm]
    return (-(-window // block) + extra) * 16 * block * 4096


@pytest.mark.parametrize("vllm,kind,window,gib", _QWEN38_27B_KV_MEASURED)
def test_the_layout_reproduces_each_measurement(vllm, kind, window, gib):
    """The layout is only evidence if it reproduces every figure: a refusal's need to vLLM's two
    decimals; for a largest window, its need fits the pool and one block more does not."""
    need = _vllm_need_bytes(window, vllm) / _GIB
    if kind == "need":
        assert round(need, 2) == gib
    elif kind == "largest":
        block = _VLLM_LAYOUT[vllm][0]
        assert need <= gib < _vllm_need_bytes(window + block, vllm) / _GIB
    else:
        assert need == pytest.approx(gib, abs=0.005)


@pytest.mark.parametrize("model", _QWEN38_27B_IDS)
def test_the_qwen38_27b_line_prices_kv_at_or_above_every_measurement(model):
    """The envelope (28,201 B/token) is under half of this model's 64 KiB, so glq-code planned
    131,072 on a 32 GB card and vLLM refused it. The priced cost must cover every figure, and
    what either vLLM needs at ANY window up to the declared 262,144 (block rounding is worst one
    token past a block boundary), while staying within 8% of every figure, or the planner gives
    tiers away. The loosest figures are 0.32.0's at 36,864: its blocks were smaller."""
    from glq.supervisor import kv_cost
    fixed, per_token = kv_cost(model)
    for _, _, window, gib in _QWEN38_27B_KV_MEASURED:
        priced = fixed + window * per_token
        assert gib * _GIB <= priced <= 1.08 * gib * _GIB, (window, gib, priced / _GIB)
    for vllm, (block, _) in _VLLM_LAYOUT.items():
        for window in range(1, 262_145, block):
            assert fixed + window * per_token >= _vllm_need_bytes(window, vllm), (vllm, window)


def test_the_qwen38_27b_line_changes_only_its_measured_figures():
    """Tool parser, reasoning, sampling, dtype: everything but the measured KV cost, the
    runtime overhead, pi's reasoning levels and the judge's thinking switch (both read from
    this line's own chat template) stays the Qwen profile's."""
    import dataclasses

    from glq.tooling import _QWEN, profile_for
    p = profile_for("NousResearch/Arete-27B", "template")
    skip = {"family", "match", "kv_cost", "runtime_overhead", "pi_thinking", "pi_adapter",
            "thinking_off"}
    for field in dataclasses.fields(p):
        if field.name not in skip:
            assert getattr(p, field.name) == getattr(_QWEN, field.name), field.name


# ---- pi's reasoning levels, from the chat template ------------------------------------------

#: What Arete-27B's chat_template.jinja accepts as `reasoning_effort` (the 4 bpw GLQ repo,
#: snapshot 4899318, lines 46-55): `reasoning_effort|default('xhigh')`, and any other value
#: raises, so vLLM answers that request with an error. Only xhigh and low add an instruction.
#: Qwen3.8-27B's template is the same apart from its training-mask markers (`_DERIVED_FAMILIES`).
_TEMPLATE_EFFORTS = {"xhigh", "medium", "low"}

#: Every level pi has (`pi --help`, 0.79.9 and 1.6.0).
_PI_LEVELS = {"off", "minimal", "low", "medium", "high", "xhigh", "max"}


@pytest.mark.parametrize("model", _QWEN38_27B_IDS)
def test_the_qwen38_27b_line_tells_pi_how_to_set_its_reasoning(model):
    """`/thinking` in glq-code on Arete-27B showed "Thinking level: off" and offered nothing:
    glq-code's pi entry carried no `reasoning`, so pi took the model for one that cannot think,
    while the server went on thinking at the template's default (xhigh). These are the fields
    of the user's own pi config for Qwen3.8-27B under llama.cpp."""
    from glq.tooling import pi_model_fields
    f = pi_model_fields(model)
    assert f["reasoning"] is True
    assert f["compat"] == {
        "thinkingFormat": "chat-template",
        "chatTemplateKwargs": {
            "enable_thinking": {"$var": "thinking.enabled"},
            "preserve_thinking": True,
            "reasoning_effort": {"$var": "thinking.effort", "omitWhenOff": True},
        },
    }


def test_pi_can_send_only_efforts_the_template_accepts():
    """Any other value fails every request. pi sends `thinkingLevelMap[level]` as
    `reasoning_effort`, skips the levels mapped to null (and clamps a `--thinking` for one to a
    neighbour: 0.79.9 and 1.6.0 sent low for minimal, xhigh for high, and xhigh or medium for
    max, captured on 2026-11-20), and sends none at all when off (`omitWhenOff`)."""
    from glq.tooling import pi_model_fields
    levels = pi_model_fields("xv0y5ncu/Arete-27B-GLQ-trellis-3inst-4bpw")["thinkingLevelMap"]
    assert set(levels) == _PI_LEVELS, "an unmapped level falls back to pi's own default"
    sent = {v for k, v in levels.items() if k != "off" and v is not None}
    assert sent == _TEMPLATE_EFFORTS
    assert all(levels[k] == k for k in _TEMPLATE_EFFORTS), "pi's name means the template's"
    assert {k for k, v in levels.items() if v is None} == {"minimal", "high", "max"}


def test_off_is_spelled_the_way_vllm_accepts_it():
    """pi before 0.79.9 has no chat-template format and sends the map's value as a top-level
    `reasoning_effort` instead, "off" included (captured from 0.73.1, 0.74.0 and 0.79.0).
    vLLM 0.33.0 accepts only none/minimal/low/medium/high/xhigh/max there and answered "off"
    with HTTP 400; "none" turned thinking off (`enable_thinking` false, the closed think
    block). pi 0.79.9 and later omit the value when off (`omitWhenOff`), so for them the
    spelling does not matter."""
    from glq.tooling import pi_model_fields
    assert pi_model_fields("NousResearch/Arete-27B")["thinkingLevelMap"]["off"] == "none"


@pytest.mark.parametrize("model", [m for m in IDS if m not in _QWEN38_27B_IDS])
def test_no_other_family_gets_reasoning_fields_nobody_checked(model):
    """Every other template is unread for this: the other Qwen checkpoints included, whose
    `reasoning_effort` values were never compared, and a value a template rejects fails every
    request. So they keep the plain entry, and pi shows them as before."""
    from glq.tooling import pi_model_fields
    assert pi_model_fields(model) == {}


def test_the_fields_are_a_copy_of_the_table():
    """The profile is module state shared by every caller; a caller editing what it got back
    must not change what the next one gets."""
    from glq.tooling import pi_model_fields
    m = "NousResearch/Arete-27B"
    pi_model_fields(m)["compat"]["chatTemplateKwargs"]["preserve_thinking"] = False
    assert pi_model_fields(m)["compat"]["chatTemplateKwargs"]["preserve_thinking"] is True


# ---- the Switchyard judge: its verdict must land in `content` ----------------------------------
#
# Switchyard 0.4.0 reads the judge's JSON from the message `content` only, and sends a task whose
# verdict it cannot read to the capable tier, which is the paid one
# (`docs/routing_algorithms/llm_classifier_routing.md`). So the judge's call turns the family's
# reasoning off where its template has a switch, and gets room to reason first where it has none.

_NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}


@pytest.mark.parametrize("model,body", [
    # chat_template.jinja lines that read the switch, in the snapshots on hand (2026-11-30):
    # Arete-27B 46 and 165, Qwen3.8-27B 46 and 169.
    ("xv0y5ncu/Arete-27B-GLQ-trellis-3inst-5bpw", _NO_THINK),
    ("NousResearch/Arete-27B", _NO_THINK),
    ("xv0y5ncu/Qwen3.8-27B-GLQ-trellis-3inst-4bpw", _NO_THINK),
    # gemma-4's tool template (vLLM's examples): 171, 174 and 328, default false. glq-code serves
    # it with `enable_thinking: true` as the server default, and vLLM lets a request's
    # `chat_template_kwargs` override that default key by key (`renderers/params.py`
    # `merge_kwargs`).
    ("xv0y5ncu/gemma-4-26B-A4B-it-GLQ-trellis-3inst-4bpw", _NO_THINK),
    # Nemotron 3.5: Lightning 12 and 185, Super-VL 65 and 241, default true.
    ("xv0y5ncu/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GLQ-trellis-3inst-4bpw", _NO_THINK),
    ("xv0y5ncu/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GLQ-trellis-3inst-3bpw", _NO_THINK),
    # SmolLM3: `enable_thinking` defaults to true (its template, as the bench-quality skill
    # quotes it). It has no reasoning parser, so thinking left on lands IN `content`.
    ("xv0y5ncu/SmolLM3-3B-trellis-3inst-6bpw", _NO_THINK),
    # Kolibri: the aleph-alpha-inference plugin turns thinking off per request with
    # `reasoning_effort: "none"`, a top-level field (`_KOLIBRI`).
    ("xv0y5ncu/Kolibri-1-GLQ-trellis-3inst-3bpw", {"reasoning_effort": "none"}),
    ("xv0y5ncu/Kolibri-1.1-GLQ-trellis-3inst-3bpw", {"reasoning_effort": "none"}),
])
def test_the_judge_runs_with_reasoning_off_where_the_template_allows(model, body):
    from glq.tooling import judge_request
    assert judge_request(model) == (body, 1024)


@pytest.mark.parametrize("model", [
    "xv0y5ncu/GLM-5.3-Flash-GLQ-trellis-3inst-4bpw",   # opens <think> on every prompt, no switch
    "xv0y5ncu/Qwen3.8-Flash-Next-GLQ-trellis-3inst-3bpw-ple4",   # template not read for this
    "someorg/BrandNewArch-9B-GLQ-4bpw",
])
def test_a_judge_that_may_reason_gets_room_to_finish(model):
    """A verdict cut off mid-reasoning is unreadable, and an unreadable verdict is a paid one."""
    from glq.tooling import judge_request
    assert judge_request(model) == ({}, 8192)


def test_a_family_that_does_not_reason_needs_no_switch():
    from glq.tooling import judge_request
    assert judge_request("xv0y5ncu/LFM2-8B-A1B-GLQ-trellis-3inst-4bpw") == ({}, 1024)


def test_the_judge_body_is_a_copy_of_the_table():
    from glq.tooling import judge_request
    m = "NousResearch/Arete-27B"
    judge_request(m)[0]["chat_template_kwargs"]["enable_thinking"] = True
    assert judge_request(m)[0] == _NO_THINK


#: Arete-27B as glq-code sizes it: the Hub tree's bytes (2026-11-15; none of the three declares
#: non-text bytes), and vLLM's "Model loading took" (5 and 6 bpw on the 32 GB / 96 GB cards,
#: 4 bpw on the 96 GB one).
_ARETE = {
    "4": dict(size=18_236_907_824, weights=16.58),
    "5": dict(size=21_277_885_240, weights=19.44),
    "6": dict(size=24_318_755_704, weights=22.44),
}
#: Everything a served run held besides its loaded weights and KV, against the budget the planner
#: asked for (utilization x nvidia-smi GiB). The largest of nine glq-code / glq-chat runs on vLLM
#: 0.33.0, 4/5/6 bpw on an RTX PRO 4500 and the same card capped to 24 GiB
#: (`benchmarks/arete_24gb/README.md`): 5 bpw under glq-chat, 0.8789 x 31.86 - 19.44 - 5.18 = 3.38.
#: This was 3.81 from a 2026-11-07 in-process `LLM(...)` probe (64 sequences, vLLM's 8,192-token
#: in-process default), which is not how either launcher serves.
_OTHER_GIB = 0.8789415 * 31.86 - 19.44 - 5.18

#: The two launchers, as `glq.code.main` and `glq.chat.main` build their supervisors and judge
#: the fit (the floor each passes to `fit.check_fit`).
_LAUNCHERS = {
    "code": (16384, dict(max_model_len_floor=16384, max_num_seqs=1, window_concurrency=1,
                         window_offload_extra_gib=8)),
    "chat": (8192, dict(window_concurrency=1)),
}

#: (launcher, card GiB, bpw) -> the window served, or None where the launcher refuses before
#: starting vLLM. 31.86 is the RTX PRO 4500 of the measurements, 95.6 the RTX PRO 6000 as
#: nvidia-smi reports it. Every non-None cell below 95.6 was served on that card, through the
#: launcher, at this window (`benchmarks/arete_24gb/README.md`, 24 GiB emulated).
_ARETE_PLANS = {}
for _launcher in _LAUNCHERS:
    for _vram in (16, 22, 24):
        _ARETE_PLANS.update({(_launcher, _vram, b): None for b in "456"})
    _ARETE_PLANS.update({(_launcher, 95.6, b): 262_144 for b in "456"})
    _ARETE_PLANS.update({
        (_launcher, 24, "4"): 16_384,
        (_launcher, 31.86, "4"): 65_536, (_launcher, 31.86, "5"): 65_536,
        (_launcher, 31.86, "6"): 32_768,
    })


@pytest.mark.parametrize("launcher,vram_gib,bpw", sorted(_ARETE_PLANS))
def test_each_launcher_either_refuses_arete_27b_or_plans_a_window_vllm_can_hold(
        launcher, vram_gib, bpw):
    """The reported failures, on the 32 GB card: `glq-code --model
    xv0y5ncu/Arete-27B-GLQ-trellis-3inst-5bpw` did not start while `--max-model-len 50000` did,
    and glq-chat with the same model stopped at vLLM's "8.48 GiB KV cache is needed ... (7.22
    GiB)". Both had planned 131,072, and their fit check had passed.

    On every card, one of two things must happen: the launcher's own fit check refuses, with
    VRAM named, before vLLM is started; or the pool it asks for holds what vLLM (0.32.0 and
    0.33.0) needs for the window it planned. Never a pass followed by vLLM's refusal."""
    from glq import fit
    from glq.supervisor import VllmSupervisor
    floor, kw = _LAUNCHERS[launcher]
    f = _ARETE[bpw]
    vram = int(vram_gib * _GIB)
    sup = VllmSupervisor(
        model=f"xv0y5ncu/Arete-27B-GLQ-trellis-3inst-{bpw}bpw", device="cuda", serve=False,
        weights_bytes=f["size"], vram_bytes=vram, ram_bytes=64 * _GIB, model_max_len=262_144,
        **kw)
    verdict = fit.check_fit(sup, ram_bytes=64 * _GIB, swap_bytes=0,
                            available_ram_bytes=56 * _GIB, floor=floor)
    want = _ARETE_PLANS[(launcher, vram_gib, bpw)]
    if want is None:
        assert verdict.fits is False and verdict.reason == "vram", verdict
        return
    assert verdict.fits is True, verdict
    assert sup.max_model_len == want
    pool_kv = sup.gpu_memory_utilization * vram - (f["weights"] + _OTHER_GIB) * _GIB
    for vllm in _VLLM_LAYOUT:
        need = _vllm_need_bytes(sup.max_model_len, vllm)
        assert pool_kv >= need, (vllm, sup.max_model_len, pool_kv / _GIB, need / _GIB)


# ---- the pi adapter: a LoRA trained on Qwen3.8-27B to drive pi -------------------------------

_PI_ADAPTER_REPO = "harness-hub/Qwen3.8-27B-pi-adapted"
#: The 7 PEFT targets of its adapter_config.json (rev 7d42b119): attention on the 16
#: full-attention layers, the MLP on all 64. vLLM wraps them as 160 modules (Step 0 of the plan:
#: 64 gate_up_proj + 64 down_proj + 16 qkv_proj + 16 o_proj, all given weights).
_PI_ADAPTER_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
                       "down_proj")


@pytest.mark.parametrize("model", _QWEN38_27B_IDS)
def test_the_qwen38_27b_line_carries_the_pi_adapter(model):
    """Pinned to one revision: an adapter that moves under a fixed name is a different model,
    and glq-code passes vLLM a local snapshot of exactly this commit."""
    import re

    from glq.tooling import pi_adapter
    a = pi_adapter(model)
    assert a.repo == _PI_ADAPTER_REPO
    assert re.fullmatch(r"[0-9a-f]{40}", a.revision)
    assert a.base_alias(model) == f"{model}-base"
    assert a.rank == 32
    assert a.targets == _PI_ADAPTER_TARGETS
    # Only the two files vLLM loads; the repo also carries a tokenizer, a template and images.
    assert set(a.files) == {"adapter_config.json", "adapter_model.safetensors"}


@pytest.mark.parametrize("model", [m for m in IDS if m not in _QWEN38_27B_IDS])
def test_no_other_family_has_a_pi_adapter(model):
    """Trained on Qwen3.8-27B's weights: it means nothing on any other model, including the
    other Qwen checkpoints."""
    from glq.tooling import pi_adapter
    assert pi_adapter(model) is None


@pytest.mark.parametrize("model", _QWEN38_27B_IDS)
def test_the_adapter_takes_the_checkpoint_s_own_name(model):
    """vLLM applies a LoRA only to requests that name it, and pi sends the id it was given, so
    the LoRA is served as the checkpoint's own id (it was `qwen3.8-pi`, which read as another
    model on an Arete build). vLLM refuses a LoRA named like a base model, so on this server the
    base answers to an alias instead."""
    from glq.tooling import adapter_serve_args, pi_adapter
    argv = adapter_serve_args(model, "/snap/x")
    assert argv[argv.index("--lora-modules") + 1] == f"{model}=/snap/x"
    alias = argv[argv.index("--served-model-name") + 1]
    assert alias == pi_adapter(model).base_alias(model) and alias != model


@pytest.mark.parametrize("model,shown", [
    ("xv0y5ncu/Arete-27B-GLQ-trellis-3inst-4bpw", "Arete-27B-GLQ-trellis-3inst-4bpw (pi adapter)"),
    ("/opt/dlami/nvme/Arete-27B-GLQ-trellis-3inst-5bpw",
     "Arete-27B-GLQ-trellis-3inst-5bpw (pi adapter)"),
    ("Qwen/Qwen3.8-27B", "Qwen3.8-27B (pi adapter)"),
])
def test_pi_shows_the_checkpoint_and_that_the_adapter_is_on(model, shown):
    """The id stays the checkpoint's own, so the adapter is noted in pi's `name` for the entry."""
    from glq.tooling import pi_adapter
    assert pi_adapter(model).display_name(model) == shown


def _adapter_tail(path, model):
    return ["--enable-lora", "--max-lora-rank", "32", "--max-loras", "1",
            "--lora-target-modules", *_PI_ADAPTER_TARGETS,
            "--served-model-name", f"{model}-base",
            "--lora-modules", f"{model}={path}",
            "--default-chat-template-kwargs", '{"enable_thinking":false}',
            "--override-generation-config", '{"temperature":0.8,"top_k":20,"top_p":1.0}']


@pytest.mark.parametrize("model", _QWEN38_27B_IDS)
def test_glq_code_serves_the_adapter_as_it_was_evaluated(model, tmp_path):
    """The card's serving recipe, on the GLQ checkpoint: the LoRA at rank 32, thinking off, and
    the training sampling (0.8 / top-p 1.0; top_k stays the generation_config's 20, which the
    card's recipe never overrode). The tool parser is unchanged. The family's own sampling
    (1.0 / 0.95) is REPLACED, not followed by a second override: vLLM keeps only the last."""
    from glq import tooling as T
    tdir = tmp_path / "templates"
    tool = T.tool_serve_args(model, templates_dir=tdir)
    got = T.role_serve_args(model, "code", templates_dir=tdir, adapter_path="/snap/x")
    assert got == tool + _adapter_tail("/snap/x", model)
    assert got.count("--override-generation-config") == 1
    assert got.count("--default-chat-template-kwargs") == 1


def test_an_adapter_path_for_a_family_without_one_is_refused(tmp_path):
    from glq import tooling as T
    with pytest.raises(ValueError):
        T.role_serve_args("xv0y5ncu/SmolLM3-3B-trellis-3inst-6bpw", "code",
                          adapter_path="/snap/x")


def test_the_chat_role_takes_no_adapter():
    from glq import tooling as T
    with pytest.raises(ValueError):
        T.role_serve_args("NousResearch/Arete-27B", "chat", adapter_path="/snap/x")


#: What the adapter cost on top of the base serve, from vLLM's own log lines (Arete-27B 4 bpw,
#: RTX PRO 6000, vLLM 0.33.0, window 131,072, max-num-seqs 1, util 0.92, 2026-11-22,
#: `benchmarks/arete_pi_adapter/step0_2026-11-22/`): "Available KV cache memory" fell from
#: 68.22 to 67.86 GiB at a 2,048-token step and from 67.98 to 67.63 at 8,192. Of that, the
#: loaded weights rose 16.58 -> 16.89 and the two graph captures 0.13 -> 0.18.
_PI_ADAPTER_MEASURED_GIB = (68.22 - 67.86, 67.98 - 67.63)


def test_the_adapter_is_priced_at_or_above_what_it_cost():
    from glq.tooling import pi_adapter
    cost = pi_adapter("NousResearch/Arete-27B").gpu_bytes
    assert max(_PI_ADAPTER_MEASURED_GIB) * _GIB <= cost <= 0.5 * _GIB


@pytest.mark.parametrize("vram_gib,bpw", [(v, b) for v in (24, 31.86, 95.6) for b in "456"])
def test_glq_code_with_the_adapter_refuses_or_plans_a_window_vllm_can_hold(vram_gib, bpw):
    """The adapter's bytes reach the planner as weights. On every card, glq-code either refuses
    before starting vLLM, or what it asks for holds the base serve's measured overhead, the
    adapter's measured cost, and what vLLM needs for the planned window."""
    from glq import fit
    from glq.supervisor import VllmSupervisor
    from glq.tooling import pi_adapter
    floor, kw = _LAUNCHERS["code"]
    f = _ARETE[bpw]
    model = f"xv0y5ncu/Arete-27B-GLQ-trellis-3inst-{bpw}bpw"
    vram = int(vram_gib * _GIB)
    sup = VllmSupervisor(
        model=model, device="cuda", serve=False,
        weights_bytes=f["size"] + pi_adapter(model).gpu_bytes, vram_bytes=vram,
        ram_bytes=64 * _GIB, model_max_len=262_144, **kw)
    verdict = fit.check_fit(sup, ram_bytes=64 * _GIB, swap_bytes=0,
                            available_ram_bytes=56 * _GIB, floor=floor)
    if verdict.fits is False:
        assert verdict.reason == "vram", verdict
        assert _ARETE_PLANS[("code", vram_gib, bpw)] in (None, 16_384), \
            "the adapter should cost at most the smallest window, not a fit"
        return
    assert verdict.fits is True, verdict
    pool_kv = (sup.gpu_memory_utilization * vram
               - (f["weights"] + _OTHER_GIB + max(_PI_ADAPTER_MEASURED_GIB)) * _GIB)
    for vllm in _VLLM_LAYOUT:
        need = _vllm_need_bytes(sup.max_model_len, vllm)
        assert pool_kv >= need, (vllm, sup.max_model_len, pool_kv / _GIB, need / _GIB)


def test_an_unknown_scope_is_refused():
    from glq.tooling import profile_for
    with pytest.raises(ValueError):
        profile_for("Qwen/Qwen3.8-27B", "checkpoint")


def test_the_fp16_denylist_is_read_from_the_table():
    """`FP16_UNSAFE` stays importable, now derived. Every tag the old literal carried is still
    in it, and nothing in it comes from a profile that is fp16-safe."""
    from glq.tooling import FP16_UNSAFE, PROFILES
    assert {"ministral", "mistral", "devstral", "qwen", "nemotron", "glm-5",
            "glm5"} <= set(FP16_UNSAFE)
    unsafe_keys = {k for p in PROFILES if p.fp16_unsafe for k in p.match + p.config_match}
    assert set(FP16_UNSAFE) <= unsafe_keys


# ---- what each command serves with ---------------------------------------------------------

@pytest.mark.parametrize("case", _case_ids())
def test_glq_code_serves_the_tool_args_plus_the_cards_sampling(case, tmp_path):
    """The composition glq-code, the installer's printed command and Terminal-Bench each did
    by hand. None for a family with no known tool setup: glq-code refuses rather than guess."""
    from glq import tooling as T
    m, tdir = _model_for(case, tmp_path), tmp_path / "templates"
    tool = T.tool_serve_args(m, templates_dir=tdir)
    want = None if tool is None else tool + (T.sampling_serve_args(m) or [])
    assert T.role_serve_args(m, "code", templates_dir=tdir) == want


@pytest.mark.parametrize("case", _case_ids())
def test_glq_chat_serves_the_reasoning_parser_and_the_text_only_load(case, tmp_path):
    """No tool flags: glq-chat sends no tools, and no sampling override: its sliders send
    every sampling field on each request."""
    from glq import tooling as T
    m = _model_for(case, tmp_path)
    assert T.role_serve_args(m, "chat") == T.reasoning_serve_args(m) + T.text_only_serve_args(m)


LFM2 = ["xv0y5ncu/LFM2-8B-A1B-GLQ-trellis-3inst-4bpw", "LiquidAI/LFM2-8B-A1B"]


@pytest.mark.parametrize("model", LFM2)
def test_lfm2_serves_with_vllms_lfm2_tool_parser_and_its_cards_sampling(model, tmp_path):
    """LiquidAI's card asks for temperature 0.3, min_p 0.15 and repetition_penalty 1.05, and
    LFM2-8B-A1B's generation_config.json carries token ids only. Neither glq-chat's sliders
    nor pi send min_p or repetition_penalty, so the server override is the only place they
    can be set. vLLM 0.33 registers the `lfm2` tool parser (checked on the box)."""
    from glq import tooling as T
    assert T.tool_serve_args(model, templates_dir=tmp_path) == [
        "--enable-auto-tool-choice", "--tool-call-parser", "lfm2"]
    assert T.sampling_serve_args(model) == [
        "--override-generation-config",
        '{"min_p":0.15,"repetition_penalty":1.05,"temperature":0.3}']
    assert T.recommended_sampling(model)["temperature"] == 0.3
    assert T.reasoning_serve_args(model) == []


def test_an_unknown_role_is_refused():
    from glq import tooling as T
    with pytest.raises(ValueError):
        T.role_serve_args("Qwen/Qwen3.8-27B", "bench")


# ---- flags every launcher must pass: GLM-5.3 needs FULL CUDA graphs -------------------------
#
# Under vLLM 0.32.0's default `FULL_AND_PIECEWISE` graphs GLM-5.3-Flash returns NaN logits
# (greedy "lock lock lock…", logprobs refused as "Out of range float values are not JSON
# compliant: nan"); with `cudagraph_mode: FULL` the same server answers " Paris". Measured on
# GLQ's 4 bpw build and on NVIDIA's NVFP4 build alike (RTX PRO 6000, both 2026-11-10/11,
# `benchmarks/glm_5_3_flash_nan_ab/`), so it is the model under vLLM, not GLQ's kernels.
# glq-bench and run_model.py always forced FULL, which is why every benchmark was coherent while
# glq-code printed "!!!!".

GLM = ["xv0y5ncu/GLM-5.3-Flash-GLQ-trellis-3inst-4bpw", "zai-org/GLM-5.3-Flash",
       "nvidia/GLM-5.3-Flash-NVFP4"]
FULL_GRAPHS = ["--compilation-config", '{"cudagraph_mode":"FULL"}']


@pytest.mark.parametrize("model", GLM)
def test_glm_5_is_served_with_full_cuda_graphs(model):
    from glq import tooling as T
    assert T.correctness_serve_args(model, "cuda") == FULL_GRAPHS
    assert T.compilation_config(model) == {"cudagraph_mode": "FULL"}


def test_the_flag_is_compact_json():
    """Handed to subprocess raw; where a command is PRINTED it is shell-quoted separately."""
    from glq import tooling as T
    args = T.correctness_serve_args(GLM[0], "cuda")
    assert json.loads(args[1]) == {"cudagraph_mode": "FULL"} and " " not in args[1]


def test_a_glm_5_box_copy_is_caught_by_its_config(tmp_path):
    """An architecture fact, so a directory named by whoever copied it still gets it."""
    from glq import tooling as T
    assert T.correctness_serve_args(_make_local(tmp_path, "flash-box-copy"), "cuda") \
        == FULL_GRAPHS


def test_the_cpu_backend_gets_no_graph_flags():
    """The CPU path runs `--enforce-eager`: there are no CUDA graphs to choose a mode for."""
    from glq import tooling as T
    assert T.correctness_serve_args(GLM[0], "cpu") == []


@pytest.mark.parametrize("case", _case_ids())
def test_no_other_family_changes_its_graph_mode(case, tmp_path):
    """FULL for every family is a separate, measured change (time to first token and decode
    per family under glq-chat/glq-code). Until then only the measured NaN gets it."""
    from glq import tooling as T
    m = _model_for(case, tmp_path)
    arch = T.profile_for(m, "arch")
    want = FULL_GRAPHS if arch is not None and arch.family == "glm-5" else []
    assert T.correctness_serve_args(m, "cuda") == want


# ---- one compilation config: a caller's settings join ours instead of replacing them ---------
#
# vLLM 0.32.0 does not merge a repeated `--compilation-config` (read from
# `FlexibleArgumentParser.parse_args`, and measured on 18.100.241.207, 2026-11-11):
#   * whole-JSON spellings (`--compilation-config X`, `=X`, `-cc X`, `-cc=X`) are plain argparse,
#     so the LAST one is kept whole — ours + `{"mode":0}` parsed to cudagraph_mode=None;
#   * dotted spellings (`-cc.mode=0`, `--compilation-config.mode 0`) are gathered into one dict
#     that is appended at the END of argv, so they replace a whole-JSON flag too.
# So every launcher collapses all of them into one flag, later settings winning per key.

def _cc_of(argv):
    """The one compilation config in argv, asserting there is exactly one flag for it."""
    hits = [i for i, a in enumerate(argv)
            if a.split("=", 1)[0].split(".", 1)[0] in
            ("--compilation-config", "--compilation_config", "-cc")]
    assert len(hits) == 1 and argv[hits[0]] == "--compilation-config", argv
    return json.loads(argv[hits[0] + 1])


def _compact(cc):
    return json.dumps(cc, separators=(",", ":"), sort_keys=True)


_HEAD = ["/x/vllm", "serve", "m", "--port", "8000"]
_OURS_THEN = {"cudagraph_mode": "FULL"}


@pytest.mark.parametrize("theirs, want", [
    (["--compilation-config", '{"mode":0}'], {**_OURS_THEN, "mode": 0}),
    (['--compilation-config={"mode":0}'], {**_OURS_THEN, "mode": 0}),
    (["-cc", '{"mode":0}'], {**_OURS_THEN, "mode": 0}),
    (['-cc={"mode":0}'], {**_OURS_THEN, "mode": 0}),
    (["--compilation_config", '{"mode":0}'], {**_OURS_THEN, "mode": 0}),
    (["-cc.mode=0"], {**_OURS_THEN, "mode": 0}),
    (["-cc.mode", "0"], {**_OURS_THEN, "mode": 0}),
    (["--compilation-config.mode", "0"], {**_OURS_THEN, "mode": 0}),
    (["--compilation_config.mode=0"], {**_OURS_THEN, "mode": 0}),
    (["-cc.pass_config.fuse_norm_quant=false"],
     {**_OURS_THEN, "pass_config": {"fuse_norm_quant": False}}),
    # vLLM reads a non-JSON dotted value as a human-readable int, else as a plain string
    (["-cc.max_cudagraph_capture_size=1k"], {**_OURS_THEN, "max_cudagraph_capture_size": 1000}),
    (["-cc.max_cudagraph_capture_size=1K"], {**_OURS_THEN, "max_cudagraph_capture_size": 1024}),
    (["-cc.backend=eager"], {**_OURS_THEN, "backend": "eager"}),
    # vLLM keeps this one a string (decimal + binary suffix); its config validation refuses it
    (["-cc.max_cudagraph_capture_size=1.5K"],
     {**_OURS_THEN, "max_cudagraph_capture_size": "1.5K"}),
    (["-cc.splitting_ops+", "a,b"], {**_OURS_THEN, "splitting_ops": ["a", "b"]}),
    (['-cc={"pass_config":{"x":0.5}}'], {**_OURS_THEN, "pass_config": {"x": 0.5}}),
    # the caller's own setting of the same key wins
    (["-cc.cudagraph_mode=PIECEWISE"], {"cudagraph_mode": "PIECEWISE"}),
])
def test_a_callers_compilation_config_joins_ours(theirs, want):
    from glq import tooling as T
    argv = _HEAD + FULL_GRAPHS + ["--max-num-seqs", "1"] + theirs + ["--enforce-eager"]
    assert T.merge_compilation_config(argv) == \
        _HEAD + ["--compilation-config", _compact(want), "--max-num-seqs", "1", "--enforce-eager"]


def test_settings_merge_in_argv_order_and_nested_dicts_merge():
    from glq import tooling as T
    argv = _HEAD + FULL_GRAPHS + ["-cc", '{"pass_config":{"a":1},"mode":1}',
                                  "-cc.pass_config.b=2", "--compilation-config.mode", "3",
                                  "-cc.splitting_ops+", "x", "-cc.splitting_ops+", "y"]
    assert _cc_of(T.merge_compilation_config(argv)) == {
        "cudagraph_mode": "FULL", "pass_config": {"a": 1, "b": 2}, "mode": 3,
        "splitting_ops": ["x", "y"]}


@pytest.mark.parametrize("argv", [
    _HEAD,
    _HEAD + FULL_GRAPHS,
    _HEAD + ["-cc.mode=0"],
    _HEAD + ["--compilation-config", '{ "mode": 0 }'],
])
def test_one_or_no_compilation_config_is_left_exactly_as_written(argv):
    from glq import tooling as T
    assert T.merge_compilation_config(argv) == argv


@pytest.mark.parametrize("theirs", [
    ["--compilation-config", "not json"],
    ["--compilation-config", "[1, 2]"],
    ["--compilation-config", "3"],
    ["-cc"],                                   # no value
])
def test_a_value_it_cannot_read_exactly_is_left_for_vllm_to_judge(theirs):
    """A whole-JSON value that is not a JSON object, or a flag with no value: rewriting what it
    cannot read would change what the user asked for, silently. Left as written, vLLM either
    reports the error or applies its own rules, as it does today."""
    from glq import tooling as T
    argv = _HEAD + FULL_GRAPHS + theirs
    assert T.merge_compilation_config(argv) == argv


def test_vllm_parses_the_merged_flag_as_both_settings():
    """The mechanism, on the real parser: unmerged, vLLM drops FULL; merged, it keeps both."""
    pytest.importorskip("vllm")
    from vllm.engine.arg_utils import EngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from glq import tooling as T
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    for theirs in (["--compilation-config", '{"mode":0}'], ["-cc.mode=0"]):
        argv = ["--model", "m", *FULL_GRAPHS, *theirs]
        before = parser.parse_args(argv).compilation_config
        after = parser.parse_args(T.merge_compilation_config(argv)).compilation_config
        assert before.cudagraph_mode is None, theirs
        assert after.cudagraph_mode.name == "FULL" and int(after.mode) == 0, theirs


def _sup_argv(model, device, extra=()):
    from glq.supervisor import VllmSupervisor
    return VllmSupervisor(model=model, device=device, vllm_bin="/x/vllm",
                          extra_args=list(extra)).argv()


def test_the_supervisor_serves_glm_5_with_full_graphs():
    """The supervisor is where glq-chat and glq-code meet, so neither can forget the flag."""
    argv = _sup_argv(GLM[0], "cuda")
    i = argv.index("--compilation-config")
    assert argv[i:i + 2] == FULL_GRAPHS


def test_the_supervisor_joins_a_callers_compilation_config_to_ours():
    """A caller's unrelated setting no longer replaces FULL (it did: vLLM keeps the last flag
    whole, and `{"mode":0}` after ours parsed to cudagraph_mode=None — the default that NaNs)."""
    argv = _sup_argv(GLM[0], "cuda", extra=["--compilation-config", '{"mode":0}'])
    assert _cc_of(argv) == {"cudagraph_mode": "FULL", "mode": 0}


def test_a_callers_own_graph_mode_still_wins():
    """Per key, the caller's explicit choice is theirs to make: the convention `--dtype` and
    `--speculative-config` already follow."""
    argv = _sup_argv(GLM[0], "cuda", extra=["-cc.cudagraph_mode=PIECEWISE"])
    assert _cc_of(argv) == {"cudagraph_mode": "PIECEWISE"}


def test_the_supervisor_leaves_other_families_and_the_cpu_alone():
    assert "--compilation-config" not in _sup_argv(GLM[0], "cpu")
    assert "--compilation-config" not in _sup_argv(
        "xv0y5ncu/gemma-4-26B-A4B-it-GLQ-trellis-3inst-4bpw", "cuda")


def test_decode_sweep_serves_glm_5_with_full_graphs():
    """The sweep's own `vllm serve` is a string vLLM splits with shlex; the JSON must survive."""
    import shlex
    from glq.bench.tasks.decode_sweep import _serve_flags
    flags = _serve_flags(quant="glq", dtype="bfloat16", max_model_len=2048, port=8321,
                         gpu_mem=None, serve_extra="", model=GLM[0])
    toks = shlex.split(flags)
    i = toks.index("--compilation-config")
    assert toks[i:i + 2] == FULL_GRAPHS
    other = _serve_flags(quant="glq", dtype="float16", max_model_len=2048, port=8321,
                         gpu_mem=None, serve_extra="", model="org/gemma-4-26B")
    assert "--compilation-config" not in other


def test_decode_sweep_joins_serve_extras_compilation_config_to_ours():
    import shlex
    from glq.bench.tasks.decode_sweep import _serve_flags
    toks = shlex.split(_serve_flags(
        quant="glq", dtype=None, max_model_len=2048, port=8321, gpu_mem=None, model=GLM[0],
        serve_extra="-cc.mode=0 --enforce-eager"))
    assert _cc_of(toks) == {"cudagraph_mode": "FULL", "mode": 0}
    assert toks[-1] == "--enforce-eager"


def test_decode_sweep_leaves_other_families_serve_extra_as_written():
    """No flag of ours to merge, so the user's string goes through byte for byte."""
    from glq.bench.tasks.decode_sweep import _serve_flags
    extra = "--override-generation-config '{\"top_k\": 20}'  -cc.mode=0"
    flags = _serve_flags(quant="glq", dtype=None, max_model_len=2048, port=8321,
                         gpu_mem=None, model="org/gemma-4-26B", serve_extra=extra)
    assert flags.endswith(" " + extra)


def test_terminal_bench_serves_glm_5_with_full_graphs():
    from glq.bench.tasks import terminal_bench as tb
    cmd = tb.serve_command(GLM[0], "glq", {}, port=8000, served_id="glq-model")
    i = cmd.index("--compilation-config")
    assert cmd[i:i + 2] == FULL_GRAPHS
    other = tb.serve_command("xv0y5ncu/Qwen3.8-27B-GLQ-trellis-3inst-4bpw", "glq", {},
                             port=8000, served_id="glq-model")
    assert "--compilation-config" not in other


if __name__ == "__main__" and "--regen" in sys.argv:
    with tempfile.TemporaryDirectory(prefix="glq-golden-") as tmp:
        snap = _all_snapshots(Path(tmp))
    GOLDEN.write_text(json.dumps(snap, indent=1, sort_keys=True) + "\n")
    print(f"wrote {GOLDEN} ({len(snap)} cases)")
