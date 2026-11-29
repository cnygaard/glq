"""Family-aware tool-calling serve args — the knowledge that drifted.

Which parser (and which template) a model family needs for vLLM tool calling lived in
two places and disagreed once already: the installer printed `hermes` for every model,
which matches SmolLM3/Qwen-style ``<tool_call>`` markup and silently mangles gemma-4's.
`glq/tooling.py` is now the single source; the installer and `glq-code` both read it.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from glq import tooling as T  # noqa: E402


def test_gemma4_gets_its_own_parser_and_the_external_template(tmp_path):
    args = T.tool_serve_args("xv0y5ncu/gemma-4-26B-A4B-it-GLQ-trellis-3inst-4bpw",
                             templates_dir=tmp_path)
    joined = " ".join(args)
    assert "--enable-auto-tool-choice" in joined
    assert "--tool-call-parser gemma4" in joined
    assert "--reasoning-parser gemma4" in joined
    assert f"--chat-template {tmp_path / T.GEMMA4_TOOL_TEMPLATE}" in joined
    # Without enable_thinking the template never opens a thought section, but the
    # RL-trained model thinks anyway — measured live: <|thought|> markers and tool-call
    # syntax leaking into prose, plus a "thoughtthoughtthought" repetition loop in the
    # reasoning field. The README's validated recipe always carried this kwarg; compact
    # JSON (no spaces) so the printed shell command stays copy-pasteable unquoted.
    assert '--default-chat-template-kwargs {"enable_thinking":true}' in joined


def test_smollm3_uses_hermes():
    """SmolLM3 renders tool calls as JSON inside <tool_call> — hermes' format. Confirmed
    from the published checkpoint's own chat_template.jinja: `"arguments"` x2, `<tool_call>`
    x2, `<function=` x0. SmolLM3+hermes is also the pairing Terminal-Bench validated."""
    args = T.tool_serve_args("xv0y5ncu/SmolLM3-3B-trellis-3inst-4bpw-kernel")
    joined = " ".join(args)
    assert "--tool-call-parser hermes" in joined
    assert "--enable-auto-tool-choice" in joined
    assert "--chat-template" not in joined


@pytest.mark.parametrize("model", [
    "xv0y5ncu/Qwen3.5-0.8B-GLQ-trellis-3inst-4bpw",
    "xv0y5ncu/Qwen3.5-2B-GLQ-trellis-3inst-4bpw",
    "xv0y5ncu/Qwen3.8-27B-GLQ-trellis-3inst-4bpw",
    "xv0y5ncu/Qwen3.8-27B-GLQ-trellis-3inst-3bpw",
    "xv0y5ncu/Qwen3.8-Flash-Next-GLQ-trellis-3inst-3bpw-ple4",
])
def test_qwen_does_not_use_hermes(model):
    """hermes was wrong for every Qwen we publish, and wrong in the silent direction: it
    parses JSON inside <tool_call>, while all five of these templates emit XML tags.

    Checked against each published checkpoint's own chat_template.jinja — `<function=` x5 and
    `"arguments"` x0 for all five. Qwen3.8-Flash-Next's template both INSTRUCTS the format
    ("If you choose to call a function ONLY reply in the following format ... <tool_call>
    <function=example_function_name> <parameter=...") and renders past calls in it, so there
    is no reading under which a JSON parser would see a tool call."""
    joined = " ".join(T.tool_serve_args(model))
    assert "--tool-call-parser hermes" not in joined
    assert "--enable-auto-tool-choice" in joined
    assert "--chat-template" not in joined


@pytest.mark.parametrize("model", [
    "xv0y5ncu/Qwen3.5-2B-GLQ-trellis-3inst-4bpw",
    "xv0y5ncu/Qwen3.8-Flash-Next-GLQ-trellis-3inst-3bpw-ple4",
])
def test_qwen_uses_the_parser_for_its_xml_tool_markup(model):
    """`qwen3_xml` is the name in Qwen's own serving recipe for Qwen3.8-27B. In this vLLM it
    and `qwen3_coder` are aliases — `tool_parsers/__init__.py` maps both to
    `Qwen3EngineToolParser`, one `Qwen3Parser` whose docstring is exactly the
    `<tool_call>/<function=/<parameter=` format these templates emit — so either name works
    and the vendor's is the one to carry."""
    joined = " ".join(T.tool_serve_args(model))
    assert "--tool-call-parser qwen3_xml" in joined
    assert "--reasoning-parser qwen3" in joined


@pytest.mark.parametrize("model", [
    "xv0y5ncu/Qwen3.5-2B-GLQ-trellis-3inst-4bpw",
    "xv0y5ncu/Qwen3.8-27B-GLQ-trellis-3inst-4bpw",
])
def test_qwen_gets_the_qwen3_reasoning_parser_and_text_only_load(model):
    """Qwen3.x are thinking models: without --reasoning-parser qwen3 the <think> block
    stays in `content` and leaks into the agent's prose — the same failure class as
    gemma-4's enable_thinking leak, and it reads as rambling/repetition in pi. Parser
    name per vLLM's official Qwen3.5 recipe. --language-model-only skips the multimodal
    wrapper's bf16 vision tower, which a text-only agent/chat never uses."""
    joined = " ".join(T.tool_serve_args(model))
    assert "--reasoning-parser qwen3" in joined
    assert "--language-model-only" in joined


def test_smollm3_keeps_the_validated_pairing_without_a_reasoning_parser():
    """SmolLM3+hermes WITHOUT a reasoning parser is what Terminal-Bench validated
    end to end; qwen3's parser is not known to match SmolLM3's markup. Don't drift it
    as a side effect of the Qwen fix."""
    joined = " ".join(T.tool_serve_args("xv0y5ncu/SmolLM3-3B-trellis-3inst-4bpw-kernel"))
    assert "--reasoning-parser" not in joined
    assert "--language-model-only" not in joined


def test_unknown_families_get_none_not_a_guess(tmp_path):
    """A silently wrong parser produces tool calls that never parse — the worst failure
    mode, because it looks like a bad model rather than a bad flag."""
    assert T.tool_serve_args("mistralai/Devstral-Small-2-24B") is None


def test_template_is_returned_from_cache_without_fetching(tmp_path):
    tpl = tmp_path / T.GEMMA4_TOOL_TEMPLATE
    tpl.write_text("{% macro x %}")

    def no_fetch(url):
        raise AssertionError("fetched despite a cached template")

    assert T.ensure_gemma4_template(templates_dir=tmp_path, fetch=no_fetch) == tpl


def test_template_is_fetched_and_cached_when_missing(tmp_path):
    seen = []

    def fetch(url):
        seen.append(url)
        return b"{% macro format_parameters %}"

    tpl = T.ensure_gemma4_template(templates_dir=tmp_path, fetch=fetch)
    assert tpl.read_bytes() == b"{% macro format_parameters %}"
    assert seen == [T.GEMMA4_TOOL_TEMPLATE_URL]


def test_a_failed_fetch_raises_with_the_manual_command(tmp_path):
    """glq-code must work on installs that predate the installer download — and when the
    fetch fails there too, the error has to say what to run, not just that it failed."""
    def fetch(url):
        raise OSError("could not resolve host")

    with pytest.raises(RuntimeError, match="curl"):
        T.ensure_gemma4_template(templates_dir=tmp_path, fetch=fetch)


# ============================================ family-aware sampling defaults

# The model card names sampling the client cannot always send. `top_k` is not in the OpenAI
# schema at all, so pi drops it silently and Qwen3.8-Flash-Next samples at vLLM's top_k=0
# (off) instead of the 20 its card asks for. Verified against the serving vLLM:
# `--override-generation-config` lands in `default_sampling_params`, and
# `chat_completion/protocol.py:to_sampling_params` resolves
# "user -> server default -> OpenAI default" over fields that are None on the request.

import json


def _cfg(model_id):
    """The JSON dict a model's sampling args carry, or None when nothing is emitted."""
    args = T.sampling_serve_args(model_id)
    if args is None:
        return None
    assert args[0] == "--override-generation-config", args
    return json.loads(args[1])


def test_qwen_gets_the_top_k_its_card_asks_for():
    """20, not the 64 that was being applied to every family because gemma-4's numbers
    were the only ones in the table."""
    assert _cfg("xv0y5ncu/Qwen3.8-Flash-Next-GLQ-trellis-3inst-3bpw-ple4")["top_k"] == 20


def test_gemma4_keeps_the_values_that_were_already_shipping():
    cfg = _cfg("xv0y5ncu/gemma-4-26B-A4B-it-GLQ-4bpw")
    assert (cfg["temperature"], cfg["top_p"], cfg["top_k"]) == (1.0, 0.95, 64)


def test_smollm3_asks_for_no_top_k_at_all():
    """Its card specifies temperature 0.6 and no top_k. Emitting top_k=0 would be the same
    thing to vLLM, but emitting 64 — as the shared default did — is a different model."""
    cfg = _cfg("xv0y5ncu/SmolLM3-3B-trellis-3inst-6bpw")
    assert cfg["temperature"] == 0.6
    assert "top_k" not in cfg


def test_an_unknown_family_is_left_entirely_alone():
    """Unlike the tool parser, a missing sampling override has no silent-failure mode: the
    checkpoint's own generation_config.json is a better answer than a guess."""
    assert T.sampling_serve_args("some-org/unheard-of-model") is None


def test_only_parameters_vllm_actually_reads_are_emitted():
    """`get_diff_sampling_param` filters to a fixed list; a key outside it is silently
    dropped, which would make this function look like it was doing something it was not."""
    understood = {"repetition_penalty", "presence_penalty", "frequency_penalty",
                  "temperature", "top_k", "top_p", "min_p", "max_new_tokens"}
    for model in ("org/Qwen3.8", "org/gemma-4-26B", "org/SmolLM3-3B"):
        assert set(_cfg(model)) <= understood, model


def test_the_json_is_compact_enough_to_paste_into_a_shell():
    """These args get printed as copy-pasteable commands by the installer; spaces inside an
    unquoted JSON argument break the paste."""
    args = T.sampling_serve_args("org/Qwen3.8")
    assert " " not in args[1], args[1]


def test_neutral_parameters_are_not_restated():
    """min_p=0.0, presence_penalty=0.0 and repetition_penalty=1.0 on Qwen's card are already
    vLLM's own OpenAI-path defaults (`_DEFAULT_SAMPLING_PARAMS`). Setting them changes
    nothing, and a config that lists them implies the opposite."""
    cfg = _cfg("org/Qwen3.8")
    for neutral in ("min_p", "presence_penalty", "repetition_penalty",
                    "frequency_penalty"):
        assert neutral not in cfg, f"{neutral} is already vLLM's default"


def test_the_chat_slider_defaults_follow_the_same_table():
    """glq-chat hardcoded gemma-4's 1.0/0.95/64 for every model, so a Qwen session started
    with the wrong top_k unless the user knew to move the slider."""
    from glq.chat import recommended_sampling
    assert recommended_sampling("org/Qwen3.8-Flash-Next")["top_k"] == 20
    assert recommended_sampling("org/gemma-4-26B")["top_k"] == 64
    assert recommended_sampling("org/SmolLM3-3B")["temperature"] == 0.6
    # 0 = off in the UI, which is how "no top_k" is expressed on a slider.
    assert recommended_sampling("org/SmolLM3-3B")["top_k"] == 0


def test_an_unknown_model_still_gets_usable_slider_values():
    """The UI cannot show None on a slider. Unknown falls back to neutral values rather
    than to one family's numbers."""
    cfg = recommended = None
    from glq.chat import recommended_sampling
    cfg = recommended_sampling("some-org/unheard-of-model")
    assert set(cfg) == {"temperature", "top_p", "top_k"}
    assert all(v is not None for v in cfg.values())


# ---- Kolibri 1 -------------------------------------------------------------------------
#
# `glq-code --model xv0y5ncu/Kolibri-1-GLQ-trellis-3inst-3bpw` refused outright: the family
# chain knew gemma-4, Qwen and SmolLM3 and nothing else. Kolibri serves fine — the published
# model card and the Aleph Alpha plugin's README both document the recipe — glq simply had no
# entry for it.
#
# The two parser names are NOT symmetric, which is why both are pinned here:
#   kolibri1 reasoning -> Kolibri1ParserReasoningAdapter   (genuinely plugin-specific)
#   kolibri1 tool      -> vllm...hermes_tool_parser:Hermes2ProToolParser   (an alias)
# so `hermes` would work identically *today*. It is still wrong to write: the alias is where
# Aleph Alpha will diverge if Kolibri's markup changes, and the plugin, its README and the
# published card all say `kolibri1`.

KOLIBRI = "xv0y5ncu/Kolibri-1-GLQ-trellis-3inst-3bpw"


def test_kolibri_gets_the_plugin_s_own_parsers():
    args = T.tool_serve_args(KOLIBRI)
    assert args is not None, "the reported failure: this returned None"
    assert "--enable-auto-tool-choice" in args
    assert args[args.index("--tool-call-parser") + 1] == "kolibri1"
    assert args[args.index("--reasoning-parser") + 1] == "kolibri1"


def test_kolibri_does_not_use_hermes():
    """The plugin currently ALIASES kolibri1 to Hermes2ProToolParser, so this passes either
    way at runtime. Pinned anyway: a future 'simplify to hermes' has to argue with a test
    rather than quietly diverge from the plugin and the model card."""
    assert "hermes" not in " ".join(T.tool_serve_args(KOLIBRI))


def test_kolibri_needs_no_chat_template_or_thinking_default():
    """gemma-4's template fetch and enable_thinking default must not leak across. Kolibri's
    template ships with the plugin, and the plugin has thinking ON by default — it is turned
    off per request via reasoning_effort, so a server-side default would be redundant."""
    joined = " ".join(T.tool_serve_args(KOLIBRI))
    assert "--chat-template" not in joined
    assert "--default-chat-template-kwargs" not in joined
    assert "--language-model-only" not in joined          # qwen-only


def test_kolibri_sampling_is_the_cards_numbers():
    """1.0 / 0.97 / 128, and top_k present — the contrast with SmolLM3, which deliberately
    emits none. top_k is the reason this table exists: pi cannot send it."""
    import json
    args = T.sampling_serve_args(KOLIBRI)
    params = json.loads(args[args.index("--override-generation-config") + 1])
    assert params["temperature"] == 1.0
    assert params["top_p"] == 0.97
    assert params["top_k"] == 128


def test_kolibri_substring_does_not_collide_with_another_family():
    """The chain is ordered substring matching, so a new key could shadow an existing one."""
    for other in ("google/gemma-4-26B-A4B-it", "Qwen/Qwen3.8-27B",
                  "HuggingFaceTB/SmolLM3-3B"):
        joined = " ".join(T.tool_serve_args(other) or [])
        assert "kolibri1" not in joined, other


# ---- Kolibri 1.1 -----------------------------------------------------------------------
#
# Its own line. `kolibri-1` is a substring of `kolibri-1.1`, so without one both the base and
# its GLQ build resolved to Kolibri 1 and got `intuit/Kolibri-1-dspark`, a drafter that reads
# Kolibri 1's hidden states at Kolibri 1's layers. The facts are from aleph-alpha-inference
# v2.0.0 (README, pyproject.toml, `model/vllm_model.py:_require_supported_gpu`) and the base
# model's generation_config.json.

KOLIBRI_11 = ("Aleph-Alpha/Kolibri-1.1", "xv0y5ncu/Kolibri-1.1-GLQ-trellis-3inst-3bpw")


@pytest.mark.parametrize("model", KOLIBRI_11)
def test_kolibri_1_1_is_its_own_family(model):
    assert T.profile_for(model, "template").family == "kolibri-1.1"


@pytest.mark.parametrize("model", (KOLIBRI, "Aleph-Alpha/Kolibri-1"))
def test_kolibri_1_keeps_its_line(model):
    assert T.profile_for(model, "template").family == "kolibri-1"
    assert T.dspark_drafter(model) == "intuit/Kolibri-1-dspark"


def test_a_kolibri_1_1_box_copy_is_known_by_its_config(tmp_path):
    import json
    d = tmp_path / "k11-copy"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": "kolibri1_1",
                                               "architectures": ["Kolibri1_1ForCausalLM"]}))
    assert T.profile_for(str(d), "arch").family == "kolibri-1.1"


@pytest.mark.parametrize("model", KOLIBRI_11)
def test_kolibri_1_1_gets_no_kolibri_1_drafter(model):
    assert T.dspark_drafter(model) is None


@pytest.mark.parametrize("model", KOLIBRI_11)
def test_kolibri_1_1_uses_the_plugin_s_parsers(model):
    args = T.tool_serve_args(model)
    assert args[args.index("--tool-call-parser") + 1] == "kolibri1"
    assert args[args.index("--reasoning-parser") + 1] == "kolibri1"


def test_kolibri_1_1_samples_as_its_generation_config():
    """temperature 1.0, top_p 0.99, top_k 128 (min_p 0.0 is vLLM's default already)."""
    import json
    args = T.sampling_serve_args(KOLIBRI_11[1])
    params = json.loads(args[args.index("--override-generation-config") + 1])
    assert params == {"temperature": 1.0, "top_p": 0.99, "top_k": 128}


def test_kolibri_1_1_needs_plugin_release_2():
    """Release 2 is the first with Kolibri1_1ForCausalLM; it pins vLLM >=0.33.0,<0.34.0."""
    mod, pip = T.required_plugin(KOLIBRI_11[1])
    assert mod == "aleph_alpha_inference"
    assert "aleph-alpha-inference[cuda]>=2" in pip
    assert T.profile_for(KOLIBRI_11[1], "template").plugin_vllm == ">=0.33.0,<0.34.0"


@pytest.mark.parametrize("model", KOLIBRI_11)
def test_kolibri_1_1_is_served_in_bf16(model):
    """The plugin's sparse decode raises "Sparse decode requires BF16 queries" for any other
    dtype (`kernels/sparse_decode.py:_check_inputs`, v2.0.0), so glq's fp16 CUDA default
    would fail at the first decode step on the sparse layers."""
    assert T.preferred_dtype(model, "cuda") == "bfloat16"


def test_kolibri_1_keeps_fp16_on_cuda():
    assert T.preferred_dtype(KOLIBRI, "cuda") == "float16"


@pytest.mark.parametrize("cap", ("9.0", "10.0", "10.3"))
def test_kolibri_1_1_serves_on_h100_and_b200_class_gpus(cap):
    assert T.unsupported_gpu(KOLIBRI_11[1], cap) is None


@pytest.mark.parametrize("cap", ("8.6", "8.9", "9.1", "12.0"))
def test_kolibri_1_1_is_refused_on_any_other_gpu(cap):
    msg = T.unsupported_gpu(KOLIBRI_11[1], cap)
    assert msg is not None and cap in msg
    assert "9.0" in msg and "10.x" in msg and "H100" in msg and "B200" in msg


def test_an_unreadable_compute_capability_is_not_refused():
    """No nvidia-smi: the plugin still checks at load, and a guess must not stop a box."""
    assert T.unsupported_gpu(KOLIBRI_11[1], None) is None


@pytest.mark.parametrize("model", (KOLIBRI, "xv0y5ncu/gemma-4-26B-A4B-it-GLQ-trellis-3inst-4bpw",
                                   "someorg/BrandNewArch-9B-GLQ-4bpw"))
def test_other_families_serve_on_any_gpu(model):
    """The plugin's check is in Kolibri1_1ForCausalLM only; Kolibri 1 runs wherever vLLM
    does (its README)."""
    assert T.unsupported_gpu(model, "12.0") is None


# ---- the plugin a family needs beyond glq + vLLM ---------------------------------------

def test_kolibri_declares_its_required_plugin():
    """vLLM has no native Kolibri1ForCausalLM and no kolibri1 parsers: both come from
    `aleph-alpha-inference`. Declared as DATA here so `code.py` needs no second family
    check — the repo already has one stranded in installer/__main__.py and it is a wart."""
    mod, pip = T.required_plugin(KOLIBRI)
    assert mod == "aleph_alpha_inference"
    assert "aleph-alpha-inference>=1" in pip


def test_families_that_need_no_plugin_say_so():
    for m in ("google/gemma-4-26B-A4B-it", "Qwen/Qwen3.8-27B",
              "HuggingFaceTB/SmolLM3-3B", "mistralai/Devstral-Small-2-24B"):
        assert T.required_plugin(m) is None, m


def test_required_plugin_names_an_importable_module_not_the_pip_name():
    """The two differ (underscore vs hyphen) and `find_spec` needs the importable one; a
    hyphen there can never be found, so the guard would refuse a working install."""
    mod, _pip = T.required_plugin(KOLIBRI)
    assert "-" not in mod


# ---- Nemotron 3.5 ----------------------------------------------------------------------
#
# `glq-code --model xv0y5ncu/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GLQ-trellis-3inst-4bpw`
# refused with "no known tool-calling setup". NVIDIA's card gives the recipe: `qwen3_coder`
# for tool calls and `nemotron_v3` for the <think> block, both built into vLLM 0.32.0.
#
# The key is `nemotron-3.5`, not `nemotron`, because the wider name spans formats that
# differ. From NVIDIA's own cards:
#   Nemotron-3.5-Lightning-30B-A3B   qwen3_coder + nemotron_v3
#   Nemotron-3-Nano-30B-A3B          qwen3_coder + nano_v3 (a plugin file, not built in)
#   Llama-3.3-Nemotron-Super-49B     a Llama model, with Llama's tool format

NEMOTRON = [
    "xv0y5ncu/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GLQ-trellis-3inst-4bpw",
    "xv0y5ncu/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GLQ-trellis-3inst-3bpw",
    "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
    "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4",
]


@pytest.mark.parametrize("model", NEMOTRON)
def test_nemotron_3_5_gets_nvidia_s_parsers(model):
    args = T.tool_serve_args(model)
    assert args is not None, "the reported failure: glq-code refused this model"
    assert "--enable-auto-tool-choice" in args
    assert args[args.index("--tool-call-parser") + 1] == "qwen3_coder"
    # Without it the <think> block stays in `content` and leaks into the agent's prose.
    assert args[args.index("--reasoning-parser") + 1] == "nemotron_v3"


def test_nemotron_3_5_needs_no_template_kwargs_or_text_only_flag():
    """Its own chat template opens the <think> block by default, so no
    `--default-chat-template-kwargs`; and it is a text model, so the Qwen-only
    `--language-model-only` has nothing to skip."""
    joined = " ".join(T.tool_serve_args(NEMOTRON[0]))
    assert "--chat-template" not in joined
    assert "--default-chat-template-kwargs" not in joined
    assert "--language-model-only" not in joined


SUPER_VL = [
    "xv0y5ncu/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GLQ-trellis-3inst-3bpw",
    "xv0y5ncu/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-GLQ-trellis-3inst-4bpw",
]


@pytest.mark.parametrize("model", SUPER_VL)
def test_super_vl_serves_text_only(model):
    """Super-VL wraps the same language model in a vision and audio tower. With no flag
    vLLM loads the tower (1.57 GiB) and profiles its encoder with one maximum-size video at
    the window's budget. Measured with `glq-code --dspark 3` at 262,144 on a 31.86 GiB card:
    2.29 GiB allocator OOM in that profile, then 1.41 GiB of KV against the 3.05 GiB one
    request needs, so vLLM refused to start. glq-chat and glq-code send text only."""
    args = T.tool_serve_args(model)
    assert args[args.index("--tool-call-parser") + 1] == "qwen3_coder"
    assert args[args.index("--reasoning-parser") + 1] == "nemotron_v3"
    assert "--language-model-only" in args
    assert T.text_only_serve_args(model) == ["--language-model-only"]


@pytest.mark.parametrize("model", NEMOTRON + [
    "HuggingFaceTB/SmolLM3-3B", "google/gemma-4-26B-A4B-it", KOLIBRI, ""])
def test_text_only_flag_stays_off_where_it_has_not_been_measured(model):
    """Lightning is a text model, so there is nothing to skip. gemma-4's audio and vision
    towers are served as they always were: the flag has not been run on gemma-4."""
    assert T.text_only_serve_args(model) == []


@pytest.mark.parametrize("model", ["Qwen/Qwen3.8-27B", SUPER_VL[0]])
def test_tool_args_take_the_text_only_flag_from_the_one_helper(model):
    """Qwen's flag predates the helper; it must come out of it now, so glq-chat and
    glq-code cannot disagree on which families serve text only."""
    args = T.tool_serve_args(model)
    assert args.count("--language-model-only") == 1
    assert T.text_only_serve_args(model) == ["--language-model-only"]


@pytest.mark.parametrize("model", [
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
    "nvidia/Llama-3_3-Nemotron-Super-49B-v1_5",
])
def test_other_nemotron_lines_stay_unknown(model):
    """A wrong parser fails silently, so a family whose recipe differs is refused, not
    guessed. Nano 3's reasoning parser is not built into vLLM at all."""
    assert T.tool_serve_args(model) is None
    assert T.sampling_serve_args(model) is None


def test_nemotron_3_5_sampling_is_the_cards_numbers():
    """NVIDIA's examples use temperature 1.0 and top_p 0.95 and name no top_k, so none is
    emitted (the SmolLM3 case, not the Kolibri one)."""
    cfg = _cfg(NEMOTRON[0])
    assert (cfg["temperature"], cfg["top_p"]) == (1.0, 0.95)
    assert "top_k" not in cfg


def test_nemotron_substring_does_not_collide_with_another_family():
    for other in ("google/gemma-4-26B-A4B-it", "Qwen/Qwen3.8-27B",
                  "HuggingFaceTB/SmolLM3-3B", KOLIBRI):
        joined = " ".join(T.tool_serve_args(other) or [])
        assert "nemotron_v3" not in joined, other


def test_glq_code_names_nemotron_among_the_supported_families():
    """The refusal message lists what glq-code can serve; it must not omit a family that
    `tool_serve_args` now knows."""
    src = (Path(__file__).resolve().parents[1] / "glq" / "code.py").read_text()
    assert "Nemotron 3.5" in src


# ---- GLM-5.3 ---------------------------------------------------------------------------
#
# vLLM's GLM-5.3-Flash recipe serves with `--tool-call-parser glm47 --reasoning-parser
# glm47`. vLLM 0.32.0 registers `glm45` and `glm47` as aliases of the same two classes
# (`Glm47MoeModelToolParser`, `Glm47MoeParserReasoningAdapter`); the recipe's name is the one
# carried. Its template opens `<think>` at every generation prompt, with no switch.

GLM5 = [
    "xv0y5ncu/GLM-5.3-Flash-GLQ-trellis-3inst-4bpw",
    "zai-org/GLM-5.3-Flash",
    "zai-org/GLM-5.3-Flash-BF16",
]


@pytest.mark.parametrize("model", GLM5)
def test_glm_5_gets_the_recipe_s_parsers(model):
    args = T.tool_serve_args(model)
    assert args is not None
    assert "--enable-auto-tool-choice" in args
    assert args[args.index("--tool-call-parser") + 1] == "glm47"
    assert args[args.index("--reasoning-parser") + 1] == "glm47"


@pytest.mark.parametrize("model", ["zai-org/GLM-4.7", "THUDM/glm-4-9b-chat"])
def test_older_glm_lines_stay_unknown(model):
    """The key is `glm-5`: GLM-4 checkpoints use other templates and were never checked."""
    assert T.tool_serve_args(model) is None
    assert T.sampling_serve_args(model) is None


def test_glm_5_thinks_by_default():
    assert T.reasoning_serve_args(GLM5[0]) == ["--reasoning-parser", "glm47"]


def test_glm_5_sampling_is_its_generation_config():
    """generation_config.json and the card's evaluations: temperature 1.0, top_p 0.95, and
    no top_k."""
    cfg = _cfg(GLM5[0])
    assert (cfg["temperature"], cfg["top_p"]) == (1.0, 0.95)
    assert "top_k" not in cfg


def test_glm_5_keeps_its_vision_tower_until_text_only_is_measured():
    """`--language-model-only` has not been run on GLM-5.3 yet, so it is not emitted."""
    assert T.text_only_serve_args(GLM5[0]) == []


def test_glq_code_names_glm_5_among_the_supported_families():
    src = (Path(__file__).resolve().parents[1] / "glq" / "code.py").read_text()
    assert "GLM-5.3" in src


# ---- the reasoning parser glq-chat serves with ------------------------------------------
#
# glq-chat sends no chat-template kwargs, so a model only produces a reasoning block in the
# chat if its template thinks by DEFAULT. Without a parser that block lands in `content`:
# measured on Nemotron 3.5, whose template ends the prompt in `<think>\n` and whose `</think>`
# is not a special token, so the user saw the whole trace, a literal `</think>`, then the answer.

@pytest.mark.parametrize("model, parser", [
    (NEMOTRON[0], "nemotron_v3"),
    ("xv0y5ncu/Qwen3.8-27B-GLQ-trellis-3inst-4bpw", "qwen3"),
    (KOLIBRI, "kolibri1"),
])
def test_default_thinking_families_get_their_reasoning_parser(model, parser):
    assert T.reasoning_serve_args(model) == ["--reasoning-parser", parser]


@pytest.mark.parametrize("model", [
    # gemma-4's template defaults enable_thinking to false: no reasoning block in glq-chat.
    "xv0y5ncu/gemma-4-26B-A4B-it-GLQ-trellis-3inst-4bpw",
    # SmolLM3 has no reasoning parser in the table at all.
    "xv0y5ncu/SmolLM3-3B-trellis-3inst-4bpw-kernel",
    "some-org/unheard-of-model",
])
def test_other_families_get_no_reasoning_parser(model):
    assert T.reasoning_serve_args(model) == []


@pytest.mark.parametrize("model", [NEMOTRON[0], "Qwen/Qwen3.8-27B", KOLIBRI])
def test_the_reasoning_parser_is_the_one_glq_code_uses(model):
    """One source for parser names: a second copy is how the tool parsers drifted twice."""
    tool = T.tool_serve_args(model)
    assert T.reasoning_serve_args(model)[1] == tool[tool.index("--reasoning-parser") + 1]


# ---- Arete-27B: a Qwen3.8-27B fine-tune whose name does not say so -----------------------
#
# NousResearch/Arete-27B is Qwen3.8-27B after supervised fine-tuning, with the architecture
# unchanged (`Qwen3_5ForConditionalGeneration`). Every lookup here matches on the name, and
# "Arete" carries no "qwen", so glq-code refused it ("no known tool-calling setup") and
# glq-chat served it in fp16 with the vision tower, no reasoning parser and vLLM's default
# sampling. Its chat template was compared with Qwen3.8-27B's on 2026-11-08: the tool-call
# and think markup are identical (`<tool_call>`, `<function=`, `<think>`), and the only
# change drops the `{% generation %}` training-mask markers. Its generation_config.json is
# Qwen's 1.0 / 0.95 / top_k 20.

QWEN38 = "Qwen/Qwen3.8-27B"
ARETE = [
    "xv0y5ncu/Arete-27B-GLQ-trellis-3inst-4bpw",
    "xv0y5ncu/Arete-27B-GLQ-trellis-3inst-6bpw",
    "NousResearch/Arete-27B",
    "/opt/dlami/nvme/Arete-27B-GLQ-trellis-3inst-5bpw",
]


@pytest.mark.parametrize("model", ARETE)
def test_arete_serves_with_qwen_s_tool_and_reasoning_parsers(model):
    assert T.tool_serve_args(model) == T.tool_serve_args(QWEN38)


@pytest.mark.parametrize("model", ARETE)
def test_arete_thinks_by_default_and_loads_text_only(model):
    assert T.reasoning_serve_args(model) == ["--reasoning-parser", "qwen3"]
    assert T.text_only_serve_args(model) == ["--language-model-only"]


@pytest.mark.parametrize("model", ARETE)
def test_arete_samples_with_its_generation_config(model):
    assert T.sampling_serve_args(model) == T.sampling_serve_args(QWEN38)
    assert T.recommended_sampling(model) == {"temperature": 1.0, "top_p": 0.95, "top_k": 20}


@pytest.mark.parametrize("model", ARETE)
def test_arete_is_served_in_bf16(model):
    assert T.preferred_dtype(model, "cuda") == "bfloat16"


@pytest.mark.parametrize("model", ARETE)
def test_arete_needs_no_plugin_and_has_no_drafter(model):
    assert T.required_plugin(model) is None
    assert T.dspark_drafter(model) is None


@pytest.mark.parametrize("model", ["NousResearch/Arete-9B", "someone/Arete-Instruct"])
def test_other_arete_names_stay_unknown(model):
    """The alias names the one checkpoint whose template was compared. Another model called
    Arete may be built on something else entirely."""
    assert T.tool_serve_args(model) is None
    assert T.sampling_serve_args(model) is None


def test_glq_code_names_arete_among_the_supported_families():
    src = (Path(__file__).resolve().parents[1] / "glq" / "code.py").read_text()
    assert "Arete-27B" in src
