"""`glq-code` owns a tool-calling vLLM server's lifetime and runs pi against it.

The manual sequence it replaces failed four separate ways in one evening: an unsourced
nvm made `pi` resolve to nothing (and Ubuntu suggested the unrelated Raspberry-Pi
package), the serve command lacked tool flags, the flags that were printed used the
wrong parser family, and the gemma-4 tool template did not exist on disk. One command,
same supervisor architecture as glq-chat: start correct, run pi, free the GPU on exit.

Mirrors the `_run_chat` harness: every process, probe and file-write is injected, so
these tests need neither node, nor a GPU, nor the network.
"""
from __future__ import annotations

import io
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import glq.code as code  # noqa: E402
from glq.installer import configure  # noqa: E402
from glq.installer.discovery import Checkpoint, DiscoveryError  # noqa: E402
from glq.supervisor import VllmSupervisor  # noqa: E402


class _FakeSup(VllmSupervisor):
    """The REAL supervisor, with only its lifecycle stubbed out.

    `VllmSupervisor.__init__` is pure planning — it spawns nothing, writes nothing, and
    `default_log_path()` only builds a Path — so there is no reason to fake the part under
    test. Subclassing means the pre-flight fit check here runs against the real planners and
    the real `resident_bytes` / `pinned_host_bytes` / `vram_bytes` properties.

    A hand-written stand-in would have to re-declare that surface, and a stand-in that
    re-declares what it stands in for is how three tests in this project came to pass against
    a state no real object can be in. `device="cuda"` is injected by `_run_code` because the
    only I/O `__init__` can do is `detect_device()`, which shells out to nvidia-smi.
    """

    def __init__(self, events, **kw):
        # popped BEFORE the real __init__, which rejects unknown kwargs
        self._attached = kw.pop("_attached", False)
        super().__init__(**kw)
        self.events, self.kw = events, kw

    @property
    def _who(self):
        """review mode's separate rater (a clef-flash build) is told apart from the worker."""
        return "rater_" if "clef-flash" in (self.model or "") else ""

    #: What the rater's `start()` raises, when a test wants it to. The real `start()` stops
    #: its own half-started process before raising, so there is no `__exit__` to record.
    rater_error = None

    def __enter__(self):
        if self._who and self.rater_error is not None:
            self.events.append("rater_failed")
            raise self.rater_error
        self.events.append(self._who + "start")
        # we "spawned" it; the attach tests want proc None
        self.proc = None if self._attached else object()
        return self

    def __exit__(self, *_exc):
        self.events.append(self._who + "stop")
        return False


class _Tty(io.StringIO):
    """Stands in for /dev/tty: feeds keystrokes, records what the user would see."""

    def __init__(self, keystrokes=""):
        super().__init__(keystrokes)
        self.shown = []

    def write(self, s):
        self.shown.append(s)
        return len(s)

    @property
    def screen(self):
        return "".join(self.shown)


def _run_code(monkeypatch, tmp_path, *, cfg=None, pi_exit=0, pi_missing=False,
              attach=False, vram_gib=None, ram_gib=None, swap_gib=0,
              weights_gib=None, offload=None, collection=None, keystrokes=None,
              discovery_error=False):
    """Inject every process, probe, file-write, hardware reading AND checkpoint lookup.

    The hardware defaults are all "unknown" on purpose: `glq.fit.check_fit` returns
    `fits is None` when it cannot size the box, so every test written before the pre-flight
    check existed keeps its original behaviour, and no test's result depends on the card in
    whatever machine is running pytest. A test that wants a verdict asks for one by passing
    `vram_gib` / `ram_gib` / `weights_gib`.

    `weights_gib` and `offload` are stubbed for the same reason, and they close a hole that
    predates this: `sizing_weights_bytes` and `checkpoint_offload_bytes` reach HuggingFace
    over HTTP, so without stubs the suite's results depend on network reachability and on
    what the live repos happen to declare. They default to None/zeros — the values those
    helpers already return offline, since both have a never-raise broad except.
    """
    events, made, ran, wrote = [], [], [], []

    monkeypatch.setattr(code, "sizing_weights_bytes",
                        lambda args, **kw: (None if weights_gib is None
                                            else int(weights_gib * (2 ** 30))))
    monkeypatch.setattr(code, "checkpoint_offload_bytes",
                        lambda repo: tuple(offload or (0, 0, 0)))

    monkeypatch.setattr(code, "_installed_config", lambda: dict(cfg or {}))

    def sup(**kw):
        made.append(kw)
        # device is pinned so the real __init__ never probes for a GPU.
        return _FakeSup(events, **{"device": "cuda", "_attached": attach, **kw})

    monkeypatch.setattr(code, "VllmSupervisor", sup)

    _gib = lambda v: None if v is None else int(v * (2 ** 30))      # noqa: E731
    monkeypatch.setattr(code, "_vram_bytes", lambda: _gib(vram_gib))
    monkeypatch.setattr(code, "_ram_bytes", lambda: _gib(ram_gib))
    monkeypatch.setattr(code, "_swap_bytes", lambda: _gib(swap_gib))
    monkeypatch.setattr(code, "_available_ram_bytes", lambda: _gib(ram_gib))
    # Only read on the refusal path, but it shells out to nvidia-smi, so it is injected for
    # the same reason as the rest: no test result may depend on the host running pytest.
    monkeypatch.setattr(code, "_gpu_name",
                        lambda: None if vram_gib is None else "Test GPU")

    # The picker's two seams. `collection` is a list of (repo_id, GiB) pairs; the default of
    # None means "discovery finds nothing", which keeps every pre-picker test on the path it
    # was written for. `keystrokes=None` means NO TERMINAL — `select_model` then answers
    # without prompting, which is the CI contract and must stay the default.
    def _discover(*_a, **_kw):
        if discovery_error:
            raise DiscoveryError("no network (test)")
        return [Checkpoint(rid, int(g * (2 ** 30)), True, False, 0, 0, 0)
                for rid, g in (collection or [])]

    monkeypatch.setattr(code, "cached_discover", _discover)
    tty = _Tty(keystrokes) if keystrokes is not None else None
    monkeypatch.setattr(code, "open_tty", lambda: tty)
    # `device` is pinned for the same reason the supervisor's is: detect_device() would
    # otherwise answer for whatever machine runs pytest, and on a GPU-less one every
    # checkpoint is unjudged and nothing is ever recommended.
    monkeypatch.setattr(code, "_fit_device", lambda: "cuda")

    pi_bin = tmp_path / "node" / "bin" / "pi"
    if not pi_missing:
        pi_bin.parent.mkdir(parents=True, exist_ok=True)
        pi_bin.write_text("#!/usr/bin/env node\n")
    monkeypatch.setattr(code, "_find_pi", lambda: pi_bin if not pi_missing else None)

    def run_pi(cmd, env):
        events.append("pi")
        ran.append((list(map(str, cmd)), dict(env)))
        if isinstance(pi_exit, BaseException):
            raise pi_exit
        return pi_exit

    monkeypatch.setattr(code, "_run_pi", run_pi)
    monkeypatch.setattr(code, "write_pi_models",
                        lambda path, base_url, ids, **kw: wrote.append(
                            (str(path), base_url, list(ids))))
    monkeypatch.setattr(code, "ensure_gemma4_template",
                        lambda: tmp_path / "tool_chat_template_gemma4.jinja")
    return events, made, ran, wrote


GEMMA = "xv0y5ncu/gemma-4-26B-A4B-it-GLQ-trellis-3inst-4bpw"
SMOL = "xv0y5ncu/SmolLM3-3B-trellis-3inst-4bpw-kernel"


def test_the_server_starts_before_pi_and_stops_after_it(monkeypatch, tmp_path):
    events, made, ran, _ = _run_code(monkeypatch, tmp_path)
    rc = code.main(["--model", SMOL])
    assert rc == 0
    assert events == ["start", "pi", "stop"]
    assert made[0]["model"] == SMOL


def test_a_crashing_pi_still_frees_the_gpu(monkeypatch, tmp_path):
    events, _, _, _ = _run_code(monkeypatch, tmp_path,
                                pi_exit=RuntimeError("pi fell over"))
    with pytest.raises(RuntimeError):
        code.main(["--model", SMOL])
    assert events[-1] == "stop", "vLLM left running; the GPU stays reserved"


def test_pi_exit_code_is_propagated(monkeypatch, tmp_path):
    _run_code(monkeypatch, tmp_path, pi_exit=7)
    assert code.main(["--model", SMOL]) == 7


def test_glm_5_is_served_with_full_cuda_graphs(monkeypatch, tmp_path):
    """glq-code served GLM-5.3 as NaN logits ("!!!!") under vLLM's default FULL_AND_PIECEWISE
    graphs, while FULL serves it correctly (`tests/test_serve_profiles.py` has the
    measurements). The flag is added by the supervisor, so build the REAL one from the exact
    kwargs glq-code passed and read the command it would run."""
    _, made, _, _ = _run_code(monkeypatch, tmp_path)
    assert code.main(["--model", "xv0y5ncu/GLM-5.3-Flash-GLQ-trellis-3inst-4bpw"]) == 0
    argv = VllmSupervisor(**{"device": "cuda", **made[0]}).argv()
    i = argv.index("--compilation-config")
    assert argv[i:i + 2] == ["--compilation-config", '{"cudagraph_mode":"FULL"}']
    assert "--tool-call-parser" in made[0]["extra_args"]


def test_gemma4_models_serve_with_the_gemma4_tool_stack(monkeypatch, tmp_path):
    _, made, _, _ = _run_code(monkeypatch, tmp_path)
    code.main(["--model", GEMMA])
    extra = " ".join(made[0]["extra_args"])
    assert "--tool-call-parser gemma4" in extra
    assert "--reasoning-parser gemma4" in extra
    assert "--enable-auto-tool-choice" in extra


def test_smollm3_serves_with_hermes(monkeypatch, tmp_path):
    _, made, _, _ = _run_code(monkeypatch, tmp_path)
    code.main(["--model", SMOL])
    assert "hermes" in " ".join(made[0]["extra_args"])


def test_unknown_families_are_refused_before_any_server_starts(monkeypatch, tmp_path,
                                                               capsys):
    events, made, _, _ = _run_code(monkeypatch, tmp_path)
    rc = code.main(["--model", "mistralai/Devstral-Small-2-24B"])
    assert rc == 2
    assert made == [] and events == []
    err = capsys.readouterr().err
    assert "gemma-4" in err.lower() and "smollm3" in err.lower()


def test_missing_pi_names_the_picode_component(monkeypatch, tmp_path, capsys):
    events, _, _, _ = _run_code(monkeypatch, tmp_path, pi_missing=True)
    rc = code.main(["--model", SMOL])
    assert rc == 3
    assert events == [], "started a server for an agent that cannot run"
    assert "picode" in capsys.readouterr().err


def test_models_json_is_refreshed_for_the_served_model(monkeypatch, tmp_path):
    _, _, _, wrote = _run_code(monkeypatch, tmp_path)
    code.main(["--model", SMOL])
    assert len(wrote) == 1
    path, base_url, ids = wrote[0]
    assert path.endswith(os.path.join(".pi", "agent", "models.json"))
    assert base_url.endswith("/v1")
    assert ids == [SMOL]


def test_pi_gets_the_provider_the_model_and_the_passthrough_args(monkeypatch, tmp_path):
    """Asserted on the WHOLE argv, not its tail. `cmd[-2:]` passed even when the literal
    separator leaked into pi's arguments, because the leak lands at index 5, not the end --
    and argparse does keep the `--` inside a REMAINDER capture (`pi_args` really is
    `['--', '--continue', ...]`), so the strip in code.py is load-bearing, not defensive."""
    _, _, ran, _ = _run_code(monkeypatch, tmp_path)
    code.main(["--model", SMOL, "--", "--continue", "fix the tests"])
    cmd, _env = ran[0]
    assert cmd[1:] == ["--provider", "glq", "--model", SMOL,
                       "--continue", "fix the tests"], cmd


def test_pis_child_path_contains_its_own_bin_dir(monkeypatch, tmp_path):
    """npm bin shims are `#!/usr/bin/env node`: resolving pi's path is not enough, node's
    bin dir must be on the child's PATH or the shim fails at the shebang."""
    _, _, ran, _ = _run_code(monkeypatch, tmp_path)
    code.main(["--model", SMOL])
    _cmd, env = ran[0]
    assert str(tmp_path / "node" / "bin") in env["PATH"].split(os.pathsep)


def test_the_model_defaults_from_the_installed_config(monkeypatch, tmp_path):
    _, made, _, _ = _run_code(monkeypatch, tmp_path, cfg={"model": SMOL})
    assert code.main([]) == 0
    assert made[0]["model"] == SMOL


def test_no_model_anywhere_is_an_error(monkeypatch, tmp_path, capsys):
    _run_code(monkeypatch, tmp_path)
    assert code.main([]) == 2
    assert "--model" in capsys.readouterr().err


def test_attaching_to_an_existing_server_warns_about_tool_flags(monkeypatch, tmp_path,
                                                                capsys):
    """A server someone else started (glq-chat's, say) probably lacks the tool flags, and
    pi's requests will 400 — say so instead of letting it look like a broken model."""
    _run_code(monkeypatch, tmp_path, attach=True)
    code.main(["--model", SMOL])
    assert "tool" in capsys.readouterr().err.lower()


def test_models_json_carries_the_window_and_a_capped_output_budget(monkeypatch,
                                                                   tmp_path):
    """pi treats maxTokens as its per-turn output ask; without a cap it requests the full
    window and vLLM 400s every call (measured: the first live glq-code run produced an
    empty assistant turn and a silent exit).

    HALF the window, not a quarter: pi clamps the ask against the remaining context itself
    every turn, so this is a ceiling rather than a reservation and a smaller share would cap
    reasoning for no gain. The ratio lives in `configure.pi_max_tokens` — one copy, because
    the harbor bench agent omitted this field entirely and truncated every long reasoning
    turn at pi's own 16384 default."""
    wrote = {}

    def record(path, base_url, ids, **kw):
        wrote.update(kw)

    _run_code(monkeypatch, tmp_path)
    monkeypatch.setattr(code, "write_pi_models", record)
    code.main(["--model", SMOL, "--max-model-len", "16384"])
    assert wrote["context_window"] == 16384
    assert wrote["max_tokens"] == configure.pi_max_tokens(16384) == 8192


def test_glq_code_plans_its_window_with_the_coding_floor(monkeypatch, tmp_path):
    """A coding agent's floor is 16384 (file contents + diffs); the tiering above it is
    the supervisor's job."""
    _, made, _, _ = _run_code(monkeypatch, tmp_path)
    monkeypatch.setattr(code, "_model_max_len", lambda repo: 262144)
    code.main(["--model", SMOL])
    assert made[0]["max_model_len"] is None
    assert made[0]["max_model_len_floor"] == 16384
    assert made[0]["model_max_len"] == 262144


def test_the_pi_budget_follows_the_planned_window(monkeypatch, tmp_path):
    """The output budget must follow the window actually SERVED, which in auto mode is the
    supervisor's choice and not an args value that no longer exists."""
    wrote = {}

    def record(path, base_url, ids, **kw):
        wrote.update(kw)

    _run_code(monkeypatch, tmp_path)
    monkeypatch.setattr(code, "write_pi_models", record)
    monkeypatch.setattr(code, "_model_max_len", lambda repo: 262144)
    code.main(["--model", SMOL])
    assert wrote["context_window"] == 16384     # the fake supervisor's resolved window
    assert wrote["max_tokens"] == configure.pi_max_tokens(16384) == 8192


QWEN = "xv0y5ncu/Qwen3.8-27B-GLQ-trellis-3inst-4bpw"


def test_code_serves_the_code_model_over_the_generic_pick(monkeypatch, tmp_path):
    """The installer records code_model (Qwen: native hermes tool calling, AIME at bf16
    parity) separately from chat's pick; glq-code must serve it when --model is absent."""
    _, made, _, _ = _run_code(monkeypatch, tmp_path,
                              cfg={"model": GEMMA, "code_model": QWEN})
    code.main([])
    assert made[0]["model"] == QWEN


def test_an_explicit_model_flag_still_wins(monkeypatch, tmp_path):
    _, made, _, _ = _run_code(monkeypatch, tmp_path,
                              cfg={"model": GEMMA, "code_model": QWEN})
    code.main(["--model", SMOL])
    assert made[0]["model"] == SMOL


# ------------------------------------------------- one stream, and a window sized for it

# `--max-model-len 262144` was unreachable on the coding path for two reasons at once: the
# window planner priced every window at chat concurrency (8 streams = ~52 GiB of KV), and
# `--max-num-seqs` came from the chat default of 16. pi issues one request at a time, so both
# were describing a server nobody was running.

def test_a_coding_session_is_priced_as_the_single_stream_it_is(monkeypatch, tmp_path):
    """One stream is the difference between 131072 and the model's full 262144 on the same
    card, so this is the parameter that decides whether the window is reachable at all."""
    _, made, _, _ = _run_code(monkeypatch, tmp_path)
    code.main(["--model", SMOL])
    assert made[0]["max_num_seqs"] == 1
    assert made[0]["window_concurrency"] == 1


def test_the_admitted_concurrency_and_the_priced_concurrency_cannot_disagree(monkeypatch,
                                                                            tmp_path):
    """Raising --max-num-seqs must re-price the window too. Letting them drift is how a
    server ends up admitting eight requests into a pool sized for one."""
    _, made, _, _ = _run_code(monkeypatch, tmp_path)
    code.main(["--model", SMOL, "--max-num-seqs", "4"])
    assert made[0]["max_num_seqs"] == 4
    assert made[0]["window_concurrency"] == 4


def test_the_coding_window_actually_reaches_the_declared_maximum(monkeypatch, tmp_path):
    """End of the chain, with the REAL supervisor rather than the fake: a 96 GB card and
    Flash-Next's post-offload resident size must produce 262144 and a pool that holds it.
    The fake supervisor above cannot prove this — it echoes the floor back."""
    import glq.supervisor as sup_mod
    GIB = 2**30
    window = sup_mod.plan_max_model_len(
        weights_bytes=int(49.53 * GIB), vram_bytes=95 * GIB, model_max_len=262144,
        floor=code.DEFAULT_CODE_MAX_MODEL_LEN,
        concurrency=code.DEFAULT_CODE_MAX_NUM_SEQS)
    assert window == 262144
    util = sup_mod.plan_gpu_memory_utilization(
        weights_bytes=int(49.53 * GIB), vram_bytes=95 * GIB,
        kv_bytes=sup_mod.window_kv_bytes(window, code.DEFAULT_CODE_MAX_NUM_SEQS))
    pool = util * 95 * GIB - int(49.53 * GIB) - sup_mod._RUNTIME_OVERHEAD_BYTES
    assert pool >= 6.55 * GIB, f"262144 promised against {pool / GIB:.2f} GiB of KV"


def test_the_coding_floor_stays_small_for_boxes_with_no_vram_reading(monkeypatch, tmp_path):
    """The floor is what a CPU box and an unknown card fall back to. Raising it to 262144
    would hand a CPU server a quarter-million-token window against an 8 GiB pool — the
    tiering is what lifts the window, never the floor."""
    assert code.DEFAULT_CODE_MAX_MODEL_LEN == 16384


def test_the_served_model_s_own_sampling_is_pinned(monkeypatch, tmp_path):
    """pi cannot send top_k — it is not in the OpenAI schema — so a Qwen coding session
    samples at vLLM's top_k=0 unless the server pins the card's 20."""
    import json
    _, made, _, _ = _run_code(monkeypatch, tmp_path)
    code.main(["--model", QWEN])
    extra = made[0]["extra_args"]
    cfg = json.loads(extra[extra.index("--override-generation-config") + 1])
    assert cfg["top_k"] == 20


def test_sampling_args_do_not_displace_the_tool_args(monkeypatch, tmp_path):
    """Both go through extra_args; a coding session with correct sampling and no tool
    parser is useless, so this asserts they coexist rather than one replacing the other."""
    _, made, _, _ = _run_code(monkeypatch, tmp_path)
    code.main(["--model", QWEN])
    extra = " ".join(made[0]["extra_args"])
    assert "--enable-auto-tool-choice" in extra
    assert "--tool-call-parser qwen3_xml" in extra
    assert "--override-generation-config" in extra


def test_all_three_non_resident_counts_reach_the_supervisor(monkeypatch, tmp_path):
    """The wiring, which is the part that silently does nothing when it breaks: a planner
    that never receives `nontext_bytes` sizes exactly as it did before and nothing fails."""
    _, made, _, _ = _run_code(monkeypatch, tmp_path)
    monkeypatch.setattr(code, "checkpoint_offload_bytes", lambda repo: (11, 22, 33))
    code.main(["--model", QWEN])
    assert made[0]["ple_offload_bytes"] == 11
    assert made[0]["expert_offload_bytes"] == 22
    assert made[0]["nontext_bytes"] == 33


def test_the_window_for_offload_trade_is_opted_into(monkeypatch, tmp_path):
    """glq-code buys context with offload; glq-chat does not. The supervisor defaults the trade
    OFF, so this opt-in is the whole difference between the two front-ends -- and asserting the
    argument rather than a resulting window is what makes the test fail if the wiring is
    dropped, since the planner also reaches many windows without spending anything."""
    from glq.supervisor import WINDOW_OFFLOAD_MAX_EXTRA_GIB
    _, made, _, _ = _run_code(monkeypatch, tmp_path)
    code.main(["--model", QWEN])
    assert made[0]["window_offload_extra_gib"] == WINDOW_OFFLOAD_MAX_EXTRA_GIB
    assert WINDOW_OFFLOAD_MAX_EXTRA_GIB > 0


def test_cpu_offload_gb_reaches_the_supervisor(monkeypatch, tmp_path):
    """The escape hatch for the offload policy, now that the plan sizes for the window too: a
    session that will never fill the context can keep every token fast with `0`, and a card
    whose PCIe cost is worse than the g7 figures can disagree with the budget. The plan is
    computed inside the supervisor, and hand-running `vllm serve` loses `flashinfer_env()`."""
    _, made, _, _ = _run_code(monkeypatch, tmp_path)
    code.main(["--model", QWEN, "--cpu-offload-gb", "42"])
    assert made[0]["expert_offload_gib"] == 42


def test_an_absent_cpu_offload_gb_leaves_the_planner_in_charge(monkeypatch, tmp_path):
    """None, not 0 -- 0 is a real answer meaning 'serve this resident'."""
    _, made, _, _ = _run_code(monkeypatch, tmp_path)
    code.main(["--model", QWEN])
    assert made[0]["expert_offload_gib"] is None


def test_cpu_offload_gb_zero_is_distinguishable_from_unset(monkeypatch, tmp_path):
    _, made, _, _ = _run_code(monkeypatch, tmp_path)
    code.main(["--model", QWEN, "--cpu-offload-gb", "0"])
    assert made[0]["expert_offload_gib"] == 0


# ------------------------------------- the `--` separator: discoverable, and loud when wrong

# `glq-code -- --continue` already worked; what it lacked was any way to find out. Two failure
# modes, verified by lifting the real parser out of main() and exercising it:
#
#   glq-code --continue   -> exit 2, "unrecognized arguments: --continue", no mention of `--`
#   glq-code --c 3        -> SILENTLY set cpu_offload_gb=3 (prefix match), pi never saw it
#
# The second is the dangerous one: `--c`/`--r`/`--v`/`--no-s` are unique prefixes of glq-code's
# own options, so an abbreviated pi flag is swallowed AND can eat the following token as its
# value. `allow_abbrev=False` turns each into an error that the hint then explains.

def _parse_fails(monkeypatch, tmp_path, argv):
    """(exit_code, stderr) for an invocation that should not reach pi at all."""
    import contextlib, io
    _run_code(monkeypatch, tmp_path)
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        with pytest.raises(SystemExit) as e:
            code.main(argv)
    return e.value.code, err.getvalue()


@pytest.mark.parametrize("flag", ["--continue", "--resume", "-c", "-r"])
def test_a_pi_flag_without_the_separator_names_the_separator(monkeypatch, tmp_path, flag):
    """The whole point: the old message was `unrecognized arguments: --continue` and left the
    reader to guess. REMAINDER cannot absorb a leading-dash token -- the option branch claims
    it first -- so the separator is mandatory and the error has to say so."""
    rc, err = _parse_fails(monkeypatch, tmp_path, ["--model", SMOL, flag])
    assert rc == 2
    assert "--" in err and "pi" in err.lower(), err
    assert f"-- {flag}" in err, f"the hint does not show the fix for {flag}:\n{err}"


@pytest.mark.parametrize("argv,swallowed_by", [
    (["--c", "3"], "cpu_offload_gb"),
    (["--r", "99"], "ready_timeout"),
    (["--v"], "verbose"),
    (["--no-s"], "serve"),
])
def test_an_abbreviated_pi_flag_is_not_silently_captured(monkeypatch, tmp_path, argv,
                                                         swallowed_by):
    """Each of these is a unique prefix of a glq-code option, so prefix matching consumed it
    and pi never received the flag the user typed. `--c 3` reading as `--cpu-offload-gb 3` is
    the worst: it looks like it worked, and it also ate the `3`.

    This test fails today by SUCCEEDING -- the command parses fine and silently does the wrong
    thing -- which is why it is the regression guard for `allow_abbrev=False`."""
    rc, err = _parse_fails(monkeypatch, tmp_path, ["--model", SMOL, *argv])
    assert rc == 2, f"{argv} still parses; it is being captured as {swallowed_by}"


@pytest.mark.parametrize("argv", [
    ["--cpu-offload-gb", "42"],
    ["--max-model-len", "65536"],
    ["--max-num-seqs", "4"],
    ["--no-serve"],
    ["--verbose"],
])
def test_the_full_spellings_still_work(monkeypatch, tmp_path, argv):
    """Disabling abbreviation must not touch the real flags."""
    _, made, _, _ = _run_code(monkeypatch, tmp_path)
    code.main(["--model", SMOL, *argv])
    assert made, f"{argv} no longer reaches the supervisor"


def test_an_unrelated_parse_error_gets_no_separator_hint(monkeypatch, tmp_path):
    """A hint on every parse failure is noise, and standing noise trains a reader past the
    error that matters -- the same reasoning spot_scout records for AuthFailure. So the hint
    is conditional on the extras looking like flags."""
    rc, err = _parse_fails(monkeypatch, tmp_path,
                           ["--model", SMOL, "--max-model-len", "not-a-number"])
    assert rc == 2
    assert "separator" not in err.lower(), err


def test_the_help_shows_how_to_reach_pi(monkeypatch, tmp_path):
    """The convention lived in one `help=` string on a positional nobody reads. The examples
    block is where someone looks first."""
    import contextlib, io
    _run_code(monkeypatch, tmp_path)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        with pytest.raises(SystemExit):
            code.main(["--help"])
    text = out.getvalue()
    assert "-- --continue" in text, text
    assert "-- --resume" in text, text
    assert "pi --help" in text, "the help should point at pi's own flag list"


def test_plain_glq_code_passes_pi_nothing_extra(monkeypatch, tmp_path):
    """An empty REMAINDER must not leave a stray separator or empty string in pi's argv."""
    _, _, ran, _ = _run_code(monkeypatch, tmp_path)
    code.main(["--model", SMOL])
    cmd, _env = ran[0]
    assert cmd[1:] == ["--provider", "glq", "--model", SMOL], cmd


# ---- pi's reasoning levels --------------------------------------------------------------

ARETE = "xv0y5ncu/Arete-27B-GLQ-trellis-3inst-4bpw"


def _pi_entry(monkeypatch, tmp_path, model):
    """Run glq-code with the REAL config writer, into a file under tmp_path, and return the
    glq entry pi will read."""
    import json
    _run_code(monkeypatch, tmp_path)
    path = tmp_path / "pi" / "models.json"
    monkeypatch.setattr(code, "write_pi_models", lambda _path, base_url, ids, **kw:
                        configure.write_pi_models(path, base_url, ids, **kw))
    assert code.main(["--model", model]) == 0
    (entry,) = json.loads(path.read_text())["providers"]["glq"]["models"]
    return entry


def test_arete_s_reasoning_levels_reach_pi(monkeypatch, tmp_path):
    """`/thinking` in glq-code on Arete-27B showed "Thinking level: off": the entry glq-code
    wrote held only the id and the limits, so pi took Arete for a model that cannot think."""
    from glq.tooling import pi_model_fields
    entry = _pi_entry(monkeypatch, tmp_path, ARETE)
    assert entry == {"id": ARETE, "contextWindow": 16384,
                     "maxTokens": configure.pi_max_tokens(16384), **pi_model_fields(ARETE)}
    assert entry["reasoning"] is True


@pytest.mark.parametrize("model", [SMOL, GEMMA])
def test_a_family_with_no_checked_levels_keeps_the_plain_entry(monkeypatch, tmp_path, model):
    entry = _pi_entry(monkeypatch, tmp_path, model)
    assert set(entry) == {"id", "contextWindow", "maxTokens"}


def test_glq_code_leaves_the_starting_level_to_pi(monkeypatch, tmp_path):
    """pi starts at a resumed session's level, else the user's per-model setting, else their
    default, else medium (pi 1.6.0 `core/sdk.js`), and `/thinking` saves the choice as that
    default. A `--thinking` from glq-code would outrank every one of them, so it passes none;
    `glq-code -- --thinking xhigh` is the user's to add."""
    _, _, ran, _ = _run_code(monkeypatch, tmp_path)
    code.main(["--model", ARETE])
    cmd, _env = ran[0]
    assert cmd[1:] == ["--provider", "glq", "--model", ARETE], cmd


# ---- --pi-adapter: the LoRA trained to drive pi, on Arete-27B / Qwen3.8-27B ---------------

ADAPTER_SNAPSHOT = "/hf/hub/models--harness-hub--Qwen3.8-27B-pi-adapted/snapshots/7d42b119"


def _run_adapter(monkeypatch, tmp_path, argv, *, download_error=None, device="cuda",
                 pi_config=None, **kw):
    """`_run_code`, plus the adapter download and the two checkpoint lookups that would
    otherwise reach the Hub. `pi_config`: a path for the REAL pi config writer. Returns
    (events, the supervisors built, pi runs, downloads, rc)."""
    events, _made, ran, _wrote = _run_code(monkeypatch, tmp_path, **kw)
    if pi_config is not None:
        monkeypatch.setattr(code, "write_pi_models", lambda _path, base_url, ids, **wkw:
                            configure.write_pi_models(pi_config, base_url, ids, **wkw))
    downloads, sups = [], []
    fake = code.VllmSupervisor                    # `_run_code`'s factory

    def build(**skw):
        sups.append(fake(**{**skw, "device": device}))
        return sups[-1]

    monkeypatch.setattr(code, "VllmSupervisor", build)

    def download(adapter):
        downloads.append(adapter)
        if download_error is not None:
            raise download_error
        return ADAPTER_SNAPSHOT

    monkeypatch.setattr(code, "_download_adapter", download)
    monkeypatch.setattr(code, "checkpoint_mtp", lambda repo: (0, False, 64))
    monkeypatch.setattr(code, "_model_max_len", lambda repo: 262_144)
    # `dspark_kwargs` (glq.chat) sizes a drafter from the Hub: its bytes, its KV, the MoE shape.
    import glq.chat as chat
    monkeypatch.setattr(chat, "_draft_bytes", lambda repo: ARETE_DRAFT_BYTES)
    monkeypatch.setattr(chat, "_draft_kv_per_token", lambda repo: ARETE_DRAFT_KV)
    monkeypatch.setattr(chat, "checkpoint_moe_facts", lambda repo: (0, 0, 0))
    rc = code.main(argv)
    return events, sups, ran, downloads, rc


ARETE_DRAFTER = "RedHatAI/Qwen3.8-27B-speculator.dspark"
ARETE_DRAFT_BYTES = 3_976_869_890
ARETE_DRAFT_KV = 20_480


def test_the_adapter_is_served_on_the_checkpoint(monkeypatch, tmp_path):
    """The real argv: the LoRA flags with the LOCAL snapshot, so vLLM serves exactly the pinned
    revision and does not fetch it again."""
    from glq.tooling import role_serve_args
    _, sups, _, downloads, rc = _run_adapter(monkeypatch, tmp_path,
                                             ["--model", ARETE, "--pi-adapter"])
    assert rc == 0
    assert sups[0].extra_args == role_serve_args(ARETE, "code", adapter_path=ADAPTER_SNAPSHOT)
    argv = sups[0].argv()
    assert argv[argv.index("--lora-modules") + 1] == f"{ARETE}={ADAPTER_SNAPSHOT}"
    assert argv[argv.index("--served-model-name") + 1] == f"{ARETE}-base"
    assert "--enable-lora" in argv and "--enable-auto-tool-choice" in argv


def test_the_pinned_revision_is_downloaded_once_before_the_server(monkeypatch, tmp_path):
    from glq.tooling import pi_adapter
    events, _, _, downloads, _ = _run_adapter(monkeypatch, tmp_path,
                                              ["--model", ARETE, "--pi-adapter"])
    assert downloads == [pi_adapter(ARETE)]
    assert events == ["start", "pi", "stop"]


@pytest.mark.parametrize("model", [ARETE, "xv0y5ncu/Qwen3.8-27B-GLQ-trellis-3inst-4bpw"])
def test_pi_asks_for_the_adapter_under_the_checkpoint_s_name(monkeypatch, tmp_path, model):
    """pi asks for the checkpoint's own id, which the adapter is served under (it asked for
    `qwen3.8-pi` on Arete). No `--thinking`, as without the adapter: the starting level is pi's
    (a saved one, else medium)."""
    _, _, ran, _, _ = _run_adapter(monkeypatch, tmp_path,
                                   ["--model", model, "--pi-adapter", "--", "-c"])
    cmd, _env = ran[0]
    assert cmd[1:] == ["--provider", "glq", "--model", model, "-c"], cmd


def test_the_adapter_s_pi_entry_carries_the_family_s_reasoning_levels(monkeypatch, tmp_path):
    """pi showed "Thinking level: off" with no levels under the adapter: its entry had no
    reasoning fields. It gets the family's, like the plain entry; at `off` pi sends
    enable_thinking false, which is how the adapter was trained and measured."""
    import json

    from glq.tooling import pi_model_fields
    path = tmp_path / "pi" / "models.json"
    _run_adapter(monkeypatch, tmp_path, ["--model", ARETE, "--pi-adapter"], pi_config=path)
    (entry,) = json.loads(path.read_text())["providers"]["glq"]["models"]
    fields = pi_model_fields(ARETE)
    assert fields["reasoning"] is True
    assert entry["id"] == ARETE
    assert set(entry) == {"id", "name", "contextWindow", "maxTokens", *fields}
    assert {k: entry[k] for k in fields} == fields


def test_the_adapter_s_pi_entry_says_the_adapter_is_on(monkeypatch, tmp_path):
    """The id is the checkpoint's own, the same as without the adapter, so pi's display `name`
    is what tells the two apart."""
    import json
    path = tmp_path / "pi" / "models.json"
    _run_adapter(monkeypatch, tmp_path, ["--model", ARETE, "--pi-adapter"], pi_config=path)
    (entry,) = json.loads(path.read_text())["providers"]["glq"]["models"]
    assert (entry["id"], entry["name"]) == (ARETE, "Arete-27B-GLQ-trellis-3inst-4bpw (pi adapter)")


def test_an_attached_server_without_the_adapter_is_refused(monkeypatch, tmp_path, capsys):
    """With the adapter under the checkpoint's own name, a server that serves only the base
    model would answer pi with the base, silently. glq-code did not start it, so it asks the
    server what it serves before pi starts."""
    monkeypatch.setattr(code, "_serves_adapter", lambda base_url, name: False)
    events, _, ran, _, rc = _run_adapter(monkeypatch, tmp_path,
                                         ["--model", ARETE, "--pi-adapter"], attach=True)
    assert rc == 2 and ran == [] and events == ["start", "stop"]
    err = capsys.readouterr().err
    assert ARETE in err and "pi adapter" in err


@pytest.mark.parametrize("served", [True, None])
def test_an_attached_server_with_the_adapter_or_unreadable_goes_on(monkeypatch, tmp_path,
                                                                   capsys, served):
    """True: it serves the adapter under that name. None: /v1/models could not be read, so the
    check cannot judge; say so and let pi report what the server says."""
    monkeypatch.setattr(code, "_serves_adapter", lambda base_url, name: served)
    _, _, ran, _, rc = _run_adapter(monkeypatch, tmp_path,
                                    ["--model", ARETE, "--pi-adapter"], attach=True)
    assert rc == 0 and len(ran) == 1
    err = capsys.readouterr().err
    assert ("could not check" in err) == (served is None)


def test_the_adapter_s_bytes_reach_the_planner(monkeypatch, tmp_path):
    from glq.tooling import pi_adapter
    _, sups, _, _, _ = _run_adapter(monkeypatch, tmp_path, ["--model", ARETE, "--pi-adapter"],
                                    weights_gib=17.0)
    assert sups[0].weights_bytes == int(17.0 * GIB) + pi_adapter(ARETE).gpu_bytes


def test_an_unsized_checkpoint_stays_unsized(monkeypatch, tmp_path):
    """No checkpoint size, no plan: the adapter alone must not look like a 0.4 GiB model."""
    _, sups, _, _, _ = _run_adapter(monkeypatch, tmp_path, ["--model", ARETE, "--pi-adapter"])
    assert sups[0].weights_bytes is None


@pytest.mark.parametrize("model", [SMOL, GEMMA, "xv0y5ncu/Qwen3.5-0.8B-GLQ-trellis-3inst-4bpw"])
def test_a_model_without_an_adapter_is_refused_before_anything(monkeypatch, tmp_path, model,
                                                               capsys):
    events, sups, _, downloads, rc = _run_adapter(monkeypatch, tmp_path,
                                                  ["--model", model, "--pi-adapter"])
    assert rc == 2
    assert events == [] and sups == [] and downloads == []
    assert "pi adapter" in capsys.readouterr().err


def test_mtp_with_the_adapter_is_refused(monkeypatch, tmp_path, capsys):
    """MTP with the adapter has not been run; DSpark has (see below)."""
    events, sups, _, downloads, rc = _run_adapter(
        monkeypatch, tmp_path, ["--model", ARETE, "--pi-adapter", "--mtp", "1"])
    assert rc == 2
    assert events == [] and sups == [] and downloads == []
    err = capsys.readouterr().err
    assert "--mtp" in err and "--dspark" in err


@pytest.mark.parametrize("flags,k,auto", [
    (["--draft-model", ARETE_DRAFTER, "--dspark", "3"], 3, False),
    (["--draft-model", ARETE_DRAFTER], 4, True),
])
def test_the_adapter_serves_with_a_dspark_drafter(monkeypatch, tmp_path, flags, k, auto):
    """Measured on Arete-27B 4 bpw, one RTX PRO 6000, vLLM 0.33.0, at 131,072 tokens: the
    hello.py check passed through the adapter, and 34.5% of the drafts were accepted (the
    drafter runs without the LoRA; vLLM's LoRA config exempts drafters). The drafter's bytes and
    its KV reach the planner, and the argv carries the LoRA and the speculative config."""
    import json
    _, sups, _, downloads, rc = _run_adapter(monkeypatch, tmp_path,
                                             ["--model", ARETE, "--pi-adapter", *flags])
    assert rc == 0 and len(downloads) == 1
    sup = sups[0]
    assert (sup.draft_model, sup._draft_requested, sup._draft_auto) == (ARETE_DRAFTER, k, auto)
    assert sup.draft_bytes == ARETE_DRAFT_BYTES and sup.draft_kv_per_token == ARETE_DRAFT_KV
    argv = sup.argv()
    assert argv[argv.index("--lora-modules") + 1] == f"{ARETE}={ADAPTER_SNAPSHOT}"
    spec = json.loads(argv[argv.index("--speculative-config") + 1])
    assert spec == {"method": "dspark", "model": ARETE_DRAFTER, "num_speculative_tokens": k}


def test_a_failed_download_stops_before_the_server(monkeypatch, tmp_path, capsys):
    events, _, _, _, rc = _run_adapter(monkeypatch, tmp_path, ["--model", ARETE, "--pi-adapter"],
                                       download_error=OSError("no network (test)"))
    assert rc == 2
    assert events == []
    err = capsys.readouterr().err
    assert "harness-hub/Qwen3.8-27B-pi-adapted" in err and "no network (test)" in err


def test_a_refused_fit_downloads_nothing(monkeypatch, tmp_path):
    """The fit check comes first: a refused invocation never needed the 0.6 GB adapter."""
    events, _, _, downloads, rc = _run_adapter(
        monkeypatch, tmp_path, ["--model", ARETE, "--pi-adapter"],
        weights_gib=18_236_907_824 / GIB, vram_gib=24, ram_gib=64)
    assert rc == 2
    assert events == [] and downloads == []


def test_force_serves_the_adapter_where_the_plan_refuses(monkeypatch, tmp_path):
    events, sups, _, downloads, rc = _run_adapter(
        monkeypatch, tmp_path, ["--model", ARETE, "--pi-adapter", "--force"],
        weights_gib=18_236_907_824 / GIB, vram_gib=24, ram_gib=64)
    assert rc == 0 and len(downloads) == 1
    assert "--enable-lora" in sups[0].argv()


def test_no_serve_attaches_without_downloading(monkeypatch, tmp_path):
    """Someone else's server serves (or does not serve) the adapter; glq-code only points pi at
    its name."""
    _, _, ran, downloads, rc = _run_adapter(monkeypatch, tmp_path,
                                            ["--model", ARETE, "--pi-adapter", "--no-serve"])
    assert rc == 0 and downloads == []
    assert ran[0][0][1:] == ["--provider", "glq", "--model", ARETE]


def test_the_cpu_backend_is_refused(monkeypatch, tmp_path, capsys):
    """vLLM's LoRA path was checked on CUDA only."""
    events, _, _, downloads, rc = _run_adapter(monkeypatch, tmp_path,
                                               ["--model", ARETE, "--pi-adapter"], device="cpu")
    assert rc == 2 and events == [] and downloads == []
    assert "CUDA" in capsys.readouterr().err


def test_the_banner_names_the_adapter_and_its_limits(monkeypatch, tmp_path, capsys):
    _run_adapter(monkeypatch, tmp_path, ["--model", ARETE, "--pi-adapter"])
    err = capsys.readouterr().err
    assert "harness-hub/Qwen3.8-27B-pi-adapted" in err and "7d42b11" in err
    assert f"served as {ARETE}" in err and f"{ARETE}-base" in err
    # The levels are there now; the banner says which one matches the adapter's training.
    assert "/thinking off" in err and "not been measured" in err
    assert "Qwen3.8-27B" in err


def test_without_the_flag_nothing_changes(monkeypatch, tmp_path):
    from glq.tooling import role_serve_args
    _, sups, ran, downloads, rc = _run_adapter(monkeypatch, tmp_path, ["--model", ARETE])
    assert rc == 0 and downloads == []
    assert sups[0].extra_args == role_serve_args(ARETE, "code")
    assert ran[0][0][1:] == ["--provider", "glq", "--model", ARETE]


# ---- the pre-flight fit check -----------------------------------------------------------
#
# A checkpoint larger than the machine used to reach vLLM and fail with a CUDA
# out-of-memory several minutes into the weight load, with nothing naming the cause. These
# pin the refusal, and — more importantly — pin that it happens BEFORE the supervisor is
# entered, since the whole value is not paying for the download first.
#
# The motivating case: Kolibri-1 at 3 bpw (28.70 GiB, 26.77 GiB of it offloadable experts) on
# an RTX PRO 4500 Blackwell with 31.86 GiB of VRAM and 30 GiB of host RAM and no swap. The
# non-obvious part, measured, is that the CARD is fine once the offload is planned and HOST
# RAM is what binds — so a refusal that blamed the GPU would send the user shopping for
# hardware that fixes nothing.

GIB = 2 ** 30
KOLIBRI = dict(weights_gib=28.70, offload=(0, int(26.77 * GIB), 0),
               vram_gib=31.86, ram_gib=30.0, swap_gib=0)


def test_an_oversized_model_is_refused_before_the_supervisor_starts(monkeypatch, tmp_path,
                                                                    capsys):
    events, made, _, _ = _run_code(monkeypatch, tmp_path, **KOLIBRI)
    rc = code.main(["--model", SMOL])
    assert rc == 2
    assert events == [], "the refusal must precede the weight load, not follow it"
    err = capsys.readouterr().err
    assert "does not fit" in err
    assert "--force" in err


def test_the_refusal_names_host_ram_when_that_is_what_binds(monkeypatch, tmp_path, capsys):
    """Blaming the card here would be wrong AND expensive to act on. Also: it must not
    advise raising --cpu-offload-gb, which is advice the user cannot take — pinned pages
    cannot be swapped out, so deeper offload makes a host shortfall worse."""
    _run_code(monkeypatch, tmp_path, **KOLIBRI)
    code.main(["--model", SMOL])
    err = capsys.readouterr().err
    assert "Host RAM is the binding constraint" in err, err
    assert "--cpu-offload-gb" not in err


def test_force_serves_an_oversized_model_anyway(monkeypatch, tmp_path):
    """The user may know something the planner does not; --force must still work."""
    events, _, _, _ = _run_code(monkeypatch, tmp_path, **KOLIBRI)
    rc = code.main(["--model", SMOL, "--force"])
    assert rc == 0
    assert events == ["start", "pi", "stop"]


def test_a_fitting_model_is_not_refused(monkeypatch, tmp_path):
    events, _, _, _ = _run_code(monkeypatch, tmp_path, weights_gib=1.8,
                                vram_gib=31.86, ram_gib=30.0)
    assert code.main(["--model", SMOL]) == 0
    assert events == ["start", "pi", "stop"]


def test_an_unsizeable_checkpoint_is_never_refused(monkeypatch, tmp_path):
    """Offline, or a repo whose size cannot be read. The check must never be the thing that
    stops a setup that works today."""
    events, _, _, _ = _run_code(monkeypatch, tmp_path, weights_gib=None,
                                vram_gib=31.86, ram_gib=30.0)
    assert code.main(["--model", SMOL]) == 0
    assert events == ["start", "pi", "stop"]


def test_a_box_with_no_detectable_gpu_is_never_refused(monkeypatch, tmp_path):
    events, _, _, _ = _run_code(monkeypatch, tmp_path, **{**KOLIBRI, "vram_gib": None})
    assert code.main(["--model", SMOL]) == 0
    assert events == ["start", "pi", "stop"]


def test_no_serve_is_never_refused(monkeypatch, tmp_path):
    """Attaching to a server somebody else started allocates nothing here, so there is
    nothing to refuse."""
    events, _, _, _ = _run_code(monkeypatch, tmp_path, attach=True, **KOLIBRI)
    assert code.main(["--model", SMOL, "--no-serve"]) == 0
    assert "start" in events


def test_an_explicit_gpu_memory_utilization_suppresses_the_refusal(monkeypatch, tmp_path):
    """That flag IS the answer the sizing would have produced, so `vram_bytes` is passed as
    None deliberately and there is nothing left to judge against."""
    events, _, _, _ = _run_code(monkeypatch, tmp_path, **KOLIBRI)
    assert code.main(["--model", SMOL, "--gpu-memory-utilization", "0.9"]) == 0
    assert events == ["start", "pi", "stop"]


def test_swap_saves_the_same_configuration(monkeypatch, tmp_path):
    """Swap absorbs the overshoot around the pinned pages, so the predicted failure cannot
    occur. The failing control for the host gate, at the CLI level."""
    events, _, _, _ = _run_code(monkeypatch, tmp_path, **{**KOLIBRI, "swap_gib": 64.0})
    assert code.main(["--model", SMOL]) == 0
    assert events == ["start", "pi", "stop"]


def test_a_refused_gemma4_invocation_does_not_fetch_the_tool_template(monkeypatch,
                                                                      tmp_path):
    """`ensure_gemma4_template` downloads a file the refused serve will never read. The
    mechanism, not the exit code: assert the call did not happen."""
    calls = []
    _run_code(monkeypatch, tmp_path, **KOLIBRI)
    monkeypatch.setattr(code, "ensure_gemma4_template",
                        lambda: calls.append("fetched") or tmp_path / "t.jinja")
    assert code.main(["--model", GEMMA]) == 2
    assert calls == [], "a refused invocation must not download the tool template"


def test_a_served_gemma4_invocation_still_fetches_the_template(monkeypatch, tmp_path):
    """The failing control for the move: reordering must not make it stop happening."""
    calls = []
    _run_code(monkeypatch, tmp_path, weights_gib=1.8, vram_gib=31.86, ram_gib=30.0)
    monkeypatch.setattr(code, "ensure_gemma4_template",
                        lambda: calls.append("fetched") or tmp_path / "t.jinja")
    assert code.main(["--model", GEMMA]) == 0
    assert calls == ["fetched"]


# ---- the interactive picker ------------------------------------------------------------
#
# Bare `glq-code` used to print "error: no model to serve" and exit 2. It now offers the
# curated collection, sized against this machine, with the best fit preselected.
#
# Two properties carry the value and neither is visible in an exit code:
#
# * the offered list is FAMILY-FILTERED, because glq-code refuses any model whose tool
#   parser it does not know — an unfiltered menu offers models it then rejects, and the two
#   smallest, most inviting entries in the real collection are exactly those;
# * the filter runs BEFORE ranking. `rank` marks one entry of the list it is handed as
#   recommended, so filtering afterwards leaves every survivor unrecommended and
#   `select_model` falls back to index 1 — the LARGEST entry, the worst possible default.

#: SmolLM2 has no tool parser, so glq-code exits 2 on it: the realistic unsupported family.
NO_PARSER = "xv0y5ncu/SmolLM2-135M-Instruct-GLQ-block-diagonal-4bpw"
FITS = [(SMOL, 1.8), (GEMMA, 13.9), ("xv0y5ncu/Qwen3.8-27B-GLQ-trellis-3inst-4bpw", 17.8)]


def test_bare_glq_code_offers_a_menu_and_enter_takes_the_recommendation(monkeypatch,
                                                                        tmp_path):
    events, made, _, _ = _run_code(monkeypatch, tmp_path, collection=FITS,
                                   keystrokes="", vram_gib=31.86, ram_gib=64.0)
    assert code.main([]) == 0
    assert events == ["start", "pi", "stop"]
    # largest that fits, which is the Qwen entry — and `prefer_family="qwen"` for this
    # command, so the two agree here
    assert made[0]["model"].endswith("Qwen3.8-27B-GLQ-trellis-3inst-4bpw"), made[0]["model"]


def test_a_number_picks_that_entry(monkeypatch, tmp_path):
    events, made, _, _ = _run_code(monkeypatch, tmp_path, collection=FITS,
                                   keystrokes="3", vram_gib=31.86, ram_gib=64.0)
    assert code.main([]) == 0
    # largest-first ordering, so 3 is the smallest of the three
    assert made[0]["model"] == SMOL, made[0]["model"]


def test_with_no_terminal_it_auto_picks_and_never_prompts(monkeypatch, tmp_path):
    """The CI contract. `keystrokes=None` means open_tty() returns None."""
    events, made, _, _ = _run_code(monkeypatch, tmp_path, collection=FITS,
                                   vram_gib=31.86, ram_gib=64.0)
    assert code.main([]) == 0
    assert events == ["start", "pi", "stop"]
    assert made[0]["model"]


def test_the_offered_list_excludes_families_glq_code_cannot_serve(monkeypatch, tmp_path):
    """The mechanism: inspect the list handed to select_model, not the model chosen."""
    seen = {}
    _run_code(monkeypatch, tmp_path, collection=[(NO_PARSER, 0.1)] + FITS,
              keystrokes="", vram_gib=31.86, ram_gib=64.0)
    real = code.select_model
    monkeypatch.setattr(code, "select_model",
                        lambda ranked, tty=None: seen.setdefault("ranked", ranked)
                        and None or real(ranked, tty=tty))
    code.main([])
    offered = [r.checkpoint.repo_id for r in seen["ranked"]]
    assert NO_PARSER not in offered, offered
    assert len(offered) == len(FITS)


def test_the_family_filter_runs_before_ranking(monkeypatch, tmp_path):
    """If it ran after, every survivor would be `recommended=False` and the menu's default
    would silently become the largest entry. Pins that exactly one survivor is recommended."""
    seen = {}
    # the LARGEST entry is the unsupported one, which is what makes the ordering matter
    _run_code(monkeypatch, tmp_path, collection=[(NO_PARSER, 400.0)] + FITS,
              keystrokes="", vram_gib=31.86, ram_gib=64.0)
    real = code.select_model
    monkeypatch.setattr(code, "select_model",
                        lambda ranked, tty=None: seen.setdefault("ranked", ranked)
                        and None or real(ranked, tty=tty))
    code.main([])
    assert sum(r.recommended for r in seen["ranked"]) == 1, seen["ranked"]


def test_an_explicit_model_never_consults_discovery(monkeypatch, tmp_path):
    """No new network cost and no behaviour change for scripted use."""
    def boom(*_a, **_kw):
        raise AssertionError("discovery must not be consulted for an explicit --model")

    _run_code(monkeypatch, tmp_path, vram_gib=31.86, ram_gib=64.0, weights_gib=1.8)
    monkeypatch.setattr(code, "cached_discover", boom)
    assert code.main(["--model", SMOL]) == 0


def test_a_fitting_config_default_is_served_without_prompting(monkeypatch, tmp_path):
    """The installer's per-command pick must not start nagging."""
    asked = []
    _run_code(monkeypatch, tmp_path, cfg={"code_model": SMOL}, collection=FITS,
              keystrokes="", vram_gib=31.86, ram_gib=64.0, weights_gib=1.8)
    monkeypatch.setattr(code, "select_model",
                        lambda *a, **k: asked.append(1) or SMOL)
    assert code.main([]) == 0
    assert asked == [], "a config default that fits must be served as-is"


def test_a_menu_pick_that_does_not_fit_is_not_then_refused(monkeypatch, tmp_path):
    """The picker warns and obeys. If the fit check then refused the choice, the menu would
    be a liar — the two features have to agree about who decides."""
    events, _, _, _ = _run_code(monkeypatch, tmp_path,
                                collection=[(SMOL, 28.70)], keystrokes="",
                                vram_gib=31.86, ram_gib=30.0, swap_gib=0,
                                weights_gib=28.70)
    assert code.main([]) == 0
    assert events == ["start", "pi", "stop"]


def test_discovery_failure_falls_back_to_the_config_default(monkeypatch, tmp_path):
    events, made, _, _ = _run_code(monkeypatch, tmp_path, cfg={"code_model": SMOL},
                                   discovery_error=True, keystrokes="",
                                   vram_gib=31.86, ram_gib=64.0, weights_gib=1.8)
    assert code.main([]) == 0
    assert made[0]["model"] == SMOL


def test_discovery_failure_with_nothing_to_fall_back_on_is_an_error(monkeypatch, tmp_path,
                                                                    capsys):
    events, _, _, _ = _run_code(monkeypatch, tmp_path, discovery_error=True,
                                keystrokes="", vram_gib=31.86, ram_gib=64.0)
    assert code.main([]) == 2
    assert events == []
    err = capsys.readouterr().err
    assert "--model" in err, "the original hint must survive"
    assert "no network" in err, "and it should say why the menu could not be shown"


# ---- Kolibri 1, and the plugin it needs ------------------------------------------------
#
# `glq-code --model xv0y5ncu/Kolibri-1-GLQ-trellis-3inst-3bpw` used to exit 2 with "no known
# tool-calling setup". The family now maps — but the `kolibri1` parsers and the model
# implementation both come from `aleph-alpha-inference`, which pins vllm>=0.29.0,<0.30.0. On
# a standard GLQ box (vLLM 0.32) correct flags alone still fail at vLLM startup, minutes into
# a 28.68 GiB load. So the plugin is guarded up front, like every other guard here.
#
# `find_spec` is patched in every case below, so no result depends on whether the plugin
# happens to be installed on the machine running pytest.

KOLIBRI_ID = "xv0y5ncu/Kolibri-1-GLQ-trellis-3inst-3bpw"


def _plugin(monkeypatch, present: bool):
    """Patch only the plugin's own spec lookup, leaving every other import alone."""
    import importlib.util as iu
    real = iu.find_spec

    def fake(name, *a, **kw):
        if name == "aleph_alpha_inference":
            return object() if present else None
        return real(name, *a, **kw)

    monkeypatch.setattr(code.importlib.util, "find_spec", fake)


def test_kolibri_serves_with_the_plugin_parsers(monkeypatch, tmp_path):
    events, made, _, _ = _run_code(monkeypatch, tmp_path)
    _plugin(monkeypatch, True)
    assert code.main(["--model", KOLIBRI_ID]) == 0
    assert events == ["start", "pi", "stop"]
    extra = made[0]["extra_args"]
    assert extra[extra.index("--tool-call-parser") + 1] == "kolibri1"
    assert extra[extra.index("--reasoning-parser") + 1] == "kolibri1"


def test_kolibri_without_the_plugin_is_refused_before_the_server(monkeypatch, tmp_path,
                                                                 capsys):
    events, made, _, _ = _run_code(monkeypatch, tmp_path)
    _plugin(monkeypatch, False)
    assert code.main(["--model", KOLIBRI_ID]) == 2
    assert made == [] and events == [], "nothing may start before the plugin is present"
    err = capsys.readouterr().err
    assert "aleph-alpha-inference>=1" in err, err
    # the install ORDER matters: glq[vllm] would move vLLM past the plugin's <0.30.0 pin
    assert err.index("aleph-alpha-inference") < err.index("pip install glq")


def test_the_plugin_guard_is_family_scoped(monkeypatch, tmp_path):
    """A missing Aleph Alpha plugin must not gate a model that never needed it."""
    events, _, _, _ = _run_code(monkeypatch, tmp_path)
    _plugin(monkeypatch, False)
    assert code.main(["--model", SMOL]) == 0
    assert events == ["start", "pi", "stop"]


def test_the_picker_hides_a_family_whose_plugin_is_missing(monkeypatch, tmp_path):
    """The menu must not offer what the guard will immediately refuse — the same
    inconsistency the tool-parser filter exists to prevent."""
    seen = {}
    _run_code(monkeypatch, tmp_path, collection=[(KOLIBRI_ID, 28.7)] + FITS,
              keystrokes="", vram_gib=31.86, ram_gib=120.0)
    _plugin(monkeypatch, False)
    real = code.select_model
    monkeypatch.setattr(code, "select_model",
                        lambda ranked, tty=None: seen.setdefault("ranked", ranked)
                        and None or real(ranked, tty=tty))
    code.main([])
    offered = [r.checkpoint.repo_id for r in seen["ranked"]]
    assert KOLIBRI_ID not in offered, offered


def test_the_picker_offers_kolibri_when_the_plugin_is_there(monkeypatch, tmp_path):
    """The failing control: the filter must key on the plugin, not on the family."""
    seen = {}
    _run_code(monkeypatch, tmp_path, collection=[(KOLIBRI_ID, 28.7)] + FITS,
              keystrokes="", vram_gib=31.86, ram_gib=120.0)
    _plugin(monkeypatch, True)
    real = code.select_model
    monkeypatch.setattr(code, "select_model",
                        lambda ranked, tty=None: seen.setdefault("ranked", ranked)
                        and None or real(ranked, tty=tty))
    code.main([])
    assert KOLIBRI_ID in [r.checkpoint.repo_id for r in seen["ranked"]]


# ---- Kolibri 1.1: plugin release 2, and H100 / B200-class GPUs only ------------------------
#
# aleph-alpha-inference 2.0.0 serves Kolibri1_1ForCausalLM and refuses, at model load, any GPU
# whose compute capability is not 9.0 or 10.x (`_require_supported_gpu`). Refused here instead,
# before the supervisor, so a 3090/4090/5090 user does not pay for the download first.

KOLIBRI_11_ID = "xv0y5ncu/Kolibri-1.1-GLQ-trellis-3inst-3bpw"


def _cap(monkeypatch, cap):
    calls = []
    monkeypatch.setattr(code, "_compute_cap", lambda: (calls.append(1), cap)[1])
    return calls


@pytest.mark.parametrize("cap", ("8.6", "12.0"))
def test_kolibri_1_1_is_refused_off_h100_and_b200_before_the_server(monkeypatch, tmp_path,
                                                                    capsys, cap):
    events, made, _, _ = _run_code(monkeypatch, tmp_path)
    _plugin(monkeypatch, True)
    _cap(monkeypatch, cap)
    assert code.main(["--model", KOLIBRI_11_ID]) == 2
    assert made == [] and events == []
    err = capsys.readouterr().err
    assert cap in err and "H100" in err and "B200" in err, err


@pytest.mark.parametrize("cap", ("9.0", "10.0"))
def test_kolibri_1_1_serves_on_h100_and_b200(monkeypatch, tmp_path, cap):
    events, made, _, _ = _run_code(monkeypatch, tmp_path)
    _plugin(monkeypatch, True)
    _cap(monkeypatch, cap)
    assert code.main(["--model", KOLIBRI_11_ID]) == 0
    assert events == ["start", "pi", "stop"]
    extra = made[0]["extra_args"]
    assert extra[extra.index("--tool-call-parser") + 1] == "kolibri1"
    assert extra[extra.index("--reasoning-parser") + 1] == "kolibri1"
    assert "--speculative-config" not in " ".join(map(str, extra))


def test_attaching_to_a_kolibri_1_1_server_is_not_refused(monkeypatch, tmp_path):
    """--no-serve allocates nothing here; the server somebody else started is theirs."""
    events, _, _, _ = _run_code(monkeypatch, tmp_path, attach=True)
    _plugin(monkeypatch, True)
    _cap(monkeypatch, "12.0")
    assert code.main(["--model", KOLIBRI_11_ID, "--no-serve"]) == 0


def test_other_families_never_read_the_compute_capability(monkeypatch, tmp_path):
    _run_code(monkeypatch, tmp_path)
    _plugin(monkeypatch, True)
    calls = _cap(monkeypatch, "12.0")
    assert code.main(["--model", KOLIBRI_ID]) == 0
    assert code.main(["--model", SMOL]) == 0
    assert calls == []


def test_kolibri_1_1_without_the_plugin_names_release_2_and_its_vllm(monkeypatch, tmp_path,
                                                                     capsys):
    events, made, _, _ = _run_code(monkeypatch, tmp_path)
    _plugin(monkeypatch, False)
    _cap(monkeypatch, "9.0")
    assert code.main(["--model", KOLIBRI_11_ID]) == 2
    assert made == [] and events == []
    err = capsys.readouterr().err
    assert "aleph-alpha-inference[cuda]>=2" in err, err
    assert ">=0.33.0,<0.34.0" in err and "0.29" not in err, err
    assert "Kolibri1ForCausalLM" not in err, err


def test_kolibri_1_without_the_plugin_keeps_its_own_pin(monkeypatch, tmp_path, capsys):
    _run_code(monkeypatch, tmp_path)
    _plugin(monkeypatch, False)
    assert code.main(["--model", KOLIBRI_ID]) == 2
    assert ">=0.29.0,<0.30.0" in capsys.readouterr().err


def test_the_picker_hides_kolibri_1_1_on_an_unsupported_gpu(monkeypatch, tmp_path):
    seen = {}
    _run_code(monkeypatch, tmp_path, collection=[(KOLIBRI_11_ID, 28.7)] + FITS,
              keystrokes="", vram_gib=31.86, ram_gib=120.0)
    _plugin(monkeypatch, True)
    _cap(monkeypatch, "12.0")
    real = code.select_model
    monkeypatch.setattr(code, "select_model",
                        lambda ranked, tty=None: seen.setdefault("ranked", ranked)
                        and None or real(ranked, tty=tty))
    code.main([])
    assert KOLIBRI_11_ID not in [r.checkpoint.repo_id for r in seen["ranked"]]


# ---- --switchyard: pi through NVIDIA's Switchyard router ------------------------------------
#
# The local model answers and judges each new task; a task it rates below the threshold goes to
# an OpenRouter model. Everything Switchyard-side is faked at `glq.switchyard`'s seams, so these
# need no Rust, no network and no key.

import tomllib  # noqa: E402
from types import SimpleNamespace  # noqa: E402

from glq import switchyard as sy  # noqa: E402
from glq import switchyard_review as swr  # noqa: E402

SY_SLUG = "example-org/capable-model"
#: The capable model's `reasoning` block in OpenRouter's catalog (deepseek-v4.1-flash-1017's).
SY_REASONING = {"mandatory": False, "default_enabled": True,
                "supported_efforts": ["max", "high", "low", "none"], "default_effort": "high"}
GLM ="xv0y5ncu/GLM-5.3-Flash-GLQ-trellis-3inst-4bpw"
JUDGE = ["--switchyard-mode", "judge"]
PROXY_URL = "http://127.0.0.1:4555"
REVIEW_EVENTS = ["start", "sw_start", "rv_start", "pi", "rv_stop", "sw_stop", "stop"]


class _FakeRouter:
    """Stands in for `SwitchyardServer`: records how it was built and when it ran."""

    def __init__(self, events, built, fail=None, **kw):
        self.events, self.kw, self.fail = events, kw, fail
        self.base_url = f"http://{kw.get('host', '127.0.0.1')}:{kw['port']}"
        built.append(kw)

    def start(self):
        if self.fail:
            raise RuntimeError(self.fail)
        self.events.append("sw_start")

    def stop(self):
        self.events.append("sw_stop")


class _FakeProxy:
    """Stands in for `ReviewProxy`: no socket, a fixed port, and when it ran."""

    def __init__(self, events, built, **kw):
        self.events, self.kw, self.base_url = events, kw, PROXY_URL
        built.append(kw)

    def start(self):
        self.events.append("rv_start")

    def stop(self):
        self.events.append("rv_stop")


class _FakeRater:
    def __init__(self, built, probe, base_url, model, thinking_off=None, **kw):
        self.base_url, self.model, self.thinking_off = base_url, model, thinking_off
        self._probe = probe
        built.append(self)

    def probe(self):
        return self._probe


def _run_switchyard(monkeypatch, tmp_path, argv, *, key="sk-or-test-key", server=True,
                    version="0.4.0", port_busy=False,
                    catalog=("ok", 200_000, True, SY_REASONING),
                    dry=(True, "server OK: switchyard"), stats=None, start_error=None,
                    probe=(True, "P(yes) 0.97, label mass 0.99, 412 ms"),
                    model=ARETE, **kw):
    """`_run_code`, plus every Switchyard seam. Returns what each one saw and glq-code's rc."""
    events, made, ran, _wrote = _run_code(monkeypatch, tmp_path, **kw)
    home = tmp_path / "glqhome"
    monkeypatch.setenv("GLQ_HOME", str(home))
    if key is None:
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    else:
        monkeypatch.setenv("OPENROUTER_API_KEY", key)
    binary = tmp_path / "cargo" / "switchyard-server"
    seen = SimpleNamespace(looked=[], dried=[], routers=[], pi=[], stats_asked=[], proxies=[],
                           raters=[])
    monkeypatch.setattr(swr, "ReviewProxy", lambda **pkw: _FakeProxy(events, seen.proxies,
                                                                     **pkw))
    monkeypatch.setattr(swr, "Rater", lambda *a, **rkw: _FakeRater(seen.raters, probe, *a,
                                                                   **rkw))
    monkeypatch.setattr(sy, "find_server", lambda: binary if server else None)
    monkeypatch.setattr(sy, "server_version", lambda b, **k: version)
    monkeypatch.setattr(sy, "port_in_use", lambda port, **k: port_busy)
    monkeypatch.setattr(sy, "openrouter_model",
                        lambda slug, **k: seen.looked.append(slug) or catalog)
    monkeypatch.setattr(sy, "dry_run", lambda b, c, env=None, **k:
                        seen.dried.append((str(b), str(c), dict(env or {}))) or dry)
    monkeypatch.setattr(sy, "SwitchyardServer", lambda **skw: _FakeRouter(
        events, seen.routers, fail=start_error, **skw))
    monkeypatch.setattr(sy, "stats",
                        lambda base_url, **k: seen.stats_asked.append(base_url) or stats)
    monkeypatch.setattr(code, "write_pi_models", lambda path, base_url, ids, **wkw:
                        seen.pi.append({"base_url": base_url, "ids": list(ids), **wkw}))
    full = argv if "--model" in argv else ["--model", model, *argv]
    rc = raised = None
    try:
        rc = code.main(full)
    except (Exception, SystemExit) as exc:          # noqa: BLE001 - the crash-path tests read it
        raised = exc
    return SimpleNamespace(rc=rc, raised=raised, events=events, made=made, ran=ran, home=home,
                           binary=binary, **vars(seen))


def _routes(r):
    return tomllib.loads((r.home / "switchyard" / "routes.toml").read_text())


def test_switchyard_runs_inside_the_server_s_lifetime(monkeypatch, tmp_path):
    """vLLM first (the router forwards to it), the router second, the review proxy third, pi
    last; stopped in reverse."""
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG])
    assert r.rc == 0
    assert r.events == REVIEW_EVENTS


def test_judge_mode_runs_without_the_review_proxy(monkeypatch, tmp_path):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG,
                                                *JUDGE])
    assert r.rc == 0
    assert r.events == ["start", "sw_start", "pi", "sw_stop", "stop"]
    assert r.proxies == [] and r.raters == []


@pytest.mark.parametrize("mode", [[], JUDGE])
def test_pi_talks_to_the_router_s_route(monkeypatch, tmp_path, mode):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG,
                                                *mode, "--", "--continue"])
    cmd, _env = r.ran[0]
    assert cmd[1:] == ["--provider", "switchyard", "--model", "switchyard", "--continue"]


@pytest.mark.parametrize("mode,order", [([], REVIEW_EVENTS),
                                        (JUDGE, ["start", "sw_start", "pi", "sw_stop", "stop"])])
def test_a_crashing_pi_still_stops_the_router_then_the_server(monkeypatch, tmp_path, mode,
                                                               order):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG,
                                                *mode], pi_exit=RuntimeError("pi fell over"))
    assert isinstance(r.raised, RuntimeError)
    assert r.events == order


# -- review mode: the local model answers first and rates its own answer ---------------------

def test_review_mode_routes_each_tier_through_its_own_passthrough(monkeypatch, tmp_path):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG,
                                                "--max-model-len", "65536"])
    doc = _routes(r)
    assert set(doc["targets"]) == {"local", "capable"}
    assert doc["targets"]["local"]["id"] == ARETE and doc["targets"]["capable"]["id"] == SY_SLUG
    assert {k: v["type"] for k, v in doc["routes"].items()} == {"local": "passthrough",
                                                                "capable": "passthrough"}
    assert doc["routes"]["local"]["context_window"] == 65536


def test_pi_talks_to_the_review_proxy_which_talks_to_the_router(monkeypatch, tmp_path):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG,
                                                "--switchyard-port", "4100",
                                                "--max-model-len", "65536"])
    glq_entry, router = r.pi
    assert glq_entry["base_url"] == "http://127.0.0.1:8000/v1"
    assert router["provider"] == "switchyard" and router["ids"] == ["switchyard"]
    assert router["base_url"] == PROXY_URL + "/v1"
    assert router["compat"] == sy.PI_COMPAT
    assert router["context_window"] == 65536
    (proxy,) = r.proxies
    assert proxy["router_url"] == "http://127.0.0.1:4100"


def test_review_mode_gives_pi_s_switchyard_entry_the_served_family_s_thinking_levels(
        monkeypatch, tmp_path):
    """Without them pi shows "thinking off" on the Switchyard route and sends no level, and
    both tiers think at their own defaults (on the box, 2026-12-10: 8,192 reasoning tokens
    each, then `length`)."""
    from glq.tooling import pi_model_fields
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG])
    glq_entry, router = r.pi
    fields = pi_model_fields(ARETE)
    assert fields["reasoning"] is True
    assert router["model_fields"] == {sy.ROUTE_ID: fields}
    assert glq_entry["model_fields"] == {ARETE: fields}


def test_the_proxy_gets_the_capable_model_s_reasoning_block_from_the_catalog(monkeypatch,
                                                                             tmp_path):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG])
    assert r.proxies[0]["capable_reasoning"] == SY_REASONING


def test_the_served_model_rates_through_systemone_with_reasoning_off(monkeypatch, tmp_path):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG])
    (rater,) = r.raters
    assert rater.base_url == "http://127.0.0.1:8000/v1" and rater.model == ARETE
    assert rater.thinking_off == {"chat_template_kwargs": {"enable_thinking": False}}
    policy = r.proxies[0]["policy"]
    assert policy.rater is rater and policy.threshold == 0.5


def test_the_threshold_flag_reaches_the_review(monkeypatch, tmp_path):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG,
                                                "--switchyard-threshold", "0.7"])
    assert r.proxies[0]["policy"].threshold == 0.7


def test_a_model_that_cannot_rate_is_refused_and_everything_comes_down(monkeypatch, tmp_path,
                                                                        capsys):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG],
                        probe=(False, "HTTP 404: Not Found"))
    err = capsys.readouterr().err
    assert r.rc == 2
    assert r.events == ["start", "sw_start", "sw_stop", "stop"] and r.ran == []
    assert r.proxies == []
    assert "/v1/systemone" in err and "HTTP 404" in err and "--switchyard-mode judge" in err


def test_the_review_summary_is_printed_when_pi_exits(monkeypatch, tmp_path, capsys):
    _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG])
    err = capsys.readouterr().err
    assert "switchyard review: no answers were rated" in err
    assert err.index("switchyard review:") > err.index("review log:")   # after the banner


def test_the_review_log_goes_under_glq_home(monkeypatch, tmp_path, capsys):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG])
    assert str(r.home / "switchyard" / "review.jsonl") in capsys.readouterr().err


def test_the_review_banner_says_what_escalates_and_who_pays(monkeypatch, tmp_path, capsys):
    _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG])
    err = capsys.readouterr().err
    assert "/v1/systemone" in err and "P(solved) >= 0.5" in err
    assert "billed" in err and "keeps the local answer" in err
    # the third rule: a message that asks for the capable model, rated at the same rater
    assert "asks for the capable model" in err and "P(asked) >= 0.5" in err


def test_the_mode_can_come_from_the_installed_config(monkeypatch, tmp_path):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG],
                        cfg={"switchyard_mode": "judge"})
    assert r.rc == 0 and "switchyard" in _routes(r)["routes"] and r.proxies == []


def test_a_bad_mode_in_the_installed_config_is_refused(monkeypatch, tmp_path, capsys):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG],
                        cfg={"switchyard_mode": "vgr"})
    _refused(r, capsys, "switchyard_mode", "vgr")


def test_an_unknown_mode_flag_is_a_parse_error(monkeypatch, tmp_path):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG,
                                                "--switchyard-mode", "vgr"])
    assert isinstance(r.raised, SystemExit) and r.raised.code == 2
    assert r.events == []


def test_the_routes_file_puts_the_local_model_on_both_local_roles(monkeypatch, tmp_path):
    """The served model answers (`local`) and judges (`judge`); OpenRouter is `capable`. The
    judge's call turns Arete's reasoning off: Switchyard reads the verdict from `content`."""
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG,
                                                "--max-model-len", "65536", *JUDGE])
    doc = _routes(r)
    assert doc["llm_clients"]["glq"]["base_url"] == "http://127.0.0.1:8000/v1"
    assert doc["llm_clients"]["openrouter"]["api_key_env"] == "OPENROUTER_API_KEY"
    assert doc["targets"]["local"]["id"] == ARETE
    assert doc["targets"]["judge"] == {"id": ARETE, "llm_client": "glq", "extra_body": {
        "chat_template_kwargs": {"enable_thinking": False}}}
    assert doc["targets"]["capable"]["id"] == SY_SLUG
    route = doc["routes"]["switchyard"]
    assert route["base_threshold"] == 0.5
    assert route["max_output_tokens"] == 1024
    assert route["context_window"] == 65536


def test_the_key_is_never_written_down(monkeypatch, tmp_path):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG],
                        key="sk-or-very-secret")
    assert "sk-or-very-secret" not in (r.home / "switchyard" / "routes.toml").read_text()
    for entry in r.pi:
        assert "sk-or-very-secret" not in repr(entry)
    # The router's environment carries it, on purpose; nothing else it was built with does.
    built = {k: v for k, v in r.routers[0].items() if k != "env"}
    assert "sk-or-very-secret" not in repr(built)


def test_the_router_inherits_the_key_through_its_environment(monkeypatch, tmp_path):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG])
    assert r.routers[0]["env"]["OPENROUTER_API_KEY"] == "sk-or-test-key"
    assert r.dried[0][2]["OPENROUTER_API_KEY"] == "sk-or-test-key"


def test_the_threshold_flag_reaches_the_route(monkeypatch, tmp_path):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG,
                                                "--switchyard-threshold", "0.7", *JUDGE])
    assert _routes(r)["routes"]["switchyard"]["base_threshold"] == 0.7


@pytest.mark.parametrize("bad", ["-0.1", "1.5", "half"])
def test_a_threshold_outside_0_1_is_a_parse_error(monkeypatch, tmp_path, bad):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG,
                                                "--switchyard-threshold", bad])
    assert isinstance(r.raised, SystemExit) and r.raised.code == 2
    assert r.events == []


def test_a_judge_that_cannot_stop_reasoning_gets_room_and_a_warning(monkeypatch, tmp_path,
                                                                    capsys):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG,
                                                *JUDGE], model=GLM)
    assert r.rc == 0
    assert "extra_body" not in _routes(r)["targets"]["judge"]
    assert _routes(r)["routes"]["switchyard"]["max_output_tokens"] == 8192
    assert "reasons before" in capsys.readouterr().err


def test_the_router_is_built_with_the_file_it_was_checked_with(monkeypatch, tmp_path):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG])
    cfg = str(r.home / "switchyard" / "routes.toml")
    assert r.dried[0][:2] == (str(r.binary), cfg)
    built = r.routers[0]
    assert str(built["binary"]) == str(r.binary) and str(built["config"]) == cfg
    assert built["port"] == 4000


def test_another_port_moves_the_router_and_pi_with_it(monkeypatch, tmp_path):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG,
                                                "--switchyard-port", "4100", *JUDGE])
    assert r.routers[0]["port"] == 4100
    assert r.pi[-1]["base_url"] == "http://127.0.0.1:4100/v1"


def test_pi_gets_a_switchyard_provider_beside_the_glq_one(monkeypatch, tmp_path):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG,
                                                "--max-model-len", "65536", *JUDGE])
    glq_entry, router = r.pi
    assert glq_entry["base_url"] == "http://127.0.0.1:8000/v1" and glq_entry["ids"] == [ARETE]
    assert glq_entry.get("provider", "glq") == "glq"
    assert router["provider"] == "switchyard"
    assert router["base_url"] == "http://127.0.0.1:4000/v1"
    assert router["ids"] == ["switchyard"]
    assert router["compat"] == sy.PI_COMPAT
    assert router["context_window"] == 65536
    assert router["max_tokens"] == configure.pi_max_tokens(65536)
    # In judge mode pi talks to Switchyard directly: nothing could turn Arete's switches into
    # OpenRouter's, so the entry declares no levels.
    assert not router.get("model_fields")


def test_pi_s_window_is_the_smaller_of_the_two_models(monkeypatch, tmp_path):
    """Switchyard's pi guide: use the smallest context window among the route's targets. pi
    compacts at that window; past it the OpenRouter model would refuse the turn."""
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG,
                                                "--max-model-len", "65536", *JUDGE],
                        catalog=("ok", 32_768, True, None))
    assert r.pi[-1]["context_window"] == 32_768
    assert _routes(r)["routes"]["switchyard"]["context_window"] == 32_768


def test_pi_s_window_is_the_smaller_of_the_two_models_in_review_mode_too(monkeypatch, tmp_path):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG,
                                                "--max-model-len", "65536"],
                        catalog=("ok", 32_768, True, None))
    assert r.pi[-1]["context_window"] == 32_768
    assert {v["context_window"] for v in _routes(r)["routes"].values()} == {32_768}


def test_the_model_can_come_from_the_installed_config(monkeypatch, tmp_path):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard"],
                        cfg={"switchyard_model": SY_SLUG})
    assert r.rc == 0 and r.looked == [SY_SLUG]
    assert _routes(r)["targets"]["capable"]["id"] == SY_SLUG


def test_the_flag_wins_over_the_installed_config(monkeypatch, tmp_path):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG],
                        cfg={"switchyard_model": "example-org/other"})
    assert _routes(r)["targets"]["capable"]["id"] == SY_SLUG


def test_routing_stats_are_printed_when_pi_exits(monkeypatch, tmp_path, capsys):
    snap = {"targets": {"local": {"model": ARETE, "calls": 3},
                        "capable": {"model": SY_SLUG, "calls": 1}},
            "classifier": {"targets": {"judge": {"model": ARETE, "calls": 2}}}}
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG],
                        stats=snap)
    assert r.stats_asked == ["http://127.0.0.1:4000"]
    assert sy.stats_line(snap) in capsys.readouterr().err


def test_unreadable_stats_print_nothing(monkeypatch, tmp_path, capsys):
    """No stats is not "no calls": a router that stopped answering must not claim nothing was
    routed."""
    _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG])
    err = capsys.readouterr().err
    assert "answered" not in err and sy.stats_line({}) not in err


@pytest.mark.parametrize("mode", [[], JUDGE])
def test_the_banner_names_both_models_and_who_pays(monkeypatch, tmp_path, capsys, mode):
    _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG, *mode])
    err = capsys.readouterr().err
    assert SY_SLUG in err and ARETE in err
    assert "OpenRouter" in err and "billed" in err
    assert "0.5" in err


# -- refusals: each before vLLM starts, so a missing piece costs seconds, not a weight load --

def _refused(r, capsys, *needles):
    err = capsys.readouterr().err
    assert r.rc == 2, (r.rc, r.raised, err)
    assert r.events == [], "started something for a session that cannot run"
    for n in needles:
        assert n in err, (n, err)
    return err


def test_no_openrouter_model_is_refused(monkeypatch, tmp_path, capsys):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard"])
    _refused(r, capsys, "--switchyard-model", "openrouter.ai/models")
    assert r.made == []


def test_a_missing_key_is_refused(monkeypatch, tmp_path, capsys):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG],
                        key=None)
    _refused(r, capsys, "OPENROUTER_API_KEY")
    assert r.made == []


def test_an_empty_key_is_refused(monkeypatch, tmp_path, capsys):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG],
                        key="")
    _refused(r, capsys, "OPENROUTER_API_KEY")


def test_a_missing_router_names_the_component_and_the_cargo_command(monkeypatch, tmp_path,
                                                                     capsys):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG],
                        server=False)
    _refused(r, capsys, "glq-setup --components switchyard", sy.CARGO_INSTALL)
    assert r.made == []


def test_another_router_version_is_refused(monkeypatch, tmp_path, capsys):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG],
                        version="0.5.1")
    _refused(r, capsys, "0.5.1", sy.SWITCHYARD_VERSION)


def test_a_busy_router_port_is_refused(monkeypatch, tmp_path, capsys):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG],
                        port_busy=True)
    _refused(r, capsys, "4000", "--switchyard-port")
    assert r.made == []


def test_the_router_cannot_take_vllm_s_port(monkeypatch, tmp_path, capsys):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG,
                                                "--switchyard-port", "8000"])
    _refused(r, capsys, "8000")


def test_a_model_openrouter_does_not_list_is_refused(monkeypatch, tmp_path, capsys):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG],
                        catalog=("missing", None, False, None))
    _refused(r, capsys, SY_SLUG, "openrouter.ai/models")
    assert r.made == []


def test_a_model_without_tool_calling_is_refused(monkeypatch, tmp_path, capsys):
    """pi sends tools on every turn; a capable tier that cannot take them fails every task it
    is given."""
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG],
                        catalog=("ok", 128_000, False, None))
    _refused(r, capsys, SY_SLUG, "tool")


def test_an_unreachable_catalog_warns_and_goes_on(monkeypatch, tmp_path, capsys):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG,
                                                "--max-model-len", "65536"],
                        catalog=("unreachable", None, False, None))
    assert r.rc == 0
    err = capsys.readouterr().err
    assert "could not check" in err and "thinking level" in err
    assert r.pi[-1]["context_window"] == 65536
    assert r.proxies[0]["capable_reasoning"] is None


def test_a_failed_dry_run_stops_before_vllm_with_switchyard_s_words(monkeypatch, tmp_path,
                                                                     capsys):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG],
                        dry=(False, "invalid server config: missing field `base_threshold`"))
    _refused(r, capsys, "missing field `base_threshold`")
    assert r.ran == []


def test_a_router_that_fails_to_start_frees_the_gpu(monkeypatch, tmp_path, capsys):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG],
                        start_error="switchyard-server exited with status 1")
    assert r.rc == 2
    assert r.events == ["start", "stop"] and r.ran == []
    assert "exited with status 1" in capsys.readouterr().err


@pytest.mark.parametrize("flag", [["--switchyard-model", SY_SLUG], ["--switchyard-port", "4100"],
                                  ["--switchyard-threshold", "0.6"],
                                  ["--switchyard-config", "/tmp/routes.toml"],
                                  ["--switchyard-mode", "judge"]])
def test_a_switchyard_setting_without_the_flag_is_refused(monkeypatch, tmp_path, capsys, flag):
    """The router can send work to a paid model, so only `--switchyard` turns it on."""
    r = _run_switchyard(monkeypatch, tmp_path, flag)
    _refused(r, capsys, "--switchyard")
    assert r.made == []


# -- your own routes file --------------------------------------------------------------------

MY_ROUTES = """schema_version = 1

[routes.mine]
id = "switchyard"
type = "llm_classifier"
context_window = 32768
"""


MY_REVIEW_ROUTES = """schema_version = 1

[routes.a]
id = "local"
type = "passthrough"
target = "mine"
context_window = 65536

[routes.b]
id = "capable"
type = "passthrough"
target = "theirs"
context_window = 32768
"""


def test_your_own_routes_file_is_checked_and_served_as_it_is(monkeypatch, tmp_path):
    mine = tmp_path / "my-routes.toml"
    mine.write_text(MY_ROUTES)
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-config", str(mine),
                                                "--max-model-len", "65536", *JUDGE], key=None)
    assert r.rc == 0, r.raised
    assert r.looked == [], "no OpenRouter model was named, so none is looked up"
    assert r.dried[0][1] == str(mine)
    assert str(r.routers[0]["config"]) == str(mine)
    assert not (r.home / "switchyard" / "routes.toml").exists()
    assert mine.read_text() == MY_ROUTES


def test_your_route_s_window_bounds_pi_s(monkeypatch, tmp_path):
    mine = tmp_path / "my-routes.toml"
    mine.write_text(MY_ROUTES)
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-config", str(mine),
                                                "--max-model-len", "65536", *JUDGE], key=None)
    assert r.pi[-1]["context_window"] == 32768


def test_a_routes_file_without_the_switchyard_route_is_refused(monkeypatch, tmp_path, capsys):
    """pi asks for the model `switchyard`; a file with no route of that id would answer every
    turn with an unknown-model error after vLLM had loaded."""
    mine = tmp_path / "my-routes.toml"
    mine.write_text(MY_ROUTES.replace('id = "switchyard"', 'id = "auto"'))
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-config", str(mine),
                                                *JUDGE], key=None)
    _refused(r, capsys, 'id = "switchyard"', str(mine))


def test_your_own_review_routes_are_served_with_your_threshold(monkeypatch, tmp_path):
    """In review mode the threshold is glq-code's, not Switchyard's, so it goes beside your
    file; the smaller of your two windows bounds pi's."""
    mine = tmp_path / "my-routes.toml"
    mine.write_text(MY_REVIEW_ROUTES)
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-config", str(mine),
                                                "--switchyard-threshold", "0.8",
                                                "--max-model-len", "131072"], key=None)
    assert r.rc == 0, r.raised
    assert str(r.routers[0]["config"]) == str(mine) and mine.read_text() == MY_REVIEW_ROUTES
    assert r.proxies[0]["policy"].threshold == 0.8
    # Your file names its own capable target, which glq-code cannot look up: pi's entry has no
    # levels and the proxy no catalog block, as before.
    assert not r.pi[-1].get("model_fields")
    assert r.proxies[0].get("capable_reasoning") is None
    assert r.pi[-1]["context_window"] == 32768


@pytest.mark.parametrize("missing", ["local", "capable"])
def test_a_review_routes_file_needs_both_routes(monkeypatch, tmp_path, capsys, missing):
    mine = tmp_path / "my-routes.toml"
    mine.write_text(MY_REVIEW_ROUTES.replace(f'id = "{missing}"', 'id = "other"'))
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-config", str(mine)],
                        key=None)
    _refused(r, capsys, f'id = "{missing}"', str(mine), "--switchyard-mode judge")


def test_an_unreadable_routes_file_is_refused(monkeypatch, tmp_path, capsys):
    mine = tmp_path / "my-routes.toml"
    mine.write_text("[routes.mine\n")
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-config", str(mine)],
                        key=None)
    _refused(r, capsys, str(mine))


def test_a_missing_routes_file_is_refused(monkeypatch, tmp_path, capsys):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-config",
                                                str(tmp_path / "nope.toml")])
    _refused(r, capsys, "nope.toml")


def test_without_the_flag_switchyard_is_never_touched(monkeypatch, tmp_path):
    """Plain glq-code must not look for a router, a key or OpenRouter."""
    def boom(*a, **k):
        raise AssertionError("glq-code reached Switchyard without --switchyard")

    r = _run_switchyard(monkeypatch, tmp_path, [], key=None)
    for name in ("find_server", "openrouter_model", "dry_run", "port_in_use", "SwitchyardServer"):
        monkeypatch.setattr(sy, name, boom)
    for name in ("Rater", "ReviewProxy", "ReviewPolicy"):
        monkeypatch.setattr(swr, name, boom)
    rc = code.main(["--model", ARETE])
    assert r.rc == 0 and rc == 0
    assert r.events[:3] == ["start", "pi", "stop"]
    assert r.routers == [] and all(e.get("provider", "glq") == "glq" for e in r.pi)


@pytest.mark.parametrize("extra", [["--switchyard-model", SY_SLUG],
                                   ["--switchyard-threshold", "0.6"]])
def test_your_own_routes_file_cannot_be_overridden_by_flags(monkeypatch, tmp_path, capsys, extra):
    """The models and the judge's threshold live in your file; a flag beside it would be
    ignored."""
    mine = tmp_path / "my-routes.toml"
    mine.write_text(MY_ROUTES)
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-config", str(mine),
                                                *extra, *JUDGE], key=None)
    _refused(r, capsys, "--switchyard-config", extra[0])


def test_your_own_review_routes_file_still_names_the_models(monkeypatch, tmp_path, capsys):
    mine = tmp_path / "my-routes.toml"
    mine.write_text(MY_REVIEW_ROUTES)
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-config", str(mine),
                                                "--switchyard-model", SY_SLUG], key=None)
    _refused(r, capsys, "--switchyard-config", "--switchyard-model")


@pytest.mark.parametrize("bad", ["0", "70000", "http"])
def test_a_router_port_outside_the_port_range_is_a_parse_error(monkeypatch, tmp_path, bad):
    r = _run_switchyard(monkeypatch, tmp_path, ["--switchyard", "--switchyard-model", SY_SLUG,
                                                "--switchyard-port", bad])
    assert isinstance(r.raised, SystemExit) and r.raised.code == 2
    assert r.events == []


# -- review mode: clef-flash rates on a server of its own above 24 GiB -----------------------

from glq import switchyard_rater as swrt  # noqa: E402

ARETE_BYTES = 18_236_907_824
CLEF4, CLEF2 = swrt.RATER_BUILDS
RATER_EVENTS = ["rater_start", "start", "sw_start", "rv_start", "pi", "rv_stop", "sw_stop",
                "stop", "rater_stop"]


def _run_review(monkeypatch, tmp_path, argv=(), *, vram_gib, weights=ARETE_BYTES,
                rater_error=None, **kw):
    """Review mode on a sized card, with the window lookups stubbed (they reach the Hub)."""
    monkeypatch.setattr(_FakeSup, "rater_error", rater_error)
    monkeypatch.setattr(code, "_model_max_len", lambda repo: 262_144)
    monkeypatch.setattr(code, "checkpoint_mtp", lambda repo: (0, False, 64))
    return _run_switchyard(monkeypatch, tmp_path,
                           ["--switchyard", "--switchyard-model", SY_SLUG, *argv],
                           vram_gib=vram_gib, ram_gib=64, weights_gib=weights / GIB, **kw)


def _built(r, model):
    return [m for m in r.made if m["model"] == model]


@pytest.mark.parametrize("vram_gib", [31.4, 31.86, 47.4, 95.6])
def test_above_24_gib_clef_rates_on_a_server_of_its_own(monkeypatch, tmp_path, vram_gib):
    r = _run_review(monkeypatch, tmp_path, vram_gib=vram_gib)
    assert r.rc == 0, r.raised
    assert r.events == RATER_EVENTS
    (rater_kw,) = _built(r, CLEF4.repo)
    assert rater_kw["port"] not in (8000, sy.DEFAULT_PORT)
    assert rater_kw["log_path"].name == "vllm-rater.log"
    assert rater_kw["gpu_memory_utilization"] == swrt.rater_utilization(
        CLEF4, int(vram_gib * GIB))
    # The worker that served was planned around the rater.
    assert _built(r, ARETE)[-1]["reserved_bytes"] == CLEF4.reserved_bytes
    (rater,) = r.raters
    assert rater.base_url == f"http://127.0.0.1:{rater_kw['port']}/v1"
    assert rater.model == CLEF4.repo and rater.thinking_off == swrt.THINKING_OFF


def test_on_32_gib_the_worker_s_window_makes_room_for_the_rater(monkeypatch, tmp_path):
    r = _run_review(monkeypatch, tmp_path, vram_gib=31.86)
    glq_entry = r.pi[0]
    assert glq_entry["context_window"] == 16384      # 65,536 alone


@pytest.mark.parametrize("vram_gib", [22.49, 23.99, 24.0])
def test_on_24_gib_or_less_the_worker_rates_itself(monkeypatch, tmp_path, capsys, vram_gib):
    r = _run_review(monkeypatch, tmp_path, vram_gib=vram_gib, argv=["--force"])
    assert r.rc == 0, r.raised
    assert r.events == REVIEW_EVENTS
    assert _built(r, CLEF4.repo) == [] and _built(r, CLEF2.repo) == []
    assert all(m.get("reserved_bytes", 0) == 0 for m in r.made)
    (rater,) = r.raters
    assert rater.base_url == "http://127.0.0.1:8000/v1" and rater.model == ARETE
    assert "24 GiB or less" in capsys.readouterr().err


def test_auto_falls_back_to_self_when_the_worker_fits_beside_no_build(monkeypatch, tmp_path,
                                                                       capsys):
    """Arete-27B 5 bpw on 32 GB fits alone and beside neither clef build."""
    five = "xv0y5ncu/Arete-27B-GLQ-trellis-3inst-5bpw"
    r = _run_review(monkeypatch, tmp_path, ["--model", five], vram_gib=31.86,
                    weights=21_277_885_240)
    assert r.rc == 0, r.raised
    assert r.events == REVIEW_EVENTS
    assert r.raters[0].model == five
    err = capsys.readouterr().err
    assert "does not fit beside clef-flash" in err and "4 bpw" in err and "2 bpw" in err


def test_forced_clef_refuses_when_the_worker_fits_beside_no_build(monkeypatch, tmp_path,
                                                                  capsys):
    r = _run_review(monkeypatch, tmp_path,
                    ["--model", "xv0y5ncu/Arete-27B-GLQ-trellis-3inst-5bpw",
                     "--switchyard-rater", "clef"], vram_gib=31.86, weights=21_277_885_240)
    _refused(r, capsys, "--switchyard-rater clef", "SHORT by")


def test_forced_clef_refuses_without_a_plan_for_two_servers(monkeypatch, tmp_path, capsys):
    r = _run_review(monkeypatch, tmp_path, ["--switchyard-rater", "clef",
                                            "--gpu-memory-utilization", "0.5"], vram_gib=95.6)
    _refused(r, capsys, "--switchyard-rater clef", "--gpu-memory-utilization")


@pytest.mark.parametrize("how", [["--switchyard-rater", "self"], "config"])
def test_self_keeps_the_worker_as_the_rater_on_any_card(monkeypatch, tmp_path, how):
    argv, cfg = (how, None) if how != "config" else ([], {"switchyard_rater": "self"})
    r = _run_review(monkeypatch, tmp_path, argv, vram_gib=95.6, cfg=cfg)
    assert r.rc == 0 and r.events == REVIEW_EVENTS and r.raters[0].model == ARETE


def test_a_bad_rater_in_the_installed_config_is_refused(monkeypatch, tmp_path, capsys):
    r = _run_review(monkeypatch, tmp_path, vram_gib=95.6, cfg={"switchyard_rater": "both"})
    _refused(r, capsys, "switchyard_rater", "both")


def test_judge_mode_never_starts_a_rater(monkeypatch, tmp_path):
    r = _run_review(monkeypatch, tmp_path, JUDGE, vram_gib=95.6)
    assert r.rc == 0 and r.events == ["start", "sw_start", "pi", "sw_stop", "stop"]
    assert _built(r, CLEF4.repo) == []


def test_the_rater_flag_is_review_mode_s_only(monkeypatch, tmp_path, capsys):
    r = _run_review(monkeypatch, tmp_path, [*JUDGE, "--switchyard-rater", "clef"],
                    vram_gib=95.6)
    _refused(r, capsys, "--switchyard-rater", "review")


def test_the_rater_flag_needs_switchyard(monkeypatch, tmp_path, capsys):
    events, _, _, _ = _run_code(monkeypatch, tmp_path)
    assert code.main(["--model", SMOL, "--switchyard-rater", "clef"]) == 2
    assert events == [] and "--switchyard-rater" in capsys.readouterr().err


def test_a_rater_that_cannot_rate_stops_both_servers(monkeypatch, tmp_path, capsys):
    r = _run_review(monkeypatch, tmp_path, vram_gib=95.6, probe=(False, "HTTP 404: Not Found"))
    assert r.rc == 2
    assert r.events == ["rater_start", "start", "sw_start", "sw_stop", "stop", "rater_stop"]
    err = capsys.readouterr().err
    assert CLEF4.repo in err and "--switchyard-rater self" in err


#: What `VllmSupervisor.start` raises when the private clef repo is out of reach.
NO_ACCESS = RuntimeError("vLLM exited with status 1 before it was ready.\n"
                         "huggingface_hub.errors.RepositoryNotFoundError: 401 Client Error")


def test_auto_rates_with_the_worker_when_the_rater_does_not_start(monkeypatch, tmp_path,
                                                                   capsys):
    """A rater that never came up costs the session its rater, not the session. The worker
    keeps the window it was planned beside the rater, and the note says how to get it back."""
    r = _run_review(monkeypatch, tmp_path, vram_gib=31.86, rater_error=NO_ACCESS)
    assert r.rc == 0, r.raised
    assert r.events == ["rater_failed", *REVIEW_EVENTS]
    used = r.proxies[0]["policy"].rater
    assert used.base_url == "http://127.0.0.1:8000/v1" and used.model == ARETE
    assert r.pi[0]["context_window"] == 16384
    err = capsys.readouterr().err
    assert "did not start" in err and "vLLM exited with status 1" in err
    # The cause, from the log tail the error carries; measured on the box it was this 401.
    assert "RepositoryNotFoundError: 401" in err
    assert "vllm-rater.log" in err and "--switchyard-rater self" in err


def test_forced_clef_stops_when_the_rater_does_not_start(monkeypatch, tmp_path, capsys):
    r = _run_review(monkeypatch, tmp_path, ["--switchyard-rater", "clef"], vram_gib=95.6,
                    rater_error=NO_ACCESS)
    assert r.rc == 2, r.raised
    assert r.events == ["rater_failed"], "the worker started for a session that cannot run"
    err = capsys.readouterr().err
    assert "--switchyard-rater clef" in err and "RepositoryNotFoundError" in err


def test_a_crashing_pi_still_stops_the_rater_last(monkeypatch, tmp_path):
    r = _run_review(monkeypatch, tmp_path, vram_gib=95.6, pi_exit=RuntimeError("pi fell over"))
    assert isinstance(r.raised, RuntimeError)
    assert r.events == RATER_EVENTS


def test_the_banner_names_the_rater_and_what_it_reserves(monkeypatch, tmp_path, capsys):
    _run_review(monkeypatch, tmp_path, vram_gib=31.86)
    err = capsys.readouterr().err
    assert CLEF4.repo in err and f"{CLEF4.reserved_bytes / GIB:.2f} GiB" in err
    assert "vllm-rater.log" in err
