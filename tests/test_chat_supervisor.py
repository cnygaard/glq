"""`glq-chat` owns the vLLM server's lifetime, so the GPU is free when you stop chatting.

Before this, a new user ran three commands across two terminals: `vllm serve …` in one,
`glq-chat` in another, then typed a URL into a browser. Running them out of order gave a
chat window with an empty model dropdown, because the UI was built whether or not a server
existed. And the documented serve command passed no `--gpu-memory-utilization`, so vLLM took
its default 0.9 — on a 24 GB card serving a 1.8 GB model that reserves ~21.6 GB of KV pool
and holds it until the process dies. For someone who also wants to play a game on that card,
that is not a background service, it is the whole GPU.

vLLM has no lazy load and no idle unload (Ollama has both), so "leave it running" is not
available to us. One process therefore owns the whole lifetime: start it, use it, and on
exit — including the crash path — take it down.

The supervisor lives apart from `glq/chat.py` so these tests need neither gradio nor a GPU:
every process and probe is injected.
"""
from __future__ import annotations

import inspect
import io
import os
import sys
import tempfile
import types
from pathlib import Path

import pytest

import glq.supervisor as sup_mod
from glq.supervisor import VllmSupervisor


class FakeProc:
    """Just enough of Popen: it stays alive until terminated, and records how it died."""

    def __init__(self, argv, alive_for=0, output=(), env=None):
        self.argv = argv
        self.env = env
        self.pid = 4242                      # a pgid-leader stand-in for group-kill tests
        self.spawn_kwargs = {}
        self.terminated = self.killed = False
        self.waited = False
        self._alive_for = alive_for          # polls before it "exits" on its own; 0 = forever
        self._polls = 0
        self.stdout = iter(output)

    def poll(self):
        self._polls += 1
        if self._alive_for and self._polls > self._alive_for:
            return 1                          # exited, non-zero
        return None                           # still running

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        self.waited = True
        if self.ignores_terminate and not self.killed:
            raise TimeoutError("did not die")
        return 0

    ignores_terminate = False


def _sup(*, healthy_after=1, alive_for=0, output=(), **kw):
    """A supervisor whose clock, sleep, probe and process factory are all fakes."""
    spawned = []
    calls = {"probe": 0}

    def spawn(argv, **kw):
        # A real child writes to the handle it is handed. Modelling that is what lets these
        # tests cover the progress reporting and the failure quoting, both of which now read
        # the child's log rather than a pipe.
        fh = kw.get("stdout")
        if fh is not None and hasattr(fh, "write"):
            for line in output:
                fh.write(line)
            fh.flush()
        p = FakeProc(argv, alive_for=alive_for, output=output, env=kw.get("env"))
        p.spawn_kwargs = kw
        spawned.append(p)
        return p

    def probe(_base_url):
        calls["probe"] += 1
        return calls["probe"] >= healthy_after

    clock = {"t": 0.0}
    # Never the real ~/.glq/vllm.log: these tests must not write to the user's home.
    kw.setdefault("log_path", Path(tempfile.mkdtemp()) / "vllm.log")
    # Pin the device: these tests describe each mode explicitly, and auto-detection on
    # the machine running the suite (no vllm metadata, no nvidia-smi) would land on cpu
    # and flip every GPU-flag assertion.
    kw.setdefault("device", "cuda")
    sup = VllmSupervisor(
        model="xv0y5ncu/SmolLM3-3B-trellis-3inst-4bpw-kernel",
        port=8000,
        spawn=spawn, probe=probe,
        sleep=lambda s: clock.__setitem__("t", clock["t"] + s),
        monotonic=lambda: clock["t"],
        **kw)
    return sup, spawned


# ------------------------------------------------------------------ attach vs start

def test_an_already_serving_endpoint_is_reused_not_duplicated():
    """Repeat runs must be instant, and a second vLLM on the same port would fail anyway."""
    sup, spawned = _sup(healthy_after=1)          # healthy on the very first probe

    started = sup.start()

    assert started is False, "reported starting a server when one was already up"
    assert spawned == [], "spawned a second vLLM against a live endpoint"


def test_it_starts_vllm_when_nothing_is_serving():
    sup, spawned = _sup(healthy_after=3)           # unhealthy twice, then up

    started = sup.start()

    assert started is True
    assert len(spawned) == 1
    argv = spawned[0].argv
    assert "serve" in argv and sup.model in argv
    assert "--quantization" in argv and "glq" in argv
    assert "8000" in argv


def test_it_never_spawns_when_told_to_attach_only():
    """`--no-serve` keeps the old behaviour for anyone running their own server."""
    sup, spawned = _sup(healthy_after=99, serve=False)

    with pytest.raises(RuntimeError, match="no server"):
        sup.start()
    assert spawned == []


# ------------------------------------------------------- the GPU has another job to do

def test_it_caps_the_kv_pool_so_the_card_is_not_seized():
    """vLLM defaults to 0.9 of total VRAM for the KV pool and never gives it back. On a
    machine that also runs games, the default is the bug."""
    sup, spawned = _sup(healthy_after=2, gpu_memory_utilization=0.35)

    sup.start()

    argv = spawned[0].argv
    assert "--gpu-memory-utilization" in argv
    assert argv[argv.index("--gpu-memory-utilization") + 1] == "0.35"


def test_a_default_utilisation_is_supplied_rather_than_left_to_vllm():
    sup, spawned = _sup(healthy_after=2)
    sup.start()
    assert "--gpu-memory-utilization" in spawned[0].argv


# --------------------------------------------------------------------- teardown

def test_the_child_is_stopped_when_the_caller_finishes():
    sup, spawned = _sup(healthy_after=2)
    sup.start()

    sup.stop()

    assert spawned[0].terminated, "vLLM was left running; the GPU stays reserved"


def test_the_child_is_stopped_even_if_the_caller_raises():
    """The VRAM-release guarantee has to hold on the crash path, which is where it matters."""
    sup, spawned = _sup(healthy_after=2)

    with pytest.raises(ZeroDivisionError):
        with sup:
            raise ZeroDivisionError("the UI fell over")

    assert spawned[0].terminated


def test_a_child_that_ignores_terminate_is_killed():
    sup, spawned = _sup(healthy_after=2)
    sup.start()
    spawned[0].ignores_terminate = True

    sup.stop()

    assert spawned[0].killed, "a wedged vLLM would hold the GPU forever"


def test_attaching_to_someone_elses_server_does_not_stop_it():
    """We did not start it, so it is not ours to kill."""
    sup, spawned = _sup(healthy_after=1)
    sup.start()
    sup.stop()
    assert spawned == []


# ------------------------------------------------------------ failure is legible

def test_a_child_that_never_becomes_healthy_reports_its_own_output():
    """'failed to start' is useless. vLLM said why — quote it."""
    sup, _ = _sup(healthy_after=10**6, timeout=5.0,
                  output=["INFO loading weights\n", "ERROR: port 8000 already in use\n"])

    with pytest.raises(RuntimeError) as e:
        sup.start()

    assert "port 8000 already in use" in str(e.value)


def test_a_child_that_exits_early_is_not_waited_on():
    """If vLLM dies in 2 seconds, do not sit through the whole health timeout."""
    sup, _ = _sup(healthy_after=10**6, alive_for=2, timeout=10_000.0,
                  output=["ERROR: CUDA out of memory\n"])

    with pytest.raises(RuntimeError) as e:
        sup.start()

    assert "exited" in str(e.value).lower()
    assert "out of memory" in str(e.value)


# ==================================================================== the command

# The supervisor above is only useful if `glq-chat` actually uses it. These tests drive
# `main()` with the process, the probe and the UI all replaced, so they need neither gradio
# nor a GPU — which also means `glq.chat` must stay importable without the `chat` extra.



class _FakeSup(VllmSupervisor):
    """Records lifecycle order, because "UI built before the server answered" is the exact
    bug this replaces: it produced a chat window with an empty model dropdown.

    Subclasses the REAL supervisor and overrides only the lifecycle. `__init__` is pure
    planning — nothing spawned, nothing written — so the pre-flight fit check here runs
    against the real planners and the real `resident_bytes` / `pinned_host_bytes` properties
    rather than against a stand-in that would have to re-declare them. `device` is injected
    by `_run_chat` because the only I/O `__init__` can do is `detect_device()`.
    """

    def __init__(self, events, **kw):
        super().__init__(**kw)
        self.events, self.kw = events, kw

    def __enter__(self):
        self.events.append("start")
        return self

    def __exit__(self, *_exc):
        self.events.append("stop")
        return False


def _run_chat(monkeypatch, argv, *, display=None, cfg=None, launch=None, models=("m",),
              vram_gib=None, ram_gib=None, swap_gib=0, weights_gib=None, offload=None):
    import glq.chat as chat

    events, made, launched = [], [], []

    monkeypatch.setattr(chat, "_installed_config", lambda: dict(cfg or {}))
    monkeypatch.setattr(chat, "_served_models", lambda _c: list(models))

    # Hardware and checkpoint lookups, all injected and all defaulting to "unknown".
    # `glq.fit.check_fit` returns `fits is None` when it cannot size the box, so every test
    # written before the pre-flight check keeps its original behaviour and no result depends
    # on the machine running pytest. The two checkpoint lookups also reach HuggingFace over
    # HTTP, which this suite was paying for silently.
    _gib = lambda v: None if v is None else int(v * (2 ** 30))      # noqa: E731
    monkeypatch.setattr(chat, "_vram_bytes", lambda: _gib(vram_gib))
    monkeypatch.setattr(chat, "_ram_bytes", lambda: _gib(ram_gib))
    monkeypatch.setattr(chat, "_swap_bytes", lambda: _gib(swap_gib))
    monkeypatch.setattr(chat, "_available_ram_bytes", lambda: _gib(ram_gib))
    monkeypatch.setattr(chat, "_gpu_name", lambda: None if vram_gib is None else "Test GPU")
    # `_checkpoint_bytes`, not `sizing_weights_bytes`: the lower seam, so
    # `sizing_weights_bytes`'s own logic — notably the `--gpu-memory-utilization`
    # short-circuit — stays under test, and a test that patches this seam itself still wins.
    monkeypatch.setattr(chat, "_checkpoint_bytes", lambda repo: _gib(weights_gib))
    monkeypatch.setattr(chat, "checkpoint_offload_bytes",
                        lambda repo: tuple(offload or (0, 0, 0)))
    # These tests are about the supervisor's process lifetime, not about HTTP. Both of the
    # `chat` extra's packages are stubbed out so the suite runs on an install that has
    # neither — which is exactly what CI has (`pip install .[hub]`), and what made twenty of
    # these tests fail there while passing on a development venv that happened to have them.
    monkeypatch.setattr(chat, "missing_chat_deps", lambda: [])
    monkeypatch.setattr(chat, "_openai_client", lambda *_a, **_kw: object())

    def sup(**kw):
        made.append(kw)
        # device pinned so the real __init__ never probes for a GPU
        return _FakeSup(events, **{"device": "cuda", **kw})

    monkeypatch.setattr(chat, "VllmSupervisor", sup)

    def build(base_url, model_list, **_kw):
        events.append("build_ui")
        demo = types.SimpleNamespace()
        demo.launch = lambda **kw: (launched.append(kw), events.append("launch"),
                                    launch and launch())[0]
        return demo

    monkeypatch.setattr(chat, "build_ui", build)

    for var in ("DISPLAY", "WAYLAND_DISPLAY"):
        monkeypatch.delenv(var, raising=False)
    if display:
        monkeypatch.setenv(display, ":0")

    return chat, events, made, launched


def test_the_server_is_started_before_the_ui_and_stopped_after_it(monkeypatch):
    chat, events, made, _ = _run_chat(monkeypatch, ["--model", "org/ckpt"])

    rc = chat.main(["--model", "org/ckpt"])

    assert rc == 0
    assert events == ["start", "build_ui", "launch", "stop"]
    assert made[0]["model"] == "org/ckpt"


def test_the_server_is_stopped_even_if_the_ui_falls_over(monkeypatch):
    """Otherwise a crashed UI leaves vLLM holding the card with nothing driving it."""
    def boom():
        raise RuntimeError("gradio could not bind port 7860")

    chat, events, _, _ = _run_chat(monkeypatch, [], launch=boom)

    with pytest.raises(RuntimeError):
        chat.main(["--model", "org/ckpt"])

    assert events[-1] == "stop"


def _build_kwargs(monkeypatch, chat):
    """The keyword arguments `main` passes to `build_ui`."""
    seen = {}

    def build(base_url, model_list, **kw):
        seen.update(kw)
        return types.SimpleNamespace(launch=lambda **_kw: None)

    monkeypatch.setattr(chat, "build_ui", build)
    return seen


def test_a_default_thinking_model_is_served_with_its_reasoning_parser(monkeypatch):
    """Without it, Nemotron 3.5's reasoning and a literal `</think>` land in the chat."""
    model = "xv0y5ncu/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GLQ-trellis-3inst-4bpw"
    chat, _events, made, _ = _run_chat(monkeypatch, ["--model", model])
    built = _build_kwargs(monkeypatch, chat)

    assert chat.main(["--model", model]) == 0
    assert made[0]["extra_args"] == ["--reasoning-parser", "nemotron_v3"]
    assert built["thinking"] is True


def test_glm_5_is_served_with_full_cuda_graphs_in_the_chat(monkeypatch):
    """Under vLLM's default FULL_AND_PIECEWISE graphs GLM-5.3 returns NaN logits; FULL serves
    it correctly (`tests/test_serve_profiles.py` has the measurements). The flag is added by
    the supervisor, so build the REAL one from the exact kwargs glq-chat passed and read the
    command it would run."""
    model = "xv0y5ncu/GLM-5.3-Flash-GLQ-trellis-3inst-4bpw"
    chat, _events, made, _ = _run_chat(monkeypatch, ["--model", model])
    _build_kwargs(monkeypatch, chat)

    assert chat.main(["--model", model]) == 0
    argv = VllmSupervisor(**{"device": "cuda", **made[0]}).argv()
    i = argv.index("--compilation-config")
    assert argv[i:i + 2] == ["--compilation-config", '{"cudagraph_mode":"FULL"}']
    # and the chat's own flags still arrive: GLM thinks by default
    assert made[0]["extra_args"] == ["--reasoning-parser", "glm47"]


def test_a_model_that_does_not_think_by_default_gets_no_parser(monkeypatch):
    model = "xv0y5ncu/gemma-4-26B-A4B-it-GLQ-trellis-3inst-4bpw"
    chat, _events, made, _ = _run_chat(monkeypatch, ["--model", model])
    built = _build_kwargs(monkeypatch, chat)

    assert chat.main(["--model", model]) == 0
    assert not made[0].get("extra_args")
    assert built["thinking"] is False


def test_no_serve_keeps_the_old_attach_only_behaviour(monkeypatch):
    chat, _, made, _ = _run_chat(monkeypatch, [])
    chat.main(["--no-serve"])
    assert made[0]["serve"] is False


def test_the_model_comes_from_the_installer_config_when_not_given(monkeypatch):
    """`glq-chat` with no arguments is the whole point — the installer already chose."""
    chat, _, made, _ = _run_chat(monkeypatch, [], cfg={"model": "org/from-config"})
    chat.main([])
    assert made[0]["model"] == "org/from-config"


def test_it_says_which_model_to_pick_rather_than_starting_a_nameless_server(monkeypatch):
    chat, events, _, _ = _run_chat(monkeypatch, [], cfg={})
    rc = chat.main([])
    assert rc != 0
    assert events == [], "started a server without knowing what to serve"


def test_the_vllm_port_is_taken_from_the_base_url(monkeypatch):
    """One source of truth: the config records base_url, and the supervisor needs the port.
    Deriving it means they cannot disagree."""
    chat, _, made, _ = _run_chat(monkeypatch, [])
    chat.main(["--model", "org/ckpt", "--base-url", "http://127.0.0.1:8123/v1"])
    assert made[0]["port"] == 8123


def test_the_kv_pool_size_is_passed_through(monkeypatch):
    chat, _, made, _ = _run_chat(monkeypatch, [])
    chat.main(["--model", "org/ckpt", "--gpu-memory-utilization", "0.3"])
    assert made[0]["gpu_memory_utilization"] == 0.3


def test_the_browser_opens_when_there_is_a_display(monkeypatch):
    chat, _, _, launched = _run_chat(monkeypatch, [], display="DISPLAY")
    chat.main(["--model", "org/ckpt"])
    assert launched[0]["inbrowser"] is True


def test_the_browser_is_left_alone_on_a_headless_box(monkeypatch):
    """Over SSH there is no browser to open; printing the URL is the whole interface."""
    chat, _, _, launched = _run_chat(monkeypatch, [])
    chat.main(["--model", "org/ckpt"])
    assert launched[0]["inbrowser"] is False


def test_no_browser_wins_over_a_display(monkeypatch):
    chat, _, _, launched = _run_chat(monkeypatch, [], display="WAYLAND_DISPLAY")
    chat.main(["--model", "org/ckpt", "--no-browser"])
    assert launched[0]["inbrowser"] is False


def test_a_terminated_chat_still_takes_the_server_down_with_it(monkeypatch):
    """Ctrl-C unwinds through the context manager, but `kill <pid>` and a closed terminal
    do not: the default SIGTERM/SIGHUP disposition ends this process without running any
    cleanup, leaving vLLM holding the card with nothing driving it."""
    chat, _, _, _ = _run_chat(monkeypatch, [])

    installed = {}
    monkeypatch.setattr(chat.signal, "signal",
                        lambda sig, handler: installed.__setitem__(sig, handler))

    chat.main(["--model", "org/ckpt"])

    for sig in (chat.signal.SIGTERM, chat.signal.SIGHUP):
        handler = installed.get(sig)
        assert handler is not None, f"{sig.name} would orphan vLLM"
        with pytest.raises(SystemExit):
            handler(sig, None)


# ==================================================================== saying something

# Measured: `glq-chat` prints two lines and then goes silent for minutes while vLLM
# downloads GiB of weights, builds kernels, loads the model and captures CUDA graphs. The
# user sees a dead terminal and no way to tell "working" from "hung" — the single worst
# thing a first-run experience can do, and the reason Ollama shows a progress bar.
#
# The child had plenty to say the whole time. We were throwing it away: its output went to
# a pipe that nothing read until the process failed. That is also a latent hang — a pipe
# holds ~64 KiB, and a child that fills it blocks forever on write.


def _sup_log(**kw):
    """`_sup`, plus the path its child logs to."""
    sup, spawned = _sup(**kw)
    return sup, spawned, sup.log_path


def test_the_child_writes_to_a_file_not_an_unread_pipe():
    """A pipe nobody reads is a hang: vLLM blocks on write once ~64 KiB has accumulated,
    which is well within what it logs while loading a model."""
    sup, spawned, log = _sup_log(healthy_after=2)
    kwargs = {}

    def spawn(argv, **kw):
        kwargs.update(kw)
        return FakeProc(argv)

    sup._spawn = spawn
    sup._probe = lambda _u: True                      # skip the wait; we want the kwargs
    sup._probe = lambda _u, c=[0]: (c.append(1), len(c) > 2)[1]
    sup.start()

    import subprocess as sp
    assert kwargs.get("stdout") is not sp.PIPE, "child output goes to an unread pipe"
    assert hasattr(kwargs.get("stdout"), "write"), "child output is not going to a file"


def test_it_says_where_the_log_is():
    """When the wait is long, "what is it doing?" needs an answer the user can go and read."""
    out = io.StringIO()
    sup, _, log = _sup_log(healthy_after=2, out=out)
    sup.start()
    assert str(log) in out.getvalue()


def test_it_warns_that_the_first_run_is_slow_before_going_quiet():
    """Expectation-setting is most of the fix: minutes of silence you were warned about is
    patience, the same silence unannounced is a hang."""
    out = io.StringIO()
    sup, _, _ = _sup_log(healthy_after=2, out=out)
    sup.start()
    text = out.getvalue().lower()
    assert "minute" in text, f"nothing prepares the user for a multi-minute wait:\n{text}"


def test_it_reports_progress_while_it_waits():
    """The heart of it: something must appear on screen during the wait."""
    out = io.StringIO()
    sup, _, log = _sup_log(healthy_after=12, out=out, timeout=600.0)

    # vLLM says what it is doing; simulate it writing as we poll.
    lines = iter(["INFO Starting vLLM engine\n",
                  "INFO Loading safetensors checkpoint shards: 40%\n",
                  "INFO Capturing CUDA graphs: 90%\n"])
    real_probe = sup._probe

    def probe(url):
        try:
            log.parent.mkdir(parents=True, exist_ok=True)
            with open(log, "a") as fh:
                fh.write(next(lines))
        except StopIteration:
            pass
        return real_probe(url)

    sup._probe = probe
    sup.start()

    text = out.getvalue()
    progress = [ln for ln in text.splitlines() if "s]" in ln]
    assert len(progress) >= 2, f"no progress while waiting:\n{text}"


def test_the_progress_quotes_what_vllm_is_actually_doing():
    """"Still working" is a guess. vLLM knows, and its own words are better than ours."""
    out = io.StringIO()
    sup, _, log = _sup_log(healthy_after=8, out=out, timeout=600.0)
    real_probe = sup._probe

    def probe(url):
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a") as fh:
            fh.write("INFO Loading safetensors checkpoint shards: 40%\n")
        return real_probe(url)

    sup._probe = probe
    sup.start()
    assert "Loading safetensors" in out.getvalue()


def test_the_ready_line_says_how_long_it_took():
    out = io.StringIO()
    sup, _, _ = _sup_log(healthy_after=6, out=out, timeout=600.0)
    sup.start()
    ready = [ln for ln in out.getvalue().splitlines() if "ready" in ln]
    assert ready and any(ch.isdigit() for ch in ready[0]), (
        f"the ready line does not report elapsed time: {ready}")


def test_a_failure_points_at_the_log_file():
    """The tail we print is 25 lines; the reason is often further up."""
    sup, _, log = _sup_log(healthy_after=10**6, timeout=5.0,
                           output=["ERROR: port 8000 already in use\n"])

    with pytest.raises(RuntimeError) as e:
        sup.start()

    assert str(log) in str(e.value)
    assert "port 8000 already in use" in str(e.value)


def test_we_do_not_reprint_the_url_gradio_already_prints():
    """gradio announces its own local and public URLs. Printing our own copy of the local one
    just puts the same address on screen twice — the fix for it going missing was to stop
    block-buffering gradio's stdout, not to duplicate its output."""
    import glq.chat as chat
    src = inspect.getsource(chat.main)
    assert "opening the chat on" not in src, "still printing our own copy of the chat URL"


def test_verbose_streams_the_server_log(monkeypatch):
    """When the one-line summary is not enough, --verbose puts vLLM's own output on screen
    instead of making the user find the log."""
    chat, _, made, _ = _run_chat(monkeypatch, [])
    chat.main(["--model", "org/ckpt", "--verbose"])
    assert made[0]["verbose"] is True


# ============================================================ the shareable public link

# `share=True` asks gradio for an HTTPS tunnel (`*.gradio.live`) so the chat can be opened
# from a phone, another machine, or sent to someone else — no port forwarding, no firewall
# rules, which is the whole reason it is on by default.
#
# It is also a public, unauthenticated URL to a GPU: anyone holding it can send prompts.
# `--no-share` keeps everything on localhost.

def test_the_public_link_is_on_by_default(monkeypatch):
    chat, _, _, launched = _run_chat(monkeypatch, [])
    chat.main(["--model", "org/ckpt"])
    assert launched[0]["share"] is True


def test_no_share_keeps_it_on_this_machine(monkeypatch):
    chat, _, _, launched = _run_chat(monkeypatch, [])
    chat.main(["--model", "org/ckpt", "--no-share"])
    assert launched[0]["share"] is False


def test_the_user_is_told_the_link_is_public(monkeypatch, capsys):
    """Sharing a GPU with the internet should never be a surprise, even when it is the
    default and even when it is what the user wanted."""
    chat, _, _, _ = _run_chat(monkeypatch, [])
    chat.main(["--model", "org/ckpt"])
    captured = capsys.readouterr()          # one call: it drains the buffer
    text = (captured.out + captured.err).lower()
    assert "public" in text or "anyone" in text


def test_stdout_is_unbuffered_before_gradio_prints_the_link(monkeypatch):
    """gradio prints "Running on public URL: https://….gradio.live" to stdout itself, and we
    cannot know that URL in advance — the tunnel assigns it. Measured on a box: with stdout
    redirected, gradio's URL lines block-buffer and do not appear until the process exits,
    so the one thing the user is waiting for is invisible for the whole session."""
    chat, _, _, _ = _run_chat(monkeypatch, [])

    calls = {}

    class _Stdout:
        def reconfigure(self, **kw):
            calls.update(kw)

        def write(self, s):
            return len(s)

        def flush(self):
            pass

    monkeypatch.setattr(chat.sys, "stdout", _Stdout())
    chat.main(["--model", "org/ckpt"])

    assert calls.get("line_buffering") is True, (
        "gradio's own output stays block-buffered, so the share URL never appears")


def test_progress_skips_warning_noise_for_the_line_that_says_something():
    """Measured on a box: the last line in the log was a wrapped `warnings.warn(...)`
    fragment, so the progress line repeated it verbatim ten times while vLLM was quietly
    loading. A stale fragment repeated on a timer reads as stuck — which is the failure this
    whole feature exists to prevent."""
    out = io.StringIO()
    sup, _, log = _sup_log(
        healthy_after=8, out=out, timeout=600.0,
        output=["INFO 08-16 [gpu_model_runner.py] Starting to load model org/ckpt\n",
                "  warnings.warn('resource_tracker: There appear to be %d '\n"])

    sup.start()

    progress = [ln for ln in out.getvalue().splitlines() if "s]" in ln]
    assert progress, "no progress lines at all"
    assert not any("warnings.warn" in ln for ln in progress), (
        f"reported a warning fragment instead of what vLLM was doing:\n{progress}")
    assert any("Starting to load model" in ln for ln in progress), (
        f"the informative line never reached the user:\n{progress}")


def test_progress_says_when_the_child_has_gone_quiet():
    """Repeating the same line every few seconds hides the difference between "still working"
    and "stopped saying anything ten minutes ago"."""
    out = io.StringIO()
    sup, _, _ = _sup_log(healthy_after=40, out=out, timeout=600.0,
                         output=["INFO Starting to load model\n"])

    sup.start()

    text = out.getvalue()
    assert "no new output" in text, f"a silent child looks identical to a busy one:\n{text}"


# ==================================================== sizing the KV pool for the model

# A fixed fraction cannot serve both a 1.8 GB SmolLM3 and a 15 GB MoE. Measured on a 23 GB
# L4: `gpu_memory_utilization=0.45` gives a 10.4 GB budget, the 26B GLQ checkpoint's weights
# are ~15 GB, so vLLM had nothing left for KV blocks and died with
#
#     ValueError: No available memory for the cache blocks.
#
# The installer ranks checkpoints against *total* VRAM, so it will happily recommend a model
# that a fixed 45% then starves. The pool has to be sized from the checkpoint.

GIB = 1024 ** 3


def test_a_small_model_still_leaves_most_of_the_card_free():
    """The original point of not using vLLM's 0.9: a 1.8 GB model on a 24 GB card should not
    reserve 21 GB of it."""
    util = sup_mod.plan_gpu_memory_utilization(weights_bytes=int(1.8 * GIB),
                                               vram_bytes=int(23 * GIB))
    assert util <= 0.45, f"a tiny model still seizes the card: {util}"


def test_a_big_model_gets_room_for_its_weights_and_a_cache():
    """The 26B-on-an-L4 case that failed: the budget must cover the weights with enough left
    over for KV blocks, or vLLM refuses to start."""
    weights = int(15 * GIB)
    vram = int(23 * GIB)
    util = sup_mod.plan_gpu_memory_utilization(weights_bytes=weights, vram_bytes=vram)

    assert util * vram > weights, "the budget does not even cover the weights"
    assert util * vram - weights >= 2 * GIB, "no usable KV cache left"


def test_it_never_asks_for_more_of_the_card_than_exists():
    util = sup_mod.plan_gpu_memory_utilization(weights_bytes=int(40 * GIB),
                                               vram_bytes=int(23 * GIB))
    assert 0 < util <= 0.95, f"asked for {util} of the GPU"


def test_an_unknown_size_falls_back_to_the_documented_default():
    """`--model` can point anywhere, and the size lookup is a network call that may fail.
    Guessing large would seize the card; the old constant is the safe answer."""
    assert sup_mod.plan_gpu_memory_utilization(
        weights_bytes=None, vram_bytes=int(23 * GIB)) == sup_mod.DEFAULT_GPU_MEMORY_UTILIZATION
    assert sup_mod.plan_gpu_memory_utilization(
        weights_bytes=int(2 * GIB), vram_bytes=None) == sup_mod.DEFAULT_GPU_MEMORY_UTILIZATION


def test_an_explicit_flag_always_wins(monkeypatch):
    """--gpu-memory-utilization is the escape hatch; sizing must not override it."""
    sup, spawned = _sup(healthy_after=2, gpu_memory_utilization=0.31)
    sup.start()
    argv = spawned[0].argv
    assert argv[argv.index("--gpu-memory-utilization") + 1] == "0.31"


def test_the_cache_block_failure_says_which_knob_to_turn():
    """vLLM's own message names the flag but not a value, and the user cannot see the sizing
    we computed. Say both."""
    sup, _, log = _sup_log(
        healthy_after=10**6, timeout=5.0,
        output=["ValueError: No available memory for the cache blocks. "
                "Try increasing `gpu_memory_utilization`\n"])

    with pytest.raises(RuntimeError) as e:
        sup.start()

    assert "--gpu-memory-utilization" in str(e.value)


def test_the_chat_tells_the_supervisor_how_big_the_checkpoint_is(monkeypatch):
    """The sizing is useless if the numbers never reach the supervisor. This is the wiring."""
    chat, _, made, _ = _run_chat(monkeypatch, [])
    monkeypatch.setattr(chat, "_checkpoint_bytes", lambda repo: 15 * GIB)
    monkeypatch.setattr(chat, "_vram_bytes", lambda: 23 * GIB)

    chat.main(["--model", "org/big-moe"])

    assert made[0]["weights_bytes"] == 15 * GIB
    assert made[0]["vram_bytes"] == 23 * GIB


def test_naming_a_fraction_skips_the_size_lookup(monkeypatch):
    """`--gpu-memory-utilization` is the offline/oddball escape hatch; on a GPU it should
    not then make an HTTP call to size something it was just told about.

    The device is pinned because this is only true on a GPU: the flag does nothing on the
    CPU backend, where the KV pool still has to be sized against the weights. Leaving it to
    the host made the test assert whichever answer the machine running it happened to give
    — green on a GPU box, red on a CPU one."""
    import glq.supervisor as sup
    monkeypatch.setattr(sup, "detect_device", lambda: "cuda")
    chat, _, made, _ = _run_chat(monkeypatch, [])

    def boom(_repo):
        raise AssertionError("looked up the checkpoint size despite an explicit fraction")

    monkeypatch.setattr(chat, "_checkpoint_bytes", boom)
    chat.main(["--model", "org/big-moe", "--gpu-memory-utilization", "0.8"])
    assert made[0]["weights_bytes"] is None


def test_the_context_is_capped_so_a_chat_does_not_demand_a_256k_cache():
    """Measured on an L4: vLLM defaults max_model_len to the model's own maximum, and
    gemma-4's is 262144 — 6.15 GiB of KV for a *single* request. Even with the weights
    comfortably resident it refused to start:

        6.15 GiB KV cache is needed, which is larger than the available KV cache memory
        (0.42 GiB). Based on the available memory, the estimated maximum model length is 1984

    A chat UI does not need a quarter-million-token window, and asking for one costs the
    whole card."""
    sup, spawned = _sup(healthy_after=2)
    sup.start()
    argv = spawned[0].argv
    assert "--max-model-len" in argv, f"no context cap; vLLM will take the model's max\n{argv}"
    assert int(argv[argv.index("--max-model-len") + 1]) <= 32768


def test_the_context_cap_can_be_raised():
    sup, spawned = _sup(healthy_after=2, max_model_len=65536)
    sup.start()
    argv = spawned[0].argv
    assert argv[argv.index("--max-model-len") + 1] == "65536"


def test_the_overhead_allowance_matches_what_vllm_actually_took():
    """The first sizing attempt left 0.42 GiB of KV where it had budgeted 4.1 GiB — vLLM's
    non-weight footprint on this model was ~3.7 GiB, not the 2 GiB assumed. Budget for what
    was measured, or the pool is nominally fine and empty in practice."""
    weights = int(13.9 * GIB)
    vram = int(22.5 * GIB)
    util = sup_mod.plan_gpu_memory_utilization(weights_bytes=weights, vram_bytes=vram)
    spare = util * vram - weights
    assert spare >= 5.5 * GIB, (
        f"only {spare / GIB:.1f} GiB for overhead + KV; measured overhead alone is ~3.7 GiB")


# ============================================================ KV-cache compression

# GLQ offers *vLLM's own* fp8 KV cache — two serve flags, maintained upstream — rather than
# GLQ's E8 lattice cache, which announces all six of its stages on vLLM 0.27.1 and then dies
# in EngineCore on `kv_cache_stride_order`. An option that cannot start is worse than no
# option, and one built on upstream flags does not rot when vLLM moves.

def test_the_fp8_kv_cache_is_off_unless_asked_for():
    """It trades attention precision. Nobody should pay that without choosing to."""
    sup, spawned = _sup(healthy_after=2)
    sup.start()
    assert "--kv-cache-dtype" not in spawned[0].argv


def test_asking_for_it_passes_vllm_s_own_flags():
    """Verified against vLLM 0.27.1: `cache_dtype` accepts 'fp8', and
    `kv_cache_dtype_skip_layers` is a list[str] — so these are real flags, not ours."""
    sup, spawned = _sup(healthy_after=2, fp8_kv=True)
    sup.start()
    argv = spawned[0].argv
    assert argv[argv.index("--kv-cache-dtype") + 1] == "fp8"
    assert argv[argv.index("--kv-cache-dtype-skip-layers") + 1] == "sliding_window"


def test_the_sliding_window_layers_are_skipped():
    """gemma-4 uses sliding-window attention; those layers stay unquantized."""
    from glq.kv_compression import FP8_KV_ARGS
    assert "sliding_window" in FP8_KV_ARGS


def test_glq_s_own_e8_cache_is_never_wired_to_anything():
    """It does not serve on vLLM 0.27.1. The definition is kept so the knowledge survives,
    but nothing may turn it on until a real serve-and-generate says it works."""
    import glq.chat as chat
    import glq.supervisor as sup_module
    from glq.installer import __main__ as installer

    for module in (chat, sup_module, installer):
        src = inspect.getsource(module)
        assert "GLQ_KV_QUANT" not in src, f"{module.__name__} can enable the E8 KV cache"
        assert "E8_KV_ENV" not in src, f"{module.__name__} reaches for the E8 env set"


def test_the_chat_can_turn_the_fp8_cache_on(monkeypatch):
    chat, _, made, _ = _run_chat(monkeypatch, [])
    chat.main(["--model", "org/ckpt", "--fp8-kv-cache"])
    assert made[0]["fp8_kv"] is True


def test_the_chat_takes_the_installer_s_choice_as_its_default(monkeypatch):
    """Answering the installer's question once should not have to be repeated on every run."""
    chat, _, made, _ = _run_chat(monkeypatch, [], cfg={"model": "org/ckpt", "fp8_kv": True})
    chat.main([])
    assert made[0]["fp8_kv"] is True


def test_no_fp8_kv_cache_overrides_the_installer_s_choice(monkeypatch):
    chat, _, made, _ = _run_chat(monkeypatch, [], cfg={"model": "org/ckpt", "fp8_kv": True})
    chat.main(["--no-fp8-kv-cache"])
    assert made[0]["fp8_kv"] is False


# ==================================================================== the chat layout

# The controls — checkpoint dropdown, temperature, max tokens — sat above the conversation,
# taking permanent vertical space on every screen. Two fixes: fold them away, and drop the
# dropdown entirely when there is nothing to pick between, which is the normal case because
# `glq-chat` starts exactly one server with exactly one model.

def test_the_model_picker_is_hidden_when_there_is_one_model():
    from glq.chat import show_model_picker
    assert show_model_picker(["org/only-one"]) is False
    assert show_model_picker([]) is False


def test_the_model_picker_appears_when_a_server_offers_a_choice():
    from glq.chat import show_model_picker
    assert show_model_picker(["org/a", "org/b"]) is True


def test_the_controls_are_folded_away_rather_than_stacked_above_the_chat():
    """A chat window should be mostly chat. Gradio renders `additional_inputs` where they
    are created, so creating them in the open layout is what put them on screen."""
    import glq.chat as chat
    src = inspect.getsource(chat.build_ui)
    accordion = src.index("gr.Accordion")
    for control in ("gr.Slider", "gr.Dropdown"):
        assert control in src
        assert src.index(control) > accordion, (
            f"{control} is created before the accordion, so it renders in the open layout")


# The slider's ceiling has to come from the server's context window. `max_tokens` caps the
# *output*, but the window holds prompt + history + output — so offering the whole window as
# output is offering a setting that cannot succeed once anything is typed.

def test_the_output_cap_leaves_room_for_the_conversation():
    from glq.chat import max_tokens_ceiling
    for window in (2048, 8192, 32768):
        assert max_tokens_ceiling(window) < window, (
            f"a {window}-token window offers {max_tokens_ceiling(window)} tokens of output, "
            f"leaving nothing for the prompt")


def test_the_ceiling_tracks_the_window_it_was_given():
    from glq.chat import max_tokens_ceiling
    assert max_tokens_ceiling(32768) > max_tokens_ceiling(8192)


def test_a_tiny_window_still_allows_a_usable_answer():
    from glq.chat import max_tokens_ceiling
    assert max_tokens_ceiling(512) >= 256


# ==================================================================== sampling defaults

# gemma-4's card specifies temperature 1.0, top_p 0.95, top_k 64 across all use cases. The
# chat was sending temperature=0.7 and omitting the other two — overriding the model's own
# recommendation on one axis while deferring to it on the others, which is the worst of both.

def test_the_recommended_sampling_is_the_cards_numbers():
    from glq.chat import RECOMMENDED_SAMPLING
    assert RECOMMENDED_SAMPLING == {"temperature": 1.0, "top_p": 0.95, "top_k": 64}


def test_top_k_travels_in_extra_body_because_it_is_not_an_openai_field():
    """`top_k` is not part of the OpenAI schema; the client drops unknown kwargs unless they
    go through extra_body, so a top_k passed the obvious way silently does nothing."""
    from glq.chat import completion_kwargs
    kwargs = completion_kwargs(model="org/ckpt", messages=[], temperature=1.0,
                               top_p=0.95, top_k=64, max_tokens=512)
    assert kwargs["extra_body"]["top_k"] == 64
    assert "top_k" not in kwargs


def test_the_standard_fields_stay_where_the_api_expects_them():
    from glq.chat import completion_kwargs
    kwargs = completion_kwargs(model="org/ckpt", messages=[], temperature=1.0,
                               top_p=0.95, top_k=64, max_tokens=512)
    assert kwargs["temperature"] == 1.0
    assert kwargs["top_p"] == 0.95
    assert kwargs["max_tokens"] == 512
    assert kwargs["stream"] is True


def test_top_k_disabled_is_not_sent_at_all():
    """vLLM reads the model's own generation_config for anything the request omits, so
    "no top_k" has to mean absent, not 0."""
    from glq.chat import completion_kwargs
    kwargs = completion_kwargs(model="org/ckpt", messages=[], temperature=0.6,
                               top_p=0.95, top_k=0, max_tokens=512)
    assert not kwargs.get("extra_body"), "top_k=0 should send nothing, not top_k=0"


# ============================================================ missing chat dependencies
#
# `gradio` and `openai` live in the `chat` extra, and both are imported lazily so the rest of
# glq works without them. But main() only reached them *inside* `with supervisor:` — after
# vLLM had loaded the weights. On a plain `pip install glq` that means several minutes of
# model load, then a bare ModuleNotFoundError, then the teardown throwing the load away.
#
# CI found it before a user did: the test job installs `.[hub]`, not `.[chat]`, so twenty
# supervisor tests died on `No module named 'openai'` — they were only passing locally
# because a development venv happens to have it.

def test_missing_deps_are_named(monkeypatch):
    import glq.chat as chat
    monkeypatch.setattr(chat.importlib.util, "find_spec",
                        lambda name: None if name == "openai" else object())
    assert chat.missing_chat_deps() == ["openai"]


def test_nothing_missing_is_an_empty_list(monkeypatch):
    import glq.chat as chat
    monkeypatch.setattr(chat.importlib.util, "find_spec", lambda _name: object())
    assert chat.missing_chat_deps() == []


def test_the_check_happens_before_the_gpu_is_touched(monkeypatch, capsys):
    """The whole point: fail in a second, not after a six-minute load."""
    chat, events, _made, _launched = _run_chat(monkeypatch, ["--model", "org/ckpt"])
    monkeypatch.setattr(chat, "missing_chat_deps", lambda: ["gradio", "openai"])

    rc = chat.main(["--model", "org/ckpt"])

    assert rc != 0
    assert events == [], f"vLLM must not be started: {events}"


def test_the_message_says_how_to_fix_it(monkeypatch, capsys):
    chat, _events, _made, _launched = _run_chat(monkeypatch, ["--model", "org/ckpt"])
    monkeypatch.setattr(chat, "missing_chat_deps", lambda: ["gradio"])

    chat.main(["--model", "org/ckpt"])

    # One call: readouterr() drains the buffer, so a second call returns empty strings.
    captured = capsys.readouterr()
    out = captured.out + captured.err
    assert "gradio" in out
    assert "glq[chat]" in out


# ==================================================== flashinfer on Blackwell without nvcc
#
# Measured on an RTX PRO 6000 (sm_120), vLLM 0.27.1, in a container with no CUDA toolkit:
# GLQ's own prebuilt kernel loads (EXT_OK:True) and decodes correctly, but EngineCore dies
# before generating because vLLM's sampler backend JIT-compiles for `120f` and cannot:
#
#     flashinfer/jit/cpp_ext.py: RuntimeError: Could not find nvcc and default
#     cuda_home='/usr/local/cuda' doesn't exist
#
# Setting VLLM_USE_FLASHINFER_SAMPLER=0 in the same container produced "Paris. Paris is the
# most visited city". FlashInfer ships prebuilt kernels for older archs, which is why this
# never appeared on sm_86/sm_89 — and why the fallback must NOT fire there, since disabling
# a working fast sampler would be a silent regression for everyone else.

def test_blackwell_without_a_toolkit_falls_back():
    from glq.supervisor import flashinfer_env
    assert flashinfer_env(compute_cap="12.0", have_nvcc=False) == {
        "VLLM_USE_FLASHINFER_SAMPLER": "0"}


def test_blackwell_with_a_toolkit_is_left_alone():
    """nvcc present: flashinfer can build, so keep the faster sampler."""
    from glq.supervisor import flashinfer_env
    assert flashinfer_env(compute_cap="12.0", have_nvcc=True) == {}


def test_older_cards_are_left_alone_even_without_nvcc():
    """sm_89 ships prebuilt flashinfer kernels; disabling the sampler there would cost
    speed to fix a problem that does not exist."""
    from glq.supervisor import flashinfer_env
    assert flashinfer_env(compute_cap="8.9", have_nvcc=False) == {}


def test_an_unparseable_capability_changes_nothing():
    """Do not silently alter vLLM's sampler on a guess."""
    from glq.supervisor import flashinfer_env
    assert flashinfer_env(compute_cap="banana", have_nvcc=False) == {}


def test_no_driver_changes_nothing(monkeypatch):
    """The "no nvidia-smi" case, which `compute_cap=None` CANNOT express.

    `None` is the autodetect sentinel: `flashinfer_env` (glq/supervisor.py:210) reads it as
    "go and look", so passing it tests detection rather than absence. On a machine without a
    driver `_compute_cap()` also returns None and the old assertion passed by coincidence; on
    the GPU box detection answers "12.0" and the same call correctly returns the override —
    which is how this test failed there while being green everywhere it had ever run.

    Patch the detector instead, which is what "no driver" actually means.
    """
    import glq.supervisor as S
    monkeypatch.setattr(S, "_compute_cap", lambda: None)
    monkeypatch.setattr(S, "_nvcc_present", lambda: False)
    monkeypatch.setattr(S, "_ninja_present", lambda: False)
    assert S.flashinfer_env() == {}


def test_newer_than_blackwell_also_falls_back():
    """The bound is >=12.0, not ==12.0: the next arch will have the same gap."""
    from glq.supervisor import flashinfer_env
    assert flashinfer_env(compute_cap="13.0", have_nvcc=False) == {
        "VLLM_USE_FLASHINFER_SAMPLER": "0"}


def test_the_child_env_carries_the_fallback(monkeypatch):
    """The mechanism, not just the helper: what the supervisor hands to `vllm serve`."""
    import glq.supervisor as S
    monkeypatch.setattr(S, "flashinfer_env", lambda: {"VLLM_USE_FLASHINFER_SAMPLER": "0"})
    env = S.child_env()
    assert env["VLLM_USE_FLASHINFER_SAMPLER"] == "0"
    assert env["PYTHONUNBUFFERED"] == "1"


# ============================================================ gradio needs a writable CWD
#
# Measured in the distro matrix on ubuntu:26.04, with the repo mounted read-only at /glq:
#
#     Could not create share link. [Errno 13] Permission denied: '.gradio'.
#     This can happen when the current working directory is read-only.
#
# gradio writes a `.gradio` directory into the *current* directory, so where the user
# happened to be standing decides whether the share tunnel works. `~/.glq` already holds
# config.json and vllm.log, so it is the obvious place to stand.

def test_the_glq_home_is_used_when_writable(tmp_path, monkeypatch):
    import glq.chat as chat
    monkeypatch.setenv("GLQ_HOME", str(tmp_path / "home"))
    assert chat.writable_workdir() == tmp_path / "home"
    assert (tmp_path / "home").is_dir(), "must be created, not merely named"


def test_an_unwritable_home_falls_back_to_tmp(tmp_path, monkeypatch):
    """A read-only or un-creatable GLQ_HOME must not stop the chat starting: losing the
    share link is bad, refusing to run at all is worse."""
    import glq.chat as chat
    blocked = tmp_path / "blocked"
    blocked.write_text("i am a file, not a directory")
    monkeypatch.setenv("GLQ_HOME", str(blocked / "under-a-file"))
    assert chat.writable_workdir() == Path(tempfile.gettempdir())


def test_the_chat_stands_in_that_directory_before_launching(monkeypatch, tmp_path):
    """The mechanism: gradio only sees the CWD at launch time."""
    chat, events, _made, _launched = _run_chat(monkeypatch, ["--model", "org/ckpt"])
    monkeypatch.setenv("GLQ_HOME", str(tmp_path / "h"))
    seen = []
    monkeypatch.setattr(chat.os, "chdir", lambda p: seen.append(str(p)))

    chat.main(["--model", "org/ckpt"])

    assert seen, "never moved out of whatever directory the user was standing in"
    assert seen[-1] == str(tmp_path / "h")


# ================================================================== how long to wait for vLLM
#
# The supervisor gave up after a hardcoded 900 s. That is generous for a 1.8 GiB checkpoint on
# an idle box and too short in two real cases: a large MoE loading from cold storage, and the
# distro matrix, where several containers start vLLM at once — measured, 12 legs of a 44-leg
# run failed with "never got a server" purely from contention, at 5-way concurrency on 16
# cores. Neither is a bug to fix by waiting silently; both need the waiting to be the caller's
# choice.

def test_the_default_is_unchanged(monkeypatch):
    chat, _events, made, _launched = _run_chat(monkeypatch, ["--model", "org/ckpt"])
    chat.main(["--model", "org/ckpt"])
    assert made[0]["timeout"] == chat.DEFAULT_READY_TIMEOUT


def test_the_flag_reaches_the_supervisor(monkeypatch):
    chat, _events, made, _launched = _run_chat(monkeypatch, ["--model", "org/ckpt"])
    chat.main(["--model", "org/ckpt", "--ready-timeout", "1200"])
    assert made[0]["timeout"] == 1200.0


def test_a_nonsense_timeout_is_refused(monkeypatch):
    """Zero or negative would mean 'give up before asking', which reads as an instant,
    inexplicable startup failure."""
    chat, _events, _made, _launched = _run_chat(monkeypatch, ["--model", "org/ckpt"])
    with pytest.raises(SystemExit):
        chat.main(["--model", "org/ckpt", "--ready-timeout", "0"])


# ============================================ the child must be able to find its own tools
#
# Running a venv binary by absolute path — ~/.glq/venv/bin/vllm serve … — does NOT put the
# venv's bin/ on PATH; only `source activate` does. So anything that shells out to a sibling
# tool cannot find it.
#
# Measured on an RTX PRO 6000: FlashInfer ships no prebuilt sampler for sm_120, JIT-compiles
# at first sample, shells out to ninja, and dies with
#
#     FileNotFoundError: [Errno 2] No such file or directory: 'ninja'
#
# taking EngineCore with it — while ~/.glq/venv/bin/ninja existed all along, installed by
# install.sh for exactly this purpose. nvcc was present too, so the 0.8.7 fallback did not
# fire and could not have helped.

def test_the_venv_bin_directory_is_on_the_child_path():
    import glq.supervisor as S
    env = S.child_env()
    first = env["PATH"].split(os.pathsep)[0]
    assert first == os.path.dirname(sys.executable), (
        "vLLM shells out to ninja by name; without the venv's bin/ first on PATH the JIT "
        "build fails even though ninja is installed")


def test_the_existing_path_is_kept(monkeypatch):
    """Prepend, never replace: the child still needs the system's own tools."""
    import glq.supervisor as S
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    env = S.child_env()
    assert env["PATH"].endswith("/usr/bin:/bin")
    assert os.path.dirname(sys.executable) in env["PATH"]


def test_the_directory_is_not_duplicated(monkeypatch):
    import glq.supervisor as S
    bindir = os.path.dirname(sys.executable)
    monkeypatch.setenv("PATH", f"{bindir}:/usr/bin")
    assert S.child_env()["PATH"].count(bindir) == 1


def test_a_missing_ninja_also_triggers_the_sampler_fallback():
    """nvcc alone is not sufficient — the JIT needs ninja too, and this is exactly the case
    the sm_120 box hit: nvcc present, ninja unreachable, engine dead."""
    from glq.supervisor import flashinfer_env
    assert flashinfer_env(compute_cap="12.0", have_nvcc=True, have_ninja=False) == {
        "VLLM_USE_FLASHINFER_SAMPLER": "0"}


def test_a_complete_toolchain_leaves_flashinfer_alone():
    from glq.supervisor import flashinfer_env
    assert flashinfer_env(compute_cap="12.0", have_nvcc=True, have_ninja=True) == {}


# ==================================================== progress-aware wait + group teardown

def test_a_growing_download_keeps_the_wait_alive_past_the_timeout():
    """A 14 GB checkpoint on a slow link writes NOTHING to the log — the only sign of life
    is the HF cache growing. Measured (gemma-4-26B, unauthenticated, RTX PRO 6000): the
    engine sat healthy in snapshot_download for 15 minutes and the old fixed deadline shot
    it. The timeout must be a no-progress window, not a stopwatch."""
    dl = {"bytes": 0}
    sup, spawned = _sup(healthy_after=400, timeout=60.0,
                        download_bytes=lambda: dl["bytes"])
    inner = sup._sleep

    def sleep_and_download(s):
        inner(s)
        dl["bytes"] += 50_000_000            # the download is moving

    sup._sleep = sleep_and_download
    sup.start()                              # 400 polls x 2s >> 60s: only progress saves it
    assert spawned and not spawned[0].terminated


def test_fresh_log_output_also_resets_the_window():
    """Loading, compiling and graph capture all log but can individually exceed a short
    window — a child that keeps talking is not stuck."""
    sup, _ = _sup(healthy_after=400, timeout=60.0, download_bytes=lambda: 0)
    inner = sup._sleep

    def sleep_and_chat(s):
        inner(s)
        with open(sup.log_path, "a") as fh:
            fh.write("INFO still loading\n")

    sup._sleep = sleep_and_chat
    sup.start()


def test_true_silence_still_times_out_at_the_window():
    sup, _ = _sup(healthy_after=10**6, timeout=60.0, download_bytes=lambda: 0)
    with pytest.raises(RuntimeError, match="progress"):
        sup.start()


def test_the_timeout_error_names_the_unauthenticated_download():
    """The failure that motivated all of this: rate-limited anonymous download, silent log,
    timeout. The error must say the fix, not just the symptom."""
    sup, _ = _sup(healthy_after=10**6, timeout=60.0, download_bytes=lambda: 0,
                  output=["Warning: You are sending unauthenticated requests to the "
                          "HF Hub. Please set a HF_TOKEN.\n"])
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        sup.start()


def test_the_progress_line_reports_download_bytes_when_the_log_is_silent():
    out = io.StringIO()
    dl = {"bytes": 0}
    sup, _ = _sup(healthy_after=200, timeout=10_000.0, out=out,
                  report_every=30.0, download_bytes=lambda: dl["bytes"])
    inner = sup._sleep

    def sleep_and_download(s):
        inner(s)
        dl["bytes"] += 100_000_000

    sup._sleep = sleep_and_download
    sup.start()
    assert "downloading weights" in out.getvalue()


def test_the_child_is_started_in_its_own_session():
    """The group is what holds the VRAM, so the group must be killable as a unit — that
    starts with giving the child its own session at spawn."""
    sup, spawned = _sup(healthy_after=2)
    sup.start()
    assert spawned[0].spawn_kwargs.get("start_new_session") is True


def test_stop_ends_the_whole_process_group_not_just_the_child():
    """SIGTERM to the API server orphaned an EngineCore holding 17 GiB while stop()
    claimed the GPU was free. Signal the group."""
    seen = []
    sup, spawned = _sup(healthy_after=2,
                        killpg=lambda pgid, sig: seen.append((pgid, sig)),
                        getpgid=lambda pid: pid)
    sup.start()
    sup.stop()
    assert seen and seen[0][0] == spawned[0].pid


def test_group_kill_escalates_when_terminate_is_ignored():
    seen = []
    sup, spawned = _sup(healthy_after=2,
                        killpg=lambda pgid, sig: seen.append((pgid, sig)),
                        getpgid=lambda pid: pid)
    sup.start()
    spawned[0].ignores_terminate = True
    sup.stop()
    import signal as _signal
    assert [s for _, s in seen] == [_signal.SIGTERM, _signal.SIGKILL]


def test_a_child_that_does_not_lead_its_group_gets_plain_terminate():
    """Never killpg a group we do not own — an attached or oddly-spawned child falls back
    to the old single-process terminate."""
    sup, spawned = _sup(healthy_after=2,
                        killpg=lambda pgid, sig: (_ for _ in ()).throw(AssertionError),
                        getpgid=lambda pid: pid + 1)
    sup.start()
    sup.stop()
    assert spawned[0].terminated


# ------------------------------------------------------- chat-scale concurrency cap

def test_the_server_is_capped_to_chat_scale_concurrency():
    """vLLM defaults max_num_seqs to 1024 — sized for a batch server, absurd for a
    single-user chat — and on hybrid-GDN models every decode sequence needs its own Mamba
    cache block, so the default turns a modest KV pool into a refusal to start. Measured
    (Qwen3.8-27B, 96 GB card, 0.45 utilization): 'max_num_seqs (1024) exceeds available
    Mamba cache blocks (399)'."""
    sup, spawned = _sup(healthy_after=2)
    sup.start()
    argv = spawned[0].argv
    assert "--max-num-seqs" in argv
    assert argv[argv.index("--max-num-seqs") + 1] == "16"


def test_max_num_seqs_is_overridable():
    sup, spawned = _sup(healthy_after=2, max_num_seqs=4)
    sup.start()
    argv = spawned[0].argv
    assert argv[argv.index("--max-num-seqs") + 1] == "4"


def test_the_chat_wires_max_num_seqs_through(monkeypatch):
    chat, _, made, _ = _run_chat(monkeypatch, [])
    chat.main(["--model", "org/ckpt", "--max-num-seqs", "8"])
    assert made and made[0].get("max_num_seqs") == 8


# ------------------------------------------------- download progress: total + handoff

def _sup_with_download(dl, **kw):
    out = io.StringIO()
    sup, spawned = _sup(healthy_after=200, timeout=10_000.0, out=out,
                        report_every=30.0, download_bytes=lambda: dl["bytes"], **kw)
    inner = sup._sleep

    def sleep_and_download(s):
        inner(s)
        dl["bytes"] = min(dl["bytes"] + dl.get("step", 0), dl.get("cap", 1 << 60))

    sup._sleep = sleep_and_download
    return sup, out


def test_the_download_line_shows_the_total_when_the_checkpoint_size_is_known():
    """The size is already looked up for pool sizing — "17.8 GiB so far" with no
    denominator reads as a hang to someone expecting 14 and watching 17.8."""
    dl = {"bytes": 0, "step": 200_000_000}
    sup, out = _sup_with_download(dl, weights_bytes=4 * 2**30)
    sup.start()
    assert "/ 4.0 GiB" in out.getvalue()


def test_the_announcement_names_the_download_size_up_front():
    dl = {"bytes": 0, "step": 200_000_000}
    sup, out = _sup_with_download(dl, weights_bytes=4 * 2**30)
    sup.start()
    assert "~4.0 GiB" in out.getvalue()


def test_a_finished_download_says_so_instead_of_sticking(monkeypatch):
    """Measured: the line froze at "17.8 GiB so far" for the whole load phase — the
    download was done, and the label never moved again."""
    dl = {"bytes": 0, "step": 2 * 2**30, "cap": 4 * 2**30}
    sup, out = _sup_with_download(dl, weights_bytes=4 * 2**30)
    sup.start()
    assert "weights downloaded (4.0 GiB)" in out.getvalue()


def test_fresh_log_output_takes_the_line_back_from_the_download():
    """Once the engine logs again (loading, compiling, graph capture), its own words are
    the truth — the stale download figure must not shadow them."""
    dl = {"bytes": 0, "step": 100_000_000, "cap": 300_000_000}
    sup, out = _sup_with_download(dl)
    inner = sup._sleep
    tick = {"n": 0}

    def sleep_download_then_chat(s):
        inner(s)
        tick["n"] += 1
        if tick["n"] > 10:                        # download over; the engine talks again
            with open(sup.log_path, "a") as fh:
                fh.write("INFO loading weights from disk\n")

    sup._sleep = sleep_download_then_chat
    sup.start()
    assert "loading weights from disk" in out.getvalue()


# ------------------------------------------------- headroom-tiered context window

GIB = 2**30


def test_an_l4_serving_the_26b_stays_at_the_floor():
    """No regression on the cards the 8192 default was designed for: 23 GiB card,
    14.4 GiB weights → headroom 0.92·23 − 14.4 − 4 ≈ 2.8 GiB;
    16384×8×26.2 KiB ≈ 3.3 GiB does not fit."""
    got = sup_mod.plan_max_model_len(weights_bytes=int(14.4 * GIB),
                                     vram_bytes=23 * GIB, model_max_len=262144)
    assert got == 8192


def test_a_96gib_card_reaches_the_models_declared_maximum():
    """96 GiB, same 26B: headroom 0.92·96 − 14.4 − 4 ≈ 69.9 GiB, and
    262144×8×26.2 KiB ≈ 52.4 GiB fits. The old ceiling was the tier list stopping at
    65536, not anything the card could not afford."""
    got = sup_mod.plan_max_model_len(weights_bytes=int(14.4 * GIB),
                                     vram_bytes=96 * GIB, model_max_len=262144)
    assert got == 262144


def test_the_declared_maximum_clamps_the_tier():
    got = sup_mod.plan_max_model_len(weights_bytes=int(14.4 * GIB),
                                     vram_bytes=96 * GIB, model_max_len=32768)
    assert got == 32768


def test_a_small_declared_maximum_wins_over_the_floor():
    """SmolLM2 declares 8192; a huge card must not talk vLLM into refusing to start."""
    got = sup_mod.plan_max_model_len(weights_bytes=1 * GIB, vram_bytes=96 * GIB,
                                     model_max_len=8192)
    assert got == 8192


@pytest.mark.parametrize("kw", [
    dict(weights_bytes=None, vram_bytes=96 * GIB, model_max_len=262144),
    dict(weights_bytes=14 * GIB, vram_bytes=None, model_max_len=262144),
    dict(weights_bytes=14 * GIB, vram_bytes=96 * GIB, model_max_len=None),
])
def test_any_unknown_input_means_the_conservative_floor(kw):
    """Never tier up blind: an oversized guess makes vLLM refuse to start, which is
    strictly worse than a small window."""
    assert sup_mod.plan_max_model_len(**kw) == 8192


def test_the_floor_is_a_parameter_for_glq_code():
    got = sup_mod.plan_max_model_len(weights_bytes=None, vram_bytes=None,
                                     model_max_len=None, floor=16384)
    assert got == 16384


def test_the_supervisor_plans_the_window_when_not_pinned():
    sup, _ = _sup(healthy_after=2, max_model_len=None, model_max_len=262144,
                  weights_bytes=int(14.4 * GIB), vram_bytes=96 * GIB)
    assert sup.max_model_len == 262144
    sup.start()


# -------------------------------------------- the pool and the window are one decision

# The window planner used to measure its headroom against the pool `plan_gpu_memory_utilization`
# was *already* going to reserve — and that pool holds only `_MIN_KV_BYTES` beyond the weights.
# So for any large model the headroom was 2 GiB regardless of card size, and extending
# `_WINDOW_TIERS` alone changed nothing: measured on a 96 GB Blackwell serving Flash-Next at
# 49.53 GiB resident, util 0.585, pool 2.00 GiB, window 8192. A long window is only real if the
# pool grows to hold it, so the two are now decided together.

#: Flash-Next after PLE offload, on the RTX PRO 6000 the offload work was measured on.
_FLASHNEXT = dict(weights_bytes=int(49.53 * GIB), vram_bytes=95 * GIB, model_max_len=262144)


def _planned(concurrency, **kw):
    """(window, util) from the pair of planners, as the supervisor pairs them."""
    window = sup_mod.plan_max_model_len(concurrency=concurrency, **kw)
    util = sup_mod.plan_gpu_memory_utilization(
        weights_bytes=kw["weights_bytes"], vram_bytes=kw["vram_bytes"],
        kv_bytes=sup_mod.window_kv_bytes(window, concurrency))
    return window, util


@pytest.mark.parametrize("name,concurrency,kw,window", [
    # The case the user hit: a 96 GB card serving an 8192 window.
    ("96 GB chat", 8, _FLASHNEXT, 131072),
    ("96 GB code", 1, _FLASHNEXT, 262144),
    # 24 GB with the experts in host memory — the smallest box that serves this at all.
    ("24 GB code", 1, dict(weights_bytes=int(12.15 * GIB), vram_bytes=23 * GIB,
                           model_max_len=262144), 131072),
    ("23 GiB chat", 8, dict(weights_bytes=int(14.4 * GIB), vram_bytes=23 * GIB,
                            model_max_len=262144), 8192),
])
def test_the_pool_is_sized_to_hold_the_window_it_promised(name, concurrency, kw, window):
    """The invariant that makes a long window real rather than announced: the KV the
    promised window needs must fit the pool actually being reserved. Breaking either
    planner alone breaks this."""
    got, util = _planned(concurrency, **kw)
    assert got == window, f"{name}: window {got}, expected {window}"

    pool = util * kw["vram_bytes"] - kw["weights_bytes"] - sup_mod._RUNTIME_OVERHEAD_BYTES
    needed = sup_mod.window_kv_bytes(got, concurrency)
    assert needed <= pool + 1, (
        f"{name}: promised a {got}-token window at {concurrency} concurrent request(s) "
        f"needing {needed / GIB:.2f} GiB of KV, but reserved only {pool / GIB:.2f} GiB")


def test_the_small_card_plan_keeps_its_window_and_starts():
    """`_WINDOW_CONCURRENCY`'s comment exists to keep a 23 GiB L4 serving the 26B.

    This asserted `util == 0.887` exactly, which was the wrong invariant: that number encoded
    a 4 GiB flat overhead allowance, and the allowance was measurably 1.44 GiB short on a
    larger model. util is now 0.906 for this case — it reserves 0.43 GiB MORE, which is the
    point. What must not change is the window, and that the pool still covers the need when
    judged against gemma-4's REAL ~3.7 GiB overhead rather than the planner's own assumption."""
    window, util = _planned(8, weights_bytes=int(14.4 * GIB), vram_bytes=23 * GIB,
                            model_max_len=262144)
    assert window == 8192
    real_kv = util * 23 * GIB - int(14.4 * GIB) - 3.7 * GIB
    assert real_kv >= sup_mod.window_kv_bytes(8192, 8) / 1.15, (
        f"only {real_kv / GIB:.2f} GiB of real KV on the card this guard protects")


def test_one_stream_affords_a_window_eight_cannot():
    """Why glq-code gets its own concurrency: the same box and checkpoint reach the model's
    full 262144 for a single request and only 131072 at chat concurrency. pi is one stream."""
    assert _planned(1, **_FLASHNEXT)[0] == 262144
    assert _planned(8, **_FLASHNEXT)[0] == 131072


def test_the_per_token_anchor_covers_the_worst_measured_family():
    """vLLM's own refusal on Flash-Next: "To serve at least one request with the model's max
    seq len (262144), 6.55 GiB KV cache is needed". The anchor was gemma-4's 6.15 GiB and its
    comment claimed that was the worst case among the served families, which this falsifies —
    planning on 6.15 promises 262144 and then lands ~0.4 GiB short."""
    assert sup_mod.window_kv_bytes(262144, 1) >= int(6.55 * GIB)


def test_an_explicit_window_also_gets_a_pool_that_holds_it():
    """`--max-model-len 262144` used to be paired with a 2 GiB pool, because only the
    *planned* window fed the pool plan. Pinning the window is not a reason to under-reserve
    for it."""
    sup, _ = _sup(healthy_after=2, max_model_len=262144, max_num_seqs=1,
                  window_concurrency=1, weights_bytes=int(49.53 * GIB),
                  vram_bytes=95 * GIB)
    pool = (sup.gpu_memory_utilization * 95 * GIB - int(49.53 * GIB)
            - sup_mod._RUNTIME_OVERHEAD_BYTES)
    assert pool >= 6.55 * GIB, f"only {pool / GIB:.2f} GiB of KV for a 262144 window"


def test_a_pinned_small_window_does_not_shrink_the_pool_below_the_floor():
    """The other direction: a 4096 window needs 0.1 GiB of KV, and reserving that would
    starve activations. `_MIN_KV_BYTES` is the floor it falls back to."""
    sup, _ = _sup(healthy_after=2, max_model_len=4096, weights_bytes=int(14.4 * GIB),
                  vram_bytes=23 * GIB)
    pool = (sup.gpu_memory_utilization * 23 * GIB - int(14.4 * GIB)
            - sup_mod.runtime_overhead_bytes(int(14.4 * GIB)))
    assert round(pool / GIB, 2) == 2.00


def test_an_explicit_window_is_used_verbatim_with_no_planning():
    sup, spawned = _sup(healthy_after=2, max_model_len=4096)
    sup.start()
    argv = spawned[0].argv
    assert argv[argv.index("--max-model-len") + 1] == "4096"


def test_the_announcement_says_when_the_window_was_sized_from_headroom():
    out = io.StringIO()
    sup, _ = _sup(healthy_after=2, out=out, max_model_len=None, model_max_len=262144,
                  weights_bytes=int(14.4 * GIB), vram_bytes=96 * GIB)
    sup.start()
    assert "sized from KV headroom" in out.getvalue()
    out2 = io.StringIO()
    sup2, _ = _sup(healthy_after=2, out=out2, max_model_len=8192)
    sup2.start()
    assert "sized from KV headroom" not in out2.getvalue()



# ------------------------------------------------- chat wiring for the sized window

def test_the_chat_defaults_to_a_planned_window(monkeypatch):
    chat, _, made, _ = _run_chat(monkeypatch, [])
    monkeypatch.setattr(chat, "_model_max_len", lambda repo: 262144)
    chat.main(["--model", "org/ckpt"])
    assert made[0]["max_model_len"] is None
    assert made[0]["model_max_len"] == 262144


def test_a_pinned_window_skips_the_config_lookup(monkeypatch):
    """Same principle as the pool plan: an explicit flag costs no network round trip."""
    chat, _, made, _ = _run_chat(monkeypatch, [])
    monkeypatch.setattr(chat, "_model_max_len",
                        lambda repo: (_ for _ in ()).throw(AssertionError("looked up")))
    chat.main(["--model", "org/ckpt", "--max-model-len", "4096"])
    assert made[0]["max_model_len"] == 4096
    assert made[0].get("model_max_len") is None


def test_the_slider_ceiling_follows_the_planned_window(monkeypatch):
    """max_tokens_ceiling is half the window; with auto sizing the chosen value lives on
    the supervisor, not in args."""
    chat, _, made, _ = _run_chat(monkeypatch, [])
    monkeypatch.setattr(chat, "_model_max_len", lambda repo: 262144)
    seen = {}

    def build(base_url, models, *, max_model_len, **_kw):
        seen["mml"] = max_model_len
        demo = types.SimpleNamespace()
        demo.launch = lambda **kw: None
        return demo

    monkeypatch.setattr(chat, "build_ui", build)
    chat.main(["--model", "org/ckpt"])
    assert seen["mml"] == 8192, "must read the supervisor's chosen window"


# ---- per-command default model resolution ----------------------------------------------

def test_default_model_prefers_the_per_command_key():
    from glq.chat import default_model
    cfg = {"model": "generic", "chat_model": "gemma", "code_model": "qwen"}
    assert default_model(cfg, "chat") == "gemma"
    assert default_model(cfg, "code") == "qwen"


def test_default_model_falls_back_to_the_generic_pick():
    from glq.chat import default_model
    assert default_model({"model": "generic"}, "chat") == "generic"
    assert default_model({}, "code") is None


# ------------------------------------------------------------------ CPU serving mode
# The device follows the INSTALLED vLLM wheel first, the live GPU second: a `+cpu` wheel
# cannot use a GPU however the flags read (the Xeon e2e case — GPU visible, CPU wheel
# installed), and a CUDA wheel without a visible GPU can only sensibly get CPU flags.

def test_detect_device_cpu_wheel_wins_over_a_live_gpu():
    assert sup_mod.detect_device(vllm_version=lambda: "0.28.0+cpu",
                                 vram=lambda: 96 * GIB) == "cpu"


def test_detect_device_no_gpu_means_cpu():
    assert sup_mod.detect_device(vllm_version=lambda: "0.11.0",
                                 vram=lambda: None) == "cpu"


def test_detect_device_cuda_wheel_plus_gpu_means_cuda():
    assert sup_mod.detect_device(vllm_version=lambda: "0.11.0",
                                 vram=lambda: 24 * GIB) == "cuda"


def test_detect_device_unreadable_wheel_falls_to_the_gpu_probe():
    def boom():
        raise RuntimeError("vllm not installed")
    assert sup_mod.detect_device(vllm_version=boom, vram=lambda: 24 * GIB) == "cuda"
    assert sup_mod.detect_device(vllm_version=boom, vram=lambda: None) == "cpu"


def test_cpu_argv_swaps_the_gpu_flags_for_eager():
    """--gpu-memory-utilization means nothing to the CPU backend, and fullgraph compile
    cannot trace the CPU decode path — --enforce-eager is required, not a preference."""
    sup, _ = _sup(device="cpu")
    argv = sup.argv()
    assert "--gpu-memory-utilization" not in argv
    assert "--enforce-eager" in argv
    assert "--max-model-len" in argv          # the floor still applies


def test_cuda_argv_is_unchanged():
    sup, _ = _sup(device="cuda")
    argv = sup.argv()
    assert "--gpu-memory-utilization" in argv
    assert "--enforce-eager" not in argv


def test_max_num_seqs_auto_resolves_by_device():
    """At single-digit tok/s total, 16 concurrent decodes is thrash — 4 covers a
    regeneration plus a parallel tab. Explicit values always win."""
    cpu, _ = _sup(device="cpu")
    cuda, _ = _sup(device="cuda")
    explicit, _ = _sup(device="cpu", max_num_seqs=8)
    assert cpu.max_num_seqs == sup_mod.DEFAULT_CPU_MAX_NUM_SEQS == 4
    assert cuda.max_num_seqs == sup_mod.DEFAULT_MAX_NUM_SEQS == 16
    assert explicit.max_num_seqs == 8


def test_plan_cpu_kvcache_tiers():
    """With no checkpoint size the pool is a fraction of RAM, now capped: a quarter of a
    32 GiB box is 7 GiB, which is fine for a 2 GiB model and hangs the machine for a 14 GiB
    one, and without the size we cannot tell them apart. 8 GiB remains reachable when the
    weights ARE known to leave room (see the tests below)."""
    assert sup_mod.plan_cpu_kvcache_gib(None) == 8      # no RAM figure either: old default
    assert sup_mod.plan_cpu_kvcache_gib(16 * GIB) == 4
    assert sup_mod.plan_cpu_kvcache_gib(32 * GIB) == sup_mod._CPU_KV_UNKNOWN_MAX_GIB == 4
    assert sup_mod.plan_cpu_kvcache_gib(64 * GIB) == 4
    assert sup_mod.plan_cpu_kvcache_gib(6 * GIB) == 2


# ---- the KV pool has to know what the weights already cost ------------------------------
#
# On CPU everything shares one pool of RAM: the weights, vLLM's runtime, the KV cache, and
# the page cache the loader streams the checkpoint through. Sizing the pool from RAM alone
# ignores the largest term. Reported live on a 30.8 GiB box serving the 13.9 GiB 26B-A4B:
# the planner asked for 7 GiB, and with no swap configured kswapd0 pinned a core at 100%
# with 85% iowait and buff/cache squeezed to 100 MiB — the machine stopped answering ssh
# rather than OOM-killing anything, because with no swap the only reclaimable pages were
# the mmap'd weights being read back in.

def test_a_large_checkpoint_shrinks_the_pool():
    """The case that thrashed: 13.9 GiB of weights on a 30.8 GiB box must not also be
    handed the 7 GiB the RAM-only rule gave it."""
    ram, weights = int(30.8 * GIB), int(13.9 * GIB)
    planned = sup_mod.plan_cpu_kvcache_gib(ram, weights_bytes=weights)
    assert planned < 7, ("a 13.9 GiB model must shrink the pool it shares RAM with; 7 GiB "
                         "is what the RAM-only rule handed it, and the machine thrashed")
    assert planned >= sup_mod._CPU_KV_MIN_GIB


def test_the_planned_total_leaves_room_for_page_cache():
    """The invariant behind the number: weights + pool + runtime must leave a real slice of
    RAM for the page cache, because with no swap that is the ONLY thing the kernel can
    reclaim. Measured stable at 4 GiB of pool (about 65% of RAM resident); reported
    thrashing at 7."""
    ram, weights = int(30.8 * GIB), int(13.9 * GIB)
    planned = sup_mod.plan_cpu_kvcache_gib(ram, weights_bytes=weights)
    anon = weights + planned * GIB + sup_mod._CPU_RUNTIME_OVERHEAD_BYTES
    assert anon <= sup_mod._CPU_ANON_FRACTION * ram + GIB


# ---- the budget is what is FREE, not what is installed ----------------------------------
#
# Sizing against MemTotal assumes the machine is idle. It is not: a desktop with a browser
# open can be 10 GiB down before glq-chat starts, and on CPU that 10 GiB comes out of the
# same pool as the weights. MemAvailable is the kernel's own reclaim-aware estimate of what
# a new process can have without swapping — the right input, and better than
# `free - buff/cache`, which throws away page cache that IS reclaimable.

def test_a_busy_machine_gets_a_smaller_pool_than_an_idle_one():
    """Same box, same checkpoint, 10 GiB already in use elsewhere."""
    total, weights = 32 * GIB, int(13.9 * GIB)
    idle = sup_mod.plan_cpu_kvcache_gib(total, weights_bytes=weights,
                                        available_bytes=31 * GIB)
    busy = sup_mod.plan_cpu_kvcache_gib(total, weights_bytes=weights,
                                        available_bytes=21 * GIB)
    assert busy < idle, f"a busy machine must not be planned as if it were idle: {busy} vs {idle}"


def test_a_machine_with_no_room_left_clamps_to_the_floor():
    """13.9 GiB of weights plus ~7 GiB of runtime does not fit in 20 GiB whatever the pool
    is. Return the floor; the supervisor warns, and vLLM's own failure is clearer than a
    pool sized from memory that was never there."""
    assert sup_mod.plan_cpu_kvcache_gib(32 * GIB, weights_bytes=int(13.9 * GIB),
                                        available_bytes=20 * GIB) == sup_mod._CPU_KV_MIN_GIB


def test_an_idle_machine_lands_in_the_measured_band():
    """The measured-good configuration was a 5 GiB pool (83% anonymous, 4.42 GiB left).

    A band, not a number: the answer depends on how much is free at the moment of asking,
    and an idle box is not a fixed quantity — measured live on that machine it planned 4,
    because 29.8 GiB free less 4 GiB headroom is tighter than 85% of 30.8 GiB installed.
    Both 4 and 5 leave the machine healthy; asserting one integer would be fitting to a
    single observation, which is what produced the wrong constants in the first place."""
    for available in (int(29.5 * GIB), int(30.0 * GIB), int(30.5 * GIB)):
        pool = sup_mod.plan_cpu_kvcache_gib(int(30.81 * GIB), weights_bytes=int(13.9 * GIB),
                                            available_bytes=available)
        assert pool in (4, 5), f"{available / GIB:.1f} GiB free planned {pool} GiB"


def test_unknown_availability_falls_back_to_the_total():
    """/proc/meminfo without MemAvailable (very old kernels), or a caller that does not
    pass it: keep the total-based answer rather than refusing to plan."""
    assert (sup_mod.plan_cpu_kvcache_gib(int(30.81 * GIB), weights_bytes=int(13.9 * GIB))
            == sup_mod.plan_cpu_kvcache_gib(int(30.81 * GIB), weights_bytes=int(13.9 * GIB),
                                            available_bytes=None) == 5)


def test_available_ram_is_read_from_meminfo():
    from glq.installer.hardware import available_ram_bytes
    meminfo = ("MemTotal:       32311412 kB\n"
               "MemFree:          206200 kB\n"
               "MemAvailable:   20480000 kB\n")
    assert available_ram_bytes(read=lambda: meminfo) == 20480000 * 1024
    assert available_ram_bytes(read=lambda: "MemTotal: 123 kB\n") is None


def test_the_two_measured_configurations_are_reproduced():
    """The constants are a fit to two observations, so pin both.

    Measured with glq-chat serving the 13.9 GiB 26B-A4B on a 30.8 GiB box, per-process PSS
    summed against /proc/meminfo AnonPages:

        pool 7 GiB -> 27.7 GiB anonymous (90%)  kswapd0 100%, 85% iowait, ssh unreachable
        pool 5 GiB -> 25.7 GiB anonymous (83%)  served fine, 4.42 GiB still available

    A change that admits 7 again, or that stops admitting 5, has broken the thing this
    number exists for."""
    ram, weights = int(30.81 * GIB), int(13.9 * GIB)
    assert sup_mod.plan_cpu_kvcache_gib(ram, weights_bytes=weights) == 5

    def anon(pool_gib):
        return weights + pool_gib * GIB + sup_mod._CPU_RUNTIME_OVERHEAD_BYTES

    ceiling = sup_mod._CPU_ANON_FRACTION * ram
    assert anon(5) <= ceiling, "the configuration that served must stay admissible"
    assert anon(7) > ceiling, "the configuration that thrashed must stay refused"


def test_a_small_checkpoint_still_gets_the_full_pool():
    """The fix must not punish the models CPU serving was already good at: a 1.8 GiB dense
    3B on the same box leaves plenty of room and keeps the validated 8 GiB."""
    assert sup_mod.plan_cpu_kvcache_gib(int(30.8 * GIB),
                                        weights_bytes=int(1.8 * GIB)) == 8


def test_a_checkpoint_that_cannot_fit_still_returns_the_floor():
    """A 13.9 GiB model on a 16 GiB box does not fit however the pool is sized. Return the
    floor rather than a negative or a crash — the caller warns, and vLLM's own OOM is a
    clearer message than an arithmetic error here."""
    assert sup_mod.plan_cpu_kvcache_gib(16 * GIB,
                                        weights_bytes=int(13.9 * GIB)) == sup_mod._CPU_KV_MIN_GIB


def test_gpu_memory_utilization_does_not_suppress_cpu_sizing():
    """`--gpu-memory-utilization` is a GPU flag; the supervisor even reports it as ignored
    on CPU. It used to suppress the checkpoint lookup, which on CPU took the KV pool back
    to the RAM-only rule — restoring the overcommit through a flag that does nothing."""
    import argparse

    from glq.chat import sizing_weights_bytes

    args = argparse.Namespace(model="xv0y5ncu/some-checkpoint", gpu_memory_utilization=0.9)
    seen = {}

    import glq.chat as chat_mod
    real = chat_mod._checkpoint_bytes
    chat_mod._checkpoint_bytes = lambda repo: seen.setdefault("repo", repo) and 123 or 123
    try:
        assert sizing_weights_bytes(args, device="cpu") == 123, "CPU must still size"
        assert seen["repo"] == "xv0y5ncu/some-checkpoint"
        assert sizing_weights_bytes(args, device="cuda") is None, (
            "on a GPU the flag IS the answer, so the lookup stays skipped")
    finally:
        chat_mod._checkpoint_bytes = real


def test_glq_code_sizes_the_pool_the_same_way():
    """glq-code serves the same checkpoints on the same machines; the two commands must not
    drift on this. Both call the one helper."""
    import glq.code as code_mod
    from glq.chat import sizing_weights_bytes
    assert code_mod.sizing_weights_bytes is sizing_weights_bytes


def test_the_pool_shrinks_monotonically_with_the_checkpoint():
    pools = [sup_mod.plan_cpu_kvcache_gib(int(30.8 * GIB), weights_bytes=int(w * GIB))
             for w in (2, 6, 10, 14, 18)]
    assert pools == sorted(pools, reverse=True), pools


def test_cpu_spawn_env_carries_the_kvcache_pool(monkeypatch):
    monkeypatch.delenv("VLLM_CPU_KVCACHE_SPACE", raising=False)
    sup, spawned = _sup(device="cpu", healthy_after=2)
    sup.start()
    assert spawned[0].env.get("VLLM_CPU_KVCACHE_SPACE") is not None


def test_a_user_kvcache_value_survives(monkeypatch):
    monkeypatch.setenv("VLLM_CPU_KVCACHE_SPACE", "3")
    sup, spawned = _sup(device="cpu", healthy_after=2)
    sup.start()
    assert spawned[0].env["VLLM_CPU_KVCACHE_SPACE"] == "3"


def test_cuda_spawn_env_has_no_kvcache_pool(monkeypatch):
    monkeypatch.delenv("VLLM_CPU_KVCACHE_SPACE", raising=False)
    sup, spawned = _sup(device="cuda", healthy_after=2)
    sup.start()
    assert "VLLM_CPU_KVCACHE_SPACE" not in spawned[0].env


def test_cpu_spawn_env_claims_the_reserved_core(monkeypatch):
    """vLLM binds one logical CPU per physical core and reserves one for itself, which on a
    4-core machine hands the kernels 3. Measured serving the 26B-A4B on an 8-vCPU Sapphire
    Rapids: 3 cores 3.0 tok/s, 4 cores 3.3. Nothing else is competing for it during a
    single-stream chat, so take it."""
    monkeypatch.delenv("VLLM_CPU_NUM_OF_RESERVED_CPU", raising=False)
    sup, spawned = _sup(device="cpu", healthy_after=2)
    sup.start()
    assert spawned[0].env.get("VLLM_CPU_NUM_OF_RESERVED_CPU") == "0"


def test_a_user_reserved_cpu_value_survives(monkeypatch):
    """A busy box may well want a core held back; the default must not overrule that."""
    monkeypatch.setenv("VLLM_CPU_NUM_OF_RESERVED_CPU", "2")
    sup, spawned = _sup(device="cpu", healthy_after=2)
    sup.start()
    assert spawned[0].env["VLLM_CPU_NUM_OF_RESERVED_CPU"] == "2"


def test_cuda_spawn_env_does_not_touch_cpu_core_reservation(monkeypatch):
    monkeypatch.delenv("VLLM_CPU_NUM_OF_RESERVED_CPU", raising=False)
    sup, spawned = _sup(device="cuda", healthy_after=2)
    sup.start()
    assert "VLLM_CPU_NUM_OF_RESERVED_CPU" not in spawned[0].env


def test_cpu_banner_speaks_cpu_not_vram(capsys):
    import io
    buf = io.StringIO()
    sup, _ = _sup(device="cpu", healthy_after=2, out=buf)
    sup.start()
    text = buf.getvalue()
    assert "CPU backend" in text
    assert "of VRAM" not in text


def test_cpu_oom_hint_names_the_kvcache_pool_not_gpu_flags():
    sup, _ = _sup(device="cpu", healthy_after=2,
                  output=["ERROR: No available memory for the cache blocks\n"])
    sup.start()
    hint = sup._drain()
    assert "--gpu-memory-utilization" not in hint
    assert "VLLM_CPU_KVCACHE_SPACE" in hint


def test_the_window_is_not_promised_against_the_bare_minimum():
    """Sizing the pool to exactly vLLM's stated requirement leaves nothing for block
    granularity or a second request's partial blocks, and vLLM refuses AT STARTUP when it
    comes up short. Measured on the real Flash-Next numbers: a 95 GiB card planned a 262144
    window against a pool of exactly 6.55 GiB, which is the figure vLLM gives as its
    MINIMUM for one such request."""
    window, util = _planned(1, weights_bytes=int(53.72 * GIB), vram_bytes=95 * GIB,
                            model_max_len=262144)
    assert window == 262144
    pool = util * 95 * GIB - int(53.72 * GIB) - sup_mod._RUNTIME_OVERHEAD_BYTES
    assert pool > 6.55 * GIB * 1.05, f"only {pool / GIB:.2f} GiB for a 6.55 GiB requirement"


def test_the_cushion_is_invisible_where_the_floor_already_binds():
    """The cushion must not cost a small card a window: 8192×8 needs 1.64 GiB against a
    2 GiB `_MIN_KV_BYTES` floor, so the floor is what sets the pool and the cushion changes
    nothing. Asserted on the pool the floor produces, not on a util digit — util also carries
    the overhead allowance, which is a separate term and moved for its own reasons."""
    window, util = _planned(8, weights_bytes=int(14.4 * GIB), vram_bytes=23 * GIB,
                            model_max_len=262144)
    assert window == 8192
    pool = util * 23 * GIB - int(14.4 * GIB) - sup_mod.runtime_overhead_bytes(int(14.4 * GIB))
    assert round(pool / GIB, 2) == 2.00


def test_the_cushion_does_not_buy_a_window_the_card_cannot_hold():
    """A 24 GB card with everything offloaded still tops out at 131072 — the cushion is
    applied when CHOOSING the tier as well as when reserving, so the two cannot disagree."""
    assert _planned(1, weights_bytes=int(12.15 * GIB), vram_bytes=23 * GIB,
                    model_max_len=262144)[0] == 131072


def test_the_utilisation_on_the_command_line_is_readable():
    """The planned fraction is a raw float, so the serve command carried
    `--gpu-memory-utilization 0.6723162690529302` — 17 digits of noise in the line users
    read in the log and paste into a shell. Rounded UP, never down: rounding down would give
    back a few MB of the KV pool that was just sized deliberately."""
    sup, spawned = _sup(healthy_after=2, weights_bytes=int(53.72 * GIB),
                        vram_bytes=int(95.6 * GIB), model_max_len=262144,
                        max_num_seqs=1, window_concurrency=1)
    sup.start()
    argv = spawned[0].argv
    printed = argv[argv.index("--gpu-memory-utilization") + 1]
    assert len(printed) <= 5, f"unreadable fraction on the command line: {printed}"
    assert float(printed) >= sup.gpu_memory_utilization, (
        f"{printed} gives back memory the plan reserved "
        f"({sup.gpu_memory_utilization})")


def test_the_anchor_covers_every_measured_pool():
    """Two serve logs on an RTX PRO 6000 (vLLM 0.30.0, Flash-Next, PLE offload) report the
    pool directly, and both imply MORE per token than vLLM's one-request refusal message did:

        72.07 GiB / 2,744,055 tokens = 28,201 B   (131072 window, 38 GiB expert offload)
        11.17 GiB /   445,792 tokens = 26,903 B   (262144 window, PLE offload only)

    The two differ by 4.8% because a GDN hybrid's linear-attention layers hold constant-size
    state PER SEQUENCE, not per token, so one B/token figure is config-dependent by
    construction -- which is why this is a conservative anchor and not a model of vLLM's KV
    math. Cover the worst of them."""
    assert sup_mod._KV_BYTES_PER_TOKEN >= 28201, (
        f"anchor {sup_mod._KV_BYTES_PER_TOKEN} is below a measured 28201 B/token")


# -------------------------------------- the overhead allowance is not one constant

# A user hit this on a 96 GB card after the nontext_bytes change:
#
#   ValueError: To serve at least one request with the model's max seq len (262144),
#   6.55 GiB KV cache is needed, which is larger than the available KV cache memory
#   (5.91 GiB) ... estimated maximum model length is 235200
#
# From that run's own log (util 0.628, `Model loading took 48.65 GiB`, `Available KV cache
# memory 5.95 GiB`, 95.6 GiB card), vLLM's real non-weight non-KV overhead works out at
#
#   0.628 x 95.6 - 48.65 - 5.95 = 5.44 GiB
#
# against a flat `_RUNTIME_OVERHEAD_BYTES` of 4.00 GiB. The existing
# `test_the_overhead_allowance_matches_what_vllm_actually_took` records ~3.7 GiB for a 13.9 GiB
# gemma-4, so the figure is MODEL-DEPENDENT and no single constant serves both: raising the
# flat value to 6 GiB fixes this case and makes a 23 GiB L4 refuse to start, because weights
# 14.4 + 6 leaves 0.76 GiB under the 0.92 utilization cap where 1.72 is needed.
#
# nontext_bytes did not cause this. It removed the slack that hid it: resident had been
# over-estimated by ~4.3 GiB, which was quietly paying for the missing overhead.

def test_the_overhead_allowance_grows_with_the_model():
    """One constant cannot cover a 14 GiB dense model and a 49 GiB 48-layer MoE."""
    small = sup_mod.runtime_overhead_bytes(int(14.4 * GIB))
    large = sup_mod.runtime_overhead_bytes(int(48.65 * GIB))
    assert large > small, "overhead does not scale with the model"


def test_the_allowance_covers_both_measured_overheads():
    """The two data points this is calibrated against. Conservative on both sides -- under
    the real figure is a startup failure, so the envelope must sit above it."""
    GEMMA_MEASURED = 3.7 * GIB          # 13.9 GiB gemma-4, from the existing overhead test
    FLASHNEXT_MEASURED = 5.44 * GIB     # 48.65 GiB Flash-Next, from the failing run's log
    assert sup_mod.runtime_overhead_bytes(int(13.9 * GIB)) >= GEMMA_MEASURED
    assert sup_mod.runtime_overhead_bytes(int(48.65 * GIB)) >= FLASHNEXT_MEASURED


def test_the_failing_configuration_now_reserves_enough():
    """The exact case from the report: 48.65 GiB resident, 95.6 GiB card, one stream, 262144.
    Judged against the REAL overhead of 5.44 GiB, not the one the planner assumes -- a plan
    that only balances against its own assumption is what failed here."""
    res, vram = int(48.65 * GIB), int(95.6 * GIB)
    win = sup_mod.plan_max_model_len(weights_bytes=res, vram_bytes=vram,
                                     model_max_len=262144, floor=16384, concurrency=1)
    assert win == 262144, f"window dropped to {win}"
    util = sup_mod.plan_gpu_memory_utilization(
        weights_bytes=res, vram_bytes=vram, kv_bytes=sup_mod.window_kv_bytes(win, 1))
    real_kv = util * vram - res - 5.44 * GIB
    assert real_kv >= 6.55 * GIB, (
        f"only {real_kv / GIB:.2f} GiB of real KV for the 6.55 GiB vLLM asks for")


def test_a_23gib_l4_still_starts():
    """The regression a flat 6 GiB would have caused. Judged against gemma-4's real 3.7 GiB."""
    res, vram = int(14.4 * GIB), int(23 * GIB)
    for concurrency, floor in ((8, 8192), (1, 16384)):
        win = sup_mod.plan_max_model_len(weights_bytes=res, vram_bytes=vram,
                                         model_max_len=262144, floor=floor,
                                         concurrency=concurrency)
        util = sup_mod.plan_gpu_memory_utilization(
            weights_bytes=res, vram_bytes=vram,
            kv_bytes=sup_mod.window_kv_bytes(win, concurrency))
        real_kv = util * vram - res - 3.7 * GIB
        need = win * concurrency * sup_mod._KV_BYTES_PER_TOKEN
        assert real_kv >= need, (
            f"c={concurrency}: {real_kv / GIB:.2f} GiB real KV against {need / GIB:.2f} needed")


# ---------------------------------------------------------------------------
# ★ glq-chat prices its window for one stream, because it serves one person
# ---------------------------------------------------------------------------

def test_chat_prices_its_window_for_a_single_stream():
    """★ `glq-chat` is a single-user Gradio desktop UI — it starts vLLM, opens a chat for one
    person, and stops the server on the way out. It was inheriting `_WINDOW_CONCURRENCY = 8`,
    so its window had to be affordable **eight times over**, which is a server's requirement
    and not this command's.

    Measured on a 22.49 GiB card with Flash-Next: concurrency 8 lands on 8192 where
    concurrency 1 reaches 65536 at the same offload and a slightly *larger* arena — four to
    eight times the context for no trade at all.

    `max_num_seqs` deliberately stays higher. `_WINDOW_CONCURRENCY`'s own note explains the
    asymmetry: over-subscribing is fine because beyond the pool vLLM queues rather than
    failing, and a second browser tab should wait rather than be refused.
    """
    import glq.chat as chat

    seen = {}

    class _Spy:
        def __init__(self, **kw):
            seen.update(kw)

        def __enter__(self):
            raise SystemExit(0)

        def __exit__(self, *a):
            return False

    orig = chat.VllmSupervisor
    chat.VllmSupervisor = _Spy
    try:
        try:
            chat.main(["--no-serve", "--model", "m"])
        except SystemExit:
            pass
    finally:
        chat.VllmSupervisor = orig

    assert seen.get("window_concurrency") == 1, (
        f"chat should price its window for one stream, got "
        f"{seen.get('window_concurrency')!r}")
    assert (seen.get("max_num_seqs") or 0) != 1 or seen.get("max_num_seqs") is None, (
        "max_num_seqs should not be pinned to 1 alongside it; over-subscription is "
        "deliberate so a second tab queues rather than being refused")


# ---------------------------------------------------------------------------
# ★ Both entry points must tell the supervisor how much host RAM there is
# ---------------------------------------------------------------------------

def _capture_kwargs(module, argv):
    seen = {}

    class _Spy:
        def __init__(self, **kw):
            seen.update(kw)
            raise SystemExit(0)

    orig = module.VllmSupervisor
    module.VllmSupervisor = _Spy
    try:
        try:
            module.main(argv)
        except SystemExit:
            pass
    finally:
        module.VllmSupervisor = orig
    return seen


def test_chat_and_code_pass_host_ram():
    """★ Without `ram_bytes` the pinnable-RAM cap cannot bind, and offloaded expert weights
    are PINNED — they cannot be swapped out, so overshooting does not run slowly, it fails to
    allocate.

    Measured on the box: `glq-code` planned `--cpu-offload-gb 42` for Flash-Next with
    `ram_bytes` absent. Beside the 23.84 GiB PLE table that is 66 GiB of pinned memory, which
    is fine on the 121 GiB host it was measured on and impossible on the 32-64 GiB a consumer
    has. `_PINNED_RAM_FRACTION`, `_ARENA_PINNED_RAM_FRACTION` and the host-RAM shortfall note
    were all unreachable from the real entry points.
    """
    import glq.chat as chat
    import glq.code as code

    # glq-code checks for pi and for a known tool parser BEFORE constructing the supervisor,
    # deliberately: starting vLLM costs minutes of weight loading, wasted if the agent cannot
    # run. Satisfy the pi guard so this test can reach the kwargs it is about.
    code._find_pi = lambda: "/usr/bin/true"

    for mod, name in ((chat, "glq-chat"), (code, "glq-code")):
        seen = _capture_kwargs(mod, ["--no-serve", "--model", "xv0y5ncu/Qwen3-whatever"])
        assert seen, f"{name}: no supervisor was constructed"
        got = seen.get("ram_bytes")
        assert got, f"{name} must pass ram_bytes so the pinnable cap can bind, got {got!r}"
        assert got > 1024**3, f"{name}: ram_bytes looks wrong ({got})"


# ---- the pre-flight fit check ----------------------------------------------------------
#
# The same gate glq-code got, for the same reason and through the same code: a checkpoint
# larger than the machine reached vLLM and failed with a CUDA out-of-memory several minutes
# into the weight load. `glq.fit` is shared between the two commands deliberately — every
# other sizing helper already is, and letting the two drift on this one is how the fix ends
# up applying to whichever command the author happened to be using.
#
# No picker here: glq-chat chooses its model in the gradio dropdown, not at a terminal.

#: Kolibri-1 at 3 bpw on the box that prompted all this: 31.86 GiB card, 30 GiB host RAM,
#: no swap. The card is fine once the offload is planned; HOST RAM is what binds.
_KOLIBRI = dict(weights_gib=28.70, offload=(0, int(26.77 * GIB), 0),
                vram_gib=31.86, ram_gib=30.0, swap_gib=0)


def test_an_oversized_model_is_refused_before_the_server_starts(monkeypatch, capsys):
    chat, events, _, _ = _run_chat(monkeypatch, [], **_KOLIBRI)
    rc = chat.main(["--model", "org/kolibri"])
    assert rc == 2
    assert events == [], "the refusal must precede the weight load"
    err = capsys.readouterr().err
    assert "does not fit" in err
    assert "--force" in err


def test_the_chat_refusal_names_host_ram_and_not_the_card(monkeypatch, capsys):
    chat, _, _, _ = _run_chat(monkeypatch, [], **_KOLIBRI)
    chat.main(["--model", "org/kolibri"])
    err = capsys.readouterr().err
    assert "Host RAM is the binding constraint" in err, err
    assert "--cpu-offload-gb" not in err


def test_the_chat_refusal_says_glq_chat_not_glq_code(monkeypatch, capsys):
    """Shared renderer, so the command name has to be threaded through rather than baked in
    — otherwise glq-chat tells the user to re-run glq-code."""
    chat, _, _, _ = _run_chat(monkeypatch, [], **_KOLIBRI)
    chat.main(["--model", "org/kolibri"])
    err = capsys.readouterr().err
    assert "glq-chat" in err
    assert "glq-code" not in err


def test_force_serves_an_oversized_model_anyway(monkeypatch):
    chat, events, _, _ = _run_chat(monkeypatch, [], **_KOLIBRI)
    assert chat.main(["--model", "org/kolibri", "--force"]) == 0
    assert events == ["start", "build_ui", "launch", "stop"]


def test_a_fitting_model_is_not_refused(monkeypatch):
    chat, events, _, _ = _run_chat(monkeypatch, [], weights_gib=1.8,
                                   vram_gib=31.86, ram_gib=30.0)
    assert chat.main(["--model", "org/small"]) == 0
    assert events == ["start", "build_ui", "launch", "stop"]


def test_an_unsizeable_checkpoint_is_never_refused(monkeypatch):
    chat, events, _, _ = _run_chat(monkeypatch, [], weights_gib=None,
                                   vram_gib=31.86, ram_gib=30.0)
    assert chat.main(["--model", "org/unknown"]) == 0
    assert events == ["start", "build_ui", "launch", "stop"]


def test_attaching_is_never_refused(monkeypatch):
    """--no-serve allocates nothing here, so there is nothing to refuse."""
    chat, events, _, _ = _run_chat(monkeypatch, [], **_KOLIBRI)
    assert chat.main(["--model", "org/kolibri", "--no-serve"]) == 0
    assert "start" in events


def test_swap_saves_the_same_configuration(monkeypatch):
    """The failing control for the host gate, at the glq-chat CLI."""
    chat, events, _, _ = _run_chat(monkeypatch, [], **{**_KOLIBRI, "swap_gib": 64.0})
    assert chat.main(["--model", "org/kolibri"]) == 0
    assert events == ["start", "build_ui", "launch", "stop"]


# ---- Kolibri 1.1 serves on H100 / B200-class GPUs only ---------------------------------------
#
# aleph-alpha-inference 2.0.0 refuses any other GPU when Kolibri1_1ForCausalLM loads; glq-chat
# says so before the supervisor starts, as glq-code does.

def test_glq_chat_refuses_kolibri_1_1_off_h100_and_b200(monkeypatch, capsys):
    chat, events, made, _ = _run_chat(monkeypatch, [])
    monkeypatch.setattr(chat, "_compute_cap", lambda: "12.0")
    assert chat.main(["--model", "xv0y5ncu/Kolibri-1.1-GLQ-trellis-3inst-3bpw"]) == 2
    assert events == [] and made == []
    out = capsys.readouterr()
    assert "H100" in out.err and "12.0" in out.err, out


def test_glq_chat_serves_kolibri_1_1_on_an_h100(monkeypatch):
    chat, events, _, _ = _run_chat(monkeypatch, [])
    monkeypatch.setattr(chat, "_compute_cap", lambda: "9.0")
    assert chat.main(["--model", "xv0y5ncu/Kolibri-1.1-GLQ-trellis-3inst-3bpw"]) == 0
    assert events[0] == "start"


def test_glq_chat_reads_no_compute_capability_for_other_families(monkeypatch):
    chat, _, _, _ = _run_chat(monkeypatch, [])
    calls = []
    monkeypatch.setattr(chat, "_compute_cap", lambda: calls.append(1) or "12.0")
    assert chat.main(["--model", "org/ckpt"]) == 0
    assert calls == []
