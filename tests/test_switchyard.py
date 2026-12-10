"""`glq.switchyard`: the pieces glq-code needs to put NVIDIA's Switchyard router between pi and
two models — the local GLQ model, which also judges each new task, and an OpenRouter model for
the tasks the judge sends out.

Every process, socket probe and HTTP fetch is injected, so none of these need Rust, a GPU or the
network. The one test that runs the real `switchyard-server --dry-run` is skipped when the binary
is not installed.
"""
from __future__ import annotations

import io
import os
import signal
import socket
import stat
import sys
import tomllib
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from glq import switchyard as sy  # noqa: E402

LOCAL = "xv0y5ncu/Arete-27B-GLQ-trellis-3inst-4bpw"
SLUG = "example-org/example-model"
NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}


def _routes(**kw):
    args = dict(local_base_url="http://127.0.0.1:8000/v1", local_model=LOCAL,
                capable_model=SLUG, judge_body=NO_THINK, judge_max_tokens=1024,
                threshold=0.5, context_window=131_072)
    args.update(kw)
    return sy.routes_toml(**args)


# ---- the routes file ------------------------------------------------------------------------

def test_the_routes_file_is_valid_toml_with_the_schema_switchyard_reads():
    doc = tomllib.loads(_routes())
    assert doc["schema_version"] == 1
    assert doc["llm_clients"]["glq"] == {"format": "openai_chat",
                                         "base_url": "http://127.0.0.1:8000/v1"}
    assert doc["llm_clients"]["openrouter"] == {
        "format": "openai_chat", "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY"}


def test_the_local_model_answers_and_judges_and_openrouter_is_the_capable_tier():
    doc = tomllib.loads(_routes())
    t = doc["targets"]
    assert t["local"] == {"id": LOCAL, "llm_client": "glq"}
    assert t["judge"] == {"id": LOCAL, "llm_client": "glq", "extra_body": NO_THINK}
    assert t["capable"] == {"id": SLUG, "llm_client": "openrouter"}
    r = doc["routes"]["switchyard"]
    assert r == {"id": "switchyard", "type": "llm_classifier", "mode": "capability",
                 "classifier_target": "judge", "weak_target": "local",
                 "strong_target": "capable", "base_threshold": 0.5,
                 "classify_trigger": "user_turn", "max_output_tokens": 1024,
                 "context_window": 131_072}


def test_pi_s_model_id_is_the_route_id():
    assert sy.ROUTE_ID == "switchyard"
    assert tomllib.loads(_routes())["routes"]["switchyard"]["id"] == sy.ROUTE_ID


def test_a_judge_with_no_thinking_switch_gets_no_extra_body():
    doc = tomllib.loads(_routes(judge_body={}, judge_max_tokens=8192))
    assert "extra_body" not in doc["targets"]["judge"]
    assert doc["routes"]["switchyard"]["max_output_tokens"] == 8192


def test_a_top_level_judge_field_survives_the_round_trip():
    """Kolibri turns its reasoning off with a top-level `reasoning_effort`, not a template
    kwarg."""
    doc = tomllib.loads(_routes(judge_body={"reasoning_effort": "none"}))
    assert doc["targets"]["judge"]["extra_body"] == {"reasoning_effort": "none"}


def test_no_window_leaves_the_route_unbounded():
    assert "context_window" not in tomllib.loads(_routes(context_window=None))["routes"][
        "switchyard"]


def test_the_file_names_the_key_variable_and_never_holds_the_key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-not-a-real-key")
    text = _routes()
    assert "sk-or-test-not-a-real-key" not in text
    assert 'api_key_env = "OPENROUTER_API_KEY"' in text


def test_the_capable_tier_can_point_anywhere():
    """The free wiring test points the capable tier at the same local vLLM, with no key."""
    doc = tomllib.loads(_routes(capable_base_url="http://127.0.0.1:8000/v1",
                                capable_key_env=None, capable_model=LOCAL))
    assert doc["llm_clients"]["openrouter"] == {"format": "openai_chat",
                                                "base_url": "http://127.0.0.1:8000/v1"}
    assert doc["targets"]["capable"]["id"] == LOCAL


@pytest.mark.parametrize("value", ['a "quoted" id', "back\\slash", "tab\there", "ünïcode",
                                   "line\nbreak"])
def test_strings_are_quoted_so_they_round_trip(value):
    doc = tomllib.loads(_routes(local_model=value))
    assert doc["targets"]["local"]["id"] == value


@pytest.mark.parametrize("threshold", [-0.1, 1.01, float("nan")])
def test_a_threshold_outside_0_1_is_refused(threshold):
    with pytest.raises(ValueError):
        _routes(threshold=threshold)


# ---- review mode: two passthrough routes, the proxy picks one -------------------------------

def _review(**kw):
    args = dict(mode="review", local_base_url="http://127.0.0.1:8000/v1", local_model=LOCAL,
                capable_model=SLUG, context_window=131_072)
    args.update(kw)
    return sy.routes_toml(**args)


def test_review_mode_has_a_passthrough_route_per_tier_and_no_judge():
    doc = tomllib.loads(_review())
    assert doc["targets"] == {"local": {"id": LOCAL, "llm_client": "glq"},
                              "capable": {"id": SLUG, "llm_client": "openrouter"}}
    assert doc["routes"] == {
        "local": {"id": "local", "type": "passthrough", "target": "local",
                  "context_window": 131_072},
        "capable": {"id": "capable", "type": "passthrough", "target": "capable",
                    "context_window": 131_072}}
    assert doc["llm_clients"]["openrouter"]["api_key_env"] == "OPENROUTER_API_KEY"
    assert (sy.LOCAL_ROUTE, sy.CAPABLE_ROUTE) == ("local", "capable")


def test_review_mode_ignores_judge_settings_it_has_no_use_for():
    assert _review(judge_body=NO_THINK, judge_max_tokens=1024, threshold=0.9) == _review()


def test_judge_mode_is_still_the_file_it_was():
    """The judge route, byte for byte as #211 shipped it: the default mode moved, the file
    did not."""
    assert _routes() == _routes(mode="judge")
    assert _routes().splitlines()[-11:] == [
        "[routes.switchyard]", 'id = "switchyard"', 'type = "llm_classifier"',
        'mode = "capability"', 'classifier_target = "judge"', 'weak_target = "local"',
        'strong_target = "capable"', "base_threshold = 0.5", 'classify_trigger = "user_turn"',
        "max_output_tokens = 1024", "context_window = 131072"]


def test_judge_mode_needs_its_judge_settings():
    with pytest.raises(ValueError, match="judge"):
        sy.routes_toml(mode="judge", local_base_url="http://h/v1", local_model=LOCAL,
                       capable_model=SLUG)


def test_an_unknown_mode_is_refused():
    with pytest.raises(ValueError, match="mode"):
        _review(mode="vgr")


def test_write_routes_is_private_and_atomic(tmp_path):
    path = tmp_path / "sy" / "routes.toml"
    assert sy.write_routes(path, "schema_version = 1\n") == path
    assert path.read_text() == "schema_version = 1\n"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    sy.write_routes(path, "schema_version = 1\n# again\n")
    assert path.read_text().endswith("# again\n")
    assert [p.name for p in path.parent.iterdir()] == ["routes.toml"]


def test_the_default_paths_follow_glq_home(monkeypatch, tmp_path):
    monkeypatch.setenv("GLQ_HOME", str(tmp_path))
    assert sy.routes_path() == tmp_path / "switchyard" / "routes.toml"
    assert sy.log_path() == tmp_path / "switchyard.log"
    assert sy.routing_log_path() == tmp_path / "switchyard" / "routing.jsonl"


# ---- the binary -------------------------------------------------------------------------------

def _exe(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n")
    path.chmod(0o755)
    return path


def test_find_server_prefers_cargo_s_bin_dir(monkeypatch, tmp_path):
    """`cargo install` puts it in ~/.cargo/bin, which a non-login shell often lacks on PATH."""
    monkeypatch.setenv("HOME", str(tmp_path))
    cargo_bin = _exe(tmp_path / ".cargo" / "bin" / "switchyard-server")
    monkeypatch.setattr(sy.shutil, "which", lambda name: "/usr/bin/elsewhere")
    assert sy.find_server() == cargo_bin


def test_find_server_falls_back_to_path(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(sy.shutil, "which",
                        lambda name: "/opt/bin/switchyard-server" if name ==
                        "switchyard-server" else None)
    assert str(sy.find_server()) == "/opt/bin/switchyard-server"


def test_find_server_returns_none_when_absent(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(sy.shutil, "which", lambda name: None)
    assert sy.find_server() is None


def _completed(rc=0, out="", err=""):
    return SimpleNamespace(returncode=rc, stdout=out, stderr=err)


def test_server_version_reads_clap_s_version_line():
    seen = []

    def run(cmd, **kw):
        seen.append(cmd)
        return _completed(out="switchyard-server 0.4.0\n")

    assert sy.server_version("/x/switchyard-server", run=run) == "0.4.0"
    assert seen == [["/x/switchyard-server", "--version"]]


@pytest.mark.parametrize("result", [_completed(out="garbage\n"), _completed(rc=1),
                                    OSError("no such file")])
def test_an_unreadable_version_is_none(result):
    def run(cmd, **kw):
        if isinstance(result, BaseException):
            raise result
        return result
    assert sy.server_version("/x/switchyard-server", run=run) is None


@pytest.mark.parametrize("version,ok", [("0.4.0", True), ("0.4.9", True), ("0.5.0", False),
                                        ("0.3.2", False), ("1.0.0", False), (None, False)])
def test_only_the_0_4_series_is_supported(version, ok):
    """Pre-1.0: the config schema and the CLI may change in any minor release."""
    assert sy.version_supported(version) is ok


def test_dry_run_passes_the_config_and_the_environment():
    seen = []

    def run(cmd, **kw):
        seen.append((cmd, kw))
        return _completed(out="server OK: switchyard\n")

    ok, out = sy.dry_run("/x/switchyard-server", "/cfg/routes.toml",
                         env={"OPENROUTER_API_KEY": "k"}, run=run)
    assert ok is True and "server OK" in out
    cmd, kw = seen[0]
    assert cmd == ["/x/switchyard-server", "--config", "/cfg/routes.toml", "--dry-run"]
    assert kw["env"] == {"OPENROUTER_API_KEY": "k"}


def test_a_failed_dry_run_returns_switchyard_s_own_words():
    def run(cmd, **kw):
        return _completed(rc=1, err="invalid server config /cfg/routes.toml: missing field "
                                    "`base_threshold`\n")
    ok, out = sy.dry_run("/x/switchyard-server", "/cfg/routes.toml", run=run)
    assert ok is False and "base_threshold" in out


def test_a_dry_run_that_cannot_start_is_a_failure_not_a_crash():
    def run(cmd, **kw):
        raise OSError("exec format error")
    ok, out = sy.dry_run("/x/switchyard-server", "/cfg/routes.toml", run=run)
    assert ok is False and "exec format error" in out


# ---- the port -------------------------------------------------------------------------------

def test_port_in_use_sees_a_listener():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        assert sy.port_in_use(s.getsockname()[1]) is True


def test_port_in_use_is_false_for_a_free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    assert sy.port_in_use(port) is False


# ---- OpenRouter's catalog -------------------------------------------------------------------

#: The shape of a catalog entry's `reasoning` block (deepseek-v4.1-flash-1017's, 2026-12-10).
REASONING = {"mandatory": False, "default_enabled": True,
             "supported_efforts": ["max", "high", "low", "none"], "default_effort": "high"}

CATALOG = {"data": [
    {"id": SLUG, "context_length": 200_000,
     "supported_parameters": ["tools", "tool_choice", "temperature", "reasoning"],
     "reasoning": REASONING},
    {"id": "example-org/no-tools", "context_length": 32_768,
     "supported_parameters": ["temperature"]},
    {"id": "example-org/odd-reasoning", "context_length": 8_192,
     "supported_parameters": ["tools"], "reasoning": ["not", "a", "block"]},
]}


def test_a_listed_model_reports_its_window_tool_support_and_reasoning_block():
    assert sy.openrouter_model(SLUG, fetch=lambda url: CATALOG) == (
        "ok", 200_000, True, REASONING)
    assert sy.openrouter_model("example-org/no-tools", fetch=lambda url: CATALOG) == (
        "ok", 32_768, False, None)


def test_a_reasoning_entry_that_is_not_a_block_is_none():
    assert sy.openrouter_model("example-org/odd-reasoning", fetch=lambda url: CATALOG) == (
        "ok", 8_192, True, None)


def test_the_catalog_is_read_from_openrouter_s_public_endpoint():
    seen = []
    sy.openrouter_model(SLUG, fetch=lambda url: seen.append(url) or CATALOG)
    assert seen == ["https://openrouter.ai/api/v1/models"]


def test_an_unlisted_model_is_missing():
    assert sy.openrouter_model("nobody/nothing", fetch=lambda url: CATALOG) == (
        "missing", None, False, None)


@pytest.mark.parametrize("fetch_result", [OSError("offline"), ValueError("bad json"),
                                          {"unexpected": True}, ["not", "a", "dict"]])
def test_an_unreadable_catalog_is_unreachable(fetch_result):
    def fetch(url):
        if isinstance(fetch_result, BaseException):
            raise fetch_result
        return fetch_result
    assert sy.openrouter_model(SLUG, fetch=fetch) == ("unreachable", None, False, None)


# ---- routing stats --------------------------------------------------------------------------

STATS = {
    "total_requests": 5,
    "targets": {"local": {"model": LOCAL, "calls": 4, "errors": 0},
                "capable": {"model": SLUG, "calls": 1, "errors": 0}},
    "classifier": {"targets": {"judge": {"model": LOCAL, "calls": 2, "errors": 0}}},
}


def test_stats_reads_the_server_s_stats_endpoint():
    seen = []
    assert sy.stats("http://127.0.0.1:4000", fetch=lambda url: seen.append(url) or STATS) == STATS
    assert seen == ["http://127.0.0.1:4000/v1/stats"]


def test_unreadable_stats_are_none():
    def fetch(url):
        raise OSError("gone")
    assert sy.stats("http://127.0.0.1:4000", fetch=fetch) is None


def test_the_stats_line_counts_answers_per_tier_and_judge_calls():
    line = sy.stats_line(STATS)
    assert line == (f"switchyard: local answered 4 calls ({LOCAL}), capable 1 ({SLUG}); "
                    f"the judge was asked 2 times")


def test_the_stats_line_says_when_nothing_was_routed():
    assert sy.stats_line({"targets": {}, "classifier": {"targets": {}}}) == (
        "switchyard: no calls were routed")


# ---- the server process ---------------------------------------------------------------------

class _Proc:
    def __init__(self, pid=4321, rc=None, wait_raises=0):
        self.pid, self._rc, self._wait_raises = pid, rc, wait_raises
        self.waited = []

    def poll(self):
        return self._rc

    def wait(self, timeout=None):
        self.waited.append(timeout)
        if self._wait_raises:
            self._wait_raises -= 1
            raise TimeoutError
        return 0

    def terminate(self):
        raise AssertionError("must signal the group, not the child")

    kill = terminate


def _server(tmp_path, *, up_after=1, proc=None, timeout=30.0, **kw):
    """A SwitchyardServer whose probe answers on the `up_after`-th call (never if None)."""
    calls, spawned, signals, clock = [], [], [], [0.0]
    proc = proc or _Proc()

    def probe(url):
        calls.append(url)
        return up_after is not None and len(calls) > up_after

    def spawn(cmd, **skw):
        spawned.append((cmd, skw))
        return proc

    def sleep(s):
        clock[0] += s

    srv = sy.SwitchyardServer(
        binary="/x/switchyard-server", config=tmp_path / "routes.toml", port=4123,
        log_path=tmp_path / "switchyard.log", routing_log=tmp_path / "routing.jsonl",
        env={"PATH": "/usr/bin"}, spawn=spawn, probe=probe, sleep=sleep,
        monotonic=lambda: clock[0], killpg=lambda pid, sig: signals.append((pid, sig)),
        getpgid=lambda pid: pid, timeout=timeout, out=io.StringIO(), **kw)
    return srv, SimpleNamespace(calls=calls, spawned=spawned, signals=signals, proc=proc)


def test_the_server_is_started_on_loopback_with_a_routing_log(tmp_path):
    srv, _ = _server(tmp_path)
    assert srv.argv() == ["/x/switchyard-server", "--config", str(tmp_path / "routes.toml"),
                          "--host", "127.0.0.1", "--port", "4123",
                          "--routing-log-file", str(tmp_path / "routing.jsonl")]
    assert srv.base_url == "http://127.0.0.1:4123"


def test_start_spawns_its_own_session_and_waits_for_health(tmp_path):
    srv, seen = _server(tmp_path, up_after=2)
    srv.start()
    (cmd, kw), = seen.spawned
    assert cmd == srv.argv()
    assert kw["start_new_session"] is True
    assert kw["env"] == {"PATH": "/usr/bin"}
    assert seen.calls == ["http://127.0.0.1:4123/health"] * 3
    assert srv.proc is seen.proc
    srv.stop()


def test_a_router_already_on_the_port_is_refused_not_reused(tmp_path):
    """An unknown router on the port could hold any config — including other paid models."""
    srv, seen = _server(tmp_path, up_after=0)
    with pytest.raises(RuntimeError, match="already"):
        srv.start()
    assert seen.spawned == []


def test_an_early_exit_raises_with_the_log_tail(tmp_path):
    (tmp_path / "switchyard.log").write_text("")
    proc = _Proc(rc=1)
    srv, seen = _server(tmp_path, up_after=None, proc=proc)
    real_spawn = srv._spawn

    def spawn(cmd, **kw):
        kw["stdout"].write("invalid server config: OPENROUTER_API_KEY is empty\n")
        kw["stdout"].flush()
        return real_spawn(cmd, **kw)

    srv._spawn = spawn
    with pytest.raises(RuntimeError) as exc:
        srv.start()
    assert "status 1" in str(exc.value)
    assert "OPENROUTER_API_KEY is empty" in str(exc.value)
    assert str(tmp_path / "switchyard.log") in str(exc.value)


def test_a_server_that_never_answers_is_stopped_and_reported(tmp_path):
    srv, seen = _server(tmp_path, up_after=None, timeout=5.0)
    with pytest.raises(RuntimeError, match="5s"):
        srv.start()
    assert seen.signals[0] == (4321, signal.SIGTERM)
    assert srv.proc is None


def test_stop_ends_the_process_group_and_escalates(tmp_path):
    proc = _Proc(wait_raises=1)
    srv, seen = _server(tmp_path, proc=proc)
    srv.start()
    srv.stop()
    assert seen.signals == [(4321, signal.SIGTERM), (4321, signal.SIGKILL)]
    assert srv.proc is None
    srv.stop()                                     # idempotent
    assert len(seen.signals) == 2


def test_the_context_manager_stops_on_the_exception_path(tmp_path):
    srv, seen = _server(tmp_path)
    with pytest.raises(KeyError):
        with srv:
            raise KeyError("pi fell over")
    assert seen.signals == [(4321, signal.SIGTERM)]


def test_the_log_is_written_where_it_says(tmp_path):
    srv, seen = _server(tmp_path)
    srv.start()
    (_cmd, kw), = seen.spawned
    assert kw["stdout"].name == str(tmp_path / "switchyard.log")
    srv.stop()


# ---- the real binary, when it is installed ----------------------------------------------------

_REAL = sy.find_server()


@pytest.mark.skipif(_REAL is None, reason="switchyard-server is not installed")
@pytest.mark.parametrize("judge_body,tokens", [(NO_THINK, 1024), ({}, 8192),
                                               ({"reasoning_effort": "none"}, 1024)])
def test_switchyard_itself_accepts_the_generated_file(tmp_path, judge_body, tokens):
    path = sy.write_routes(tmp_path / "routes.toml",
                           _routes(judge_body=judge_body, judge_max_tokens=tokens))
    env = {**os.environ, "OPENROUTER_API_KEY": "placeholder-for-the-dry-run"}
    ok, out = sy.dry_run(str(_REAL), str(path), env=env)
    assert ok, out
    assert "server OK: switchyard" in out


@pytest.mark.skipif(_REAL is None, reason="switchyard-server is not installed")
def test_switchyard_itself_accepts_the_review_file(tmp_path):
    path = sy.write_routes(tmp_path / "routes.toml", _review())
    env = {**os.environ, "OPENROUTER_API_KEY": "placeholder-for-the-dry-run"}
    ok, out = sy.dry_run(str(_REAL), str(path), env=env)
    assert ok, out
    assert "server OK" in out and "local" in out and "capable" in out


@pytest.mark.skipif(_REAL is None, reason="switchyard-server is not installed")
def test_switchyard_itself_refuses_a_missing_key(tmp_path):
    path = sy.write_routes(tmp_path / "routes.toml", _routes())
    env = {k: v for k, v in os.environ.items() if k != "OPENROUTER_API_KEY"}
    ok, out = sy.dry_run(str(_REAL), str(path), env=env)
    assert not ok
    assert "OPENROUTER_API_KEY" in out
