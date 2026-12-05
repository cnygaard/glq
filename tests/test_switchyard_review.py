"""`glq.switchyard_review`: the local model answers first, rates its own answer through vLLM's
`/v1/systemone`, and hands the turn to the capable model when the answer is probably not right
or the local model is stuck.

The policy is driven with a fake rater, and the proxy against a fake Switchyard + systemone
server on a loopback port: no GPU, no Rust, no network. Every test that sends traffic asserts
WHICH route answered and how many ratings were asked, not only what came back, because a proxy
that silently never escalates would return a fine-looking answer too.
"""
from __future__ import annotations

import http.client
import json
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from glq import switchyard_review as rv  # noqa: E402

MODEL = "xv0y5ncu/Arete-27B-GLQ-trellis-3inst-4bpw"
NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}

SYSTEM = {"role": "system", "content": "You are pi, a coding agent. SECRET-SYSTEM-PROMPT"}
TASK = "Read hello.py in the current directory, then tell me exactly what it prints."


def user(text=TASK):
    return {"role": "user", "content": text}


def call(i, name="read", args='{"path": "hello.py"}', reasoning=None):
    msg = {"role": "assistant", "content": None,
           "tool_calls": [{"id": f"c{i}", "type": "function",
                           "function": {"name": name, "arguments": args}}]}
    if reasoning:
        msg["reasoning_content"] = reasoning
    return msg


def result(i, text="print(7 * 9)"):
    return {"role": "tool", "tool_call_id": f"c{i}", "content": text}


def steps(n, *, same=False):
    """`n` tool steps: distinct commands, or the same one `n` times."""
    out = []
    for i in range(n):
        args = '{"command": "python3 missing.py"}' if same else json.dumps({"command": f"ls {i}"})
        out += [call(i, "bash", args), result(i, "No such file" if same else f"out {i}")]
    return out


# ---- SSE as vLLM / Switchyard stream it -------------------------------------------------------

def sse(*chunks):
    return (b"".join(b"data: " + json.dumps(c).encode() + b"\n\n" for c in chunks)
            + b"data: [DONE]\n\n")


def tool_sse(name="bash", args='{"command": "ls"}'):
    return sse({"id": "x", "choices": [{"index": 0, "delta": {
                   "role": "assistant", "tool_calls": [{
                       "index": 0, "id": "call_1", "type": "function",
                       "function": {"name": name, "arguments": args}}]},
                   "finish_reason": None}]},
               {"id": "x", "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
               {"id": "x", "choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5}})


def answer_sse(text="It prints 63.", finish="stop", reasoning="thinking about it"):
    half = len(text) // 2
    return sse({"id": "y", "choices": [{"index": 0, "delta": {"role": "assistant",
                                                              "reasoning_content": reasoning},
                                        "finish_reason": None}]},
               {"id": "y", "choices": [{"index": 0, "delta": {"content": text[:half]},
                                        "finish_reason": None}]},
               {"id": "y", "choices": [{"index": 0, "delta": {"content": text[half:]},
                                        "finish_reason": None}]},
               {"id": "y", "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})


# ---- the current turn ---------------------------------------------------------------------------

def test_a_request_ending_in_a_user_message_starts_a_turn():
    assert rv.new_turn([SYSTEM, user()]) is True
    assert rv.new_turn([SYSTEM, user(), call(0), result(0)]) is False


def test_a_tool_result_image_is_not_a_new_user_turn():
    """pi sends a tool result's images as a `user` message after the tool message
    (pi-ai openai-completions.js); that is still the same turn."""
    image = {"role": "user", "content": [
        {"type": "text", "text": "Attached image(s) from tool result:"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}
    msgs = [SYSTEM, user(), call(0), result(0), image]
    assert rv.new_turn(msgs) is False
    assert rv.step_count(msgs) == 1


def test_steps_count_assistant_messages_of_this_turn_only():
    msgs = [SYSTEM, user("first"), *steps(3), {"role": "assistant", "content": "done"},
            user("second"), *steps(2)]
    assert rv.step_count(msgs) == 2
    assert rv.step_count([SYSTEM, user()]) == 0


def test_the_same_tool_call_is_counted_with_its_arguments_normalised():
    msgs = [user(), call(0, "bash", '{"command": "ls", "timeout": 5}'), result(0),
            call(1, "bash", '{"timeout":5,"command":"ls"}'), result(1),
            call(2, "bash", '{"command": "ls -la"}'), result(2)]
    counts = rv.fingerprints(msgs)
    assert max(counts.values()) == 2
    assert len(counts) == 2


def test_earlier_turns_do_not_count_toward_a_repeat():
    msgs = [user("one"), *steps(2, same=True), {"role": "assistant", "content": "gave up"},
            user("two"), *steps(1, same=True)]
    assert max(rv.fingerprints(msgs).values()) == 1


# ---- what the rater sees ----------------------------------------------------------------------

def test_the_state_holds_the_task_the_steps_and_the_answer_and_nothing_else():
    msgs = [SYSTEM, user(), call(0, reasoning="SECRET-REASONING"), result(0)]
    state = rv.condense(msgs, answer="It prints 63.")
    assert set(state) == {"task", "steps", "answer"}
    assert all(isinstance(v, str) for v in state.values())
    assert state["task"] == TASK
    assert 'read({"path": "hello.py"})' in state["steps"] and "print(7 * 9)" in state["steps"]
    assert state["answer"] == "It prints 63."
    blob = json.dumps(state)
    assert "SECRET-SYSTEM-PROMPT" not in blob and "SECRET-REASONING" not in blob


def test_the_stuck_state_has_no_answer_and_says_how_far_it_got():
    state = rv.condense([user(), *steps(3)])
    assert "answer" not in state
    assert state["steps_taken"] == "3"


def test_earlier_requests_in_the_session_are_given_briefly():
    """In an interactive session "yes, do that" means nothing without what came before."""
    msgs = [user("Write a CSV parser."), {"role": "assistant", "content": "Shall I add tests?"},
            user("yes, do that")]
    state = rv.condense(msgs, answer="Added tests.")
    assert state["task"] == "yes, do that"
    assert "Write a CSV parser." in state["earlier_requests"]


def test_long_text_keeps_its_head_and_tail():
    long = "HEAD " + "x" * 50_000 + " TAIL"
    state = rv.condense([user(long), call(0), result(0, long)], answer=long)
    for key in ("task", "answer"):
        assert state[key].startswith("HEAD") and state[key].endswith("TAIL")
        assert "chars cut" in state[key]
        assert len(state[key]) <= rv.TASK_CHARS + 64
    assert "HEAD" in state["steps"] and "TAIL" in state["steps"]


def test_the_whole_state_stays_bounded():
    huge = "y" * 20_000
    msgs = [user(huge)]
    for i in range(40):
        msgs += [call(i, "bash", json.dumps({"command": huge})), result(i, huge)]
    state = rv.condense(msgs, answer=huge)
    assert sum(len(v) for v in state.values()) <= 16_000
    # The most recent steps survive; the oldest go first.
    assert "c39" not in state["steps"]                      # ids are not shown
    assert state["steps"].count("bash(") == rv.STEPS_KEPT


def test_list_content_is_read_as_text():
    msgs = [{"role": "user", "content": [{"type": "text", "text": "part one"},
                                         {"type": "text", "text": "part two"}]}]
    assert rv.condense(msgs, answer="ok")["task"] == "part one\npart two"


# ---- reading a completion ---------------------------------------------------------------------

def test_a_tool_call_turn_is_recognised():
    t = rv.parse_completion(tool_sse())
    assert t.tool_calls is True and t.finish_reason == "tool_calls" and t.error is None


def test_a_final_answer_is_reassembled_without_its_reasoning():
    t = rv.parse_completion(answer_sse("It prints 63."))
    assert t.tool_calls is False and t.finish_reason == "stop"
    assert t.content == "It prints 63."


def test_a_cut_off_answer_reports_length():
    assert rv.parse_completion(answer_sse(finish="length")).finish_reason == "length"


def test_an_error_event_in_the_stream_is_an_error():
    raw = b'data: {"error": {"message": "engine stopped"}}\n\n'
    t = rv.parse_completion(raw)
    assert "engine stopped" in t.error and t.error_kind == "error_event"


def test_a_non_streamed_completion_is_read_too():
    raw = json.dumps({"choices": [{"message": {"role": "assistant", "content": "63"},
                                   "finish_reason": "stop"}]}).encode()
    t = rv.parse_completion(raw)
    assert t.content == "63" and t.finish_reason == "stop" and not t.tool_calls


@pytest.mark.parametrize("raw", [b"", b"not sse at all", b"data: [DONE]\n\n"])
def test_a_stream_without_a_finish_reason_is_an_error(raw):
    t = rv.parse_completion(raw)
    assert t.error and t.error_kind == "no_finish_reason"


# ---- what may stream before the review ------------------------------------------------------------

def test_events_split_on_blank_lines_and_keep_the_partial_tail():
    events, rest = rv.split_events(b"data: 1\n\ndata: 2\r\n\r\ndata: 3")
    assert events == [b"data: 1\n\n", b"data: 2\r\n\r\n"] and rest == b"data: 3"
    assert rv.split_events(b"data: 1\n") == ([], b"data: 1\n")


def _chunk(delta=None, finish=None, **extra):
    return (b"data: " + json.dumps({"id": "z", "choices": [
        {"index": 0, "delta": delta or {}, "finish_reason": finish}], **extra}).encode() + b"\n\n")


@pytest.mark.parametrize("event", [
    _chunk({"role": "assistant", "content": ""}),
    _chunk({"reasoning_content": "let me think"}),
    _chunk({"reasoning": "let me think"}),
    b": keepalive\n\n",
    b"event: ping\ndata: {\"choices\": []}\n\n",
])
def test_thinking_and_empty_deltas_are_quiet(event):
    assert rv.event_kind(event) == "quiet"


@pytest.mark.parametrize("event", [
    _chunk({"content": "It prints"}),
    _chunk({}, finish="stop"),
    _chunk({}, usage={"prompt_tokens": 3}),
    b'data: {"error": {"message": "x"}}\n\n',
    b"data: [DONE]\n\n",
    b'{"choices": []}',
])
def test_answer_text_a_finish_usage_and_unknown_bytes_are_held(event):
    assert rv.event_kind(event) == "held"


def test_a_tool_call_delta_marks_a_step_even_with_text_beside_it():
    tc = [{"index": 0, "id": "c", "type": "function",
           "function": {"name": "bash", "arguments": ""}}]
    assert rv.event_kind(_chunk({"tool_calls": tc})) == "tool"
    assert rv.event_kind(_chunk({"content": "Running it.", "tool_calls": tc})) == "tool"
    assert rv.event_kind(_chunk({"tool_calls": tc}, finish="tool_calls")) == "tool"


# ---- the rater ----------------------------------------------------------------------------------

def _decision(name, p, mass=0.99):
    return {"object": "structured_decision",
            "answers": {name: {"type": "noul", "noul": p,
                               "probabilities": {"yes": p, "no": 1 - p}, "confidence": 0.9}},
            "diagnostics": {name: {"label_mass": mass, "argmax_is_label": True}}}


def _rater(reply, seen=None):
    def post(url, body, timeout):
        if seen is not None:
            seen.append((url, body))
        if isinstance(reply, BaseException):
            raise reply
        return reply(body) if callable(reply) else reply
    return rv.Rater("http://127.0.0.1:8000/v1", MODEL, NO_THINK, post=post)


def test_the_rating_request_is_one_noul_question_with_thinking_off():
    seen = []
    _rater((200, _decision("solved", 0.8)), seen).rate("solved", {"task": "t", "answer": "a"})
    (url, body), = seen
    assert url == "http://127.0.0.1:8000/v1/systemone"
    assert body["model"] == MODEL
    assert body["state"] == {"task": "t", "answer": "a"}
    assert body["questions"] == {"solved": rv.QUESTIONS["solved"]}
    assert body["questions"]["solved"]["type"] == "noul"
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


def test_the_solved_question_asks_about_correctness_with_the_tool_results_as_evidence():
    """The measured wording (V1 in benchmarks/switchyard_glq_code/rate_variants.py).

    The earlier question ("did the agent fully complete the task ... so that the user needs
    nothing more?") rated every correct hello.py answer below 0.3 on Arete-27B GLQ 4 bpw: 5/9
    labelled answers right at 0.5. This one gets 7/9, and clef-flash GLQ 4 bpw 8/9, with 12/12
    and 11/12 on 12 held-out answers (RTX PRO 6000, vLLM 0.33, 2026-12-04). A change to the
    wording needs a re-run of rate_variants.py, not just this test.
    """
    q = rv.QUESTIONS["solved"]
    assert q["type"] == "noul"
    assert q["instructions"].endswith(
        "Judge the final answer: is it correct, and does it do what the task asked? Use the tool "
        "results as evidence. A short answer is fine when it is correct.")
    assert q["criteria"] == {"true": "the answer is correct and the task is done"}
    assert "fully" not in q["instructions"] and "nothing more" not in q["instructions"]


def test_a_top_level_thinking_switch_is_merged_as_it_is():
    seen = []
    r = rv.Rater("http://h/v1", MODEL, {"reasoning_effort": "none"},
                 post=lambda u, b, t: seen.append(b) or (200, _decision("stuck", 0.1)))
    r.rate("stuck", {"task": "t"})
    assert seen[0]["reasoning_effort"] == "none"


def test_a_good_rating_carries_p_yes_and_label_mass():
    got = _rater((200, _decision("solved", 0.8, 0.97))).rate("solved", {"task": "t"})
    assert got.p == pytest.approx(0.8) and got.label_mass == pytest.approx(0.97)
    assert got.ms >= 0


@pytest.mark.parametrize("reply", [
    (404, {"detail": "Not Found"}),
    (200, _decision("solved", 0.8, mass=0.2)),          # the first token was not a label
    (200, {"answers": {}}),
    (200, {"answers": {"solved": {"probabilities": {"yes": "high"}}}}),
    (200, _decision("solved", 1.7)),
    OSError("connection refused"),
])
def test_an_unusable_rating_is_none(reply):
    assert _rater(reply).rate("solved", {"task": "t"}) is None


def test_the_probe_passes_on_an_obvious_question():
    ok, detail = _rater(lambda body: (200, _decision(next(iter(body["questions"])), 0.97))).probe()
    assert ok, detail


@pytest.mark.parametrize("reply,needle", [
    ((404, {"detail": "Not Found"}), "404"),
    (lambda body: (200, _decision(next(iter(body["questions"])), 0.9, mass=0.1)), "label"),
    (lambda body: (200, _decision(next(iter(body["questions"])), 0.1)), "0.10"),
    (OSError("connection refused"), "connection refused"),
])
def test_the_probe_explains_a_failure(reply, needle):
    ok, detail = _rater(reply).probe()
    assert not ok and needle in detail


# ---- the policy -------------------------------------------------------------------------------

class FakeRater:
    """Scripted P(yes) per question; None is an unavailable rating."""

    def __init__(self, solved=(), stuck=()):
        self.queue = {"solved": list(solved), "stuck": list(stuck)}
        self.calls = []

    def rate(self, name, state):
        self.calls.append((name, state))
        q = self.queue[name]
        p = q.pop(0) if q else None
        return None if p is None else rv.Rating(p=p, label_mass=0.99, ms=4.0)


def _policy(rater, threshold=0.5):
    log = []
    return rv.ReviewPolicy(rater, threshold, log=log.append), log


ANSWER = rv.Turn(finish_reason="stop", content="It prints 63.")
TOOLS = rv.Turn(finish_reason="tool_calls", tool_calls=True)


def test_a_new_task_goes_to_the_local_model_first():
    pol, _ = _policy(FakeRater())
    assert pol.before("s", [SYSTEM, user()]) == ("local", None)


def test_a_tool_step_is_relayed_without_a_rating():
    r = FakeRater()
    pol, _ = _policy(r)
    assert pol.after_local("s", [SYSTEM, user()], TOOLS) == ("relay", None)
    assert r.calls == []


def test_a_final_answer_rated_likely_solved_is_kept():
    r = FakeRater(solved=[0.9])
    pol, log = _policy(r)
    msgs = [SYSTEM, user(), call(0), result(0)]
    assert pol.after_local("s", msgs, ANSWER) == ("relay", None)
    (name, state), = r.calls
    assert name == "solved" and state["answer"] == "It prints 63."
    assert log[-1]["question"] == "solved" and log[-1]["decision"] == "relay"


def test_an_answer_rated_at_the_threshold_is_kept():
    pol, _ = _policy(FakeRater(solved=[0.5]), threshold=0.5)
    assert pol.after_local("s", [user()], ANSWER)[0] == "relay"


def test_an_answer_rated_probably_wrong_goes_to_the_capable_model_for_the_rest_of_the_turn():
    pol, _ = _policy(FakeRater(solved=[0.2]))
    msgs = [SYSTEM, user(), call(0), result(0)]
    assert pol.after_local("s", msgs, ANSWER) == ("escalate", "unsolved")
    # capable's tool steps come back with the same user message: still capable, no new rating
    assert pol.before("s", [*msgs, call(1), result(1)]) == ("capable", "latched")
    # the next user message starts on the local model again
    assert pol.before("s", [*msgs, {"role": "assistant", "content": "63"},
                            user("thanks, now add a test")]) == ("local", None)


def test_an_unavailable_rating_keeps_the_free_answer():
    """A broken rater must never bill OpenRouter."""
    pol, log = _policy(FakeRater(solved=[None]))
    assert pol.after_local("s", [user()], ANSWER) == ("relay", "unrated")
    assert log[-1]["decision"] == "relay" and log[-1]["p"] is None


@pytest.mark.parametrize("turn,reason", [(rv.Turn(finish_reason="length", content="half"),
                                          "length"),
                                         (rv.Turn(error="HTTP 500"), "local_error")])
def test_a_cut_off_or_failed_local_turn_escalates_without_a_rating(turn, reason):
    r = FakeRater()
    pol, _ = _policy(r)
    assert pol.after_local("s", [user()], turn) == ("escalate", reason)
    assert r.calls == []


def test_the_third_identical_tool_call_goes_to_the_capable_model_unasked():
    r = FakeRater()
    pol, _ = _policy(r)
    assert pol.before("s", [user(), *steps(2, same=True)]) == ("local", None)
    assert pol.before("s", [user(), *steps(3, same=True)]) == ("capable", "repeat")
    assert r.calls == []


def test_different_arguments_are_not_a_repeat():
    pol, _ = _policy(FakeRater())
    assert pol.before("s", [user(), *steps(5)]) == ("local", None)


def test_stuck_needs_two_yes_ratings_in_a_row_and_is_asked_every_few_steps():
    r = FakeRater(stuck=[0.9, 0.9])
    pol, _ = _policy(r)
    for n in range(1, rv.STUCK_FROM):
        assert pol.before("s", [user(), *steps(n)]) == ("local", None)
    assert r.calls == []
    assert pol.before("s", [user(), *steps(rv.STUCK_FROM)]) == ("local", None)
    for n in range(rv.STUCK_FROM + 1, rv.STUCK_FROM + rv.STUCK_EVERY):
        assert pol.before("s", [user(), *steps(n)]) == ("local", None)
    assert [c[0] for c in r.calls] == ["stuck"]
    assert pol.before("s", [user(), *steps(rv.STUCK_FROM + rv.STUCK_EVERY)]) == (
        "capable", "stuck")
    assert "answer" not in r.calls[-1][1]


def test_a_no_between_two_yes_ratings_resets_the_streak():
    pol, _ = _policy(FakeRater(stuck=[0.9, 0.1, 0.9]))
    for k in range(3):
        n = rv.STUCK_FROM + k * rv.STUCK_EVERY
        assert pol.before("s", [user(), *steps(n)]) == ("local", None)


def test_an_unavailable_stuck_rating_keeps_the_streak():
    pol, _ = _policy(FakeRater(stuck=[0.9, None, 0.9]))
    assert pol.before("s", [user(), *steps(rv.STUCK_FROM)])[0] == "local"
    assert pol.before("s", [user(), *steps(rv.STUCK_FROM + rv.STUCK_EVERY)])[0] == "local"
    assert pol.before("s", [user(), *steps(rv.STUCK_FROM + 2 * rv.STUCK_EVERY)]) == (
        "capable", "stuck")


def test_sessions_are_kept_apart():
    pol, _ = _policy(FakeRater(solved=[0.1]))
    msgs = [user(), call(0), result(0)]
    pol.after_local("a", msgs, ANSWER)
    assert pol.before("a", [*msgs, call(1), result(1)])[0] == "capable"
    assert pol.before("b", [*msgs, call(1), result(1)])[0] == "local"


def test_the_log_holds_numbers_and_never_the_transcript():
    pol, log = _policy(FakeRater(solved=[0.2], stuck=[0.9]))
    msgs = [SYSTEM, user(), *steps(rv.STUCK_FROM)]
    pol.before("sess-1", msgs)
    pol.after_local("sess-1", msgs, ANSWER)
    blob = json.dumps(log)
    for secret in (TASK, "It prints 63.", "SECRET-SYSTEM-PROMPT", "out 3"):
        assert secret not in blob
    assert {"session", "step", "question", "p", "label_mass", "ms", "threshold", "decision",
            "reason"} <= set(log[-1])
    assert log[-1]["session"] == "sess-1" and log[-1]["threshold"] == 0.5


def test_the_summary_counts_what_happened():
    pol, _ = _policy(FakeRater(solved=[0.9, 0.1, None]))
    pol.after_local("s", [user("a")], ANSWER)
    pol.after_local("s", [user("b")], ANSWER)
    pol.after_local("s", [user("c")], ANSWER)
    pol.before("t", [user(), *steps(3, same=True)])
    assert pol.summary() == ("switchyard review: 3 answers rated: 1 kept, 1 sent to capable, "
                             "1 unrated (kept); 1 turn sent to capable as stuck")


def test_the_summary_says_when_nothing_was_rated():
    pol, _ = _policy(FakeRater())
    assert pol.summary() == "switchyard review: no answers were rated"


# ---- the proxy, on real sockets ---------------------------------------------------------------

class _Upstream:
    """A fake Switchyard (routes `local`, `capable`) and vLLM `/v1/systemone` on one port."""

    def __init__(self):
        self.replies = {"local": [], "capable": []}
        self.systemone = []
        self.seen = []
        self.delay = {}                 # route -> seconds before replying
        self.silent = {}                # route -> seconds of silence after the headers (prefill)
        self.pause = {}                 # route -> (n, Event): write n bytes, wait, write the rest
        self.hold = None                # route that streams a chunk, then keeps writing slowly
        self.dropped = threading.Event()   # set when the proxy closed a held connection
        up = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/v1/systemone":
                    up.seen.append(("systemone", body, dict(self.headers)))
                    name = next(iter(body["questions"]))
                    p = up.systemone.pop(0)
                    data = json.dumps(_decision(name, p)).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                up.seen.append((body["model"], body, dict(self.headers)))
                if body["model"] == up.hold:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    try:
                        for _ in range(200):              # up to 10 s of a turn in progress
                            self.wfile.write(b'data: {"choices": [{"index": 0, "delta": '
                                             b'{"reasoning_content": "hmm"}}]}\n\n')
                            self.wfile.flush()
                            time.sleep(0.05)
                    except (BrokenPipeError, ConnectionResetError):
                        up.dropped.set()
                    return
                if body["model"] in up.pause:
                    n, go = up.pause[body["model"]]
                    data = up.replies[body["model"]].pop(0)[1]
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.wfile.write(data[:n])
                    self.wfile.flush()
                    go.wait(5)
                    self.wfile.write(data[n:])
                    return
                if body["model"] in up.silent:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    time.sleep(up.silent[body["model"]])
                    try:
                        self.wfile.write(up.replies[body["model"]].pop(0)[1])
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        up.dropped.set()
                    return
                time.sleep(up.delay.get(body["model"], 0))
                status, data = up.replies[body["model"]].pop(0)
                self.send_response(status)
                self.send_header("Content-Type", "text/event-stream" if status == 200
                                 else "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def routes(self):
        return [s[0] for s in self.seen]

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def live(tmp_path):
    up = _Upstream()
    rater = rv.Rater(up.url + "/v1", MODEL, NO_THINK)
    log = []
    policy = rv.ReviewPolicy(rater, 0.5, log=log.append)
    proxy = rv.ReviewProxy(router_url=up.url, policy=policy)
    proxy.start()
    yield proxy, up, log
    proxy.stop()
    up.close()


def _ask(proxy, messages, session="sess-1"):
    body = json.dumps({"model": "switchyard", "stream": True, "messages": messages,
                       "stream_options": {"include_usage": True}}).encode()
    req = urllib.request.Request(proxy.base_url + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json",
                                          "x-session-id": session})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def test_a_local_tool_step_reaches_pi_byte_for_byte_unrated(live):
    proxy, up, _ = live
    up.replies["local"].append((200, tool_sse()))
    status, data = _ask(proxy, [SYSTEM, user()])
    assert status == 200 and data == tool_sse()
    assert up.routes() == ["local"]
    _model, body, headers = up.seen[0]
    assert body["messages"] == [SYSTEM, user()] and body["stream"] is True
    assert headers.get("x-session-id") == "sess-1"


def test_a_kept_answer_reaches_pi_byte_for_byte_after_one_rating(live):
    proxy, up, log = live
    up.replies["local"].append((200, answer_sse()))
    up.systemone.append(0.9)
    status, data = _ask(proxy, [SYSTEM, user(), call(0), result(0)])
    assert status == 200 and data == answer_sse()
    assert up.routes() == ["local", "systemone"]
    rating = up.seen[1][1]
    assert rating["model"] == MODEL and rating["state"]["answer"] == "It prints 63."
    assert rating["chat_template_kwargs"] == {"enable_thinking": False}
    assert log[-1]["decision"] == "relay"


def _events(raw):
    return [e + b"\n\n" for e in raw.split(b"\n\n") if e]


def test_an_answer_rated_wrong_is_answered_again_by_the_capable_model(live):
    """pi has already seen the local model think (that streamed live); it never sees the
    rejected answer text, and the capable model's answer follows in full."""
    proxy, up, log = live
    msgs = [SYSTEM, user(), call(0), result(0)]
    local = answer_sse("It prints 42.")
    up.replies["local"].append((200, local))
    up.systemone.append(0.1)
    capable = answer_sse("It prints 63, from print(7 * 9).")
    up.replies["capable"].append((200, capable))
    status, data = _ask(proxy, msgs)
    assert status == 200
    assert data == _events(local)[0] + capable          # local thinking, then capable's turn
    assert b"42" not in data
    assert up.routes() == ["local", "systemone", "capable"]
    assert up.seen[2][1]["messages"] == msgs
    assert log[-1]["decision"] == "escalate" and log[-1]["reason"] == "unsolved"


def test_after_an_escalation_the_turn_stays_with_the_capable_model(live):
    proxy, up, _ = live
    msgs = [SYSTEM, user(), call(0), result(0)]
    up.replies["local"].append((200, answer_sse()))
    up.systemone.append(0.1)
    up.replies["capable"] += [(200, tool_sse()), (200, answer_sse())]
    _ask(proxy, msgs)
    _ask(proxy, [*msgs, call(1), result(1)])
    assert up.routes() == ["local", "systemone", "capable", "capable"]


def test_a_failing_local_model_hands_the_turn_on(live):
    proxy, up, _ = live
    up.replies["local"].append((500, b'{"error": "engine down"}'))
    up.replies["capable"].append((200, answer_sse()))
    status, data = _ask(proxy, [SYSTEM, user()])
    assert status == 200 and data == answer_sse()
    assert up.routes() == ["local", "capable"]


def test_a_capable_error_after_the_stream_began_is_an_sse_error_event(live):
    """pi's headers went out before the local turn; an error from the capable route then
    reaches pi the way an OpenAI stream reports one, which pi's SDK raises."""
    proxy, up, log = live
    up.replies["local"].append((500, b'{"error": "engine down"}'))
    up.replies["capable"].append((402, b'{"error": {"message": "insufficient credits"}}'))
    status, data = _ask(proxy, [SYSTEM, user()])
    assert status == 200
    (event,) = [e for e in _events(data) if e.startswith(b"data:")]
    err = json.loads(event[5:])["error"]
    assert "insufficient credits" in err["message"] and err["code"] == 402
    assert log[-1]["reason"] == "local_error" and log[-1]["error"] == "http_500"


def test_a_capable_error_on_a_latched_turn_keeps_its_status(live):
    proxy, up, _ = live
    msgs = [SYSTEM, user(), *steps(3, same=True)]                 # the repeat rule: capable
    up.replies["capable"].append((402, b'{"error": {"message": "insufficient credits"}}'))
    status, data = _ask(proxy, msgs)
    assert status == 402 and b"insufficient credits" in data
    assert up.routes() == ["capable"]


def test_a_slow_local_turn_gets_headers_at_once_and_keepalives_meanwhile(tmp_path):
    """pi's HTTP client gives up when no response headers arrive within 300 s, and a model
    thinking through a hard task takes longer than that (the SAT arm, 2026-12-03)."""
    up = _Upstream()
    up.delay["local"] = 0.6
    up.replies["local"].append((200, answer_sse()))
    up.systemone.append(0.9)
    proxy = rv.ReviewProxy(router_url=up.url, policy=rv.ReviewPolicy(
        rv.Rater(up.url + "/v1", MODEL, NO_THINK), 0.5), keepalive=0.05)
    proxy.start()
    try:
        host, port = proxy.base_url.removeprefix("http://").split(":")
        conn = http.client.HTTPConnection(host, int(port), timeout=10)
        t0 = time.monotonic()
        conn.request("POST", "/v1/chat/completions", body=json.dumps(
            {"model": "switchyard", "stream": True, "messages": [user()]}),
            headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        assert time.monotonic() - t0 < 0.4, "headers waited for the local turn"
        assert resp.status == 200 and resp.getheader("Content-Type") == "text/event-stream"
        data = resp.read()
        conn.close()
    finally:
        proxy.stop()
        up.close()
    events = _events(data)
    assert events[0] == b": keepalive\n\n"
    assert b"".join(e for e in events if not e.startswith(b":")) == answer_sse()


def test_reasoning_streams_live_and_pi_leaving_stops_the_local_call(tmp_path):
    """The local model's thinking reaches pi as it is written. When pi goes away mid-turn the
    proxy closes the upstream call (so vLLM can drop the generation), and never escalates."""
    up = _Upstream()
    up.hold = "local"
    log = []
    proxy = rv.ReviewProxy(router_url=up.url, policy=rv.ReviewPolicy(
        rv.Rater(up.url + "/v1", MODEL, NO_THINK), 0.5, log=log.append), keepalive=0.05)
    proxy.start()
    try:
        host, port = proxy.base_url.removeprefix("http://").split(":")
        sock = socket.create_connection((host, int(port)), timeout=5)
        body = json.dumps({"model": "switchyard", "stream": True, "messages": [user()]})
        sock.sendall((f"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
                      f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
                      f"{body}").encode())
        got = b""
        deadline = time.monotonic() + 3
        while b"reasoning_content" not in got and time.monotonic() < deadline:
            got += sock.recv(65536)
        assert b"reasoning_content" in got, got
        sock.close()
        assert up.dropped.wait(5), "the proxy kept the local call open after pi left"
        for _ in range(100):
            if log:
                break
            time.sleep(0.05)
    finally:
        proxy.stop()
        up.close()
    assert up.routes() == ["local"]
    assert [(r["decision"], r["reason"]) for r in log] == [("dropped", "client_gone")]


def test_pi_leaving_during_a_silent_prefill_is_noticed_by_the_keepalive(tmp_path):
    """A long prompt's prefill sends no bytes, so the proxy sits in a read. The keepalive is
    what finds pi gone; it must also unblock that read instead of waiting out the prefill."""
    up = _Upstream()
    up.silent["local"] = 4.0
    up.replies["local"].append((200, answer_sse()))
    log = []
    proxy = rv.ReviewProxy(router_url=up.url, policy=rv.ReviewPolicy(
        rv.Rater(up.url + "/v1", MODEL, NO_THINK), 0.5, log=log.append), keepalive=0.05)
    proxy.start()
    try:
        host, port = proxy.base_url.removeprefix("http://").split(":")
        sock = socket.create_connection((host, int(port)), timeout=5)
        body = json.dumps({"model": "switchyard", "stream": True, "messages": [user()]})
        sock.sendall((f"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
                      f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
                      f"{body}").encode())
        assert b"keepalive" in sock.recv(65536) + sock.recv(65536)
        sock.close()
        t0 = time.monotonic()
        while not log and time.monotonic() - t0 < 3:
            time.sleep(0.02)
        waited = time.monotonic() - t0
    finally:
        proxy.stop()
        up.close()
    assert [(r["decision"], r["reason"]) for r in log] == [("dropped", "client_gone")]
    assert waited < 1.5, f"the proxy waited {waited:.1f} s for a prefill pi no longer wants"
    assert up.routes() == ["local"]


def test_a_tool_call_reaches_pi_while_the_step_is_still_being_written(live):
    """pi shows a tool call (a file being written, a command) as the model writes it, before
    the step is finished: the tool step is not held for the end of the turn."""
    proxy, up, _ = live
    raw = tool_sse()
    first = rv.split_events(raw)[0][0]                               # the tool-call delta
    go = threading.Event()
    up.pause["local"] = (len(first), go)
    up.replies["local"].append((200, raw))
    host, port = proxy.base_url.removeprefix("http://").split(":")
    conn = http.client.HTTPConnection(host, int(port), timeout=10)
    try:
        conn.request("POST", "/v1/chat/completions", body=json.dumps(
            {"model": "switchyard", "stream": True, "messages": [user()]}),
            headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        got, deadline = b"", time.monotonic() + 2
        while first not in got and time.monotonic() < deadline:
            got += resp.read1(65536)
        early = first in got and time.monotonic() < deadline    # not after the 5 s pause
        go.set()
        got += resp.read()
    finally:
        go.set()
        conn.close()
    assert early, "the tool call was held until the step ended"
    assert got == raw


def test_a_tool_step_streams_through_once_its_tool_call_starts(live):
    """Text before a tool call is held only until the tool call shows the turn is a step."""
    proxy, up, _ = live
    lead = sse({"choices": [{"index": 0, "delta": {"content": "Let me look."},
                             "finish_reason": None}]})
    raw = lead[:-len(b"data: [DONE]\n\n")] + tool_sse()
    up.replies["local"].append((200, raw))
    status, data = _ask(proxy, [user()])
    assert status == 200 and data == raw
    assert up.routes() == ["local"]


def test_a_non_streamed_request_is_answered_whole(live):
    proxy, up, _ = live
    done = json.dumps({"choices": [{"message": {"role": "assistant", "content": "63"},
                                    "finish_reason": "stop"}]}).encode()
    up.replies["local"].append((200, done))
    up.systemone.append(0.9)
    body = json.dumps({"model": "switchyard", "messages": [user()]}).encode()
    req = urllib.request.Request(proxy.base_url + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        assert r.status == 200 and r.read() == done
        assert r.getheader("Content-Length") == str(len(done))


def test_health_answers_and_unknown_paths_do_not(live):
    proxy, _up, _ = live
    with urllib.request.urlopen(proxy.base_url + "/health", timeout=5) as r:
        assert r.status == 200
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(proxy.base_url + "/v1/nothing", timeout=5)
    exc.value.close()
    assert exc.value.code == 404


def test_the_proxy_prints_nothing_per_request(live, capsys):
    """pi owns the terminal; an access-log line per request would draw over it."""
    proxy, up, _ = live
    up.replies["local"].append((200, tool_sse()))
    _ask(proxy, [user()])
    assert capsys.readouterr().err == ""


def test_the_proxy_binds_loopback_on_a_free_port_and_frees_it_on_stop(tmp_path):
    pol = rv.ReviewPolicy(FakeRater(), 0.5)
    proxy = rv.ReviewProxy(router_url="http://127.0.0.1:9", policy=pol)
    host, port = proxy.base_url.removeprefix("http://").split(":")
    assert host == "127.0.0.1" and int(port) > 0
    proxy.start()
    with socket.create_connection(("127.0.0.1", int(port)), timeout=2):
        pass
    proxy.stop()
    proxy.stop()                                      # idempotent
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", int(port)), timeout=1).close()


def test_a_proxy_that_never_started_still_closes_its_socket():
    proxy = rv.ReviewProxy(router_url="http://127.0.0.1:9",
                           policy=rv.ReviewPolicy(FakeRater(), 0.5))
    port = int(proxy.base_url.rsplit(":", 1)[1])
    proxy.stop()
    with socket.socket() as s:
        s.bind(("127.0.0.1", port))                   # free again


def test_the_review_log_lives_under_glq_home(monkeypatch, tmp_path):
    monkeypatch.setenv("GLQ_HOME", str(tmp_path))
    assert rv.log_path() == tmp_path / "switchyard" / "review.jsonl"


def test_the_jsonl_log_appends_one_record_per_decision(tmp_path):
    path = tmp_path / "sw" / "review.jsonl"
    write = rv.jsonl_log(path)
    write({"a": 1})
    write({"b": 2})
    assert [json.loads(x) for x in path.read_text().splitlines()] == [{"a": 1}, {"b": 2}]
