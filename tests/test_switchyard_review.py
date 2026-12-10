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
#: pi offers its tools on every agent turn; its summary requests (compaction) carry none.
PI_TOOLS = [{"type": "function", "function": {
    "name": "read", "description": "Read a file",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]
#: pi's compaction request: its own system prompt, and one user message holding the
#: conversation as text (pi-coding-agent dist/core/compaction/compaction.js).
SUMMARY_SYSTEM = {"role": "system", "content": "You summarize conversations."}
COMPACTION = ("<conversation>\n[User]: Let the capable model review the code.\n\n"
              "[Assistant]: Reviewed it.\n</conversation>\n\nSummarize the conversation above.")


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

    def __init__(self, solved=(), stuck=(), asked=()):
        self.queue = {"solved": list(solved), "stuck": list(stuck), "asked": list(asked)}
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
    pol, log = _policy(FakeRater(solved=[0.2], stuck=[0.9], asked=[0.1]))
    msgs = [SYSTEM, user(), *steps(rv.STUCK_FROM)]
    pol.before("sess-1", [SYSTEM, user()])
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


# ---- asking for the capable model -------------------------------------------------------------
#
# Each message the user sends is rated first: does it ask for the capable model? A yes sends
# the whole turn there, as a stuck turn goes; anything else, a failed rating included, keeps it
# local.

ASK = "Let the capable model review the code."


def test_each_new_message_is_rated_for_whether_it_asks_for_the_capable_model():
    r = FakeRater(asked=[0.1])
    pol, log = _policy(r)
    assert pol.before("s", [SYSTEM, user()]) == ("local", None)
    assert [name for name, _ in r.calls] == ["asked"]
    assert (log[-1]["question"], log[-1]["decision"]) == ("asked", "local")
    assert log[-1]["p"] == 0.1 and log[-1]["threshold"] == rv.ASKED_P


def test_a_message_asking_for_the_capable_model_sends_the_whole_turn_there():
    r = FakeRater(asked=[0.9])
    pol, log = _policy(r)
    msgs = [SYSTEM, user("write hello.py"), {"role": "assistant", "content": "done"}, user(ASK)]
    assert pol.before("s", msgs) == ("capable", "asked")
    assert (log[-1]["decision"], log[-1]["reason"]) == ("capable", "asked")
    # the capable model's tool steps come back with the same message: no new rating
    assert pol.before("s", [*msgs, call(0), result(0)]) == ("capable", "latched")
    assert len(r.calls) == 1
    # the next message starts on the local model again, once it is rated
    assert pol.before("s", [*msgs, call(0), result(0), {"role": "assistant", "content": "ok"},
                            user("thanks, now add a test")]) == ("local", None)
    assert len(r.calls) == 2


def test_a_message_rated_at_the_bar_is_sent_on():
    pol, _ = _policy(FakeRater(asked=[rv.ASKED_P]))
    assert pol.before("s", [user(ASK)]) == ("capable", "asked")


def test_an_unavailable_request_rating_keeps_the_turn_local():
    """A broken rater must never bill OpenRouter."""
    pol, log = _policy(FakeRater(asked=[None]))
    assert pol.before("s", [user(ASK)]) == ("local", None)
    assert (log[-1]["question"], log[-1]["reason"], log[-1]["p"]) == ("asked", "unrated", None)


def test_only_a_message_the_user_wrote_is_rated_as_a_request():
    r = FakeRater()
    pol, _ = _policy(r)
    pol.before("s", [user(ASK), call(0), result(0)])                           # mid-turn
    pol.before("s", [user(ASK), call(0), result(0),
                     user(rv._IMAGE_FOLLOWUP + " [image]")])                   # pi's follow-up
    assert r.calls == []


def test_a_request_without_tools_is_not_rated_as_a_message_of_the_user_s():
    """pi's compaction and branch summaries are one user message holding the conversation as
    text, sent with no tools. Rated, the old ask quoted inside reads as a new one: clef-flash
    GLQ 4 bpw rated this shape 0.76 and Arete 3 bpw 0.50 (results_rate_requests/, 2026-12-10)."""
    r = FakeRater(asked=[0.99])
    pol, _ = _policy(r)
    assert pol.before("s", [SUMMARY_SYSTEM, user(COMPACTION)], tools=False) == ("local", None)
    assert r.calls == []
    assert pol.before("s", [SYSTEM, user(ASK)], tools=True) == ("capable", "asked")


def test_the_request_rating_sees_the_newest_message_and_nothing_else():
    r = FakeRater(asked=[0.1])
    pol, _ = _policy(r)
    long_ask = ASK + " " + "x" * (rv.TASK_CHARS * 2)
    pol.before("s", [SYSTEM, user(TASK), {"role": "assistant", "content": "It prints 63."},
                     user(long_ask)])
    ((name, state),) = r.calls
    assert name == "asked" and set(state) == {"message"}
    assert state["message"].startswith(ASK) and len(state["message"]) <= rv.TASK_CHARS
    assert TASK not in json.dumps(state) and "SECRET-SYSTEM-PROMPT" not in json.dumps(state)


def test_the_request_question_names_the_capable_model_and_reads_the_message():
    q = rv.QUESTIONS["asked"]
    assert q["type"] == "noul"
    assert "capable model" in q["instructions"] and "message" in q["instructions"]
    assert set(q["criteria"]) == {"true"}


def test_the_summary_counts_turns_sent_on_request():
    pol, _ = _policy(FakeRater(asked=[0.9, 0.95]))
    pol.before("s", [user(ASK)])
    pol.before("t", [user(ASK)])
    assert pol.summary() == ("switchyard review: no answers were rated; 2 turns sent to "
                             "capable on request")


# ---- the proxy, on real sockets ---------------------------------------------------------------

class _Upstream:
    """A fake Switchyard (routes `local`, `capable`) and vLLM `/v1/systemone` on one port.

    The `asked` question (does the user's message ask for the capable model?) comes before every
    new turn, so it has its own queue, `asked`, answered 0.0 when empty, and `routes()` leaves it
    out: the other tests count the routes and the answer ratings. `order()` shows everything."""

    def __init__(self):
        self.replies = {"local": [], "capable": []}
        self.systemone = []
        self.asked = []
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
                    name = next(iter(body["questions"]))
                    if name == "asked":
                        up.seen.append(("asked", body, dict(self.headers)))
                        p = up.asked.pop(0) if up.asked else 0.0
                    else:
                        up.seen.append(("systemone", body, dict(self.headers)))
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
        return [s[0] for s in self.seen if s[0] != "asked"]

    def order(self):
        return [s[0] for s in self.seen]

    def sent(self, route):
        """`(body, headers)` of each request that reached `route`, in order."""
        return [(body, headers) for name, body, headers in self.seen if name == route]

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


def _ask(proxy, messages, session="sess-1", **fields):
    """pi's request, with pi's tools; `fields` are more body fields, such as its thinking
    switches. A field given as None is left out (`tools=None`: a summary request)."""
    doc = {"model": "switchyard", "stream": True, "messages": messages, "tools": PI_TOOLS,
           "stream_options": {"include_usage": True}, **fields}
    body = json.dumps({k: v for k, v in doc.items() if v is not None}).encode()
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
    ((body, headers),) = up.sent("local")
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


def test_a_message_asking_for_the_capable_model_is_answered_by_it_without_a_local_call(live):
    proxy, up, log = live
    up.asked.append(0.93)
    up.replies["capable"].append((200, answer_sse("Reviewed: two issues found.")))
    msgs = [SYSTEM, user("write hello.py"), {"role": "assistant", "content": "done"}, user(ASK)]
    status, data = _ask(proxy, msgs)
    assert status == 200 and data == answer_sse("Reviewed: two issues found.")
    assert up.order() == ["asked", "capable"]
    rating, capable = up.seen[0][1], up.seen[1][1]
    assert rating["state"] == {"message": ASK} and rating["model"] == MODEL
    assert rating["chat_template_kwargs"] == {"enable_thinking": False}
    assert capable["messages"] == msgs                    # the whole conversation, unchanged
    assert (log[-1]["decision"], log[-1]["reason"]) == ("capable", "asked")


def test_pi_s_compaction_request_reaches_the_local_model_unrated(live):
    proxy, up, _ = live
    up.asked.append(0.99)                      # would send it on, if it were asked
    up.replies["local"].append((200, answer_sse("Summary: the code was reviewed.")))
    up.systemone.append(0.9)
    _ask(proxy, [SUMMARY_SYSTEM, user(COMPACTION)], tools=None)
    assert up.order() == ["local", "systemone"]


def test_a_new_message_is_rated_before_the_local_model_starts(live):
    proxy, up, _ = live
    up.replies["local"].append((200, tool_sse()))
    up.replies["local"].append((200, tool_sse("read", '{"path": "a.py"}')))
    _ask(proxy, [SYSTEM, user()])
    _ask(proxy, [SYSTEM, user(), call(0), result(0)])      # the next step: not rated again
    assert up.order() == ["asked", "local", "local"]


def _was_dropped(log):
    return any(r["decision"] == "dropped" for r in log)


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
        body = json.dumps({"model": "switchyard", "stream": True, "messages": [user()],
                           "tools": PI_TOOLS})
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
            if _was_dropped(log):
                break
            time.sleep(0.05)
    finally:
        proxy.stop()
        up.close()
    assert up.order() == ["asked", "local"]
    assert [(r["question"], r["decision"], r["reason"]) for r in log] == [
        ("asked", "local", None), (None, "dropped", "client_gone")]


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
        body = json.dumps({"model": "switchyard", "stream": True, "messages": [user()],
                           "tools": PI_TOOLS})
        sock.sendall((f"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
                      f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
                      f"{body}").encode())
        assert b"keepalive" in sock.recv(65536) + sock.recv(65536)
        sock.close()
        t0 = time.monotonic()
        while not _was_dropped(log) and time.monotonic() - t0 < 3:
            time.sleep(0.02)
        waited = time.monotonic() - t0
    finally:
        proxy.stop()
        up.close()
    assert [(r["question"], r["decision"], r["reason"]) for r in log] == [
        ("asked", "local", None), (None, "dropped", "client_gone")]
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


# ---- pi's thinking level, per tier ------------------------------------------------------------
#
# pi sends its level in the served family's own fields (`tooling.pi_model_fields`): for Arete,
# the chat template's switches. The local route takes them as sent. The capable route is a
# hosted model on OpenRouter, so the proxy turns the level into OpenRouter's `reasoning` field,
# at an effort that model lists in OpenRouter's catalog.

#: OpenRouter's catalog block for deepseek/deepseek-v4.1-flash-1017, as read on 2026-12-10.
DEEPSEEK = {"mandatory": False, "default_enabled": True,
            "supported_efforts": ["max", "high", "low", "none"], "default_effort": "high"}


def pi_thinking(level):
    """What pi sends at `level` for Arete's entry: `enable_thinking`, `preserve_thinking`, and
    `reasoning_effort` except at off (`tooling._QWEN38_27B.pi_thinking`)."""
    kw = {"enable_thinking": level != "off", "preserve_thinking": True}
    if level != "off":
        kw["reasoning_effort"] = level
    return {"chat_template_kwargs": kw}


def pi_body(level=None):
    body = {"model": "switchyard", "stream": True, "messages": [SYSTEM, user()],
            "tools": [{"type": "function", "function": {"name": "read"}}]}
    return {**body, **pi_thinking(level)} if level else body


@pytest.mark.parametrize("level,effort", [("off", "none"), ("low", "low"), ("medium", "high"),
                                          ("xhigh", "max")])
def test_pi_s_level_becomes_the_nearest_effort_the_capable_model_lists_ties_going_up(level,
                                                                                      effort):
    """deepseek lists none / low / high / max. medium sits between low and high, and xhigh
    between high and max: a tie goes to the higher effort (the user's choice, 2026-12-10)."""
    body = pi_body(level)
    out = rv.capable_body(body, DEEPSEEK)
    assert out["reasoning"] == {"effort": effort}
    assert "chat_template_kwargs" not in out
    rest = {k: v for k, v in body.items() if k != "chat_template_kwargs"}
    assert {k: v for k, v in out.items() if k != "reasoning"} == rest


def test_the_request_pi_sent_is_not_changed_in_place():
    body = pi_body("low")
    before = json.loads(json.dumps(body))
    rv.capable_body(body, DEEPSEEK)
    assert body == before


def test_a_request_without_a_thinking_level_goes_to_the_capable_model_unchanged():
    assert rv.capable_body(pi_body(), DEEPSEEK) == pi_body()


def test_a_top_level_effort_from_an_older_pi_is_read_and_replaced():
    """pi 0.73.1 to 0.79.0 sent the level as a top-level `reasoning_effort`."""
    out = rv.capable_body({**pi_body(), "reasoning_effort": "low"}, DEEPSEEK)
    assert out["reasoning"] == {"effort": "low"} and "reasoning_effort" not in out


def test_off_turns_reasoning_off_on_a_model_without_a_none_effort():
    info = {"mandatory": False, "supported_efforts": ["xhigh", "high"]}
    assert rv.capable_body(pi_body("off"), info)["reasoning"] == {"enabled": False}


def test_off_on_a_model_that_must_reason_asks_for_its_lowest_effort():
    info = {"mandatory": True, "supported_efforts": ["xhigh", "high"]}
    assert rv.capable_body(pi_body("off"), info)["reasoning"] == {"effort": "high"}


def test_a_model_listing_no_efforts_keeps_its_default_unless_turned_off():
    info = {"mandatory": False, "default_enabled": True}
    assert "reasoning" not in rv.capable_body(pi_body("low"), info)
    assert rv.capable_body(pi_body("off"), info)["reasoning"] == {"enabled": False}


@pytest.mark.parametrize("info", [None, "not a block"])
def test_without_the_catalog_s_block_the_local_switches_go_and_nothing_is_added(info):
    """The catalog could not be read: the hosted model keeps its own default, and it never gets
    Arete's chat-template switches."""
    out = rv.capable_body(pi_body("low"), info)
    assert "chat_template_kwargs" not in out and "reasoning" not in out


def test_an_effort_outside_the_scale_is_not_guessed_at():
    body = {**pi_body(), "chat_template_kwargs": {"enable_thinking": True,
                                                  "reasoning_effort": "turbo"}}
    out = rv.capable_body(body, DEEPSEEK)
    assert "reasoning" not in out and "chat_template_kwargs" not in out


@pytest.fixture
def live_deepseek(tmp_path):
    up = _Upstream()
    rater = rv.Rater(up.url + "/v1", MODEL, NO_THINK)
    log = []
    proxy = rv.ReviewProxy(router_url=up.url, policy=rv.ReviewPolicy(rater, 0.5, log=log.append),
                           capable_reasoning=DEEPSEEK)
    proxy.start()
    yield proxy, up, log
    proxy.stop()
    up.close()


def test_the_local_model_gets_pi_s_thinking_switches_as_pi_sent_them(live_deepseek):
    proxy, up, _ = live_deepseek
    up.replies["local"].append((200, tool_sse()))
    _ask(proxy, [SYSTEM, user()], **pi_thinking("low"))
    assert up.routes() == ["local"]
    ((body, _headers),) = up.sent("local")
    assert body["chat_template_kwargs"] == pi_thinking("low")["chat_template_kwargs"]
    assert "reasoning" not in body


def test_an_escalated_turn_asks_the_capable_model_at_pi_s_level(live_deepseek):
    proxy, up, log = live_deepseek
    msgs = [SYSTEM, user(), call(0), result(0)]
    up.replies["local"].append((200, answer_sse("It prints 42.")))
    up.systemone.append(0.1)
    up.replies["capable"].append((200, answer_sse()))
    _ask(proxy, msgs, **pi_thinking("medium"))
    assert up.routes() == ["local", "systemone", "capable"]
    local, rating, capable = (s[1] for s in up.seen)
    assert local["chat_template_kwargs"]["reasoning_effort"] == "medium"
    assert rating["chat_template_kwargs"] == {"enable_thinking": False}   # the rater's own
    assert capable["reasoning"] == {"effort": "high"}
    assert "chat_template_kwargs" not in capable and capable["messages"] == msgs
    assert log[-1]["decision"] == "escalate"


def test_a_turn_sent_straight_to_the_capable_model_carries_pi_s_level_too(live_deepseek):
    """The repeat rule latches the turn to the capable route without a local call."""
    proxy, up, _ = live_deepseek
    up.replies["capable"].append((200, tool_sse()))
    _ask(proxy, [SYSTEM, user(), *steps(3, same=True)], **pi_thinking("off"))
    assert up.routes() == ["capable"]
    assert up.seen[0][1]["reasoning"] == {"effort": "none"}
    assert "chat_template_kwargs" not in up.seen[0][1]
