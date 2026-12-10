"""Post-answer review for `glq-code --switchyard`: the local model answers first, rates its own
answer, and calls for help when it is probably wrong or stuck.

pi talks to a small proxy that glq-code runs in its own process. The proxy sends each request
through Switchyard's `local` route (vLLM) and streams the reply to pi as it arrives, holding
back only what the review may still replace:

* pi gets its response headers at once, then a keepalive comment every 15 s while nothing else
  is written (pi's HTTP client gives up after 300 s without headers or bytes);
* the model's **thinking** streams live;
* a **tool step** streams live from its first tool-call delta on (any text before it is held
  until then);
* a **final answer**'s text is held, then rated through vLLM's `/v1/systemone` by the rater
  (see below) (structured decisions: the first-token probability of a yes/no label, at
  temperature 0). If P(solved) is at or above the threshold, pi gets the held text. Otherwise
  it is dropped and the same request goes through Switchyard's `capable` route (OpenRouter),
  whose reply streams to pi after the local model's thinking;
* a turn whose local model **repeats one tool call** three times, or is rated **stuck** twice in
  a row, goes to the capable route before the local model spends another step on it;
* each new **message from the user** is rated first: one that asks for the capable model (or
  the hosted, stronger or bigger model) sends the whole turn there, and the local model is not
  called. The rater is shown that message alone;
* when pi goes away mid-turn (the user interrupted it), the proxy closes the local call, so vLLM
  stops generating, and nothing is sent to the capable model.

Once a turn goes to the capable model it stays there until the user's next message.

pi's thinking level reaches both tiers: the local model gets pi's own fields for its family (for
Arete, the chat template's `enable_thinking` and `reasoning_effort`), and the capable model gets
OpenRouter's `reasoning` field at the nearest effort its catalog entry lists (`capable_body`).

The rater is a `Rater` on one of two servers (`glq.switchyard_rater`). On a card of 24 GiB or
less it is the served model itself: on Arete-27B 4 bpw, systemone answered in about 0.4-0.5 s
per question with glq-code's own serve flags (box run of 2026-12-02,
`benchmarks/switchyard_glq_code/JUDGE_SCORES.md`). Above that, where the worker still fits
beside it, a clef-flash GLQ build on a second vLLM server rates instead; on the 9 labelled
answers it was right 8 times, the served Arete 7.

A rating that cannot be had (HTTP error, timeout, a first token that is not a label) keeps the
local answer: a broken rater must never bill OpenRouter. The log (`review.jsonl`) holds numbers
only, never the transcript.

Standard library only: glq-code may run with `--no-serve`, where vLLM and its web stack are not
installed.
"""
from __future__ import annotations

import copy
import http.client
import json
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from glq import switchyard as sy

#: The same tool call, with the same arguments, this many times in one turn: stuck, no rating.
REPEAT_LIMIT = 3
#: The stuck question is first asked when the turn has this many local steps, then every
#: STUCK_EVERY steps; STUCK_CONFIRM ratings of P(stuck) >= STUCK_P in a row hand the turn on.
STUCK_FROM = 8
STUCK_EVERY = 4
STUCK_CONFIRM = 2
STUCK_P = 0.5
#: Each new message from the user is rated first: P(it asks for the capable model) at or above
#: this sends the whole turn there. A false yes bills OpenRouter for the turn.
ASKED_P = 0.5
#: Below this share of probability on the label tokens, the model was not answering the
#: question (reasoning left on, or a template that does not fit), so the rating is unusable.
MIN_LABEL_MASS = 0.5

#: What the rater is shown. 3,500 + 3,500 + 8,000 + 1,000 keeps the state under 16,000 chars
#: (about 4-5k tokens), well inside any window glq-code serves.
TASK_CHARS = 3_500
ANSWER_CHARS = 3_500
STEPS_CHARS = 8_000
STEPS_KEPT = 12
STEP_CALL_CHARS = 200
STEP_RESULT_CHARS = 350
EARLIER_KEPT = 3
EARLIER_CHARS = 300

#: pi sends a tool result's images as a `user` message right after the tool message
#: (pi-ai openai-completions.js); it is not a new request from the user.
_IMAGE_FOLLOWUP = "Attached image(s) from tool result:"

#: Seconds of silence on pi's stream before the proxy writes an SSE comment. Node's HTTP client
#: (undici) gives up after 300 s without response headers, and again after 300 s between body
#: bytes; measured on the box, pi retried every 5:02-5:04 while a long local turn was buffered.
KEEPALIVE_S = 15.0
_KEEPALIVE = b": keepalive\n\n"
_EVENT_END = re.compile(rb"\r?\n\r?\n")

QUESTIONS = {
    # Measured against the earlier "did the agent fully complete the task ... so that the user
    # needs nothing more?", which rated every correct hello.py answer below 0.3 on Arete-27B
    # (benchmarks/switchyard_glq_code/rate_variants.py, V1; results_rate_variants/).
    "solved": {
        "type": "noul",
        "instructions": (
            "The state holds a task a user gave a coding agent, the agent's recent tool calls "
            "with their results, and the agent's final answer. Judge the final answer: is it "
            "correct, and does it do what the task asked? Use the tool results as evidence. A "
            "short answer is fine when it is correct."),
        "criteria": {"true": "the answer is correct and the task is done"},
    },
    "stuck": {
        "type": "noul",
        "instructions": (
            "The state holds a task a user gave a coding agent and the agent's most recent "
            "tool calls with their results. The agent has not finished. Is the agent stuck: "
            "repeating the same actions, failing the same way again and again, or drifting "
            "away from the task without new progress?"),
        "criteria": {"true": "the recent steps add no new progress toward the task"},
    },
    # The state is the user's newest message alone (`request_state`).
    "asked": {
        "type": "noul",
        "instructions": (
            "The state holds the newest message a user sent to a coding agent. The agent runs "
            "on a local model, and can hand a request to a stronger hosted model, called the "
            "capable model. Does the message ask for the capable model to take this request? "
            "Asking for the hosted, stronger or bigger model, or for OpenRouter, counts too. A "
            "message that only mentions the capable model, or asks not to use it, does not."),
        "criteria": {"true": "the message asks for the capable model to take the request"},
    },
}

#: Asked once at start-up: a served model that cannot answer this cannot rate anything.
PROBE_NAME = "about_sky"
PROBE_STATE = {"note": "The sky is clear and blue today."}
PROBE_QUESTION = {"type": "noul", "instructions": "Is the note in the state about the sky?",
                  "criteria": {"true": "the note talks about the sky"}}


def log_path() -> Path:
    """One JSON record per review decision, appended across sessions."""
    return sy._glq_home() / "switchyard" / "review.jsonl"


def jsonl_log(path):
    """A `log` callable for `ReviewPolicy` that appends to `path` (created 0600)."""
    path = Path(path)

    def write(record: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a") as fh:
            fh.write(json.dumps(record) + "\n")
    return write


# ---- reading pi's messages ----------------------------------------------------------------------

def _text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content
                         if isinstance(p, dict) and p.get("type") == "text")
    return str(content)


def _is_request(msg) -> bool:
    """A message the user wrote, as opposed to pi's image follow-up for a tool result."""
    return (isinstance(msg, dict) and msg.get("role") == "user"
            and not _text(msg.get("content")).startswith(_IMAGE_FOLLOWUP))


def _turn_start(messages) -> int:
    """Index of the user message that opened the current turn, or -1."""
    for i in range(len(messages) - 1, -1, -1):
        if _is_request(messages[i]):
            return i
    return -1


def new_turn(messages) -> bool:
    """Does this request open a turn? It does when it ends with the user's own message; a
    request in the middle of a turn ends with tool results."""
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") in ("system", "developer"):
            continue
        return _is_request(msg)
    return False


def _this_turn(messages) -> list:
    return [m for m in messages[_turn_start(messages) + 1:] if isinstance(m, dict)]


def step_count(messages) -> int:
    """Assistant messages so far in this turn: the steps the agent has taken on it."""
    return sum(1 for m in _this_turn(messages) if m.get("role") == "assistant")


def _calls(messages):
    for m in _this_turn(messages):
        if m.get("role") == "assistant":
            for tc in m.get("tool_calls") or []:
                fn = (tc or {}).get("function") or {}
                yield tc.get("id"), str(fn.get("name") or "?"), str(fn.get("arguments") or "")


def _canonical(args: str) -> str:
    try:
        return json.dumps(json.loads(args), sort_keys=True, separators=(",", ":"))
    except ValueError:
        return args.strip()


def fingerprints(messages) -> Counter:
    """How often each (tool, arguments) pair was called in this turn."""
    return Counter((name, _canonical(args)) for _id, name, args in _calls(messages))


def _clip(text: str, n: int) -> str:
    """At most `n` chars: the head and the tail, with how much was cut between them."""
    if len(text) <= n:
        return text
    marker = f"\n[... {len(text) - n:,} chars cut ...]\n"
    keep = max(n - len(marker), 0)
    head = keep * 2 // 3
    return text[:head] + marker + text[len(text) - (keep - head):]


def condense(messages, answer: str | None = None) -> dict:
    """The rater's `state`: the task, the latest steps, and the answer if there is one.

    pi's system prompt and the model's reasoning are left out: the rater judges what was done
    and what was said, not how the agent was told to work.
    """
    start = _turn_start(messages)
    task = _text(messages[start].get("content")) if start >= 0 else ""
    earlier = [_clip(_text(m.get("content")), EARLIER_CHARS)
               for m in messages[:max(start, 0)] if _is_request(m)][-EARLIER_KEPT:]
    results = {m.get("tool_call_id"): _text(m.get("content"))
               for m in _this_turn(messages) if m.get("role") == "tool"}
    lines = [f"{name}({_clip(args, STEP_CALL_CHARS)}) -> "
             f"{_clip(results.get(cid, '(no result)'), STEP_RESULT_CHARS)}"
             for cid, name, args in _calls(messages)][-STEPS_KEPT:]
    dropped = 0
    while lines and len("\n".join(lines)) > STEPS_CHARS:
        lines.pop(0)
        dropped += 1
    steps = "\n".join(lines) or "(no tool calls yet)"
    if dropped:
        steps = f"[{dropped} earlier steps not shown]\n" + steps
    state = {"task": _clip(task, TASK_CHARS), "steps": steps}
    if earlier:
        state["earlier_requests"] = "\n---\n".join(earlier)
    if answer is None:
        state["steps_taken"] = str(step_count(messages))
    else:
        state["answer"] = _clip(answer, ANSWER_CHARS)
    return state


def request_state(messages) -> dict:
    """The `asked` question's state: the message that opened this turn, and nothing else."""
    start = _turn_start(messages)
    text = _text(messages[start].get("content")) if start >= 0 else ""
    return {"message": _clip(text, TASK_CHARS)}


# ---- reading a completion -----------------------------------------------------------------------

@dataclass
class Turn:
    """What one completion turned out to be. `error_kind` is a short label for the log:
    `http_<status>`, an exception class name, `error_event`, `no_finish_reason`, `unreadable`."""
    finish_reason: str | None = None
    tool_calls: bool = False
    content: str = ""
    error: str | None = None
    error_kind: str | None = None


def _error_text(err) -> str:
    if isinstance(err, dict):
        return str(err.get("message") or err)
    return str(err)


def parse_completion(raw: bytes) -> Turn:
    """A streamed (SSE) or plain chat completion, reduced to what the review needs."""
    text = raw.decode("utf-8", "replace").strip()
    if text.startswith("{"):
        try:
            doc = json.loads(text)
        except ValueError:
            doc = None
        if not isinstance(doc, dict):
            return Turn(error="an unreadable completion", error_kind="unreadable")
        if doc.get("error"):
            return Turn(error=_error_text(doc["error"]), error_kind="error_event")
        choice = (doc.get("choices") or [{}])[0] or {}
        msg = choice.get("message") or {}
        finish = choice.get("finish_reason")
        return Turn(finish_reason=finish,
                    tool_calls=bool(msg.get("tool_calls")) or finish == "tool_calls",
                    content=_text(msg.get("content")),
                    error=None if finish else "the completion has no finish_reason",
                    error_kind=None if finish else "no_finish_reason")
    turn, parts = Turn(), []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            continue
        try:
            chunk = json.loads(payload)
        except ValueError:
            continue
        if not isinstance(chunk, dict):
            continue
        if chunk.get("error"):
            turn.error, turn.error_kind = _error_text(chunk["error"]), "error_event"
            continue
        for choice in chunk.get("choices") or []:
            delta = (choice or {}).get("delta") or {}
            if isinstance(delta.get("content"), str):
                parts.append(delta["content"])
            if delta.get("tool_calls"):
                turn.tool_calls = True
            if choice.get("finish_reason"):
                turn.finish_reason = choice["finish_reason"]
    turn.content = "".join(parts)
    if turn.finish_reason == "tool_calls":
        turn.tool_calls = True
    if turn.error is None and turn.finish_reason is None:
        turn.error = "the stream ended without a finish_reason"
        turn.error_kind = "no_finish_reason"
    return turn


def split_events(buf: bytes) -> tuple[list[bytes], bytes]:
    """The complete SSE events at the front of `buf`, each with its blank line, and the rest.

    The proxy writes whole events only, so a keepalive comment never lands inside one."""
    events, pos = [], 0
    for m in _EVENT_END.finditer(buf):
        events.append(buf[pos:m.end()])
        pos = m.end()
    return events, buf[pos:]


def event_kind(event: bytes) -> str:
    """`quiet`: pi may see it before the review (thinking, a role, an empty delta, a comment).
    `tool`: it starts or continues a tool call, so the turn is a step, not an answer.
    `held`: answer text, a finish, usage, an error, or anything this does not recognise."""
    kind = "quiet"
    for line in event.decode("utf-8", "replace").splitlines():
        line = line.strip()
        if not line or line.startswith(":"):
            continue
        if not line.startswith("data:"):
            if line.split(":", 1)[0] in ("event", "id", "retry"):
                continue
            return "held"
        try:
            chunk = json.loads(line[5:].strip())
        except ValueError:
            return "held"                                   # [DONE], or not JSON
        if not isinstance(chunk, dict) or chunk.get("error"):
            return "held"
        held = bool(chunk.get("usage"))
        for choice in chunk.get("choices") or []:
            if not isinstance(choice, dict):
                return "held"
            delta = choice.get("delta") or {}
            if delta.get("tool_calls") or delta.get("function_call"):
                kind = "tool"
            if choice.get("finish_reason") or delta.get("content") or delta.get("refusal"):
                held = True
        if held and kind != "tool":
            return "held"
    return kind


# ---- the rater ----------------------------------------------------------------------------------

@dataclass(frozen=True)
class Rating:
    p: float                       # P(yes)
    label_mass: float | None       # probability on the label tokens at all
    ms: float


def _post_json(url: str, body: dict, timeout: float):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:            # noqa: S310
            return r.status, json.load(r)
    except urllib.error.HTTPError as exc:
        try:
            doc = json.loads(exc.read() or b"null")
        except ValueError:
            doc = None
        return exc.code, doc


class Rater:
    """Yes/no questions to the served model through vLLM's `/v1/systemone`.

    `thinking_off` is merged into each request as it is (`tooling.judge_request`): systemone
    reads the FIRST generated token, so a model that opens with reasoning answers nothing.
    """

    def __init__(self, base_url: str, model: str, thinking_off: dict | None = None, *,
                 post=_post_json, timeout: float = 120.0, clock=time.monotonic):
        self.url = base_url.rstrip("/") + "/systemone"
        self.model = model
        self.thinking_off = dict(thinking_off or {})
        self._post, self.timeout, self._clock = post, float(timeout), clock

    def body(self, name: str, state: dict, question: dict | None = None) -> dict:
        return {"model": self.model, "state": dict(state),
                "questions": {name: question or QUESTIONS[name]},
                **copy.deepcopy(self.thinking_off)}

    def _ask(self, name, state, question=None):
        t0 = self._clock()
        try:
            status, doc = self._post(self.url, self.body(name, state, question), self.timeout)
        except (OSError, ValueError, http.client.HTTPException) as exc:
            return None, f"{type(exc).__name__}: {exc}"
        ms = (self._clock() - t0) * 1000.0
        if status != 200:
            detail = ""
            if isinstance(doc, dict):
                detail = f": {_error_text(doc.get('error') or doc.get('detail') or doc)}"[:300]
            return None, f"HTTP {status}{detail}"
        try:
            p = doc["answers"][name]["probabilities"]["yes"]
        except (KeyError, TypeError):
            return None, "the reply has no yes/no answer"
        if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0.0 <= p <= 1.0:
            return None, f"P(yes) {p!r} is not a probability"
        mass = ((doc.get("diagnostics") or {}).get(name) or {}).get("label_mass")
        if isinstance(mass, bool) or not isinstance(mass, (int, float)):
            mass = None
        if mass is not None and mass < MIN_LABEL_MASS:
            return None, (f"label mass {mass:.2f}: the first token was mostly not a label "
                          f"(is reasoning on?)")
        return Rating(p=float(p), label_mass=None if mass is None else float(mass), ms=ms), ""

    def rate(self, name: str, state: dict) -> Rating | None:
        return self._ask(name, state)[0]

    def probe(self) -> tuple[bool, str]:
        """One obvious question: does this server rate at all, and sensibly?"""
        rating, why = self._ask(PROBE_NAME, PROBE_STATE, PROBE_QUESTION)
        if rating is None:
            return False, why
        if rating.p < 0.5:
            return False, f"it rated an obvious yes question P(yes) {rating.p:.2f}"
        mass = "?" if rating.label_mass is None else f"{rating.label_mass:.2f}"
        return True, f"P(yes) {rating.p:.2f}, label mass {mass}, {rating.ms:.0f} ms"


# ---- the policy ---------------------------------------------------------------------------------

@dataclass
class _Session:
    latched: str | None = None     # why this turn went to the capable model
    streak: int = 0                # stuck ratings in a row


class ReviewPolicy:
    """Which route serves each request, per pi session (`x-session-id`).

    `before` runs when a request arrives, `after_local` when the local model's reply is in.
    Both return `(decision, reason)`; reason None means nothing unusual happened.
    """

    def __init__(self, rater, threshold: float, *, log=None):
        if not 0.0 <= float(threshold) <= 1.0:
            raise ValueError(f"threshold must be between 0 and 1, not {threshold!r}")
        self.rater, self.threshold = rater, float(threshold)
        self._log = log
        self._sessions: dict[str, _Session] = {}
        self._lock = threading.Lock()
        self.counts: Counter = Counter()

    def _record(self, session, messages, *, question=None, rating=None, threshold=None,
                decision, reason=None, error=None):
        if self._log is None:
            return
        self._log({"time": round(time.time(), 3), "session": session,
                   "step": step_count(messages), "question": question,
                   "p": None if rating is None else round(rating.p, 6),
                   "label_mass": None if rating is None or rating.label_mass is None
                   else round(rating.label_mass, 6),
                   "ms": None if rating is None else round(rating.ms, 1),
                   "threshold": threshold, "decision": decision, "reason": reason,
                   "error": error})

    @staticmethod
    def _failed(turn: Turn) -> str | None:
        return ("local_error" if turn.error else
                "length" if turn.finish_reason == "length" else None)

    def _asked(self, session: str, messages) -> bool:
        """Does the user's new message ask for the capable model? A rating that cannot be had
        is a no: a broken rater must never bill OpenRouter."""
        rating = self.rater.rate("asked", request_state(messages))
        if rating is not None and rating.p >= ASKED_P:
            self.counts["asked"] += 1
            self._record(session, messages, question="asked", rating=rating, threshold=ASKED_P,
                         decision="capable", reason="asked")
            return True
        self._record(session, messages, question="asked", rating=rating, threshold=ASKED_P,
                     decision="local", reason=None if rating is not None else "unrated")
        return False

    def before(self, session: str, messages, *, tools: bool = True) -> tuple[str, str | None]:
        """`tools`: the request offers pi's tools. pi sends its own summary requests
        (compaction, branch summaries) without them, as one user message holding the
        conversation as text; that message is not rated as a request, since an ask quoted in
        it reads as a new one."""
        with self._lock:
            s = self._sessions.setdefault(session, _Session())
            if new_turn(messages):
                s.latched, s.streak = None, 0
                if tools and self._asked(session, messages):
                    s.latched = "asked"
                    return "capable", "asked"
            if s.latched:
                return "capable", "latched"
            fp = fingerprints(messages)
            if fp and max(fp.values()) >= REPEAT_LIMIT:
                s.latched = "repeat"
                self.counts["repeat"] += 1
                self._record(session, messages, decision="capable", reason="repeat")
                return "capable", "repeat"
            n = step_count(messages)
            if n >= STUCK_FROM and (n - STUCK_FROM) % STUCK_EVERY == 0:
                rating = self.rater.rate("stuck", condense(messages))
                if rating is not None:
                    s.streak = s.streak + 1 if rating.p >= STUCK_P else 0
                if s.streak >= STUCK_CONFIRM:
                    s.latched = "stuck"
                    self.counts["stuck"] += 1
                    self._record(session, messages, question="stuck", rating=rating,
                                 threshold=STUCK_P, decision="capable", reason="stuck")
                    return "capable", "stuck"
                self._record(session, messages, question="stuck", rating=rating,
                             threshold=STUCK_P, decision="local",
                             reason=None if rating is not None else "unrated")
            return "local", None

    def after_local(self, session: str, messages, turn: Turn) -> tuple[str, str | None]:
        with self._lock:
            s = self._sessions.setdefault(session, _Session())
            failed = self._failed(turn)
            if failed:
                s.latched = failed
                self.counts["failed"] += 1
                self._record(session, messages, decision="escalate", reason=failed,
                             error=turn.error_kind)
                return "escalate", failed
            if turn.tool_calls:
                return "relay", None
            self.counts["answers"] += 1
            rating = self.rater.rate("solved", condense(messages, answer=turn.content))
            if rating is None:
                self.counts["unrated"] += 1
                self._record(session, messages, question="solved", threshold=self.threshold,
                             decision="relay", reason="unrated")
                return "relay", "unrated"
            if rating.p >= self.threshold:
                self.counts["kept"] += 1
                self._record(session, messages, question="solved", rating=rating,
                             threshold=self.threshold, decision="relay")
                return "relay", None
            s.latched = "unsolved"
            self.counts["unsolved"] += 1
            self._record(session, messages, question="solved", rating=rating,
                         threshold=self.threshold, decision="escalate", reason="unsolved")
            return "escalate", "unsolved"

    def shown(self, session: str, messages, turn: Turn) -> None:
        """A tool step pi saw as it streamed: there is nothing left to decide, so a failure
        (cut off, or an error mid-stream) is only logged. pi reports it to the user."""
        failed = self._failed(turn)
        if failed:
            with self._lock:
                self.counts["shown_failed"] += 1
                self._record(session, messages, decision="shown", reason=failed,
                             error=turn.error_kind)

    def dropped(self, session: str, messages) -> None:
        """pi went away before the turn was done (the user interrupted it): nothing escalates."""
        with self._lock:
            self.counts["dropped"] += 1
            self._record(session, messages, decision="dropped", reason="client_gone")

    def summary(self) -> str:
        c = self.counts
        n = c["answers"]
        if n:
            line = (f"switchyard review: {n} answer{'s' if n != 1 else ''} rated: "
                    f"{c['kept']} kept, {c['unsolved']} sent to capable")
            if c["unrated"]:
                line += f", {c['unrated']} unrated (kept)"
        else:
            line = "switchyard review: no answers were rated"
        stuck = c["repeat"] + c["stuck"]
        if stuck:
            line += f"; {stuck} turn{'s' if stuck != 1 else ''} sent to capable as stuck"
        if c["failed"]:
            line += (f"; {c['failed']} failed local turn{'s' if c['failed'] != 1 else ''} "
                     f"sent to capable")
        if c["asked"]:
            line += (f"; {c['asked']} turn{'s' if c['asked'] != 1 else ''} sent to capable "
                     f"on request")
        return line


# ---- pi's thinking level, per tier --------------------------------------------------------------
#
# pi's `switchyard` entry carries the served family's thinking levels (`tooling.pi_model_fields`),
# so pi sends its level in that family's fields: for Arete, the chat template's switches,
# `chat_template_kwargs` with `enable_thinking` and, except at off, `reasoning_effort`. The local
# route takes them as sent. The capable route is a hosted model on OpenRouter, which reads
# neither: it gets OpenRouter's `reasoning` field instead, at an effort its catalog entry lists.
# Switchyard 0.4.0 forwards the body it is given unchanged on a passthrough route (it replays the
# preserved request and sets only `model`), so both reach their targets as written here.

#: Effort names from least to most reasoning: OpenRouter's, which also covers pi's levels as
#: Arete's entry names them (off is sent as enable_thinking false, read here as "none").
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


def thinking_level(body: dict) -> str | None:
    """pi's thinking level as this request carries it, on the `EFFORTS` scale, or None when it
    carries none that can be read. A top-level `reasoning_effort` counts too: pi 0.73.1 to 0.79.0
    sent the level that way."""
    kw = body.get("chat_template_kwargs")
    kw = kw if isinstance(kw, dict) else {}
    effort = kw.get("reasoning_effort", body.get("reasoning_effort"))
    if kw.get("enable_thinking") is False or effort == "none":
        return "none"
    return effort if isinstance(effort, str) and effort in EFFORTS else None


def openrouter_reasoning(level: str, info: dict) -> dict | None:
    """OpenRouter's `reasoning` field for pi's `level` on a model whose catalog block is `info`,
    or None to leave the model at its own default.

    The effort is the listed one nearest to `level` on `EFFORTS`; a tie goes to the higher one
    (deepseek-v4.1-flash-1017 lists none / low / high / max, so medium asks for high and xhigh
    for max). Off is "none" where listed, else `enabled: false`, unless the model must reason,
    when it asks for the lowest effort listed.
    """
    efforts = [e for e in (info.get("supported_efforts") or []) if e in EFFORTS]
    if level == "none":
        if "none" in efforts:
            return {"effort": "none"}
        if not info.get("mandatory"):
            return {"enabled": False}
    some = [e for e in efforts if e != "none"]
    if not some:
        return None
    at = EFFORTS.index(level)
    best = min(some, key=lambda e: (abs(EFFORTS.index(e) - at), -EFFORTS.index(e)))
    return {"effort": best}


def capable_body(body: dict, info: dict | None) -> dict:
    """The request as the capable route gets it: pi's local-model switches
    (`chat_template_kwargs`, a top-level `reasoning_effort`) taken out, and pi's level put in
    OpenRouter's `reasoning` field from the model's catalog block `info`. Without `info` (the
    catalog could not be read) nothing is put in, and the model keeps its own default. A request
    that carries no level is returned unchanged. `body` itself is never modified."""
    if "chat_template_kwargs" not in body and "reasoning_effort" not in body:
        return body
    out = {k: v for k, v in body.items() if k not in ("chat_template_kwargs", "reasoning_effort")}
    level = thinking_level(body)
    if level is not None and isinstance(info, dict):
        reasoning = openrouter_reasoning(level, info)
        if reasoning is not None:
            out["reasoning"] = reasoning
    return out


# ---- the proxy ----------------------------------------------------------------------------------

_GONE = (OSError, ValueError)        # BrokenPipe / ConnectionReset, or a closed file


def sse_error(message: str, code: int) -> bytes:
    """An error inside an SSE stream, the way an OpenAI stream reports one; pi's SDK raises it."""
    return b"data: " + json.dumps({"error": {"message": message, "code": code}}).encode() + b"\n\n"


def _upstream_error(data: bytes) -> str:
    try:
        doc = json.loads(data or b"null")
    except ValueError:
        doc = None
    if isinstance(doc, dict) and doc.get("error"):
        return _error_text(doc["error"])[:500]
    return data.decode("utf-8", "replace").strip()[:500]


class _Downstream:
    """pi's side of a streamed reply. The headers go out at once, a keepalive comment whenever
    the stream has been quiet for `interval` seconds, and whole SSE events otherwise.

    When a write fails, pi has gone: the upstream connection given to `attach` is shut down so
    the server behind it stops generating."""

    def __init__(self, h, interval: float):
        self._h = h
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._upstream = None
        self.gone = False
        self.interval = float(interval)
        try:
            h.send_response(200)
            h.send_header("Content-Type", "text/event-stream")
            h.send_header("Cache-Control", "no-cache")
            h.send_header("Connection", "close")
            h.end_headers()
        except _GONE:
            self.gone = True
        self._last = time.monotonic()
        self._thread = None
        if self.interval > 0 and not self.gone:
            self._thread = threading.Thread(target=self._beat, daemon=True,
                                            name="glq-switchyard-review-keepalive")
            self._thread.start()

    def attach(self, call: "_Call") -> None:
        with self._lock:
            self._upstream = call
            if self.gone:
                self._cut()

    def _cut(self) -> None:
        if self._upstream is not None:
            self._upstream.cut()

    def write(self, data: bytes) -> bool:
        if not data:
            return not self.gone
        with self._lock:
            if self.gone:
                return False
            try:
                self._h.wfile.write(data)
                self._h.wfile.flush()
            except _GONE:
                self.gone = True
                self._cut()
                return False
            self._last = time.monotonic()
            return True

    def _beat(self) -> None:
        while not self._stop.wait(self.interval / 2):
            if time.monotonic() - self._last >= self.interval and not self.write(_KEEPALIVE):
                return

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)


class _Call:
    """One upstream request. Keeps its own socket: http.client hands a close-delimited
    connection over to the response and forgets it (`conn.sock` becomes None), and the socket
    is what has to be shut down to unblock a read when pi leaves."""

    def __init__(self, conn: http.client.HTTPConnection):
        self.conn, self.sock, self.resp = conn, conn.sock, None

    def cut(self) -> None:
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except (OSError, AttributeError):
            pass

    def close(self) -> None:
        if self.resp is not None:
            self.resp.close()
        self.conn.close()


class ReviewProxy:
    """pi's endpoint: an OpenAI-style `/v1/chat/completions` on 127.0.0.1, port chosen by the OS.

    Binds in the constructor, so the port is known before pi's config is written. A streamed
    request (pi always streams) gets its headers at once; the local model's thinking and tool
    steps stream live, a final answer's text is held until it is rated, and the capable model's
    reply streams as it arrives. A request that does not stream is answered whole.

    `capable_reasoning` is the capable model's `reasoning` block from OpenRouter's catalog
    (`switchyard.openrouter_model`), from which pi's thinking level is turned into OpenRouter's
    `reasoning` field on every capable call (`capable_body`).
    """

    def __init__(self, *, router_url: str, policy: ReviewPolicy, host: str = "127.0.0.1",
                 port: int = 0, timeout: float = 3600.0, keepalive: float = KEEPALIVE_S,
                 capable_reasoning: dict | None = None):
        self.router_url = router_url.rstrip("/")
        self.policy, self.timeout = policy, float(timeout)
        self.keepalive = float(keepalive)
        self.capable_reasoning = capable_reasoning
        self._server = ThreadingHTTPServer((host, int(port)), self._handler())
        self._server.daemon_threads = True
        self._thread = None
        self._closed = False

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> None:
        if self._thread is None and not self._closed:
            self._thread = threading.Thread(target=self._server.serve_forever,
                                            name="glq-switchyard-review", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._thread is not None:
            self._server.shutdown()
            self._thread.join(timeout=10)
        self._server.server_close()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_exc):
        self.stop()
        return False

    # -- upstream ---------------------------------------------------------------------------

    def _open(self, route: str, body: dict, session: str, down: _Downstream | None = None):
        """POST the request to a Switchyard route. With `down`, the call is attached to pi's
        stream before waiting for the response headers, so pi leaving cuts that wait too.
        The capable route gets pi's thinking level in OpenRouter's terms (`capable_body`)."""
        if route == sy.CAPABLE_ROUTE:
            body = capable_body(body, self.capable_reasoning)
        u = urlparse(self.router_url)
        conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=self.timeout)
        headers = {"Content-Type": "application/json",
                   "Accept": "text/event-stream, application/json"}
        if session:
            headers["x-session-id"] = session
        try:
            conn.request("POST", u.path.rstrip("/") + "/v1/chat/completions",
                         body=json.dumps({**body, "model": route}).encode(), headers=headers)
            call = _Call(conn)
            if down is not None:
                down.attach(call)
            call.resp = conn.getresponse()
        except BaseException:
            conn.close()
            raise
        return call

    @staticmethod
    def _send(h, status: int, ctype: str, data: bytes) -> None:
        h.send_response(status)
        h.send_header("Content-Type", ctype)
        h.send_header("Content-Length", str(len(data)))
        h.end_headers()
        h.wfile.write(data)

    def _relay(self, h, route: str, body: dict, session: str) -> None:
        try:
            call = self._open(route, body, session)
        except (OSError, http.client.HTTPException) as exc:
            msg = {"error": {"message": f"glq-code review: the {route} route did not answer: "
                                        f"{type(exc).__name__}: {exc}"}}
            self._send(h, 502, "application/json", json.dumps(msg).encode())
            return
        resp = call.resp
        try:
            h.send_response(resp.status)
            h.send_header("Content-Type", resp.getheader("Content-Type") or "text/event-stream")
            h.send_header("Cache-Control", "no-cache")
            h.send_header("Connection", "close")
            h.end_headers()
            while True:
                chunk = resp.read1(65536)
                if not chunk:
                    break
                h.wfile.write(chunk)
                h.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass                                    # pi went away; drop the rest
        finally:
            call.close()

    def serve(self, h, body: dict, session: str) -> None:
        messages = body.get("messages") if isinstance(body.get("messages"), list) else []
        target, _why = self.policy.before(session, messages, tools=bool(body.get("tools")))
        if target == "capable":
            self._relay(h, sy.CAPABLE_ROUTE, body, session)
        elif body.get("stream"):
            self._stream(h, body, session, messages)
        else:
            self._whole(h, body, session, messages)

    # -- a streamed local turn ----------------------------------------------------------------

    def _stream(self, h, body: dict, session: str, messages) -> None:
        down = _Downstream(h, self.keepalive)
        try:
            turn, held, shown = self._local_stream(down, body, session)
            if down.gone:
                self.policy.dropped(session, messages)
                return
            if shown:                               # a tool step: pi has it already
                self.policy.shown(session, messages, turn)
                return
            action, _why = self.policy.after_local(session, messages, turn)
            if down.gone:                           # left while the answer was rated
                self.policy.dropped(session, messages)
            elif action == "relay":
                down.write(b"".join(held))
            else:
                self._escalate(down, body, session)
        finally:
            down.close()

    def _local_stream(self, down: _Downstream, body: dict, session: str):
        """Runs the local turn into `down`. Returns (turn, held events, shown): `shown` is True
        once a tool call began, after which every event went to pi as it came."""
        held: list[bytes] = []
        shown = False
        try:
            call = self._open(sy.LOCAL_ROUTE, body, session, down)
        except (OSError, http.client.HTTPException) as exc:
            return Turn(error=f"{type(exc).__name__}: {exc}",
                        error_kind=type(exc).__name__), held, shown
        resp = call.resp
        raw, pending = bytearray(), b""
        try:
            if resp.status != 200:
                return Turn(error=f"HTTP {resp.status}: {_upstream_error(resp.read())}",
                            error_kind=f"http_{resp.status}"), held, shown
            while not down.gone:
                chunk = resp.read1(65536)
                if not chunk:
                    break
                raw += chunk
                events, pending = split_events(pending + chunk)
                for event in events:
                    shown = self._gate(down, held, event, shown)
            if pending and not down.gone:
                shown = self._gate(down, held, pending, shown)
        except (OSError, http.client.HTTPException) as exc:
            return Turn(error=f"{type(exc).__name__}: {exc}",
                        error_kind=type(exc).__name__), held, shown
        finally:
            call.close()
        return parse_completion(bytes(raw)), held, shown

    @staticmethod
    def _gate(down: _Downstream, held: list, event: bytes, shown: bool) -> bool:
        """Write `event` to pi now, or hold it for the review. Returns the new `shown`."""
        if shown:
            down.write(event)
            return True
        kind = event_kind(event)
        if kind == "tool":                          # a step, not an answer: let it all through
            down.write(b"".join(held) + event)
            held.clear()
            return True
        if kind == "quiet" and not held:
            down.write(event)
        else:
            held.append(event)                      # keep the order once anything is held
        return False

    def _escalate(self, down: _Downstream, body: dict, session: str) -> None:
        """The capable model answers the same request into the stream pi already has open."""
        route = sy.CAPABLE_ROUTE
        try:
            call = self._open(route, body, session, down)
        except (OSError, http.client.HTTPException) as exc:
            down.write(sse_error(f"glq-code review: the {route} route did not answer: "
                                 f"{type(exc).__name__}: {exc}", 502))
            return
        resp, pending = call.resp, b""
        try:
            if resp.status != 200:
                down.write(sse_error(f"glq-code review: the {route} route answered HTTP "
                                     f"{resp.status}: {_upstream_error(resp.read())}",
                                     resp.status))
                return
            while not down.gone:
                chunk = resp.read1(65536)
                if not chunk:
                    break
                events, pending = split_events(pending + chunk)
                down.write(b"".join(events))
            down.write(pending)
        except (OSError, http.client.HTTPException) as exc:
            if not down.gone:
                down.write(sse_error(f"glq-code review: the {route} route's stream broke off: "
                                     f"{type(exc).__name__}: {exc}", 502))
        finally:
            call.close()

    # -- a request that does not stream ------------------------------------------------------

    def _whole(self, h, body: dict, session: str, messages) -> None:
        status = ctype = data = None
        try:
            call = self._open(sy.LOCAL_ROUTE, body, session)
            try:
                resp = call.resp
                status, ctype, data = resp.status, resp.getheader("Content-Type"), resp.read()
            finally:
                call.close()
            turn = (parse_completion(data) if status == 200 else
                    Turn(error=f"HTTP {status}: {_upstream_error(data)}",
                         error_kind=f"http_{status}"))
        except (OSError, http.client.HTTPException) as exc:
            turn = Turn(error=f"{type(exc).__name__}: {exc}", error_kind=type(exc).__name__)
        action, _why = self.policy.after_local(session, messages, turn)
        if action == "relay":
            self._send(h, status, ctype or "text/event-stream", data)
        else:
            self._relay(h, sy.CAPABLE_ROUTE, body, session)

    def _handler(self):
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "glq-switchyard-review"

            def log_message(self, *_args):          # pi owns the terminal
                pass

            def _path(self):
                return self.path.split("?", 1)[0].rstrip("/")

            def do_GET(self):                       # noqa: N802 - http.server's naming
                if self._path() == "/health":
                    proxy._send(self, 200, "application/json", b'{"status": "ok"}')
                elif self._path() == "/v1/models":
                    doc = {"object": "list", "data": [{"id": sy.ROUTE_ID, "object": "model"}]}
                    proxy._send(self, 200, "application/json", json.dumps(doc).encode())
                else:
                    proxy._send(self, 404, "application/json", b'{"error": "not found"}')

            def _body(self) -> bytes:
                if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
                    out = b""
                    while True:
                        size = int(self.rfile.readline().split(b";")[0].strip() or b"0", 16)
                        if size == 0:
                            self.rfile.readline()
                            return out
                        out += self.rfile.read(size)
                        self.rfile.readline()
                return self.rfile.read(int(self.headers.get("Content-Length") or 0))

            def do_POST(self):                      # noqa: N802
                if self._path() != "/v1/chat/completions":
                    proxy._send(self, 404, "application/json", b'{"error": "not found"}')
                    return
                try:
                    body = json.loads(self._body())
                    if not isinstance(body, dict):
                        raise ValueError("not an object")
                except ValueError as exc:
                    msg = {"error": {"message": f"glq-code review: bad request body: {exc}"}}
                    proxy._send(self, 400, "application/json", json.dumps(msg).encode())
                    return
                try:
                    proxy.serve(self, body, self.headers.get("x-session-id") or "")
                except (BrokenPipeError, ConnectionResetError):
                    pass                            # pi left; a traceback would land in its TUI

        return Handler
