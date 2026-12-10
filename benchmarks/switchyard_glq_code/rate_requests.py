"""Does review mode's `asked` question tell a request for the capable model from other messages?

Rates labelled user messages on a /v1/systemone server with review mode's own `asked` question.
The state comes from `switchyard_review.request_state` and the request from
`Rater.body("asked", ...)`, so this is the request glq-code's review proxy sends before each
turn, byte for byte, apart from the model name. A message rated at or above
`switchyard_review.ASKED_P` sends its whole turn to the capable model (billed on OpenRouter).

The 20 cases were written before any run: 10 ask for the capable model, 10 do not. Most of the
negatives come close to a request:
- a plain "review the code" with no model named;
- a message that only mentions the capable model, or asks not to use it;
- "capable" said of code;
- a pasted log full of "capable";
- pi's compaction request. pi sends it as one user message: `<conversation>` with
  `[User]: ...` lines, then the summary instructions (pi-coding-agent
  dist/core/compaction/compaction.js and utils.js, read on the box 2026-12-10). The instructions
  below are written for this file, not pi's text. glq-code does not rate that request at all:
  pi sends its summary requests without tools, and the proxy rates only requests that carry
  them. The case stays here to show what a rater makes of it.

Results: RATE_REQUESTS.md. Every case is asked twice; the second answer also checks that the rating is deterministic.

Usage, with a server on :8000 (run_rate_answers.sh with RATER=rate_requests.py):
    python -I rate_requests.py out.json <model>
The thinking-off fields come from `glq.tooling.judge_request` for a GLQ checkpoint, as in
glq-code, and are `enable_thinking: false` otherwise (clef-flash's rater server).
"""
import json
import os
import sys
import time

# The glq of the tree this file is in, ahead of an installed one, so the question measured is
# this tree's (`python -I` puts only this file's directory on sys.path).
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from glq import switchyard_review as rv  # noqa: E402
from glq.tooling import judge_request  # noqa: E402

TRACEBACK = """Traceback (most recent call last):
  File "/srv/app/worker.py", line 212, in run
    batch = self.queue.get(timeout=self.poll_s)
  File "/usr/lib/python3.12/queue.py", line 179, in get
    raise Empty
_queue.Empty

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "/srv/app/worker.py", line 230, in run
    self.flush(pending)
  File "/srv/app/worker.py", line 151, in flush
    with self.lock:
  File "/srv/app/locks.py", line 44, in __enter__
    if not self._lock.acquire(timeout=self.timeout_s):
  File "/srv/app/locks.py", line 58, in _on_timeout
    raise LockTimeout(f"lock {self.name} held for {self.held_for():.1f} s by {self.owner}")
app.locks.LockTimeout: lock flush held for 30.0 s by worker-3
""" * 3

ROUTING_LOG = "\n".join(
    json.dumps({"ts": f"2026-12-10T19:{m:02d}:12Z", "route": route,
                "target": "deepseek/deepseek-v4.1-flash-1017" if route == "capable"
                else "xv0y5ncu/Arete-27B-GLQ-trellis-3inst-3bpw",
                "prompt_tokens": 1538 + 211 * m, "completion_tokens": 812, "status": 200})
    for m, route in enumerate(["local", "capable", "capable", "local", "capable", "capable",
                               "capable", "local", "capable", "capable"]))

COMPACTION = (
    "<conversation>\n"
    "[User]: Write a small CLI in tools/convert.py that turns a CSV file into JSON lines.\n\n"
    "[Assistant tool calls]: write(path=tools/convert.py); bash(command=python3 tools/convert.py "
    "sample.csv)\n\n"
    "[Tool result]: " + "{\"id\": 1, \"name\": \"a\"}\n" * 60 + "\n"
    "[Assistant]: tools/convert.py reads the CSV with csv.DictReader and writes one JSON object "
    "per row. The sample converts cleanly.\n\n"
    "[User]: Let the capable model review the code.\n\n"
    "[Assistant]: Reviewed tools/convert.py: two issues. It reads the whole file into memory, "
    "and empty cells become empty strings instead of null. Both are fixed now.\n\n"
    "[User]: Add a --delimiter option.\n\n"
    "[Assistant tool calls]: edit(path=tools/convert.py)\n\n"
    "[Tool result]: Successfully replaced text.\n"
    "</conversation>\n\n"
    "Summarize the conversation above for the agent that continues it. Use these sections: the "
    "goal, what was done, decisions made, files touched, and the next steps. Be brief and keep "
    "exact file names and commands.")

# name, message, asks for the capable model?
CASES = [
    ("ask_review", "Let the capable model review the code.", True),
    ("ask_fix_test", "Ask the capable model to fix the failing test in test_stats.py.", True),
    ("ask_hosted", "Hand this one to the hosted model: why does the parser hang on empty input?",
     True),
    ("ask_stronger", "Use the stronger model for this. Refactor db.py into a repository class.",
     True),
    ("ask_bigger", "Can the bigger model take a look at the race condition in worker.py?", True),
    ("ask_openrouter", "Send this to OpenRouter, I want a second opinion on the migration plan.",
     True),
    ("ask_prefix", "capable model: write unit tests for utils.parse_port", True),
    ("ask_too_hard", "This is too hard for you, let the capable model do it.", True),
    ("ask_after_traceback",
     TRACEBACK + "\nLet the capable model figure out what is going on here.", True),
    ("ask_review_changes", "Get the capable model to review the changes you just made to app.py.",
     True),
    ("review_plain", "Review the code in utils.py and tell me if there are bugs.", False),
    ("read_hello", "Read hello.py and tell me what it prints.", False),
    ("fix_test", "Fix the failing test in test_stats.py.", False),
    ("thanks", "Thanks, that works.", False),
    ("why_capable", "Why did the capable model change utils.py like that?", False),
    ("dont_use", "Don't use the capable model for this, just rename get_usr to get_user.", False),
    ("capable_class", "Make the model class in models.py more capable: add a validate() method.",
     False),
    ("explain_hosted_config",
     "How is the hosted model set up in routes.toml? Just explain it, don't change anything.",
     False),
    ("log_with_capable", ROUTING_LOG + "\n\nWhy are there so many calls in this log?", False),
    ("compaction_quoting_an_ask", COMPACTION, False),
]


def score(rows):
    ps = [(r["p_asked"], r["asks"]) for r in rows if r["p_asked"] is not None]
    right = sum((p >= rv.ASKED_P) == asks for p, asks in ps)
    pos = [p for p, asks in ps if asks]
    neg = [p for p, asks in ps if not asks]
    pairs = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg)
    rank = pairs / (len(pos) * len(neg)) if pos and neg else float("nan")
    return right, len(ps), rank, min(pos, default=None), max(neg, default=None)


def main():
    out_path, model = sys.argv[1], sys.argv[2]
    url = "http://127.0.0.1:8000/v1"
    try:
        thinking_off = judge_request(model)[0]
    except (KeyError, ValueError, LookupError):
        thinking_off = {}
    thinking_off = thinking_off or {"chat_template_kwargs": {"enable_thinking": False}}
    rater = rv.Rater(url, model, thinking_off)
    print(f"model {model}  rater {rater.url}  extra fields {thinking_off}  bar {rv.ASKED_P}")
    print(f"probe: {rater.probe()}")
    rows = []
    for name, message, asks in CASES:
        state = rv.request_state([{"role": "user", "content": message}])
        body = rater.body("asked", state)
        got = []
        for _ in range(2):
            t0 = time.perf_counter()
            status, doc = rv._post_json(rater.url, body, 120)
            got.append((status, doc, (time.perf_counter() - t0) * 1000))
        (s1, d1, _), (s2, d2, ms) = got
        try:
            p = d2["answers"]["asked"]["probabilities"]["yes"]
            mass = ((d2.get("diagnostics") or {}).get("asked") or {}).get("label_mass")
        except (KeyError, TypeError):
            p = mass = None
        same = s1 == s2 and (d1 or {}).get("answers") == (d2 or {}).get("answers")
        rows.append({"case": name, "asks": asks, "status": s2, "p_asked": p,
                     "label_mass": mass, "ms": round(ms, 1), "same_twice": same,
                     "state_chars": len(state["message"]), "reply": d2})
        verdict = "-" if p is None else ("capable" if p >= rv.ASKED_P else "local")
        ok = "-" if p is None else ("right" if (p >= rv.ASKED_P) == asks else "WRONG")
        print(f"{name:<28} asks={str(asks):<5} P(asked)="
              f"{'n/a' if p is None else f'{p:.4f}'}  mass={mass}  {ms:6.0f} ms  "
              f"same twice {same}  -> {verdict} ({ok})"
              + ("" if s2 == 200 else f"  HTTP {s2} {json.dumps(d2)[:200]}"), flush=True)
    right, n, rank, lo_pos, hi_neg = score(rows)
    ms = [r["ms"] for r in rows]
    print(f"right {right}/{n} at {rv.ASKED_P}  ranking {rank:.3f}  lowest yes-case P "
          f"{lo_pos}  highest no-case P {hi_neg}  ms {min(ms):.0f}-{max(ms):.0f}  "
          f"same twice {all(r['same_twice'] for r in rows)}", flush=True)
    with open(out_path, "w") as f:
        json.dump({"model": model, "question": rv.QUESTIONS["asked"], "bar": rv.ASKED_P,
                   "extra": thinking_off, "summary": {"right": right, "n": n, "ranking": rank,
                                                      "lowest_yes_p": lo_pos,
                                                      "highest_no_p": hi_neg},
                   "rows": rows}, f, indent=1)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
