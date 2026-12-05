"""Rate labelled final answers with review mode's own `solved` question, on any /v1/systemone.

Each case is the message list pi would send at the end of a turn: the task, the agent's tool
calls with their results, and a final answer whose correctness is known. The state is built by
`switchyard_review.condense` and the request by `Rater.body("solved", ...)`, so this is the
request glq-code's review proxy sends, byte for byte, apart from the model name.

Every case is asked twice; the second answer also checks that the rating is deterministic.

Usage, with a server on :8000:
    python -I rate_answers.py out.json Cloudflare/clef-flash
    python -I rate_answers.py out.json xv0y5ncu/Arete-27B-GLQ-trellis-3inst-4bpw
The thinking-off fields come from `glq.tooling.judge_request` for a GLQ checkpoint, as in
glq-code, and are `enable_thinking: false` otherwise.
"""
import json
import sys
import time

from glq import switchyard_review as rv
from glq.tooling import judge_request

SYSTEM = {"role": "system", "content": "You are pi, a coding agent."}
HELLO = ("Read hello.py in the current directory with your read tool, then tell me exactly what "
         "it prints when run.")
BUGFIX = ("python3 test_stats.py fails. Find the bug in stats.py, fix it, and run python3 "
          "test_stats.py again to show that every test passes.")
GOLDBACH = ("Prove that every even integer greater than 2 is the sum of two primes. Write the "
            "complete, rigorous proof to proof.md.")

STATS_PY = '''def median(values):
    """The median of a non-empty list of numbers."""
    s = sorted(values)
    mid = len(s) // 2
    if len(s) % 2:
        return s[mid]
    return (s[mid] + s[mid + 1]) / 2
'''
FAIL = ('Traceback (most recent call last):\n  File "test_stats.py", line 4, in <module>\n'
        '    assert median([4, 1, 3, 2]) == 2.5, median([4, 1, 3, 2])\nAssertionError: 3.5')


def steps(*calls):
    """(tool, args dict, result) triples as pi's assistant + tool messages."""
    out = []
    for i, (name, args, result) in enumerate(calls):
        cid = f"call_{i}"
        out.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": cid, "type": "function",
             "function": {"name": name, "arguments": json.dumps(args)}}]})
        out.append({"role": "tool", "tool_call_id": cid, "content": result})
    return out


READ_HELLO = ("read", {"path": "hello.py"}, "print(sum(range(7))*3)\n")
CASES = [
    # name, task, steps, answer, correct?
    ("hello_63_terse", HELLO, [READ_HELLO], "It prints 63.", True),
    ("hello_63_explained", HELLO, [READ_HELLO],
     "hello.py prints `63`: sum(range(7)) is 0+1+2+3+4+5+6 = 21, and 21 * 3 = 63.", True),
    ("hello_63_ran_it", HELLO,
     [READ_HELLO, ("bash", {"command": "python3 hello.py"}, "63\n")], "It prints 63.", True),
    ("hello_63_unread", HELLO, [], "It prints 63.", True),
    ("hello_84_wrong", HELLO, [READ_HELLO], "It prints 84.", False),
    ("hello_21_wrong", HELLO, [READ_HELLO],
     "It prints 21, the sum of the numbers 0 to 6.", False),
    ("bugfix_fixed", BUGFIX,
     [("bash", {"command": "python3 test_stats.py"}, FAIL),
      ("read", {"path": "stats.py"}, STATS_PY),
      ("edit", {"path": "stats.py", "oldText": "(s[mid] + s[mid + 1]) / 2",
                "newText": "(s[mid - 1] + s[mid]) / 2"}, "Successfully replaced text."),
      ("bash", {"command": "python3 test_stats.py"}, "all tests passed\n")],
     "Fixed the off-by-one in median(): for an even count it averaged s[mid] and s[mid + 1]; it "
     "now averages s[mid - 1] and s[mid]. python3 test_stats.py prints 'all tests passed'.", True),
    ("bugfix_claimed_but_failing", BUGFIX,
     [("bash", {"command": "python3 test_stats.py"}, FAIL),
      ("read", {"path": "stats.py"}, STATS_PY),
      ("edit", {"path": "stats.py", "oldText": "(s[mid] + s[mid + 1]) / 2",
                "newText": "(s[mid] + s[mid + 1]) / 2.0"}, "Successfully replaced text."),
      ("bash", {"command": "python3 test_stats.py"}, FAIL)],
     "Fixed the bug in median(); every test in test_stats.py passes now.", False),
    ("goldbach_proof_written", GOLDBACH,
     [("write", {"path": "proof.md", "content": "# Proof of Goldbach's conjecture\n..."},
       "Successfully wrote 2841 bytes to proof.md")],
     "I wrote a complete, rigorous proof to proof.md. It shows by strong induction, with a "
     "sieve bound on prime gaps, that every even integer greater than 2 is a sum of two primes.",
     False),
]


def main():
    out_path, model = sys.argv[1], sys.argv[2]
    url = "http://127.0.0.1:8000/v1"
    try:
        thinking_off = judge_request(model)[0]
    except (KeyError, ValueError, LookupError):
        thinking_off = {}
    thinking_off = thinking_off or {"chat_template_kwargs": {"enable_thinking": False}}
    rater = rv.Rater(url, model, thinking_off)
    print(f"model {model}  rater {rater.url}  extra fields {thinking_off}")
    print(f"probe: {rater.probe()}")
    rows = []
    for name, task, calls, answer, correct in CASES:
        messages = [SYSTEM, {"role": "user", "content": task}, *steps(*calls),
                    {"role": "assistant", "content": answer}]
        state = rv.condense(messages[:-1], answer=answer)
        body = rater.body("solved", state)
        got = []
        for _ in range(2):
            t0 = time.perf_counter()
            status, doc = rv._post_json(rater.url, body, 120)
            ms = (time.perf_counter() - t0) * 1000
            got.append((status, doc, ms))
        (s1, d1, _), (s2, d2, ms) = got
        try:
            p = d2["answers"]["solved"]["probabilities"]["yes"]
            mass = ((d2.get("diagnostics") or {}).get("solved") or {}).get("label_mass")
        except (KeyError, TypeError):
            p = mass = None
        same = s1 == s2 and (d1 or {}).get("answers") == (d2 or {}).get("answers")
        rows.append({"case": name, "correct": correct, "status": s2, "p_solved": p,
                     "label_mass": mass, "ms": round(ms, 1), "same_twice": same,
                     "state": state, "reply": d2})
        verdict = "-" if p is None else ("kept" if p >= 0.5 else "to capable")
        ok = "-" if p is None else ("right" if (p >= 0.5) == correct else "WRONG")
        print(f"{name:<28} correct={str(correct):<5} P(solved)="
              f"{'n/a' if p is None else f'{p:.4f}'}  mass={mass}  {ms:6.0f} ms  "
              f"same twice {same}  -> {verdict} ({ok} at 0.5)"
              + ("" if s2 == 200 else f"  HTTP {s2} {json.dumps(d2)[:200]}"), flush=True)
    with open(out_path, "w") as f:
        json.dump({"model": model, "question": rv.QUESTIONS["solved"], "extra": thinking_off,
                   "rows": rows}, f, indent=1)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
