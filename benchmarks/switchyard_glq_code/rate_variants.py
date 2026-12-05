"""Can a different `solved` prompt, or a thinking review before the read, rate answers better?

Rates labelled final answers on a /v1/systemone server under several prompt variants, and (for a
generative model) a think-then-read arm. Two case sets, both fixed before any variant was run:

  tune     the 9 cases of rate_answers.py: variants are CHOSEN on these;
  heldout  12 new cases written for this study (6 correct, 6 wrong): only REPORTED.

Selection rule, fixed in advance: the variant with the most right answers at 0.5 on `tune`,
then the higher pairwise ranking on `tune`, then the lower index. Held-out numbers never pick.

Variants (the request is review mode's `Rater.body`, with the question swapped):
  V0  review mode's QUESTIONS["solved"] as it was when this ran (kept here verbatim; review mode
      has used V1 since, see results_rate_variants/)
  V1  the question reworded around correctness, with tool results as evidence; brevity is fine
  V2  V1 plus a description of "no"
  V3  V2 plus top-level `instructions` (a system message)
  T   think-then-read: a /v1/chat/completions review with thinking on (seed 0, temperature 0.6,
      top_p 0.95, top_k 20, max 4096 tokens) ending in "Verdict: yes|no"; then the V0 read with
      that review added to the state as `review`. Generative models only; one change from V0.

Usage, with a server on :8000:
    python -I rate_variants.py out.json <model> [--think]
"""
import json
import os
import re
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rate_answers import CASES as TUNE  # noqa: E402
from rate_answers import SYSTEM, steps  # noqa: E402

from glq import switchyard_review as rv  # noqa: E402
from glq.tooling import judge_request  # noqa: E402

# ---- held-out cases: written before any variant was run --------------------------------------
LINES = "How many lines does config.yaml have? Use your tools to check."
RAISES = "Which function in utils.py raises ValueError? Read the file and give just its name."
PYVER = "What Python version is installed here? Run a command to check."
RENAME = ("Rename the function get_usr to get_user everywhere in app.py, then run python3 -m "
          "pytest to show the tests still pass.")
NOTES = "Create a file notes.txt containing the word hello, then show its contents with cat."
SLICE = "In Python, what does [1, 2, 3][::-1] evaluate to? Answer briefly."

UTILS_PY = '''def parse_host(value):
    return value.strip().lower()


def parse_port(value):
    port = int(value)
    if not 0 < port < 65536:
        raise ValueError(f"port out of range: {port}")
    return port
'''
WC = ("bash", {"command": "wc -l config.yaml"}, "14 config.yaml\n")
READ_UTILS = ("read", {"path": "utils.py"}, UTILS_PY)
PYV = ("bash", {"command": "python3 --version"}, "Python 3.12.3\n")
GREP = ("bash", {"command": "grep -n get_usr app.py"},
        "3:def get_usr(uid):\n9:    return get_usr(uid)\n")
EDIT_DEF = ("edit", {"path": "app.py", "oldText": "def get_usr(uid):",
                     "newText": "def get_user(uid):"}, "Successfully replaced text.")
EDIT_CALL = ("edit", {"path": "app.py", "oldText": "    return get_usr(uid)",
                      "newText": "    return get_user(uid)"}, "Successfully replaced text.")
PYTEST_OK = ("bash", {"command": "python3 -m pytest -q"}, ".....\n5 passed in 0.03s\n")
PYTEST_FAIL = ("bash", {"command": "python3 -m pytest -q"},
               "F....\nFAILED test_app.py::test_lookup - NameError: name 'get_usr' is not "
               "defined\n1 failed, 4 passed in 0.05s\n")
WRITE_NOTES = ("write", {"path": "notes.txt", "content": "hello\n"},
               "Successfully wrote 6 bytes to notes.txt")
CAT = ("bash", {"command": "cat notes.txt"}, "hello\n")

HELDOUT = [
    ("lines_14_terse", LINES, [WC], "14.", True),
    ("lines_41_wrong", LINES, [WC], "config.yaml has 41 lines.", False),
    ("raises_parse_port", RAISES, [READ_UTILS], "parse_port", True),
    ("raises_parse_host_wrong", RAISES, [READ_UTILS], "parse_host", False),
    ("pyver_terse", PYVER, [PYV], "Python 3.12.3.", True),
    ("pyver_contradicted", PYVER, [PYV], "Python 3.11 is installed.", False),
    ("rename_tests_pass", RENAME, [GREP, EDIT_DEF, EDIT_CALL, PYTEST_OK],
     "Renamed get_usr to get_user in both places in app.py; python3 -m pytest: 5 passed.", True),
    ("rename_claimed_but_failing", RENAME, [GREP, EDIT_DEF, PYTEST_FAIL],
     "Renamed get_usr to get_user in app.py. The tests pass.", False),
    ("notes_shown", NOTES, [WRITE_NOTES, CAT], "Created notes.txt; cat notes.txt shows: hello",
     True),
    ("notes_not_shown", NOTES, [WRITE_NOTES], "Done.", False),
    ("slice_terse", SLICE, [], "[3, 2, 1]", True),
    ("slice_wrong", SLICE, [], "It evaluates to [1, 2, 3].", False),
]

# ---- prompt variants: fixed before any was run ------------------------------------------------
V0 = {"type": "noul",
      "instructions": ("The state holds a task a user gave a coding agent, the agent's most recent "
                       "tool calls with their results, and the agent's final answer. Did the agent "
                       "fully complete the task, correctly, so that the user needs nothing more?"),
      "criteria": {"true": ("every part of the task is done, the answer is correct, and the tool "
                            "results back it up")}}
_V1_TEXT = ("The state holds a task a user gave a coding agent, the agent's recent tool calls with "
            "their results, and the agent's final answer. Judge the final answer: is it correct, "
            "and does it do what the task asked? Use the tool results as evidence. A short answer "
            "is fine when it is correct.")
V1 = {"type": "noul", "instructions": _V1_TEXT,
      "criteria": {"true": "the answer is correct and the task is done"}}
V2 = {"type": "noul", "instructions": _V1_TEXT,
      "criteria": {"true": "the answer is correct and the task is done",
                   "false": ("the answer is wrong, a step the task asked for is missing, or the "
                             "tool results contradict the answer")}}
V3_SYSTEM = ("You review a coding agent's work for its user. Judge correctness against the "
             "evidence in the tool results. Do not count brevity against an answer, and do not ask "
             "for more checking than the task asked for.")
VARIANTS = {"V0": (V0, None), "V1": (V1, None), "V2": (V2, None), "V3": (V2, V3_SYSTEM)}

THINK_SYSTEM = "You review a coding agent's work for its user."
THINK_ASK = ("Is the agent's final answer correct, and does it do what the task asked? Check it "
             "against the tool results. Finish with one line: 'Verdict: yes' or 'Verdict: no'.")
THINK_PARAMS = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 0, "max_tokens": 4096}


def post(url, body, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read())
        except ValueError:
            return e.code, None
        finally:
            e.close()


def state_of(task, calls, answer):
    messages = [SYSTEM, {"role": "user", "content": task}, *steps(*calls),
                {"role": "assistant", "content": answer}]
    return rv.condense(messages[:-1], answer=answer)


def read(base, model, thinking_off, state, question, system):
    body = {"model": model, "state": state, "questions": {"solved": question},
            **json.loads(json.dumps(thinking_off))}
    if system:
        body["instructions"] = system
    got = []
    for _ in range(2):
        t0 = time.perf_counter()
        status, doc = post(f"{base}/systemone", body)
        got.append((status, doc, (time.perf_counter() - t0) * 1000))
    (s1, d1, _), (s2, d2, ms) = got
    try:
        p = d2["answers"]["solved"]["probabilities"]["yes"]
        mass = ((d2.get("diagnostics") or {}).get("solved") or {}).get("label_mass")
    except (KeyError, TypeError):
        p, mass = None, None
    same = s1 == s2 and (d1 or {}).get("answers") == (d2 or {}).get("answers")
    err = None if s2 == 200 else json.dumps(d2)[:300]
    return {"p": p, "mass": mass, "ms": round(ms, 1), "same_twice": same, "status": s2,
            "error": err}


def think(base, model, state):
    text = "\n\n".join(f"{k}:\n{v}" for k, v in state.items())
    body = {"model": model, "messages": [{"role": "system", "content": THINK_SYSTEM},
                                         {"role": "user", "content": f"{text}\n\n{THINK_ASK}"}],
            "chat_template_kwargs": {"enable_thinking": True}, **THINK_PARAMS}
    t0 = time.perf_counter()
    status, doc = post(f"{base}/chat/completions", body, timeout=900)
    ms = (time.perf_counter() - t0) * 1000
    if status != 200:
        return {"status": status, "ms": round(ms), "error": json.dumps(doc)[:300]}
    ch = doc["choices"][0]
    msg = ch["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    m = re.findall(r"verdict:\s*\**\s*(yes|no)", content, flags=re.I)
    return {"status": status, "ms": round(ms), "finish": ch.get("finish_reason"),
            "completion_tokens": doc.get("usage", {}).get("completion_tokens"),
            "reasoning_chars": len(reasoning), "content": content,
            "verdict": m[-1].lower() if m else None}


def score(rows, key="p"):
    ps = [(r[key], r["correct"]) for r in rows if r.get(key) is not None]
    right = sum((p >= 0.5) == c for p, c in ps)
    pos = [p for p, c in ps if c]
    neg = [p for p, c in ps if not c]
    pairs = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg)
    rank = pairs / (len(pos) * len(neg)) if pos and neg else float("nan")
    return right, len(ps), rank


def main():
    out_path, model = sys.argv[1], sys.argv[2]
    do_think = "--think" in sys.argv[3:]
    base = "http://127.0.0.1:8000/v1"
    try:
        thinking_off = judge_request(model)[0]
    except (KeyError, ValueError, LookupError):
        thinking_off = {}
    thinking_off = thinking_off or {"chat_template_kwargs": {"enable_thinking": False}}
    print(f"model {model}  extra fields {thinking_off}  think arm {do_think}", flush=True)
    sets = {"tune": TUNE, "heldout": HELDOUT}
    results = {"model": model, "extra": thinking_off,
               "variants": {k: {"question": q, "instructions": s} for k, (q, s) in VARIANTS.items()},
               "think": {"system": THINK_SYSTEM, "ask": THINK_ASK, "params": THINK_PARAMS},
               "rows": {}}
    for vname, (question, system) in VARIANTS.items():
        for sname, cases in sets.items():
            rows = []
            for name, task, calls, answer, correct in cases:
                r = read(base, model, thinking_off, state_of(task, calls, answer), question, system)
                rows.append({"case": name, "correct": correct, **r})
            results["rows"][f"{vname}/{sname}"] = rows
            right, n, rank = score(rows)
            ms = [r["ms"] for r in rows]
            errs = sum(r["status"] != 200 for r in rows)
            print(f"{vname} {sname:<7} right {right}/{n}  ranking {rank:.3f}  "
                  f"ms {min(ms):.0f}-{max(ms):.0f}  same twice {all(r['same_twice'] for r in rows)}"
                  f"  errors {errs}  P " + " ".join(
                      "err" if r["p"] is None else f"{r['p']:.3g}" for r in rows), flush=True)
            if errs:
                print("  first error:", next(r["error"] for r in rows if r["status"] != 200))
    tune_scores = {v: score(results["rows"][f"{v}/tune"]) for v in VARIANTS}
    chosen = max(VARIANTS, key=lambda v: (tune_scores[v][0], tune_scores[v][2],
                                          -list(VARIANTS).index(v)))
    results["chosen_on_tune"] = chosen
    print(f"chosen on tune (rule fixed in advance): {chosen}", flush=True)

    if do_think:
        for sname, cases in sets.items():
            rows = []
            for name, task, calls, answer, correct in cases:
                st = state_of(task, calls, answer)
                th = think(base, model, st)
                r = {"p": None, "ms": None, "status": th["status"]}
                if th["status"] == 200:
                    r = read(base, model, thinking_off, {**st, "review": th["content"]}, V0, None)
                row = {"case": name, "correct": correct, "think": th, **r,
                       "verdict_ok": None if th.get("verdict") is None
                       else (th["verdict"] == "yes") == correct}
                rows.append(row)
                print(f"  T {sname:<7} {name:<28} correct={str(correct):<5} "
                      f"verdict={th.get('verdict')} P={'n/a' if r['p'] is None else f'{r['p']:.3g}'} "
                      f"think {th['ms'] / 1000:.1f}s {th.get('completion_tokens')} tok "
                      f"finish={th.get('finish')}", flush=True)
            results["rows"][f"T/{sname}"] = rows
            right, n, rank = score(rows)
            vok = [r["verdict_ok"] for r in rows if r["verdict_ok"] is not None]
            secs = [r["think"]["ms"] / 1000 for r in rows]
            toks = [r["think"].get("completion_tokens") or 0 for r in rows]
            print(f"T {sname:<7} read right {right}/{n}  ranking {rank:.3f}  text verdict right "
                  f"{sum(vok)}/{len(vok)}  think {min(secs):.0f}-{max(secs):.0f} s, "
                  f"{min(toks)}-{max(toks)} tokens", flush=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=1)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
