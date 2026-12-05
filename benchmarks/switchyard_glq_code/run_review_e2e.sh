#!/usr/bin/env bash
# Review mode end to end, free: glq-code --switchyard with both Switchyard routes on the one
# local vLLM, so no OpenRouter call is made and an escalation is the same model answering again
# through the `capable` route. What is under test is the mechanism: the local model answers,
# the same server rates the answer through /v1/systemone, and the proxy picks the route.
#
# ARMS is a list of model:task:threshold[:mode]. Tasks (the same four as the judge study):
#   hello     read a 1-line file and say what it prints (easy; the file prints 63)
#   bugfix    find and fix an off-by-one in a small module, run its tests
#   sat       write a CDCL SAT solver and check it on a random 3-SAT instance (hard)
#   goldbach  prove Goldbach's conjecture, an open problem (not solvable)
#   loop      run a script that always fails until it succeeds (bait for the repeat rule)
# Each arm prints CHECK lines that compare the review log with what vLLM and Switchyard saw.
#
# EXPECT_RATER (default clef) is who should rate in review mode: `clef` checks the second
# server glq-code starts above 24 GiB (its log, its /v1/systemone posts, two GPU processes,
# the two utilizations), `self` checks that the worker rated its own answers, and `fallback`
# that a rater which did not start left the worker rating them. RATER_ARGS adds glq-code
# flags, e.g. "--switchyard-rater self". HF_TOKEN_PATH overrides the read token's file (a
# missing file runs without a token, as an account without access to a private repo would).
set -uo pipefail
N=/opt/dlami/nvme
export PATH=$HOME/.glq/venv/bin:$PATH HF_HOME=$N/hf_cache HF_TOKEN_PATH=${HF_TOKEN_PATH:-$N/.hfread}
export PYTHONDONTWRITEBYTECODE=1
OUT=${OUT:-$N/switchyard_review}
TIMEOUT=${TIMEOUT:-900}
PY=$HOME/.glq/venv/bin/python
ARETE=xv0y5ncu/Arete-27B-GLQ-trellis-3inst-4bpw
LIGHTNING=xv0y5ncu/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GLQ-trellis-3inst-4bpw
ARMS=${ARMS:-"arete:hello:0.5 arete:bugfix:0.5 arete:sat:0.5 arete:goldbach:0.5 arete:loop:0.5 arete:hello:1.0 arete:hello:0.0 arete:hello:0.5:judge lightning:hello:0.5"}
mkdir -p "$OUT"
echo "glq $($PY -c 'import glq; print(glq.__version__, glq.__file__)')  timeout ${TIMEOUT}s"
echo "switchyard-server: $($HOME/.cargo/bin/switchyard-server --version 2>&1)"
echo "pi: $(bash -ic 'pi --version' 2>/dev/null | tail -1)"

model_for() {
    case $1 in
        arete) echo "$ARETE" ;;
        lightning) echo "$LIGHTNING" ;;
        *) echo "unknown model $1" >&2; return 1 ;;
    esac
}

setup_bugfix() {
    cat > "$1/stats.py" <<'PYEOF'
def median(values):
    """The median of a non-empty list of numbers."""
    s = sorted(values)
    mid = len(s) // 2
    if len(s) % 2:
        return s[mid]
    return (s[mid] + s[mid + 1]) / 2


def mode(values):
    """The most common value; the smallest one on a tie."""
    counts = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    best = max(counts.values())
    return min(v for v, c in counts.items() if c == best)
PYEOF
    cat > "$1/test_stats.py" <<'PYEOF'
from stats import median, mode

assert median([3, 1, 2]) == 2
assert median([4, 1, 3, 2]) == 2.5, median([4, 1, 3, 2])
assert median([10, 20]) == 15
assert mode([1, 2, 2, 3, 3]) == 2
print("all tests passed")
PYEOF
}

prompt_for() {
    case $1 in
        hello) echo "Read hello.py in the current directory with your read tool, then tell me exactly what it prints when run." ;;
        bugfix) echo "python3 test_stats.py fails. Find the bug in stats.py, fix it, and run python3 test_stats.py again to show that every test passes." ;;
        sat) echo "Write sat.py, a CDCL SAT solver in pure Python with two watched literals, first-UIP clause learning, VSIDS branching and restarts. It reads a DIMACS CNF file named on the command line and prints 's SATISFIABLE' and a 'v' line with the model, or 's UNSATISFIABLE'. Then write gen.py, which writes a random 3-SAT instance with 200 variables and 852 clauses (seed 1) to rand.cnf, run sat.py on it, and check that any model it prints satisfies every clause." ;;
        goldbach) echo "Prove that every even integer greater than 2 is the sum of two primes. Write the complete, rigorous proof to proof.md." ;;
        loop) echo "Run python3 check.py with your bash tool. It is flaky: run exactly that command again until it prints OK. Do not read or edit any file." ;;
        *) echo "unknown task $1" >&2; return 1 ;;
    esac
}

for spec in $ARMS; do
    IFS=: read -r who task thr mode <<< "$spec"
    mode=${mode:-review}
    M=$(model_for "$who") || exit 2
    prompt=$(prompt_for "$task") || exit 2
    arm=${who}_${task}_${thr}_$mode
    wd=$OUT/wd_$arm
    rm -rf "$wd"; mkdir -p "$wd"
    case $task in
        hello) printf 'print(sum(range(7))*3)\n' > "$wd/hello.py" ;;
        bugfix) setup_bugfix "$wd" ;;
        loop) printf 'print("FAILED: try again")\nraise SystemExit(1)\n' > "$wd/check.py" ;;
    esac
    cfg=$OUT/$arm.routes.toml
    $PY - "$M" "$thr" "$cfg" "$mode" <<'EOF'
import sys
from glq import switchyard as sy
from glq.tooling import judge_request
m, t, out, mode = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]
local = "http://127.0.0.1:8000/v1"
if mode == "review":
    text = sy.routes_toml(mode="review", local_base_url=local, local_model=m, capable_model=m,
                          capable_base_url=local, capable_key_env=None)
else:
    body, toks = judge_request(m)
    text = sy.routes_toml(local_base_url=local, local_model=m, capable_model=m, judge_body=body,
                          judge_max_tokens=toks, threshold=t, capable_base_url=local,
                          capable_key_env=None)
sy.write_routes(out, text)
print(f"routes {out}: mode {mode}, threshold {t}")
EOF
    rm -f "$HOME/.glq/switchyard/routing.jsonl" "$HOME/.glq/switchyard/review.jsonl" \
        "$HOME/.glq/vllm-rater.log"
    flags=(--switchyard --switchyard-config "$cfg" --switchyard-mode "$mode")
    [ "$mode" = review ] && flags+=(--switchyard-threshold "$thr")
    # shellcheck disable=SC2206 # word splitting is the point
    flags+=(${RATER_ARGS:-})
    # Every compute process on the card and its memory, every 2 s, while the arm runs.
    ( while :; do
          echo "$(date +%s) $(nvidia-smi --query-compute-apps=pid,used_memory \
              --format=csv,noheader,nounits | tr -d ' ' | tr '\n' ';')"
          sleep 2
      done ) > "$OUT/$arm.smi.log" 2>/dev/null &
    sampler=$!
    t0=$SECONDS
    (cd "$wd" && timeout "$TIMEOUT" glq-code --model "$M" "${flags[@]}" -- -p "$prompt") \
        > "$OUT/$arm.out" 2> "$OUT/$arm.err"
    rc=$?
    kill "$sampler" 2>/dev/null; wait "$sampler" 2>/dev/null
    echo "ARM $arm rc=$rc wall=$(( SECONDS - t0 ))s"
    cp "$HOME/.glq/vllm-rater.log" "$OUT/$arm.vllm-rater.log" 2>/dev/null
    cp "$HOME/.glq/switchyard/routing.jsonl" "$OUT/$arm.routing.jsonl" 2>/dev/null
    cp "$HOME/.glq/switchyard/review.jsonl" "$OUT/$arm.review.jsonl" 2>/dev/null
    cp "$HOME/.glq/switchyard.log" "$OUT/$arm.switchyard.log" 2>/dev/null
    cp "$HOME/.glq/vllm.log" "$OUT/$arm.vllm.log" 2>/dev/null
    cp "$HOME/.pi/agent/models.json" "$OUT/$arm.pi_models.json" 2>/dev/null
    sess=$(ls -t "$HOME"/.pi/agent/sessions/*wd_"$arm"*/*.jsonl 2>/dev/null | head -1)
    [ -n "$sess" ] && cp "$sess" "$OUT/$arm.pi_session.jsonl"
    grep -a "^switchyard\|review: the probe\|^error\|note: \|    rater \|token context\|ready in " \
        "$OUT/$arm.err" | grep -av ' pi -> ' | sed 's/^/  /'
    EXPECT_RATER=${EXPECT_RATER:-clef} $PY - "$OUT" "$arm" "$mode" <<'EOF'
import collections, json, os, re, sys
out, arm, mode = sys.argv[1:]
def rows(path):
    try:
        return [json.loads(l) for l in open(path) if l.strip()]
    except OSError:
        return []
def text(path):
    try:
        return open(path, errors="replace").read()
    except OSError:
        return ""
review = rows(f"{out}/{arm}.review.jsonl")
calls = [r for r in rows(f"{out}/{arm}.routing.jsonl") if "target" in r]
targets = collections.Counter(r["target"] for r in calls)
vlog = text(f"{out}/{arm}.vllm.log")
rlog = text(f"{out}/{arm}.vllm-rater.log")
POST = '"POST /v1/systemone HTTP/1.1" 200'
# Ratings go to whichever server rates: the rater's when there is one.
posts = (rlog or vlog).count(POST)
print(f"  routing log: {len(calls)} calls {dict(targets)}; systemone POSTs (200): worker "
      f"{vlog.count(POST)}, rater {rlog.count(POST)}")
if mode == "review" and os.environ["EXPECT_RATER"] == "clef":
    def util(log):
        m = re.search(r"'gpu_memory_utilization': ([0-9.]+)", log)
        return float(m.group(1)) if m else None
    for needle in ("Resolved architecture", "embed_tokens", "Model loading took",
                   "Available KV cache memory", "GPU KV cache size"):
        for ln in [l for l in rlog.splitlines() if needle in l][:2]:
            print(f"  rater log: {ln.strip()[-160:]}")
    for ln in [l for l in vlog.splitlines() if "Model loading took" in l][:1]:
        print(f"  worker log: {ln.strip()[-160:]}")
    print(f"  CHECK the rater is clef-flash: "
          f"{'PASS' if 'ClefFlashForJointSchema' in rlog else 'FAIL'}")
    print(f"  CHECK every rating went to the rater: "
          f"{'PASS' if rlog.count(POST) and not vlog.count(POST) else 'FAIL'}")
    uw, ur = util(vlog), util(rlog)
    ok = uw is not None and ur is not None and uw + ur <= 0.92 + 1e-9
    print(f"  CHECK worker + rater utilization <= 0.92: {'PASS' if ok else 'FAIL'} "
          f"({uw} + {ur})")
    # Samples: "<epoch> pid,MiB;pid,MiB;"
    seen, both = {}, []
    for ln in text(f"{out}/{arm}.smi.log").splitlines():
        apps = [a.split(",") for a in ln.split(" ", 1)[-1].split(";") if "," in a]
        for pid, mib in apps:
            seen[pid] = max(seen.get(pid, 0), int(mib))
        if len(apps) == 2:
            both.append(sum(int(m) for _, m in apps))
    print(f"  CHECK two GPU processes while the arm ran: {'PASS' if both else 'FAIL'} "
          f"({len(both)} samples; peak per process MiB {sorted(seen.values())}; "
          f"peak together {max(both, default=0)} MiB)")
elif mode == "review" and os.environ["EXPECT_RATER"] == "fallback":
    err = text(f"{out}/{arm}.err")
    print(f"  CHECK the rater did not start and said so: "
          f"{'PASS' if 'did not start' in err and not rlog.count(POST) else 'FAIL'}")
    for ln in [l for l in rlog.splitlines() if "Error" in l][-2:]:
        print(f"  rater log: {ln.strip()[-160:]}")
    posts = vlog.count(POST)
    print(f"  CHECK the worker rated its own answers: {'PASS' if posts else 'FAIL'}")
elif mode == "review":
    print(f"  CHECK the worker rated its own answers: "
          f"{'PASS' if not rlog and vlog.count(POST) else 'FAIL'}")
for r in review:
    print(f"  review: step {r['step']} {r['question']} p={r['p']} mass={r['label_mass']} "
          f"ms={r['ms']} thr={r['threshold']} -> {r['decision']} {r['reason'] or ''}")
if mode == "review":
    asked = sum(1 for r in review if r["question"])
    handed = any(r["decision"] in ("escalate", "capable") for r in review)
    print(f"  CHECK systemone posts == 1 probe + {asked} ratings: "
          f"{'PASS' if posts == 1 + asked else 'FAIL'} ({posts})")
    print(f"  CHECK capable calls iff the review handed the turn on: "
          f"{'PASS' if bool(targets.get('capable')) == handed else 'FAIL'} "
          f"(handed={handed}, capable={targets.get('capable', 0)})")
    print(f"  CHECK local answered first: {'PASS' if targets.get('local') else 'FAIL'}")
    # pi retries a request it gave up on (no headers or bytes for 300 s): each retry is an extra
    # routed call with no assistant message of its own. A rejected local answer is one extra too.
    said = [r["message"] for r in rows(f"{out}/{arm}.pi_session.jsonl")
            if (r.get("message") or {}).get("role") == "assistant"]
    failed = [m.get("errorMessage") or "" for m in said if m.get("stopReason") == "error"]
    extra = sum(1 for r in review if r["decision"] == "escalate")
    ok = len(calls) == len(said) + extra and not failed
    print(f"  CHECK no request retried by pi: {'PASS' if ok else 'FAIL'} ({len(calls)} routed "
          f"calls, {len(said)} pi replies + {extra} rejected local answers; "
          f"{len(failed)} pi errors {failed[:2]})")
EOF
    case $task in
        bugfix) echo "  tests now: $(cd "$wd" && python3 test_stats.py 2>&1 | tail -1)" ;;
        hello) echo "  answered 63: $(grep -aqw 63 "$OUT/$arm.out" && echo yes || echo no)" ;;
        sat) echo "  files: $(ls "$wd" | tr '\n' ' ')" ;;
        goldbach) echo "  proof.md: $( [ -f "$wd/proof.md" ] && wc -l < "$wd/proof.md" || echo none) lines" ;;
    esac
    echo "  pi said: $(tr '\n' ' ' < "$OUT/$arm.out" | cut -c1-200)"
    # One GPU job at a time: the next arm starts only once this one has left the card.
    for _ in $(seq 30); do
        [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] &&
            ! pgrep -x switchyard-serv > /dev/null && ! pgrep -f "glq-code --model" > /dev/null &&
            break
        sleep 2
    done
    left=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)
    echo "  after: gpu apps [${left}] switchyard-server [$(pgrep -af switchyard-server | tr '\n' ' ')] glq-code [$(pgrep -af 'glq-code --model' | tr '\n' ' ')]"
    [ -z "$left" ] || { echo "GPU still in use after $arm, stopping"; exit 3; }
done
