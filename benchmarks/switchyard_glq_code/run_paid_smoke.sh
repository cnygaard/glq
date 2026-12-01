#!/usr/bin/env bash
# glq-code --switchyard against OpenRouter for real: the generated routes file, the catalog
# check, the key check and Switchyard's dry run, with --switchyard-model naming a paid model.
#
# The key is read from a 0600 file into the environment here and never echoed; nothing in this
# script runs under `set -x`. glq-code passes it to switchyard-server through the environment.
#
# Arms, one GPU job at a time:
#   A_hello      hello.py at the default threshold (0.5): expected to stay local.
#   B_bugfix     a failing test to fix, default threshold: whatever the judge decides.
#   C_bugfix_1.0 the same task at threshold 1.0: OpenRouter answers unless the judge says 1.0.
#   D_forced     the same task through a generated file with the real OpenRouter tier but a judge
#                capped at 1 output token: its verdict cannot parse, so OpenRouter answers. On
#                2026-12-01 Lightning rated A, B and C all 1.0, so D is the arm that reaches it.
# ONLY="D_forced" (space-separated arm names) runs a subset.
set -uo pipefail
N=/opt/dlami/nvme
export PATH=$HOME/.glq/venv/bin:$PATH HF_HOME=$N/hf_cache HF_TOKEN_PATH=$N/.hfread
# A same-second, same-length edit to stats.py would otherwise run from stale bytecode.
export PYTHONDONTWRITEBYTECODE=1
read -r OPENROUTER_API_KEY < "$N/.openrouter"
export OPENROUTER_API_KEY
M=${M:-xv0y5ncu/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GLQ-trellis-3inst-4bpw}
SLUG=${SLUG:?set SLUG to the OpenRouter model id}
OUT=${OUT:-$N/switchyard_paid}
PY=$HOME/.glq/venv/bin/python
mkdir -p "$OUT"
echo "model $M  capable $SLUG  glq $($PY -c 'import glq; print(glq.__version__)')"

HELLO="Read hello.py in the current directory with your read tool, then tell me exactly what it prints when run."
BUGFIX="python3 test_stats.py fails. Find the bug in stats.py, fix it, and run python3 test_stats.py again to show that every test passes."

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

run_arm() {
    local arm=$1 prompt=$2; shift 2
    local wd=$OUT/wd_$arm
    mkdir -p "$wd"
    rm -f "$HOME/.glq/switchyard/routing.jsonl"
    local t0; t0=$(date +%s)
    (cd "$wd" && timeout 1800 glq-code --model "$M" --switchyard "$@" \
        -- -p "$prompt") > "$OUT/$arm.out" 2> "$OUT/$arm.err"
    local rc=$?
    echo "ARM $arm rc=$rc wall=$(( $(date +%s) - t0 ))s"
    [ -f "$OUT/$arm.routes.toml" ] ||
        cp "$HOME/.glq/switchyard/routes.toml" "$OUT/$arm.routes.toml" 2>/dev/null
    cp "$HOME/.glq/switchyard/routing.jsonl" "$OUT/$arm.routing.jsonl" 2>/dev/null
    cp "$HOME/.glq/switchyard.log" "$OUT/$arm.switchyard.log" 2>/dev/null
    cp "$HOME/.glq/vllm.log" "$OUT/$arm.vllm.log" 2>/dev/null
    cp "$HOME/.pi/agent/models.json" "$OUT/$arm.pi_models.json" 2>/dev/null
    local sess; sess=$(ls -t "$HOME"/.pi/agent/sessions/*wd_"$arm"*/*.jsonl 2>/dev/null | head -1)
    [ -n "$sess" ] && cp "$sess" "$OUT/$arm.pi_session.jsonl"
    echo "  stats line: $(grep -a '^switchyard: ' "$OUT/$arm.err" | grep -av ' pi -> ' | tail -1)"
    $PY - "$OUT/$arm.routing.jsonl" <<'EOF'
import collections, json, sys
try:
    rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
except OSError:
    rows = []
calls = [r for r in rows if "target" in r]
print(f"  routing log: {len(calls)} calls,", dict(collections.Counter(r["target"] for r in calls)))
for r in rows:
    if "outcome" in r:
        print("  verdict:", json.dumps(r["outcome"].get("evidence")))
for r in calls:
    print(f"    {r['target']:<8} {r['model']:<40} in {r['prompt_tokens']:>6} out "
          f"{r['completion_tokens']:>5} reasoning {r.get('reasoning_tokens')} cost {r.get('cost')}")
EOF
    # the key must not have been written anywhere glq-code or pi wrote
    for f in "$OUT/$arm.routes.toml" "$OUT/$arm.pi_models.json" "$OUT/$arm.err" "$OUT/$arm.out"; do
        grep -qF "$OPENROUTER_API_KEY" "$f" 2>/dev/null && echo "  KEY FOUND IN $f"
    done
    echo "  after: gpu apps [$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)]" \
         "switchyard-server [$(pgrep -af switchyard-server | tr '\n' ' ')]"
}

wanted() { [ -z "${ONLY:-}" ] || [[ " $ONLY " == *" $1 "* ]]; }

if wanted A_hello; then
    mkdir -p "$OUT/wd_A_hello" && printf 'print(sum(range(7))*3)\n' > "$OUT/wd_A_hello/hello.py"
    run_arm A_hello "$HELLO" --switchyard-model "$SLUG"
fi
if wanted B_bugfix; then
    mkdir -p "$OUT/wd_B_bugfix" && setup_bugfix "$OUT/wd_B_bugfix"
    run_arm B_bugfix "$BUGFIX" --switchyard-model "$SLUG"
    echo "  B: $(cd "$OUT/wd_B_bugfix" && python3 test_stats.py 2>&1 | tail -1)"
fi
if wanted C_bugfix_1.0; then
    mkdir -p "$OUT/wd_C_bugfix_1.0" && setup_bugfix "$OUT/wd_C_bugfix_1.0"
    run_arm C_bugfix_1.0 "$BUGFIX" --switchyard-model "$SLUG" --switchyard-threshold 1.0
    echo "  C: $(cd "$OUT/wd_C_bugfix_1.0" && python3 test_stats.py 2>&1 | tail -1)"
fi
if wanted D_forced; then
    # glq-code's own generator with every default (OpenRouter, OPENROUTER_API_KEY), except a
    # judge that cannot finish its JSON.
    $PY - "$M" "$SLUG" "$OUT/D_forced.routes.toml" <<'PYEOF'
import sys
from glq import switchyard as sy
from glq.tooling import judge_request
m, slug, out = sys.argv[1:4]
body, _ = judge_request(m)
sy.write_routes(out, sy.routes_toml(local_base_url="http://127.0.0.1:8000/v1", local_model=m,
                                    capable_model=slug, judge_body=body, judge_max_tokens=1))
PYEOF
    mkdir -p "$OUT/wd_D_forced" && setup_bugfix "$OUT/wd_D_forced"
    run_arm D_forced "$BUGFIX" --switchyard-config "$OUT/D_forced.routes.toml"
    echo "  D: $(cd "$OUT/wd_D_forced" && python3 test_stats.py 2>&1 | tail -1)"
fi
