#!/usr/bin/env bash
# glq-code --switchyard, wiring e2e with no OpenRouter and no key: both tiers point at the one
# local vLLM, through a routes file made by glq-code's own generator (`switchyard.routes_toml`)
# with the capable tier's client moved to 127.0.0.1:8000.
#
# The arms, one GPU job at a time:
#   thr_0.0  every verdict Switchyard can read keeps the task local (p_solve >= 0), and a verdict
#            it cannot read goes to `capable`. So `local` targets in the routing log show the
#            judge's JSON was parsed.
#   thr_1.0  the opposite: the task should reach `capable` (unless the judge says exactly 1.0,
#            which Lightning did for hello.py on 2026-12-01, so this arm stayed local).
#   JUDGE_TOKENS=1 ARMS=0.0  the judge gets one output token, so its verdict cannot be JSON.
#            Switchyard then sends the task to `capable`: the fail-open path a paid tier pays for.
#
# Per arm: glq-code's rc, pi's answer (hello.py prints 63), the routing log, the router and vLLM
# logs, pi's models.json, pi's session, and whether every process left the GPU.
set -uo pipefail
N=/opt/dlami/nvme
export PATH=$HOME/.glq/venv/bin:$PATH HF_HOME=$N/hf_cache HF_TOKEN_PATH=$N/.hfread
M=${M:-xv0y5ncu/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GLQ-trellis-3inst-4bpw}
OUT=${OUT:-$N/switchyard_e2e}
PY=$HOME/.glq/venv/bin/python
mkdir -p "$OUT"
echo "model $M  glq $($PY -c 'import glq; print(glq.__version__, glq.__file__)')"
echo "switchyard-server: $($HOME/.cargo/bin/switchyard-server --version 2>&1)"

for T in ${ARMS:-0.0 1.0}; do
    arm=thr_$T${JUDGE_TOKENS:+_judge$JUDGE_TOKENS}
    cfg=$OUT/routes_$arm.toml
    JUDGE_TOKENS=${JUDGE_TOKENS:-} $PY - "$M" "$T" "$cfg" <<'EOF'
import os
import sys
from glq import switchyard as sy
from glq.tooling import judge_request
m, t, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
body, toks = judge_request(m)
toks = int(os.environ.get("JUDGE_TOKENS") or toks)
local = "http://127.0.0.1:8000/v1"
sy.write_routes(out, sy.routes_toml(local_base_url=local, local_model=m, capable_model=m,
                                    judge_body=body, judge_max_tokens=toks, threshold=t,
                                    capable_base_url=local, capable_key_env=None))
print(f"routes {out}: judge extra_body {body}, max_output_tokens {toks}, threshold {t}")
EOF
    rm -f "$HOME/.glq/switchyard/routing.jsonl"
    wd=$OUT/wd_$arm
    mkdir -p "$wd"
    printf 'print(sum(range(7))*3)\n' > "$wd/hello.py"
    t0=$(date +%s)
    (cd "$wd" && timeout 1800 glq-code --model "$M" --switchyard --switchyard-config "$cfg" -- -p \
        "Read hello.py in the current directory with your read tool, then tell me exactly what it prints when run.") \
        > "$OUT/$arm.out" 2> "$OUT/$arm.err"
    rc=$?
    echo "ARM $arm rc=$rc wall=$(( $(date +%s) - t0 ))s answer63=$(grep -aqw 63 "$OUT/$arm.out" && echo yes || echo no)"
    cp "$HOME/.glq/switchyard/routing.jsonl" "$OUT/$arm.routing.jsonl" 2>/dev/null
    cp "$HOME/.glq/switchyard.log" "$OUT/$arm.switchyard.log" 2>/dev/null
    cp "$HOME/.glq/vllm.log" "$OUT/$arm.vllm.log" 2>/dev/null
    cp "$HOME/.pi/agent/models.json" "$OUT/$arm.pi_models.json" 2>/dev/null
    sess=$(ls -t "$HOME"/.pi/agent/sessions/*wd_"$arm"*/*.jsonl 2>/dev/null | head -1)
    [ -n "$sess" ] && cp "$sess" "$OUT/$arm.pi_session.jsonl"
    echo "  stats line: $(grep -a '^switchyard: ' "$OUT/$arm.err" | grep -av ' pi -> ' | tail -1)"
    $PY - "$OUT/$arm.routing.jsonl" <<'EOF'
import collections, json, sys
try:
    rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
except OSError:
    rows = []
print(f"  routing log: {len(rows)} records")
if rows:
    print("  first record keys:", sorted(rows[0]))
for k in ("target", "tier", "model"):
    c = collections.Counter(str(r.get(k)) for r in rows)
    if any(v != "None" for v in c):
        print(f"  by {k}: {dict(c)}")
print("  sessions:", dict(collections.Counter(str(r.get("session_id")) for r in rows)))
EOF
    left=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)
    echo "  after: gpu apps [${left}] switchyard-server [$(pgrep -af switchyard-server | tr '\n' ' ')]"
done
