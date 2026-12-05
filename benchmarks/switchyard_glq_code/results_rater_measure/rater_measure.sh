#!/bin/bash
# clef-flash GLQ 4 bpw as glq-code's review-mode rater: its total GPU footprint with a fixed
# 1 GiB KV pool (--kv-cache-memory-bytes, which skips vLLM's memory profiling) and image/video
# off, in two variants; then review mode's `solved` question on the 9 labelled answers, compared
# with the Hub smoke of the same build. One GPU job, one server at a time.
set -uo pipefail
N=/opt/dlami/nvme; OUT=$N/rater_measure; M=xv0y5ncu/clef-flash-GLQ-trellis-3inst-4bpw
export PATH=$HOME/.glq/venv/bin:$PATH HF_HOME=$N/hf_cache HF_TOKEN_PATH=$N/.hfread PYTHONUNBUFFERED=1
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "GPU busy"; exit 3; }
eval "$(python -I -c 'import shlex; from glq.supervisor import child_env; e = child_env(); print("export LD_LIBRARY_PATH=" + shlex.quote(e.get("LD_LIBRARY_PATH", "")))')"
echo "$(date -u +%FT%TZ) glq $(python -I -c 'import glq; print(glq.__version__, glq.__file__)') vllm $(python -I -c 'import vllm; print(vllm.__version__)')"
echo "GPU $(nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader)"
used() { nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits \
         | awk -F', ' '{s += $2} END {print s + 0}'; }
mkdir -p $OUT
for arm in limitmm lmonly; do
    case $arm in
        limitmm) MM=(--limit-mm-per-prompt '{"image": 0, "video": 0}') ;;
        lmonly) MM=(--language-model-only) ;;
    esac
    D=$OUT/$arm; mkdir -p $D
    echo "== $arm $(date -u +%FT%TZ)"
    t0=$(date +%s)
    vllm serve $M --quantization glq --dtype bfloat16 --max-model-len 16384 --max-num-seqs 1 \
        --kv-cache-memory-bytes 1G --gpu-memory-utilization 0.1 "${MM[@]}" > $D/vllm.log 2>&1 &
    VPID=$!; echo "vllm PID $VPID"
    ready=0
    for _ in $(seq 1800); do
        kill -0 $VPID 2>/dev/null || break
        curl -sf http://127.0.0.1:8000/health > /dev/null && { ready=1; break; }
        sleep 1
    done
    echo "ready=$ready after $(( $(date +%s) - t0 ))s"
    grep -ai "Resolved architecture\|Model loading took\|kv_cache_memory_bytes\|GPU KV cache size\|model runner\|CUDA graph\|embed_tokens\]\|Error" $D/vllm.log | cut -c1-240 | head -20
    echo "USED_MIB $arm after_ready $(used)"
    if [ $ready = 1 ]; then
        PYTHONPATH=$N/glq_review python -s $N/glq_review/benchmarks/switchyard_glq_code/rate_answers.py \
            $D/ratings.json $M
        echo "USED_MIB $arm after_ratings $(used)"
        python -I - "$M" <<'EOF'
import json, sys, time, urllib.request
model = sys.argv[1]
state = {"log": " ".join(f"line {i}: the build step finished and wrote its output." for i in range(9000))}
body = {"model": model, "state": state,
        "questions": {"solved": {"type": "noul", "instructions": "Did the build finish?"}},
        "chat_template_kwargs": {"enable_thinking": False}}
req = urllib.request.Request("http://127.0.0.1:8000/v1/systemone", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
t0 = time.perf_counter()
with urllib.request.urlopen(req, timeout=300) as r:
    doc = json.loads(r.read())
print(f"long request: {len(json.dumps(state))} state chars, HTTP {r.status}, "
      f"{(time.perf_counter() - t0) * 1000:.0f} ms, usage {doc.get('usage')}, "
      f"P(yes) {doc['answers']['solved']['probabilities']['yes']:.4f}")
EOF
        echo "USED_MIB $arm after_long $(used)"
    fi
    kill -TERM $VPID 2>/dev/null
    for _ in $(seq 90); do kill -0 $VPID 2>/dev/null || break; sleep 1; done
    sleep 3
    apps=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)
    echo "after $arm: gpu apps [$apps]"
    [ -z "$apps" ] || { echo "GPU_NOT_FREE"; echo "RATER_MEASURE_DONE rc=4"; exit 4; }
done
python -I - $N/evalsafe/clef4_hub_smoke/ratings.json $OUT/limitmm/ratings.json $OUT/lmonly/ratings.json <<'EOF'
import json, sys
ref, *arms = sys.argv[1:]
r = {x["case"]: x["p_solved"] for x in json.load(open(ref))["rows"]}
for path in arms:
    try:
        a = {x["case"]: x["p_solved"] for x in json.load(open(path))["rows"]}
    except FileNotFoundError:
        print(path, "missing"); continue
    d = max(abs(a[k] - r[k]) for k in r)
    same = all((a[k] >= 0.5) == (r[k] >= 0.5) for k in r)
    print(f"{path}: max |dP| vs Hub smoke {d:.4f}, decisions equal at 0.5: {same}")
EOF
echo "RATER_MEASURE_DONE rc=0 $(date -u +%FT%TZ)"
