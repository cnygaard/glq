#!/usr/bin/env bash
# Serve one model with vLLM, rate the labelled final answers in rate_answers.py through its
# /v1/systemone (review mode's own `solved` question), then stop the server and check the card
# is free. One GPU job at a time: run it only when nothing else holds the GPU.
#   M=Cloudflare/clef-flash (default): the user's command, `vllm serve ... --max-model-len 16384`
#   M=xv0y5ncu/Arete-27B-GLQ-trellis-3inst-4bpw: glq-code's serve flags for Arete (32 GB card,
#     read from its process 2026-12-02), as in run_systemone.sh
set -uo pipefail
N=/opt/dlami/nvme
export PATH=$HOME/.glq/venv/bin:$PATH HF_HOME=$N/hf_cache HF_TOKEN_PATH=$N/.hfread
M=${M:-Cloudflare/clef-flash}
case $M in
    Cloudflare/clef-flash) DEFAULT_ARGS='--max-model-len 16384' ;;
    *) DEFAULT_ARGS='--quantization glq --dtype bfloat16 --port 8000 --gpu-memory-utilization 0.798 --max-model-len 65536 --max-num-seqs 1 --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 --language-model-only --override-generation-config {"temperature":1.0,"top_k":20,"top_p":0.95}' ;;
esac
SERVE_ARGS=${SERVE_ARGS:-$DEFAULT_ARGS}
OUT=${OUT:-$N/rate_answers/${M##*/}}
# The driver: rate_answers.py (default) or rate_variants.py; RATER_ARGS go after its two args.
RATER=${RATER:-rate_answers.py}
RATER_ARGS=${RATER_ARGS:-}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "GPU busy"; exit 3; }
# The library path glq-code gives vLLM: torch's cuDNN ahead of the AMI's.
eval "$(python -I -c 'import shlex; from glq.supervisor import child_env; e = child_env(); print("export LD_LIBRARY_PATH=" + shlex.quote(e.get("LD_LIBRARY_PATH", "")) + " PYTHONUNBUFFERED=1")')"
echo "model $M"
echo "serve args $SERVE_ARGS"

t0=$(date +%s)
# shellcheck disable=SC2086  # SERVE_ARGS is a flag list
vllm serve "$M" $SERVE_ARGS > "$OUT/vllm.log" 2>&1 &
VPID=$!
echo "vllm PID $VPID"
ready=0
for _ in $(seq 1500); do
    kill -0 "$VPID" 2>/dev/null || break
    curl -sf http://127.0.0.1:8000/health > /dev/null && { ready=1; break; }
    sleep 1
done
echo "ready=$ready after $(( $(date +%s) - t0 ))s"
grep -a "Resolved architecture\|Model loading took\|KV cache size\|ERROR" "$OUT/vllm.log" \
    | cut -c1-220 | head -8
echo "GPU used after load: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
rc=1
if [ "$ready" = 1 ]; then
    # shellcheck disable=SC2086  # RATER_ARGS is a flag list
    python -I "$HERE/$RATER" "$OUT/ratings.json" "$M" $RATER_ARGS
    rc=$?
fi
kill -TERM "$VPID" 2>/dev/null
for _ in $(seq 90); do kill -0 "$VPID" 2>/dev/null || break; sleep 1; done
sleep 2
left=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)
echo "after: gpu apps [${left}]"
grep -ac '"POST /v1/systemone HTTP/1.1" 200' "$OUT/vllm.log" | sed 's/^/systemone POSTs (200): /'
exit $rc
