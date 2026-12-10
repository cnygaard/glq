#!/usr/bin/env bash
# Calibration of review mode's "asked" question: three raters, one vLLM server at a time.
N=/opt/dlami/nvme
S=$N/glq_asked_src/benchmarks/switchyard_glq_code/run_rate_answers.sh
export HF_HUB_OFFLINE=1 RATER=rate_requests.py

# 1. clef-flash 4 bpw with glq-code's rater flags on this card (vllm-rater.log, 2026-12-10 17:30)
M=xv0y5ncu/clef-flash-GLQ-trellis-3inst-4bpw OUT=$N/rate_requests/clef4 \
SERVE_ARGS='--quantization glq --dtype bfloat16 --port 8000 --max-model-len 8192 --enforce-eager --gpu-memory-utilization 0.214 --kv-cache-memory-bytes 512M --limit-mm-per-prompt {"image":0,"video":0} --max-num-batched-tokens 512 --max-num-seqs 1' \
    bash "$S"
echo "EXIT_clef4=$? $(date -u +%FT%TZ)"

# 2. and 3. the served model rating itself: run_rate_answers.sh's Arete flags
M=xv0y5ncu/Arete-27B-GLQ-trellis-3inst-3bpw OUT=$N/rate_requests/arete3 bash "$S"
echo "EXIT_arete3=$? $(date -u +%FT%TZ)"
M=xv0y5ncu/Arete-27B-GLQ-trellis-3inst-4bpw OUT=$N/rate_requests/arete4 bash "$S"
echo "EXIT_arete4=$? $(date -u +%FT%TZ)"
