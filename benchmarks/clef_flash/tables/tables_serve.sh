#!/bin/bash
# Serve an already-built clef-flash table build and run EvalSafe O*NET (first 30 docs, 1,500
# questions) plus the 9 rating cases. Same serve and eval steps as tables_job.sh, no quantize.
# Asserts the embed_tokens hook engaged when the build quantized embed_tokens. One GPU job.
set -uo pipefail
N=/opt/dlami/nvme
NAME=${NAME:?set NAME}
OUT=$N/$NAME; EV=$N/evalsafe/$NAME
export PATH=$HOME/.glq/venv/bin:$PATH HF_HOME=$N/hf_cache HF_TOKEN_PATH=$N/.hfread PYTHONUNBUFFERED=1
echo "$(date -u +%FT%TZ) serve $NAME  tree $(cat $N/glq_src/.synced_sha) + uncommitted diff"
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "GPU busy"; exit 3; }
[ -f $OUT/joint_head.safetensors ] && [ -f $OUT/model.safetensors.index.json ] || { echo "missing joint head / index"; exit 4; }
python -s -c "import glq_vllm, glq; print('glq_vllm from', glq_vllm.__file__)"
EMB_Q=$(python -s -c "import json,sys; q=json.load(open(sys.argv[1]))['quantization_config']['layer_bpw']; print(int('model.language_model.embed_tokens' in q))" $OUT/config.json)
echo "embed_tokens quantized in this build: $EMB_Q"

mkdir -p $EV
eval "$(python -I -c 'import shlex; from glq.supervisor import child_env; e = child_env(); print("export LD_LIBRARY_PATH=" + shlex.quote(e.get("LD_LIBRARY_PATH", "")))')"
t0=$(date +%s)
vllm serve $OUT --quantization glq --dtype bfloat16 --max-model-len 16384 > $EV/vllm.log 2>&1 &
VPID=$!; echo "vllm PID $VPID"
ready=0
for _ in $(seq 1500); do
    kill -0 $VPID 2>/dev/null || break
    curl -sf http://127.0.0.1:8000/health > /dev/null && { ready=1; break; }
    sleep 1
done
echo "ready=$ready after $(( $(date +%s) - t0 ))s"
grep -a "Resolved architecture\|Model loading took\|KV cache size\|glq\[.*embed_tokens\]\|ERROR\|Error" $EV/vllm.log | cut -c1-240 | head -14
hook_lines=$(grep -ac 'glq\[.*embed_tokens\]: GLQ lookup table' $EV/vllm.log)
echo "embed_tokens hook lines: $hook_lines"
if [ "$EMB_Q" = 1 ] && [ "$hook_lines" = 0 ]; then echo "FAIL: embed_tokens quantized but the hook did not engage"; ready=0; fi
echo "GPU used after load: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
erc=1; rrc=1
if [ $ready = 1 ]; then
    python -s $N/glq_src/benchmarks/clef_flash/evalsafe_onet.py --out $EV --docs 30 --model $OUT
    erc=$?; echo "evalsafe rc=$erc"
    PYTHONPATH=$N/glq_review python -s $N/glq_review/benchmarks/switchyard_glq_code/rate_answers.py \
        $EV/ratings.json $OUT
    rrc=$?; echo "rating rc=$rrc"
fi
kill -TERM $VPID 2>/dev/null
for _ in $(seq 90); do kill -0 $VPID 2>/dev/null || break; sleep 1; done
sleep 3
echo "after: gpu apps [$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)]"
grep -ac '"POST /v1/systemone HTTP/1.1" 200' $EV/vllm.log | sed 's/^/systemone POSTs (200): /'
[ $erc = 0 ] && [ $rrc = 0 ]
