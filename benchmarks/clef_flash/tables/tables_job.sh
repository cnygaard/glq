#!/bin/bash
# clef-flash 4 bpw + embed_tokens/lm_head lookup tables at EB/LB bpw, resumed from the published
# 4 bpw build's S3 layer store, then: sidecars + index, S3 final sync, one vLLM serve running
# EvalSafe O*NET (first 30 docs, 1,500 questions) and the 9 rating cases. One GPU job.
set -uo pipefail
N=/opt/dlami/nvme; BUCKET=glq-resume-eu-north-1-2859f54e
EB=${EB:-4}; LB=${LB:-4}
# EB=0: embed_tokens stays bf16 (vLLM 0.33 builds Qwen3.5 embed_tokens without quant_config)
if [ "$EB" = 0 ]; then NAME=clef-flash-GLQ-trellis-3inst-4bpw-head${LB}; EMB=""; else NAME=clef-flash-GLQ-trellis-3inst-4bpw-emb${EB}-head${LB}; EMB="--embed-bpw $EB"; fi
OUT=$N/$NAME; EV=$N/evalsafe/$NAME
export PATH=$HOME/.glq/venv/bin:$PATH HF_HOME=$N/hf_cache HF_TOKEN_PATH=$N/.hfread \
       GLQ_TRELLIS_VARIANT=3inst PYTHONUNBUFFERED=1
SNAP=$(ls -d $N/hf_cache/hub/models--Cloudflare--clef-flash/snapshots/*/ | head -1)
echo "$(date -u +%FT%TZ) $NAME  tree $(cat $N/glq_src/.synced_sha) + diff e1806b68d16ac06b"
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "GPU busy"; exit 3; }

python -m glq.quantize_model --model Cloudflare/clef-flash --output $OUT --bpw 4 \
    --codebook trellis --nsamples 128 --seqlen 2048 --streaming \
    --resume --resume-bucket $BUCKET \
    --resume-prefix clef-flash-GLQ-trellis-3inst-4bpw/5196061c858cf0f5450ca8740512e070 \
    $EMB --lm-head-bpw $LB 2>&1 | tee $N/$NAME.quant.log
rc=${PIPESTATUS[0]}; echo "quantize rc=$rc $(date -u +%FT%TZ)"; [ $rc = 0 ] || exit $rc

# vLLM's clef server needs the joint head beside the weights, and an index naming only
# model.safetensors (else it hands joint_head.safetensors to the primary loader).
cp $SNAP/joint_head.safetensors $SNAP/joint_head_config.json $OUT/
python -s - $OUT <<'PY'
import json, os, sys
d = sys.argv[1]; p = os.path.join(d, "model.safetensors")
with open(p, "rb") as f:
    n = int.from_bytes(f.read(8), "little"); hdr = json.loads(f.read(n))
wm = {k: "model.safetensors" for k in hdr if k != "__metadata__"}
total = os.path.getsize(p) - 8 - n
json.dump({"metadata": {"total_size": total}, "weight_map": wm},
          open(os.path.join(d, "model.safetensors.index.json"), "w"), indent=2)
print(f"index: {len(wm)} keys, total_size {total}")
PY
cmp $SNAP/joint_head.safetensors $OUT/joint_head.safetensors && echo "joint head copied (cmp ok)"
aws s3 sync $OUT s3://$BUCKET/$NAME/final/ --exclude '_resume/*' --only-show-errors
echo "S3 final: $(aws s3 ls --recursive --summarize s3://$BUCKET/$NAME/final/ | grep 'Total Size') vs du $(du -sb --exclude=_resume $OUT | cut -f1)"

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
grep -a "Resolved architecture\|Model loading took\|KV cache size\|GLQPLE\|ERROR\|Error" $EV/vllm.log | cut -c1-240 | head -12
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
