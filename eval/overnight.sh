#!/bin/zsh
# Overnight bake-off: 3 runs x 3 models on the 96-frame set. GPU app is always stopped at the end.
cd ~/src/Access-Health
OUT=eval/overnight_results.txt; : > $OUT
M=eval/frames/big.json
# 1) start Qwen4 on H100 (warms up while the Nebius arms run)
export AEGIS_VLLM_GPU=H100 AEGIS_VLLM_IMAGE=qwen4 AEGIS_VLLM_MODEL=Qwen/Qwen4-35B-A3B-FP8 AEGIS_VLLM_SERVED=qwen4-a3b AEGIS_VLLM_MEMORY=32768 AEGIS_VLLM_EXTRA="--reasoning-parser qwen4"
modal deploy modal_vllm.py 2>&1 | grep -E '✓ App' >> $OUT
# 2) Nebius arms, 3 runs each
for i in 1 2 3; do
  modal run eval/modal_eval.py --manifest $M --arms-only "GLM-5.3-Flash, revised prompt|Qwen3.8-27B, revised prompt" 2>&1 | grep -E 'accuracy' | sed "s/^/run$i /" >> $OUT
done
# 3) Qwen4: wait until served, then 3 runs
s=$SECONDS; ok=0
until curl -s -m 60 https://cursorhackathon--aegis-vllm-serve.us-east.modal.run/v1/models 2>/dev/null | grep -q qwen4-a3b && ok=1; do
  [ $((SECONDS-s)) -gt 1500 ] && { echo "qwen4 timeout" >> $OUT; break; }
  timeout 10 modal app logs aegis-vllm 2>&1 | grep -qE 'EngineCore failed to start|Engine core initialization failed|has no attribute|CUDA out of memory' && { echo "qwen4 engine error" >> $OUT; break; }
  sleep 30
done
if [ $ok = 1 ]; then
  for i in 1 2 3; do
    modal run eval/modal_eval.py --manifest $M --arms-only "Qwen4-35B-A3B on Modal H100, revised prompt" 2>&1 | grep -E 'accuracy' | sed "s/^/run$i /" >> $OUT
  done
fi
modal app stop aegis-vllm --yes >/dev/null 2>&1
echo "gpu deployed after stop: $(modal app list 2>&1 | grep aegis-vllm | grep -c deployed)" >> $OUT
echo "done $(date)" >> $OUT
