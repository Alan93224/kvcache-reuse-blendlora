#!/bin/bash
# Overnight pipeline 2026-12-07/08: new dataset MultiHopRAG (mhrag), no old datasets.
# Each step logs to logs/overnight.log; a failing step does not stop the rest.
cd /root/blendlora
P=env/bin/python
LOG=logs/overnight.log
EV="$P stagec_eval.py --dataset mhrag"
BASE="--chunk_bos 1"

step() {  # step NAME cmd...
  local n=$1; shift
  echo "$(date '+%m-%d %T') START $n" >> $LOG
  "$@" > logs/ov_$n.log 2>&1
  local rc=$?
  echo "$(date '+%m-%d %T') END   $n rc=$rc" >> $LOG
  grep -h "SUMMARY\|dev KL\|SAVED\|Error\|error" logs/ov_$n.log | cut -c1-400 >> $LOG
}

echo "$(date '+%m-%d %T') ===== overnight start" >> $LOG
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> $LOG
df -h /root | tail -1 >> $LOG

# ---------- phase 1 (3 parallel chains) ----------
( step N_base_mhrag  $EV --model_path models/Llama-3.2-1B-Instruct $BASE --methods full,concat,blend:0.05,blend:0.15 --out results/N_base_mhrag ) &
( step N_qlora_mus_mhrag $EV --model_path models/Llama1B-qlora $BASE --methods concat --out results/N_qlora_mus_mhrag ) &
( step T_qlora_mhr $P train_qlora.py models/Llama1B-qlora-mhr 3000 16 2e-4 8 data/multihoprag/mhrag_train.jsonl
  [ -f models/Llama1B-qlora-mhr/model.safetensors ] && \
  step N_qlora_mhr_mhrag $EV --model_path models/Llama1B-qlora-mhr $BASE --methods concat,blend:0.15 --out results/N_qlora_mhr_mhrag ) &
wait

# ---------- phase 2: ablations on mhrag (sequential; model deleted after eval to save disk) ----------
abl() {  # abl NAME NTR RANK LR
  local n=$1
  step T_abl_$n $P train_qlora.py models/abl_$n $2 $3 $4 8 data/multihoprag/mhrag_train.jsonl
  if [ -f models/abl_$n/model.safetensors ]; then
    step N_abl_${n}_mhrag $EV --model_path models/abl_$n $BASE --methods concat --out results/N_abl_${n}_mhrag
    rm -rf models/abl_$n
  fi
}
abl r4 3000 4 2e-4
abl r64 3000 64 2e-4
abl n1000 1000 16 2e-4

# ---------- phase 3: isolated TTFT (GPU otherwise idle from this pipeline) ----------
step B_ttft_base $P ttft_bench.py mhrag models/Llama-3.2-1B-Instruct 1 40 full,concat,blend:0.05,blend:0.15
step B_ttft_qlora $P ttft_bench.py mhrag models/Llama1B-qlora-mhr 1 40 concat,blend:0.15
tail -5 logs/ov_B_ttft_base.log logs/ov_B_ttft_qlora.log >> $LOG

echo "$(date '+%m-%d %T') ===== OVERNIGHT_DONE" >> $LOG
