#!/bin/bash
# Part 2 (appended 12-07 04:05): starts after overnight.sh prints OVERNIGHT_DONE. mhrag only.
cd /root/blendlora
P=env/bin/python
LOG=logs/overnight.log
EV="$P stagec_eval.py"
BASE="--chunk_bos 1"
TR="data/multihoprag/mhrag_train.jsonl"
TMP=/tmp/abl; mkdir -p $TMP

while ! grep -q OVERNIGHT_DONE $LOG; do sleep 120; done

step() {
  local n=$1; shift
  echo "$(date '+%m-%d %T') START $n" >> $LOG
  "$@" > logs/ov_$n.log 2>&1
  local rc=$?
  echo "$(date '+%m-%d %T') END   $n rc=$rc" >> $LOG
  grep -h "SUMMARY\|dev KL\|SAVED\|Error\|error" logs/ov_$n.log | cut -c1-400 >> $LOG
}
abl() {  # abl NAME NTR RANK [ENV=VAL ...]  -> train in /tmp, eval concat on mhrag, delete
  local n=$1 ntr=$2 r=$3; shift 3
  step T_abl_$n env "$@" $P train_qlora.py $TMP/$n $ntr $r 2e-4 8 $TR
  if [ -f $TMP/$n/model.safetensors ]; then
    step N_abl_${n}_mhrag $EV --dataset mhrag --model_path $TMP/$n $BASE --methods concat --out results/N_abl_${n}_mhrag
    rm -rf $TMP/$n
  fi
}

echo "$(date '+%m-%d %T') ===== part2 start" >> $LOG
# chain A: seed variance of the main setting (r16, 3000, KL, q) + longer training
( abl seed1 3000 16 SEED=1
  abl seed2 3000 16 SEED=2
  abl n6000 6000 16 ) &
# chain B: design ablations
( abl ce 3000 16 LOSS=ce
  abl qkv 3000 16 TARGETS=qkv ) &
# chain C: 20 passages per query (longer context, more distractors), same 500 questions
( step N_base_mhrag_k20 $EV --dataset mhrag_k20 --model_path models/Llama-3.2-1B-Instruct $BASE --methods full,concat,blend:0.15 --out results/N_base_mhrag_k20
  step N_qlora_mhr_mhrag_k20 $EV --dataset mhrag_k20 --model_path models/Llama1B-qlora-mhr $BASE --methods concat,blend:0.15 --out results/N_qlora_mhr_mhrag_k20 ) &
wait
echo "$(date '+%m-%d %T') ===== PART2_DONE" >> $LOG
