#!/bin/bash
# IIRC (new dataset with headroom): wait base probe -> train q_proj LoRA on iirc_train -> evals
cd /root/blendlora
P=env/bin/python; BASE="--chunk_bos 1"; LOG=logs/iirc_queue.log
step() { n=$1; shift; echo "$(date +%m-%d\ %T) START $n" >> $LOG; "$@" > logs/iq_$n.log 2>&1; rc=$?
         echo "$(date +%m-%d\ %T) END   $n rc=$rc" >> $LOG; grep -h "SUMMARY\|dev KL after" logs/iq_$n.log | cut -c1-600 >> $LOG; }
while pgrep -f "W_probe_iirc_bas[e]" > /dev/null; do sleep 30; done
echo "$(date +%m-%d\ %T) base probe done" >> $LOG
( step T_qlora_iirc $P train_qlora.py models/Llama1B-qlora-iirc 3000 16 2e-4 8 data/iirc/iirc_train.jsonl
  step I_qlora_iirc $P stagec_eval.py --dataset iirc --model_path models/Llama1B-qlora-iirc $BASE --methods concat,blend:0.15 --out results/I_qlora_iirc ) &
( step I_qlora_mus_iirc $P stagec_eval.py --dataset iirc --model_path models/Llama1B-qlora $BASE --methods concat --out results/I_qlora_mus_iirc ) &
wait; echo "$(date +%m-%d\ %T) ===== IIRC_DONE" >> $LOG
