#!/bin/bash
cd /root/blendlora
P=env/bin/python; LOG=logs/iirc_queue.log
step() { n=$1; shift; echo "$(date +%m-%d\ %T) START $n" >> $LOG; "$@" > logs/iq_$n.log 2>&1; rc=$?
         echo "$(date +%m-%d\ %T) END   $n rc=$rc" >> $LOG; grep -h "SUMMARY\|dev KL after" logs/iq_$n.log | cut -c1-600 >> $LOG; }
for s in 1 2; do
  ( step T_qlora_iirc_s$s env SEED=$s $P train_qlora.py models/Llama1B-qlora-iirc-s$s 3000 16 2e-4 8 data/iirc/iirc_train.jsonl
    step I_qlora_iirc_s$s $P stagec_eval.py --dataset iirc --model_path models/Llama1B-qlora-iirc-s$s --chunk_bos 1 --methods concat --out results/I_qlora_iirc_s$s ) &
done
wait; echo "$(date +%m-%d\ %T) ===== SEEDS_DONE" >> $LOG
