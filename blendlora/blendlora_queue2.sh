#!/bin/bash
# BlendLoRA follow-ups: (1) seeds 1,2  (3) recompute 5%  then (2) isolated TTFT on idle GPU
cd /root/blendlora
P=env/bin/python; LOG=logs/blendlora_queue2.log; BASE="--chunk_bos 1"
step() { n=$1; shift; echo "$(date +%m-%d\ %T) START $n" >> $LOG; "$@" > logs/bq_$n.log 2>&1; rc=$?
         echo "$(date +%m-%d\ %T) END   $n rc=$rc" >> $LOG; grep -h "SUMMARY\|dev KL after" logs/bq_$n.log | cut -c1-600 >> $LOG; }
for s in 1 2; do
  ( step T_blendlora_iirc_s$s env STUDENT=blend:0.15 SEED=$s $P train_qlora.py models/Llama1B-blendlora-iirc-s$s 3000 16 2e-4 8 data/iirc/iirc_train.jsonl
    step I_blendlora_iirc_s$s $P stagec_eval.py --dataset iirc --model_path models/Llama1B-blendlora-iirc-s$s $BASE --methods blend:0.15 --out results/I_blendlora_iirc_s$s ) &
done
( step T_blendlora05_iirc env STUDENT=blend:0.05 $P train_qlora.py models/Llama1B-blendlora05-iirc 3000 16 2e-4 8 data/iirc/iirc_train.jsonl
  step I_blendlora05_iirc $P stagec_eval.py --dataset iirc --model_path models/Llama1B-blendlora05-iirc $BASE --methods blend:0.05 --out results/I_blendlora05_iirc ) &
( step I_base_blend05_iirc $P stagec_eval.py --dataset iirc --model_path models/Llama-3.2-1B-Instruct $BASE --methods blend:0.05 --out results/I_base_blend05_iirc
  step I_blendlora_at05_iirc $P stagec_eval.py --dataset iirc --model_path models/Llama1B-blendlora-iirc $BASE --methods blend:0.05 --out results/I_blendlora_at05_iirc ) &
wait
echo "$(date +%m-%d\ %T) training/evals done; isolated TTFT next" >> $LOG
step B_ttft_base_iirc $P ttft_bench.py iirc models/Llama-3.2-1B-Instruct 1 40 full,concat,blend:0.05,blend:0.15
step B_ttft_blendlora_iirc $P ttft_bench.py iirc models/Llama1B-blendlora-iirc 1 40 full,concat,blend:0.05,blend:0.15
grep -h "==\|TTFT" logs/bq_B_ttft_*.log >> $LOG
echo "$(date +%m-%d\ %T) ===== BLENDLORA2_DONE" >> $LOG
