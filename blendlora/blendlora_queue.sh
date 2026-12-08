#!/bin/bash
# CacheBlend-aware LoRA: q_proj LoRA on base Llama-1B, distill full -> blend:0.15 student, IIRC
cd /root/blendlora
P=env/bin/python; LOG=logs/blendlora_queue.log
step() { n=$1; shift; echo "$(date +%m-%d\ %T) START $n" >> $LOG; "$@" > logs/bq_$n.log 2>&1; rc=$?
         echo "$(date +%m-%d\ %T) END   $n rc=$rc" >> $LOG; grep -h "SUMMARY\|dev KL" logs/bq_$n.log | cut -c1-600 >> $LOG; }
step T_blendlora_iirc env STUDENT=blend:0.15 $P train_qlora.py models/Llama1B-blendlora-iirc 3000 16 2e-4 8 data/iirc/iirc_train.jsonl
step I_blendlora_iirc $P stagec_eval.py --dataset iirc --model_path models/Llama1B-blendlora-iirc \
     --chunk_bos 1 --methods blend:0.15,concat --out results/I_blendlora_iirc
echo "$(date +%m-%d\ %T) ===== BLENDLORA_DONE" >> $LOG
