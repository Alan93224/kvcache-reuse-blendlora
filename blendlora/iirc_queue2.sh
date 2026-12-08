#!/bin/bash
cd /root/blendlora
P=env/bin/python; LOG=logs/iirc_queue.log
step() { n=$1; shift; echo "$(date +%m-%d\ %T) START $n" >> $LOG; "$@" > logs/iq_$n.log 2>&1; rc=$?
         echo "$(date +%m-%d\ %T) END   $n rc=$rc" >> $LOG; grep -h "SUMMARY\|TTFT median" logs/iq_$n.log | cut -c1-600 >> $LOG; }
step B_ttft_base $P ttft_bench.py iirc models/Llama-3.2-1B-Instruct 1 40 full,concat,blend:0.05,blend:0.15
step B_ttft_qlora $P ttft_bench.py iirc models/Llama1B-qlora-iirc 1 40 concat,blend:0.15
echo "$(date +%m-%d\ %T) ===== IIRC2_DONE" >> $LOG
