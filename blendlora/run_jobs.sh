#!/bin/bash
# usage: run_jobs.sh JOBFILE NPAR   ; each line: <name> <stagec_eval.py args...>
cd /root/blendlora
export PATH=/root/blendlora/env/bin:$PATH HF_HOME=/opt/blendlora/hfcache TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run1() { name=$1; shift; [ -f results/$name.summary.json ] && { echo "skip $name"; return; }
  echo "$(date +%T) start $name"; python ${SCRIPT:-stagec_eval.py} "$@" --out results/$name > logs/eval_$name.log 2>&1; echo "$(date +%T) end $name rc=$?"; }
export -f run1
grep -v "^#" $1 | grep -v "^$" | xargs -P ${2:-4} -L 1 bash -c "run1 \$@" _
echo ALL_DONE
