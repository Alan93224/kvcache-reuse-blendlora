#!/bin/bash
cd /root/cacheblend_repro/CacheBlend
export PATH=/opt/cacheblend_repro/env/bin:$PATH DTYPE=half GPU_UTIL=0.85
L=/root/cacheblend_repro/logs
for d in musique wikimqa samsum; do
  echo "=== $d $(date)"; python example/blend_$d.py > $L/20_$d.log 2>&1; echo "exit=$?"
done
for r in 0.05 0.10 0.20 0.30; do
  echo "=== musique recomp=$r $(date)"; RECOMP=$r python example/blend_musique.py > $L/30_musique_r$r.log 2>&1; echo "exit=$?"
done
echo "ALL_DONE $(date)"
