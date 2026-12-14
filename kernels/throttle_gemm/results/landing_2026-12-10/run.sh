#!/bin/bash
# usage: run.sh <clock tag>   landing traces of every setting, 4 shapes, 3 runs; waits while another process holds the GPU
tag=$1; B=/workspace/kernels/throttle_gemm/build_n0/n0_bench; root=$PWD/$tag; mkdir -p $root
SET="102001:off 102001:first 102001:last 102001:normal 182003:off 182003:first 182003:last 182003:normal 10182003:off 20182003:off 30182003:off 30182003:first 40182003:off 50182003:off 600182003:first 100182003:first 700182003:first"
busy(){ [ -n "$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)" ]; }
for mnk in 8192,16384,2048 8192,128256,2048 8192,2048,2048 8192,2048,8192; do
 for r in 1 2 3; do
  for s in $SET; do
   st=${s%%:*}; ce=${s##*:}; d=$root/$mnk/${st}_$ce/$r; [ -s $d/bw_$st.npz ] && continue
   mkdir -p $d; cd $d
   for try in 1 2 3 4 5; do
     while busy; do echo "$(date +%T) GPU busy, waiting" >> $root/wait.log; sleep 20; done
     ( while kill -0 $$ 2>/dev/null; do nvidia-smi -i 0 --query-compute-apps=pid,name --format=csv,noheader; sleep 0.3; done ) > apps.log 2>/dev/null & mon=$!
     $B --gpu 0 --mode gemm --mnk $mnk --stagger $st --c-evict $ce --power-sec 0 > out.txt 2>&1 & me=$!; wait $me; rc=$?
     kill $mon 2>/dev/null; wait $mon 2>/dev/null
     if grep -v "^$me," apps.log | grep -q .; then echo "$(date +%T) foreign process during $d try $try" >> $root/wait.log; rm -f bw_$st.bin; continue; fi
     [ $rc -ne 0 ] && echo "rc=$rc $d" >> $root/wait.log
     python3 $root/../reduce.py $d/bw_$st.bin >> $root/wait.log 2>&1; rm -f $d/bw_$st.bin
     break
   done
  done
 done
done
nvidia-smi -i 0 --query-gpu=clocks.current.graphics --format=csv,noheader > $root/clock_after.txt
echo done > $root/DONE
