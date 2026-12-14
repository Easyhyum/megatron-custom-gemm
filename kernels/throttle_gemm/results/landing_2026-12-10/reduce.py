import sys, numpy as np
sys.path.insert(0,'/workspace/kernels/throttle_gemm/scripts')
import bw_landing as L
fn=sys.argv[1]; st=int(fn.split('bw_')[-1].split('.')[0]); parts=st%100
F,ti,per=L.load(fn,parts)
np.savez(fn.replace('.bin','.npz'),F=F,ti=ti,per=per)
