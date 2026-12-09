import numpy as np, sys
for fn in sys.argv[1:]:
    d=np.fromfile(fn,dtype=np.uint64).reshape(-1,4).astype(np.int64)
    o=np.argsort(d[:,0]); d=d[o]; g=np.diff(d[:,0]); cut=np.concatenate([[0],np.where(g>1e6)[0]+1,[len(d)]])
    P=np.median((d[:,2]-d[:,1])/32.0)
    Rs=[];acts=[];H=np.zeros(8); Rpair=[]
    for i in range(len(cut)-1):
        c=d[cut[i]:cut[i+1]]; t0=c[:,0].min(); s=c[:,0]-t0; a=c[:,1]-t0; e=c[:,3]-t0
        for frac in np.linspace(0.1,0.9,33):
            t=e.max()*frac; m=(a<=t)&(e>t+0)   # CTAs in their main loop at time t
            if m.sum()<4: continue
            ph=(a[m]%P)/P; acts.append(m.sum()); Rs.append(abs(np.exp(2j*np.pi*ph).mean()))
            h,_=np.histogram((ph-ph[0])%1,bins=8,range=(0,1)); H+=h
    n=np.mean(acts)
    print(f"{fn}: clusters={len(cut)-1} sizes={np.diff(cut).tolist()} period={P:.1f} ticks")
    print(f"   CTAs in main loop at a time per cluster: mean {n:.1f}; resultant R mean={np.mean(Rs):.3f} (random expectation ~{0.886/np.sqrt(n):.3f}, aligned = 1)")
    print(f"   phase relative to one CTA of the group, 8 bins: {(H/H.sum()).round(3).tolist()}")
