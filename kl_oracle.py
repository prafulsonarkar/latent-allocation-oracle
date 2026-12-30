"""kl_oracle.py -- oracle with the VAE rate measured as KL (nats) instead of dimensions (CPU).
Needs results/rate_<ds>_64.npz with kl_grid (python nested_vae_spectral.py rate ...). Run: python kl_oracle.py"""
import sys, numpy as np
R0="results"
agg=lambda m:10*np.log10(1/np.mean(m)); pick=lambda D,i:D[np.arange(len(D)),i]
def es(D,R,target):
    lo,hi=1e-14,1e2
    for _ in range(200):
        mid=np.sqrt(lo*hi)
        if pick(R,np.argmin(D+mid*R,1)).mean()>target: lo=mid
        else: hi=mid
    return np.argmin(D+hi*R,1)
def ed(D,R,target):
    big=R.max()+1
    def idx(t):
        ok=D<=t; i=np.argmin(np.where(ok,R,big)+1e-9*D,1); no=~ok.any(1); i[no]=np.argmin(D[no],1); return i
    lo,hi=D.min()*0.5,D.max()*2
    for _ in range(200):
        mid=np.sqrt(lo*hi)
        if pick(R,idx(mid)).mean()>target: lo=mid
        else: hi=mid
    return idx(hi)
def rate_at(D,R,psnr):   # mean rate the oracle needs to reach psnr
    lo,hi=1e-14,1e2
    for _ in range(200):
        mid=np.sqrt(lo*hi); i=np.argmin(D+mid*R,1)
        if agg(pick(D,i))>psnr: lo=mid
        else: hi=mid
    return pick(R,np.argmin(D+lo*R,1)).mean()
rng=np.random.default_rng(1)
for ds in ["cifar10","celeba","chestxray14"]:
    z=np.load(f"{R0}/spectral_rd_{ds}_64.npz"); k=np.load(f"{R0}/rate_{ds}_64.npz")
    mse,dg=z["mse"],z["d_grid"].astype(float); KL=k["kl_grid"]
    i64=list(dg).index(64)
    print(ds,"order check: max|mse_d - mse@64| =",np.abs(k["mse_d"]-mse[:,i64]).max(), " kl@64 match", np.abs(KL[:,i64]-k["kl_d"]).max())
    n=len(mse); te=np.random.default_rng(0).permutation(n)[n//2:]
    D=mse[te]; K=KL[te]; Rd=np.broadcast_to(dg,D.shape).copy()
    T=K[:,i64].mean()
    f=agg(D[:,i64])
    a_es=es(D,K,T); a_ed=ed(D,K,T); a_esd=es(D,Rd,64)
    print(f"  mean KL at fixed 64 = {T:.1f} nats; KL@64 5-95% {np.percentile(K[:,i64],5):.0f}-{np.percentile(K[:,i64],95):.0f}")
    print(f"  fixed {f:.2f} | oracle(nats) {agg(pick(D,a_es)):.2f} (+{agg(pick(D,a_es))-f:.3f}), mean dims {dg[a_es].mean():.1f}"
          f" | ED(nats) {agg(pick(D,a_ed)):.2f} ({agg(pick(D,a_ed))-f:+.3f}) | oracle(dims) {agg(pick(D,a_esd))-f:+.3f}, its mean KL {pick(K,a_esd).mean():.1f}")
    rs=rate_at(D,K,f); print(f"  nats saved at fixed PSNR: {100*(1-rs/T):.1f}%")
    agree=np.mean(a_es==a_esd)*100; w1=np.mean(np.abs(a_es-a_esd)<=1)*100
    print(f"  same size as dims-oracle: {agree:.0f}%, within one step {w1:.0f}%")
    B=[]
    for _ in range(1000):
        ix=rng.integers(0,len(D),len(D)); d=D[ix]; kk=K[ix]; t=kk[:,i64].mean()
        a=es(d,kk,t); e=ed(d,kk,t); B.append((agg(pick(d,a))-agg(d[:,i64]), agg(pick(d,a))-agg(pick(d,e)), agg(pick(d,e))-agg(d[:,i64])))
    B=np.array(B); print("  CI ceiling [%.3f, %.3f]  ES-ED [%.3f, %.3f]  ED-fixed [%.3f, %.3f]"%(*np.percentile(B[:,0],[2.5,97.5]),*np.percentile(B[:,1],[2.5,97.5]),*np.percentile(B[:,2],[2.5,97.5])))
