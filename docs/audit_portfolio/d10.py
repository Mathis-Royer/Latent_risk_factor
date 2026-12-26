"""Same forecasts, same goal (lowest variance), only the constraint changes."""
import sys,glob,os
for v in('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[v]='1'
import numpy as np
from multiprocessing import Pool
sys.path.insert(0,'.');sys.path.insert(0,sys.argv[1])
from d1 import show
from src.forecast_vae.portfolio import optimize
def lim(S,g):
    """min variance, sum 1, gross exposure <= g (projected gradient on long and short legs)."""
    n=len(S);w=np.full(n,1/n);L=np.linalg.eigvalsh(S)[-1];y=w.copy();t=1
    def proj(v):
        # sum w=1 and |w|_1<=g : longs sum (1+g)/2, shorts (g-1)/2 at most, by bisection on soft threshold and shift
        def shift(lam):
            lo,hi=v.min()-1-lam,v.max()+1+lam
            for _ in range(45):
                m=(lo+hi)/2;s=np.sign(v-m)*np.maximum(abs(v-m)-lam,0)
                lo,hi=(m,hi) if s.sum()>1 else (lo,m)
            return s
        s=shift(0.)
        if abs(s).sum()<=g:return s
        a,b=0.,abs(v).max()+1
        for _ in range(35):
            m=(a+b)/2;s=shift(m);a,b=(m,b) if abs(s).sum()>g else (a,m)
        return shift(b)
    for _ in range(150):
        new=proj(y-S@y/L);t2=(1+np.sqrt(1+4*t*t))/2;y=new+(t-1)/t2*(new-w);w,t=new,t2
    return w
def run(f):
    z=np.load(f);vol=z['vol'].astype(float);fut=z['future'].astype(float);o={}
    n=len(vol);i=np.sort(np.random.default_rng(1).permutation(n)[:n//2]);vol=vol[i];fut=fut[:,i];x=fut/vol
    for a in('pca','twin','vaelocal'):
        S=z[a].astype(float)[np.ix_(i,i)]*np.outer(vol,vol);n=len(vol);l,V=np.linalg.eigh(S);P=np.linalg.inv(S);u=P.sum(1);u/=u.sum()
        r=[(fut@optimize(V,np.diag(np.maximum(l,1e-9)),np.full(n,1e-12),0.)).std(),(fut@lim(S,1.5)).std(),(fut@lim(S,3.)).std(),(fut@u).std()]
        h=x@(np.linalg.inv(z[a].astype(float)[np.ix_(i,i)]));h=h/np.diag(np.linalg.inv(z[a].astype(float)[np.ix_(i,i)]))
        o[a]=np.array([q*252**.5*100 for q in r]+[abs(u).sum(),(h**2).mean()])
    return o
if __name__=='__main__':
    with Pool(4) as p:R=p.map(run,sorted(glob.glob(sys.argv[1]+'/diag/*.npz')),1)
    show('vol %: long-only cap5 | gross 1.5 | gross 3 | free | gross of free | hedged stock variance',{a:np.array([r[a] for r in R])for a in R[0]})
