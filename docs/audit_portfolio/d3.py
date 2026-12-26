"""Ceiling, reliability of the score, optimizer check, sensitivity to cap and alpha."""
import sys,glob,os
for v in('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
import numpy as np
from multiprocessing import Pool
sys.path.insert(0,'.');sys.path.insert(0,sys.argv[1])
from d1 import bets,show
from src.forecast_vae.portfolio import optimize,entropy
S=sys.argv[1]
def W(C,vol,a=1.,cap=.05):
    l,V=np.linalg.eigh(C*np.outer(vol,vol));l=np.maximum(l,1e-12)
    return optimize(V[:,-10:],np.diag(l[-10:]),(V[:,:-10]**2*l[:-10]).sum(1),a,cap)
def met(w,r):
    Sg=np.cov(r.T);sd=np.sqrt(np.diag(Sg));p=np.sqrt(w@Sg@w);rc=np.maximum(w*(Sg@w),0);rc/=rc.sum()
    m=r.mean(1);b=np.cov(r@w,m)[0,1]**2/m.var(ddof=1)/p**2
    return [bets(w,Sg)[0],(w@sd/p)**2,np.exp(entropy(rc)),p*252**.5,b]
def run(f):
    z=np.load(f);vol=z['vol'].astype(float);fut=z['future'].astype(float);n=len(vol);k=int(os.path.basename(f)[:-4])
    C={a:z[a].astype(float) for a in('pca','twin','vaelocal')};g=np.random.default_rng(k);A={};O={};E={}
    for _ in range(2):
        i=np.sort(g.permutation(n)[:n//2]);r=fut[:,i];ix=np.ix_(i,i)
        sd=np.maximum(r.std(0),.002);q=(r-r.mean(0))/sd;emp=q.T@q/63+1e-3*np.eye(len(i))
        d=np.sqrt(np.diag(emp));emp=emp/np.outer(d,d);v=vol[i]
        w={'equal':np.full(len(i),1/len(i)),'inverse vol':(1/v)/(1/v).sum()}
        for a in C:w[a]=W(C[a][ix],v)
        for a in('twin','vaelocal'):
            w[a+' minvar']=W(C[a][ix],v,0.);w[a+' alpha5']=W(C[a][ix],v,5.)
            w[a+' cap2']=W(C[a][ix],v,1.,.02);w[a+' cap20']=W(C[a][ix],v,1.,.2)
        w['true corr, our vol']=W(emp,v);w['our corr, true vol']=W(C['vaelocal'][ix],sd)
        w['half-true corr']=W(.5*emp+.5*C['vaelocal'][ix],v);w['all true']=W(emp,sd)
        for a,y in w.items():
            A.setdefault(a,[]).append(met(y,r));O.setdefault(a,[]).append(met(y,r[::2]));E.setdefault(a,[]).append(met(y,r[1::2]))
    f=lambda D:{a:np.mean(v,0) for a,v in D.items()}
    return f(A),f(O),f(E)
if __name__=='__main__':
    with Pool(5) as p:R=p.map(run,sorted(glob.glob(S+'/diag/*.npz')),1)
    show('bets10 | diversification ratio^2 | effective stocks (risk) | vol | market share of variance',{a:np.array([r[0][a] for r in R])for a in R[0][0]})
    print('\nReliability: correlation over quarters of (model - twin) on odd days with even days: bets, DR2, effstocks, vol, mkt')
    for a in('pca','vaelocal','vaelocal minvar','twin cap2','equal','inverse vol','half-true corr'):
        o=np.array([r[1][a]-r[1]['twin'] for r in R]);e=np.array([r[2][a]-r[2]['twin'] for r in R])
        print(f'{a:18s}',[round(float(np.corrcoef(o[:,j],e[:,j])[0,1]),2) for j in range(5)])
