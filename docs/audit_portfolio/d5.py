"""Which score of realised balance is reproducible (odd/even days) and rewards foresight? 2006-2015 only."""
import sys,os
for v in('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
import numpy as np
from multiprocessing import Pool
sys.path.insert(0,'.');sys.path.insert(0,sys.argv[1])
from d1 import show
from d3 import W
from d4 import emp_of
from src.forecast_vae.data import Panel
from src.forecast_vae.cross import CrossConfig,pca_correlation
from src.forecast_vae.portfolio import entropy
S=sys.argv[1];N=['bets3','bets5','bets10','bets_all','log var','J5','J10','J_all','worst loss']
def b(w,S_,k):
    l,v=np.linalg.eigh(S_);l=np.maximum(l,0);T=w@S_@w;c=l[-k:]*(v[:,-k:].T@w)**2
    s=c/T if k>=len(l) else np.append(c,max(T-c.sum(),0))/T
    return np.exp(entropy(s/s.sum()))
def met(w,r):
    Sg=np.cov(r.T);x=[b(w,Sg,k) for k in(3,5,10,len(w))];lv=np.log(w@Sg@w);nav=np.cumprod(1+r@w)
    return x+[lv]+[lv-np.log(q) for q in x[1:]]+[(1-nav/np.maximum.accumulate(nav)).max()]
def init():
    global P;P=Panel.load('data/panels/partial500.npz')
def run(k):
    u=P.members(k);g=np.random.default_rng(k);i=np.sort(g.permutation(len(u))[:len(u)//2]);fut=P.r[k:k+63][:,u[i]].astype(float)
    r=P.r[k-252:k][:,u[i]];v=np.sqrt(.5*P.ewma[k,u[i]]+.5*(r**2).mean(0)+1e-8).astype(float)
    C=pca_correlation(P,k,CrossConfig()).numpy()[np.ix_(i,i)];n=len(i);K=np.full((n,n),.3)+.7*np.eye(n);e,sd=emp_of(fut)
    w={'pca':W(C,v),'equal':np.full(n,1/n),'inverse vol':(1/v)/(1/v).sum(),'const':W(K,v),'pca minvar':W(C,v,0.),'pca a5':W(C,v,5.),'half corr':W(.5*C+.5*e,v),'true vol':W(C,sd),'all true':W(e,sd)}
    return tuple({a:np.array(met(y,x)) for a,y in w.items()} for x in(fut,fut[::2],fut[1::2]))
if __name__=='__main__':
    p=Panel.load('data/panels/partial500.npz');ks=list(range(p.row('2006-01-01'),p.row('2016-01-01')-63,63));del p
    with Pool(4,init) as q:R=q.map(run,ks,1)
    print(len(ks),N);show('means (t vs pca)',{a:np.array([r[0][a] for r in R])for a in R[0][0]},'pca')
    for a in R[0][0]:
        if a!='pca':
            o,e=(np.array([r[j][a]-r[j]['pca'] for r in R]) for j in(1,2))
            print(f'{a:12s}',[round(float(np.corrcoef(o[:,j],e[:,j])[0,1]),2) for j in range(len(N))])
