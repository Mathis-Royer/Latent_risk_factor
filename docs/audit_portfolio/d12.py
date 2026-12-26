"""Is the monthly refresh gain real once trading is paid? Whole-period daily portfolio, 2006-2021, classical method."""
import sys,os
for v in('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[v]='1'
import numpy as np,torch
from multiprocessing import Pool
sys.path.insert(0,'.');sys.path.insert(0,sys.argv[1])
from d11 import model
from src.forecast_vae.data import Panel
from src.forecast_vae.allocate import solve
def go(a):
    every,off,cost=a;torch.set_num_threads(1);P=Panel.load('data/panels/partial500.npz');s,e=P.row('2006-01-01')+off,P.row('2022-01-01')
    n=P.r.shape[1];w=np.zeros(n);R=[];T=[];Q=[]
    for k in range(s,e-every,every):
        u=P.members(k);v=np.sqrt(.5*P.ewma[k,u]+.5*(P.r[k-252:k][:,u]**2).mean(0)+1e-8);v=torch.tensor(v/np.median(v),dtype=torch.float32)
        new=np.zeros(n);new[u]=solve(torch.tensor(model(P.e[k-252:k][:,u]),dtype=torch.float32)*torch.outer(v,v),-v.log()).numpy()
        t=abs(new-w).sum();T.append(t);w=new
        for d in range(k,k+every):
            x=P.r[d];r=w@x;R.append(r-(t*cost if d==k else 0));w=w*(1+x)/(1+r)
    R=np.array(R);nav=np.cumprod(1+R);yr=len(R)/252
    return every,off,R.std()*252**.5,(1-nav/np.maximum.accumulate(nav)).max(),R.mean()*252,R.mean()/R.std()*252**.5,sum(T[1:])/yr
if __name__=='__main__':
    J=[(h,o,.001) for h in(5,21,63) for o in((0,) if h==5 else(0,7,14) if h==21 else (0,21,42))]
    with Pool(4) as q:
        for r in q.map(go,J,1):print('every %d offset %d: vol %.2f%% loss %.1f%% ret %.1f%% sharpe %.2f turnover/yr %.1fx (0.10%% cost)'%(r[0],r[1],100*r[2],100*r[3],100*r[4],r[5],r[6]))
