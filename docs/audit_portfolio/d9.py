import sys,glob
import numpy as np,torch
sys.path.insert(0,'.')
from src.forecast_vae.allocate import solve
def pll(C,x):
    P=np.linalg.inv(C+1e-6*np.eye(len(C)));d=np.diag(P);r=x@P/d;return .5*(-np.log(d)+d*(r**2).mean(0)),(r**2).mean(0)
A=[];H=[];Z=[]
for f in sorted(glob.glob(sys.argv[1]+'/diag/*.npz')):
    z=np.load(f);x=z['x'].astype(float);T,V=z['twin'].astype(float),z['vaelocal'].astype(float);n=len(T)
    a,ra=pll(T,x);b,rb=pll(V,x);g=a-b;m=(T-2*np.eye(n)).max(1);o=np.argsort(m);q=np.array_split(o,10)
    A.append([g[i].sum()/g.sum() if 0 else g[i].mean() for i in q]);v=torch.tensor(z['vol']);v=v/v.median()
    w=solve(torch.tensor(z['twin'])*torch.outer(v,v),-v.log()).numpy();H.append([w[i].sum() for i in q]);Z.append([np.mean([m[i].mean() for _ in [0]]) for i in q])
A,H,Z=map(np.array,(A,H,Z));t=A.mean(0)/(A.std(0,ddof=1)/22**.5)
print('stocks by strongest link with another stock, 10 groups');print('strongest link',Z.mean(0).round(2));print('gain',A.mean(0).round(3));print('t',t.round(1));print('share of total gain',(A.mean(0)/A.mean(0).sum()).round(2));print('weight held',H.mean(0).round(2))
