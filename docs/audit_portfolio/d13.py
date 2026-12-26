"""Cash when forecast risk is high (cap 100% invested), against the same average amount of cash held constantly."""
import sys,os
for v in('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[v]='1'
import numpy as np,torch
from multiprocessing import Pool
sys.path.insert(0,'.');sys.path.insert(0,sys.argv[1])
from d11 import model
from src.forecast_vae.data import Panel
from src.forecast_vae.allocate import solve
def go(off):
    torch.set_num_threads(1);P=Panel.load('data/panels/partial500.npz');s,e=P.row('2006-01-01')+off,P.row('2022-01-01');R=[];F=[];M=[]
    for k in range(s,e-21,21):
        u=P.members(k);v=np.sqrt(.5*P.ewma[k,u]+.5*(P.r[k-252:k][:,u]**2).mean(0)+1e-8);v=torch.tensor(v/np.median(v),dtype=torch.float32)
        w=solve(torch.tensor(model(P.e[k-252:k][:,u]),dtype=torch.float32)*torch.outer(v,v),-v.log()).numpy();h=P.r[k-126:k][:,u]@w;x=P.r[k:k+21][:,u]
        for d in range(21):
            z=np.r_[h,x[:d]@w][-126:];g=.94**np.arange(len(z))[::-1];F.append(np.sqrt((g*z*z).sum()/g.sum()*252));R.append(x[d]@w);M.append(x[d].mean())
    R,F,M=map(np.array,(R,F,M));o=[]
    def st(r):
        nav=np.cumprod(1+r);return r.std()*252**.5*100,(1-nav/np.maximum.accumulate(nav)).max()*100,r.mean()/r.std()*252**.5
    for t in(.08,.12):
        q=np.minimum(1,t/F);q=np.where(abs(np.diff(q,prepend=1))>0,q,q);c=abs(np.diff(q,prepend=q[0]))*.001
        o.append((t,q.mean(),st(R*q-c),st(R*q.mean()),st(R*(q.mean()))))
    return off,st(R),st(M),o
if __name__=='__main__':
    with Pool(3) as q:
        for r in q.map(go,(0,7,14)):
            f=lambda x:'vol %.1f loss %.1f sharpe %.2f'%x
            print('offset',r[0],'| full:',f(r[1]),'| equal weight:',f(r[2]))
            for t,m,a,b,_ in r[3]:print('   target %.0f%%: invested %.0f%% on average ->'%(t*100,m*100),f(a),'| same average cash, constant:',f(b))
