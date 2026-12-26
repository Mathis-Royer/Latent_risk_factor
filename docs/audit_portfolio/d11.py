"""How much is there to gain? Same classical method fed with better and better knowledge, never overfitted to the quarter."""
import sys,os
for v in('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[v]='1'
import numpy as np,torch
from multiprocessing import Pool
sys.path.insert(0,'.');sys.path.insert(0,sys.argv[1])
from d1 import show
from src.forecast_vae.data import Panel
from src.forecast_vae.allocate import solve,risk_split,realised_directions
def init():
    global P;torch.set_num_threads(1);P=Panel.load('data/panels/partial500.npz')
def model(e,k=10):
    e=e-e.mean(0);e=e/(e.std(0)+1e-4);C=e.T@e/len(e);l,v=np.linalg.eigh(C);L=v[:,-k-1:]*np.sqrt(l[-k-1:]);M=L@L.T;np.fill_diagonal(M,1);return M
def run(k):
    u=P.members(k);g=np.random.default_rng(k);A={};B={}
    for _ in range(2):
        i=u[np.sort(g.permutation(len(u))[:len(u)//2])];r=P.r[:,i];f=r[k:k+63];e=P.e[:,i]
        past,aft=slice(k-252,k),np.r_[k-126:k,k+63:k+189];near=np.r_[k-63:k,k+63:k+126]
        v0=np.sqrt(.5*P.ewma[k,i]+.5*(r[past]**2).mean(0)+1e-8);v1=np.sqrt((r[near]**2).mean(0)+1e-6);v2=np.sqrt((f**2).mean(0)+4e-6)
        def w(C,v):
            v=torch.tensor(v/np.median(v),dtype=torch.float32);return solve(torch.tensor(C,dtype=torch.float32)*torch.outer(v,v),-v.log())
        Cp,Ca=model(e[past]),model(e[aft]);Cq=model(e[k:k+63]);Cs=model(np.vstack([e[aft],e[k:k+63]]))
        W={'past only':w(Cp,v0),'links: before+after':w(Ca,v0),'vol: before+after':w(Cp,v1),'both: before+after':w(Ca,v1),'vol of the quarter':w(Cp,v2),'links incl. quarter':w(Cs,v0),'links of the quarter':w(Cq,v0),'everything of quarter':w(Cq,v2)}
        d=realised_directions(torch.tensor(f))
        for a,y in W.items():
            lv,lb=risk_split(y,*d);A.setdefault(a,[]).append([float(lv-lb),float(lb.exp()),float((lv/2).exp()*252**.5)])
        # refresh every 21 days instead of 63: last two months of the quarter
        for h in(21,42):
            kk=k+h;vk=np.sqrt(.5*P.ewma[kk,i]+.5*(r[kk-252:kk]**2).mean(0)+1e-8);fr=w(model(e[kk-252:kk]),vk);d2=realised_directions(torch.tensor(r[kk:kk+21]))
            for a,y in(('stale',W['past only']),('fresh',fr)):
                lv,lb=risk_split(y,*d2);B.setdefault(a,[]).append([float(lv-lb),float(lb.exp()),float((lv/2).exp()*252**.5)])
    return {a:np.mean(x,0) for a,x in A.items()},{a:np.mean(x,0) for a,x in B.items()}
if __name__=='__main__':
    p=Panel.load('data/panels/partial500.npz');ks=list(range(p.row('2006-01-01'),p.row('2022-01-01')-63,63));del p
    with Pool(4,init) as q:R=q.map(run,ks,1)
    print(len(ks));show('score | bets | vol',{a:np.array([r[0][a] for r in R])for a in R[0][0]},'past only');show('monthly refresh, 21-day blocks',{a:np.array([r[1][a] for r in R])for a in R[0][1]},'stale')
