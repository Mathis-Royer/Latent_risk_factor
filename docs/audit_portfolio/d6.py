"""On the 22 used quarters: old forecasts, new score, new solver. Also solver convergence."""
import sys,glob,os
for v in('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[v]='1'
import numpy as np,torch
from multiprocessing import Pool
sys.path.insert(0,'.');sys.path.insert(0,sys.argv[1])
from d1 import show
from src.forecast_vae.allocate import solve,risk_split,realised_directions
def run(f):
    torch.set_num_threads(1)
    z=np.load(f);vol=torch.tensor(z['vol']);fut=torch.tensor(z['future']);n=len(vol);g=np.random.default_rng(int(os.path.basename(f)[:-4]));A={}
    C={a:torch.tensor(z[a]) for a in('pca','twin','vaelocal')};C['mix']=.5*(C['twin']+C['vaelocal']);C['const']=.3+.7*torch.eye(n)
    for _ in range(3):
        i=np.sort(g.permutation(n)[:n//2]);r=fut[:,i];d=realised_directions(r);v=vol[i]/vol[i].median()
        w={'equal':torch.full((len(i),),1/len(i)),'inverse vol':(1/v)/(1/v).sum()}
        for a,c in C.items():w[a]=solve(c[np.ix_(i,i)]*torch.outer(v,v),-v.log())
        w['twin 300 steps']=solve(C['twin'][np.ix_(i,i)]*torch.outer(v,v),-v.log(),steps=300)
        w['twin minvar']=solve(C['twin'][np.ix_(i,i)]*torch.outer(v,v),-v.log(),alpha=0.)
        for a,y in w.items():
            lv,lb=risk_split(y,*d);nav=(1+r@y).cumprod(0)
            A.setdefault(a,[]).append([float(lv-lb),float(lb.exp()),float((lv/2).exp()*252**.5),float((1-nav/nav.cummax(0)[0]).max())])
    return {a:np.mean(x,0) for a,x in A.items()}
if __name__=='__main__':
    with Pool(4) as p:R=p.map(run,sorted(glob.glob(sys.argv[1]+'/diag/*.npz')),1)
    show('score | bets all | vol | worst loss',{a:np.array([r[a] for r in R])for a in R[0]})
