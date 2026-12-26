"""Learning curve: models fitted on more and more years, all judged on the same quarters."""
import sys,glob,re,os
import numpy as np,torch
sys.path.insert(0,'.')
from src.forecast_vae.cross import *
from src.forecast_vae.data import Panel
from src.forecast_vae.allocate import solve,risk_split,realised_directions
torch.set_num_threads(5);P=Panel.load('data/panels/partial500.npz');M={}
for f,d in((2008,'alloc_dev'),(2010,'alloc_dev'),(2012,'alloc_dev'),(2014,'final'),(2016,'final'),(2018,'final')):
    for a in('twin','vaelocal'):
        s=torch.load(f'results/fvae/{d}/pilot_cross{f}_{a}_s0/best.pt',map_location='cpu',weights_only=True);m=CrossVAE(CrossConfig(**s['cfg']));m.load_state_dict(s['model']);M[f,a]=m.eval()
R=[];K=list(range(P.row('2016-01-01'),P.row('2022-01-01')-62,63))
for k in K:
    u=P.members(k);b=cross_batch(P,k,M[2008,'twin'].cfg,'cpu');v=b.vol/b.vol.median();row={}
    g=np.random.default_rng(k);H=[np.sort(g.permutation(len(u))[:250]) for _ in range(2)];D=[realised_directions(torch.tensor(P.r[k:k+63][:,u[i]])) for i in H]
    with torch.no_grad():
        for key,m in M.items():
            C=m.correlation(b,False)[0];s=np.mean([[float(x) for x in risk_split(solve(C[i][:,i]*torch.outer(v[i],v[i]),-v[i].log()),*d)] for i,d in zip(H,D)],0)
            row[key]=[dense_nll(C,b.future).item(),s[0]-s[1],np.exp(s[1])]
    R.append(row)
A={x:np.array([r[x] for r in R]) for x in M};Y=np.array([int(str(P.dates[k])[:4]) for k in K])
for lo,fs in((2016,(2008,2010,2012,2014)),(2018,(2008,2010,2012,2014,2016)),(2020,(2008,2010,2012,2014,2016,2018))):
    j=Y>=lo;print(f'judged {lo}-2021, {j.sum()} quarters: years learned | error linear, network, gain (t) | portfolio score linear, network, diff (t)')
    for f in fs:
        t,n=A[f,'twin'][j],A[f,'vaelocal'][j];d=t-n;T=d.mean(0)/(d.std(0,ddof=1)/len(d)**.5)
        print(f'  {f-2004:3d} y | {t[:,0].mean():.4f} {n[:,0].mean():.4f} {d[:,0].mean():+.4f} ({T[0]:+.1f}) | {t[:,1].mean():.3f} {n[:,1].mean():.3f} {-d[:,1].mean():+.3f} ({-T[1]:+.1f})')
