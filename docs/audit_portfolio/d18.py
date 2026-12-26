"""Models that never saw a real stock; where pretraining helps; does it reach the large risks?"""
import sys;sys.path.insert(0,'.')
import numpy as np,torch
from scripts.evaluate_pretraining import Forecasts,t_stat
from scripts.backtest_cash import load_padded
from src.forecast_vae.cross import *
torch.set_num_threads(5);S=[int(x) for x in sys.argv[1:]] or [0,1]
P,n=load_padded('data/panels/top500.npz');F=Forecasts(P,'results/fvae',S);Z={}
for k in('real','sim'):
    for a in('twin','vaelocal'):
        for s in S:
            c=torch.load(f'results/fvae/pre_{k}/pilot_cross2012_{a}_s{s}/best.pt',map_location='cpu',weights_only=True);m=CrossVAE(CrossConfig(**c['cfg'])).eval();m.load_state_dict(c['model']);Z.setdefault(f'{a} {k} ONLY',[]).append(m)
E={};O={};K=list(range(P.row('2016-01-01'),n-62,63));V={}
for k in K:
    b=cross_batch(P,k,F.cfg,'cpu');M=F.matrices(k)
    with torch.no_grad():
        for a,ms in Z.items():M[a]=torch.stack([m.correlation(b,False)[0] for m in ms]).mean(0)
    x=b.future.double();x=x-x.mean(0);_,_,vt=torch.linalg.svd(x,full_matrices=False);tot=(x**2).sum()
    for a,C in M.items():
        E.setdefault(a,[]).append(dense_nll(C,b.future).item());l,v=torch.linalg.eigh(C.double());top=v[:,-10:]
        O.setdefault(a,[]).append(float(((x@top)**2).sum()/tot))
        w=torch.linalg.solve(C.double()+1e-6*torch.eye(len(C)),b.future.double().T);V.setdefault(a,[]).append(float((b.future.double().T*w).mean()*1))
E,O,V=({a:np.array(q) for a,q in d.items()} for d in(E,O,V));b0=E['vaelocal none'];t0=E['twin none']
print(f"{'':22s} error | vs vaelocal none | vs linear on real stocks | future variance inside its 10 main risks | surprise (1 = calibrated)")
for a in E:print(f'{a:22s}{E[a].mean():.4f} | {(E[a]-b0).mean():+.4f} ({t_stat(E[a]-b0) if a!="vaelocal none" else 0:+.1f}) | {(E[a]-t0).mean():+.4f} ({t_stat(E[a]-t0) if a!="twin none" else 0:+.1f}) | {O[a].mean():.4f} | {V[a].mean():.2f}')
for k in('real','sim'):
    d=E['vaelocal '+k]-b0;o=np.argsort(d);print(k,'best',[(str(P.dates[K[i]])[:7],round(d[i],3)) for i in o[:5]],'worst',[(str(P.dates[K[i]])[:7],round(d[i],3)) for i in o[-3:]]);print('   without its 5 best quarters: %+.4f (%.1f)'%(np.sort(d)[5:].mean(),t_stat(np.sort(d)[5:])),'by judged fold',[round(d[i:j].mean(),4) for i,j in((0,8),(8,16),(16,43))])
    dd=t0-b0;print('   correlation of its gain with the quarters where the network lost to linear: %.2f'%np.corrcoef(d,dd)[0,1])
