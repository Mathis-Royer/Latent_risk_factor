import sys,json,glob; sys.path.insert(0,'.')
import numpy as np, torch; torch.set_num_threads(5)
from src.forecast_vae.cross import *
P=Panel.load('data/panels/old500.npz'); out={}; rows=[]
for p in sorted(glob.glob('results/fvae/cross/*judge*.json')):
    s=json.load(open(p)); M={}
    for a in('twin','vae'):
        c=torch.load(p.replace('_judge_',f'_{a}_')[:-5]+'/best.pt',map_location='cpu',weights_only=True); M[a]=CrossVAE(CrossConfig(**c['cfg'])); M[a].load_state_dict(c['model']); M[a].eval()
    # training range of the state inputs
    f=int(p.split('cross')[-1][:4]); tr=torch.stack([cross_batch(P,k,M['twin'].cfg,'cpu').state for k in range(P.row('2004-01-01'),P.row(f'{f}-01-01')-63,63)])
    for k in s['row']:
        b=cross_batch(P,k,M['twin'].cfg,'cpu'); x=b.future; st=b.state
        with torch.no_grad():
            T,V=(M[a].correlation(b,False)[0] for a in('twin','vae'))
            b.state=tr.median(0).values; V0=M['vae'].correlation(b,False)[0]
            g=M['vae']; z=g.correlation(b,False)[2]
            b.state=st
            keep=g.load_beta.weight.clone(); g.load_beta.weight.zero_(); Vb=g.correlation(b,False)[0]; g.load_beta.weight.copy_(keep)
        n=dense_nll(T,x).item(); 
        for nm,C in{'vae':V,'state frozen at training median':V0,'no latent change of market link':Vb,'average of vae and twin':.5*(V+T)}.items(): out.setdefault(nm,[]).append(n-dense_nll(C,x).item())
        rows.append((str(P.dates[k]),round(out['vae'][-1],3),np.round(st.numpy(),2).tolist(),((st<tr.min(0).values)|(st>tr.max(0).values)).int().tolist(), 'mean corr twin/vae/real',[round((C.sum().item()-len(C))/len(C)/(len(C)-1),3) for C in(T,V,torch.nan_to_num(torch.corrcoef(x.T),0))]))
for r in rows[6:15]: print(r)
for nm,a in out.items(): a=np.array(a); print(f'{nm:34s} mean {a.mean():+.4f} t {a.mean()/(a.std(ddof=1)/len(a)**.5):4.1f} wins {(a>0).sum()}/{len(a)} worst {a.min():+.3f}')
