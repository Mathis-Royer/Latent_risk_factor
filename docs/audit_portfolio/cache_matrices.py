"""Save predicted matrices, vol and future returns for the 22 judged quarters."""
import sys,glob,json,re,numpy as np,torch
sys.path.insert(0,'.')
from src.forecast_vae.cross import *
from src.forecast_vae.data import Panel
S=sys.argv[1]; p=Panel.load('data/panels/partial500.npz')
for path in sorted(glob.glob('results/fvae/final/pilot_cross*_judge_s0.json')):
    rows=json.load(open(path))['row']; M={}
    for arm in('twin','vaelocal'):
        for s in range(3):
            c=torch.load(path.replace('_judge_s0.json',f'_{arm}_s{s}/best.pt'),map_location='cpu',weights_only=True)
            m=CrossVAE(CrossConfig(**c['cfg']));m.load_state_dict(c['model']);M.setdefault(arm,[]).append(m.eval())
    for k in rows:
        cfg=M['twin'][0].cfg;b=cross_batch(p,k,cfg,'cpu');u=p.members(k)
        C={'pca':pca_correlation(p,k,cfg).numpy().astype('f4')}
        with torch.no_grad():
            for a,ms in M.items():C[a]=torch.stack([m.correlation(b,False)[0].double() for m in ms]).mean(0).numpy().astype('f4')
        np.savez(f'{S}/diag/{k}.npz',vol=b.vol.numpy(),x=b.future.numpy(),future=p.r[k:k+63][:,u],
                 past=p.r[k-252:k][:,u],u=u,date=str(p.dates[k])[:10],**C)
        print(k,p.dates[k],len(u),flush=True)
