import sys,json,glob,re; sys.path.insert(0,'.')
import numpy as np, torch; torch.set_num_threads(5)
from src.forecast_vae.cross import *
P=Panel.load('data/panels/old500.npz'); perm=np.load('data/panels/old500.npz')['permno']
def white(C,x):
    ch=torch.linalg.cholesky(C.double()+1e-6*torch.eye(len(C))); W=torch.linalg.solve_triangular(ch,x.double().T,upper=False); return ch,W
allq=[]
for p in sorted(glob.glob('results/fvae/cross/*judge*.json')):
    s=json.load(open(p)); M={}
    for a in('twin','vae'):
        c=torch.load(p.replace('_judge_',f'_{a}_')[:-5]+'/best.pt',map_location='cpu',weights_only=True); M[a]=CrossVAE(CrossConfig(**c['cfg'])); M[a].load_state_dict(c['model']); M[a].eval()
    for i,k in enumerate(s['row']):
        b=cross_batch(P,k,M['twin'].cfg,'cpu'); u=P.members(k); x=b.future; n=len(u)
        with torch.no_grad(): C={a:m.correlation(b,False)[0] for a,m in M.items()}
        full=s['twin'][i]-s['vae'][i]
        past=b.kernels[0]*torch.outer((1-b.beta**2).sqrt(),(1-b.beta**2).sqrt())+torch.outer(b.beta,b.beta); past.fill_diagonal_(0)
        rest={}
        for th in(.95,.9,.8):
            keep=past.max(1).values<th; rest[th]=(int((~keep).sum()),(dense_nll(C['twin'][keep][:,keep],x[:,keep])-dense_nll(C['vae'][keep][:,keep],x[:,keep])).item())
        # per-day gain, to see whether a few days or stocks dominate
        day={a:(torch.diagonal(white(C[a],x)[0]).log().sum()+.5*white(C[a],x)[1].pow(2).sum(0))/n for a in C}; d=(day['twin']-day['vae']).numpy()
        v=torch.linalg.inv(C['vae'].double()+1e-6*torch.eye(n)); z=(x.double()@v)/torch.diagonal(v).sqrt(); worst=int(z.pow(2).mean(0).argmax()); j=int(past[worst].argmax())
        print(P.dates[k],f'gain {full:+.4f} | without pairs >.95 {rest[.95][0]:3d} stocks {rest[.95][1]:+.4f} | >.9 {rest[.9][0]:3d} {rest[.9][1]:+.4f} | >.8 {rest[.8][0]:3d} {rest[.8][1]:+.4f} | median day {np.median(d):+.4f} worst day {d.min():+.3f} | worst stock {perm[u[worst]]} z2 {z.pow(2).mean(0).max():.0f} past corr {past[worst].max():.2f} with {perm[u[j]]}, vae {C["vae"][worst,j]:.3f} twin {C["twin"][worst,j]:.3f}, future {torch.corrcoef(x.T)[worst,j]:.2f}',flush=True); allq.append([full]+[rest[t][1] for t in rest])
a=np.array(allq); print('mean gain',a.mean(0).round(4),'t',(a.mean(0)/(a.std(0,ddof=1)/len(a)**.5)).round(1),'wins',(a>0).sum(0),len(a))
