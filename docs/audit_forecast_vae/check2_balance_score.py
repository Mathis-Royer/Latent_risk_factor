"""Is the balance score itself trustworthy? Same portfolios, several referees, ceiling, starting points, noise."""
import sys; sys.path.insert(0,'.'); sys.path.insert(0,'scripts')
import numpy as np, torch; torch.set_num_threads(4)
from src.forecast_vae.data import Panel
from src.forecast_vae.model import *
from src.forecast_vae.portfolio import optimize, entropy
from evaluate_forecast_vae import pca_factors
R='./'; P=Panel.load(R+'data/panels/old500.npz')
def load(p):
    s=torch.load(R+f'results/fvae/{p}/best.pt',map_location='cpu',weights_only=True);m=ForecastVAE(ForecastVAEConfig(**s['cfg']));m.load_state_dict(s['model']);return m.eval()
M={'VAE+PCA':load('old/pilot_pca10_vae_s0'),'VAE alone':load('old/pilot_pca0_vae_s0'),'linear+PCA':load('old/pilot_pca10_twin_s0')}
def score(w,X,q=10):
    X=X-X.mean(0); _,s,V=np.linalg.svd(X/len(X)**.5,full_matrices=False); c=s[:q]**2*(V[:q]@w)**2; tot=float(((X@w)**2).mean())
    sh=np.append(c,max(tot-c.sum(),0))/tot; return np.exp(entropy(sh)),sh[0],sh[-1]
out,ov={},[]
v0,v1=P.row('2014-01-01'),P.row('2016-01-01')
for k in range(v0,v1-63+1,63):
    u=P.members(k); fut=P.r[k:k+63][:,u]; b=P.batch(k,504,63,252,10); pca=pca_factors(b); n=len(u)
    W={'equal':np.full(n,1/n),'PCA minvar':optimize(*pca,0.),'PCA entropy':optimize(*pca,1.)}
    for a,m in M.items(): W[a+' entropy']=optimize(*[x.numpy() for x in covariance(m,P.batch(k,504,63,252,m.cfg.n_pca))],1.)
    # referee knows the future: best attainable score
    X=np.r_[P.r[k-126:k+63][:,u]]; X=X-X.mean(0); _,s,V=np.linalg.svd(X/len(X)**.5,full_matrices=False)
    res=(X-(X@V[:10].T)@V[:10]).var(0)+1e-8
    W['oracle (sees the referee)']=optimize(V[:10].T,np.diag(s[:10]**2),res,1.)
    ov.append([1-.5*np.abs(W['PCA entropy']-W[a]).sum() for a in ('PCA minvar','VAE+PCA entropy','VAE alone entropy','linear+PCA entropy')])
    for a,w in W.items():
        o=out.setdefault(a,[]); cur=score(w,P.r[k-126:k+63][:,u]); f=score(w,fut); f3=score(w,fut,3); f20=score(w,fut,20)
        mk=fut.mean(1); beta=np.cov(fut@w,mk)[0,1]/mk.var(ddof=1); r2=np.corrcoef(fut@w,mk)[0,1]**2
        o.append([cur[0],f[0],f3[0],f20[0],cur[1],cur[2],r2,beta,(w>1e-4).sum(),1/(w**2).sum()])
print('periods',len(ov),'| columns: current score, future only, 3 comps, 20 comps, share PC1, share specific, R2 with market, beta, stocks, eff. stocks')
for a,x in out.items(): print(f'{a:28s}',np.round(np.mean(x,0),2))
ref=np.array(out['PCA entropy'])
for a,x in out.items():
    d=np.array(x)[:,:4]-ref[:,:4]; print(f'{a:28s} diff vs PCA entropy',np.round(d.mean(0),2),'t',np.round(d.mean(0)/(d.std(0,ddof=1)/len(d)**.5+1e-9),1))
print('weights shared with PCA entropy: minvar, VAE+PCA, VAE alone, linear',np.round(np.mean(ov,0),2))
