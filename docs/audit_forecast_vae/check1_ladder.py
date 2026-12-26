"""Why do the arms look alike? Ladder of errors, noise of the differences, similarity of the matrices, ablations."""
import sys; sys.path.insert(0,'.')
import numpy as np, torch
from src.forecast_vae.data import Panel
from src.forecast_vae.model import *
torch.manual_seed(0); torch.set_num_threads(4)
R='./'
P=Panel.load(R+'data/panels/old500.npz')
def load(p):
    s=torch.load(R+f'results/fvae/{p}/best.pt',map_location='cpu',weights_only=True);m=ForecastVAE(ForecastVAEConfig(**s['cfg']));m.load_state_dict(s['model']);return m.eval()
M={'twin+PCA':load('old/pilot_pca10_twin_s0'),'VAE+PCA':load('old/pilot_pca10_vae_s0'),'VAE small':load('old_petit/pilot_pca10_vae_s0'),
   'untrained+PCA':load('old/pilot_pca10_untrained_s0'),'VAE alone':load('old/pilot_pca0_vae_s0'),'twin alone':load('old/pilot_pca0_twin_s0')}
v0,v1=P.row('2014-01-01'),P.row('2016-01-01')
rows=np.linspace(v0,v1-63,8).astype(int)
z=torch.zeros
def corr(L,F,D): 
    C=L@F@L.T; C=C+torch.diag(D); return C
def nllC(C,lm,y):
    x=y*torch.exp(-lm); ch=torch.linalg.cholesky(C); q=torch.linalg.solve_triangular(ch,x.T,upper=False).pow(2).sum(0).mean()
    return (0.5*(2*ch.diagonal().log().sum()+2*lm.sum()+q)/len(C)).item()
res,sim={},{}
def add(n,x): res.setdefault(n,[]).append(x)
for k in rows:
    b=P.batch(int(k),504,63,252,10); past,y=b.past.double(),b.future.double(); n=y.shape[1]; o=z(n,dtype=torch.float64)
    add('0 no correlation',nllC(torch.eye(n,dtype=torch.float64),o,y))
    U,s,Vh=torch.linalg.svd(past-torch.outer(past.mean(1)/past.mean(1).pow(2).mean().sqrt(),b.beta[:,0].double()),full_matrices=False)
    for q in (0,3,10,20,40):
        B=torch.cat([b.beta.double(),Vh[:q].T*n**.5],1); f=factor_model(B,past); add(f'1 PCA {q}',gaussian_nll(*f,o,y).item())
        if q==10:
            pc=f; ratio=y.pow(2).mean()
    # vol fixed for all stocks with the linear twin's volatility head only
    t=M['twin+PCA']; bt,lt,_=t.exposures(b,False); lt=lt.detach().double()
    add('2 PCA 10 + twin volatility',gaussian_nll(*pc,lt,y).item())
    C=past.T@past/len(past)
    for a in (.3,.5,.7): add(f'1 sample shrunk {a} to PCA10',nllC((1-a)*C+a*corr(*pc),o,y))
    # ceiling: factors read on the odd future days, judged on the even future days (compare with PCA on the same days)
    ev,od=y[::2],y[1::2]
    add('8 [even days] PCA 10',gaussian_nll(*pc,o,ev).item())
    vo=0.5*torch.log(1e-3+0.5*od.pow(2).mean(0)+0.5*od.pow(2).mean())
    add('8 [even days] future volatility known',gaussian_nll(*pc,vo,ev).item())
    od2=od/(od.pow(2).mean(0).sqrt()+1e-6); mix=torch.cat([past*(0.5/len(past))**.5*len(past)**.5,od2*(0.5/len(od2))**.5*len(past)**.5])
    _,_,V2=torch.linalg.svd(mix,full_matrices=False); f2=factor_model(torch.cat([b.beta.double(),V2[1:11].T*n**.5],1),mix/1.0)
    add('8 [even days] future correlation half known',gaussian_nll(*f2,vo,ev).item())
    Cs={'PCA 10':corr(*pc)}
    for name,m in M.items():
        bb=P.batch(int(k),504,63,252,m.cfg.n_pca)
        with torch.no_grad(): B,lm,_=m.exposures(bb,False)
        B,lm=B.double(),lm.double(); f=factor_model(B,past); add('3 '+name,gaussian_nll(*f,lm,y).item()); Cs[name]=corr(*f)
        kk=1+m.cfg.n_pca
        add('4 '+name+' | learned factors removed',gaussian_nll(*factor_model(B[:,:kk],past),lm,y).item())
        add('4 '+name+' | volatility head removed',gaussian_nll(*f,o,y).item())
        if m.cfg.use_encoder:
            p=torch.randperm(n); q=bb.path; bb.path=q[p]
            with torch.no_grad(): B2,l2,_=m.exposures(bb,False)
            add('5 '+name+' | paths swapped between stocks',gaussian_nll(*factor_model(B2.double(),past),l2.double(),y).item())
    iu=torch.triu_indices(n,n,1); g=lambda c:c[iu[0],iu[1]].numpy()
    fut=torch.nan_to_num(torch.corrcoef(y.T))
    for a in Cs: sim.setdefault('similarity with PCA 10: '+a,[]).append(np.corrcoef(g(Cs[a]),g(Cs['PCA 10']))[0,1]); sim.setdefault('correlation with realized: '+a,[]).append(np.corrcoef(g(Cs[a]),g(fut))[0,1])
ref=np.array(res['3 twin+PCA']); 
print('mean error | minus twin+PCA | t (non-overlapping scale: 8 periods)')
for n_,x in sorted(res.items()):
    d=np.array(x)-ref; print(f'{n_:52s}{np.mean(x):9.4f}{d.mean():+9.4f}{d.mean()/(d.std(ddof=1)/8**.5+1e-12):7.1f}')
for n_,x in sorted(sim.items()): print(f'{n_:52s}{np.mean(x):7.3f}')
