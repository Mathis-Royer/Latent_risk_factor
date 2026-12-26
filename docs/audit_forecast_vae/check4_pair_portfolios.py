"""Which price/volume information forecasts FUTURE co-movement of stock pairs (market removed), and does non-linearity help?"""
import sys,time; sys.path.insert(0,'.')
import numpy as np, pyarrow.parquet as pq, pyarrow.compute as pc, pandas as pd
from src.forecast_vae.data import Panel
from sklearn.ensemble import HistGradientBoostingRegressor
R='./'; P=Panel.load(R+'data/panels/old500.npz'); z=np.load(R+'data/panels/old500.npz')
t0=time.time(); perm=z['permno']; print(P.dates[0],P.dates[-1])
t=pq.read_table(R+'data/tiingo_us_equities.parquet',columns=['permno','date','volume'],filters=[('permno','in',perm.tolist())]).to_pandas()
v=t.drop_duplicates(['permno','date']).pivot(index='date',columns='permno',values='volume'); v.index=pd.to_datetime(v.index)
v=v.reindex(index=pd.to_datetime(P.dates),columns=perm).to_numpy(np.float32); lv=np.log1p(np.nan_to_num(v)); del t,v
sh=np.zeros_like(lv); c=np.vstack([np.zeros(lv.shape[1]),lv.astype(np.float64).cumsum(0)]); sh[63:]=np.clip(lv[63:]-(c[63:-1]-c[:-64])/63,-3,3); print('volume ok',round(time.time()-t0))
rng=np.random.default_rng(0)
def cor(X):
    X=X-X.mean(0); X=X/(np.sqrt((X**2).sum(0))+1e-9); return X.T@X
def resid(X):
    X=X/(np.sqrt((X**2).mean(0))+1e-9); f=X.mean(1); f=f/np.sqrt((f**2).mean()+1e-12); return X-np.outer(f,f@X/len(f)),f
import torch
from src.forecast_vae.model import factor_model,gaussian_nll
from src.forecast_vae.portfolio import optimize,entropy
def feats(k,sample):
    u=P.members(k); n=len(u); i,j=np.triu_indices(n,1)
    if sample: ss=rng.choice(len(i),12000,replace=False); i,j=i[ss],j[ss]
    e=P.e[k-1260:k][:,u]; q,f=resid(e); q1,_=resid(e[-252:]); C1=cor(q1); lam,V=np.linalg.eigh(C1); pcs=(V[:,-10:]*lam[-10:])@V[:,-10:].T; hop=C1@C1/n
    wk=q.reshape(252,5,n).sum(1); worst=f<np.quantile(f,.1); lead=q1[1:].T@q1[:-1]/251; ab=np.abs(q1)
    vol=np.log(np.sqrt((P.r[k-252:k][:,u]**2).mean(0))+1e-6); be=e[-252:].T@e[-252:].mean(1); r=lambda x:x.argsort().argsort()/n
    vr,br,mo=r(vol),r(be),r(P.r[k-252:k-21][:,u].sum(0)); g=lambda M:M[i,j]
    X=np.c_[g(C1),g(pcs),g(cor(q1[-63:])),g(cor(q[-504:-252])),g(cor(q)),g(cor(wk)),g(cor(q[worst])),g(hop),g((lead+lead.T)/2),g(cor(ab)),
       np.abs(vr[i]-vr[j]),vr[i]+vr[j],np.abs(br[i]-br[j]),br[i]+br[j],np.abs(mo[i]-mo[j]),mo[i]+mo[j]]
    y,_=resid(P.r[k:k+63][:,u]/np.sqrt(P.ewma[k:k+63][:,u])); return np.nan_to_num(X),np.nan_to_num(g(cor(y))),u,(i,j)
cut,end=P.row('2012-01-01'),P.row('2016-01-01')
A=[feats(k,True)[:2] for k in range(1260,cut-63,63)]; X=np.concatenate([a[0] for a in A]); Y=np.concatenate([a[1] for a in A]); print('train',X.shape,round(time.time()-t0))
def lin(c):
    m,sd=X[:,c].mean(0),X[:,c].std(0)+1e-9; B=np.c_[np.ones(len(X)),(X[:,c]-m)/sd]; w=np.linalg.solve(B.T@B+10*np.eye(B.shape[1]),B.T@Y); return lambda Z:np.c_[np.ones(len(Z)),(Z[:,c]-m)/sd]@w
allc=list(range(16)); gbm=HistGradientBoostingRegressor(max_iter=250,learning_rate=.05,max_leaf_nodes=31,min_samples_leaf=500,l2_regularization=10,early_stopping=False,random_state=0).fit(X,Y)
models={'PCA alone, recalibrated':lin([1]),'linear, all cross-stock features':lin(allc),'nonlinear, all cross-stock features':gbm.predict}
def score(w,Z,q=10):
    Z=Z-Z.mean(0); _,sv,V=np.linalg.svd(Z/len(Z)**.5,full_matrices=False); c=sv[:q]**2*(V[:q]@w)**2; tot=((Z@w)**2).mean(); return np.exp(entropy(np.append(c,max(tot-c.sum(),0))/tot))
out={}
for k in range(cut,end-63+1,63):
    Z,yy,u,(i,j)=feats(k,False); n=len(u); b=P.batch(k,504,63,252,10); past,y=b.past.double(),b.future.double(); vol=b.vol.double().numpy(); beta=b.beta[:,0].double().numpy(); fut=P.r[k:k+63][:,u]
    L,Fm,D=[a.numpy() for a in factor_model(torch.cat([b.beta,b.pca],1).double(),past)]
    M={'classic PCA 10 risk model':L@Fm@L.T+np.diag(D)}
    sb=np.sqrt(np.clip(1-beta**2,.05,None))
    for a,f in models.items():
        C=np.eye(n); p=f(Z); C[i,j]=p; C[j,i]=p; lam,V=np.linalg.eigh(C); C=(V*np.maximum(lam,.15))@V.T; d=np.sqrt(np.diag(C)); C=C/np.outer(d,d); T=np.outer(beta,beta)+C*np.outer(sb,sb); d=np.sqrt(np.diag(T)); M[a]=T/np.outer(d,d)
    yv=(y/(y.pow(2).mean(0).sqrt()+1e-6)).numpy()
    for a,C in M.items():
        ch=np.linalg.cholesky(C); nll=.5*(2*np.log(np.diag(ch)).sum()+(np.linalg.solve(ch,yv.T)**2).sum(0).mean())/n
        Sg=C*np.outer(vol,vol); lam,V=np.linalg.eigh(Sg); Lk,Fk=V[:,-10:],np.diag(lam[-10:]); Dk=np.clip(np.diag(Sg)-(Lk**2*lam[-10:]).sum(1),1e-7,None)
        # minimum variance on the FULL matrix (long only, 5% cap)
        we=optimize(Lk,Fk,Dk,1.0); wm=optimize(V,np.diag(lam),np.full(n,1e-12),0.0)
        o=out.setdefault(a,[]); o.append([nll,(fut@wm).std()*252**.5*100,score(we,fut),(fut@we).std()*252**.5*100])
print('quarters',len(o),'| correlation error, min-variance vol %, balance (future only), entropy vol %')
ref=np.array(out['classic PCA 10 risk model'])
for a,x in out.items():
    x=np.array(x); d=x-ref; print(f'{a:40s}',np.round(x.mean(0),3),'t vs classic',np.round(d.mean(0)/(d.std(0,ddof=1)/len(d)**.5+1e-12),1))
q=np.array(out['nonlinear, all cross-stock features'])-np.array(out['linear, all cross-stock features']); print('nonlinear minus linear',np.round(q.mean(0),4),'t',np.round(q.mean(0)/(q.std(0,ddof=1)/len(q)**.5),1))
print('s',round(time.time()-t0))
