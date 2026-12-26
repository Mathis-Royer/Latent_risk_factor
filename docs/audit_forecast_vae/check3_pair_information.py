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
rows=[k for k in range(1260,P.row('2016-01-01')-63,63)]; F=[];Y=[];Yo=[];Ye=[];G=[]
for k in rows:
    u=P.members(k); n=len(u); i,j=np.triu_indices(n,1); s=rng.choice(len(i),12000,replace=False); i,j=i[s],j[s]
    e=P.e[k-1260:k][:,u]; q,f=resid(e); q1,_=resid(e[-252:])
    y,_=resid(P.r[k:k+63][:,u]/np.sqrt(P.ewma[k:k+63][:,u])); 
    C1=cor(q1); lam,V=np.linalg.eigh(C1); pcs=(V[:,-10:]*lam[-10:])@V[:,-10:].T; hop=C1@C1/n
    wk=q[-1260:].reshape(252,5,n).sum(1); worst=f<np.quantile(f,.1); vs,_=resid(sh[k-252:k][:,u]+1e-6*rng.normal(size=(252,n)))
    lead=q1[1:].T@q1[:-1]/251; ab=np.abs(q1); vol=np.log(np.sqrt((P.r[k-252:k][:,u]**2).mean(0))+1e-6); be=e[-252:].T@e[-252:].mean(1); r=lambda x:x.argsort().argsort()/n
    vr,br,mo=r(vol),r(be),r(P.r[k-252:k-21][:,u].sum(0)); lvr=r(np.log1p((lv[k-63:k][:,u]).mean(0)))
    g=lambda M:M[i,j]
    F.append(np.c_[g(C1),g(pcs),g(cor(q1[-63:])),g(cor(q[-504:-252])),g(cor(q)),g(cor(wk)),g(cor(q[worst])),g(hop),g((lead+lead.T)/2),g(cor(ab)),
       np.abs(vr[i]-vr[j]),vr[i]+vr[j],np.abs(br[i]-br[j]),br[i]+br[j],np.abs(mo[i]-mo[j]),mo[i]+mo[j],g(cor(vs)),np.abs(lvr[i]-lvr[j]),lvr[i]+lvr[j]])
    Y.append(g(cor(y)));Yo.append(g(cor(y[::2])));Ye.append(g(cor(y[1::2])));G.append(np.full(len(i),k))
F,Y,Yo,Ye,G=[np.nan_to_num(np.concatenate(a)) for a in (F,Y,Yo,Ye,G)]; print('features',F.shape,round(time.time()-t0))
tr,te=G<P.row('2012-01-01')-63,G>=P.row('2012-01-01'); ks=np.unique(G[te])
rho=np.corrcoef(Yo[te],Ye[te])[0,1]; print(f'half-period reliability {rho:.3f} -> best attainable R2 on the full period {2*rho/(1+rho):.3f}')
def r2(p): return np.array([1-((Y[G==k]-p[G==k])**2).sum()/((Y[G==k]-Y[tr].mean())**2).sum() for k in ks])
def lin(c):
    X=F[:,c]; m,s=X[tr].mean(0),X[tr].std(0)+1e-9; A=np.c_[np.ones(len(X)),(X-m)/s]; b=np.linalg.solve(A[tr].T@A[tr]+10*np.eye(A.shape[1]),A[tr].T@Y[tr]); return A@b
def gb(c): 
    sub=np.flatnonzero(tr); return HistGradientBoostingRegressor(max_iter=250,learning_rate=.05,max_leaf_nodes=31,min_samples_leaf=500,l2_regularization=10,early_stopping=False,random_state=0).fit(F[sub][:,c],Y[sub]).predict(F[:,c])
per_stock=list(range(10,16)); base=[0]; pca=[0,1]; hist=[0,1,2,3,4]; price=hist+[5,6,7,8,9]; allp=price+per_stock; vol=allp+[16,17,18]
res={}
for nme,cols in {'per-stock features only (what the VAE encoder can see)':per_stock,'PCA 10, 1 year':[1],'sample correlation 1 year':base,'+ PCA':pca,'+ other windows up to 5 years':hist,'+ weekly, bad days, graph, lead-lag, vol links':price,'+ per-stock features':allp,'+ volume':vol}.items():
    a,b=r2(lin(cols)),r2(gb(cols)); res[nme]=(a,b); print(f'{nme:58s} linear {a.mean():.3f}  nonlinear {b.mean():.3f}',flush=True)
def cmp(n1,x,n2,y): d=x-y; print(f'{n1} minus {n2}: {d.mean():+.4f}, t {d.mean()/(d.std(ddof=1)/len(d)**.5):.1f} over {len(d)} separate quarters')
L=list(res); cmp('5y windows lin',res[L[4]][0],'PCA lin',res[L[1]][0]); cmp('all price lin',res[L[6]][0],'windows lin',res[L[4]][0]); cmp('all price NONLIN',res[L[6]][1],'all price lin',res[L[6]][0]); cmp('volume nonlin',res[L[7]][1],'all price nonlin',res[L[6]][1]); cmp('volume lin',res[L[7]][0],'all price lin',res[L[6]][0])
print('total s',round(time.time()-t0))
