"""Cash rule on every method's own daily returns, 2016-2021 (portfolios of the confirmation run)."""
import json,glob,numpy as np
D={}
for f in(2014,2016,2018):
    x=json.load(open(f'results/fvae/final/pilot_cross{f}_allocb_s0.json'))['daily']
    for n in x:D.setdefault(n,[]).append(np.array(x[n]).transpose(1,0,2).reshape(5,-1))
def st(r):
    nav=np.cumprod(1+r,1);return r.std(1).mean()*252**.5*100,(1-nav/np.maximum.accumulate(nav,1)).max(1).mean()*100,(r.mean(1)/r.std(1)).mean()*252**.5
for n in('equal weight','classic pca','classic twin','classic vaelocal','lin','net','free'):
    r=np.concatenate(D[n],1);v=np.zeros_like(r);s=(r[:,:42]**2).mean(1)
    for t in range(r.shape[1]):v[:,t]=np.sqrt(s*252);s=.94*s+.06*r[:,t]**2
    q=np.minimum(1,.08/v);q[:,:42]=1;c=abs(np.diff(q,axis=1,prepend=1))*.001
    print(f'{n:18s} full %.1f %.1f %.2f'%st(r),'| cash rule 8%% (invested %.0f%%) %.1f %.1f %.2f'%(q.mean()*100,*st(r*q-c)),'| same cash constant %.1f %.1f %.2f'%st(r*q.mean(1,keepdims=True)))
