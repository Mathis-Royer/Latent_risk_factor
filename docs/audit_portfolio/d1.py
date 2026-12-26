import sys,glob,os
for v in('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
import numpy as np
from multiprocessing import Pool
sys.path.insert(0,'.');sys.path.insert(0,'scripts')
from src.forecast_vae.portfolio import optimize,realized_balance,entropy
S=sys.argv[1];G=int(sys.argv[2]) if len(sys.argv)>2 else 2
fix=lambda C:C/np.sqrt(np.outer(np.diag(C),np.diag(C)))
def nll(C,x):
    l=np.linalg.cholesky(C+1e-6*np.eye(len(C)));w=np.linalg.solve(l,x.T)
    return (np.log(np.diag(l)).sum()+.5*(w**2).sum(0).mean())/len(C)
def split(C,k=10):
    l,v=np.linalg.eigh(C);t=(v[:,-k:]*l[-k:])@v[:,-k:].T;return t,C-t
def groups(C,x):
    l,v=np.linalg.eigh(C);l=np.maximum(l,1e-6)[::-1];v=v[:,::-1];q=((x@v)**2).mean(0)
    g=.5*(np.log(l)+q/l)/len(C);return [g[a:b].sum() for a,b in((0,1),(1,10),(10,50),(50,500))]
def W(C,vol,starts=False):
    l,V=np.linalg.eigh(C*np.outer(vol,vol));l=np.maximum(l,1e-9)
    return optimize(V[:,-10:],np.diag(l[-10:]),(V[:,:-10]**2*l[:-10]).sum(1),1.)
def bets(w,Sg,k=10):
    l,v=np.linalg.eigh(Sg);c=np.maximum(l[-k:],0)*(v[:,-k:].T@w)**2;T=w@Sg@w
    s=np.append(c,max(T-c.sum(),0))/T;return np.exp(entropy(s)),s[-2],s[-1]
def run(f):
    z=np.load(f);x=z['x'].astype(float);vol=z['vol'].astype(float);fut=z['future'].astype(float);n=len(vol);k=int(os.path.basename(f)[:-4])
    C={a:z[a].astype(float) for a in('pca','twin','vaelocal')}
    tt,rt=split(C['twin']);tv,rv=split(C['vaelocal'])
    C['T:twin R:vae']=fix(tt+rv);C['T:vae R:twin']=fix(tv+rt)
    m=(C['twin'].sum()-n)/n/(n-1);C['const']=np.full((n,n),m)+np.eye(n)*(1-m)
    out={'nll':{a:nll(c,x) for a,c in C.items()},'grp':{a:groups(C[a],x) for a in('twin','vaelocal')}}
    g=np.random.default_rng(k);P={};sim={}
    for _ in range(G):
        i=np.sort(g.permutation(n)[:n//2]);r=fut[:,i];sc=r.std(0)
        w={a:W(c[np.ix_(i,i)],vol[i]) for a,c in C.items()}
        w['equal']=np.full(len(i),1/len(i))
        emp=np.corrcoef(r.T);w['oracle half-true']=W(.5*emp+.5*C['vaelocal'][np.ix_(i,i)],vol[i])
        w['oracle realised']=W(.98*emp+.02*np.eye(len(i)),sc)
        for a,y in w.items():
            base=C['vaelocal' if a not in C else a][np.ix_(i,i)]*np.outer(vol[i],vol[i])
            b,mk,sp=bets(y,np.cov(r.T));pb,_,_=bets(y,base)
            pr=(r@y).std()*252**.5
            P.setdefault(a,[]).append([b,bets(y,np.cov(r.T),3)[0],bets(y,np.cov(r.T),30)[0],pb,mk,sp,pr,pr/np.sqrt(y@base@y*252),(y>1e-4).sum(),.5*abs(y-w['twin']).sum()])
        # world exactly as the VAE says: what does the referee show?
        Sg=C['vaelocal'][np.ix_(i,i)]*np.outer(vol[i],vol[i]);L=np.linalg.cholesky(Sg+1e-12*np.eye(len(i)))
        D=[g.normal(size=(63,len(i)))@L.T for _ in range(6)]
        for a in('const','pca','twin','vaelocal'):
            sim.setdefault(a,[]).append([bets(w[a],Sg)[0],np.mean([bets(w[a],np.cov(d.T))[0] for d in D]),np.sqrt(w[a]@Sg@w[a]*252)])
    out['P']={a:np.mean(v,0) for a,v in P.items()};out['sim']={a:np.mean(v,0) for a,v in sim.items()};out['date']=str(z['date']);return out
def show(t,d,ref='twin'):
    print('\n'+t)
    for a,v in d.items():
        e=v-d[ref];t=e.mean(0)/(e.std(0,ddof=1)/len(e)**.5+1e-12)
        print(f'{a:18s}',' '.join(f'{m:8.3f}({q:+5.1f})' for m,q in zip(v.mean(0),t)))
if __name__=='__main__':
    with Pool(5) as p:R=p.map(run,sorted(glob.glob(S+'/diag/*.npz')),1)
    show('NLL',{a:np.array([[r['nll'][a]] for r in R])for a in R[0]['nll']})
    show('NLL own directions 1 | 2-10 | 11-50 | 51-500',{a:np.array([r['grp'][a] for r in R])for a in R[0]['grp']})
    show('bets10 bets3 bets30 predicted_bets market_share rest_share vol vol_real/pred n_stocks turnover_vs_twin',{a:np.array([r['P'][a] for r in R])for a in R[0]['P']})
    show('SIMULATED world = VAE: true bets, bets seen in 63 d, vol',{a:np.array([r['sim'][a] for r in R])for a in R[0]['sim']})
    d=np.array([r['P']['vaelocal'][0]-r['P']['twin'][0] for r in R]);print('\ndiff balance by quarter',d.round(2),'se',d.std(ddof=1)/len(d)**.5)
    np.save(S+'/d1.npy',R,allow_pickle=True)
