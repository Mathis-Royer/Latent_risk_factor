import sys,glob,os
for v in('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
import numpy as np
from multiprocessing import Pool
sys.path.insert(0,'.');sys.path.insert(0,sys.argv[1])
from d1 import bets,show
from d3 import W
S=sys.argv[1]
def emp_of(r):
    sd=np.maximum(r.std(0),.002);q=(r-r.mean(0))/sd;c=q.T@q/63+1e-3*np.eye(r.shape[1]);d=np.sqrt(np.diag(c));return c/np.outer(d,d),sd
def sc(w,Sg):
    v=np.sqrt(w@Sg@w*252);b=bets(w,Sg)[0];return [b,v,2*np.log(v)-np.log(b)]
def run(f):
    z=np.load(f);vol=z['vol'].astype(float);fut=z['future'].astype(float);n=len(vol);k=int(os.path.basename(f)[:-4]);g=np.random.default_rng(k)
    C={a:z[a].astype(float) for a in('pca','twin','vaelocal')};C['const']=np.full((n,n),.3)+.7*np.eye(n);A={};B={};X={}
    i=np.sort(g.permutation(n)[:n//2]);ix=np.ix_(i,i);r=fut[:,i];v=vol[i];Sg=np.cov(r.T);emp,sd=emp_of(r)
    w={a:W(c[ix],v) for a,c in C.items()}
    for al in(0.,1.,5.,20.):w[f'foresight a{al:g}']=W(emp,sd,al)
    for a,y in w.items():A[a]=sc(y,Sg)
    # same, in a world where the VAE is exactly right
    St=C['vaelocal'][ix]*np.outer(v,v);L=np.linalg.cholesky(St+1e-12*np.eye(len(i)));acc={}
    for _ in range(3):
        d=g.normal(size=(63,len(i)))@L.T;e2,s2=emp_of(d);Sd=np.cov(d.T)
        for a in('const','pca','twin','vaelocal'):acc.setdefault(a,[]).append(sc(w[a],Sd)+sc(w[a],St))
        y=W(e2,s2);acc.setdefault('foresight a1',[]).append(sc(y,Sd)+sc(y,St))
    B={a:np.mean(x,0) for a,x in acc.items()}
    # share of the ten realised main directions captured by the forecast's ten, and of the portfolio-relevant variance
    lr,vr=np.linalg.eigh(Sg);Vr=vr[:,-10:];h=vr[:,-9:]
    half=[np.linalg.eigh(np.cov(r[j::2].T))[1] for j in(0,1)]
    for a in C:
        U=np.linalg.eigh(C[a][ix]*np.outer(v,v))[1]
        X[a]=[(U[:,-1]@vr[:,-1])**2]+[((U[:,-10:].T@vr[:,-j])**2).sum() for j in(2,3,5,8,10)]
    X['realised odd vs even days']=[(half[0][:,-1]@half[1][:,-1])**2]+[((half[0][:,-10:].T@half[1][:,-j])**2).sum() for j in(2,3,5,8,10)]
    cr=[]
    if str(z['date'])=='2020-01-02':
        for a,c in C.items():
            y=W(c,vol);p=fut@y;nav=np.cumprod(1+p);cr.append((a,'loss %.3f'%(1-nav/np.maximum.accumulate(nav)).max(),'beta %.2f'%(np.cov(p,fut.mean(1))[0,1]/fut.mean(1).var(ddof=1))))
        p=fut.mean(1);nav=np.cumprod(1+p);cr.append(('equal','%.3f'%(1-nav/np.maximum.accumulate(nav)).max()))
        y=W(*emp_of(fut));p=fut@y;nav=np.cumprod(1+p);cr.append(('foresight','%.3f'%(1-nav/np.maximum.accumulate(nav)).max()))
    return A,B,X,cr
if __name__=='__main__':
    with Pool(5) as p:R=p.map(run,sorted(glob.glob(S+'/diag/*.npz')),1)
    for j,t in enumerate(('REAL: bets | vol | log var per bet','WORLD=VAE: seen bets, vol, score | true bets, vol, score','Overlap of forecast top10 with realised direction 1,2,3,5,8,10')):
        show(t,{a:np.array([r[j][a] for r in R])for a in R[0][j]})
    d=np.array([np.array(r[0]['vaelocal'])-r[0]['twin'] for r in R]);print('SE of vae-twin',d.std(0,ddof=1)/22**.5)
    print([r[3] for r in R if r[3]])
