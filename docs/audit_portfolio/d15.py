import sys,numpy as np,torch
sys.path.insert(0,'.')
from src.forecast_vae.cross import *
from src.forecast_vae.data import Panel
from src.forecast_vae.allocate import solve,risk_split,realised_directions
torch.set_num_threads(5);P=Panel.load('data/panels/long500.npz');M={}
for y in(1997,2004,2010):
    for a in('twin','vaelocal'):
        s=torch.load(f'results/fvae/hist_{y}/pilot_cross2016_{a}_s0/best.pt',map_location='cpu',weights_only=True);m=CrossVAE(CrossConfig(**s['cfg']));m.load_state_dict(s['model']);M[y,a]=m.eval()
R=[]
for k in range(P.row('2018-01-01'),P.row('2022-01-01')-62,63):
    u=P.members(k);b=cross_batch(P,k,M[1997,'twin'].cfg,'cpu');v=b.vol/b.vol.median();row={}
    g=np.random.default_rng(k);H=[np.sort(g.permutation(len(u))[:250]) for _ in range(4)];D=[realised_directions(torch.tensor(P.r[k:k+63][:,u[i]])) for i in H]
    with torch.no_grad():
        for key,m in M.items():
            C=m.correlation(b,False)[0];s=np.array([[float(x) for x in risk_split(solve(C[i][:,i]*torch.outer(v[i],v[i]),-v[i].log()),*d)] for i,d in zip(H,D)])
            row[key]=[dense_nll(C,b.future).item(),(s[:,0]-s[:,1]).mean(),np.exp(s[:,1]).mean(),(np.exp(s[:,0]/2)*252**.5*100).mean()]
    R.append(row)
A={x:np.array([r[x] for r in R]) for x in M};t=lambda d:d.mean(0)/(d.std(0,ddof=1)/len(d)**.5)
print(len(R),'quarters 2018-2021; error | score | bets | vol')
for x,a in A.items():print(x,a.mean(0).round(4))
for y in(1997,2004,2010):print('network - linear, start',y,(A[y,'vaelocal']-A[y,'twin']).mean(0).round(4),'t',t(A[y,'vaelocal']-A[y,'twin']).round(1))
for a in('twin','vaelocal'):
    for y in(1997,2010):print(a,y,'- 2004',(A[y,a]-A[2004,a]).mean(0).round(4),'t',t(A[y,a]-A[2004,a]).round(1))
