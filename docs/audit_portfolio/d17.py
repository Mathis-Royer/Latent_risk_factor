"""Why the cash rule worked in 2016-2021 and not in 2023-2026, and what it does over 63 years of US market."""
import sys,json,zipfile;sys.path.insert(0,'.')
import numpy as np
from scripts.backtest_cash import cash_rule,compare,sharpe
def res(file):
    j=json.load(open(file));return np.array(j['dates'],'datetime64[D]'),np.array(j['bill']),{k:np.array(v) for k,v in j['excess'].items()}
ex_all={}
for f in(sys.argv[1]+'/used.json','results/fvae/holdout_2023.json'):
    d,b,E=res(f);r=E['linear'];z=E['linear + cash'];x,sh=cash_rule(r+b,b,.08,np.r_[r+b][:63]);cost=.001*abs(np.diff(sh,prepend=sh[0]));m=sh.mean()
    print(d[0],d[-1],'linear: yearly excess full %.2f%% | constant share %.2f%% | timing %.2f%% | costs -%.2f%%'%(252e2*r.mean(),252e2*m*r.mean(),252e2*((sh-m)*r).mean(),252e2*cost.mean()),'sharpe const %.2f -> no-cost %.2f -> %.2f'%(sharpe(r),sharpe(sh*r),sharpe(sh*r-cost)))
    y=d.astype('datetime64[Y]')
    print('  timing by year (%):',{str(q):round(1e2*((sh-m)*r)[y==q].sum(),1) for q in np.unique(y)})
    v=np.array([np.sqrt((r[max(0,t-22):t-1]**2).mean()*252) if t>5 else np.nan for t in range(len(r))]);ok=np.isfinite(v);c=np.quantile(v[ok],[.33,.67])
    for n,q in(('calm',v<c[0]),('middle',(v>=c[0])&(v<c[1])),('agitated',v>=c[1])):print('   after a %s month: excess %.1f%%/yr, vol %.1f%%'%(n,252e2*r[ok&q].mean(),r[ok&q].std()*1587))
    for k in E:
        if not k.endswith('cash'):ex_all.setdefault(k,[]).append((E[k],E[k+' + cash']))
print('\nboth periods together (9.8 years, partly used):')
for k,v in ex_all.items():
    a,c=(np.concatenate([q[i] for q in v]) for i in(0,1));L=np.concatenate([q[0] for q in ex_all['linear']])
    print(f'  {k:26s} Sharpe {sharpe(a):.2f} with cash {sharpe(c):.2f}: '+'%+.2f [%+.2f, %+.2f]'%compare(c,a)+' | against linear, full: '+('%+.2f [%+.2f, %+.2f]'%compare(a,L) if k!='linear' else ''))
z=zipfile.ZipFile('data/external/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip');rows=[l.split(',') for l in z.read(z.namelist()[0]).decode('latin-1').splitlines()]
rows=[l for l in rows if len(l)==7 and l[0].strip().isdigit()];y=np.array([int(l[0][:4]) for l in rows]);mk=np.array([float(l[1]) for l in rows])/100;rf=np.array([float(l[6]) for l in rows])/100
x,sh=cash_rule((mk+rf)[63:],rf[63:],.08,(mk+rf)[:63]);e=x-rf[63:];q=mk[63:];y=y[63:];nav=lambda a:(lambda n:(1-n/np.maximum.accumulate(n)).max())(np.cumprod(1+a))
print('\nUS market %d-%d: Sharpe full %.2f, rule %.2f, diff %+.2f [%+.2f, %+.2f]; loss %.0f%% -> %.0f%%; invested %.0f%%; same constant cash loss %.0f%%'%(y[0],y[-1],sharpe(q),sharpe(e),*compare(e,q,1500),100*nav(q+rf[63:]),100*nav(x),100*sh.mean(),100*nav(q*sh.mean()+rf[63:])))
for a in range(1963,2026,9):
    i=(y>=a)&(y<a+9);print('  %d-%d full %.2f rule %.2f (%+.2f)'%(a,min(a+8,2026),sharpe(q[i]),sharpe(e[i]),sharpe(e[i])-sharpe(q[i])))
