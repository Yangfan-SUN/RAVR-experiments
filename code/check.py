"""Validation of the displayed estimates, plus a local check of bias cancellation."""
from design import *
import risk, audit

def run():
    t=read('risk.csv')
    assert len(t)==len(caps)
    for cap,row in zip(caps,t):
        assert all(float(row[k])==v for k,v in allocation(cap).items())
        for method in ('SA','RAVR'):
            assert abs(float(row['Q_'+method])-float(row['MSE_'+method])*int(row['n'])/Vstar)<1.e-10
    check=risk.entries(t)
    assert all(int(r['n'])==int(v['n']) and r['method']==v['method'] and r['pct']==int(v['pct'])
               for r,v in zip(check,read('entry.csv'),strict=True))
    for a in read('table.csv'):
        r=next(e for e in t if e['n']==a['n'])
        for c,m in [('SA_z0','Q_SA0'),('SA_z8','Q_SA'),('RAVR_z8','Q_RAVR')]:
            assert a[c]==r[m]
    print('Grid, accounting, risks and entry counts checked.',flush=True)

def independent():
    records=[]
    t=read('risk.csv')
    for j in [0,148,320,419,448,576,832]:
        r=t[j]
        n,k,T,m1,m2,m3=[int(r[q]) for q in ('n','K','T','m1','m2','m3')]
        exact=[audit.ravr(n,L,b,8,[1,1],k,T,float(r['eta'])*T,[m1,m2,m3])]
        exact.extend(audit.sa(n,L,b,z,[1,1],1.,2**(-.25),.875,0) for z in (8,0))
        for a,m in zip(exact,['RAVR','SA','SA0']):
            error=abs((a*n/Vstar)/float(r['Q_'+m])-1)
            assert error<1.e-9
            records.append(dict(n=n,method=m,relative_error=error))
    print('Largest relative discrepancy',max(r['relative_error'] for r in records))
    save('validation.csv',records)

def neighborhood():
    # The same two locked schedules with fixed K,T and all batch sizes.
    # Only the feedback coefficient and the SF step multiplier are varied.
    rows=[allocation(a) for a in caps]
    n=np.array([r['n'] for r in rows])
    out=[]
    for beta in (.25,.30,.35):
        v=2.25+4/(1+beta)**2
        s=risk.sa(n,beta)[:,0]
        for m in (.90,1.,1.1):
            x=np.array([risk.ravr(dict(r,eta=m*r['eta']),beta) for r in rows])
            qs=s*n/v
            qr=x[:,0]*n/v
            def first(q):
                last=np.flatnonzero((q<.90)|(q>1.10))
                return int(n[1+last[-1]]) if len(last) and last[-1]<len(n)-1 else None
            out.append(dict(b=beta,step_multiplier=m,min_mean_gain=x[:,1].min(),
                            max_mean_gain=x[:,1].max(),n_RAVR=first(qr),n_SA=first(qs)))
    save('local_check.csv',out)
    print(*out,sep='\n')
if __name__=='__main__':
    run()
    independent()
    neighborhood()
