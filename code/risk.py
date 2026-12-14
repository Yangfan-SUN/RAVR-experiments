"""Trace risks for the problem in design.py. No Monte Carlo smoothing."""
import io, os, math, subprocess, tempfile
from design import *

def ravr(r,b=b):
    # At the nominal gain the first coordinate stays in [-1.5,1.5].
    # For the checks with L*eta<=1.1 all inner iterates have |v1|<=4.5
    # and the convex pre-update average again has |u1|<=1.5.
    k,t,h=r['K'],r['T'],r['eta']
    j=np.arange(t,dtype=float)
    A=(1.-L*h)**j
    C=(1.-h)**j
    d=A.mean()
    c=C.mean()
    e=(1+b)*c-b
    # Fresh, centered inner signs. The last post-update iterate is not averaged.
    h2=np.sum(((1.-A)*(1.-C[::-1]))**2)/t**2
    assert 0 < e < 1 and 0 < d < 1
    powers=np.arange(1,k+1)
    df,ds=d**powers,e**powers
    wf=((1.-df[::-1])/(1.-d)/k)**2
    ws=((1.-ds[::-1])/(1.-e)/k)**2
    # F and S are uncentered second moments at the block input.
    F=S=1.
    for m in (r['m1'],r['m2'],r['m3']):
        f=F
        F*=df.mean()**2
        S*=ds.mean()**2
        vf=2.25*(1-d)**2/m
        for i in range(k):
            # The random errors within a round are orthogonal to its input.
            vs=(1-c)**2*(4+zeta**2*f)/m+zeta**2*h2*(f+2.25/m)
            F+=wf[i]*vf
            S+=ws[i]*vs
            f=d*d*f+vf
    return float(F+S),float(e)

def sa(ns,b=b):
    with tempfile.TemporaryDirectory() as td:
        exe=Path(td)/'sa'
        subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-ffp-contract=off',
                        ROOT/'code'/'sa.cpp','-o',exe],check=True)
        raw=subprocess.check_output([exe,str(b)],input=''.join(f'{n}\n' for n in ns),text=True)
    a=np.loadtxt(io.StringIO(raw),ndmin=2)
    assert np.array_equal(ns,a[:,0])
    return a[:,1:]

def entries(data):
    answer=[]
    for m in ['RAVR','SA']:
        q=np.array([float(r['Q_'+m]) for r in data])
        for pct in [25,10]:
            outside=np.flatnonzero((q<1-pct/100)|(q>1+pct/100))
            j=outside[-1]+1 if len(outside) else 0
            assert j<len(q)
            answer.append(dict(method=m,pct=pct,n=data[j]['n'],Q=q[j],
                               previous_n=data[j-1]['n'] if j>0 else '',
                               previous_Q=q[j-1] if j>0 else ''))
    return answer

def run():
    rows=[allocation(cap) for cap in caps]
    ns=[r['n'] for r in rows]
    assert np.all(np.diff(ns)>0)
    s=sa(ns)
    aux={c['n'] for c in cloud_rows}
    table=[]
    for r,(ms,ms0) in zip(rows,s):
        n=r['n']
        mr,e=ravr(r)
        r.update(mean_gain=e,MSE_RAVR=mr,MSE_SA=ms,Q_RAVR=mr*n/Vstar,Q_SA=ms*n/Vstar,Q_SA0=ms0*n/Vstar)
        if n in aux:
            table.append(dict(n=n,SA_z0=ms0*n/Vstar,SA_z8=ms*n/Vstar,RAVR_z8=mr*n/Vstar))
    save('risk.csv',rows)
    save('entry.csv',entries(rows))
    save('table.csv',table)
    save('budgets.csv',cloud_rows)

def load_xy(r):
    n=r['n']
    a=np.loadtxt(OUT/f'cloud_{n}.csv',delimiter=',',skiprows=1)
    assert a.shape==(paths,6) and np.array_equal(a[:,0],np.arange(paths))
    return np.sqrt(n)*a[:,1:3],np.sqrt(n)*a[:,3:5],np.sqrt(n)*a[:,[3,5]]

def summarize():
    res=[]
    true={int(t['n']):t for t in read('table.csv')}
    for r in cloud_rows:
        n=r['n']
        for m,p in zip(['RAVR','SA','SA0'],load_xy(r)):
            mah=np.sum((p@np.linalg.inv(V))*p,axis=1)
            hits=np.count_nonzero(mah<=-2*math.log(.10))
            prob=hits/paths
            # Wilson interval for the coverage of the reference ellipse.
            z=1.95996398454
            den=1+z*z/paths
            cent=(prob+z*z/(2*paths))/den
            err=z*np.sqrt(prob*(1-prob)/paths+z*z/(4*paths**2))/den
            q=np.sum(p*p,axis=1)/Vstar
            truth=float(true[n]['SA_z0' if m=='SA0' else m+'_z8'])
            se=q.std(ddof=1)/np.sqrt(paths)
            assert abs(q.mean()-truth)<6*se
            res.append(dict(n=n,method=m,paths=paths,seed=r['seed'],count=hits,coverage=prob,
                            low95=cent-err,high95=cent+err,exact_Q=truth,mc_Q=q.mean(),mc_se=se))
    save('coverage.csv',res)

if __name__=='__main__':
    run()
