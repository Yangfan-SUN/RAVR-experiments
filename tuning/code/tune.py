from protocol import *
from risk import *
from compute_sa import location
import hashlib
def get_sa(L,b):
    with np.load(location(L,b)) as v:
        assert np.array_equal(v['ns'],NS)
        return v['values'].transpose(0,2,1,3),v['idx']
def tune(mode):
    ref=D['train']; L=ref['L']
    a=allocations(L)
    rows=[]
    if mode=='RAVR':
        specs=[(i,-1) for i in range(len(RAVR))]
        n=a[0]
    else:
        specs=[(i,j) for i in range(len(SA)) for j in range(1)]
        n=NS
    for b in ref['b']:
        if mode=='RAVR':arr=coeffs(L,b,a)
        else:
            raw,ids=get_sa(L,b)
            assert list(ids)==list(range(len(SA)))
            arr=raw[tuple(np.array(specs).T)]
        for z,x in itertools.product(ref['z'],ref['x']):
            q=qvalue(arr,b,z,x,n)
            h=crossed(q,n,D['primary_band'])
            loss=np.maximum(q-1-D['primary_band'],0.).mean(axis=-1)
            for j,(i,d) in enumerate(specs):
                rows.append(dict(method=mode,id=i,discard=d,b=b,z=z,x1=x[0],x2=x[1],
                                 entry=int(h[j]) if np.isfinite(h[j]) else '',excess=loss[j]))
    save(OUT/f'train_{mode}.csv',rows)
    table=[]
    for ix,(i,j) in enumerate(specs):
        sub=rows[ix::len(specs)]
        hits=[r['entry'] for r in sub]
        loss=np.mean(np.log([h or 2*NS[-1] for h in hits]))
        table.append(dict(method=mode,id=i,discard=j,missed=hits.count(''),mean_log_n=loss,geomean_charged=np.exp(loss),
                        excess=np.mean([r['excess'] for r in sub])))
    table.sort(key=lambda r:tuple(r[k] for k in ('missed','mean_log_n','excess','id','discard')))
    save(OUT/f'rank_{mode}.csv',table)
    best=table[0]
    info=RAVR[best['id']] if mode=='RAVR' else SA[best['id']]
    print(mode,info,best,flush=True)
    return dict(id=best['id'],discard=best['discard'],parameters=info)
def run():
    results={m:tune(m) for m in ('RAVR','SA')}
    results['design_sha256']=hashlib.sha256((ROOT/'design.json').read_bytes()).hexdigest()
    (OUT/'selected.json').write_text(json.dumps(results,indent=2)+'\n')
    save(OUT/'candidates_RAVR.csv',(dict(id=i,K0=k,T0_over_L=t,g0=g,tau=a) for i,(k,t,g,a) in enumerate(RAVR)))
    save(OUT/'candidates_SA.csv',(dict(id=i,cap=cap,c0=c0,nu=p,c=coeff(c0,p)) for i,(cap,c0,p) in enumerate(SA)))
if __name__=='__main__':run()
