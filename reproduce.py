"""Rebuild the three thesis figures and the table of normalized risks."""
import os, sys, time, argparse, json
from pathlib import Path
sys.dont_write_bytecode=True
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'code'))
import design, risk, check, cloud, plot, assemble

def main():
    if not __debug__:
        raise RuntimeError('Run with assertions enabled.')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--from-data',action='store_true',help='Reuse population moments and all simulated estimates.')
    opts=p.parse_args()
    start=time.perf_counter()
    selection=json.loads((root/'tuning/results/selected.json').read_text())
    assert selection['RAVR']['parameters']==[12,3,4,2.25]
    assert selection['SA']['parameters']==[1.,.125,.875]
    assert (design.b,design.L,design.zeta,design.paths)==(.3,1024,8,2048)
    if not opts.from_data:
        risk.run()
        print('Population risk, seconds',round(time.perf_counter()-start,3),flush=True)
        cloud.run(design.cloud_rows,design.paths)
        check.independent()
        check.neighborhood()
    check.run()
    risk.summarize()
    validate_text()
    plot.run()
    assemble.table()
    print('Finished in %.2f seconds.'%(time.perf_counter()-start))

def validate_text():
    # Reject stale numerical statements when a user changes the parameters.
    bands={(r['method'],int(r['pct'])):int(r['n']) for r in design.read('entry.csv')}
    assert bands=={('RAVR',10):1155924,('SA',10):10194226,('RAVR',25):301777,('SA',25):2749285}
    rows=design.read('risk.csv')
    states=[float(r['Q_RAVR'])<float(r['Q_SA']) for r in rows]
    assert all(a==(int(r['n'])>=22672) for a,r in zip(states,rows))
    assert int(rows[states.index(True)-1]['n'])==22428
    assert {int(r['n']):int(r['count']) for r in design.read('coverage.csv') if r['method']=='SA0'}=={8190:0,131070:700,2097150:1679,33554430:1822}
    counts=[int(r['count']) for r in design.read('coverage.csv')]
    assert counts==[74,189,0,1507,694,700,1768,1490,1679,1824,1795,1822]
    ratios=[int(r['n_SA'])/int(r['n_RAVR']) for r in design.read('local_check.csv')]
    assert len(ratios)==9 and round(min(ratios),2)==7.26 and round(max(ratios),2)==9.72
    assert max(float(r['relative_error']) for r in design.read('validation.csv'))<1e-9

if __name__=='__main__': main()
