from protocol import *
import tempfile,os,subprocess,time,argparse
from concurrent.futures import ThreadPoolExecutor
def build(folder):
    exe=folder/'stream'
    subprocess.run([os.getenv('CXX','c++'),'-std=c++17','-O3','-ffp-contract=off',ROOT/'code/stream.cpp','-o',exe],check=True)
    return exe
def one(exe,L,b,ids,job,ns=NS):
    query,ret=exe.parent/f'q{job}',exe.parent/f'r{job}'
    rq=[(n,drop(d,n,L)) for n in ns for d in BURNS]
    with open(query,'w') as f:
        print(len(rq),file=f)
        for n,k in rq:print(n,k,file=f)
        for idx in ids:
            cap,c0,nu=SA[idx]
            print(idx,cap,coeff(c0,nu),nu,file=f)
    subprocess.run([exe,str(L),str(b),query,ret],check=True)
    raw=np.loadtxt(ret,delimiter=',',skiprows=1).reshape(len(ids),len(ns),len(BURNS),9)
    assert np.array_equal(raw[:,0,0,0],ids)
    assert np.all(raw[:,:,:,1:3]==np.array(rq).reshape(1,len(ns),len(BURNS),2))
    arr=raw[:,:,:,3:]
    assert np.isfinite(arr).all() and np.min(arr)>-1.e-13
    return arr
def location(L,b):return OUT/f'sa_L{L}_b{b:.8f}.npz'
def compute(groups,workers=5,chunk=4,ns=NS):
    with tempfile.TemporaryDirectory() as temp:
        exe=build(Path(temp))
        with ThreadPoolExecutor(workers) as pool:
            for L,b,ix in groups:
                tm=time.monotonic()
                parts=[ix[i:i+chunk] for i in range(0,len(ix),chunk)]
                ts=[pool.submit(one,exe,L,b,p,j,ns) for j,p in enumerate(parts)]
                arr=np.concatenate([t.result() for t in ts])
                np.savez_compressed(location(L,b),values=arr,idx=ix,ns=ns)
                print(L,b,len(ix),'finished in',round(time.monotonic()-tm,2),'s',flush=True)
def sweep(split):
    s=D[split]
    compute([(s['L'],b,list(range(len(SA)))) for b in s['b']])
if __name__=='__main__':
    import sys
    sweep(sys.argv[1])
