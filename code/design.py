"""The one comparison in the paper. Fixed settings, no refitting for the plots."""
from pathlib import Path
import csv
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'
FIG=ROOT/'figures'
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)
L=1024
b=0.30
zeta=8
V=np.array([[2.25,2.4/(1+b)],[2.4/(1+b),4/(1+b)**2]])
Vstar=V.trace()
paths=2048
powers=(13,17,21,25)
density=64
caps=[round(2**(j/density)) for j in range(8*density,26*density+1)]

def allocation(cap):
    s=(cap/2**22)**.2
    K=max(2,round(12*s))
    n=K*(cap//K)
    T=min(max(2304,round(3*L*s*s)),n//(6*K))
    eta=min(1/L,2.25/T)
    g=4*K
    M=n//K-3*T
    d=1+g+g*g
    m1=max(1,M//d)
    m2=max(1,M*g//d)
    m3=M-m1-m2
    assert (T>0 and min(m1,m2,m3)>0 and K*(m1+m2+m3+3*T)==n and 0<eta*L<=1)
    return dict(cap=cap,n=n,B=3,K=K,T=T,eta=eta,m1=m1,m2=m2,m3=m3)

cloud_rows=[dict(allocation(2**p),seed=2026121300+p) for p in powers]
def save(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
def read(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))
