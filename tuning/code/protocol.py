import itertools,json,math,csv
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
D=json.loads((ROOT/'design.json').read_text())
G=D['grid']
J=G['per_octave']
NS=np.array([round(2**(j/J)) for j in range(G['min_power']*J,G['max_power']*J+1)],dtype=np.int64)
N0=D['reference']
SA=list(itertools.product(*(D['SA'][x] for x in ['cap','c0','nu'])))
RAVR=list(itertools.product(*(D['RAVR'][x] for x in ['k0','t0','g0','tau'])))
BURNS=D['SA']['discard']
def coeff(c0,nu):return c0*N0**(nu-.75)
def drop(d,n,L):
    if d=='full':return 0
    if d=='log':return min(n//2,math.ceil(L*math.log(n)))
    return int(n*d)
def read(path):
    with path.open() as f:return list(csv.DictReader(f))
def save(path,rows):
    it=iter(rows)
    first=next(it)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(first))
        w.writeheader();w.writerow(first);w.writerows(it)
