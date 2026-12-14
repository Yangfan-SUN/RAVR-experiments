"""Recompute the 96-by-18 calibration grid for each of the two methods."""
from pathlib import Path
import sys,time,json
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent/'code'))
import compute_sa,tune
start=time.perf_counter()
compute_sa.sweep('train')
tune.run()
sel=json.loads((tune.OUT/'selected.json').read_text())
assert sel['RAVR']['parameters']==[12,3,4,2.25] and sel['SA']['parameters']==[1.,.125,.875]
print('Selection took %.2f seconds'%(time.perf_counter()-start))
