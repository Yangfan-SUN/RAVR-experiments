"""Compile the paired simulator once and write one raw CSV per budget."""
import os
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'results'
KEYS = ('n', 'K', 'T', 'm1', 'm2', 'm3', 'eta', 'seed')

def run(rows, paths=2048):
    OUT.mkdir(exist_ok=True, parents=True)
    files = []
    with tempfile.TemporaryDirectory() as td:
        exe = Path(td) / 'cloud'
        cfg = Path(td) / 'input'
        subprocess.run([os.environ.get('CXX','c++'), '-O3', '-std=c++17', '-pthread',
                        '-ffp-contract=off', HERE / 'cloud.cpp', '-o', exe], check=True)
        for r in rows:
            n = int(r['n'])
            output = OUT / f'cloud_{n}.csv'
            cfg.write_text(' '.join(str(r[k]) for k in KEYS) + f' {paths}\n')
            start = perf_counter()
            subprocess.run([exe, cfg, output], check=True)
            print(f'cloud N={n}, paths={paths}, {perf_counter()-start:.2f} s', flush=True)
            files.append(output)
    return files
