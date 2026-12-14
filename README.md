# RAVR experiments

This repository compares Restarted Averaged Variance Reduction (RAVR) with averaged stochastic approximation (average SA) on a two-dimensional affine problem with decision-dependent sampling. The main experiment uses multiplicative noise of strength ζ = 8. A second run of average SA with ζ = 0 isolates the effect of that noise.

## Reproduce the figures and table

From the repository root, use Python 3.12 and the pinned packages. The following commands work in a POSIX shell.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --from-data
```

This command reads the saved numerical results, checks the sample counts and risks, recomputes the coverage estimates, and renders all three figures in PDF and PNG. It also writes the LaTeX rows for the table. No TeX installation or C++ compiler is needed for this step.

| Output | Files |
| --- | --- |
| Average SA at two noise levels | `figures/introduction.pdf` and `.png` |
| Population risk versus sample size | `figures/sample_efficiency.pdf` and `.png` |
| Scaled errors at matched sample sizes | `figures/distributions.pdf` and `.png` |
| Normalized population risks | `results/table.csv` and `results/risk_rows.tex` |

For a fresh simulation, install a C++17 compiler with thread support. Set `CXX` to its executable path if the command `c++` is unavailable. The scripts compile the C++ sources automatically. Leave Python assertions enabled.

```sh
python tuning/calibrate.py
python reproduce.py
```

The first command repeats the deterministic parameter search. You may skip it to use the stored selection. The second command recomputes population moments, runs the paired simulations, checks the results, and rebuilds all outputs. These commands overwrite generated data in the working directory. No external data are required.

On an Apple M1 with 8 GB of memory, the parameter search took about 109 seconds, the main moment calculations took 2.7 seconds, and the paired simulations took 51 seconds on four threads. The reference environment used macOS 15.3.1, Apple Clang 17, Python 3.12.3, NumPy 2.0.1 and Matplotlib 3.10.0.

## Design and sample accounting

The initial point is (1, 1), the equilibrium is (0, 0), and the coordinate slopes at a fixed deployment are 1024 and 1. The feedback coefficient is 0.30, named `b` in the code. The two noise levels share the benchmark constant V⋆ = 3121/676. We report Q = n × MSE / V⋆.

- `code/design.py` fixes the 1,153 sample caps, rounding rules, allocation and seeds. Under cap a, both methods use exactly n = K floor(a/K) fresh observations. RAVR uses three blocks of K rounds, with batch sizes m1, m2, m3 and T stochastic forward steps per round. Its budget is n = K (m1 + m2 + m3 + 3T).
- Average SA averages all post-update iterates. Each stochastic forward run averages its T pre-update iterates and charges all T draws. The K outputs of a block are averaged to start the next block, and RAVR returns the third block average. A shared draw in a difference costs two map evaluations. At the same n, RAVR uses n + 3KT evaluations and average SA uses n.
- `code/sa.cpp` and `code/risk.py` propagate second moments. The population risks in `results/risk.csv` are computed up to floating-point roundoff. The entry count in `results/entry.csv` is the first tested n for which Q is in the specified band at that and all larger tested counts. For the 10% band, the counts are 1,155,924 for RAVR and 10,194,226 for average SA. Their ratio of 8.82 applies to this criterion on this instance.
- `code/audit.py` and `code/check.py` cross-check the moment calculations at seven sample sizes and test three feedback coefficients with three stochastic forward stepsize multipliers. See `results/validation.csv` and `results/local_check.csv`.

## Random seeds and simulations

Each sample size uses 2,048 pairs of runs. The methods share signs within a pair, with each method computing its own decision-dependent shift. The two SA runs share their first coordinate. The simulator in `code/cloud.cpp` uses xoshiro256** initialized by SplitMix64. A 64-bit word supplies bits j, j+16 and j+32 to path j in a group of 16. Consecutive groups use streams separated by a jump of 2^128 steps.

| Actual observations n | Seed |
| ---: | ---: |
| 8,190 | 2026121313 |
| 131,070 | 2026121317 |
| 2,097,150 | 2026121321 |
| 33,554,430 | 2026121325 |

`results/budgets.csv` records the full allocations. Each `results/cloud_*.csv` contains unscaled estimates. The columns (rx, ry) give RAVR at ζ = 8, (sx, sy) give average SA at ζ = 8, and (sx, sy0) give average SA at ζ = 0. The file `results/coverage.csv` reports counts inside the 90% Gaussian ellipse, marginal 95% Wilson intervals, and Monte Carlo risk estimates with standard errors.

## Parameter selection

The example was chosen after exploratory calculations. Both methods were tuned on the same 18 combinations of feedback, multiplicative noise and starting point, with 96 candidates each. The displayed feedback value of 0.30 was excluded from both searches. The displayed noise level and starting point also occur in the tuning grid.

The selection rule in `tuning/design.json` first minimizes missed entries into the 10% band and then minimizes the mean log sample count, charging twice the largest cap for a miss. Remaining ties are resolved by mean positive excess above 1.10 and candidate ID. During selection, average SA uses the full cap and RAVR rounds down to a multiple of K. The main comparison matches actual sample counts and excludes the offline tuning cost for both methods. RAVR uses the budget in advance. Average SA follows a fixed stepsize sequence.

Candidate parameters, per-instance results, rankings and the selected rules are in `tuning/results/`. The main simulation checks these choices before execution. If you change the experiment, update the constants in the Python and C++ sources and the numerical checks in `reproduce.py` together.
