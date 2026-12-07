# Martingale Schrödinger Bridges

Entropic calibration of stochastic-volatility models to option smiles, following
P. Henry-Labordère (2019, [arXiv:1904.04554](https://arxiv.org/abs/1904.04554)) and
J. Guyon (2025, *Dispersion-Constrained Martingale Schrödinger Bridges*, SIAM J. Financial Math. 16(3), [SSRN 4165057](https://ssrn.com/abstract=4165057)).

## Layout

```text
msb/            the library
  msb_common.py           SABR prior, PDE engine in (ln S, ln a), HJB projection, Black-Scholes tools
  optimizer.py            C  — MartingaleSinkhorn (Monte-Carlo weights)
  optimizer_A.py          A  — DualHJBCalibrator (dual + Newton + HJB, one maturity)
  optimizer_B.py          B  — PicardSinkhornPDE (Picard iteration on the PDE grid)
  optimizer_2marginals.py A2 — TwoMarginalCalibrator (A for several maturities)
  msb_pricing.py          MSBModel: laws, calls and forward-start options under a calibrated MSB
models/         benchmarks.py — Black-Scholes, Heston, one-factor Bergomi (same interface)
marketdata/     market_data.py — synthetic datasets and the SPX loader (Yahoo Finance, put-call parity, SVI)
data/spx/       cached SPX option snapshots (CSV)
experiments/    run_experiments.py (E1, E2, E3), Experiments.ipynb, results/ (tables, figures, .pkl), logs/
tests/          tests_universal.py (A, B, C, one maturity), tests_2marginals.py (A2, C), tests_1martingale.py, figures/
docs/           ALGORITHMS.md (theory), EXPERIMENT_PLAN.md (plan + TODO), METRICS_GLOSSARY.md (notation, in French)
legacy/         optimizer_prev.py (earlier version of C, kept for reference)
```

## Running

All commands work from any directory; scripts add the project root to `sys.path`.

```powershell
python tests/tests_universal.py --no-show
python tests/tests_2marginals.py --no-show
python experiments/run_experiments.py --datasets synth-term spx
python experiments/run_experiments.py --report
python -m marketdata.market_data
```

Open `experiments/Experiments.ipynb` to read every experiment with its tables, figures and interpretation.
With `RUN = False` it reloads `experiments/results/*.pkl`; with `RUN = True` it recomputes everything (about 8 minutes per dataset).
