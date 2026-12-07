# Martingale Schrödinger Bridges (`EA-Schrodinger-bridge`)

Calibration entropique de modèles à volatilité stochastique sur smiles d'options vanilles (données synthétiques et options réelles **S&P 500**), suivant :
* **P. Henry-Labordère (2019)**, *From (Martingale) Schrödinger Bridges to a new class of Stochastic Volatility Models* ([arXiv:1904.04554](https://arxiv.org/abs/1904.04554)).
* **J. Guyon (2025)**, *Dispersion-Constrained Martingale Schrödinger Bridges: Joint Entropic Calibration of Stochastic Volatility Models to S&P 500 and VIX Smiles*, SIAM J. Financial Math. 16(3) ([SSRN 4165057](https://ssrn.com/abstract=4165057)).

---

## 1. Architecture du repository

```text
EA-Schrodinger-bridge/
├── pyproject.toml                   # Dépendances et installation (`pip install -e .`)
├── README.md                        # Vue d'ensemble, interfaces unifiées et commandes
├── msb/                             # Bibliothèque MSB (5 calibrateurs interopérables + valorisation)
│   ├── base.py                      # BaseMSBCalibrator, CalibrationResult, simulate_sabr_paths
│   ├── msb_common.py                # SABRParams, SABRGrid (EDP 2D multi-maturités), martingale_projection (HJB)
│   ├── optimizer_A.py               # A  — DualHJBCalibrator (EDP + Newton, 1 maturité)
│   ├── optimizer_2marginals.py      # A2 — TwoMarginalCalibrator (EDP + Newton, N >= 1 maturités)
│   ├── optimizer_B.py               # B  — PicardSinkhornPDE (Sinkhorn / Picard EDP, 1 maturité)
│   ├── optimizer.py                 # C  — MartingaleSinkhorn (Sinkhorn MC sur densité lissée, N >= 1)
│   ├── optimizer_D.py               # D  — DualMCSolver (Dual L-BFGS-B MC sur calls, sans biais noyau, N >= 1)
│   └── msb_pricing.py               # MSBModel & glue_models : lois, calls et forward-start sur grille EDP
├── models/
│   └── benchmarks.py                # BaseBenchmarkModel + BS, SABR, Heston, Bergomi 1F, Rough Bergomi
├── marketdata/
│   └── market_data.py               # Dataset, cibles synthétiques et pipeline SPX (Yahoo Finance + SVI + parité)
├── data/spx/                        # Instantanés CSV d'options SPX (dont spx_options_20261207.csv)
├── experiments/
│   ├── run_experiments.py           # Expériences E1 (optimiseurs), E2 (modèles), E3 (joint vs recollé)
│   ├── Experiments.ipynb            # Notebook complet (tableaux, figures et interprétations)
│   ├── results/                     # Résultats pré-calculés (.pkl, .csv, .png, REPORT.md)
│   └── logs/                        # Journaux d'exécution
├── tests/
│   ├── test_interoperability.py     # Tests unitaires vérifiant l'interopérabilité A/A2/B/C/D & 5 modèles
│   ├── tests_universal.py           # Comparaison 1 maturité (A, B, C)
│   ├── tests_2marginals.py          # Comparaison 2 maturités (A2, C)
│   └── tests_1martingale.py         # Suivi détaillé de C sur 1 maturité
├── docs/                            # ALGORITHMS.md, EXPERIMENT_PLAN.md, METRICS_GLOSSARY.md, OBSTACLES_NUMERIQUES.md
└── legacy/                          # optimizer_prev.py (version historique conservée pour référence)
```

---

## 2. Interfaces unifiées et interopérables

Toutes les conventions sont homogènes : prix **forward-normalisés** à $S_0 = 100$ (taux et dividendes nuls après normalisation $k = 100 K/F_T$, $c = 100 C/(D_T F_T)$), volatilités implicites en **décimal** dans le code (`0.20` = 20 %, `1e-4` = 1 bp).

### A. Les 5 calibrateurs MSB (`msb.CALIBRATORS`)
Instanciables de manière identique via `create_calibrator(code, dataset)` ou `Solver.from_dataset(dataset)` :

| Code | Classe | Représentation | Maturités | Méthodes communes |
| :---: | :--- | :--- | :---: | :--- |
| **`A`** | `DualHJBCalibrator` | EDP HJB + Newton-LM | $N = 1$ | `iterate()`, `finalize()`, `calibrate()`, `fit() -> CalibrationResult`, `call_prices(T, K)`, `model_ivs_on(T, K)`, `get_induced_density(i)`, `compute_diagnostics()` |
| **`A2`** | `TwoMarginalCalibrator` | EDP HJB + Newton-LM | $N \ge 1$ | + `forward_start(T1, T2, ks)` |
| **`B`** | `PicardSinkhornPDE` | EDP Sinkhorn / Picard | $N = 1$ | idem `A` |
| **`C`** | `MartingaleSinkhorn` | MC Sinkhorn (densité lissée) | $N \ge 1$ | + `forward_start(T1, T2, ks)`, `price_payoff(fn)` |
| **`D`** | `DualMCSolver` | MC Dual L-BFGS-B sur calls (Guyon) | $N \ge 1$ | + `forward_start(T1, T2, ks)`, `price_payoff(fn)` |

### B. Les 5 modèles paramétriques (`models.ALL_BENCHMARKS`)
Tous héritent de `BaseBenchmarkModel` et exposent la même signature de valorisation que `MSBModel`, `A2`, `C` et `D` :

| Clé | Classe | Méthodes communes |
| :---: | :--- | :--- |
| **`BS`** | `BlackScholesModel` | `from_dataset(ds)`, `calibrate(slices)`, `call_prices(T, K)`, `model_ivs(T, K)`, `forward_start(T1, T2, ks)`, `density(T, s_grid)` |
| **`SABR`** | `SABRModel` | idem (`exact_pde=False` Hagan rapide ou `exact_pde=True` sur `SABRGrid`) |
| **`Heston`** | `HestonModel` | idem (formule de Lewis + khi-deux non centré exact pour `forward_start`) |
| **`Bergomi1F`** | `Bergomi1FModel` | idem (OU exact + CRN antithétique) |
| **`rBergomi`** | `RoughBergomiModel` | idem (Cholesky Volterra exact $H \in (0, \tfrac12)$ + CRN antithétique) |

---

## 3. Commandes rapides

```bash
# 1. Vérifier l'interopérabilité complète (5 calibrateurs MSB, 5 modèles paramétriques, 6 jeux de données)
python -m unittest tests/test_interoperability.py -v

# 2. Explorer toutes les expériences (E1, E2, E3) dans le notebook
#    -> Ouvrir experiments/Experiments.ipynb (RUN = False relit instantanément results/*.pkl)

# 3. Relancer les expériences E1/E2/E3 en ligne de commande et régénérer REPORT.md + figures
python experiments/run_experiments.py --datasets synth-term spx
python experiments/run_experiments.py --report

# 4. Vérifier les jeux de données (synthétiques + SPX)
python -m marketdata.market_data
```

### Exemple d'utilisation interopérable en Python
```python
import numpy as np
from marketdata.market_data import load_dataset
from models.benchmarks import ALL_BENCHMARKS
from msb import create_calibrator

ds = load_dataset("spx")
T1, T2 = ds.maturities
strikes = ds.slices[-1].strikes
ks_fwd = np.array([0.90, 1.00, 1.10])

# Même appel pour un solveur MSB (A2, C, D) ou un modèle paramétrique (Heston, Bergomi1F, rBergomi, SABR)
msb_d = create_calibrator("D", ds).calibrate()
heston = ALL_BENCHMARKS["Heston"].from_dataset(ds)
rbergomi = ALL_BENCHMARKS["rBergomi"].from_dataset(ds)

for obj in (msb_d, heston, rbergomi):
    calls_T2 = obj.call_prices(T2, strikes)
    fwd_start = obj.forward_start(T1, T2, ks_fwd)
    print(f"{obj.name:<20} | ATM call T2 = {np.interp(100, strikes, calls_T2):.2f} | fwd-start ATM = {fwd_start[1]:.4f}")
```
