# EA — Martingale Schrödinger Bridges & Stochastic Volatility Calibration (`msb`)

Framework Python unifié permettant de comparer rigoureusement :
1. **La calibration non-paramétrique entropique par Pont de Schrödinger Martingale (MSB)** — solveurs **A** (Dual HJB EDP), **B** (Sinkhorn EDP) et **C** (Sinkhorn Monte-Carlo) — suivant *Pierre Henry-Labordère (2019)* et *Julien Guyon (calibration SPX)* ;
2. **La calibration paramétrique des grands modèles de volatilité stochastique utilisés en finance** — **SABR**, **Heston**, **Bergomi Markovien 1F** et **Rough Bergomi (`rBergomi`)** — à la fois comme modèles autonomes et comme dynamiques *a priori* $P^0$ du Pont de Schrödinger.

L'objectif central est de mesurer, sur des formes variées de marginales et de smiles synthétiques (dont un smile **SPX SVI** réaliste), le compromis exact entre **précision de la contrainte marginale / smile** et **respect de la contrainte de martingale**.

---

## 1. Méthodes de calibration comparées (même interface `BaseCalibrator`)

Toutes les méthodes sont enregistrées dans `SOLVER_REGISTRY` et prennent exactement les mêmes entrées (`MarketData`) pour produire les mêmes sorties (`CalibrationResult`, `CalibrationDiagnostics`) :

### A. Solveurs Pont de Schrödinger Martingale (`category="msb"`)
Minimisent $\mathrm{KL}(P \,\|\, P^0)$ sous contraintes $S$ martingale et $\mathrm{Law}_P(S_{t_i}) = \mu_i$ :

| Code | Classe Python | Module | Approche numérique | Contrainte martingale | Priors $P^0$ supportés | Maturités |
| :---: | :--- | :--- | :--- | :--- | :--- | :---: |
| **`A`** | `DualHJBSolver` | `msb/solvers/dual_hjb.py` | EDP HJB 2D + Newton-LM | Exacte en temps continu | `SABRParams` | $N = 1$ |
| **`B`** | `PicardSinkhornPDESolver` | `msb/solvers/sinkhorn_pde.py` | EDP 2D + Sinkhorn continu | Exacte en temps continu (HJB) / Picard | `SABRParams` | $N = 1$ |
| **`C`** | `MartingaleSinkhornMCSolver` | `msb/solvers/sinkhorn_mc.py` | Monte-Carlo + Sinkhorn (densité lissée CSR) | Aux dates discrètes $t_0, \dots, t_N$ | **Tous** (`SABR`, `Heston`, `Bergomi`, `rBergomi`) | $N \ge 1$ |
| **`D`** | `DualMCSolver` | `msb/solvers/dual_mc.py` | **Monte-Carlo Dual L-BFGS-B sur calls (Guyon)** | Aux dates discrètes $t_0, \dots, t_N$ | **Tous** (`SABR`, `Heston`, `Bergomi`, `rBergomi`) | $N \ge 1$ |

### B. Modèles paramétriques de finance de marché (`category="parametric"`)
Ajustent leur vecteur fini de paramètres $\theta$ par moindres carrés non-linéaires (pondérés Vega / vol implicite) :

| Code | Classe Python | Paramètres calibrés $\theta$ | Moteur de pricing & densité | Maturités |
| :---: | :--- | :--- | :--- | :---: |
| **`SABR`** | `SABRCalibrator` | $(a_0, \nu, \rho)$ | Pré-calibrage Hagan + **EDP 2D exacte** (`SABRGrid`) | $N = 1$ |
| **`HESTON`** | `HestonCalibrator` | $(v_0, \kappa, \theta, \xi, \rho)$ | Fonction caract. Albrecher + **Fourier-cosinus COS exact** | $N \ge 1$ |
| **`BERGOMI`** | `BergomiCalibrator` | $(\xi_0, \eta, k, \rho)$ | Transition OU exacte + MC antithétique CRN | $N \ge 1$ |
| **`RBERGOMI`** | `RoughBergomiCalibrator` | $(\xi_0, \eta, H, \rho)$ | **Cholesky Volterra exact** ($H \in (0, \tfrac12)$) + MC antithétique CRN | $N \ge 1$ |

---

## 2. Les 5 régimes synthétiques de marché (`build_benchmark_targets`)

Toutes les densités cibles sont sans arbitrage et exactement centrées sur $\mathbb{E}[S_T] = S_0$ :

1. **`1. Vol Shift (24% vs 18%)`** : translation pure de volatilité log-normale (smile plat — cas témoin).
2. **`2. Skew Négatif (Krach)`** : mélange régime calme (19 %) + saut/krach baissier (38 %), générant une asymétrie gauche abrupte.
3. **`3. Fat Tails (Smile Convexe)`** : loi de Student-$t$ ($\nu=4$) recentrée par Esscher, testant la courbure symétrique extrême des ailes.
4. **`4. Bimodale (Événement Binaire)`** : mélange de deux modes ($\pm 12\%$, annonce macro / résultats) — structurellement hors d'atteinte des diffusions unimodales paramétriques classiques, mais capturée par les MSB.
5. **`5. SPX Réaliste (SVI Fort Skew)`** : paramétrisation SVI de Gatheral & Jacquier vérifiant analytiquement l'absence d'arbitrage papillon ($g(k) > 0$), reproduisant le fort skew négatif et la courbure typiques des options S&P 500 étudiées par J. Guyon.

---

## 3. Architecture du repository

```text
EA-Schrodinger-bridge/
├── pyproject.toml                       # Dépendances et installation (`pip install -e .`)
├── README.md                            # Vue d'ensemble, contrat d'API et commandes
├── docs/
│   └── ALGORITHMS.md                    # Dérivations mathématiques (MSB A/B/C & modèles paramétriques)
├── msb/
│   ├── types.py                         # CalibrationDiagnostics (L1, Martingale, MaxIV, RMSE IV, KL, ESS), CalibrationResult
│   ├── utils/
│   │   └── black_scholes.py             # Formules Black-Scholes et inversion de volatilité implicite
│   ├── models/
│   │   ├── base.py                      # Protocole PriorModelParams (interface commune de tout prior P^0)
│   │   ├── sabr.py                      # SABRParams, formule de Hagan et simulation log-Euler
│   │   ├── heston.py                    # HestonParams, Little Heston Trap, pricer/densité COS et simulation MC
│   │   ├── bergomi.py                   # BergomiParams (1F OU) et RoughBergomiParams (Cholesky Volterra exact)
│   │   └── targets.py                   # MarketData, densité SVI sans arbitrage et les 5 régimes synthétiques
│   ├── pde/
│   │   ├── grid.py                      # SABRGrid : Crank-Nicolson + Rannacher + adjoint discret exact
│   │   └── hjb.py                       # martingale_projection : équation HJB à hamiltonien de Huber
│   ├── solvers/
│   │   ├── base.py                      # BaseCalibrator / BaseMSBSolver : contrat E/S unique
│   │   ├── dual_hjb.py                  # MSB A : DualHJBSolver
│   │   ├── sinkhorn_pde.py              # MSB B : PicardSinkhornPDESolver
│   │   ├── sinkhorn_mc.py               # MSB C : MartingaleSinkhornMCSolver (compatible tout prior P^0)
│   │   ├── sabr_calibrator.py           # Paramétrique : SABRCalibrator
│   │   ├── heston_calibrator.py         # Paramétrique : HestonCalibrator
│   │   └── bergomi_calibrator.py        # Paramétrique : BergomiCalibrator & RoughBergomiCalibrator
│   └── benchmarks/
│       ├── runner.py                    # Suites comparatives et étude de sensibilité au prior P^0
│       └── plotting.py                  # Grilles de smiles, compromis Marginale/Martingale et impact du prior
├── scripts/
│   ├── run_models_vs_msb.py             # Script central : MSB (A,B,C) vs SABR / Heston / Bergomi / rBergomi
│   ├── run_comparison.py                # Comparaison ciblée des solveurs MSB (A, B, C)
│   ├── run_single_solver.py             # Évolution itération par itération d'une méthode
│   └── run_multimaturity_mc.py          # Calibration multi-maturités (N = 2) avec MSB-C
└── tests/
    └── test_interoperability.py         # Tests unitaires d'interopérabilité sur les 7 méthodes et 4 priors
```

---

## 4. Commandes pour lancer les analyses comparatives

```bash
# 1. Comparaison complète : MSB (A, B, C) vs Modèles (SABR, Heston, Bergomi 1F, Rough Bergomi) sur les 5 régimes
#    -> Génère outputs/models_vs_msb_smiles.png et outputs/models_vs_msb_tradeoff.png
python scripts/run_models_vs_msb.py --no-show

# 2. Ajouter l'étude de l'impact du choix du prior P^0 (SABR vs Heston vs Bergomi vs rBergomi) sur le smile SPX (config 5)
#    -> Génère aussi outputs/msb_prior_sensitivity.png
python scripts/run_models_vs_msb.py --study-priors --prior-config 5 --no-show

# 3. Comparaison rapide sur un sous-ensemble (ex. Skew Krach, Bimodale et SPX SVI)
python scripts/run_models_vs_msb.py --methods A C SABR HESTON RBERGOMI --configs 2 4 5 --no-show

# 4. Exécuter les tests unitaires d'interopérabilité
python -m unittest discover -s tests -v
```

---

## 5. Exemple d'utilisation Python (100 % interopérable)

```python
import numpy as np
from msb import (
    HestonParams,
    MarketData,
    RoughBergomiParams,
    SABRParams,
    build_benchmark_targets,
    create_solver,
)

s_grid = np.linspace(35.0, 220.0, 200)
a_grid = np.linspace(0.04, 0.60, 40)
targets = build_benchmark_targets(s_grid, S0=100.0, T=0.50)

market = MarketData(
    params=SABRParams(S0=100.0, a0=0.18, nu=0.35, rho=-0.30, T=0.50),
    s_grid=s_grid,
    a_grid=a_grid,
    target_marginals=targets["5. SPX Réaliste (SVI Fort Skew)"],
).ensure_mc_paths(n_paths=50_000)

# 1. Comparer sur les mêmes données un solveur MSB et trois modèles de finance
for code in ("A", "C", "SABR", "HESTON", "BERGOMI", "RBERGOMI"):
    res = create_solver(code, market).fit()
    d = res.final_diagnostics
    print(
        f"{code:<10} | L1={d.max_marginal_l1_err:.4f} | Mart={d.max_martingale_err:.2e} | "
        f"RMSE IV={d.rmse_iv_err * 1e4:5.1f} bp | Max IV={d.max_iv_err * 1e4:5.1f} bp"
    )

# 2. Changer le prior P^0 de MSB-C (ex. Rough Bergomi ou Heston au lieu de SABR)
for prior in (HestonParams(rho=-0.70), RoughBergomiParams(H=0.10, rho=-0.75)):
    mkt_prior = market.with_prior(prior, n_paths=50_000)
    res_mc = create_solver("C", mkt_prior).fit()
    print(
        f"MSB-C sur prior {prior.model_name:<10} -> KL={res_mc.final_diagnostics.dual_value:.3f}, "
        f"ESS={res_mc.final_diagnostics.ess_ratio:.1%}"
    )
```
