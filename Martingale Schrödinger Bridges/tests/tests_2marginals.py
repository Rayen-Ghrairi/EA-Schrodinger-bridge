"""
Banc d'essai à DEUX maturités : calibration MSB sur T_1 = 0.25 et T_2 = 0.50 an.

  A2 — TwoMarginalCalibrator (optimizer_2marginals.py) : dualité + HJB, calls aux deux maturités
  C  — MartingaleSinkhorn    (optimizer.py)            : Sinkhorn Monte-Carlo, N = 2 marginales

Les cibles sont générées par des modèles MARTINGALES, donc automatiquement sans arbitrage calendaire :
  1. Structure par terme de vol : lognormales 22% (T_1) et 25% (T_2)
  2. Sauts de Merton (krach)    : diffusion 15% + sauts de taille moyenne -15% -> skew qui s'aplatit
  3. Mélange de régimes         : vol 14% ou 32% tirée à t = 0 -> smile symétrique

Exemples :
    python tests_2marginals.py
    python tests_2marginals.py --configs 1 --no-show
    python tests_2marginals.py --algos A2           # sans le Monte-Carlo
"""
import argparse
import os
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # racine du projet, pour importer msb/, models/, marketdata/
from typing import Dict, List

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from marketdata.market_data import lognormal_density, merton_density, regime_mixture_density
from msb.msb_common import SABRParams, implied_vol_call
from msb.optimizer import MartingaleSinkhorn
from msb.optimizer_2marginals import TwoMarginalCalibrator

MATURITIES = [0.25, 0.50]


# ==============================================================================
# 1. Densités cibles (définies dans marketdata/market_data.py ; modèles martingales -> ordre convexe)
# ==============================================================================
def build_configs(s_grid: np.ndarray, S0: float) -> Dict[str, np.ndarray]:
    """Chaque configuration : tableau (2, Ns) des densités de S_{T_1} et S_{T_2}."""
    T1, T2 = MATURITIES
    return {
        "1. Structure par terme (22% -> 25%)": np.array([
            lognormal_density(s_grid, S0, 0.22, T1), lognormal_density(s_grid, S0, 0.25, T2)]),
        "2. Sauts de Merton (krach)": np.array([
            merton_density(s_grid, S0, T1), merton_density(s_grid, S0, T2)]),
        "3. Mélange de régimes (14% / 32%)": np.array([
            regime_mixture_density(s_grid, S0, T1), regime_mixture_density(s_grid, S0, T2)]),
    }


# ==============================================================================
# 2. Prior Monte-Carlo aux deux dates (pour l'algorithme C)
# ==============================================================================
def simulate_sabr_two_dates(params: SABRParams, M: int, steps_per_year: int = 200, seed: int = 2026):
    """Chemins SABR enregistrés à t = 0, T_1, T_2 : tableaux (3, M) pour S et a."""
    rng = np.random.default_rng(seed)
    S = np.full(M, params.S0)
    a = np.full(M, params.a0)
    S_rows, a_rows = [S.copy()], [a.copy()]
    one_m_rho2 = np.sqrt(1.0 - params.rho ** 2)
    t_prev = 0.0
    for T in MATURITIES:
        n_steps = max(1, int(round((T - t_prev) * steps_per_year)))
        dt = (T - t_prev) / n_steps
        for _ in range(n_steps):
            z1, z2 = rng.standard_normal(M), rng.standard_normal(M)
            dw_s = np.sqrt(dt) * z1
            dw_a = np.sqrt(dt) * (params.rho * z1 + one_m_rho2 * z2)
            S = S * np.exp(-0.5 * a ** 2 * dt + a * dw_s)
            a = a * np.exp(-0.5 * params.nu ** 2 * dt + params.nu * dw_a)
        S_rows.append(S.copy())
        a_rows.append(a.copy())
        t_prev = T
    return np.vstack(S_rows), np.vstack(a_rows)


# ==============================================================================
# 3. Exécution des deux algorithmes (même sortie : smiles + densités par maturité)
# ==============================================================================
def eval_strikes(s_grid: np.ndarray, density: np.ndarray, n: int = 15) -> np.ndarray:
    """Strikes d'évaluation entre les quantiles 5% et 95% de la densité cible."""
    ds = s_grid[1] - s_grid[0]
    cdf = np.cumsum(density / np.sum(density * ds)) * ds
    return np.linspace(*np.interp([0.05, 0.95], cdf, s_grid), n)


def ivs_from_prices(prices, strikes, S0, T):
    return np.array([implied_vol_call(c, S0, K, T) * 100.0 for c, K in zip(prices, strikes)])


def run_A2(params, s_grid, a_grid, densities, strikes_eval, max_iter):
    t0 = time.perf_counter()
    cal = TwoMarginalCalibrator.from_densities(params, MATURITIES, densities, s_grid, a_grid)
    cal.calibrate(max_iter=max_iter, verbose=False)
    out = {"time": time.perf_counter() - t0, "iters": cal.n_iter, "ivs": [], "densities": [], "mart": []}
    for i, T in enumerate(MATURITIES):
        prices = [cal.price_european(lambda s, k=K: np.maximum(s - k, 0.0), i) for K in strikes_eval[i]]
        out["ivs"].append(ivs_from_prices(prices, strikes_eval[i], params.S0, T))
        out["densities"].append(cal.get_induced_density(i))
        out["mart"].append(cal.compute_diagnostics()[f"martingale_err_{i}"])
    out["kl"] = cal.state["psi"]
    return out


def run_C(S_paths, a_paths, s_grid, a_grid, densities, strikes_eval, params, n_iter):
    t0 = time.perf_counter()
    ds = s_grid[1] - s_grid[0]
    solver = MartingaleSinkhorn(S_paths, a_paths, s_grid, a_grid, densities, eps_s=1.8 * ds)
    # Pas de recalcul global des poids (recompute_global_weights / finalize) : il reconstruit les
    # poids depuis h borné à |h| <= 0.5, alors que les mises à jour incrémentales utilisent dh non
    # borné. Dès que h sature (≈ itération 6 en N = 2), les deux divergent et l'ESS s'effondre.
    for _ in range(n_iter):
        solver.iterate(recompute_every=10**9)
    diag = solver.compute_diagnostics()
    out = {"time": time.perf_counter() - t0, "iters": n_iter, "ivs": [], "densities": [], "kl": np.nan}
    for i, T in enumerate(MATURITIES):
        prices = [solver.price_payoff(lambda S, k=K, j=i + 1: np.maximum(S[j] - k, 0.0)) for K in strikes_eval[i]]
        out["ivs"].append(ivs_from_prices(prices, strikes_eval[i], params.S0, T))
        out["densities"].append(solver.get_induced_density(i))
    out["mart"] = [diag["max_martingale_err"]] * len(MATURITIES)
    out["ess"] = diag["ess_ratio"]
    return out


# ==============================================================================
# 4. Suite + figure (une ligne par configuration : smile T_1, smile T_2, densités)
# ==============================================================================
STYLE = {"A2": ("#27ae60", "A2 — Dual HJB 2 maturités"), "C": ("#2980b9", "C — Sinkhorn MC")}


def run_suite(algos=("A2", "C"), config_ids=(1, 2, 3), max_iter_A=30, n_iter_C=30, n_paths=60_000,
              show=True, out_file=os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "msb_2marginals.png")):
    params = SABRParams(S0=100.0, a0=0.18, nu=0.35, rho=-0.30, T=MATURITIES[-1])
    s_grid = np.linspace(35.0, 220.0, 200)
    a_grid = np.linspace(0.04, 0.60, 40)
    ds = s_grid[1] - s_grid[0]
    all_configs = build_configs(s_grid, params.S0)
    names = list(all_configs)
    configs = {names[i - 1]: all_configs[names[i - 1]] for i in config_ids}

    S_paths = a_paths = None
    if "C" in algos:
        S_paths, a_paths = simulate_sabr_two_dates(params, n_paths)

    if not show:
        matplotlib.use("Agg")
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(len(configs), 3, figsize=(17, 4.3 * len(configs)), squeeze=False)
    fig.suptitle("Calibration MSB à deux maturités (T1 = 0.25, T2 = 0.50)", fontsize=15, fontweight="bold", y=0.995)

    print(f"{'Configuration':<38}{'Algo':<5}{'Iter':>5}{'IV err T1':>11}{'IV err T2':>11}"
          f"{'Mart. err':>11}{'KL':>8}{'ESS':>7}{'Temps':>8}")
    print("-" * 104)

    for row, (title, dens) in enumerate(configs.items()):
        dens = dens / np.sum(dens * ds, axis=1, keepdims=True)
        strikes_eval = [eval_strikes(s_grid, dens[i]) for i in range(2)]
        target_ivs = [
            ivs_from_prices([np.sum(np.maximum(s_grid - K, 0) * dens[i] * ds) for K in strikes_eval[i]],
                            strikes_eval[i], params.S0, T)
            for i, T in enumerate(MATURITIES)
        ]

        results = {}
        if "A2" in algos:
            results["A2"] = run_A2(params, s_grid, a_grid, dens, strikes_eval, max_iter_A)
        if "C" in algos:
            results["C"] = run_C(S_paths, a_paths, s_grid, a_grid, dens, strikes_eval, params, n_iter_C)

        for key, res in results.items():
            errs = [np.nanmax(np.abs(res["ivs"][i] - target_ivs[i])) * 100 for i in range(2)]
            ess = f"{res['ess']:.0%}" if "ess" in res else "-"
            kl = f"{res['kl']:.2f}" if np.isfinite(res["kl"]) else "-"
            print(f"{title:<38}{key:<5}{res['iters']:>5}{errs[0]:>8.1f} bp{errs[1]:>8.1f} bp"
                  f"{max(res['mart']):>11.1e}{kl:>8}{ess:>7}{res['time']:>7.1f}s")

        # Colonnes 1-2 : smiles ; colonne 3 : densités aux deux maturités
        for i, T in enumerate(MATURITIES):
            ax = axes[row, i]
            ax.plot(strikes_eval[i], target_ivs[i], "x--", color="#c0392b", ms=5, lw=1.6, label="Cible")
            for key, res in results.items():
                color, label = STYLE[key]
                ax.plot(strikes_eval[i], res["ivs"][i], "o-", color=color, ms=3.5, lw=1.8, label=label)
            ax.set_title(f"{title} — smile T = {T}", fontweight="bold", fontsize=10)
            if row == 0:
                ax.legend(fontsize=8)
        ax = axes[row, 2]
        for i, ls in zip(range(2), ["-", "--"]):
            ax.plot(s_grid, dens[i], ls, color="#c0392b", lw=2.0, label=f"Cible T{i + 1}")
            for key, res in results.items():
                ax.plot(s_grid, res["densities"][i], ls, color=STYLE[key][0], lw=1.5, label=f"{key} T{i + 1}")
        ax.set_xlim(55, 155)
        ax.set_title("Densités (trait plein : T1, tirets : T2)", fontweight="bold", fontsize=10)
        if row == 0:
            ax.legend(fontsize=7, ncol=2)
        print("-" * 104)

    print("Erreur martingale : A2 = max_i |E[S_Ti] - S0| (martingale continue par construction) ;\n"
          "                    C  = |E[S_Ti+1 - S_Ti]| pondéré (martingale aux dates seulement).")
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.savefig(out_file, dpi=130)
    print(f"Figure enregistrée : {out_file}")
    if show:
        plt.show()


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    parser = argparse.ArgumentParser(description="Calibration MSB à deux maturités (A2 et C).")
    parser.add_argument("--algos", nargs="+", default=["A2", "C"], choices=["A2", "C"])
    parser.add_argument("--configs", nargs="+", type=int, default=[1, 2, 3], choices=[1, 2, 3])
    parser.add_argument("--max-iter", type=int, default=30, help="Itérations max de Newton (A2)")
    parser.add_argument("--iters-C", type=int, default=30, help="Itérations de Sinkhorn (C)")
    parser.add_argument("--paths", type=int, default=60_000)
    parser.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "msb_2marginals.png"))
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    run_suite(tuple(args.algos), tuple(args.configs), args.max_iter, args.iters_C, args.paths,
              show=not args.no_show, out_file=args.out)
