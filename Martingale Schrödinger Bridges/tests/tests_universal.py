"""
Banc d'essai universel : compare les algorithmes de calibration MSB sur les mêmes cibles de marché.

  C — Sinkhorn martingale Monte-Carlo (optimizer.py, MartingaleSinkhorn)
  A — Dualité + HJB, calibration sur un nombre fini de calls (optimizer_A.py, DualHJBCalibrator)
  B — Sinkhorn martingale continu par EDP, Picard + calibration exacte (optimizer_B.py, PicardSinkhornPDE)

Chaque solveur expose la même interface :
    iterate()                 une itération externe
    finalize()                post-traitement éventuel
    get_induced_density(0)    densité de S_T sur s_grid
    compute_diagnostics()     dict avec au moins max_martingale_err, max_marginal_l1_err, ess_ratio
    price_payoff(fn)          prix de fn(S), S de forme (N+1, ·) — utiliser S[-1] pour S_T
    target_marginals          densités cibles normalisées

Exemples :
    python tests_universal.py                          # les 3 algorithmes, 4 configurations
    python tests_universal.py --algos A C --configs 1 2
    python tests_universal.py --iters B=60 --no-show
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # racine du projet, pour importer msb/, models/, marketdata/

import argparse
import sys
import time
from dataclasses import dataclass
from typing import Callable, Dict

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.stats import norm, t as student_t

from msb.msb_common import SABRParams, implied_vol_call
from msb.optimizer import MartingaleSinkhorn
from msb.optimizer_A import DualHJBCalibrator
from msb.optimizer_B import PicardSinkhornPDE


# ==============================================================================
# 1. Contexte de marché commun (prior SABR, grilles, chemins Monte-Carlo)
# ==============================================================================
@dataclass
class MarketContext:
    params: SABRParams
    s_grid: np.ndarray
    a_grid: np.ndarray
    S_paths: np.ndarray
    a_paths: np.ndarray

    @property
    def ds(self) -> float:
        return float(self.s_grid[1] - self.s_grid[0])


def simulate_sabr_prior(params: SABRParams, M: int, n_steps: int, seed: int = 2026):
    """Simule P^0 (SABR lognormal, schéma log-Euler exact en vol) et ne garde que t_0 et T."""
    rng = np.random.default_rng(seed)
    dt = params.T / n_steps
    S = np.full(M, params.S0)
    a = np.full(M, params.a0)
    one_m_rho2 = np.sqrt(1.0 - params.rho ** 2)
    for _ in range(n_steps):
        z1 = rng.standard_normal(M)
        z2 = rng.standard_normal(M)
        dw_s = np.sqrt(dt) * z1
        dw_a = np.sqrt(dt) * (params.rho * z1 + one_m_rho2 * z2)
        S *= np.exp(-0.5 * a ** 2 * dt + a * dw_s)
        a *= np.exp(-0.5 * params.nu ** 2 * dt + params.nu * dw_a)
    S_paths = np.vstack([np.full(M, params.S0), S])
    a_paths = np.vstack([np.full(M, params.a0), a])
    return S_paths, a_paths


# ==============================================================================
# 2. Cibles de marché (identiques à tests_1martingale.py, toutes de moyenne S0)
# ==============================================================================
def build_target_configs(s_grid: np.ndarray, S0: float, T: float) -> Dict[str, np.ndarray]:
    ds = s_grid[1] - s_grid[0]
    configs = {}

    sig1 = 0.24
    configs["1. Vol Shift (24% vs 18%)"] = (
        norm.pdf(np.log(s_grid / S0), loc=-0.5 * sig1 ** 2 * T, scale=sig1 * np.sqrt(T)) / s_grid
    )

    w_c, mu_c = 0.18, -0.08
    mu_n = np.log((1.0 - w_c * np.exp(mu_c)) / (1.0 - w_c))
    pdf_n = norm.pdf(np.log(s_grid / S0), loc=mu_n - 0.5 * 0.19 ** 2 * T, scale=0.19 * np.sqrt(T)) / s_grid
    pdf_c = norm.pdf(np.log(s_grid / S0), loc=mu_c - 0.5 * 0.38 ** 2 * T, scale=0.38 * np.sqrt(T)) / s_grid
    configs["2. Skew Négatif (Krach)"] = (1.0 - w_c) * pdf_n + w_c * pdf_c

    df_t, scale_t = 4.0, 0.14 * np.sqrt(T)
    raw_t = student_t.pdf(np.log(s_grid / S0) / scale_t, df=df_t) / (s_grid * scale_t)
    raw_t /= np.sum(raw_t * ds)
    mean_raw = np.sum(s_grid * raw_t * ds)
    raw_t *= (S0 / mean_raw) ** ((s_grid - S0) / 10.0)
    configs["3. Fat Tails (Smile Convexe)"] = raw_t

    m_up, m_dn, sig_b = 112.0, 88.0, 0.09
    p_up = (S0 - m_dn) / (m_up - m_dn)
    pdf_up = norm.pdf(np.log(s_grid / m_up), loc=-0.5 * sig_b ** 2 * T, scale=sig_b * np.sqrt(T)) / s_grid
    pdf_dn = norm.pdf(np.log(s_grid / m_dn), loc=-0.5 * sig_b ** 2 * T, scale=sig_b * np.sqrt(T)) / s_grid
    configs["4. Bimodale (Événement Binaire)"] = p_up * pdf_up + (1.0 - p_up) * pdf_dn
    return configs


# ==============================================================================
# 3. Registre des algorithmes : (libellé, couleur, fabrique, itérations par défaut)
# ==============================================================================
@dataclass
class AlgoSpec:
    label: str
    color: str
    factory: Callable[[MarketContext, np.ndarray], object]
    default_iters: int


ALGORITHMS: Dict[str, AlgoSpec] = {
    "C": AlgoSpec(
        "C — Sinkhorn MC",
        "#2980b9",
        lambda ctx, mu: MartingaleSinkhorn(
            ctx.S_paths, ctx.a_paths, ctx.s_grid, ctx.a_grid, mu[None, :], eps_s=1.8 * ctx.ds
        ),
        25,
    ),
    "A": AlgoSpec(
        "A — Dual HJB (calls)",
        "#27ae60",
        lambda ctx, mu: DualHJBCalibrator(ctx.params, ctx.s_grid, ctx.a_grid, mu[None, :]),
        25,
    ),
    "B": AlgoSpec(
        "B — Picard EDP",
        "#8e44ad",
        lambda ctx, mu: PicardSinkhornPDE(ctx.params, ctx.s_grid, ctx.a_grid, mu[None, :]),
        150,  # convergence linéaire (pas unité) : ~0.2 s par itération
    ),
}


# ==============================================================================
# 4. Exécution d'un solveur (boucle commune)
# ==============================================================================
def run_solver(solver, n_iter: int, strikes: np.ndarray, S0: float, T: float) -> Dict:
    t0 = time.perf_counter()
    hist_l1, hist_mart = [], []
    for _ in range(n_iter):
        solver.iterate()
        diag = solver.compute_diagnostics()
        hist_l1.append(diag["max_marginal_l1_err"])
        hist_mart.append(max(diag["max_martingale_err"], 1e-16))
        if hasattr(solver, "is_converged") and solver.is_converged():
            break
    solver.finalize()
    elapsed = time.perf_counter() - t0

    final = solver.compute_diagnostics()
    ivs = []
    for K in strikes:
        price = solver.price_payoff(lambda S, k=K: np.maximum(S[-1] - k, 0.0))
        ivs.append(implied_vol_call(price, S0, K, T) * 100.0)
    return {
        "density": solver.get_induced_density(0),
        "hist_l1": hist_l1,
        "hist_mart": hist_mart,
        "final": final,
        "ivs": np.array(ivs),
        "time": elapsed,
    }


# ==============================================================================
# 5. Suite complète + figure comparative (configs x [densité, convergence, smile])
# ==============================================================================
def run_universal_suite(
    algos=("C", "A", "B"),
    config_ids=(1, 2, 3, 4),
    iters: Dict[str, int] = None,
    n_paths: int = 60_000,
    show: bool = True,
    out_file: str = str(Path(__file__).resolve().parent / "figures" / "msb_universal_comparison.png"),
):
    params = SABRParams(S0=100.0, a0=0.18, nu=0.35, rho=-0.30, T=0.50)
    s_grid = np.linspace(35.0, 220.0, 200)
    a_grid = np.linspace(0.04, 0.60, 40)
    S_paths, a_paths = (None, None)
    if "C" in algos:
        S_paths, a_paths = simulate_sabr_prior(params, n_paths, n_steps=50)
    ctx = MarketContext(params, s_grid, a_grid, S_paths, a_paths)
    iters = {k: (iters or {}).get(k, ALGORITHMS[k].default_iters) for k in algos}

    all_configs = build_target_configs(s_grid, params.S0, params.T)
    names = list(all_configs)
    configs = {names[i - 1]: all_configs[names[i - 1]] for i in config_ids}

    strikes = np.linspace(80.0, 122.0, 16)
    S0, T, ds = params.S0, params.T, ctx.ds

    # Smile a priori : Monte-Carlo si disponible, sinon EDP (solveur A avec omega = 0)
    if S_paths is not None:
        prior_ivs = [implied_vol_call(np.mean(np.maximum(S_paths[-1] - K, 0.0)), S0, K, T) * 100 for K in strikes]
        prior_density = None
    else:
        ref = DualHJBCalibrator(params, s_grid, a_grid, strikes=strikes, target_calls=np.ones_like(strikes))
        prior_ivs = [
            implied_vol_call(ref.price_payoff(lambda S, k=K: np.maximum(S[-1] - k, 0.0), prior=True), S0, K, T) * 100
            for K in strikes
        ]
        prior_density = ref.get_induced_density(0)

    if not show:
        matplotlib.use("Agg")
    plt.style.use("seaborn-v0_8-whitegrid")
    n_rows = len(configs)
    fig, axes = plt.subplots(n_rows, 3, figsize=(17, 4.2 * n_rows), squeeze=False)
    fig.suptitle(
        f"Calibration MSB — comparaison des algorithmes {', '.join(algos)} (1 marginale, T = {T} an)",
        fontsize=15, fontweight="bold", y=0.995,
    )

    print(f"{'Configuration':<34}{'Algo':<6}{'Iter':>5}{'Err L1':>10}{'Err Mart.':>11}{'Max |IV err|':>14}{'ESS':>8}{'Temps':>9}")
    print("-" * 95)

    for row, (title, mu_target) in enumerate(configs.items()):
        mu_norm = np.maximum(mu_target, 1e-12)
        mu_norm = mu_norm / np.sum(mu_norm * ds)
        target_ivs = np.array([
            implied_vol_call(np.sum(np.maximum(s_grid - K, 0.0) * mu_norm * ds), S0, K, T) * 100 for K in strikes
        ])

        ax_d, ax_c, ax_s = axes[row]
        if prior_density is not None:
            ax_d.plot(s_grid, prior_density, "--", color="#7f8c8d", lw=1.6, label="Prior")
        ax_s.plot(strikes, prior_ivs, "--", color="#7f8c8d", lw=1.6, label="Prior")

        for key in algos:
            spec = ALGORITHMS[key]
            solver = spec.factory(ctx, mu_target)
            res = run_solver(solver, iters[key], strikes, S0, T)
            f = res["final"]
            iv_err = np.nanmax(np.abs(res["ivs"] - target_ivs))
            ess = f"{f['ess_ratio']:.1%}" if np.isfinite(f["ess_ratio"]) else "-"
            print(
                f"{title:<34}{key:<6}{len(res['hist_l1']):>5}{f['max_marginal_l1_err']:>10.4f}"
                f"{f['max_martingale_err']:>11.2e}{iv_err * 100:>11.1f} bp{ess:>8}{res['time']:>8.1f}s"
            )

            ax_d.plot(s_grid, res["density"], "-", color=spec.color, lw=2.0, label=spec.label)
            its = np.arange(1, len(res["hist_l1"]) + 1)
            ax_c.semilogy(its, res["hist_l1"], "o-", color=spec.color, ms=3, lw=1.6, label=f"{key} : L1 marginale")
            ax_c.semilogy(its, res["hist_mart"], "s--", color=spec.color, ms=3, lw=1.2, label=f"{key} : martingale")
            ax_s.plot(strikes, res["ivs"], "o-", color=spec.color, ms=3.5, lw=1.8, label=spec.label)

        ax_d.plot(s_grid, mu_norm, "--", color="#c0392b", lw=2.0, label="Cible Marché")
        ax_d.set_title(f"{title} — Densité", fontweight="bold", fontsize=10)
        ax_d.set_xlim(65, 140)
        ax_c.set_title("Convergence (trait plein : L1, tirets : martingale)", fontweight="bold", fontsize=10)
        ax_c.set_ylim(1e-8, 1e2)
        ax_s.plot(strikes, target_ivs, "x--", color="#c0392b", ms=5, lw=1.6, label="Cible Marché")
        ax_s.set_title("Smile de volatilité implicite (%)", fontweight="bold", fontsize=10)
        if row == 0:
            ax_d.legend(fontsize=8, loc="upper right")
            ax_c.legend(fontsize=7, loc="upper right", ncol=2)
            ax_s.legend(fontsize=8, loc="upper right")
        print("-" * 95)

    print(
        "Erreur martingale : C = |E[S_T - S_0]| (pondérée MC) ; A = |E[S_T] - S_0| (exacte par construction) ;\n"
        "                    B = max_t E|E[S_T | F_t] - S_t| (conditionnelle, la plus exigeante)."
    )
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.savefig(out_file, dpi=130)
    print(f"Figure enregistrée : {out_file}")
    if show:
        plt.show()


def _parse_iters(items):
    out = {}
    for it in items or []:
        k, v = it.split("=")
        out[k.strip().upper()] = int(v)
    return out


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    parser = argparse.ArgumentParser(description="Banc d'essai universel des algorithmes MSB (A, B, C).")
    parser.add_argument("--algos", nargs="+", default=["C", "A", "B"], choices=list(ALGORITHMS))
    parser.add_argument("--configs", nargs="+", type=int, default=[1, 2, 3, 4], choices=[1, 2, 3, 4])
    parser.add_argument("--iters", nargs="*", help="Itérations max par algorithme, ex. --iters A=20 B=60")
    parser.add_argument("--paths", type=int, default=60_000, help="Nombre de chemins Monte-Carlo (algorithme C)")
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "figures" / "msb_universal_comparison.png"))
    parser.add_argument("--no-show", action="store_true", help="N'ouvre pas la fenêtre matplotlib")
    args = parser.parse_args()
    run_universal_suite(
        algos=tuple(args.algos),
        config_ids=tuple(args.configs),
        iters=_parse_iters(args.iters),
        n_paths=args.paths,
        show=not args.no_show,
        out_file=args.out,
    )
