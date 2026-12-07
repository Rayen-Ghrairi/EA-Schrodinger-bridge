"""Fonctions de visualisation comparative : densités, smiles, compromis marginale/martingale et impact du prior."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional

import matplotlib
import numpy as np

from msb.solvers import SOLVER_REGISTRY
from msb.types import CalibrationResult


def plot_comparison_suite(
    suite_results: Mapping[str, Mapping[str, CalibrationResult]],
    out_file: Optional[str | Path] = "outputs/msb_universal_comparison.png",
    show: bool = False,
):
    """
    Trace la grille comparative ``(n_configs x 3)`` : densité terminale, convergence (L1 & martingale)
    et smile de volatilité implicite (%) pour l'ensemble des solveurs et modèles de ``suite_results``.
    """
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.style.use("seaborn-v0_8-whitegrid")
    n_rows = len(suite_results)
    fig, axes = plt.subplots(n_rows, 3, figsize=(18, 4.1 * n_rows), squeeze=False)

    first_row = next(iter(suite_results.values()))
    algo_keys = list(first_row.keys())
    fig.suptitle(
        f"Calibration d'options vanilles — comparaison {', '.join(algo_keys)}",
        fontsize=15,
        fontweight="bold",
        y=0.996,
    )

    for row, (title, algo_map) in enumerate(suite_results.items()):
        ax_d, ax_c, ax_s = axes[row]
        ref_res = next(iter(algo_map.values()))
        s_grid = ref_res.s_grid
        strikes = ref_res.eval_strikes

        ax_d.plot(s_grid, ref_res.prior_densities[-1], "--", color="#95a5a6", lw=1.4, label="Prior $P^0$")
        ax_s.plot(strikes, ref_res.prior_ivs * 100.0, "--", color="#95a5a6", lw=1.4, label="Prior $P^0$")

        for key, res in algo_map.items():
            spec = SOLVER_REGISTRY.get(key)
            color = spec.color if spec else None
            ls = spec.linestyle if spec else "-"
            mk = spec.marker if spec else "o"

            ax_d.plot(s_grid, res.terminal_density, ls, color=color, lw=2.0, label=res.solver_name)

            its = np.arange(1, res.n_iter + 1)
            ax_c.semilogy(
                its, res.history_l1, marker=mk, ls="-", color=color, ms=3.2, lw=1.5, label=f"{key} : L1"
            )
            ax_c.semilogy(
                its,
                np.maximum(res.history_martingale, 1e-16),
                marker=mk,
                ls="--",
                color=color,
                ms=2.8,
                lw=1.1,
                alpha=0.75,
            )
            ax_s.plot(
                strikes,
                res.model_ivs * 100.0,
                marker=mk,
                ls=ls,
                color=color,
                ms=3.8,
                lw=1.8,
                label=res.solver_name,
            )

        if ref_res.target_marginals is not None:
            ax_d.plot(
                s_grid, ref_res.target_marginals[-1], "--", color="#c0392b", lw=2.2, label="Cible Marché"
            )
        ax_s.plot(strikes, ref_res.target_ivs * 100.0, "x--", color="#c0392b", ms=5.5, lw=1.8, label="Cible Marché")

        ax_d.set_title(f"{title} — Densité", fontweight="bold", fontsize=10)
        ax_d.set_xlim(65, 140)
        ax_c.set_title("Convergence (plein : $L^1$ marginale, tirets : martingale)", fontweight="bold", fontsize=10)
        ax_c.set_ylim(1e-16, 1e2)
        ax_s.set_title("Smile de volatilité implicite (%)", fontweight="bold", fontsize=10)

        if row == 0:
            ax_d.legend(fontsize=7.5, loc="upper right")
            ax_c.legend(fontsize=7.0, loc="upper right", ncol=2)
            ax_s.legend(fontsize=7.5, loc="upper right")

    plt.tight_layout(rect=[0, 0, 1, 0.985])
    if out_file is not None:
        out_path = Path(out_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=130)
        print(f"Figure enregistrée : {out_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_marginal_vs_martingale_tradeoff(
    suite_results: Mapping[str, Mapping[str, CalibrationResult]],
    out_file: Optional[str | Path] = "outputs/models_vs_msb_tradeoff.png",
    show: bool = False,
):
    """
    Synthèse scientifique en 3 panneaux comparant les solveurs MSB et les modèles paramétriques :
        1. Histogramme groupé (échelle log, en bp) de la RMSE de volatilité implicite par régime.
        2. Carte log-log : Erreur Marginale L1 vs Erreur Martingale.
        3. Carte log-log : Max |Erreur Vol Implicite| (bp) vs Erreur Martingale.
    """
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax_bar, ax_l1, ax_iv) = plt.subplots(1, 3, figsize=(19, 5.8))
    fig.suptitle(
        "Synthèse comparative : précision de la contrainte marginale / smile vs contrainte de martingale",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )

    config_titles = list(suite_results.keys())
    short_titles = [t.split("(")[0].strip() for t in config_titles]
    algo_keys = list(next(iter(suite_results.values())).keys())

    # Panneau 1 : Barplot groupé des erreurs RMSE IV (en bp, échelle log)
    x = np.arange(len(config_titles))
    width = 0.82 / max(len(algo_keys), 1)
    for idx, key in enumerate(algo_keys):
        spec = SOLVER_REGISTRY.get(key)
        color = spec.color if spec else None
        hatch = "//" if (spec and spec.category == "parametric") else None
        rmse_vals = [
            max(suite_results[cfg][key].final_diagnostics.rmse_iv_err * 1e4, 0.05) for cfg in config_titles
        ]
        offset = (idx - 0.5 * (len(algo_keys) - 1)) * width
        ax_bar.bar(
            x + offset,
            rmse_vals,
            width=width * 0.92,
            color=color,
            hatch=hatch,
            alpha=0.88,
            edgecolor="white",
            label=spec.label if spec else key,
        )

    ax_bar.set_yscale("log")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(short_titles, rotation=18, ha="right", fontsize=8.5)
    ax_bar.set_ylabel("RMSE Volatilité Implicite (bp, échelle log)")
    ax_bar.set_title("Précision du smile par régime de marché", fontweight="bold", fontsize=10.5)
    ax_bar.axhline(5.0, color="#27ae60", ls="--", lw=1.0, alpha=0.7, label="Seuil 5 bp")
    ax_bar.legend(fontsize=7.5, loc="upper left")

    # Panneaux 2 et 3 : Nuages (Erreur Martingale vs Erreur Marginale L1 / Max |IV err|)
    for key in algo_keys:
        spec = SOLVER_REGISTRY.get(key)
        color = spec.color if spec else None
        mk = spec.marker if spec else "o"
        mart_vals = [
            max(suite_results[cfg][key].final_diagnostics.max_martingale_err, 1e-16) for cfg in config_titles
        ]
        l1_vals = [
            max(suite_results[cfg][key].final_diagnostics.max_marginal_l1_err, 1e-5) for cfg in config_titles
        ]
        iv_vals = [
            max(suite_results[cfg][key].final_diagnostics.max_iv_err * 1e4, 0.05) for cfg in config_titles
        ]

        ax_l1.loglog(
            mart_vals,
            l1_vals,
            marker=mk,
            ls="none",
            color=color,
            ms=8.5,
            alpha=0.88,
            label=spec.label if spec else key,
        )
        ax_iv.loglog(
            mart_vals,
            iv_vals,
            marker=mk,
            ls="none",
            color=color,
            ms=8.5,
            alpha=0.88,
            label=spec.label if spec else key,
        )
        for cfg_idx, (mx, ly, iy) in enumerate(zip(mart_vals, l1_vals, iv_vals)):
            ax_l1.annotate(str(cfg_idx + 1), (mx, ly), textcoords="offset points", xytext=(4, 3), fontsize=7)
            ax_iv.annotate(str(cfg_idx + 1), (mx, iy), textcoords="offset points", xytext=(4, 3), fontsize=7)

    ax_l1.set_xlabel("Erreur de Martingale $|\\mathbb{E}[S_T] - S_0|$ (unités de prix)")
    ax_l1.set_ylabel("Erreur Marginale $L^1$ $\\int |p(s) - \\mu(s)|\\,ds$")
    ax_l1.set_title("Compromis Densité Marginale vs Martingale", fontweight="bold", fontsize=10.5)

    ax_iv.axhline(5.0, color="#27ae60", ls="--", lw=1.0, alpha=0.7)
    ax_iv.set_xlabel("Erreur de Martingale $|\\mathbb{E}[S_T] - S_0|$ (unités de prix)")
    ax_iv.set_ylabel("Erreur Max Smile $\\max_K |\\sigma_{\\mathrm{mod}} - \\sigma_{\\mathrm{mkt}}|$ (bp)")
    ax_iv.set_title("Compromis Précision Smile (bp) vs Martingale", fontweight="bold", fontsize=10.5)

    plt.tight_layout()
    if out_file is not None:
        out_path = Path(out_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=140, bbox_inches="tight")
        print(f"Figure enregistrée : {out_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_prior_sensitivity(
    prior_results: Mapping[str, CalibrationResult],
    title: str = "Impact du prior P^0 sur MSB-C",
    out_file: Optional[str | Path] = "outputs/msb_prior_sensitivity.png",
    show: bool = False,
):
    """
    Visualise l'influence du choix de P^0 (SABR, Heston, Bergomi 1F, rBergomi) sur MSB-C :
    smiles a priori vs calibrés, densités calibrées, et coût entropique KL / ESS.
    """
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    palette = ["#2980b9", "#16a085", "#e67e22", "#8e44ad", "#34495e"]
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax_prior_s, ax_cal_s, ax_kl) = plt.subplots(1, 3, figsize=(18, 5.2))
    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.01)

    ref = next(iter(prior_results.values()))
    strikes = ref.eval_strikes

    for idx, (label, res) in enumerate(prior_results.items()):
        c = palette[idx % len(palette)]
        ax_prior_s.plot(strikes, res.prior_ivs * 100.0, "--", color=c, lw=1.8, label=f"{label} (avant MSB)")
        ax_cal_s.plot(strikes, res.model_ivs * 100.0, "o-", color=c, ms=4, lw=1.9, label=res.solver_name)

    ax_prior_s.plot(strikes, ref.target_ivs * 100.0, "x-", color="#c0392b", ms=5.5, lw=2.0, label="Cible Marché")
    ax_prior_s.set_title("Smiles des priors $P^0$ avant calibration MSB", fontweight="bold", fontsize=10.5)
    ax_prior_s.set_ylabel("Volatilité implicite (%)")
    ax_prior_s.legend(fontsize=8)

    ax_cal_s.plot(strikes, ref.target_ivs * 100.0, "x--", color="#c0392b", ms=5.5, lw=2.0, label="Cible Marché")
    ax_cal_s.set_title("Smiles après repondération MSB-C", fontweight="bold", fontsize=10.5)
    ax_cal_s.set_ylabel("Volatilité implicite (%)")
    ax_cal_s.legend(fontsize=8)

    labels = list(prior_results.keys())
    kl_vals = [prior_results[k].final_diagnostics.dual_value for k in labels]
    ess_vals = [prior_results[k].final_diagnostics.ess_ratio * 100.0 for k in labels]
    x = np.arange(len(labels))

    bars = ax_kl.bar(x - 0.18, kl_vals, width=0.35, color="#2980b9", label="Divergence $\\mathrm{KL}(P^*\\|P^0)$")
    ax_ess = ax_kl.twinx()
    ax_ess.bar(x + 0.18, ess_vals, width=0.35, color="#27ae60", alpha=0.8, label="ESS (%)")
    ax_ess.grid(False)

    ax_kl.set_xticks(x)
    ax_kl.set_xticklabels([l.replace("Prior ", "") for l in labels], fontsize=9)
    ax_kl.set_ylabel("Divergence $\\mathrm{KL}(P^*\\|P^0)$", color="#2980b9")
    ax_ess.set_ylabel("Taille d'échantillon effective ESS (%)", color="#27ae60")
    ax_ess.set_ylim(0, 105)
    ax_kl.set_title("Coût entropique & ESS selon le prior $P^0$", fontweight="bold", fontsize=10.5)
    for b, v in zip(bars, kl_vals):
        ax_kl.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v), ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    if out_file is not None:
        out_path = Path(out_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=140, bbox_inches="tight")
        print(f"Figure enregistrée : {out_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_solver_evolution(
    suite_results: Mapping[str, Mapping[str, CalibrationResult]],
    algo_code: str,
    out_file: Optional[str | Path] = None,
    show: bool = False,
):
    """Trace l'évolution pas-à-pas d'un solveur unique (snapshots de densité, convergence et smile)."""
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    key = algo_code.strip().upper()
    color = SOLVER_REGISTRY[key].color if key in SOLVER_REGISTRY else "#2980b9"
    snap_colors = ["#f39c12", "#8e44ad", "#16a085"]

    plt.style.use("seaborn-v0_8-whitegrid")
    n_rows = len(suite_results)
    fig, axes = plt.subplots(n_rows, 3, figsize=(16, 4.0 * n_rows), squeeze=False)
    fig.suptitle(
        f"Évolution de la calibration — {SOLVER_REGISTRY[key].label if key in SOLVER_REGISTRY else key}",
        fontsize=15,
        fontweight="bold",
        y=0.995,
    )

    for row, (title, algo_map) in enumerate(suite_results.items()):
        res = algo_map[key]
        s_grid = res.s_grid
        strikes = res.eval_strikes
        ax_d, ax_c, ax_s = axes[row]

        ax_d.plot(s_grid, res.prior_densities[-1], "--", color="#7f8c8d", lw=1.8, label="Itér. 0 (Prior)")
        snap_steps = sorted(k for k in res.snapshots.keys() if k > 0)
        for idx, step in enumerate(snap_steps):
            c_snap = snap_colors[idx % len(snap_colors)]
            ax_d.plot(s_grid, res.snapshots[step], ":", color=c_snap, lw=1.8, label=f"Itér. {step}")

        ax_d.plot(s_grid, res.terminal_density, "-", color=color, lw=2.4, label=f"Final ({res.n_iter} itér.)")
        if res.target_marginals is not None:
            ax_d.plot(s_grid, res.target_marginals[-1], "--", color="#c0392b", lw=2.0, label="Cible Marché")
        ax_d.set_title(f"{title} — Densité", fontweight="bold", fontsize=10)
        ax_d.set_xlim(65, 140)

        its = np.arange(1, res.n_iter + 1)
        ax_c.semilogy(its, res.history_l1, "o-", color=color, ms=4, lw=1.8, label="Erreur Marginale $L^1$")
        ax_c.semilogy(
            its,
            np.maximum(res.history_martingale, 1e-16),
            "s-",
            color="#27ae60",
            ms=4,
            lw=1.6,
            label="Erreur Martingale",
        )
        ess = res.final_diagnostics.ess_ratio
        subtitle = f" (ESS = {ess:.1%})" if np.isfinite(ess) else ""
        ax_c.set_title(f"Convergence{subtitle}", fontweight="bold", fontsize=10)
        ax_c.set_ylim(1e-16, 1e1)

        ax_s.plot(strikes, res.prior_ivs * 100.0, "--", color="#7f8c8d", lw=1.8, label="Prior $P^0$")
        ax_s.plot(strikes, res.model_ivs * 100.0, "o-", color=color, ms=4, lw=2.0, label="Calibré")
        ax_s.plot(strikes, res.target_ivs * 100.0, "x--", color="#c0392b", ms=5, lw=1.8, label="Cible Marché")
        ax_s.set_title("Smile de volatilité implicite (%)", fontweight="bold", fontsize=10)

        if row == 0:
            ax_d.legend(fontsize=8, loc="upper right")
            ax_c.legend(fontsize=8, loc="upper right")
            ax_s.legend(fontsize=8, loc="upper right")

    plt.tight_layout(rect=[0, 0, 1, 0.98])
    if out_file is not None:
        out_path = Path(out_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=140)
        print(f"Figure enregistrée : {out_path}")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig
