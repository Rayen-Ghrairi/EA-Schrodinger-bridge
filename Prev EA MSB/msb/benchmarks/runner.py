"""Exécution standardisée des bancs comparatifs : solveurs MSB vs modèles paramétriques et étude de priors."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

from msb.models.base import PriorModelParams
from msb.models.bergomi import BergomiParams, RoughBergomiParams
from msb.models.heston import HestonParams
from msb.models.sabr import SABRParams
from msb.models.targets import MarketData, build_benchmark_targets
from msb.solvers import MartingaleSinkhornMCSolver, SOLVER_REGISTRY, create_solver
from msb.types import CalibrationResult


def build_benchmark_markets(
    params: Optional[PriorModelParams] = None,
    s_grid: Optional[np.ndarray] = None,
    a_grid: Optional[np.ndarray] = None,
    eval_strikes: Optional[np.ndarray] = None,
    config_ids: Sequence[int] = (1, 2, 3, 4, 5),
    include_mc_paths: bool = True,
    n_paths: int = 60_000,
    n_steps: int = 50,
    seed: int = 2026,
) -> Dict[str, MarketData]:
    """
    Construit un dictionnaire ordonné ``{nom_config: MarketData}`` prêt pour tout solveur ou modèle.
    Les trajectoires Monte-Carlo du prior P^0 sont simulées une seule fois et partagées entre configurations.
    """
    params = params or SABRParams(S0=100.0, a0=0.18, nu=0.35, rho=-0.30, T=0.50)
    s_grid = np.linspace(35.0, 220.0, 200) if s_grid is None else np.asarray(s_grid, dtype=float)
    a_grid = np.linspace(0.04, 0.60, 40) if a_grid is None else np.asarray(a_grid, dtype=float)
    eval_strikes = (
        np.linspace(80.0, 122.0, 16) if eval_strikes is None else np.asarray(eval_strikes, dtype=float)
    )

    S_paths, a_paths = (None, None)
    if include_mc_paths:
        S_paths, a_paths = params.simulate_paths(
            n_paths=n_paths, n_steps_per_period=n_steps, seed=seed
        )

    all_targets = build_benchmark_targets(s_grid, params.S0, params.T, include_spx_svi=True)
    names = list(all_targets.keys())
    markets: Dict[str, MarketData] = {}
    for cid in config_ids:
        if not (1 <= cid <= len(names)):
            raise ValueError(f"`config_id={cid}` invalide (attendu dans 1..{len(names)}).")
        title = names[cid - 1]
        markets[title] = MarketData(
            params=params,
            s_grid=s_grid,
            a_grid=a_grid,
            target_marginals=all_targets[title],
            eval_strikes=eval_strikes,
            S_paths=S_paths,
            a_paths=a_paths,
            name=title,
        )
    return markets


def _format_params_or_kl(res: CalibrationResult) -> str:
    if res.fitted_params:
        return ", ".join(f"{k}={v:.2f}" for k, v in res.fitted_params.items())
    d = res.final_diagnostics
    parts = []
    if np.isfinite(d.dual_value):
        parts.append(f"KL={d.dual_value:.3f}")
    if np.isfinite(d.ess_ratio):
        parts.append(f"ESS={d.ess_ratio:.0%}")
    return " | ".join(parts) if parts else "-"


def run_comparison_suite(
    algos: Sequence[str] = ("C", "A", "B"),
    config_ids: Sequence[int] = (1, 2, 3, 4),
    iters: Optional[Mapping[str, int]] = None,
    solver_kwargs: Optional[Mapping[str, Dict[str, Any]]] = None,
    markets: Optional[Mapping[str, MarketData]] = None,
    n_paths: int = 60_000,
    seed: int = 2026,
    snapshot_iters: Sequence[int] = (),
    verbose: bool = True,
) -> Dict[str, Dict[str, CalibrationResult]]:
    """
    Exécute une suite comparative multi-méthodes (MSB et/ou modèles paramétriques) et multi-marchés.

    Retourne :
        ``results[config_name][algo_code] -> CalibrationResult``
    """
    algo_keys = tuple(a.strip().upper() for a in algos)
    for k in algo_keys:
        if k not in SOLVER_REGISTRY:
            raise KeyError(f"Méthode inconnue '{k}'. Disponibles : {list(SOLVER_REGISTRY)}.")

    need_mc = any(SOLVER_REGISTRY[k].requires_mc_paths for k in algo_keys)
    if markets is None:
        markets = build_benchmark_markets(
            config_ids=config_ids,
            include_mc_paths=need_mc,
            n_paths=n_paths,
            seed=seed,
        )

    iter_map = {k: (iters or {}).get(k, SOLVER_REGISTRY[k].default_iters) for k in algo_keys}
    kw_map = {k: dict((solver_kwargs or {}).get(k, {})) for k in algo_keys}

    if verbose:
        header = (
            f"{'Configuration':<33}{'Méthode':<10}{'Iter':>5}{'Err L1':>9}"
            f"{'Err Mart.':>11}{'RMSE IV':>11}{'Max |IV|':>11}{'Temps':>8}  {'Détails (KL / ESS / Paramètres)'}"
        )
        print(header, flush=True)
        print("-" * max(len(header) + 18, 120), flush=True)

    suite_results: Dict[str, Dict[str, CalibrationResult]] = {}
    for title, market in markets.items():
        if need_mc:
            market.ensure_mc_paths(n_paths=n_paths, seed=seed)
        suite_results[title] = {}

        for key in algo_keys:
            solver = create_solver(key, market, **kw_map[key])
            res = solver.fit(n_iter=iter_map[key], snapshot_iters=snapshot_iters, verbose=False)
            suite_results[title][key] = res

            if verbose:
                d = res.final_diagnostics
                rmse_bp = d.rmse_iv_err * 1e4
                max_bp = d.max_iv_err * 1e4
                info = _format_params_or_kl(res)
                print(
                    f"{title:<33}{key:<10}{res.n_iter:>5}{d.max_marginal_l1_err:>9.4f}"
                    f"{d.max_martingale_err:>11.2e}{rmse_bp:>8.1f} bp{max_bp:>8.1f} bp"
                    f"{res.elapsed_time:>7.1f}s  {info}",
                    flush=True,
                )
        if verbose:
            print("-" * 120, flush=True)

    if verbose:
        print(
            "Métriques martingale : EDP (A, B-exact, SABR) = |E[S_T] - S0| ; COS (Heston) = |E_cos[S_T] - S0| ;\n"
            "                       MC (C, Bergomi, rBergomi) = max_i |E[S_{t_{i+1}} - S_{t_i}]| ; "
            "B-picard = max_t E|E[S_T|F_t] - S_t|."
        )
    return suite_results


def build_default_priors(S0: float = 100.0, T: float = 0.50) -> Dict[str, PriorModelParams]:
    """Construit un panel de 4 dynamiques a priori P^0 de niveau de vol ATM comparable (~18 %)."""
    v0 = 0.18**2
    return {
        "Prior SABR": SABRParams(S0=S0, a0=0.18, nu=0.35, rho=-0.30, T=T),
        "Prior Heston": HestonParams(S0=S0, v0=v0, kappa=2.0, theta=0.04, xi=0.55, rho=-0.65, T=T),
        "Prior Bergomi 1F": BergomiParams(S0=S0, xi0=v0, eta=1.60, k=2.0, rho=-0.65, T=T),
        "Prior rBergomi": RoughBergomiParams(S0=S0, xi0=v0, eta=1.90, H=0.10, rho=-0.70, T=T),
    }


def run_prior_sensitivity_study(
    base_market: MarketData,
    priors: Optional[Mapping[str, PriorModelParams]] = None,
    solver_code: str = "D",
    n_iter: Optional[int] = None,
    n_paths: int = 50_000,
    n_steps: int = 40,
    seed: int = 2026,
    verbose: bool = True,
) -> Dict[str, CalibrationResult]:
    """
    Évalue l'impact du choix de la dynamique a priori P^0 (SABR, Heston, Bergomi 1F, Rough Bergomi)
    sur la calibration entropique MSB (``solver_code="D"`` Dual MC par défaut, ou ``"C"`` Sinkhorn MC).
    """
    priors = priors or build_default_priors(S0=base_market.params.S0, T=base_market.params.T)
    results: Dict[str, CalibrationResult] = {}
    code = solver_code.strip().upper()

    if verbose:
        print(f"\nÉtude d'impact du prior P^0 pour MSB-{code} sur : {base_market.name}", flush=True)
        header = (
            f"{'Prior P^0':<22}{'Iter':>5}{'Err L1':>10}{'Err Mart.':>11}"
            f"{'RMSE IV':>11}{'Max |IV|':>11}{'KL(P*||P0)':>12}{'ESS':>9}{'Temps':>8}"
        )
        print(header, flush=True)
        print("-" * len(header), flush=True)

    for label, p_params in priors.items():
        mkt_p = base_market.with_prior(p_params, n_paths=n_paths, n_steps_per_period=n_steps, seed=seed)
        solver = create_solver(code, mkt_p)
        solver.name = f"MSB-{code} ({p_params.model_name})"
        res = solver.fit(n_iter=n_iter, verbose=False)
        results[label] = res

        if verbose:
            d = res.final_diagnostics
            print(
                f"{label:<22}{res.n_iter:>5}{d.max_marginal_l1_err:>10.4f}{d.max_martingale_err:>11.2e}"
                f"{d.rmse_iv_err * 1e4:>8.1f} bp{d.max_iv_err * 1e4:>8.1f} bp"
                f"{d.dual_value:>12.4f}{d.ess_ratio:>8.1%}{res.elapsed_time:>7.1f}s",
                flush=True,
            )
    if verbose:
        print("-" * 99, flush=True)
    return results
