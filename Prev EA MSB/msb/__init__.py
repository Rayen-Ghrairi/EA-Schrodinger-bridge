"""
Package `msb` — Ponts de Schrödinger Martingales & Modèles à Volatilité Stochastique.

Expose sur une interface unique et totalement interopérable :
  1. Solveurs non-paramétriques MSB :
       - `DualHJBSolver`              (`"A"`)        : Dualité HJB sur calls cotés (EDP 2D)
       - `PicardSinkhornPDESolver`    (`"B"`)        : Sinkhorn martingale en temps continu (EDP 2D)
       - `MartingaleSinkhornMCSolver` (`"C"`)        : Sinkhorn martingale Monte-Carlo (multi-maturités, tout prior)
  2. Calibrateurs paramétriques classiques :
       - `SABRCalibrator`             (`"SABR"`)     : SABR lognormal (Hagan + EDP exacte)
       - `HestonCalibrator`           (`"HESTON"`)   : Heston (Fourier-cosinus COS exact)
       - `BergomiCalibrator`          (`"BERGOMI"`)  : Bergomi Markovien 1-facteur (MC CRN antithétique)
       - `RoughBergomiCalibrator`     (`"RBERGOMI"`) : Rough Bergomi à exposant H (Cholesky Volterra exact + CRN)
"""

from msb.benchmarks import (
    build_benchmark_markets,
    build_default_priors,
    plot_comparison_suite,
    plot_marginal_vs_martingale_tradeoff,
    plot_prior_sensitivity,
    plot_solver_evolution,
    run_comparison_suite,
    run_prior_sensitivity_study,
)
from msb.models import (
    BergomiParams,
    HestonParams,
    MarketData,
    PriorModelParams,
    RoughBergomiParams,
    SABRParams,
    build_benchmark_targets,
    build_lognormal_marginals,
    default_eval_strikes,
    hagan_sabr_iv,
    heston_call_prices,
    heston_char_func,
    heston_density,
    normalize_marginals,
    rbergomi_cholesky_factor,
    simulate_bergomi_paths,
    simulate_heston_paths,
    simulate_rbergomi_paths,
    simulate_sabr_paths,
    svi_density,
    svi_total_variance,
)
from msb.pde import SABRGrid, martingale_projection
from msb.solvers import (
    MSB_SOLVER_CODES,
    PARAMETRIC_MODEL_CODES,
    SOLVER_REGISTRY,
    BaseCalibrator,
    BaseMSBSolver,
    BergomiCalibrator,
    DualHJBCalibrator,
    DualHJBSolver,
    DualMCSolver,
    HestonCalibrator,
    MartingaleSinkhorn,
    MartingaleSinkhornMCSolver,
    PicardSinkhornPDE,
    PicardSinkhornPDESolver,
    RoughBergomiCalibrator,
    SABRCalibrator,
    SolverSpec,
    create_solver,
)
from msb.types import CalibrationDiagnostics, CalibrationResult
from msb.utils import bs_call_price, call_prices_from_density, implied_vol_call, implied_vol_curve

__all__ = [
    # Types
    "CalibrationDiagnostics",
    "CalibrationResult",
    # Modèles & cibles
    "PriorModelParams",
    "SABRParams",
    "HestonParams",
    "BergomiParams",
    "RoughBergomiParams",
    "hagan_sabr_iv",
    "heston_char_func",
    "heston_call_prices",
    "heston_density",
    "rbergomi_cholesky_factor",
    "simulate_sabr_paths",
    "simulate_heston_paths",
    "simulate_bergomi_paths",
    "simulate_rbergomi_paths",
    "MarketData",
    "normalize_marginals",
    "default_eval_strikes",
    "svi_total_variance",
    "svi_density",
    "build_benchmark_targets",
    "build_lognormal_marginals",
    # EDP
    "SABRGrid",
    "martingale_projection",
    # Solveurs MSB & Calibrateurs paramétriques
    "BaseMSBSolver",
    "BaseCalibrator",
    "DualHJBSolver",
    "DualHJBCalibrator",
    "DualMCSolver",
    "PicardSinkhornPDESolver",
    "PicardSinkhornPDE",
    "MartingaleSinkhornMCSolver",
    "MartingaleSinkhorn",
    "SABRCalibrator",
    "HestonCalibrator",
    "BergomiCalibrator",
    "RoughBergomiCalibrator",
    "SolverSpec",
    "MSB_SOLVER_CODES",
    "PARAMETRIC_MODEL_CODES",
    "SOLVER_REGISTRY",
    "create_solver",
    # Black-Scholes
    "bs_call_price",
    "implied_vol_call",
    "implied_vol_curve",
    "call_prices_from_density",
    # Benchmarks & Graphiques
    "build_benchmark_markets",
    "build_default_priors",
    "run_comparison_suite",
    "run_prior_sensitivity_study",
    "plot_comparison_suite",
    "plot_marginal_vs_martingale_tradeoff",
    "plot_prior_sensitivity",
    "plot_solver_evolution",
]
