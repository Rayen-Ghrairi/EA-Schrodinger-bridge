#!/usr/bin/env python3
"""
Exemple multi-échéances (N = 2 maturités : 3 mois et 6 mois) avec le solveur C (Sinkhorn Monte-Carlo).

Exemple :
    python scripts/run_multimaturity_mc.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from msb import (
    MarketData,
    MartingaleSinkhornMCSolver,
    SABRParams,
    bs_call_price,
    build_lognormal_marginals,
)


def main() -> None:
    params = SABRParams(S0=100.0, a0=0.18, nu=0.35, rho=-0.50, maturities=(0.25, 0.50))
    s_grid = np.linspace(55.0, 155.0, 100)
    a_grid = np.linspace(0.05, 0.55, 40)

    target_vols = (0.22, 0.25)
    target_marginals = build_lognormal_marginals(s_grid, params.S0, params.maturities, target_vols)

    market = MarketData(
        params=params,
        s_grid=s_grid,
        a_grid=a_grid,
        target_marginals=target_marginals,
        name="Multi-maturités (3M=22%, 6M=25%)",
    ).ensure_mc_paths(n_paths=40_000, n_steps_per_period=40, seed=42)

    solver = MartingaleSinkhornMCSolver.from_market_data(market)
    result = solver.fit(n_iter=20, verbose=True)

    K = 100.0
    for idx, (t_m, sig_m) in enumerate(zip(params.maturities, target_vols)):
        model_call = float(solver.call_prices(np.array([K]), maturity_idx=idx)[0])
        mkt_call = bs_call_price(params.S0, K, t_m, sig_m)
        print(
            f"Maturité t_{idx + 1} = {t_m:.2f} an | Call ATM MSB = {model_call:.4f} | "
            f"Cible BS ({sig_m:.0%}) = {mkt_call:.4f}"
        )
    print(f"ESS final = {result.final_diagnostics.ess_ratio:.1%} | KL = {result.final_diagnostics.dual_value:.4f}")


if __name__ == "__main__":
    main()
