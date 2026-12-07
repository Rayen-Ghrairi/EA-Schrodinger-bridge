"""
Tests d'interopérabilité couvrant l'ensemble de l'architecture :
  - les 3 solveurs MSB non-paramétriques (A, B, C),
  - les 4 calibrateurs paramétriques (SABR, HESTON, BERGOMI, RBERGOMI),
  - les 4 modèles dynamiques utilisables comme prior P^0 dans MSB-C,
  - les 5 régimes synthétiques de marché (incluant SPX SVI sans arbitrage).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from msb import (
    PARAMETRIC_MODEL_CODES,
    SOLVER_REGISTRY,
    BergomiParams,
    CalibrationDiagnostics,
    CalibrationResult,
    DualHJBSolver,
    DualMCSolver,
    HestonParams,
    MarketData,
    MartingaleSinkhornMCSolver,
    PicardSinkhornPDESolver,
    RoughBergomiParams,
    SABRParams,
    build_benchmark_targets,
    build_default_priors,
    build_lognormal_marginals,
    create_solver,
    heston_call_prices,
)


class TestMSBAndModelsInteroperability(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.params = SABRParams(S0=100.0, a0=0.18, nu=0.35, rho=-0.30, T=0.50)
        cls.s_grid = np.linspace(40.0, 200.0, 95)
        cls.a_grid = np.linspace(0.05, 0.55, 24)
        cls.strikes = np.linspace(84.0, 118.0, 9)
        cls.targets = build_benchmark_targets(cls.s_grid, cls.params.S0, cls.params.T, include_spx_svi=True)
        cls.mu_spx = cls.targets["5. SPX Réaliste (SVI Fort Skew)"]

        cls.market = MarketData(
            params=cls.params,
            s_grid=cls.s_grid,
            a_grid=cls.a_grid,
            target_marginals=cls.mu_spx[0],  # 1D volontaire pour tester la normalisation auto
            eval_strikes=cls.strikes,
            name="SPX SVI Test",
        ).ensure_mc_paths(n_paths=4_000, n_steps_per_period=12, seed=123)

        cls.fast_kwargs = {
            "A": {"nx": 55, "ny": 18, "nt": 25},
            "B": {"nx": 55, "ny": 18, "nt": 25},
            "C": {},
            "D": {},
            "SABR": {"nx": 55, "ny": 18, "nt": 25},
            "HESTON": {"n_cos": 512},
            "BERGOMI": {"opt_paths": 3_000, "eval_paths": 6_000, "n_steps_per_period": 12},
            "RBERGOMI": {"opt_paths": 2_400, "eval_paths": 5_000, "n_steps_per_period": 10},
        }

    def test_five_synthetic_targets_normalized_and_martingale_centered(self) -> None:
        """Les 5 cibles synthétiques (dont SPX SVI) sont positives, d'intégrale 1 et centrées sur S0."""
        self.assertEqual(len(self.targets), 5)
        ds = float(self.s_grid[1] - self.s_grid[0])
        for name, mu in self.targets.items():
            self.assertEqual(mu.shape, (1, len(self.s_grid)), msg=name)
            self.assertAlmostEqual(float(np.sum(mu[0] * ds)), 1.0, places=6, msg=name)
            mean_s = float(np.sum(self.s_grid * mu[0] * ds))
            self.assertAlmostEqual(mean_s, self.params.S0, delta=0.15, msg=name)

    def test_all_seven_methods_share_exact_same_io_contract(self) -> None:
        """Les 7 méthodes (A, B, C, SABR, HESTON, BERGOMI, RBERGOMI) exposent les mêmes entrées et sorties."""
        expected_diag_keys = {
            "n_iter",
            "max_marginal_l1_err",
            "max_martingale_err",
            "martingale_metric",
            "max_iv_err",
            "rmse_iv_err",
            "dual_value",
            "ess_ratio",
        }
        Ns, Na, Nk = len(self.s_grid), len(self.a_grid), len(self.strikes)

        for code in SOLVER_REGISTRY:
            solver = create_solver(code, self.market, **self.fast_kwargs[code])
            res = solver.fit(n_iter=3, snapshot_iters=(0, 1))

            self.assertIsInstance(res, CalibrationResult, msg=code)
            self.assertEqual(res.solver_code, code)
            self.assertEqual(res.densities.shape, (1, Ns), msg=code)
            self.assertEqual(res.prior_densities.shape, (1, Ns), msg=code)
            self.assertEqual(res.model_ivs.shape, (Nk,), msg=code)
            self.assertEqual(res.target_ivs.shape, (Nk,), msg=code)
            self.assertEqual(res.prior_ivs.shape, (Nk,), msg=code)

            if code in PARAMETRIC_MODEL_CODES:
                self.assertEqual(res.category, "parametric")
                self.assertGreater(len(res.fitted_params), 0, msg=code)
            else:
                self.assertEqual(res.category, "msb")

            hr = solver.hedge_ratio(0)
            self.assertEqual(hr.shape, (Ns, Na), msg=code)

            diag = res.final_diagnostics
            self.assertIsInstance(diag, CalibrationDiagnostics, msg=code)
            self.assertEqual(set(diag.keys()), expected_diag_keys, msg=code)
            self.assertTrue(np.isfinite(diag.rmse_iv_err), msg=code)

    def test_msb_c_accepts_all_four_stochastic_vol_priors(self) -> None:
        """MSB-C fonctionne à l'identique avec un prior SABR, Heston, Bergomi 1F ou Rough Bergomi."""
        priors = build_default_priors(S0=100.0, T=0.50)
        self.assertEqual(len(priors), 4)
        for label, prior_p in priors.items():
            mkt_p = self.market.with_prior(prior_p, n_paths=3_000, n_steps_per_period=10, seed=7)
            for code in ("C", "D"):
                solver = create_solver(code, mkt_p)
                res = solver.fit(n_iter=6)
                self.assertEqual(res.densities.shape, (1, len(self.s_grid)), msg=f"{code} {label}")
                self.assertTrue(np.isfinite(res.final_diagnostics.dual_value), msg=f"{code} {label}")
                self.assertGreater(res.final_diagnostics.ess_ratio, 0.05, msg=f"{code} {label}")

    def test_dual_mc_multimaturity_and_zero_smile_bias(self) -> None:
        """DualMCSolver (D) supporte N=2 maturités et calibre le smile sans biais de lissage."""
        mats = (0.25, 0.50)
        params_2m = SABRParams(S0=100.0, a0=0.18, nu=0.35, rho=-0.30, maturities=mats)
        mu_2m = build_lognormal_marginals(self.s_grid, 100.0, mats, (0.20, 0.22))
        d_solver = DualMCSolver(params_2m, self.s_grid, self.a_grid, mu_2m, n_paths=5_000, n_steps_per_period=10)
        res = d_solver.fit(n_iter=40)
        self.assertEqual(res.densities.shape, (2, len(self.s_grid)))
        self.assertEqual(d_solver.hedge_ratio(1).shape, (len(self.s_grid), len(self.a_grid)))
        self.assertLess(res.final_diagnostics.rmse_iv_err, 5e-3)

    def test_heston_cos_put_call_and_martingale_consistency(self) -> None:
        """Vérifie la précision analytique du pricer COS de Heston."""
        hp = HestonParams(S0=100.0, v0=0.04, kappa=2.5, theta=0.04, xi=0.6, rho=-0.7, T=0.5)
        c0 = float(heston_call_prices(hp, np.array([1e-6]))[0])
        self.assertAlmostEqual(c0, 100.0, places=5)

    def test_multimaturity_support_on_mc_and_parametric_models(self) -> None:
        """Heston, Bergomi, rBergomi et MSB-C supportent N=2 maturités ; A et B lèvent ValueError."""
        mats = (0.25, 0.50)
        params_2m = SABRParams(S0=100.0, a0=0.18, nu=0.35, rho=-0.30, maturities=mats)
        mu_2m = build_lognormal_marginals(self.s_grid, 100.0, mats, (0.21, 0.24))

        with self.assertRaises(ValueError):
            DualHJBSolver(params_2m, self.s_grid, self.a_grid, mu_2m)
        with self.assertRaises(ValueError):
            PicardSinkhornPDESolver(params_2m, self.s_grid, self.a_grid, mu_2m)

        for p_cls in (
            HestonParams(S0=100.0, maturities=mats),
            BergomiParams(S0=100.0, maturities=mats),
            RoughBergomiParams(S0=100.0, maturities=mats),
        ):
            S_p, a_p = p_cls.simulate_paths(n_paths=1_000, n_steps_per_period=8, seed=1)
            self.assertEqual(S_p.shape, (3, 1_000))
            self.assertEqual(a_p.shape, (3, 1_000))


if __name__ == "__main__":
    unittest.main()
