"""Calibration paramétrique du modèle SABR lognormal (beta = 1) : pré-calibrage Hagan + raffinement EDP exact."""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import norm

from msb.models.base import PriorModelParams
from msb.models.sabr import SABRParams, hagan_sabr_iv
from msb.models.targets import default_eval_strikes
from msb.pde.grid import SABRGrid
from msb.solvers.base import BaseMSBSolver
from msb.types import CalibrationDiagnostics, CalibrationResult
from msb.utils.black_scholes import call_prices_from_density, implied_vol_curve


def _bs_vega(S0: float, strikes: np.ndarray, T: float, ivs: np.ndarray) -> np.ndarray:
    sig = np.where(np.isfinite(ivs) & (ivs > 1e-4), ivs, 0.20)
    sqrt_T = np.sqrt(T)
    d1 = (np.log(S0 / strikes) + 0.5 * sig**2 * T) / (sig * sqrt_T)
    return np.maximum(S0 * norm.pdf(d1) * sqrt_T, 1e-3 * S0)


class SABRCalibrator(BaseMSBSolver):
    """
    Calibration paramétrique par moindres carrés de ``SABR (beta = 1)`` sur ``theta = (a0, nu, rho)`` (N = 1).

    Procédure en deux étapes :
        1. Pré-calibrage rapide sur la formule asymptotique de Hagan et al. (2002).
        2. Raffinement exact (``exact_pde=True`` par défaut) sur la grille EDP 2D ``SABRGrid`` afin d'éliminer
           tout biais asymptotique dans les ailes et d'obtenir la vraie densité continue de SABR.
    """

    code = "SABR"
    name = "SABR (Paramétrique)"
    category = "parametric"
    default_iters = 20

    def __init__(
        self,
        params: PriorModelParams,
        s_grid: np.ndarray,
        a_grid: np.ndarray,
        target_marginals: np.ndarray,
        *,
        eval_strikes: Optional[np.ndarray] = None,
        calib_strikes: Optional[np.ndarray] = None,
        nx: int = 161,
        ny: int = 48,
        nt: int = 100,
        exact_pde: bool = True,
        iv_tol: float = 1e-4,
    ):
        if params.N != 1:
            raise ValueError("`SABRCalibrator` est formulé pour une seule maturité (N = 1).")
        if target_marginals is None:
            raise ValueError("`target_marginals` est requis pour `SABRCalibrator`.")

        super().__init__(
            params=params,
            s_grid=s_grid,
            a_grid=a_grid,
            target_marginals=target_marginals,
            eval_strikes=eval_strikes,
        )

        self.nx, self.ny, self.nt = int(nx), int(ny), int(nt)
        self.exact_pde = bool(exact_pde)
        self.iv_tol = float(iv_tol)

        self.calib_strikes = (
            default_eval_strikes(self.s_grid, self.target_marginals[0], n_strikes=21)
            if calib_strikes is None
            else np.asarray(calib_strikes, dtype=float)
        )
        self.calib_target_calls = call_prices_from_density(
            self.s_grid, self.target_marginals[0], self.calib_strikes
        )
        self.calib_target_ivs = implied_vol_curve(
            self.calib_target_calls, self.params.S0, self.calib_strikes, self.params.T
        )
        self._vega = _bs_vega(self.params.S0, self.calib_strikes, self.params.T, self.calib_target_ivs)

        if isinstance(params, SABRParams):
            self._prior_sabr = params
        else:
            self._prior_sabr = SABRParams(S0=params.S0, a0=params.a0, nu=0.35, rho=-0.30, T=params.T)

        self.fitted_sabr: SABRParams = self._prior_sabr
        self._bounds = (np.array([0.02, 0.01, -0.97]), np.array([1.50, 2.50, 0.97]))

        self._prior_grid, self._prior_mass_x = self._solve_pde_mass(
            self._prior_sabr, self.nx, self.ny, self.nt
        )
        self.grid, self.mass_x = self._prior_grid, self._prior_mass_x.copy()
        self._converged = False

    def _solve_pde_mass(self, sabr_p: SABRParams, nx: int, ny: int, nt: int):
        a_min = min(float(self.a_grid[0]), 0.15 * sabr_p.a0)
        a_max = max(float(self.a_grid[-1]), 3.50 * sabr_p.a0)
        grid = SABRGrid(sabr_p, self.s_grid[0], self.s_grid[-1], a_min, a_max, nx=nx, ny=ny, nt=nt)
        q, _ = grid.forward()
        return grid, grid.x_marginal(q)

    def _apply_theta(self, theta: np.ndarray, fine: bool = False) -> None:
        a0, nu, rho = float(theta[0]), float(theta[1]), float(theta[2])
        self.fitted_sabr = SABRParams(S0=self.params.S0, a0=a0, nu=nu, rho=rho, T=self.params.T)
        if fine:
            self.grid, self.mass_x = self._solve_pde_mass(self.fitted_sabr, self.nx, self.ny, self.nt)
        else:
            self.grid, self.mass_x = self._solve_pde_mass(
                self.fitted_sabr, min(self.nx, 101), min(self.ny, 32), min(self.nt, 50)
            )

    def _hagan_residuals(self, theta: np.ndarray) -> np.ndarray:
        ivs = hagan_sabr_iv(
            self.params.S0, self.calib_strikes, self.params.T, float(theta[0]), float(theta[1]), float(theta[2])
        )
        valid = np.isfinite(self.calib_target_ivs)
        return (ivs[valid] - self.calib_target_ivs[valid])

    def _pde_residuals(self, theta: np.ndarray) -> np.ndarray:
        sabr_p = SABRParams(
            S0=self.params.S0, a0=float(theta[0]), nu=float(theta[1]), rho=float(theta[2]), T=self.params.T
        )
        g, mass = self._solve_pde_mass(sabr_p, min(self.nx, 101), min(self.ny, 32), min(self.nt, 50))
        payoffs = np.maximum(g.s_nodes[:, None] - self.calib_strikes[None, :], 0.0)
        prices = payoffs.T @ mass
        return (prices - self.calib_target_calls) / self._vega

    def iterate(self) -> None:
        x0 = np.array([self.fitted_sabr.a0, self.fitted_sabr.nu, self.fitted_sabr.rho], dtype=float)
        if self.n_iter == 0:
            res = least_squares(self._hagan_residuals, x0, bounds=self._bounds, max_nfev=40)
        elif self.exact_pde:
            res = least_squares(self._pde_residuals, x0, bounds=self._bounds, max_nfev=6, diff_step=1e-3)
        else:
            res = least_squares(self._hagan_residuals, x0, bounds=self._bounds, max_nfev=20)
        self._apply_theta(res.x, fine=False)
        self.n_iter += 1
        self._converged = bool(res.status > 0 and self.compute_max_iv_err() < self.iv_tol)

    def finalize(self) -> None:
        x_curr = np.array([self.fitted_sabr.a0, self.fitted_sabr.nu, self.fitted_sabr.rho], dtype=float)
        self._apply_theta(x_curr, fine=True)

    def fit(
        self,
        n_iter: Optional[int] = None,
        snapshot_iters: Sequence[int] = (),
        verbose: bool = False,
    ) -> CalibrationResult:
        max_iters = self.default_iters if n_iter is None else int(n_iter)
        snap_set = set(snapshot_iters)
        snapshots: Dict[int, np.ndarray] = {}
        if 0 in snap_set:
            snapshots[0] = self.get_induced_density(0).copy()

        history: List[CalibrationDiagnostics] = []
        t0 = time.perf_counter()

        # Étape 1 : Moindres carrés rapides sur Hagan
        atm_iv = float(np.nanmedian(self.calib_target_ivs))
        x0 = np.clip([atm_iv if np.isfinite(atm_iv) else self.params.a0, 0.40, -0.35], *self._bounds)
        res_hagan = least_squares(self._hagan_residuals, x0, bounds=self._bounds, max_nfev=80)
        self._apply_theta(res_hagan.x, fine=False)
        self.n_iter = 1
        history.append(self.compute_diagnostics())
        if 1 in snap_set:
            snapshots[1] = self.get_induced_density(0).copy()

        # Étape 2 : Raffinement EDP exact si activé
        if self.exact_pde and max_iters > 1:
            best_cost = float("inf")

            def tracked_pde_res(theta: np.ndarray) -> np.ndarray:
                nonlocal best_cost
                r = self._pde_residuals(theta)
                c = 0.5 * float(np.sum(r**2))
                if c < best_cost * (1.0 - 1e-5) and len(history) < max_iters:
                    best_cost = c
                    self._apply_theta(theta, fine=False)
                    self.n_iter = len(history) + 1
                    history.append(self.compute_diagnostics())
                    if self.n_iter in snap_set:
                        snapshots[self.n_iter] = self.get_induced_density(0).copy()
                return r

            res_pde = least_squares(
                tracked_pde_res,
                res_hagan.x,
                bounds=self._bounds,
                max_nfev=max(4 * max_iters, 12),
                diff_step=1e-3,
                ftol=1e-6,
                xtol=1e-6,
            )
            self._apply_theta(res_pde.x, fine=True)
            self._converged = bool(res_pde.status > 0)
        else:
            self._apply_theta(res_hagan.x, fine=True)
            self._converged = bool(res_hagan.status > 0)

        self.finalize()
        self.n_iter = len(history)
        if history:
            history[-1] = self.compute_diagnostics()
        elapsed = time.perf_counter() - t0
        if verbose:
            d = history[-1]
            print(
                f"[{self.code}] L1={d.max_marginal_l1_err:.4f} | MaxIV={d.max_iv_err * 1e4:.1f} bp | "
                f"RMSE={d.rmse_iv_err * 1e4:.1f} bp | params={self.get_fitted_params()}"
            )
        return self._build_result(elapsed, history, snapshots)

    def is_converged(self) -> bool:
        return self._converged or (self.n_iter > 0 and self.compute_max_iv_err() < self.iv_tol)

    def get_fitted_params(self) -> Dict[str, float]:
        return {
            "a0": float(self.fitted_sabr.a0),
            "nu": float(self.fitted_sabr.nu),
            "rho": float(self.fitted_sabr.rho),
        }

    def get_induced_density(self, maturity_idx: int = 0) -> np.ndarray:
        self._resolve_maturity_idx(maturity_idx)
        return self.grid.density_on(self.mass_x, self.s_grid)

    def get_prior_density(self, maturity_idx: int = 0) -> np.ndarray:
        self._resolve_maturity_idx(maturity_idx)
        return self._prior_grid.density_on(self._prior_mass_x, self.s_grid)

    def price_payoff(self, payoff_fn: Callable[[np.ndarray], np.ndarray], prior: bool = False) -> float:
        g = self._prior_grid if prior else self.grid
        mass = self._prior_mass_x if prior else self.mass_x
        return float(np.sum(mass * payoff_fn(g.pseudo_paths())))

    def call_prices(
        self,
        strikes: Optional[np.ndarray] = None,
        maturity_idx: int = -1,
        prior: bool = False,
    ) -> np.ndarray:
        self._resolve_maturity_idx(maturity_idx)
        k = self.eval_strikes if strikes is None else np.asarray(strikes, dtype=float)
        g = self._prior_grid if prior else self.grid
        mass = self._prior_mass_x if prior else self.mass_x
        payoffs = np.maximum(g.s_nodes[:, None] - k[None, :], 0.0)
        return payoffs.T @ mass

    def hedge_ratio(self, maturity_idx: int = 0) -> np.ndarray:
        self._resolve_maturity_idx(maturity_idx)
        return np.zeros((self.Ns, self.Na), dtype=float)

    def compute_diagnostics(self) -> CalibrationDiagnostics:
        return CalibrationDiagnostics(
            n_iter=self.n_iter,
            max_marginal_l1_err=self.compute_marginal_l1_err(),
            max_martingale_err=float(abs(self.grid.s_nodes @ self.mass_x - self.params.S0)),
            martingale_metric="terminal_mean_pde",
            max_iv_err=self.compute_max_iv_err(self.eval_strikes, maturity_idx=0),
            dual_value=float("nan"),
            ess_ratio=float("nan"),
            rmse_iv_err=self.compute_rmse_iv_err(self.eval_strikes, maturity_idx=0),
        )
