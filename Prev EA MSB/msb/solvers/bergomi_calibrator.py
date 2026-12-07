"""Calibration paramétrique des modèles Bergomi Markovien 1-facteur et Rough Bergomi par CRN Monte-Carlo."""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import norm

from msb.models.base import PriorModelParams
from msb.models.bergomi import (
    BergomiParams,
    RoughBergomiParams,
    simulate_bergomi_paths,
    simulate_rbergomi_paths,
)
from msb.models.targets import default_eval_strikes
from msb.solvers.base import BaseMSBSolver
from msb.types import CalibrationDiagnostics, CalibrationResult
from msb.utils.black_scholes import call_prices_from_density, implied_vol_curve


def _kde_density_1d(s_grid: np.ndarray, samples: np.ndarray, eps_s: float) -> np.ndarray:
    """Estimateur à noyau gaussien tronqué identique à celui de MSB-C pour une comparaison L1 équitable."""
    ds = float(s_grid[1] - s_grid[0])
    dist = np.abs(s_grid[:, None] - samples[None, :])
    mask = dist <= 3.5 * eps_s
    vals = np.where(mask, np.exp(-0.5 * (dist / eps_s) ** 2) / (np.sqrt(2.0 * np.pi) * eps_s), 0.0)
    p = np.mean(vals, axis=1)
    p = np.maximum(p, 1e-12)
    return p / np.sum(p * ds)


class _BaseMCParametricCalibrator(BaseMSBSolver):
    """Socle commun pour les calibrateurs Monte-Carlo à nombres aléatoires communs (CRN)."""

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
        opt_paths: int = 20_000,
        eval_paths: int = 50_000,
        n_steps_per_period: int = 35,
        seed: int = 2026,
        eps_s: Optional[float] = None,
        iv_tol: float = 1e-4,
    ):
        if target_marginals is None:
            raise ValueError(f"`target_marginals` est requis pour `{type(self).__name__}`.")

        super().__init__(
            params=params,
            s_grid=s_grid,
            a_grid=a_grid,
            target_marginals=target_marginals,
            eval_strikes=eval_strikes,
        )

        self.opt_paths = int(opt_paths)
        self.eval_paths = int(eval_paths)
        self.n_steps_per_period = int(n_steps_per_period)
        self.seed = int(seed)
        self.eps_s = float(eps_s) if eps_s is not None else 1.8 * self.ds
        self.iv_tol = float(iv_tol)

        self.calib_strikes = (
            default_eval_strikes(self.s_grid, self.target_marginals[-1], n_strikes=21)
            if calib_strikes is None
            else np.asarray(calib_strikes, dtype=float)
        )

        self._target_calls_by_m = []
        self._vega_by_m = []
        for m, T_m in enumerate(self.maturities):
            c_m = call_prices_from_density(self.s_grid, self.target_marginals[m], self.calib_strikes)
            ivs_m = implied_vol_curve(c_m, self.params.S0, self.calib_strikes, T_m)
            sig = np.where(np.isfinite(ivs_m) & (ivs_m > 1e-4), ivs_m, 0.20)
            d1 = (np.log(self.params.S0 / self.calib_strikes) + 0.5 * sig**2 * T_m) / (sig * np.sqrt(T_m))
            vega_m = np.maximum(self.params.S0 * norm.pdf(d1) * np.sqrt(T_m), 1e-3 * self.params.S0)
            self._target_calls_by_m.append(c_m)
            self._vega_by_m.append(vega_m)

        self._prior_S_paths: np.ndarray = np.empty((0, 0))
        self.S_paths: np.ndarray = np.empty((0, 0))
        self._converged = False

    def get_induced_density(self, maturity_idx: int = 0) -> np.ndarray:
        m = self._resolve_maturity_idx(maturity_idx)
        return _kde_density_1d(self.s_grid, self.S_paths[m + 1], self.eps_s)

    def get_prior_density(self, maturity_idx: int = 0) -> np.ndarray:
        m = self._resolve_maturity_idx(maturity_idx)
        return _kde_density_1d(self.s_grid, self._prior_S_paths[m + 1], self.eps_s)

    def price_payoff(self, payoff_fn: Callable[[np.ndarray], np.ndarray], prior: bool = False) -> float:
        paths = self._prior_S_paths if prior else self.S_paths
        return float(np.mean(payoff_fn(paths)))

    def call_prices(
        self,
        strikes: Optional[np.ndarray] = None,
        maturity_idx: int = -1,
        prior: bool = False,
    ) -> np.ndarray:
        m = self._resolve_maturity_idx(maturity_idx)
        k = self.eval_strikes if strikes is None else np.asarray(strikes, dtype=float)
        paths = self._prior_S_paths if prior else self.S_paths
        return np.mean(np.maximum(paths[m + 1][:, None] - k[None, :], 0.0), axis=0)

    def hedge_ratio(self, maturity_idx: int = 0) -> np.ndarray:
        self._resolve_maturity_idx(maturity_idx)
        return np.zeros((self.Ns, self.Na), dtype=float)

    def is_converged(self) -> bool:
        return self._converged or (self.n_iter > 0 and self.compute_max_iv_err() < self.iv_tol)

    def compute_diagnostics(self) -> CalibrationDiagnostics:
        dS = np.diff(self.S_paths, axis=0)
        mart_err = float(np.max(np.abs(np.mean(dS, axis=1))))
        return CalibrationDiagnostics(
            n_iter=self.n_iter,
            max_marginal_l1_err=self.compute_marginal_l1_err(),
            max_martingale_err=mart_err,
            martingale_metric="increment_mean_mc",
            max_iv_err=self.compute_max_iv_err(self.eval_strikes, maturity_idx=-1),
            dual_value=float("nan"),
            ess_ratio=1.0,
            rmse_iv_err=self.compute_rmse_iv_err(self.eval_strikes, maturity_idx=-1),
        )


class BergomiCalibrator(_BaseMCParametricCalibrator):
    """
    Calibration paramétrique de Bergomi Markovien 1-facteur sur ``theta = (xi0, eta, k, rho)``
    par nombres aléatoires communs (CRN) antithétiques.
    """

    code = "BERGOMI"
    name = "Bergomi 1F (Paramétrique)"

    def __init__(self, params: PriorModelParams, s_grid: np.ndarray, a_grid: np.ndarray, target_marginals: np.ndarray, **kwargs):
        super().__init__(params, s_grid, a_grid, target_marginals, **kwargs)

        total_steps = self.N * self.n_steps_per_period
        rng = np.random.default_rng(self.seed)
        half = self.opt_paths // 2
        zb_h = rng.standard_normal((total_steps, half))
        zp_h = rng.standard_normal((total_steps, half))
        self._z_b = np.concatenate([zb_h, -zb_h], axis=1)
        self._z_perp = np.concatenate([zp_h, -zp_h], axis=1)

        if isinstance(params, BergomiParams):
            self._prior_bergomi = params
        else:
            self._prior_bergomi = BergomiParams(
                S0=params.S0, xi0=params.a0**2, eta=1.50, k=2.00, rho=-0.60, maturities=params.maturities
            )
        self.fitted_bergomi: BergomiParams = self._prior_bergomi
        self._bounds = (
            np.array([1e-4, 0.02, 0.05, -0.98]),
            np.array([1.50, 5.50, 15.0, 0.98]),
        )

        self._prior_S_paths, _ = simulate_bergomi_paths(
            self._prior_bergomi, n_paths=self.eval_paths, n_steps_per_period=self.n_steps_per_period, seed=self.seed + 1
        )
        self.S_paths = self._prior_S_paths.copy()

    def _theta_to_params(self, x: np.ndarray) -> BergomiParams:
        return BergomiParams(
            S0=self.params.S0,
            xi0=float(x[0]),
            eta=float(x[1]),
            k=float(x[2]),
            rho=float(x[3]),
            maturities=self.maturities,
        )

    def _simulate_crn(self, bp: BergomiParams) -> np.ndarray:
        S_p, _ = simulate_bergomi_paths(
            bp,
            n_paths=self._z_b.shape[1],
            n_steps_per_period=self.n_steps_per_period,
            z_b=self._z_b,
            z_perp=self._z_perp,
        )
        return S_p

    def _residuals(self, x: np.ndarray) -> np.ndarray:
        bp = self._theta_to_params(x)
        S_p = self._simulate_crn(bp)
        res = []
        for m in range(self.N):
            c_mod = np.mean(np.maximum(S_p[m + 1][:, None] - self.calib_strikes[None, :], 0.0), axis=0)
            res.append((c_mod - self._target_calls_by_m[m]) / self._vega_by_m[m])
        return np.concatenate(res)

    def iterate(self) -> None:
        bp = self.fitted_bergomi
        x0 = np.array([bp.xi0, bp.eta, bp.k, bp.rho], dtype=float)
        res = least_squares(self._residuals, x0, bounds=self._bounds, max_nfev=10, diff_step=2e-3)
        self.fitted_bergomi = self._theta_to_params(res.x)
        self.S_paths = self._simulate_crn(self.fitted_bergomi)
        self.n_iter += 1
        self._converged = bool(res.status > 0 and self.compute_max_iv_err() < self.iv_tol)

    def finalize(self) -> None:
        self.S_paths, _ = simulate_bergomi_paths(
            self.fitted_bergomi,
            n_paths=self.eval_paths,
            n_steps_per_period=self.n_steps_per_period,
            seed=self.seed + 1,
        )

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
            snapshots[0] = self.get_induced_density(-1).copy()

        history: List[CalibrationDiagnostics] = []
        t0 = time.perf_counter()

        atm_v = float(np.nanmedian(self.target_ivs()) ** 2)
        if not np.isfinite(atm_v) or atm_v <= 0.0:
            atm_v = self.params.a0**2
        seeds = [
            np.clip([atm_v, 1.40, 2.00, -0.55], *self._bounds),
            np.clip([atm_v, 2.60, 4.00, -0.80], *self._bounds),
            np.clip([atm_v, 2.40, 1.50, 0.00], *self._bounds),
        ]
        x0 = min(seeds, key=lambda s: float(np.sum(self._residuals(s) ** 2)))

        best_cost = float("inf")

        def tracked_res(x: np.ndarray) -> np.ndarray:
            nonlocal best_cost
            r = self._residuals(x)
            c = 0.5 * float(np.sum(r**2))
            if c < best_cost * (1.0 - 1e-4) and len(history) < max_iters:
                best_cost = c
                self.fitted_bergomi = self._theta_to_params(x)
                self.S_paths = self._simulate_crn(self.fitted_bergomi)
                self.n_iter = len(history) + 1
                history.append(self.compute_diagnostics())
                if self.n_iter in snap_set:
                    snapshots[self.n_iter] = self.get_induced_density(-1).copy()
            return r

        res = least_squares(
            tracked_res,
            x0,
            bounds=self._bounds,
            max_nfev=max(5 * max_iters, 40),
            diff_step=2e-3,
            ftol=1e-6,
            xtol=1e-6,
        )
        self.fitted_bergomi = self._theta_to_params(res.x)
        self._converged = bool(res.status > 0)
        self.finalize()
        if not history:
            self.n_iter = 1
            history.append(self.compute_diagnostics())
        else:
            self.n_iter = len(history)
            history[-1] = self.compute_diagnostics()

        elapsed = time.perf_counter() - t0
        if verbose:
            d = history[-1]
            print(
                f"[{self.code}] L1={d.max_marginal_l1_err:.4f} | MaxIV={d.max_iv_err * 1e4:.1f} bp | "
                f"RMSE={d.rmse_iv_err * 1e4:.1f} bp | params={self.get_fitted_params()}"
            )
        return self._build_result(elapsed, history, snapshots)

    def get_fitted_params(self) -> Dict[str, float]:
        bp = self.fitted_bergomi
        return {
            "xi0": float(bp.xi0),
            "eta": float(bp.eta),
            "k": float(bp.k),
            "rho": float(bp.rho),
        }


class RoughBergomiCalibrator(_BaseMCParametricCalibrator):
    """
    Calibration paramétrique de Rough Bergomi (Bayer, Friz & Gatheral, 2016)
    sur ``theta = (xi0, eta, H, rho)`` par Cholesky Volterra exact et nombres aléatoires communs (CRN).
    """

    code = "RBERGOMI"
    name = "Rough Bergomi (Paramétrique)"

    def __init__(
        self,
        params: PriorModelParams,
        s_grid: np.ndarray,
        a_grid: np.ndarray,
        target_marginals: np.ndarray,
        *,
        opt_paths: int = 16_000,
        eval_paths: int = 40_000,
        n_steps_per_period: int = 30,
        **kwargs,
    ):
        super().__init__(
            params,
            s_grid,
            a_grid,
            target_marginals,
            opt_paths=opt_paths,
            eval_paths=eval_paths,
            n_steps_per_period=n_steps_per_period,
            **kwargs,
        )

        total_steps = self.N * self.n_steps_per_period
        rng = np.random.default_rng(self.seed)
        half = self.opt_paths // 2
        zj_h = rng.standard_normal((2 * total_steps, half))
        zp_h = rng.standard_normal((total_steps, half))
        self._z_joint = np.concatenate([zj_h, -zj_h], axis=1)
        self._z_perp = np.concatenate([zp_h, -zp_h], axis=1)

        if isinstance(params, RoughBergomiParams):
            self._prior_rbergomi = params
        else:
            self._prior_rbergomi = RoughBergomiParams(
                S0=params.S0, xi0=params.a0**2, eta=1.80, H=0.10, rho=-0.70, maturities=params.maturities
            )
        self.fitted_rbergomi: RoughBergomiParams = self._prior_rbergomi
        self._bounds = (
            np.array([1e-4, 0.05, 0.02, -0.98]),
            np.array([1.50, 5.00, 0.48, 0.98]),
        )

        self._prior_S_paths, _ = simulate_rbergomi_paths(
            self._prior_rbergomi,
            n_paths=self.eval_paths,
            n_steps_per_period=self.n_steps_per_period,
            seed=self.seed + 1,
        )
        self.S_paths = self._prior_S_paths.copy()

    def _theta_to_params(self, x: np.ndarray) -> RoughBergomiParams:
        return RoughBergomiParams(
            S0=self.params.S0,
            xi0=float(x[0]),
            eta=float(x[1]),
            H=float(x[2]),
            rho=float(x[3]),
            maturities=self.maturities,
        )

    def _simulate_crn(self, rp: RoughBergomiParams) -> np.ndarray:
        S_p, _ = simulate_rbergomi_paths(
            rp,
            n_paths=self._z_joint.shape[1],
            n_steps_per_period=self.n_steps_per_period,
            z_joint=self._z_joint,
            z_perp=self._z_perp,
        )
        return S_p

    def _residuals(self, x: np.ndarray) -> np.ndarray:
        rp = self._theta_to_params(x)
        S_p = self._simulate_crn(rp)
        res = []
        for m in range(self.N):
            c_mod = np.mean(np.maximum(S_p[m + 1][:, None] - self.calib_strikes[None, :], 0.0), axis=0)
            res.append((c_mod - self._target_calls_by_m[m]) / self._vega_by_m[m])
        return np.concatenate(res)

    def iterate(self) -> None:
        rp = self.fitted_rbergomi
        x0 = np.array([rp.xi0, rp.eta, rp.H, rp.rho], dtype=float)
        res = least_squares(self._residuals, x0, bounds=self._bounds, max_nfev=10, diff_step=2e-3)
        self.fitted_rbergomi = self._theta_to_params(res.x)
        self.S_paths = self._simulate_crn(self.fitted_rbergomi)
        self.n_iter += 1
        self._converged = bool(res.status > 0 and self.compute_max_iv_err() < self.iv_tol)

    def finalize(self) -> None:
        self.S_paths, _ = simulate_rbergomi_paths(
            self.fitted_rbergomi,
            n_paths=self.eval_paths,
            n_steps_per_period=self.n_steps_per_period,
            seed=self.seed + 1,
        )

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
            snapshots[0] = self.get_induced_density(-1).copy()

        history: List[CalibrationDiagnostics] = []
        t0 = time.perf_counter()

        atm_v = float(np.nanmedian(self.target_ivs()) ** 2)
        if not np.isfinite(atm_v) or atm_v <= 0.0:
            atm_v = self.params.a0**2
        seeds = [
            np.clip([atm_v, 1.80, 0.10, -0.65], *self._bounds),
            np.clip([atm_v, 2.60, 0.07, -0.85], *self._bounds),
            np.clip([atm_v, 2.20, 0.15, 0.00], *self._bounds),
        ]
        x0 = min(seeds, key=lambda s: float(np.sum(self._residuals(s) ** 2)))

        best_cost = float("inf")

        def tracked_res(x: np.ndarray) -> np.ndarray:
            nonlocal best_cost
            r = self._residuals(x)
            c = 0.5 * float(np.sum(r**2))
            if c < best_cost * (1.0 - 1e-4) and len(history) < max_iters:
                best_cost = c
                self.fitted_rbergomi = self._theta_to_params(x)
                self.S_paths = self._simulate_crn(self.fitted_rbergomi)
                self.n_iter = len(history) + 1
                history.append(self.compute_diagnostics())
                if self.n_iter in snap_set:
                    snapshots[self.n_iter] = self.get_induced_density(-1).copy()
            return r

        res = least_squares(
            tracked_res,
            x0,
            bounds=self._bounds,
            max_nfev=max(4 * max_iters, 36),
            diff_step=3e-3,
            ftol=1e-6,
            xtol=1e-6,
        )
        self.fitted_rbergomi = self._theta_to_params(res.x)
        self._converged = bool(res.status > 0)
        self.finalize()
        if not history:
            self.n_iter = 1
            history.append(self.compute_diagnostics())
        else:
            self.n_iter = len(history)
            history[-1] = self.compute_diagnostics()

        elapsed = time.perf_counter() - t0
        if verbose:
            d = history[-1]
            print(
                f"[{self.code}] L1={d.max_marginal_l1_err:.4f} | MaxIV={d.max_iv_err * 1e4:.1f} bp | "
                f"RMSE={d.rmse_iv_err * 1e4:.1f} bp | params={self.get_fitted_params()}"
            )
        return self._build_result(elapsed, history, snapshots)

    def get_fitted_params(self) -> Dict[str, float]:
        rp = self.fitted_rbergomi
        return {
            "xi0": float(rp.xi0),
            "eta": float(rp.eta),
            "H": float(rp.H),
            "rho": float(rp.rho),
        }
