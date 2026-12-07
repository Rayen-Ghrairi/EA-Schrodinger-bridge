"""Calibration paramétrique du modèle de Heston par méthode de Fourier-cosinus (COS) exacte."""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import norm

from msb.models.base import PriorModelParams
from msb.models.heston import HestonParams, _cos_expansion_coeffs, heston_call_prices, heston_density
from msb.models.targets import default_eval_strikes
from msb.solvers.base import BaseMSBSolver
from msb.types import CalibrationDiagnostics, CalibrationResult
from msb.utils.black_scholes import call_prices_from_density, implied_vol_curve


class HestonCalibrator(BaseMSBSolver):
    """
    Calibration paramétrique du modèle de Heston sur ``theta = (v0, kappa, theta_var, xi, rho)``
    par moindres carrés non-linéaires (supporte ``N >= 1`` échéances simultanées).

    Évalue les prix d'options et les densités marginales de façon quasi-analytique par la méthode COS
    de Fang & Oosterlee (2008) sur la fonction caractéristique stable d'Albrecher et al. (2007).
    """

    code = "HESTON"
    name = "Heston (Paramétrique)"
    category = "parametric"
    default_iters = 30

    def __init__(
        self,
        params: PriorModelParams,
        s_grid: np.ndarray,
        a_grid: np.ndarray,
        target_marginals: np.ndarray,
        *,
        eval_strikes: Optional[np.ndarray] = None,
        calib_strikes: Optional[np.ndarray] = None,
        n_cos: int = 1024,
        iv_tol: float = 1e-4,
    ):
        if target_marginals is None:
            raise ValueError("`target_marginals` est requis pour `HestonCalibrator`.")

        super().__init__(
            params=params,
            s_grid=s_grid,
            a_grid=a_grid,
            target_marginals=target_marginals,
            eval_strikes=eval_strikes,
        )

        self.n_cos = int(n_cos)
        self.iv_tol = float(iv_tol)
        self.calib_strikes = (
            default_eval_strikes(self.s_grid, self.target_marginals[-1], n_strikes=21)
            if calib_strikes is None
            else np.asarray(calib_strikes, dtype=float)
        )

        self._target_calls_by_m = []
        self._vega_by_m = []
        for m in range(self.N):
            T_m = self.maturities[m]
            c_m = call_prices_from_density(self.s_grid, self.target_marginals[m], self.calib_strikes)
            ivs_m = implied_vol_curve(c_m, self.params.S0, self.calib_strikes, T_m)
            sig = np.where(np.isfinite(ivs_m) & (ivs_m > 1e-4), ivs_m, 0.20)
            d1 = (np.log(self.params.S0 / self.calib_strikes) + 0.5 * sig**2 * T_m) / (sig * np.sqrt(T_m))
            vega_m = np.maximum(self.params.S0 * norm.pdf(d1) * np.sqrt(T_m), 1e-3 * self.params.S0)
            self._target_calls_by_m.append(c_m)
            self._vega_by_m.append(vega_m)

        if isinstance(params, HestonParams):
            self._prior_heston = params
        else:
            v_init = params.a0**2
            self._prior_heston = HestonParams(
                S0=params.S0,
                v0=v_init,
                kappa=2.0,
                theta=v_init,
                xi=0.50,
                rho=-0.50,
                maturities=params.maturities,
            )

        self.fitted_heston: HestonParams = self._prior_heston
        # Bornes : (v0, kappa, theta_var, xi, rho)
        self._bounds = (
            np.array([1e-4, 0.05, 1e-4, 0.01, -0.98]),
            np.array([1.50, 15.0, 1.50, 3.50, 0.98]),
        )
        self._converged = False

    def _theta_to_params(self, x: np.ndarray) -> HestonParams:
        return HestonParams(
            S0=self.params.S0,
            v0=float(x[0]),
            kappa=float(x[1]),
            theta=float(x[2]),
            xi=float(x[3]),
            rho=float(x[4]),
            maturities=self.maturities,
        )

    def _residuals(self, x: np.ndarray) -> np.ndarray:
        hp = self._theta_to_params(x)
        res = []
        for m, T_m in enumerate(self.maturities):
            c_mod = heston_call_prices(hp, self.calib_strikes, T=T_m, n_cos=self.n_cos)
            res.append((c_mod - self._target_calls_by_m[m]) / self._vega_by_m[m])
        return np.concatenate(res)

    def iterate(self) -> None:
        hp = self.fitted_heston
        x0 = np.array([hp.v0, hp.kappa, hp.theta, hp.xi, hp.rho], dtype=float)
        res = least_squares(self._residuals, x0, bounds=self._bounds, max_nfev=12)
        self.fitted_heston = self._theta_to_params(res.x)
        self.n_iter += 1
        self._converged = bool(res.status > 0 and self.compute_max_iv_err() < self.iv_tol)

    def finalize(self) -> None:
        pass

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

        # Choix du meilleur point de départ parmi 3 régimes typiques (modéré, fort skew, forte convexité)
        atm_v = float(np.nanmedian(self.target_ivs()) ** 2)
        if not np.isfinite(atm_v) or atm_v <= 0.0:
            atm_v = self.params.a0**2
        seeds = [
            np.clip([atm_v, 2.0, atm_v, 0.60, -0.55], *self._bounds),
            np.clip([atm_v, 4.0, atm_v * 1.2, 1.40, -0.80], *self._bounds),
            np.clip([atm_v * 0.7, 3.0, atm_v * 1.3, 1.80, 0.00], *self._bounds),
        ]
        x0 = min(seeds, key=lambda s: float(np.sum(self._residuals(s) ** 2)))

        best_cost = float("inf")

        def tracked_res(x: np.ndarray) -> np.ndarray:
            nonlocal best_cost
            r = self._residuals(x)
            c = 0.5 * float(np.sum(r**2))
            if c < best_cost * (1.0 - 1e-4) and len(history) < max_iters:
                best_cost = c
                self.fitted_heston = self._theta_to_params(x)
                self.n_iter = len(history) + 1
                history.append(self.compute_diagnostics())
                if self.n_iter in snap_set:
                    snapshots[self.n_iter] = self.get_induced_density(-1).copy()
            return r

        res = least_squares(
            tracked_res,
            x0,
            bounds=self._bounds,
            max_nfev=max(6 * max_iters, 50),
            ftol=1e-8,
            xtol=1e-8,
        )
        self.fitted_heston = self._theta_to_params(res.x)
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

    def is_converged(self) -> bool:
        return self._converged or (self.n_iter > 0 and self.compute_max_iv_err() < self.iv_tol)

    def get_fitted_params(self) -> Dict[str, float]:
        hp = self.fitted_heston
        return {
            "v0": float(hp.v0),
            "kappa": float(hp.kappa),
            "theta": float(hp.theta),
            "xi": float(hp.xi),
            "rho": float(hp.rho),
        }

    def get_induced_density(self, maturity_idx: int = 0) -> np.ndarray:
        m = self._resolve_maturity_idx(maturity_idx)
        return heston_density(self.fitted_heston, self.s_grid, T=self.maturities[m], n_cos=self.n_cos)

    def get_prior_density(self, maturity_idx: int = 0) -> np.ndarray:
        m = self._resolve_maturity_idx(maturity_idx)
        return heston_density(self._prior_heston, self.s_grid, T=self.maturities[m], n_cos=self.n_cos)

    def price_payoff(self, payoff_fn: Callable[[np.ndarray], np.ndarray], prior: bool = False) -> float:
        hp = self._prior_heston if prior else self.fitted_heston
        if self.N == 1:
            dens = heston_density(hp, self.s_grid, T=self.params.T, n_cos=self.n_cos)
            pseudo = np.vstack([np.full(self.Ns, self.params.S0), self.s_grid])
            return float(np.sum(dens * payoff_fn(pseudo) * self.ds))
        S_mc, _ = hp.simulate_paths(n_paths=40_000, n_steps_per_period=40, seed=2026)
        return float(np.mean(payoff_fn(S_mc)))

    def call_prices(
        self,
        strikes: Optional[np.ndarray] = None,
        maturity_idx: int = -1,
        prior: bool = False,
    ) -> np.ndarray:
        m = self._resolve_maturity_idx(maturity_idx)
        k = self.eval_strikes if strikes is None else np.asarray(strikes, dtype=float)
        hp = self._prior_heston if prior else self.fitted_heston
        return heston_call_prices(hp, k, T=self.maturities[m], n_cos=self.n_cos)

    def hedge_ratio(self, maturity_idx: int = 0) -> np.ndarray:
        self._resolve_maturity_idx(maturity_idx)
        return np.zeros((self.Ns, self.Na), dtype=float)

    def _cos_martingale_err(self) -> float:
        errs = []
        for T_m in self.maturities:
            a, b, omega, F_k = _cos_expansion_coeffs(self.fitted_heston, T_m, n_cos=self.n_cos)
            cos_b = np.cos(omega * (b - a))
            sin_b = np.sin(omega * (b - a))
            chi_ab = (np.exp(b) * (cos_b + omega * sin_b) - np.exp(a)) / (1.0 + omega**2)
            mean_s = self.params.S0 * float(chi_ab @ F_k)
            errs.append(abs(mean_s - self.params.S0))
        return float(max(errs))

    def compute_diagnostics(self) -> CalibrationDiagnostics:
        return CalibrationDiagnostics(
            n_iter=self.n_iter,
            max_marginal_l1_err=self.compute_marginal_l1_err(),
            max_martingale_err=self._cos_martingale_err(),
            martingale_metric="terminal_mean_cos",
            max_iv_err=self.compute_max_iv_err(self.eval_strikes, maturity_idx=-1),
            dual_value=float("nan"),
            ess_ratio=float("nan"),
            rmse_iv_err=self.compute_rmse_iv_err(self.eval_strikes, maturity_idx=-1),
        )
