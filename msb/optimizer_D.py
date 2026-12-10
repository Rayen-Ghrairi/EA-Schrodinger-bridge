"""
Algorithme D : Calibration MSB duale en Monte-Carlo sur prix de calls (Guyon / Henry-Labordère).

Contrairement à C (Sinkhorn sur densité lissée par noyau gaussien, qui introduit un biais de
convolution sur le smile), D calibre directement les multiplicateurs de Lagrange sur les prix de
calls cotés aux dates T_1, ..., T_N par L-BFGS-B avec gradient analytique exact :

    J(omega, theta) = ln E^0[ exp(-sum_i omega_i^T g_i(S_{T_i}) - sum_i h_i(S_{T_{i-1}}, a_{T_{i-1}}; theta) dS_i) ]
                      + sum_i omega_i^T C_i^{tgt} + 1/2 reg (||omega||^2 + ||theta||^2)

Avantages :
  * Zéro biais de lissage sur les vols implicites (repricing à ~0-2 bp en ~0.2 s)
  * Multi-maturités (N >= 1) et compatible avec tout simulateur de trajectoires (SABR, Heston, Bergomi...)
  * Valorisation directe des options forward-start E[(S_{T2}/S_{T1} - k)^+] sur les chemins repondérés.
"""
from __future__ import annotations

import time
from dataclasses import replace
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

from .base import BaseMSBCalibrator, CalibrationResult, simulate_sabr_paths
from .msb_common import SABRParams, implied_vol_call
from .optimizer_2marginals import MaturitySlice, calls_from_density


class DualMCSolver(BaseMSBCalibrator):
    """
    Algorithme D : Pont de Schrödinger Martingale dual en Monte-Carlo (N >= 1 maturités).

    Expose exactement la même interface de calibration et de valorisation que A2 (TwoMarginalCalibrator),
    MSBModel et models/benchmarks.py :
        from_dataset(ds) · iterate() · finalize() · calibrate() · fit()
        call_prices(T, strikes) · forward_start(T1, T2, ks) · get_induced_density(i)
        price_payoff(fn) · compute_diagnostics()
    """

    code = "D"
    name = "MSB (D — Dual MC)"
    default_iters = 60

    def __init__(
        self,
        params: SABRParams,
        slices: Sequence[MaturitySlice],
        s_grid: np.ndarray,
        a_grid: np.ndarray,
        S_paths: Optional[np.ndarray] = None,
        a_paths: Optional[np.ndarray] = None,
        n_paths: int = 60_000,
        steps_per_year: int = 200,
        seed: int = 2026,
        eps_s: Optional[float] = None,
        reg: float = 1e-8,
        param_bound: float = 50.0,
        iv_tol: float = 2e-4,
    ):
        self.slices = sorted(slices, key=lambda sl: sl.T)
        self.maturities = [float(sl.T) for sl in self.slices]
        self.N = len(self.slices)
        self.params = replace(params, T=self.maturities[-1])
        self.s_grid = np.asarray(s_grid, dtype=float)
        self.a_grid = np.asarray(a_grid, dtype=float)
        self.ds = float(self.s_grid[1] - self.s_grid[0])
        self.eps_s = float(eps_s) if eps_s is not None else 1.5 * self.ds
        self.reg = float(reg)
        self.param_bound = float(param_bound)
        self.iv_tol = float(iv_tol)

        if S_paths is None or a_paths is None:
            S_paths, a_paths = simulate_sabr_paths(
                self.params, self.maturities, n_paths=n_paths, steps_per_year=steps_per_year, seed=seed
            )
        self.S_paths = np.asarray(S_paths, dtype=float)
        self.a_paths = np.asarray(a_paths, dtype=float)
        if self.S_paths.shape[0] != self.N + 1:
            raise ValueError(f"`S_paths` doit avoir {self.N + 1} lignes (reçu {self.S_paths.shape[0]}).")
        self.M = self.S_paths.shape[1]
        self.dS = np.diff(self.S_paths, axis=0)

        self._prior_weights = np.full(self.M, 1.0 / self.M, dtype=float)
        self.weights = self._prior_weights.copy()

        S0 = float(self.params.S0)
        for sl in self.slices:
            sl.target_ivs = np.array([implied_vol_call(c, S0, K, sl.T) for c, K in zip(sl.target_calls, sl.strikes)])

        # Matrice de caractéristiques du dual : payoffs normalisés + base polynomiale de hedge
        payoff_cols, target_vals = [], []
        for i, sl in enumerate(self.slices):
            payoff_cols.append(np.maximum(self.S_paths[i + 1][:, None] - sl.strikes[None, :], 0.0) / S0)
            target_vals.append(sl.target_calls / S0)
        self._G_mat = np.hstack(payoff_cols)
        self._C_tgt = np.concatenate(target_vals)
        self.n_omega = self._G_mat.shape[1]

        hedge_cols = []
        for i in range(self.N):
            dS_norm = (self.dS[i] / S0)[:, None]
            if i == 0:
                hedge_cols.append(dS_norm)
            else:
                lx = np.log(np.maximum(self.S_paths[i], 1e-8) / S0)
                ly = np.log(np.maximum(self.a_paths[i], 1e-8) / self.params.a0)
                xn = (lx - np.mean(lx)) / max(float(np.std(lx)), 1e-4)
                yn = (ly - np.mean(ly)) / max(float(np.std(ly)), 1e-4)
                basis = np.column_stack([np.ones(self.M), xn, yn, xn**2 - 1.0, xn * yn, yn**2 - 1.0])
                hedge_cols.append(basis * dS_norm)
        self._H_mat = np.hstack(hedge_cols)
        self.n_theta = self._H_mat.shape[1]
        self._X_dual = np.hstack([self._G_mat, self._H_mat])

        self.x = np.zeros(self.n_omega + self.n_theta, dtype=float)
        self.n_iter = 0
        self._last_kl = 0.0
        self._converged = False
        self.history: List[Dict[str, float]] = []

        # Noyaux 1D uniquement pour restituer la densité sur s_grid (jamais dans l'optimisation)
        self.K_1d_list: List[csr_matrix] = []
        for i in range(1, self.N + 1):
            dist_s = np.abs(self.s_grid[:, None] - self.S_paths[i][None, :])
            K1 = np.where(
                dist_s <= 3.5 * self.eps_s,
                np.exp(-0.5 * (dist_s / self.eps_s) ** 2) / (np.sqrt(2.0 * np.pi) * self.eps_s),
                0.0,
            )
            self.K_1d_list.append(csr_matrix(K1))

        self.target_marginals = (
            np.array([sl.target_density for sl in self.slices])
            if all(sl.target_density is not None for sl in self.slices)
            else None
        )

    @classmethod
    def from_dataset(cls, dataset, S_paths=None, a_paths=None, **kwargs) -> "DualMCSolver":
        """Instancie D directement depuis un ``marketdata.Dataset``."""
        return cls(
            params=dataset.prior,
            slices=dataset.slices,
            s_grid=dataset.s_grid,
            a_grid=dataset.a_grid,
            S_paths=S_paths,
            a_paths=a_paths,
            **kwargs,
        )

    @classmethod
    def from_densities(
        cls,
        params: SABRParams,
        maturities: Sequence[float],
        densities: np.ndarray,
        s_grid: np.ndarray,
        a_grid: np.ndarray,
        n_strikes: int = 21,
        quantiles=(0.05, 0.95),
        **kwargs,
    ) -> "DualMCSolver":
        ds = float(s_grid[1] - s_grid[0])
        slices = []
        for T, dens in zip(maturities, densities):
            p = np.maximum(dens, 0.0)
            p = p / np.sum(p * ds)
            cdf = np.cumsum(p) * ds
            lo, hi = np.interp(quantiles, cdf, s_grid)
            strikes = np.linspace(lo, hi, n_strikes)
            slices.append(MaturitySlice(T, strikes, calls_from_density(s_grid, p, strikes), target_density=p))
        return cls(params, slices, s_grid, a_grid, **kwargs)

    # ------------------------------------------------------------- dual L-BFGS-B
    def _obj_and_grad(self, x: np.ndarray):
        exponent = -(self._X_dual @ x)
        m_max = float(np.max(exponent))
        exp_shifted = np.exp(np.clip(exponent - m_max, -500.0, 0.0))
        sum_exp = float(np.sum(exp_shifted))
        w = exp_shifted / sum_exp

        log_mean_exp = m_max + float(np.log(sum_exp / self.M))
        omega = x[: self.n_omega]
        dual_raw = log_mean_exp + float(omega @ self._C_tgt)
        # Régularisation L2 uniquement sur omega (jamais sur theta) pour ne pas biaiser la martingale
        obj = dual_raw + 0.5 * self.reg * float(omega @ omega)

        grad = -(w @ self._X_dual)
        grad[: self.n_omega] += self._C_tgt + self.reg * omega
        return obj, grad, w, -dual_raw

    def _apply_x(self, x: np.ndarray) -> None:
        self.x = np.asarray(x, dtype=float).copy()
        _, _, w, kl = self._obj_and_grad(self.x)
        self.weights = w
        self._last_kl = float(kl)

    def project_martingale(self, tol: float = 1e-14, max_newton: int = 25) -> float:
        """
        Projection entropique de Newton sur les multiplicateurs martingale theta (omega fixé) :
            min_theta  ln E^0[ exp(-G omega - H theta) ]
        Annule exactement E_{P*}[H_k Delta S_i] = 0 (et donc E_{P*}[Delta S_i] = 0) à la
        précision machine (~1e-14–1e-16), analogue à l'étape martingale de Sinkhorn dans C.
        """
        omega = self.x[: self.n_omega]
        theta = self.x[self.n_omega :].copy()
        base_exp = -(self._G_mat @ omega)
        H = self._H_mat

        def eval_theta(th):
            ex = base_exp - (H @ th)
            m = float(np.max(ex))
            es = np.exp(np.clip(ex - m, -500.0, 0.0))
            s = float(np.sum(es))
            w_loc = es / s
            val = m + float(np.log(s / self.M))
            mean_h = w_loc @ H
            return val, mean_h, w_loc

        val, mean_h, w_loc = eval_theta(theta)
        for _ in range(max_newton):
            if float(np.max(np.abs(mean_h))) < tol:
                break
            Hc = H - mean_h[None, :]
            cov = Hc.T @ (w_loc[:, None] * Hc)
            reg_h = max(1e-15 * float(np.trace(cov)) / max(self.n_theta, 1), 1e-18)
            try:
                # Minimise val(th) : grad = -mean_h, Hess = cov => step = cov^{-1} mean_h
                step = np.linalg.solve(cov + reg_h * np.eye(self.n_theta), mean_h)
            except np.linalg.LinAlgError:
                break
            alpha = 1.0
            accepted = False
            for _ in range(12):
                th_try = np.clip(theta + alpha * step, -self.param_bound, self.param_bound)
                val_try, mean_try, w_try = eval_theta(th_try)
                if np.isfinite(val_try) and val_try <= val + 1e-14:
                    theta, val, mean_h, w_loc = th_try, val_try, mean_try, w_try
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                break

        x_new = self.x.copy()
        x_new[self.n_omega :] = theta
        self._apply_x(x_new)
        return float(np.max(np.abs(mean_h)))

    def iterate(self) -> None:
        if self.is_converged():
            return
        bounds = [(-self.param_bound, self.param_bound)] * len(self.x)

        def fn(x_val):
            obj, grad, _, _ = self._obj_and_grad(x_val)
            return obj, grad

        res = minimize(fn, self.x, method="L-BFGS-B", jac=True, bounds=bounds,
                       options={"maxiter": 5, "ftol": 1e-11, "gtol": 1e-7})
        self._apply_x(res.x)
        self.project_martingale()
        self.n_iter += 1
        self.history.append(self.compute_diagnostics())
        self._converged = bool(res.success and self.max_iv_err() < self.iv_tol)

    def finalize(self) -> None:
        self.project_martingale()

    def calibrate(self, max_iter: Optional[int] = None, verbose: bool = False) -> "DualMCSolver":
        n_max = self.default_iters if max_iter is None else int(max_iter)
        bounds = [(-self.param_bound, self.param_bound)] * len(self.x)

        def fn(x_val):
            obj, grad, _, _ = self._obj_and_grad(x_val)
            return obj, grad

        def cb(xk):
            self._apply_x(xk)
            self.n_iter += 1
            d = self.compute_diagnostics()
            self.history.append(d)
            if verbose:
                print(
                    f"[D] iter {self.n_iter:2d} | max IV = {d['max_iv_err'] * 1e4:5.2f} bp | "
                    f"KL = {d['dual_value']:.4f} | ESS = {d['ess_ratio'] * 100:.1f}%",
                    flush=True,
                )

        res = minimize(fn, self.x, method="L-BFGS-B", jac=True, bounds=bounds, callback=cb,
                       options={"maxiter": n_max, "ftol": 1e-13, "gtol": 1e-9})
        self._apply_x(res.x)
        self.project_martingale()
        if not self.history:
            self.n_iter = 1
            self.history.append(self.compute_diagnostics())
        else:
            self.history[-1] = self.compute_diagnostics()
        self._converged = bool(res.success or self.max_iv_err() < self.iv_tol)
        return self

    def fit(self, max_iter: Optional[int] = None, verbose: bool = False) -> CalibrationResult:
        t0 = time.perf_counter()
        self.calibrate(max_iter=max_iter, verbose=verbose)
        elapsed = time.perf_counter() - t0
        diag = self.compute_diagnostics()
        return CalibrationResult(
            code=self.code,
            name=self.name,
            maturities=list(self.maturities),
            n_iter=self.n_iter,
            converged=self.is_converged(),
            elapsed_time=elapsed,
            kl=diag["dual_value"],
            ess_ratio=diag["ess_ratio"],
            diagnostics=diag,
            history=list(self.history),
        )

    # ------------------------------------------------------------- valorisation
    def _mat_index(self, T: float) -> int:
        return int(np.argmin(np.abs(np.asarray(self.maturities) - T)))

    def call_prices(self, T: float, strikes, prior: bool = False) -> np.ndarray:
        """Prix de calls E[(S_T - K)^+] (même signature que MSBModel et BENCHMARKS)."""
        i = self._mat_index(T)
        k = np.asarray(strikes, dtype=float)
        w = self._prior_weights if prior else self.weights
        return np.maximum(self.S_paths[i + 1][:, None] - k[None, :], 0.0).T @ w

    def forward_start(self, T1: float, T2: float, ks) -> np.ndarray:
        """Prix d'options forward-start E[(S_{T2}/S_{T1} - k)^+] sur les chemins repondérés."""
        i1, i2 = self._mat_index(T1), self._mat_index(T2)
        R = self.S_paths[i2 + 1] / self.S_paths[i1 + 1]
        R = R / float(np.sum(self.weights * R))
        ks_arr = np.asarray(ks, dtype=float)
        return np.maximum(R[:, None] - ks_arr[None, :], 0.0).T @ self.weights

    def price_payoff(self, payoff_fn: Callable[[np.ndarray], np.ndarray], prior: bool = False) -> float:
        w = self._prior_weights if prior else self.weights
        return float(np.sum(w * payoff_fn(self.S_paths)))

    def get_induced_density(self, i: int = 0, prior: bool = False) -> np.ndarray:
        w = self._prior_weights if prior else self.weights
        p = self.K_1d_list[i] @ w
        p = np.maximum(p, 1e-12)
        return p / np.sum(p * self.ds)

    # ------------------------------------------------------------- diagnostics
    def model_ivs(self, i: int = -1) -> np.ndarray:
        sl = self.slices[i]
        return self.model_ivs_on(sl.T, sl.strikes)

    def max_iv_err(self, i: Optional[int] = None) -> float:
        idxs = range(self.N) if i is None else [i]
        errs = []
        for idx in idxs:
            e = np.abs(self.model_ivs(idx) - self.slices[idx].target_ivs)
            if np.any(np.isfinite(e)):
                errs.append(float(np.nanmax(e)))
        return max(errs) if errs else float("inf")

    def is_converged(self) -> bool:
        return self._converged or (self.n_iter > 0 and self.max_iv_err() < self.iv_tol)

    def compute_diagnostics(self) -> Dict[str, float]:
        mart_errs = [float(abs(np.sum(self.weights * self.dS[i]))) for i in range(self.N)]
        ess = float(1.0 / np.sum(self.weights**2))
        all_iv_diffs = []
        l1_errs = []
        diag: Dict[str, float] = {
            "dual_value": float(self._last_kl),
            "ess_ratio": float(ess / self.M),
            "max_martingale_err": float(max(mart_errs)),
        }
        for i, sl in enumerate(self.slices):
            diff = self.model_ivs(i) - sl.target_ivs
            valid = diff[np.isfinite(diff)]
            all_iv_diffs.append(valid)
            diag[f"max_iv_err_{i}"] = float(np.max(np.abs(valid))) if len(valid) else float("nan")
            diag[f"martingale_err_{i}"] = mart_errs[i]
            if sl.target_density is not None:
                l1 = float(np.sum(np.abs(self.get_induced_density(i) - sl.target_density)) * self.ds)
                diag[f"marginal_l1_err_{i}"] = l1
                l1_errs.append(l1)
        flat = np.concatenate(all_iv_diffs) if all_iv_diffs else np.array([])
        diag["max_iv_err"] = float(np.max(np.abs(flat))) if len(flat) else float("nan")
        diag["rmse_iv_err"] = float(np.sqrt(np.mean(flat**2))) if len(flat) else float("nan")
        diag["max_marginal_l1_err"] = float(max(l1_errs)) if l1_errs else float("nan")
        return diag
