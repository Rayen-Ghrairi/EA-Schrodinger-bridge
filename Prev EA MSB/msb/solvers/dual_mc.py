"""Algorithme D : Calibration MSB duale en Monte-Carlo sur prix de calls (approche Guyon / Henry-Labordère)."""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

from msb.models.base import PriorModelParams
from msb.models.targets import MarketData, default_eval_strikes
from msb.solvers.base import BaseMSBSolver
from msb.types import CalibrationDiagnostics, CalibrationResult
from msb.utils.black_scholes import call_prices_from_density, implied_vol_curve


class DualMCSolver(BaseMSBSolver):
    """
    Algorithme D : Calibration MSB duale sur trajectoires Monte-Carlo par matching direct
    des prix de calls (méthode de J. Guyon & P. Henry-Labordère, sans biais de lissage par noyau).

    Maximise la fonction duale concave sans contrainte (équivalente à minimiser l'entropie KL) :
        ``J(omega, theta) = ln E^0[ exp(-sum_i omega_i^T g_i(S_{t_{i+1}}) - sum_i h_i(S_{t_i}, a_{t_i}; theta) dS_i) ]``
        ``                  + sum_i omega_i^T C_i^{tgt} + 1/2 reg (||omega||^2 + ||theta||^2)``

    où :
        - ``g_{i,a}(S) = (S - K_a)^+ / S0`` sont les payoffs de calls normalisés (aucun noyau gaussien),
        - ``h_i(s, a; theta)`` est paramétré sur une base polynomiale centrée-réduite en ``(ln S, ln a)``
          (un scalaire à ``t_0``, 6 fonctions de base à chaque date ``t_i``, ``i >= 1``).

    L'optimisation par ``L-BFGS-B`` avec gradient analytique exact converge en quelques dizaines de
    millisecondes et supprime totalement la translation vers le bas du smile observée dans ``MSB-C``.
    Compatible avec ``N >= 1`` maturités et tout prior ``PriorModelParams`` (SABR, Heston, Bergomi, rBergomi).
    """

    code = "D"
    name = "D — Dual MC (Guyon)"
    category = "msb"
    default_iters = 60

    def __init__(
        self,
        params: PriorModelParams,
        s_grid: np.ndarray,
        a_grid: np.ndarray,
        target_marginals: np.ndarray,
        *,
        eval_strikes: Optional[np.ndarray] = None,
        calib_strikes: Optional[np.ndarray] = None,
        S_paths: Optional[np.ndarray] = None,
        a_paths: Optional[np.ndarray] = None,
        n_paths: int = 60_000,
        n_steps_per_period: int = 50,
        seed: int = 2026,
        eps_s: Optional[float] = None,
        reg: float = 1e-8,
        param_bound: float = 50.0,
        iv_tol: float = 1e-4,
    ):
        if target_marginals is None:
            raise ValueError("`target_marginals` est requis pour `DualMCSolver`.")

        super().__init__(
            params=params,
            s_grid=s_grid,
            a_grid=a_grid,
            target_marginals=target_marginals,
            eval_strikes=eval_strikes,
        )

        if S_paths is None or a_paths is None:
            S_paths, a_paths = params.simulate_paths(
                n_paths=n_paths, n_steps_per_period=n_steps_per_period, seed=seed
            )
        self.S_paths = np.asarray(S_paths, dtype=float)
        self.a_paths = np.asarray(a_paths, dtype=float)
        if self.S_paths.shape != self.a_paths.shape:
            raise ValueError("`S_paths` et `a_paths` doivent avoir exactement la même forme `(N + 1, M)`.")
        if self.S_paths.shape[0] != self.N + 1:
            raise ValueError(
                f"`S_paths` a {self.S_paths.shape[0]} dates mais `params.N + 1 = {self.N + 1}` est attendu."
            )

        self.M: int = self.S_paths.shape[1]
        self.eps_s: float = float(eps_s) if eps_s is not None else 1.5 * self.ds
        self.reg: float = float(reg)
        self.param_bound: float = float(param_bound)
        self.iv_tol: float = float(iv_tol)

        self.calib_strikes = (
            default_eval_strikes(self.s_grid, self.target_marginals[-1], n_strikes=19)
            if calib_strikes is None
            else np.asarray(calib_strikes, dtype=float)
        )
        self.n_strikes = len(self.calib_strikes)

        self.dS = np.diff(self.S_paths, axis=0)
        self._prior_weights = np.full(self.M, 1.0 / self.M, dtype=float)
        self.weights = self._prior_weights.copy()

        # Construction de la matrice de caractéristiques du dual : X_dual de forme (M, n_omega + n_theta)
        S0 = self.params.S0
        payoff_cols = []
        target_vals = []
        for i in range(self.N):
            g_i = np.maximum(self.S_paths[i + 1][:, None] - self.calib_strikes[None, :], 0.0) / S0
            c_i = call_prices_from_density(self.s_grid, self.target_marginals[i], self.calib_strikes) / S0
            payoff_cols.append(g_i)
            target_vals.append(c_i)

        self._G_mat = np.hstack(payoff_cols)          # (M, N * n_strikes)
        self._C_tgt = np.concatenate(target_vals)     # (N * n_strikes,)
        self.n_omega = self._G_mat.shape[1]

        # Base polynomiale pour le hedge dynamique h_i(S_i, a_i) * dS_i / S0
        hedge_cols = []
        self._hedge_scalers: List[Optional[tuple]] = []
        for i in range(self.N):
            dS_norm = (self.dS[i] / S0)[:, None]
            if i == 0:
                hedge_cols.append(dS_norm)
                self._hedge_scalers.append(None)
            else:
                lx = np.log(np.maximum(self.S_paths[i], 1e-8) / S0)
                ly = np.log(np.maximum(self.a_paths[i], 1e-8) / self.params.a0)
                mx, sx = float(np.mean(lx)), max(float(np.std(lx)), 1e-4)
                my, sy = float(np.mean(ly)), max(float(np.std(ly)), 1e-4)
                xn, yn = (lx - mx) / sx, (ly - my) / sy
                basis = np.column_stack(
                    [np.ones(self.M), xn, yn, xn**2 - 1.0, xn * yn, yn**2 - 1.0]
                )
                hedge_cols.append(basis * dS_norm)
                self._hedge_scalers.append((mx, sx, my, sy))

        self._H_mat = np.hstack(hedge_cols)           # (M, n_theta)
        self.n_theta = self._H_mat.shape[1]
        self._X_dual = np.hstack([self._G_mat, self._H_mat])  # (M, n_params)

        self.x = np.zeros(self.n_omega + self.n_theta, dtype=float)
        self._last_kl = 0.0
        self._converged = False

        # Noyaux 1D pour l'affichage / diagnostics de densité uniquement (jamais utilisés dans l'optimisation)
        self.K_1d_list: List[csr_matrix] = []
        for i in range(1, self.N + 1):
            dist_s = np.abs(self.s_grid[:, None] - self.S_paths[i][None, :])
            K1 = np.where(
                dist_s <= 3.5 * self.eps_s,
                np.exp(-0.5 * (dist_s / self.eps_s) ** 2) / (np.sqrt(2.0 * np.pi) * self.eps_s),
                0.0,
            )
            self.K_1d_list.append(csr_matrix(K1))

    @classmethod
    def from_market_data(cls, market: MarketData, **kwargs) -> "DualMCSolver":
        if market.S_paths is not None and "S_paths" not in kwargs:
            kwargs["S_paths"] = market.S_paths
            kwargs["a_paths"] = market.a_paths
        return cls(
            params=market.params,
            s_grid=market.s_grid,
            a_grid=market.a_grid,
            target_marginals=market.target_marginals,
            eval_strikes=market.eval_strikes,
            **kwargs,
        )

    def _obj_and_grad(self, x: np.ndarray):
        exponent = -(self._X_dual @ x)
        m_max = float(np.max(exponent))
        exp_shifted = np.exp(np.clip(exponent - m_max, -500.0, 0.0))
        sum_exp = float(np.sum(exp_shifted))
        w = exp_shifted / sum_exp

        log_mean_exp = m_max + float(np.log(sum_exp / self.M))
        omega = x[: self.n_omega]
        dual_raw = log_mean_exp + float(omega @ self._C_tgt)
        obj = dual_raw + 0.5 * self.reg * float(x @ x)

        exp_X = w @ self._X_dual
        grad = -exp_X + self.reg * x
        grad[: self.n_omega] += self._C_tgt
        return obj, grad, w, -dual_raw

    def _apply_x(self, x: np.ndarray) -> None:
        self.x = np.asarray(x, dtype=float).copy()
        _, _, w, kl = self._obj_and_grad(self.x)
        self.weights = w
        self._last_kl = float(kl)

    def iterate(self) -> None:
        if self.is_converged():
            return
        bounds = [(-self.param_bound, self.param_bound)] * len(self.x)

        def fn(x_val: np.ndarray):
            obj, grad, _, _ = self._obj_and_grad(x_val)
            return obj, grad

        res = minimize(
            fn,
            self.x,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 5, "ftol": 1e-11, "gtol": 1e-7},
        )
        self._apply_x(res.x)
        self.n_iter += 1
        self._converged = bool(res.success and self.compute_max_iv_err() < self.iv_tol)

    def finalize(self) -> None:
        self._apply_x(self.x)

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
        bounds = [(-self.param_bound, self.param_bound)] * len(self.x)
        t0 = time.perf_counter()

        def fn(x_val: np.ndarray):
            obj, grad, _, _ = self._obj_and_grad(x_val)
            return obj, grad

        def callback(xk: np.ndarray) -> None:
            self._apply_x(xk)
            self.n_iter += 1
            diag = self.compute_diagnostics()
            history.append(diag)
            if self.n_iter in snap_set:
                snapshots[self.n_iter] = self.get_induced_density(-1).copy()
            if verbose:
                print(
                    f"[{self.code}] iter {self.n_iter:3d} | MaxIV={diag.max_iv_err * 1e4:.1f} bp | "
                    f"Mart={diag.max_martingale_err:.2e} | ESS={diag.ess_ratio:.1%}"
                )

        res = minimize(
            fn,
            self.x,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            callback=callback,
            options={"maxiter": max_iters, "ftol": 1e-12, "gtol": 1e-7},
        )
        self._apply_x(res.x)
        if not history:
            self.n_iter = 1
            history.append(self.compute_diagnostics())
        else:
            history[-1] = self.compute_diagnostics()
        self._converged = bool(res.success or self.compute_max_iv_err() < self.iv_tol)

        self.finalize()
        elapsed = time.perf_counter() - t0
        return self._build_result(elapsed, history, snapshots)

    def is_converged(self) -> bool:
        return self._converged or (self.n_iter > 0 and self.compute_max_iv_err() < self.iv_tol)

    def get_induced_density(self, maturity_idx: int = 0) -> np.ndarray:
        m = self._resolve_maturity_idx(maturity_idx)
        p = self.K_1d_list[m] @ self.weights
        p = np.maximum(p, 1e-12)
        return p / np.sum(p * self.ds)

    def get_prior_density(self, maturity_idx: int = 0) -> np.ndarray:
        m = self._resolve_maturity_idx(maturity_idx)
        p = self.K_1d_list[m] @ self._prior_weights
        p = np.maximum(p, 1e-12)
        return p / np.sum(p * self.ds)

    def price_payoff(
        self,
        payoff_fn: Callable[[np.ndarray], np.ndarray],
        prior: bool = False,
        weights: Optional[np.ndarray] = None,
    ) -> float:
        w = weights if weights is not None else (self._prior_weights if prior else self.weights)
        return float(np.sum(w * payoff_fn(self.S_paths)))

    def call_prices(
        self,
        strikes: Optional[np.ndarray] = None,
        maturity_idx: int = -1,
        prior: bool = False,
    ) -> np.ndarray:
        m = self._resolve_maturity_idx(maturity_idx)
        k = self.eval_strikes if strikes is None else np.asarray(strikes, dtype=float)
        w = self._prior_weights if prior else self.weights
        payoffs = np.maximum(self.S_paths[m + 1][:, None] - k[None, :], 0.0)
        return payoffs.T @ w

    def hedge_ratio(self, maturity_idx: int = 0) -> np.ndarray:
        m = self._resolve_maturity_idx(maturity_idx)
        theta = self.x[self.n_omega :]
        S0 = self.params.S0
        if m == 0:
            return np.full((self.Ns, self.Na), float(theta[0] / S0), dtype=float)

        offset = 1 + (m - 1) * 6
        th_m = theta[offset : offset + 6]
        mx, sx, my, sy = self._hedge_scalers[m]
        ss, aa = np.meshgrid(self.s_grid, self.a_grid, indexing="ij")
        xn = (np.log(np.maximum(ss, 1e-8) / S0) - mx) / sx
        yn = (np.log(np.maximum(aa, 1e-8) / self.params.a0) - my) / sy
        val = (
            th_m[0]
            + th_m[1] * xn
            + th_m[2] * yn
            + th_m[3] * (xn**2 - 1.0)
            + th_m[4] * (xn * yn)
            + th_m[5] * (yn**2 - 1.0)
        )
        return val / S0

    def compute_diagnostics(self) -> CalibrationDiagnostics:
        martingale_errors = [float(np.abs(np.sum(self.weights * self.dS[i]))) for i in range(self.N)]
        ess = float(1.0 / np.sum(self.weights**2))
        return CalibrationDiagnostics(
            n_iter=self.n_iter,
            max_marginal_l1_err=self.compute_marginal_l1_err(),
            max_martingale_err=float(np.max(martingale_errors)),
            martingale_metric="increment_mean_mc",
            max_iv_err=self.compute_max_iv_err(self.eval_strikes, maturity_idx=-1),
            dual_value=self._last_kl,
            ess_ratio=float(ess / self.M),
            rmse_iv_err=self.compute_rmse_iv_err(self.eval_strikes, maturity_idx=-1),
        )
