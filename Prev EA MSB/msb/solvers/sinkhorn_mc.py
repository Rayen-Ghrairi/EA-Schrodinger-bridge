"""Algorithme C : Calibration Sinkhorn martingale sur trajectoires Monte-Carlo (multi-maturités N >= 1)."""

from __future__ import annotations

from typing import Callable, List, Optional

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.sparse import csr_matrix

from msb.models.base import PriorModelParams
from msb.models.targets import MarketData
from msb.solvers.base import BaseMSBSolver
from msb.types import CalibrationDiagnostics


class MartingaleSinkhornMCSolver(BaseMSBSolver):
    """
    Algorithme C : calibration MSB sur chemins Monte-Carlo par projections I-alternées (Sinkhorn / IPFP)
    et noyaux gaussiens creux séparables. Supporte un nombre quelconque d'échéances ``N >= 1`` ainsi que
    n'importe quel modèle dynamique a priori ``PriorModelParams`` (SABR, Heston, Bergomi 1F, Rough Bergomi).

    Poids calibrés sur les ``M`` trajectoires simulées sous P^0 :
        ``w_m ∝ exp( -sum_i f_i(S^m_{t_{i+1}}) - sum_i h_i(S^m_{t_i}, a^m_{t_i}) (S^m_{t_{i+1}} - S^m_{t_i}) )``

    Si ``S_paths`` et ``a_paths`` ne sont pas fournis à l'initialisation, ils sont simulés
    automatiquement via ``params.simulate_paths(...)``.
    """

    code = "C"
    name = "C — Sinkhorn (MC)"
    default_iters = 25

    def __init__(
        self,
        params: PriorModelParams,
        s_grid: np.ndarray,
        a_grid: np.ndarray,
        target_marginals: np.ndarray,
        *,
        eval_strikes: Optional[np.ndarray] = None,
        S_paths: Optional[np.ndarray] = None,
        a_paths: Optional[np.ndarray] = None,
        n_paths: int = 60_000,
        n_steps_per_period: int = 50,
        seed: int = 2026,
        eps_s: Optional[float] = None,
        eps_a: Optional[float] = None,
        damping_f: float = 0.85,
        damping_h: Optional[float] = None,
        n_newton: int = 5,
        recompute_every: int = 5,
        max_potential: float = 15.0,
        tol_marginal: float = 1e-4,
        tol_martingale: float = 1e-4,
    ):
        if target_marginals is None:
            raise ValueError("`target_marginals` est requis pour `MartingaleSinkhornMCSolver`.")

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
        self.eps_s: float = float(eps_s) if eps_s is not None else 1.8 * self.ds
        self.eps_a: float = float(eps_a) if eps_a is not None else 2.0 * self.da
        self.damping_f: float = float(damping_f)
        self.damping_h: float = (1.0 if self.N == 1 else 0.85) if damping_h is None else float(damping_h)
        self.n_newton: int = int(n_newton)
        self.recompute_every: int = int(recompute_every)
        self.max_potential: float = float(max_potential)
        self.tol_marginal: float = float(tol_marginal)
        self.tol_martingale: float = float(tol_martingale)

        self.dS = np.diff(self.S_paths, axis=0)
        self.f = np.zeros((self.N, self.Ns), dtype=float)
        self.h = np.zeros((self.N, self.Ns, self.Na), dtype=float)

        self._prior_weights = np.full(self.M, 1.0 / self.M, dtype=float)
        self.weights = self._prior_weights.copy()

        self.K_1d_list: List[csr_matrix] = []
        self.K_2d_list: List[Optional[csr_matrix]] = []
        self._precompute_kernels()

    @classmethod
    def from_market_data(cls, market: MarketData, **kwargs) -> "MartingaleSinkhornMCSolver":
        """Instancie le solveur MC en réutilisant automatiquement les chemins de ``market`` s'ils existent."""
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

    def _precompute_kernels(self) -> None:
        for i in range(1, self.N + 1):
            dist_s = np.abs(self.s_grid[:, None] - self.S_paths[i][None, :])
            K1 = np.where(
                dist_s <= 3.5 * self.eps_s,
                np.exp(-0.5 * (dist_s / self.eps_s) ** 2) / (np.sqrt(2.0 * np.pi) * self.eps_s),
                0.0,
            )
            self.K_1d_list.append(csr_matrix(K1))

        for i in range(self.N):
            if i == 0:
                self.K_2d_list.append(None)
                continue
            dist_s = np.abs(self.s_grid[:, None] - self.S_paths[i][None, :])
            Ks = np.where(dist_s <= 3.0 * self.eps_s, np.exp(-0.5 * (dist_s / self.eps_s) ** 2), 0.0)

            dist_a = np.abs(self.a_grid[:, None] - self.a_paths[i][None, :])
            Ka = np.where(dist_a <= 3.0 * self.eps_a, np.exp(-0.5 * (dist_a / self.eps_a) ** 2), 0.0)

            K2 = (Ks[:, None, :] * Ka[None, :, :]).reshape(self.Ns * self.Na, self.M)
            self.K_2d_list.append(csr_matrix(K2))

    def _safe_normalize_weights(self, log_updates: np.ndarray) -> None:
        clipped_updates = np.clip(log_updates, -25.0, 25.0)
        log_w = np.log(np.maximum(self.weights, 1e-300)) + clipped_updates
        log_w -= np.max(log_w)
        w = np.exp(log_w)
        total = np.sum(w)
        if total > 0.0 and np.isfinite(total):
            self.weights = w / total

    def recompute_global_weights(self) -> None:
        """Recalcule proprement les poids globaux à partir des potentiels courants ``f`` et ``h``."""
        log_w = np.zeros(self.M, dtype=float)
        for i in range(self.N):
            f_vals = np.interp(self.S_paths[i + 1], self.s_grid, self.f[i])
            log_w -= f_vals

            if i == 0:
                interp_h0 = RegularGridInterpolator(
                    (self.s_grid, self.a_grid), self.h[0], bounds_error=False, fill_value=0.0
                )
                h0_val = float(interp_h0([[self.S_paths[0, 0], self.a_paths[0, 0]]])[0])
                log_w -= np.clip(h0_val * self.dS[0], -self.max_potential, self.max_potential)
            else:
                interp_hi = RegularGridInterpolator(
                    (self.s_grid, self.a_grid), self.h[i], bounds_error=False, fill_value=0.0
                )
                pts = np.column_stack((self.S_paths[i], self.a_paths[i]))
                hi_vals = interp_hi(pts)
                log_w -= np.clip(hi_vals * self.dS[i], -self.max_potential, self.max_potential)

        log_w -= np.max(log_w)
        w = np.exp(log_w)
        total = np.sum(w)
        if total > 0.0 and np.isfinite(total):
            self.weights = w / total

    def step_martingale_h(self, n_newton: Optional[int] = None, damping: Optional[float] = None) -> None:
        """Balayage rétrograde ``i = N-1 -> 0`` pour annuler le drift conditionnel ``E_w[dS_i | S_i, a_i] = 0``."""
        n_nt = self.n_newton if n_newton is None else int(n_newton)
        dmp = self.damping_h if damping is None else float(damping)
        h_bound = 0.5

        for i in range(self.N - 1, -1, -1):
            dS_i = self.dS[i]
            if i == 0:
                dh = 0.0
                for _ in range(n_nt):
                    exponents = np.clip(-dh * dS_i, -20.0, 20.0)
                    log_loc = np.log(np.maximum(self.weights, 1e-300)) + exponents
                    log_loc -= np.max(log_loc)
                    w_loc = np.exp(log_loc)
                    w_loc /= np.sum(w_loc)

                    mu = np.sum(w_loc * dS_i)
                    var = np.sum(w_loc * (dS_i - mu) ** 2)
                    dh += float(np.clip(mu / (var + 1e-6), -0.1, 0.1))

                dh *= dmp
                self.h[0] = np.clip(self.h[0] + dh, -h_bound, h_bound)
                self._safe_normalize_weights(-dh * dS_i)
            else:
                W = self.K_2d_list[i].multiply(self.weights[None, :]).tocsr()
                dh_flat = np.zeros(self.Ns * self.Na, dtype=float)
                denom = np.asarray(W.sum(axis=1)).ravel()
                active = denom > (15.0 / self.M)
                if not np.any(active):
                    continue

                W_act = W[active]
                denom_act = denom[active]
                mu = (W_act @ dS_i) / denom_act
                var = (W_act @ (dS_i**2)) / denom_act - mu**2
                dh_flat[active] += np.clip(mu / (var + 1e-3), -0.1, 0.1)

                W_coo = W.tocoo()
                for _ in range(n_nt - 1):
                    exponents = np.clip(-dh_flat[W_coo.row] * dS_i[W_coo.col], -20.0, 20.0)
                    mod_data = W_coo.data * np.exp(exponents)
                    W_mod = csr_matrix((mod_data, (W_coo.row, W_coo.col)), shape=W.shape)

                    denom_m = np.asarray(W_mod.sum(axis=1)).ravel()
                    act_m = active & (denom_m > 1e-10)
                    if not np.any(act_m):
                        break

                    W_mod_act = W_mod[act_m]
                    denom_mod_act = denom_m[act_m]
                    mu_m = (W_mod_act @ dS_i) / denom_mod_act
                    var_m = (W_mod_act @ (dS_i**2)) / denom_mod_act - mu_m**2
                    dh_flat[act_m] += np.clip(mu_m / (var_m + 1e-3), -0.1, 0.1)

                dh_grid = (dmp * dh_flat).reshape(self.Ns, self.Na)
                self.h[i] = np.clip(self.h[i] + dh_grid, -h_bound, h_bound)

                interp_dh = RegularGridInterpolator(
                    (self.s_grid, self.a_grid), dh_grid, bounds_error=False, fill_value=0.0
                )
                dh_paths = interp_dh(np.column_stack((self.S_paths[i], self.a_paths[i])))
                self._safe_normalize_weights(-dh_paths * dS_i)

    def step_marginal_f(self, damping: Optional[float] = None) -> None:
        """Balayage ``i = 0 -> N-1`` pour calibrer chaque marginale ``S_{t_{i+1}}`` sur ``target_marginals[i]``."""
        dmp = self.damping_f if damping is None else float(damping)
        for i in range(self.N):
            p_induced = self.get_induced_density(i)
            raw_ratio = np.log(p_induced / self.target_marginals[i])
            df = dmp * np.clip(raw_ratio, -1.0, 1.0)
            df -= np.mean(df)

            self.f[i] = np.clip(self.f[i] + df, -self.max_potential, self.max_potential)
            df_paths = np.interp(self.S_paths[i + 1], self.s_grid, df)
            self._safe_normalize_weights(-df_paths)

    def iterate(self) -> None:
        """Une itération externe : projection marginale ``f``, projection martingale ``h``, resynchronisation périodique."""
        if self.is_converged():
            return
        self.step_marginal_f()
        self.step_martingale_h()
        self.n_iter += 1
        if self.recompute_every > 0 and self.n_iter % self.recompute_every == 0:
            self.recompute_global_weights()

    def finalize(self) -> None:
        """Recalcule les poids finaux à partir des potentiels ``(f, h)`` sans dérive d'arrondi."""
        self.recompute_global_weights()

    def is_converged(self) -> bool:
        if self.n_iter == 0:
            return False
        mart_err = max(float(np.abs(np.sum(self.weights * self.dS[i]))) for i in range(self.N))
        return mart_err < self.tol_martingale and self.compute_marginal_l1_err() < self.tol_marginal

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
        if weights is not None:
            w = weights
        else:
            w = self._prior_weights if prior else self.weights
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
        return self.h[m].copy()

    def compute_diagnostics(self) -> CalibrationDiagnostics:
        martingale_errors = [float(np.abs(np.sum(self.weights * self.dS[i]))) for i in range(self.N)]
        ess = float(1.0 / np.sum(self.weights**2))
        pos = self.weights > 1e-300
        kl_div = float(np.sum(self.weights[pos] * np.log(self.M * self.weights[pos])))

        return CalibrationDiagnostics(
            n_iter=self.n_iter,
            max_marginal_l1_err=self.compute_marginal_l1_err(),
            max_martingale_err=float(np.max(martingale_errors)),
            martingale_metric="increment_mean_mc",
            max_iv_err=self.compute_max_iv_err(self.eval_strikes, maturity_idx=-1),
            dual_value=kl_div,
            ess_ratio=float(ess / self.M),
            rmse_iv_err=self.compute_rmse_iv_err(self.eval_strikes, maturity_idx=-1),
        )


# Alias conservé pour la compatibilité ascendante
MartingaleSinkhorn = MartingaleSinkhornMCSolver
