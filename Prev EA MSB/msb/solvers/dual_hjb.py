"""Algorithme A : Calibration MSB par dualité HJB sur un nombre fini de calls européens (EDP)."""

from __future__ import annotations

from typing import Callable, Dict, Optional

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from msb.models.sabr import SABRParams
from msb.models.targets import default_eval_strikes
from msb.pde.grid import SABRGrid
from msb.pde.hjb import martingale_projection
from msb.solvers.base import BaseMSBSolver
from msb.types import CalibrationDiagnostics
from msb.utils.black_scholes import call_prices_from_density, implied_vol_curve


class DualHJBSolver(BaseMSBSolver):
    """
    Algorithme A : calibration MSB en temps continu par dualité sur un nombre fini de calls (N = 1).

    Problème primal (sur les mesures P ~ P^0 sous lesquelles S est martingale) :
        ``min_P KL(P | P^0)   s.c.   E_P[(S_T - K_a)^+] = C_tgt_a,   a = 1..n``

    - Niveau interne : équation HJB rétrograde exacte (avec hamiltonien de Huber) + passe adjointe.
    - Niveau externe : maximisation de la duale concave ``Psi(omega)`` par Newton amorti
      (Levenberg-Marquardt) avec recherche linéaire d'Armijo.
    """

    code = "A"
    name = "A — Dual HJB (EDP)"
    default_iters = 25

    def __init__(
        self,
        params: SABRParams,
        s_grid: np.ndarray,
        a_grid: np.ndarray,
        target_marginals: Optional[np.ndarray] = None,
        *,
        eval_strikes: Optional[np.ndarray] = None,
        strikes: Optional[np.ndarray] = None,
        target_calls: Optional[np.ndarray] = None,
        nx: int = 161,
        ny: int = 48,
        nt: int = 100,
        iv_tol: float = 1e-4,
        max_line_search: int = 12,
    ):
        if not isinstance(params, SABRParams):
            raise TypeError(
                f"`DualHJBSolver` requiert un prior `SABRParams` (reçu : {type(params).__name__}). "
                "Utilisez `MartingaleSinkhornMCSolver` (code 'C') pour un prior Heston ou Bergomi."
            )
        if params.N != 1:
            raise ValueError("L'algorithme A (`DualHJBSolver`) est formulé pour une seule maturité (N = 1).")

        # Si target_marginals est absent, utiliser strikes comme grille d'évaluation par défaut
        init_eval_strikes = eval_strikes if eval_strikes is not None else strikes
        super().__init__(
            params=params,
            s_grid=s_grid,
            a_grid=a_grid,
            target_marginals=target_marginals,
            eval_strikes=init_eval_strikes,
        )

        self.iv_tol = float(iv_tol)
        self.max_line_search = int(max_line_search)

        if strikes is None:
            if self.target_marginals is None:
                raise ValueError("Fournir `strikes` ou `target_marginals`.")
            strikes = default_eval_strikes(self.s_grid, self.target_marginals[0], n_strikes=21)
        self.strikes = np.asarray(strikes, dtype=float)

        if target_calls is None:
            if self.target_marginals is None:
                raise ValueError("Fournir `target_calls` ou `target_marginals`.")
            target_calls = call_prices_from_density(self.s_grid, self.target_marginals[0], self.strikes)
        self.target_calls = np.asarray(target_calls, dtype=float)
        self.calibration_target_ivs = implied_vol_curve(
            self.target_calls, self.params.S0, self.strikes, self.params.T
        )

        self.grid = SABRGrid(
            params, self.s_grid[0], self.s_grid[-1], self.a_grid[0], self.a_grid[-1], nx, ny, nt
        )
        g = self.grid
        self.payoffs = np.maximum(g.s_flat[:, None] - self.strikes[None, :], 0.0)
        self.c = (1.0 - params.rho**2) * params.nu**2

        self.omega = np.zeros(len(self.strikes), dtype=float)
        self.lam = 1e-3
        self.n_evals = 0
        self.stalled = False
        self.state = self._evaluate(self.omega, with_hessian=True)
        if self.state is None:
            raise RuntimeError("Échec de l'évaluation initiale du prior dans DualHJBSolver.")
        self._prior_mass_x = self.state["mass_x"].copy()

    def _evaluate(self, omega: np.ndarray, with_hessian: bool = False) -> Optional[Dict]:
        g = self.grid
        self.n_evals += 1
        proj = martingale_projection(g, self.payoffs @ omega, store_levels=with_hessian)
        if proj is None:
            return None
        u0, drift, q, levels = proj["u0"], proj["drift"], proj["q"], proj["levels"]
        b_max = proj["b_max"]
        prices = self.payoffs.T @ q
        st: Dict = {
            "omega": omega.copy(),
            "psi": float(u0[g.idx0] - omega @ self.target_calls),
            "grad": prices - self.target_calls,
            "prices": prices,
            "q": q,
            "mass_x": g.x_marginal(q),
            "u0": u0,
        }

        if with_hessian:
            n_k = len(omega)
            Mh = np.zeros((n_k, n_k), dtype=float)

            def explicit_G(n: int, V: np.ndarray) -> np.ndarray:
                return drift[n][:, None] * (g.Dy @ V)

            def accumulate(n: int, V: np.ndarray) -> None:
                dyG = g.Dy @ V
                active = np.abs(drift[n]) < b_max
                w = self.c * g.dt * levels[n + 1] * active
                Mh[:] += dyG.T @ (w[:, None] * dyG)

            G0 = g.backward(self.payoffs, explicit=explicit_G, callback=accumulate)
            st["hessian"] = -0.5 * (Mh + Mh.T)
            st["prices_backward"] = G0[g.idx0]
        return st

    def iterate(self) -> None:
        if self.is_converged():
            return
        st = self.state
        grad = st["grad"]
        M = -st["hessian"]
        scale = np.mean(np.diag(M)) + 1e-300

        for _ in range(self.max_line_search):
            A = M + self.lam * np.diag(np.diag(M)) + (1e-10 + 1e-6 * self.lam) * scale * np.eye(len(grad))
            step = np.linalg.solve(A, grad)
            trial = self._evaluate(self.omega + step)
            if trial is not None and trial["psi"] >= st["psi"] + 1e-4 * (grad @ step):
                self.lam = max(self.lam / 3.0, 1e-8)
                self.omega = trial["omega"]
                self.state = self._evaluate(self.omega, with_hessian=True)
                self.n_iter += 1
                return
            self.lam *= 10.0
        self.stalled = True

    def finalize(self) -> None:
        pass

    def calibration_iv_err(self) -> float:
        """Erreur max de vol implicite (en décimal) sur les strikes de calibration ``self.strikes``."""
        calib_ivs = implied_vol_curve(self.state["prices"], self.params.S0, self.strikes, self.params.T)
        err = np.abs(calib_ivs - self.calibration_target_ivs)
        return float(np.nanmax(err)) if np.any(np.isfinite(err)) else float("inf")

    def is_converged(self) -> bool:
        return self.stalled or self.calibration_iv_err() < self.iv_tol

    def get_induced_density(self, maturity_idx: int = 0) -> np.ndarray:
        self._resolve_maturity_idx(maturity_idx)
        return self.grid.density_on(self.state["mass_x"], self.s_grid)

    def get_prior_density(self, maturity_idx: int = 0) -> np.ndarray:
        self._resolve_maturity_idx(maturity_idx)
        return self.grid.density_on(self._prior_mass_x, self.s_grid)

    def price_payoff(self, payoff_fn: Callable[[np.ndarray], np.ndarray], prior: bool = False) -> float:
        mass = self._prior_mass_x if prior else self.state["mass_x"]
        return float(np.sum(mass * payoff_fn(self.grid.pseudo_paths())))

    def call_prices(
        self,
        strikes: Optional[np.ndarray] = None,
        maturity_idx: int = -1,
        prior: bool = False,
    ) -> np.ndarray:
        self._resolve_maturity_idx(maturity_idx)
        k = self.eval_strikes if strikes is None else np.asarray(strikes, dtype=float)
        mass = self._prior_mass_x if prior else self.state["mass_x"]
        payoffs = np.maximum(self.grid.s_nodes[:, None] - k[None, :], 0.0)
        return payoffs.T @ mass

    def target_ivs(
        self,
        strikes: Optional[np.ndarray] = None,
        maturity_idx: int = -1,
    ) -> np.ndarray:
        self._resolve_maturity_idx(maturity_idx)
        k = self.eval_strikes if strikes is None else np.asarray(strikes, dtype=float)
        if self.target_marginals is None and np.array_equal(k, self.strikes):
            return self.calibration_target_ivs.copy()
        return super().target_ivs(k, maturity_idx=0)

    def extra_vol_drift_pde_grid(self) -> np.ndarray:
        """Drift additionnel optimal du log-vol à ``t = 0`` sur la grille EDP ``(nx, ny)``."""
        g = self.grid
        b_max = 0.9 * g.dy / g.dt
        return np.clip(-self.c * (g.Dy @ self.state["u0"]), -b_max, b_max).reshape(g.nx, g.ny)

    def hedge_ratio_pde_grid(self) -> np.ndarray:
        """Ratio de couverture ``Delta*`` à ``t = 0`` sur la grille EDP interne ``(nx, ny)``."""
        g, p = self.grid, self.params
        u = self.state["u0"]
        delta = -(g.Dx @ u + p.rho * p.nu / g.a_flat * (g.Dy @ u)) / g.s_flat
        return delta.reshape(g.nx, g.ny)

    def hedge_ratio(self, maturity_idx: int = 0) -> np.ndarray:
        """Ratio de couverture ``Delta*`` à ``t = 0`` interpolé sur ``(s_grid, a_grid)``, forme ``(Ns, Na)``."""
        self._resolve_maturity_idx(maturity_idx)
        g = self.grid
        interp = RegularGridInterpolator(
            (g.s_nodes, g.a_nodes),
            self.hedge_ratio_pde_grid(),
            bounds_error=False,
            fill_value=None,
        )
        ss, aa = np.meshgrid(self.s_grid, self.a_grid, indexing="ij")
        return interp((ss, aa))

    def compute_diagnostics(self) -> CalibrationDiagnostics:
        g = self.grid
        mass = self.state["mass_x"]
        max_iv = (
            self.compute_max_iv_err(self.eval_strikes, maturity_idx=0)
            if self.target_marginals is not None
            else self.calibration_iv_err()
        )
        rmse_iv = (
            self.compute_rmse_iv_err(self.eval_strikes, maturity_idx=0)
            if self.target_marginals is not None
            else float(
                np.sqrt(
                    np.nanmean(
                        (
                            implied_vol_curve(self.state["prices"], self.params.S0, self.strikes, self.params.T)
                            - self.calibration_target_ivs
                        )
                        ** 2
                    )
                )
            )
        )
        return CalibrationDiagnostics(
            n_iter=self.n_iter,
            max_marginal_l1_err=self.compute_marginal_l1_err(),
            max_martingale_err=float(abs(g.s_nodes @ mass - self.params.S0)),
            martingale_metric="terminal_mean_pde",
            max_iv_err=max_iv,
            dual_value=float(self.state["psi"]),
            ess_ratio=float("nan"),
            rmse_iv_err=rmse_iv,
        )


# Alias conservé pour la compatibilité ascendante
DualHJBCalibrator = DualHJBSolver
