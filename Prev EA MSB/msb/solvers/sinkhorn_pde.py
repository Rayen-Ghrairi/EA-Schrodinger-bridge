"""Algorithme B : Calibration Sinkhorn martingale en temps continu par EDP."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from scipy import sparse
from scipy.interpolate import RegularGridInterpolator

from msb.models.sabr import SABRParams
from msb.pde.grid import SABRGrid
from msb.pde.hjb import martingale_projection
from msb.solvers.base import BaseMSBSolver
from msb.types import CalibrationDiagnostics


class PicardSinkhornPDESolver(BaseMSBSolver):
    """
    Algorithme B : Sinkhorn martingale en temps continu sur toute la densité terminale (N = 1).

    Alterne deux projections sur ``dP / dP^0 ∝ exp(-f(S_T) - int_0^T Delta_t dS_t)`` :
        - **(M) Étape martingale** (``f`` gelé) :
            * ``m_step="exact"`` (défaut) : résout le point fixe HJB via ``martingale_projection``.
            * ``m_step="picard"`` : itérations de Picard sur l'EDP linéaire de ``U = E^0[e^{-f - int Delta dS} | .]``.
        - **(C) Étape de calibration** (``Delta`` gelé) : mise à jour de Sinkhorn ``f <- f + ln(p / mu)``.
    """

    code = "B"
    name = "B — Sinkhorn (EDP)"
    default_iters = 150

    def __init__(
        self,
        params: SABRParams,
        s_grid: np.ndarray,
        a_grid: np.ndarray,
        target_marginals: np.ndarray,
        *,
        eval_strikes: Optional[np.ndarray] = None,
        nx: int = 161,
        ny: int = 48,
        nt: int = 100,
        m_step: str = "exact",
        n_picard: int = 1,
        damping: float = 1.0,
        max_potential: float = 1000.0,
        delta_bound: float = 200.0,
        tail_tol: float = 1e-5,
        tol_marginal: float = 1e-4,
    ):
        if not isinstance(params, SABRParams):
            raise TypeError(
                f"`PicardSinkhornPDESolver` requiert un prior `SABRParams` (reçu : {type(params).__name__}). "
                "Utilisez `MartingaleSinkhornMCSolver` (code 'C') pour un prior Heston ou Bergomi."
            )
        if params.N != 1:
            raise ValueError("L'algorithme B (`PicardSinkhornPDESolver`) est formulé pour une seule maturité (N = 1).")
        if m_step not in ("exact", "picard"):
            raise ValueError("`m_step` doit valoir 'exact' ou 'picard'.")
        if target_marginals is None:
            raise ValueError("`target_marginals` est requis pour `PicardSinkhornPDESolver`.")

        super().__init__(
            params=params,
            s_grid=s_grid,
            a_grid=a_grid,
            target_marginals=target_marginals,
            eval_strikes=eval_strikes,
        )

        self.m_step = m_step
        self.n_picard = int(n_picard)
        self.damping = float(damping)
        self.max_potential = float(max_potential)
        self.delta_bound = float(delta_bound)
        self.tail_tol = float(tail_tol)
        self.tol_marginal = float(tol_marginal)

        self.grid = SABRGrid(
            params, self.s_grid[0], self.s_grid[-1], self.a_grid[0], self.a_grid[-1], nx, ny, nt
        )
        g = self.grid
        self.target_mass = g.mass_from_density(self.s_grid, self.target_marginals[0])

        self.K_hedge = (g.Dx + sparse.diags(params.rho * params.nu / g.a_flat) @ g.Dy).tocsr()
        self.f = np.zeros(g.nx, dtype=float)
        self.delta = np.zeros((g.nt, g.n_nodes), dtype=float) if m_step == "picard" else None
        self.hedge_mask = np.ones(g.n_nodes, dtype=float)
        self.u0 = np.zeros(g.n_nodes, dtype=float)

        self._levels = None
        self._nu = None
        self.mass_x = np.zeros(g.nx, dtype=float)
        self.martingale_residual = float("nan")
        if m_step == "exact":
            self._project()
        else:
            self._forward_sweep()
        self._prior_mass_x = self.mass_x.copy()
        self.stalled = False
        self.last_step = 1.0

    # ======================================================= Mode "exact" (défaut)
    def _project(self) -> bool:
        g = self.grid
        proj = martingale_projection(g, np.repeat(self.f, g.ny))
        if proj is None:
            return False
        self.u0 = proj["u0"]
        self.mass_x = g.x_marginal(proj["q"])
        self.martingale_residual = float(abs(g.s_nodes @ self.mass_x - self.params.S0))
        return True

    # ======================================================= Mode "picard"
    def _implicit_op(self, n: int) -> Optional[sparse.spmatrix]:
        d = self.delta[n]
        if not np.any(d):
            return None
        g, p = self.grid, self.params
        a = g.a_flat
        return (
            sparse.diags(-d * a**2) @ g.Dx
            + sparse.diags(-p.rho * p.nu * d * a) @ g.Dy
            + sparse.diags(g.mask * 0.5 * d**2 * a**2)
        )

    def _forward_sweep(self) -> None:
        g = self.grid
        q, levels = g.forward(implicit_op=self._implicit_op, store_levels=True, renormalize=True)
        self._levels = levels
        self._nu = g.x_marginal(q)
        w = np.exp(-self.f) * self._nu
        self.mass_x = w / np.sum(w)

    def _picard_sweep(self) -> None:
        g = self.grid
        new_delta = np.empty_like(self.delta)
        cond_err = np.zeros(g.nt, dtype=float)

        def capture(n: int, V: np.ndarray) -> None:
            U = np.maximum(V[:, 0], 1e-300)
            new_delta[n] = self.hedge_mask * np.clip(
                self.K_hedge @ np.log(U), -self.delta_bound, self.delta_bound
            )
            w = np.maximum(self._levels[n + 1], 0.0) * U * g.mask
            cond_err[n] = np.sum(w * np.abs(V[:, 1] / U - g.s_flat)) / np.sum(w)

        e_f = np.exp(-np.repeat(self.f, g.ny))
        terminal = np.column_stack([e_f, g.s_flat * e_f])
        g.backward(terminal, implicit_op=self._implicit_op, callback=capture, renormalize=True)

        self.martingale_residual = float(np.max(cond_err))
        self.delta = self.delta + self.damping * (new_delta - self.delta)
        self._forward_sweep()

    # ======================================================= Étapes (M) et (C)
    def step_martingale(self) -> None:
        if self.m_step == "exact":
            if not self._project():
                raise FloatingPointError("Projection HJB instable (CFL) : augmenter nt ou borner f.")
        else:
            for _ in range(self.n_picard):
                self._picard_sweep()

    def step_calibration(self, step: float = 1.0) -> None:
        g = self.grid
        p, mu = self.mass_x, self.target_mass
        ok = (p > self.tail_tol * p.max()) & (mu > self.tail_tol * mu.max())
        idx = np.flatnonzero(ok)
        lo, hi = int(idx[0]), int(idx[-1])

        f_old = self.f
        f = f_old.copy()
        f[lo : hi + 1] += step * (
            np.log(np.maximum(p[lo : hi + 1], 1e-300)) - np.log(np.maximum(mu[lo : hi + 1], 1e-300))
        )
        f[:lo] = f[lo]
        f[hi + 1 :] = f[hi]
        self.f = np.clip(f - f[g.ix0], -self.max_potential, self.max_potential)

        hm = np.zeros(g.nx, dtype=float)
        hm[max(lo, 1) : min(hi + 1, g.nx - 1)] = 1.0
        self.hedge_mask = np.repeat(hm, g.ny)

        w = self.mass_x * np.exp(-(self.f - f_old))
        self.mass_x = w / np.sum(w)

    def iterate(self) -> None:
        if self.is_converged():
            return
        if self.m_step == "exact":
            f_old, mass_old = self.f.copy(), self.mass_x.copy()
            step = 1.0
            for _ in range(8):
                self.step_calibration(step)
                if self._project():
                    break
                self.f, self.mass_x = f_old.copy(), mass_old.copy()
                step *= 0.5
            else:
                self.stalled = True
            self.last_step = step
        else:
            self.step_martingale()
            self.step_calibration()
        self.n_iter += 1

    def finalize(self) -> None:
        pass

    def is_converged(self) -> bool:
        if self.stalled:
            return True
        return self.n_iter > 0 and self.compute_marginal_l1_err() < self.tol_marginal

    def get_induced_density(self, maturity_idx: int = 0) -> np.ndarray:
        self._resolve_maturity_idx(maturity_idx)
        return self.grid.density_on(self.mass_x, self.s_grid)

    def get_prior_density(self, maturity_idx: int = 0) -> np.ndarray:
        self._resolve_maturity_idx(maturity_idx)
        return self.grid.density_on(self._prior_mass_x, self.s_grid)

    def price_payoff(self, payoff_fn: Callable[[np.ndarray], np.ndarray], prior: bool = False) -> float:
        mass = self._prior_mass_x if prior else self.mass_x
        return float(np.sum(mass * payoff_fn(self.grid.pseudo_paths())))

    def call_prices(
        self,
        strikes: Optional[np.ndarray] = None,
        maturity_idx: int = -1,
        prior: bool = False,
    ) -> np.ndarray:
        self._resolve_maturity_idx(maturity_idx)
        k = self.eval_strikes if strikes is None else np.asarray(strikes, dtype=float)
        mass = self._prior_mass_x if prior else self.mass_x
        payoffs = np.maximum(self.grid.s_nodes[:, None] - k[None, :], 0.0)
        return payoffs.T @ mass

    def hedge_ratio_pde_grid(self, time_step: int = 0) -> np.ndarray:
        """Ratio de couverture ``Delta`` sur la grille EDP interne ``(nx, ny)``."""
        g, p = self.grid, self.params
        if self.m_step == "exact":
            u = self.u0
            d = -(g.Dx @ u + p.rho * p.nu / g.a_flat * (g.Dy @ u)) / g.s_flat
        else:
            d = self.delta[time_step] / g.s_flat
        return d.reshape(g.nx, g.ny)

    def hedge_ratio(self, maturity_idx: int = 0) -> np.ndarray:
        """Ratio de couverture ``Delta`` à ``t = 0`` interpolé sur ``(s_grid, a_grid)``, forme ``(Ns, Na)``."""
        self._resolve_maturity_idx(maturity_idx)
        g = self.grid
        interp = RegularGridInterpolator(
            (g.s_nodes, g.a_nodes),
            self.hedge_ratio_pde_grid(0),
            bounds_error=False,
            fill_value=None,
        )
        ss, aa = np.meshgrid(self.s_grid, self.a_grid, indexing="ij")
        return interp((ss, aa))

    def compute_diagnostics(self) -> CalibrationDiagnostics:
        g = self.grid
        if self.m_step == "exact":
            dual_val = float(self.u0[g.idx0] - self.f @ self.target_mass)
            metric = "terminal_mean_pde"
        else:
            dual_val = float("nan")
            metric = "conditional_l1_pde"

        return CalibrationDiagnostics(
            n_iter=self.n_iter,
            max_marginal_l1_err=self.compute_marginal_l1_err(),
            max_martingale_err=self.martingale_residual,
            martingale_metric=metric,
            max_iv_err=self.compute_max_iv_err(self.eval_strikes, maturity_idx=0),
            dual_value=dual_val,
            ess_ratio=float("nan"),
            rmse_iv_err=self.compute_rmse_iv_err(self.eval_strikes, maturity_idx=0),
        )


# Alias conservé pour la compatibilité ascendante
PicardSinkhornPDE = PicardSinkhornPDESolver
