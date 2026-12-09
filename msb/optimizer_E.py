"""
Algorithme E : Cole-Hopf + Sinkhorn (Henry-Labordère 2019, §3.3.1).

Dans §3.3.1, Henry-Labordère applique la transformation de Cole-Hopf U = exp(-u) pour
découpler la contrainte martingale de la mise à jour de Sinkhorn sur le potentiel f(S_T).
Résoudre l'EDP linéaire directement en U avec le terme réactif +1/2 delta^2 a^2 U fait
perdre la positivité (M-matrice) dès que 1/2 dt delta^2 a^2 > 1. En passant en variable
logarithmique u = -ln U (rigoureusement équivalente au point fixe de Cole-Hopf), le
schéma reste positif et inconditionnellement stable :

  1. (C) Pas de Sinkhorn avec rebroussement adaptatif sur f :
         f <- f + step * ln(p_courante / mu)
  2. (M) Projection martingale de Cole-Hopf en log-espace u = -ln U (martingale_projection),
         suivie de la passe adjointe pour obtenir la nouvelle loi terminale p_courante.
"""
from __future__ import annotations

from typing import Callable, Dict

import numpy as np

from .base import BaseMSBCalibrator
from .msb_common import SABRGrid, SABRParams, martingale_projection


class ColeHopfSinkhornPDE(BaseMSBCalibrator):
    """
    Algorithme E : Cole-Hopf (log-espace u = -ln U) + Sinkhorn sur la marginale cible mu.
    """

    code = "E"
    name = "MSB (E — Cole-Hopf + Sinkhorn)"
    default_iters = 80

    def __init__(
        self,
        params: SABRParams,
        s_grid: np.ndarray,
        a_grid: np.ndarray,
        target_marginals: np.ndarray,
        nx: int = 101,
        ny: int = 30,
        nt: int = 60,
        max_potential: float = 500.0,
        tail_tol: float = 1e-4,
        l1_tol: float = 2e-3,
    ):
        if target_marginals.shape[0] != 1:
            raise ValueError("L'algorithme E est formulé pour une seule maturité (N = 1).")
        self.params = params
        self.N = 1
        self.s_grid = s_grid
        self.ds = float(s_grid[1] - s_grid[0])
        self.max_potential = max_potential
        self.tail_tol = tail_tol
        self.l1_tol = l1_tol

        self.target_marginals = np.maximum(target_marginals.copy(), 1e-12)
        self.target_marginals[0] /= np.sum(self.target_marginals[0] * self.ds)

        self.grid = SABRGrid(params, s_grid[0], s_grid[-1], a_grid[0], a_grid[-1], nx, ny, nt)
        g = self.grid
        self.target_mass = g.mass_from_density(s_grid, self.target_marginals[0])
        self.maturities = [float(params.T)]

        self.f = np.zeros(g.nx)
        self.u0 = np.zeros(g.n_nodes)
        self.mass_x = None
        self.martingale_residual = float("nan")
        self._project()
        self._prior_mass_x = self.mass_x.copy()

        self.n_iter = 0
        self.stalled = False
        self.last_step = 1.0

    @classmethod
    def from_dataset(cls, dataset, **kwargs) -> "ColeHopfSinkhornPDE":
        from dataclasses import replace
        p = replace(dataset.prior, T=dataset.maturities[-1])
        return cls(p, dataset.s_grid, dataset.a_grid, dataset.densities[-1][None, :], **kwargs)

    def _project(self) -> bool:
        """Projection martingale de Cole-Hopf (u = -ln U) à f fixé + passe adjointe."""
        g = self.grid
        proj = martingale_projection(g, np.repeat(self.f, g.ny))
        if proj is None:
            return False
        self.u0 = proj["u0"]
        self.mass_x = g.x_marginal(proj["q"])
        self.martingale_residual = float(abs(g.s_nodes @ self.mass_x - self.params.S0))
        return True

    def _sinkhorn_step(self, step: float = 1.0):
        """Pas de Sinkhorn : f <- f + step * ln(p_courante / mu)."""
        g = self.grid
        p, mu = self.mass_x, self.target_mass
        ok = (p > self.tail_tol * p.max()) & (mu > self.tail_tol * mu.max())
        idx = np.flatnonzero(ok)
        if len(idx) == 0:
            return
        lo, hi = idx[0], idx[-1]

        f_old = self.f
        f = f_old.copy()
        f[lo : hi + 1] += step * (
            np.log(np.maximum(p[lo : hi + 1], 1e-300)) - np.log(np.maximum(mu[lo : hi + 1], 1e-300))
        )
        # Extrapolation confinante aux bords : f croît vers l'extérieur pour que e^{-f} -> 0
        # et qu'aucune masse ne s'accumule aux bornes S_min / S_max de la grille.
        slope_lo = max(2.0, float((f[lo] - f[lo + 1]) / g.dx)) if lo + 1 <= hi else 2.0
        slope_hi = max(2.0, float((f[hi] - f[hi - 1]) / g.dx)) if hi - 1 >= lo else 2.0
        f[:lo] = f[lo] + slope_lo * (g.x_nodes[lo] - g.x_nodes[:lo])
        f[hi + 1 :] = f[hi] + slope_hi * (g.x_nodes[hi + 1 :] - g.x_nodes[hi])
        self.f = np.clip(f - f[g.ix0], -self.max_potential, self.max_potential)

        w = self.mass_x * np.exp(-np.clip(self.f - f_old, -50.0, 50.0))
        s = float(np.sum(w))
        if np.isfinite(s) and s > 0.0:
            self.mass_x = w / s

    def iterate(self):
        if self.is_converged():
            return
        f_old, mass_old = self.f.copy(), self.mass_x.copy()
        step = 0.5
        for _ in range(10):
            self._sinkhorn_step(step)
            if self._project():
                break
            self.f, self.mass_x = f_old.copy(), mass_old.copy()
            step *= 0.5
        else:
            self.stalled = True
        self.last_step = step
        self.n_iter += 1

    def finalize(self):
        pass

    def is_converged(self) -> bool:
        if self.stalled:
            return True
        if self.n_iter == 0:
            return False
        p = self.get_induced_density(0)
        l1 = float(np.sum(np.abs(p - self.target_marginals[0])) * self.ds)
        return l1 < self.l1_tol

    def get_induced_density(self, maturity_idx: int = 0, prior: bool = False) -> np.ndarray:
        mass = self._prior_mass_x if prior else self.mass_x
        return self.grid.density_on(mass, self.s_grid)

    def call_prices(self, T: float, strikes, prior: bool = False) -> np.ndarray:
        mass = self._prior_mass_x if prior else self.mass_x
        k = np.asarray(strikes, dtype=float)
        return np.maximum(self.grid.s_nodes[:, None] - k[None, :], 0.0).T @ mass

    def call_weights(self, strikes: np.ndarray) -> np.ndarray:
        """
        Projette le potentiel continu f*(S) sur la base affine + payoffs de calls
        [1, S, (S - K_alpha)^+] pour extraire les poids équivalents omega*_alpha.
        """
        s = self.grid.s_nodes
        ok = self.target_mass > self.tail_tol * self.target_mass.max()
        s_ok = s[ok]
        f_ok = self.f[ok]
        X = np.column_stack([
            np.ones_like(s_ok),
            s_ok / self.params.S0,
            np.maximum(s_ok[:, None] - np.asarray(strikes, dtype=float)[None, :], 0.0),
        ])
        coef, *_ = np.linalg.lstsq(X, f_ok, rcond=None)
        return coef[2:]

    def compute_diagnostics(self) -> Dict[str, float]:
        p = self.get_induced_density(0)
        l1 = float(np.sum(np.abs(p - self.target_marginals[0])) * self.ds)
        return {
            "max_marginal_l1_err": l1,
            "max_martingale_err": float(self.martingale_residual),
            "dual_value": float("nan"),
            "ess_ratio": float("nan"),
        }

    def price_payoff(self, payoff_fn: Callable[[np.ndarray], np.ndarray], prior: bool = False) -> float:
        mass = self._prior_mass_x if prior else self.mass_x
        return float(np.sum(mass * payoff_fn(self.grid.pseudo_paths())))
