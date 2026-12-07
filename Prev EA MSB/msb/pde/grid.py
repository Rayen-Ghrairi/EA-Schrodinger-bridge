"""Moteur EDP 2D en coordonnées logarithmiques (x = ln S, y = ln a) partagé par les solveurs A et B."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from msb.models.sabr import SABRParams


class SABRGrid:
    """
    Grille EDP 2D uniforme en ``(x, y) = (ln S, ln a)``, décalée pour que ``(ln S0, ln a0)`` soit un nœud exact.

    Dynamique sous le prior P^0 :
        ``dx = -1/2 e^{2y} dt + e^y dW``,   ``dy = -1/2 nu^2 dt + nu dB``,   ``d<W, B> = rho dt``
    Générateur :
        ``L0 = 1/2 e^{2y} (d_xx - d_x) + rho nu e^y d_xy + 1/2 nu^2 (d_yy - d_y)``

    Schéma en temps : Crank-Nicolson avec ``rannacher_steps`` pas initiaux en Euler implicite près de ``T``.
    La passe ``forward`` est l'adjoint discret exact de ``backward`` : pour tout vecteur terminal ``g``,
    ``sum(q_T * g) == V_0[idx0]`` à la précision machine.
    """

    def __init__(
        self,
        params: SABRParams,
        s_min: float,
        s_max: float,
        a_min: float,
        a_max: float,
        nx: int = 161,
        ny: int = 48,
        nt: int = 100,
        rannacher_steps: int = 4,
        x_boundary: str = "dirichlet",
    ):
        self.params = params
        self.nt = nt
        self.dt = params.T / nt
        self.rannacher_steps = rannacher_steps

        x0, y0 = np.log(params.S0), np.log(params.a0)
        self.dx = (np.log(s_max) - np.log(s_min)) / (nx - 1)
        self.dy = (np.log(a_max) - np.log(a_min)) / (ny - 1)
        self.ix0 = int(round((x0 - np.log(s_min)) / self.dx))
        self.iy0 = int(round((y0 - np.log(a_min)) / self.dy))
        self.x = x0 + self.dx * (np.arange(nx) - self.ix0)
        self.y = y0 + self.dy * (np.arange(ny) - self.iy0)
        self.nx, self.ny = nx, ny
        self.n_nodes = nx * ny
        self.s_nodes = np.exp(self.x)
        self.a_nodes = np.exp(self.y)

        # Indexation aplatie C-order : idx = i * ny + j
        self.a_flat = np.tile(self.a_nodes, nx)
        self.s_flat = np.repeat(self.s_nodes, ny)
        self.idx0 = self.ix0 * ny + self.iy0

        if x_boundary not in ("dirichlet", "degenerate"):
            raise ValueError("`x_boundary` doit valoir 'dirichlet' ou 'degenerate'.")
        x_deg = x_boundary == "degenerate"
        interior = np.zeros((nx, ny), dtype=bool)
        interior[(0 if x_deg else 1) : (nx if x_deg else -1), :] = True
        self.mask = interior.ravel().astype(float)
        Mk = sparse.diags(self.mask)

        def d1(n: int, h: float, one_sided_ends: bool = False):
            D = sparse.diags([-np.ones(n - 1), np.ones(n - 1)], [-1, 1]).tolil() / (2.0 * h)
            if one_sided_ends:
                D[0, 0], D[0, 1] = -1.0 / h, 1.0 / h
                D[n - 1, n - 2], D[n - 1, n - 1] = -1.0 / h, 1.0 / h
            return D.tocsr()

        def d2(n: int, h: float, zero_ends: bool = False):
            D = sparse.diags([np.ones(n - 1), -2.0 * np.ones(n), np.ones(n - 1)], [-1, 0, 1]).tolil() / h**2
            if zero_ends:
                D[0, :] = 0.0
                D[n - 1, :] = 0.0
            return D.tocsr()

        Ix, Iy = sparse.identity(nx), sparse.identity(ny)
        D1y = d1(ny, self.dy, one_sided_ends=True)
        D1x = d1(nx, self.dx, one_sided_ends=x_deg)
        Dx = sparse.kron(D1x, Iy)
        Dy = sparse.kron(Ix, D1y)
        Dxx = sparse.kron(d2(nx, self.dx, zero_ends=x_deg), Iy)
        Dyy = sparse.kron(Ix, d2(ny, self.dy, zero_ends=True))
        Dxy = sparse.kron(D1x, D1y)

        self.Dx = (Mk @ Dx).tocsr()
        self.Dy = (Mk @ Dy).tocsr()

        nu, rho = params.nu, params.rho
        a2 = self.a_flat**2
        L0 = (
            sparse.diags(0.5 * a2) @ (Dxx - Dx)
            + sparse.diags(rho * nu * self.a_flat) @ Dxy
            + 0.5 * nu**2 * (Dyy - Dy)
        )
        self.L0 = (Mk @ L0).tocsr()
        self.I = sparse.identity(self.n_nodes, format="csr")

        self._cache = {}
        for th in (1.0, 0.5):
            self._cache[th] = (
                splu((self.I - th * self.dt * self.L0).tocsc()),
                (self.I + (1.0 - th) * self.dt * self.L0).tocsr(),
            )

    def theta(self, n: int) -> float:
        """Rannacher : Euler implicite sur les premiers pas rétrogrades près de T, puis Crank-Nicolson."""
        return 1.0 if n >= self.nt - self.rannacher_steps else 0.5

    def _operators(self, n: int, E: Optional[sparse.spmatrix]):
        th = self.theta(n)
        if E is None:
            return self._cache[th]
        L = self.L0 + E
        lu = splu((self.I - th * self.dt * L).tocsc())
        R = (self.I + (1.0 - th) * self.dt * L).tocsr()
        return lu, R

    def backward(
        self,
        terminal: np.ndarray,
        implicit_op: Optional[Callable[[int], Optional[sparse.spmatrix]]] = None,
        explicit: Optional[Callable[[int, np.ndarray], np.ndarray]] = None,
        callback: Optional[Callable[[int, np.ndarray], None]] = None,
        renormalize: bool = False,
    ) -> np.ndarray:
        """Résout l'EDP rétrogradement de ``T`` à ``0``. ``terminal`` est de forme ``(n_nodes,)`` ou ``(n_nodes, k)``."""
        V = np.array(terminal, dtype=float, copy=True)
        for n in range(self.nt - 1, -1, -1):
            if callback is not None:
                callback(n, V)
            E = implicit_op(n) if implicit_op is not None else None
            lu, R = self._operators(n, E)
            rhs = R @ V
            if explicit is not None:
                rhs = rhs + self.dt * explicit(n, V)
            V = lu.solve(rhs)
            if renormalize:
                V /= np.max(np.abs(V))
        return V

    def forward(
        self,
        implicit_op: Optional[Callable[[int], Optional[sparse.spmatrix]]] = None,
        explicit_lin: Optional[Callable[[int], sparse.spmatrix]] = None,
        store_levels: bool = False,
        renormalize: bool = False,
    ):
        """Adjoint discret exact de ``backward`` partant de la masse de Dirac en ``(x0, y0)``."""
        q = np.zeros(self.n_nodes)
        q[self.idx0] = 1.0
        levels = [q.copy()] if store_levels else None
        for n in range(self.nt):
            E = implicit_op(n) if implicit_op is not None else None
            lu, R = self._operators(n, E)
            z = lu.solve(q, trans="T")
            q_new = R.T @ z
            if explicit_lin is not None:
                q_new = q_new + self.dt * (explicit_lin(n).T @ z)
            q = q_new
            if renormalize:
                q /= np.sum(q)
            if store_levels:
                levels.append(q.copy())
        return q, levels

    def x_marginal(self, q: np.ndarray) -> np.ndarray:
        """Masses nodales en ``x`` obtenues en sommant ``q`` sur la dimension volatilité ``y``."""
        return q.reshape(self.nx, self.ny).sum(axis=1)

    def density_on(self, mass_x: np.ndarray, s_grid: np.ndarray) -> np.ndarray:
        """Convertit des masses nodales ``(nx,)`` en densité ``(Ns,)`` normalisée sur ``s_grid``."""
        dens = mass_x / (self.s_nodes * self.dx)
        p = np.interp(s_grid, self.s_nodes, dens, left=0.0, right=0.0)
        p = np.maximum(p, 1e-12)
        return p / np.sum(p * (s_grid[1] - s_grid[0]))

    def mass_from_density(self, s_grid: np.ndarray, mu: np.ndarray) -> np.ndarray:
        """Convertit une densité ``(Ns,)`` sur ``s_grid`` en masses nodales ``(nx,)`` normalisées."""
        mu_nodes = np.interp(self.s_nodes, s_grid, mu, left=0.0, right=0.0)
        m = np.maximum(mu_nodes * self.s_nodes * self.dx, 0.0)
        return m / np.sum(m)

    def pseudo_paths(self) -> np.ndarray:
        """Tableau ``(2, nx)`` ``[S0, s_nodes]`` compatible avec les fonctions de payoff ``fn(S)``."""
        return np.vstack([np.full(self.nx, self.params.S0), self.s_nodes])
