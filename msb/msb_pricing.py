"""
Valorisation sous une MSB calibrée (algorithme A ou A2), sur la grille EDP.

Une MSB calibrée est entièrement décrite par le prior SABR et le DRIFT ADDITIONNEL du log-vol
b*(t, x, y) = clip(-(1 - rho^2) nu^2 d_y u, ±b_max) : sous P*,
    dx = -1/2 a^2 dt + a dW,     dy = (-1/2 nu^2 + b*) dt + nu dB.
`MSBModel` stocke ce drift pas de temps par pas de temps et donne :
  * les lois de (S, a) à chaque maturité (passe avant / adjointe),
  * les prix de calls européens,
  * les options forward-start  E[(S_T2 / S_T1 - k)^+], qui dépendent de la loi JOINTE de (S_T1, S_T2).

Forward-start sur grille : pour chaque noeud spot s_j, on propage le payoff (S_T2 - k s_j)^+ de T2 à T1
(toutes les colonnes j en une seule passe rétrograde batchée), on lit la valeur au noeud (s_j, a) à T1,
on divise par s_j, puis on intègre contre la loi de (S_T1, a_T1).

`glue_models` construit le modèle « deux calibrations 1-maturité recollées » de l'expérience 3 :
drift de la calibration T1 sur [0, T1], puis drift de la calibration T2 sur [T1, T2].
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
from scipy import sparse

from .msb_common import SABRGrid, martingale_projection


class MSBModel:
    def __init__(self, grid: SABRGrid, drifts: Sequence[np.ndarray], name: str = "MSB"):
        self.grid, self.drifts, self.name = grid, list(drifts), name
        g = grid
        q, levels = g.forward(
            explicit_lin=lambda n: sparse.diags(self.drifts[n]) @ g.Dy, store_levels=True
        )
        self.levels = levels                       # levels[k] = loi au noeud de temps k

    # ------------------------------------------------------------ constructeurs
    @classmethod
    def from_two_marginal(cls, cal, name="MSB (A2)"):
        terminal, jumps = cal._potentials(cal.omega)
        proj = martingale_projection(cal.grid, terminal, jumps=jumps)
        return cls(cal.grid, proj["drift"], name)

    @classmethod
    def from_single(cls, cal, name="MSB (A)"):
        proj = martingale_projection(cal.grid, cal.payoffs @ cal.omega)
        return cls(cal.grid, proj["drift"], name)

    @classmethod
    def prior(cls, grid: SABRGrid, name="Prior SABR"):
        return cls(grid, [np.zeros(grid.n_nodes)] * grid.nt, name)

    # ------------------------------------------------------------ prix
    def node(self, T: float) -> int:
        return int(np.argmin(np.abs(self.grid.times - T)))

    def call_prices(self, T: float, strikes) -> np.ndarray:
        q = self.levels[self.node(T)]
        return np.maximum(self.grid.s_flat[:, None] - np.asarray(strikes)[None, :], 0.0).T @ q

    def density(self, T: float) -> np.ndarray:
        return self.grid.x_marginal(self.levels[self.node(T)])

    def forward_start(self, T1: float, T2: float, ks) -> np.ndarray:
        g = self.grid
        k1, k2 = self.node(T1), self.node(T2)
        if k2 != g.nt:
            raise ValueError("Forward-start : T2 doit être la dernière maturité de la grille.")
        ks = np.asarray(ks, float)
        q = self.levels[k1].reshape(g.nx, g.ny)
        js = np.where(q.sum(axis=1) > 1e-10 * q.sum())[0]                 # noeuds spot chargés à T1
        s_ref = np.repeat(g.s_nodes[js], len(ks)) * np.tile(ks, len(js))   # strikes k * s_j
        terminal = np.maximum(g.s_flat[:, None] - s_ref[None, :], 0.0)     # (n_nodes, nj * nk)
        V = g.backward(terminal, explicit=lambda n, V: self.drifts[n][:, None] * (g.Dy @ V), stop_at=k1)
        V = V.reshape(g.nx, g.ny, len(js), len(ks))
        W = V[js, :, np.arange(len(js)), :] / g.s_nodes[js, None, None]   # (nj, ny, nk) : V au noeud (s_j, a)
        q = q[js]
        return np.einsum("ij,ijk->k", q, W) / self.levels[k1].sum()


def glue_models(grid: SABRGrid, early: MSBModel, late: MSBModel, T_switch: float, name="A x2 (recollé)"):
    """Drift de `early` pour t < T_switch, de `late` ensuite (au temps le plus proche de chaque grille)."""
    drifts = []
    for n in range(grid.nt):
        t_mid = 0.5 * (grid.times[n] + grid.times[n + 1])
        src = early if t_mid < T_switch else late
        mids = 0.5 * (src.grid.times[1:] + src.grid.times[:-1])
        drifts.append(src.drifts[int(np.argmin(np.abs(mids - t_mid)))])
    return MSBModel(grid, drifts, name)
