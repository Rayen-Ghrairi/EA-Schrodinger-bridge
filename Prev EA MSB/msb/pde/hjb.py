"""Projection martingale exacte par équation HJB à hamiltonien de Huber (niveau interne de A et B)."""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import sparse

from msb.pde.grid import SABRGrid


def martingale_projection(
    grid: SABRGrid,
    terminal: np.ndarray,
    store_levels: bool = False,
    cfl: float = 0.9,
) -> Optional[dict]:
    """
    Calcule la mesure martingale la plus proche de P^0 au sens KL associée au potentiel terminal ``terminal`` :
        ``d_t u + L0 u + H(d_y u) = 0,   u(T) = terminal``
        ``H(p) = inf_{|b| <= b_max} [ b p + b^2 / (2c) ],   c = (1 - rho^2) nu^2``

    Puis propage la masse initiale par l'adjoint discret linéarisé ``H'(p) = b*(p)`` pour obtenir
    la loi jointe terminale ``q`` de ``(S_T, a_T)`` sous la mesure projetée.
    Retourne ``None`` si la passe rétrograde produit des valeurs non finies.
    """
    p = grid.params
    c = (1.0 - p.rho**2) * p.nu**2
    b_max = cfl * grid.dy / grid.dt
    drift = [None] * grid.nt

    def explicit(n: int, V: np.ndarray) -> np.ndarray:
        grad_y = grid.Dy @ V
        b = np.clip(-c * grad_y, -b_max, b_max)
        drift[n] = b
        return b * grad_y + b**2 / (2.0 * c)

    with np.errstate(over="ignore", invalid="ignore"):
        u0 = grid.backward(terminal, explicit=explicit)
    if not np.all(np.isfinite(u0)):
        return None

    def lin(n: int) -> sparse.spmatrix:
        return sparse.diags(drift[n]) @ grid.Dy

    q, levels = grid.forward(explicit_lin=lin, store_levels=store_levels)
    return {"u0": u0, "drift": drift, "q": q, "levels": levels, "c": c, "b_max": b_max}
