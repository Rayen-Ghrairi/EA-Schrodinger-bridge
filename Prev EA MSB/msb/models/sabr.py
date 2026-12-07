"""Modèle SABR lognormal (beta = 1) : paramètres, formule de Hagan et simulation Monte-Carlo."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from msb.models.base import normalize_maturities


@dataclass(frozen=True)
class SABRParams:
    """
    Paramètres du modèle SABR lognormal (``beta = 1``, taux nuls) :
        ``dS_t = a_t S_t dW_t``,   ``da_t = nu a_t dB_t``,   ``d<W, B>_t = rho dt``.
    """

    S0: float = 100.0
    a0: float = 0.18
    nu: float = 0.35
    rho: float = -0.30
    T: float = 0.50
    maturities: Optional[Tuple[float, ...]] = None

    def __post_init__(self):
        mats = normalize_maturities(self.T, self.maturities)
        object.__setattr__(self, "maturities", mats)
        object.__setattr__(self, "T", mats[-1])

        if self.S0 <= 0.0 or self.a0 <= 0.0 or self.nu < 0.0:
            raise ValueError("Les paramètres S0 > 0, a0 > 0 et nu >= 0 sont requis.")
        if not (-1.0 < self.rho < 1.0):
            raise ValueError("La corrélation `rho` doit appartenir à (-1, 1).")

    @property
    def model_name(self) -> str:
        return "SABR"

    @property
    def N(self) -> int:
        return len(self.maturities)

    def simulate_paths(
        self,
        n_paths: int = 60_000,
        n_steps_per_period: int = 50,
        seed: int = 2026,
    ) -> Tuple[np.ndarray, np.ndarray]:
        return simulate_sabr_paths(self, n_paths=n_paths, n_steps_per_period=n_steps_per_period, seed=seed)


def hagan_sabr_iv(
    S0: float,
    strikes: np.ndarray,
    T: float,
    a0: float,
    nu: float,
    rho: float,
) -> np.ndarray:
    """
    Approximation asymptotique de Hagan et al. (2002) pour la volatilité implicite Black-Scholes
    du modèle SABR lognormal (``beta = 1``), retournée en décimal de forme ``(Nk,)``.
    """
    k = np.asarray(strikes, dtype=float)
    corr_term = 1.0 + (0.25 * rho * nu * a0 + (2.0 - 3.0 * rho**2) / 24.0 * nu**2) * T
    if nu < 1e-8:
        return np.full_like(k, a0 * corr_term, dtype=float)

    z = (nu / a0) * np.log(S0 / k)
    sqrt_term = np.sqrt(np.maximum(1.0 - 2.0 * rho * z + z**2, 1e-16))
    chi = np.log((sqrt_term + z - rho) / (1.0 - rho))
    ratio = np.where(
        np.abs(z) < 1e-6,
        1.0 - 0.5 * rho * z + (2.0 - 3.0 * rho**2) / 12.0 * z**2,
        z / np.where(np.abs(chi) < 1e-16, 1.0, chi),
    )
    return a0 * ratio * corr_term


def simulate_sabr_paths(
    params: SABRParams,
    n_paths: int = 60_000,
    n_steps_per_period: int = 50,
    seed: int = 2026,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simule le modèle SABR lognormal aux dates ``(0, t_1, ..., t_N)``.
    Retourne ``(S_paths, a_paths)``, chacun de forme ``(N + 1, n_paths)``.
    """
    rng = np.random.default_rng(seed)
    N = params.N
    S_paths = np.empty((N + 1, n_paths), dtype=float)
    a_paths = np.empty((N + 1, n_paths), dtype=float)
    S_paths[0] = params.S0
    a_paths[0] = params.a0

    one_m_rho2 = np.sqrt(1.0 - params.rho**2)
    S = np.full(n_paths, params.S0, dtype=float)
    a = np.full(n_paths, params.a0, dtype=float)

    t_prev = 0.0
    for i, t_curr in enumerate(params.maturities):
        dt = (t_curr - t_prev) / n_steps_per_period
        sqrt_dt = np.sqrt(dt)
        for _ in range(n_steps_per_period):
            z1 = rng.standard_normal(n_paths)
            z2 = rng.standard_normal(n_paths)
            dw_s = sqrt_dt * z1
            dw_a = sqrt_dt * (params.rho * z1 + one_m_rho2 * z2)
            S *= np.exp(-0.5 * a**2 * dt + a * dw_s)
            a *= np.exp(-0.5 * params.nu**2 * dt + params.nu * dw_a)
        S_paths[i + 1] = S
        a_paths[i + 1] = a
        t_prev = t_curr

    return S_paths, a_paths
