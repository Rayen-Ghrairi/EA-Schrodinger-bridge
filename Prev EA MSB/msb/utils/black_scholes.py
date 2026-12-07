"""Utilitaires financiers Black-Scholes (taux d'intérêt et dividendes nuls)."""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def bs_call_price(S: float, K: float, T: float, sigma: float) -> float:
    """Prix Black-Scholes d'un call européen à taux nul (``sigma`` en décimal, ex. ``0.20``)."""
    if T <= 0.0 or sigma <= 0.0:
        return float(max(S - K, 0.0))
    sqrt_T = np.sqrt(T)
    d1 = (np.log(S / K) + 0.5 * sigma**2 * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    return float(S * norm.cdf(d1) - K * norm.cdf(d2))


def implied_vol_call(price: float, S: float, K: float, T: float) -> float:
    """
    Volatilité implicite Black-Scholes d'un call européen (retournée en décimal, ex. ``0.20``).
    Retourne ``np.nan`` si le prix viole les bornes d'arbitrage ou sort de ``[1e-4, 3.0]``.
    """
    intrinsic = max(S - K, 0.0)
    if not np.isfinite(price) or price <= intrinsic + 1e-7 or price >= S:
        return float("nan")
    try:
        return float(brentq(lambda sig: bs_call_price(S, K, T, sig) - price, 1e-4, 3.0))
    except ValueError:
        return float("nan")


def implied_vol_curve(
    prices: np.ndarray, S: float, strikes: np.ndarray, T: float
) -> np.ndarray:
    """Vecteur ``(Nk,)`` des volatilités implicites en décimal pour un tableau de prix de calls."""
    return np.array(
        [implied_vol_call(float(c), S, float(K), T) for c, K in zip(prices, strikes)],
        dtype=float,
    )


def call_prices_from_density(
    s_grid: np.ndarray, density: np.ndarray, strikes: np.ndarray
) -> np.ndarray:
    """Intègre les prix de calls ``E[(S - K)^+]`` sous une densité discrétisée ``(Ns,)`` sur ``s_grid``."""
    ds = float(s_grid[1] - s_grid[0])
    payoffs = np.maximum(s_grid[:, None] - np.asarray(strikes, dtype=float)[None, :], 0.0)
    return (payoffs.T @ density) * ds
