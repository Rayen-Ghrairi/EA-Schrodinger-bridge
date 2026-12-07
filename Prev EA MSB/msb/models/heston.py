"""Modèle de Heston (1993) : fonction caractéristique stable, méthode COS exacte et simulation MC."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from msb.models.base import normalize_maturities


@dataclass(frozen=True)
class HestonParams:
    """
    Paramètres du modèle à volatilité stochastique de Heston (taux nuls) :
        ``dS_t = sqrt(V_t) S_t dW_t``
        ``dV_t = kappa (theta - V_t) dt + xi sqrt(V_t) dB_t``,   ``d<W, B>_t = rho dt``.

    Attributs :
        - ``v0``    : variance instantanée initiale (``a0 = sqrt(v0)``)
        - ``kappa`` : vitesse de retour à la moyenne
        - ``theta`` : variance de long terme
        - ``xi``    : volatilité de la variance (vol-of-var)
        - ``rho``   : corrélation spot / variance
    """

    S0: float = 100.0
    v0: float = 0.0324
    kappa: float = 2.0
    theta: float = 0.04
    xi: float = 0.50
    rho: float = -0.65
    T: float = 0.50
    maturities: Optional[Tuple[float, ...]] = None

    def __post_init__(self):
        mats = normalize_maturities(self.T, self.maturities)
        object.__setattr__(self, "maturities", mats)
        object.__setattr__(self, "T", mats[-1])

        if self.S0 <= 0.0 or self.v0 <= 0.0 or self.kappa <= 0.0 or self.theta <= 0.0 or self.xi < 0.0:
            raise ValueError("Paramètres Heston invalides (S0, v0, kappa, theta > 0 et xi >= 0 requis).")
        if not (-1.0 < self.rho < 1.0):
            raise ValueError("La corrélation `rho` doit appartenir à (-1, 1).")

    @property
    def model_name(self) -> str:
        return "Heston"

    @property
    def a0(self) -> float:
        """Volatilité initiale ``sqrt(v0)`` (en décimal)."""
        return float(np.sqrt(self.v0))

    @property
    def N(self) -> int:
        return len(self.maturities)

    def simulate_paths(
        self,
        n_paths: int = 60_000,
        n_steps_per_period: int = 50,
        seed: int = 2026,
    ) -> Tuple[np.ndarray, np.ndarray]:
        return simulate_heston_paths(self, n_paths=n_paths, n_steps_per_period=n_steps_per_period, seed=seed)


def heston_char_func(u: np.ndarray, T: float, params: HestonParams) -> np.ndarray:
    """
    Fonction caractéristique ``E[exp(i u ln(S_T / S_0))]`` sous la formulation « Little Heston Trap »
    (Albrecher et al., 2007), exempte de discontinuité de coupure complexe.
    """
    u_c = np.asarray(u, dtype=complex)
    v0, kappa, theta, xi, rho = params.v0, params.kappa, params.theta, params.xi, params.rho

    if xi < 1e-8:
        v_bar = theta + (v0 - theta) * (1.0 - np.exp(-kappa * T)) / (kappa * T)
        return np.exp(-0.5 * v_bar * T * (u_c**2 + 1j * u_c))

    beta = kappa - 1j * rho * xi * u_c
    d = np.sqrt(beta**2 + (xi**2) * (u_c**2 + 1j * u_c))
    # Assure Re(d) >= 0 pour |g| < 1
    d = np.where(np.real(d) < 0.0, -d, d)
    g = (beta - d) / (beta + d)
    exp_dT = np.exp(-d * T)

    C = (kappa * theta / xi**2) * ((beta - d) * T - 2.0 * np.log((1.0 - g * exp_dT) / (1.0 - g)))
    D = ((beta - d) / xi**2) * ((1.0 - exp_dT) / (1.0 - g * exp_dT))
    return np.exp(C + D * v0)


def _cos_expansion_coeffs(
    params: HestonParams, T: float, n_cos: int = 1024
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """Calcule l'intervalle de troncature ``[a, b]`` et les coefficients cosinus ``F_k`` de ``ln(S_T / S_0)``."""
    v_bar = params.theta + (params.v0 - params.theta) * (1.0 - np.exp(-params.kappa * T)) / (params.kappa * T)
    sigma_x = np.sqrt(max((v_bar + 0.25 * params.xi**2 * v_bar * T) * T, 1e-6))
    half_width = max(12.0 * sigma_x, 2.5)
    c1 = -0.5 * v_bar * T
    a, b = c1 - half_width, c1 + half_width

    k = np.arange(n_cos, dtype=float)
    omega = k * np.pi / (b - a)
    phi = heston_char_func(omega, T, params)
    F_k = (2.0 / (b - a)) * np.real(phi * np.exp(-1j * omega * a))
    F_k[0] *= 0.5
    return a, b, omega, F_k


def heston_call_prices(
    params: HestonParams,
    strikes: np.ndarray,
    T: Optional[float] = None,
    n_cos: int = 1024,
) -> np.ndarray:
    """Prix exacts de calls européens sous Heston par la méthode COS de Fang & Oosterlee (2008)."""
    T_val = params.T if T is None else float(T)
    K_arr = np.asarray(strikes, dtype=float)
    a, b, omega, F_k = _cos_expansion_coeffs(params, T_val, n_cos=n_cos)

    x_k = np.log(K_arr / params.S0)
    prices = np.empty_like(K_arr, dtype=float)

    low_mask = x_k <= a
    high_mask = x_k >= b
    mid_mask = ~(low_mask | high_mask)
    prices[low_mask] = params.S0 - K_arr[low_mask]
    prices[high_mask] = 0.0

    if np.any(mid_mask):
        c = x_k[mid_mask][:, None]  # (M_mid, 1)
        w = omega[None, :]          # (1, n_cos)

        cos_b = np.cos(w * (b - a))
        sin_b = np.sin(w * (b - a))
        cos_c = np.cos(w * (c - a))
        sin_c = np.sin(w * (c - a))

        chi = (
            np.exp(b) * (cos_b + w * sin_b) - np.exp(c) * (cos_c + w * sin_c)
        ) / (1.0 + w**2)

        psi = np.empty_like(chi)
        psi[:, 0] = b - c[:, 0]
        psi[:, 1:] = (sin_b[:, 1:] - sin_c[:, 1:]) / w[:, 1:]

        payoff_coeffs = params.S0 * chi - K_arr[mid_mask][:, None] * psi
        prices[mid_mask] = np.maximum(payoff_coeffs @ F_k, 0.0)

    return prices


def heston_density(
    params: HestonParams,
    s_grid: np.ndarray,
    T: Optional[float] = None,
    n_cos: int = 1024,
) -> np.ndarray:
    """Densité risque-neutre exacte de ``S_T`` évaluée sur ``s_grid`` par série de Fourier-cosinus."""
    T_val = params.T if T is None else float(T)
    s = np.asarray(s_grid, dtype=float)
    a, b, omega, F_k = _cos_expansion_coeffs(params, T_val, n_cos=n_cos)

    x = np.log(s / params.S0)
    inside = (x >= a) & (x <= b)
    dens = np.zeros_like(s, dtype=float)
    if np.any(inside):
        cos_mat = np.cos((x[inside, None] - a) * omega[None, :])
        f_x = np.maximum(cos_mat @ F_k, 0.0)
        dens[inside] = f_x / s[inside]

    ds = float(s[1] - s[0])
    dens = np.maximum(dens, 1e-12)
    return dens / np.sum(dens * ds)


def simulate_heston_paths(
    params: HestonParams,
    n_paths: int = 60_000,
    n_steps_per_period: int = 50,
    seed: int = 2026,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simule ``(S_t, sqrt(V_t))`` sous Heston par schéma log-Euler à troncature complète (Lord et al., 2010).
    Retourne ``(S_paths, a_paths)`` de forme ``(N + 1, n_paths)`` où ``a_paths = sqrt(max(V_t, 1e-8))``.
    """
    rng = np.random.default_rng(seed)
    N = params.N
    S_paths = np.empty((N + 1, n_paths), dtype=float)
    a_paths = np.empty((N + 1, n_paths), dtype=float)
    S_paths[0] = params.S0
    a_paths[0] = params.a0

    one_m_rho2 = np.sqrt(1.0 - params.rho**2)
    S = np.full(n_paths, params.S0, dtype=float)
    V = np.full(n_paths, params.v0, dtype=float)

    t_prev = 0.0
    for i, t_curr in enumerate(params.maturities):
        dt = (t_curr - t_prev) / n_steps_per_period
        sqrt_dt = np.sqrt(dt)
        for _ in range(n_steps_per_period):
            z1 = rng.standard_normal(n_paths)
            z2 = rng.standard_normal(n_paths)
            dw_s = sqrt_dt * z1
            dw_v = sqrt_dt * (params.rho * z1 + one_m_rho2 * z2)

            v_pos = np.maximum(V, 0.0)
            sqrt_v = np.sqrt(v_pos)
            S *= np.exp(-0.5 * v_pos * dt + sqrt_v * dw_s)
            V = V + params.kappa * (params.theta - v_pos) * dt + params.xi * sqrt_v * dw_v
        S_paths[i + 1] = S
        a_paths[i + 1] = np.sqrt(np.maximum(V, 1e-8))
        t_prev = t_curr

    return S_paths, a_paths
