"""Modèles de Bergomi : Bergomi Markovien 1-facteur (2005) et Rough Bergomi (Bayer, Friz & Gatheral, 2016)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from numpy.polynomial.legendre import leggauss

from msb.models.base import normalize_maturities


@dataclass(frozen=True)
class BergomiParams:
    """
    Modèle de Bergomi Markovien à 1 facteur exponentiel (taux nuls, courbe de variance forward plate ``xi0``) :
        ``dX_t = -k X_t dt + dB_t``,   ``X_0 = 0``
        ``V_t  = xi0 * exp(eta X_t - 1/2 eta^2 Var(X_t))``,   ``Var(X_t) = (1 - e^{-2 k t}) / (2 k)``
        ``dS_t = sqrt(V_t) S_t dW_t``,   ``d<W, B>_t = rho dt``.
    """

    S0: float = 100.0
    xi0: float = 0.0324
    eta: float = 1.50
    k: float = 2.00
    rho: float = -0.60
    T: float = 0.50
    maturities: Optional[Tuple[float, ...]] = None

    def __post_init__(self):
        mats = normalize_maturities(self.T, self.maturities)
        object.__setattr__(self, "maturities", mats)
        object.__setattr__(self, "T", mats[-1])

        if self.S0 <= 0.0 or self.xi0 <= 0.0 or self.eta < 0.0 or self.k <= 0.0:
            raise ValueError("Paramètres Bergomi invalides (S0, xi0, k > 0 et eta >= 0 requis).")
        if not (-1.0 < self.rho < 1.0):
            raise ValueError("La corrélation `rho` doit appartenir à (-1, 1).")

    @property
    def model_name(self) -> str:
        return "Bergomi-1F"

    @property
    def a0(self) -> float:
        return float(np.sqrt(self.xi0))

    @property
    def N(self) -> int:
        return len(self.maturities)

    def simulate_paths(
        self,
        n_paths: int = 60_000,
        n_steps_per_period: int = 50,
        seed: int = 2026,
    ) -> Tuple[np.ndarray, np.ndarray]:
        return simulate_bergomi_paths(self, n_paths=n_paths, n_steps_per_period=n_steps_per_period, seed=seed)


@dataclass(frozen=True)
class RoughBergomiParams:
    """
    Modèle Rough Bergomi (Bayer, Friz & Gatheral, 2016) à exposant de Hurst ``H in (0, 1/2)`` :
        ``W_tilde_t^H = sqrt(2 H) int_0^t (t - u)^{H - 1/2} dB_u``,   ``Var(W_tilde_t^H) = t^{2 H}``
        ``V_t = xi0 * exp(eta W_tilde_t^H - 1/2 eta^2 t^{2 H})``
        ``dS_t = sqrt(V_t) S_t (rho dB_t + sqrt(1 - rho^2) dW_perp_t)``.
    """

    S0: float = 100.0
    xi0: float = 0.0324
    eta: float = 1.80
    H: float = 0.10
    rho: float = -0.70
    T: float = 0.50
    maturities: Optional[Tuple[float, ...]] = None

    def __post_init__(self):
        mats = normalize_maturities(self.T, self.maturities)
        object.__setattr__(self, "maturities", mats)
        object.__setattr__(self, "T", mats[-1])

        if self.S0 <= 0.0 or self.xi0 <= 0.0 or self.eta < 0.0:
            raise ValueError("Paramètres rBergomi invalides (S0, xi0 > 0 et eta >= 0 requis).")
        if not (0.01 <= self.H < 0.50):
            raise ValueError("L'exposant de Hurst `H` doit appartenir à [0.01, 0.50).")
        if not (-1.0 < self.rho < 1.0):
            raise ValueError("La corrélation `rho` doit appartenir à (-1, 1).")

    @property
    def model_name(self) -> str:
        return "rBergomi"

    @property
    def a0(self) -> float:
        return float(np.sqrt(self.xi0))

    @property
    def N(self) -> int:
        return len(self.maturities)

    def simulate_paths(
        self,
        n_paths: int = 60_000,
        n_steps_per_period: int = 50,
        seed: int = 2026,
    ) -> Tuple[np.ndarray, np.ndarray]:
        return simulate_rbergomi_paths(self, n_paths=n_paths, n_steps_per_period=n_steps_per_period, seed=seed)


def _ou_variance(k: float, t: float) -> float:
    if k * t < 1e-7:
        return t * (1.0 - k * t)
    return float((1.0 - np.exp(-2.0 * k * t)) / (2.0 * k))


def simulate_bergomi_paths(
    params: BergomiParams,
    n_paths: int = 60_000,
    n_steps_per_period: int = 50,
    seed: int = 2026,
    z_b: Optional[np.ndarray] = None,
    z_perp: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simule Bergomi Markovien 1F avec transition gaussienne exacte sur ``X_t`` et schéma log-Euler martingale sur ``S_t``.
    Accepte des aléas gaussiens pré-tirés ``(z_b, z_perp)`` de forme ``(total_steps, n_paths)`` pour
    la calibration par nombres aléatoires communs (CRN).
    """
    N = params.N
    total_steps = N * n_steps_per_period
    if z_b is None or z_perp is None:
        rng = np.random.default_rng(seed)
        half = n_paths // 2
        zb_h = rng.standard_normal((total_steps, half))
        zp_h = rng.standard_normal((total_steps, half))
        z_b = np.concatenate([zb_h, -zb_h], axis=1)
        z_perp = np.concatenate([zp_h, -zp_h], axis=1)
        if z_b.shape[1] < n_paths:
            z_b = np.concatenate([z_b, rng.standard_normal((total_steps, 1))], axis=1)
            z_perp = np.concatenate([z_perp, rng.standard_normal((total_steps, 1))], axis=1)

    S_paths = np.empty((N + 1, n_paths), dtype=float)
    a_paths = np.empty((N + 1, n_paths), dtype=float)
    S_paths[0] = params.S0
    a_paths[0] = params.a0

    one_m_rho2 = np.sqrt(1.0 - params.rho**2)
    log_S = np.full(n_paths, np.log(params.S0), dtype=float)
    X = np.zeros(n_paths, dtype=float)
    V = np.full(n_paths, params.xi0, dtype=float)

    t_prev = 0.0
    step_idx = 0
    for i, t_curr in enumerate(params.maturities):
        dt = (t_curr - t_prev) / n_steps_per_period
        sqrt_dt = np.sqrt(dt)
        exp_k = np.exp(-params.k * dt)
        std_ou = np.sqrt(_ou_variance(params.k, dt))

        for _ in range(n_steps_per_period):
            zb = z_b[step_idx]
            zp = z_perp[step_idx]
            step_idx += 1

            # Mise à jour exacte martingale en log-spot avec la variance adaptée V_{t_m}
            dw_s = sqrt_dt * (params.rho * zb + one_m_rho2 * zp)
            log_S += -0.5 * V * dt + np.sqrt(V) * dw_s

            # Transition OU exacte pour X_{t_{m+1}} (corrélée via le même incrément zb sur le pas fin)
            t_next = t_prev + dt
            X = exp_k * X + std_ou * zb
            var_x = _ou_variance(params.k, t_next)
            V = params.xi0 * np.exp(params.eta * X - 0.5 * (params.eta**2) * var_x)
            t_prev = t_next

        S_paths[i + 1] = np.exp(log_S)
        a_paths[i + 1] = np.sqrt(np.maximum(V, 1e-10))
        t_prev = t_curr

    return S_paths, a_paths


def rbergomi_cholesky_factor(time_grid: np.ndarray, H: float) -> np.ndarray:
    """
    Construit le facteur de Cholesky exact ``L`` ``(2n, 2n)`` de la loi jointe gaussienne
    ``(W_tilde_{t_1}^H, ..., W_tilde_{t_n}^H, dB_1, ..., dB_n)`` sur ``time_grid = (0, t_1, ..., t_n)``.
    """
    t = np.asarray(time_grid[1:], dtype=float)
    dt = np.diff(time_grid)
    n = len(t)
    cov = np.zeros((2 * n, 2 * n), dtype=float)

    # Quadrature de Gauss-Legendre à 32 points pour Cov(W_tilde_t^H, W_tilde_s^H), s < t
    gl_nodes, gl_weights = leggauss(32)
    u_01 = 0.5 * (gl_nodes + 1.0)
    w_01 = 0.5 * gl_weights

    for i in range(n):
        ti = t[i]
        cov[i, i] = ti ** (2.0 * H)
        for j in range(i):
            sj = t[j]
            # Changement de variable v = 1 - u/sj pour éliminer la singularité en u = sj :
            # int_0^s (t - u)^{H-1/2} (s - u)^{H-1/2} du = (1/(H+1/2)) s^{H+1/2} int_0^1 (t - s + s z^{1/(H+1/2)})^{H-1/2} dz
            alpha = H + 0.5
            s_part = (sj**alpha) / alpha
            u_vals = sj * (1.0 - u_01 ** (1.0 / alpha))
            val = 2.0 * H * s_part * float(np.sum(w_01 * (ti - u_vals) ** (H - 0.5)))
            cov[i, j] = cov[j, i] = val

    # Bloc croisé Cov(W_tilde_{t_i}^H, B_{t_j} - B_{t_{j-1}})
    alpha = H + 0.5
    pref = np.sqrt(2.0 * H) / alpha
    t_starts = time_grid[:-1]
    t_ends = time_grid[1:]
    for i in range(n):
        ti = t[i]
        for j in range(i + 1):
            upper = min(ti, t_ends[j])
            c_ij = pref * ((ti - t_starts[j]) ** alpha - max(ti - upper, 0.0) ** alpha)
            cov[i, n + j] = cov[n + j, i] = c_ij

    # Bloc diagonal Cov(dB_i, dB_j)
    for j in range(n):
        cov[n + j, n + j] = dt[j]

    # Régularisation infime pour garantir la définie-positivité numérique
    cov += 1e-13 * np.eye(2 * n)
    return np.linalg.cholesky(cov)


def simulate_rbergomi_paths(
    params: RoughBergomiParams,
    n_paths: int = 30_000,
    n_steps_per_period: int = 40,
    seed: int = 2026,
    z_joint: Optional[np.ndarray] = None,
    z_perp: Optional[np.ndarray] = None,
    chol_factor: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simule Rough Bergomi par factorisation de Cholesky exacte du processus de Volterra fractionnaire.
    Accepte ``z_joint`` ``(2 * total_steps, n_paths)`` et ``z_perp`` ``(total_steps, n_paths)`` pour CRN.
    """
    N = params.N
    total_steps = N * n_steps_per_period

    # Construction de la grille temporelle complète passant exactement par chaque maturité
    segments = []
    t_prev = 0.0
    for t_curr in params.maturities:
        segments.append(np.linspace(t_prev, t_curr, n_steps_per_period + 1)[1:])
        t_prev = t_curr
    time_grid = np.concatenate([[0.0], *segments])

    L = rbergomi_cholesky_factor(time_grid, params.H) if chol_factor is None else chol_factor

    if z_joint is None or z_perp is None:
        rng = np.random.default_rng(seed)
        half = n_paths // 2
        zj_h = rng.standard_normal((2 * total_steps, half))
        zp_h = rng.standard_normal((total_steps, half))
        z_joint = np.concatenate([zj_h, -zj_h], axis=1)
        z_perp = np.concatenate([zp_h, -zp_h], axis=1)
        if z_joint.shape[1] < n_paths:
            z_joint = np.concatenate([z_joint, rng.standard_normal((2 * total_steps, 1))], axis=1)
            z_perp = np.concatenate([z_perp, rng.standard_normal((total_steps, 1))], axis=1)

    correlated = L @ z_joint
    W_tilde = correlated[:total_steps]  # (total_steps, n_paths) aux dates t_1 .. t_n
    dB = correlated[total_steps:]       # (total_steps, n_paths) sur [t_{m-1}, t_m]

    dt_vec = np.diff(time_grid)[:, None]
    sqrt_dt_vec = np.sqrt(dt_vec)
    one_m_rho2 = np.sqrt(1.0 - params.rho**2)

    # Variance aux noeuds t_0, t_1, ..., t_{n-1} (adaptée au début de chaque pas)
    t_nodes = time_grid[1:, None]
    V_after = params.xi0 * np.exp(params.eta * W_tilde - 0.5 * (params.eta**2) * (t_nodes ** (2.0 * params.H)))
    V_start = np.vstack([np.full((1, n_paths), params.xi0), V_after[:-1]])

    dW_s = params.rho * dB + one_m_rho2 * (sqrt_dt_vec * z_perp)
    d_log_S = -0.5 * V_start * dt_vec + np.sqrt(V_start) * dW_s

    S_paths = np.empty((N + 1, n_paths), dtype=float)
    a_paths = np.empty((N + 1, n_paths), dtype=float)
    S_paths[0] = params.S0
    a_paths[0] = params.a0

    log_S = np.full(n_paths, np.log(params.S0), dtype=float)
    for i in range(N):
        sl = slice(i * n_steps_per_period, (i + 1) * n_steps_per_period)
        log_S = log_S + np.sum(d_log_S[sl], axis=0)
        S_paths[i + 1] = np.exp(log_S)
        a_paths[i + 1] = np.sqrt(np.maximum(V_after[(i + 1) * n_steps_per_period - 1], 1e-10))

    return S_paths, a_paths
