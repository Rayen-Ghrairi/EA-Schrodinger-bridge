"""Conteneur de données de marché unifié et générateurs de densités / smiles synthétiques."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Optional, Sequence

import numpy as np
from scipy.stats import norm, t as student_t

from msb.models.base import PriorModelParams
from msb.utils.black_scholes import call_prices_from_density, implied_vol_curve


def normalize_marginals(target_marginals: np.ndarray, s_grid: np.ndarray) -> np.ndarray:
    """
    Valide et normalise des densités cibles ``(Ns,)`` ou ``(N, Ns)`` en un tableau ``(N, Ns)``
    strictement positif d'intégrale 1 sur ``s_grid`` pour chaque maturité.
    """
    arr = np.asarray(target_marginals, dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]
    elif arr.ndim != 2:
        raise ValueError("`target_marginals` doit être de forme `(Ns,)` ou `(N, Ns)`.")

    if arr.shape[1] != len(s_grid):
        raise ValueError(
            f"Dimension incohérente : `target_marginals` a {arr.shape[1]} colonnes vs len(s_grid)={len(s_grid)}."
        )

    ds = float(s_grid[1] - s_grid[0])
    out = np.maximum(arr.copy(), 1e-12)
    for i in range(out.shape[0]):
        out[i] /= np.sum(out[i] * ds)
    return out


def default_eval_strikes(
    s_grid: np.ndarray,
    terminal_density: np.ndarray,
    n_strikes: int = 21,
    q_low: float = 0.03,
    q_high: float = 0.97,
) -> np.ndarray:
    """Construit ``n_strikes`` strikes régulièrement espacés entre les quantiles ``q_low`` et ``q_high``."""
    ds = float(s_grid[1] - s_grid[0])
    cdf = np.cumsum(terminal_density) * ds
    cdf = cdf / cdf[-1]
    lo, hi = np.interp([q_low, q_high], cdf, s_grid)
    return np.linspace(float(lo), float(hi), n_strikes)


def svi_total_variance(
    k: np.ndarray,
    a: float,
    b: float,
    rho_svi: float,
    m: float,
    sigma_svi: float,
) -> np.ndarray:
    """Variance totale implicite SVI brute ``w(k) = sigma_BS^2(k) * T`` en fonction de ``k = ln(K / S0)``."""
    k_arr = np.asarray(k, dtype=float)
    return a + b * (rho_svi * (k_arr - m) + np.sqrt((k_arr - m) ** 2 + sigma_svi**2))


def svi_density(
    s_grid: np.ndarray,
    S0: float,
    a: float = 0.004,
    b: float = 0.095,
    rho_svi: float = -0.68,
    m: float = 0.03,
    sigma_svi: float = 0.16,
) -> np.ndarray:
    """
    Densité risque-neutre exacte sans arbitrage issue d'une surface SVI (formule de Gatheral & Jacquier, 2014).
    Vérifie analytiquement la positivité stricte de la fonction de Durrleman ``g(k) > 0`` (absence d'arbitrage papillon).
    """
    s = np.asarray(s_grid, dtype=float)
    k = np.log(s / S0)
    dk = k - m
    rad = np.sqrt(dk**2 + sigma_svi**2)

    w = a + b * (rho_svi * dk + rad)
    wp = b * (rho_svi + dk / rad)
    wpp = b * (sigma_svi**2) / (rad**3)

    g = (1.0 - 0.5 * k * wp / w) ** 2 - 0.25 * (wp**2) * (1.0 / w + 0.25) + 0.5 * wpp
    if np.any(g <= 0.0):
        raise ValueError("Les paramètres SVI fournis violent la condition d'absence d'arbitrage papillon (g(k) <= 0).")

    sqrt_w = np.sqrt(w)
    d_minus = -k / sqrt_w - 0.5 * sqrt_w
    dens = (g / (s * np.sqrt(2.0 * np.pi * w))) * np.exp(-0.5 * d_minus**2)

    # Recentrage fin de grille sur E[S_T] = S0 pour éliminer l'erreur de troncature aux bornes de s_grid
    ds = float(s[1] - s[0])
    dens = np.maximum(dens, 1e-12)
    dens /= np.sum(dens * ds)
    mean_s = float(np.sum(s * dens * ds))
    if abs(mean_s - S0) > 1e-6:
        dens *= (S0 / mean_s) ** ((s - S0) / 15.0)
        dens /= np.sum(dens * ds)
    return dens


@dataclass
class MarketData:
    """
    Spécification complète et interopérable d'un problème de calibration d'options vanilles.

    Accepte comme ``params`` n'importe quel modèle ``PriorModelParams`` (``SABRParams``, ``HestonParams``,
    ``BergomiParams`` ou ``RoughBergomiParams``).
    """

    params: PriorModelParams
    s_grid: np.ndarray
    a_grid: np.ndarray
    target_marginals: np.ndarray
    eval_strikes: Optional[np.ndarray] = None
    S_paths: Optional[np.ndarray] = None
    a_paths: Optional[np.ndarray] = None
    name: str = "Custom Market"

    def __post_init__(self):
        self.s_grid = np.asarray(self.s_grid, dtype=float)
        self.a_grid = np.asarray(self.a_grid, dtype=float)
        self.target_marginals = normalize_marginals(self.target_marginals, self.s_grid)
        if self.target_marginals.shape[0] != self.params.N:
            raise ValueError(
                f"Nombre de marginales ({self.target_marginals.shape[0]}) != params.N ({self.params.N})."
            )
        if self.eval_strikes is None:
            self.eval_strikes = default_eval_strikes(self.s_grid, self.target_marginals[-1])
        else:
            self.eval_strikes = np.asarray(self.eval_strikes, dtype=float)

    @property
    def ds(self) -> float:
        return float(self.s_grid[1] - self.s_grid[0])

    @property
    def da(self) -> float:
        return float(self.a_grid[1] - self.a_grid[0])

    def ensure_mc_paths(
        self, n_paths: int = 60_000, n_steps_per_period: int = 50, seed: int = 2026
    ) -> "MarketData":
        """Simule et met en cache ``S_paths`` et ``a_paths`` depuis ``self.params.simulate_paths``."""
        if self.S_paths is None or self.a_paths is None:
            self.S_paths, self.a_paths = self.params.simulate_paths(
                n_paths=n_paths, n_steps_per_period=n_steps_per_period, seed=seed
            )
        return self

    def with_target(
        self,
        target_marginals: np.ndarray,
        name: str = "Custom Market",
        eval_strikes: Optional[np.ndarray] = None,
    ) -> "MarketData":
        """Crée un nouveau ``MarketData`` partageant le même prior, les mêmes grilles et les mêmes chemins MC."""
        return replace(
            self,
            target_marginals=normalize_marginals(target_marginals, self.s_grid),
            eval_strikes=eval_strikes if eval_strikes is not None else self.eval_strikes,
            name=name,
        )

    def with_prior(
        self,
        prior_params: PriorModelParams,
        n_paths: Optional[int] = None,
        n_steps_per_period: int = 50,
        seed: int = 2026,
    ) -> "MarketData":
        """Remplace le modèle a priori ``P^0`` tout en conservant exactement la même cible de marché."""
        S_p, a_p = (None, None)
        if n_paths is not None:
            S_p, a_p = prior_params.simulate_paths(
                n_paths=n_paths, n_steps_per_period=n_steps_per_period, seed=seed
            )
        return replace(self, params=prior_params, S_paths=S_p, a_paths=a_p)

    def target_calls(
        self, strikes: Optional[np.ndarray] = None, maturity_idx: int = -1
    ) -> np.ndarray:
        """Prix de calls cibles ``(Nk,)`` intégrés sous ``target_marginals[maturity_idx]``."""
        k = self.eval_strikes if strikes is None else np.asarray(strikes, dtype=float)
        return call_prices_from_density(self.s_grid, self.target_marginals[maturity_idx], k)

    def target_ivs(
        self, strikes: Optional[np.ndarray] = None, maturity_idx: int = -1
    ) -> np.ndarray:
        """Smile de volatilité implicite cible ``(Nk,)`` en décimal."""
        k = self.eval_strikes if strikes is None else np.asarray(strikes, dtype=float)
        T_m = self.params.maturities[maturity_idx]
        return implied_vol_curve(self.target_calls(k, maturity_idx), self.params.S0, k, T_m)


def build_benchmark_targets(
    s_grid: np.ndarray,
    S0: float = 100.0,
    T: float = 0.50,
    include_spx_svi: bool = True,
) -> Dict[str, np.ndarray]:
    """
    Construit les configurations synthétiques de marché à 1 maturité (toutes centrées sur ``E[S_T] = S0``) :
        1. Vol Shift (log-normale plate 24 %)
        2. Skew Négatif (mélange régime calme / krach)
        3. Fat Tails (Student-t symétrique à queues lourdes)
        4. Bimodale (scénario d'événement binaire +/- 12 %)
        5. SPX SVI (surface SVI réaliste type S&P 500 à fort skew et courbure)
    Chaque entrée retourne un tableau normalisé de forme ``(1, Ns)``.
    """
    ds = float(s_grid[1] - s_grid[0])
    configs: Dict[str, np.ndarray] = {}

    # 1. Décalage pur de volatilité (24 % vs 18 % prior)
    sig1 = 0.24
    mu_1 = norm.pdf(np.log(s_grid / S0), loc=-0.5 * sig1**2 * T, scale=sig1 * np.sqrt(T)) / s_grid
    configs["1. Vol Shift (24% vs 18%)"] = normalize_marginals(mu_1, s_grid)

    # 2. Skew négatif marqué (mélange régime calme 19 % + krach 38 %)
    w_c, mu_c = 0.18, -0.08
    mu_n = np.log((1.0 - w_c * np.exp(mu_c)) / (1.0 - w_c))
    pdf_n = norm.pdf(np.log(s_grid / S0), loc=mu_n - 0.5 * 0.19**2 * T, scale=0.19 * np.sqrt(T)) / s_grid
    pdf_c = norm.pdf(np.log(s_grid / S0), loc=mu_c - 0.5 * 0.38**2 * T, scale=0.38 * np.sqrt(T)) / s_grid
    configs["2. Skew Négatif (Krach)"] = normalize_marginals((1.0 - w_c) * pdf_n + w_c * pdf_c, s_grid)

    # 3. Queues épaisses symétriques (Student-t df=4 + recentrage Esscher sur S0)
    df_t, scale_t = 4.0, 0.14 * np.sqrt(T)
    raw_t = student_t.pdf(np.log(s_grid / S0) / scale_t, df=df_t) / (s_grid * scale_t)
    raw_t /= np.sum(raw_t * ds)
    mean_raw = np.sum(s_grid * raw_t * ds)
    raw_t *= (S0 / mean_raw) ** ((s_grid - S0) / 10.0)
    configs["3. Fat Tails (Smile Convexe)"] = normalize_marginals(raw_t, s_grid)

    # 4. Distribution bimodale (événement binaire +/- 12 %)
    m_up, m_dn, sig_b = 112.0, 88.0, 0.09
    p_up = (S0 - m_dn) / (m_up - m_dn)
    pdf_up = norm.pdf(np.log(s_grid / m_up), loc=-0.5 * sig_b**2 * T, scale=sig_b * np.sqrt(T)) / s_grid
    pdf_dn = norm.pdf(np.log(s_grid / m_dn), loc=-0.5 * sig_b**2 * T, scale=sig_b * np.sqrt(T)) / s_grid
    configs["4. Bimodale (Événement Binaire)"] = normalize_marginals(
        p_up * pdf_up + (1.0 - p_up) * pdf_dn, s_grid
    )

    if include_spx_svi:
        # 5. Smile type S&P 500 réaliste (paramétrisation SVI sans arbitrage, échelle proportionnelle à T)
        scale_T = T / 0.50
        mu_svi = svi_density(
            s_grid,
            S0=S0,
            a=0.004 * scale_T,
            b=0.095 * scale_T,
            rho_svi=-0.68,
            m=0.03,
            sigma_svi=0.16,
        )
        configs["5. SPX Réaliste (SVI Fort Skew)"] = normalize_marginals(mu_svi, s_grid)

    return configs


def build_lognormal_marginals(
    s_grid: np.ndarray, S0: float, maturities: Sequence[float], vols: Sequence[float]
) -> np.ndarray:
    """Génère ``N`` marginales log-normales risque-neutres de forme ``(N, Ns)`` aux échéances données."""
    if len(maturities) != len(vols):
        raise ValueError("`maturities` et `vols` doivent avoir la même longueur.")
    raw = np.zeros((len(maturities), len(s_grid)), dtype=float)
    for i, (t_i, sig_i) in enumerate(zip(maturities, vols)):
        raw[i] = (
            norm.pdf(np.log(s_grid / S0), loc=-0.5 * sig_i**2 * t_i, scale=sig_i * np.sqrt(t_i)) / s_grid
        )
    return normalize_marginals(raw, s_grid)
