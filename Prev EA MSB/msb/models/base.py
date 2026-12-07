"""Protocole commun à tous les modèles stochastiques a priori P^0 (SABR, Heston, Bergomi, rBergomi)."""

from __future__ import annotations

from typing import Protocol, Tuple, runtime_checkable

import numpy as np


@runtime_checkable
class PriorModelParams(Protocol):
    """
    Interface minimale partagée par les paramètres de tout modèle dynamique P^0.

    Permet d'utiliser indifféremment ``SABRParams``, ``HestonParams``, ``BergomiParams``
    ou ``RoughBergomiParams`` dans ``MarketData`` et dans le solveur Monte-Carlo MSB-C.
    """

    @property
    def model_name(self) -> str: ...

    @property
    def S0(self) -> float: ...

    @property
    def a0(self) -> float: ...

    @property
    def T(self) -> float: ...

    @property
    def maturities(self) -> Tuple[float, ...]: ...

    @property
    def N(self) -> int: ...

    def simulate_paths(
        self,
        n_paths: int = 60_000,
        n_steps_per_period: int = 50,
        seed: int = 2026,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simule ``n_paths`` trajectoires de ``(S_t, sigma_t)`` aux dates ``(0, t_1, ..., t_N)``,
        où ``sigma_t`` est la volatilité spot instantanée (en décimal), chacune de forme ``(N + 1, n_paths)``.
        """
        ...


def normalize_maturities(T: float, maturities: Tuple[float, ...] | None) -> Tuple[float, ...]:
    """Valide et normalise ``T`` ou ``maturities`` en un tuple strictement croissant ``(t_1, ..., t_N)``."""
    if maturities is None:
        mats = (float(T),)
    else:
        mats = tuple(float(t) for t in maturities)
        if len(mats) == 0:
            raise ValueError("`maturities` ne peut pas être vide.")
        if any(t <= 0.0 for t in mats) or list(mats) != sorted(mats) or len(set(mats)) != len(mats):
            raise ValueError("`maturities` doit être strictement croissante et positive : 0 < t_1 < ... < t_N.")
    if mats[-1] <= 0.0:
        raise ValueError("L'échéance finale `T` doit être strictement positive.")
    return mats
