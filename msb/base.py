"""
Socle d'interopérabilité partagé par tous les calibrateurs MSB (A, A2, B, C, D).

Expose :
  - ``CalibrationResult``    : objet de sortie unifié retourné par ``solver.fit()``
  - ``simulate_sabr_paths``  : simulateur SABR multi-maturités partagé par C, D et les expériences
  - ``BaseMSBCalibrator``    : mixin commun offrant ``calibrate()``, ``fit()``, ``model_ivs_on()``
                               et une interface uniforme (``from_dataset``, ``call_prices``,
                               ``forward_start``, ``get_induced_density``, ``compute_diagnostics``).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .msb_common import SABRParams, implied_vol_call


@dataclass
class CalibrationResult:
    """Résultat standardisé retourné par ``solver.fit()`` pour n'importe quel calibrateur MSB."""

    code: str
    name: str
    maturities: List[float]
    n_iter: int
    converged: bool
    elapsed_time: float
    kl: float
    ess_ratio: float
    diagnostics: Dict[str, float]
    history: List[Dict[str, float]] = field(default_factory=list)


def simulate_sabr_paths(
    params: SABRParams,
    maturities: Sequence[float],
    n_paths: int = 60_000,
    steps_per_year: int = 200,
    seed: int = 2026,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simule le prior SABR lognormal aux dates ``(0, T_1, ..., T_N)``.
    Retourne ``(S_paths, a_paths)``, chacun de forme ``(N + 1, n_paths)``.
    """
    rng = np.random.default_rng(seed)
    S = np.full(n_paths, params.S0, dtype=float)
    a = np.full(n_paths, params.a0, dtype=float)
    rows_S, rows_a, t_prev = [S.copy()], [a.copy()], 0.0
    sq = np.sqrt(1.0 - params.rho**2)
    for T in maturities:
        n = max(1, int(round((T - t_prev) * steps_per_year)))
        dt = (T - t_prev) / n
        sqrt_dt = np.sqrt(dt)
        for _ in range(n):
            z1, z2 = rng.standard_normal((2, n_paths))
            S = S * np.exp(-0.5 * a**2 * dt + a * sqrt_dt * z1)
            a = a * np.exp(-0.5 * params.nu**2 * dt + params.nu * sqrt_dt * (params.rho * z1 + sq * z2))
        rows_S.append(S.copy())
        rows_a.append(a.copy())
        t_prev = float(T)
    return np.vstack(rows_S), np.vstack(rows_a)


class BaseMSBCalibrator:
    """
    Classe de base / mixin assurant l'interopérabilité des 5 calibrateurs MSB (A, A2, B, C, D).

    Interface commune garantie :
        - ``cls.from_dataset(dataset, **kwargs)`` -> instance prête à calibrer
        - ``iterate()`` / ``finalize()`` / ``is_converged()``
        - ``calibrate(max_iter=..., verbose=...)`` -> ``self``
        - ``fit(max_iter=..., verbose=...)`` -> ``CalibrationResult``
        - ``call_prices(T, strikes, prior=False)`` -> ``ndarray (Nk,)``
        - ``model_ivs_on(T, strikes, prior=False)`` -> ``ndarray (Nk,)`` (en décimal)
        - ``get_induced_density(i=0, prior=False)`` -> ``ndarray (Ns,)``
        - ``compute_diagnostics()`` -> ``Dict[str, float]``
    """

    code: str = ""
    name: str = ""
    default_iters: int = 30

    def is_converged(self) -> bool:
        return False

    def finalize(self):
        pass

    def calibrate(self, max_iter: Optional[int] = None, verbose: bool = False):
        """Boucle complète d'itération ; retourne ``self``."""
        n_max = self.default_iters if max_iter is None else int(max_iter)
        for _ in range(n_max):
            if self.is_converged():
                break
            self.iterate()
            if verbose:
                d = self.compute_diagnostics()
                print(
                    f"[{self.code}] iter {getattr(self, 'n_iter', 0):3d} | "
                    f"mart={d.get('max_martingale_err', float('nan')):.2e} | "
                    f"kl={d.get('dual_value', float('nan')):.4f}",
                    flush=True,
                )
        self.finalize()
        return self

    def fit(self, max_iter: Optional[int] = None, verbose: bool = False) -> CalibrationResult:
        """Exécute la calibration et retourne un ``CalibrationResult`` standardisé."""
        t0 = time.perf_counter()
        n_max = self.default_iters if max_iter is None else int(max_iter)
        history: List[Dict[str, float]] = []
        for _ in range(n_max):
            if self.is_converged():
                break
            self.iterate()
            history.append(self.compute_diagnostics())
        self.finalize()
        elapsed = time.perf_counter() - t0
        diag = self.compute_diagnostics()
        mats = list(getattr(self, "maturities", [self.params.T]))
        return CalibrationResult(
            code=self.code,
            name=self.name,
            maturities=mats,
            n_iter=int(getattr(self, "n_iter", len(history))),
            converged=bool(self.is_converged()),
            elapsed_time=elapsed,
            kl=float(diag.get("dual_value", float("nan"))),
            ess_ratio=float(diag.get("ess_ratio", float("nan"))),
            diagnostics=diag,
            history=history,
        )

    def model_ivs_on(self, T: float, strikes: np.ndarray, prior: bool = False) -> np.ndarray:
        """Volatilités implicites Black-Scholes (en décimal) aux strikes donnés à la maturité ``T``."""
        k = np.asarray(strikes, dtype=float)
        S0 = float(self.params.S0) if hasattr(self, "params") else 100.0
        prices = self.call_prices(T, k, prior=prior)
        return np.array([implied_vol_call(float(c), S0, float(ki), float(T)) for c, ki in zip(prices, k)])
