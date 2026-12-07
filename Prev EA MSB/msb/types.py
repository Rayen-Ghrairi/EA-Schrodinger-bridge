"""Structures de données standardisées partagées par tous les solveurs MSB et modèles paramétriques."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterator, List

import numpy as np


@dataclass
class CalibrationDiagnostics:
    """
    Métriques de diagnostic uniformisées pour tous les solveurs MSB et calibrateurs paramétriques.

    Toutes les volatilités et erreurs de volatilité implicite sont exprimées en **décimal**
    (ex. ``0.0001`` = 1 point de base = 0.01 point de vol).
    Supporte à la fois l'accès par attribut (``diag.max_iv_err``) et l'accès dictionnaire (``diag["max_iv_err"]``).
    """

    n_iter: int
    max_marginal_l1_err: float
    max_martingale_err: float
    martingale_metric: str
    max_iv_err: float
    dual_value: float
    ess_ratio: float
    rmse_iv_err: float = float("nan")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def keys(self) -> Iterator[str]:
        return iter(self.to_dict().keys())

    def items(self):
        return self.to_dict().items()


@dataclass
class CalibrationResult:
    """
    Résultat complet d'une calibration d'options vanilles, identique pour les solveurs MSB (A, B, C)
    et pour les modèles paramétriques (SABR, Heston, Bergomi 1F, Rough Bergomi).

    Formes des tableaux retournés :
        - ``densities``       : ``(N, Ns)`` sur ``s_grid`` (intégrale = 1 sur chaque maturité)
        - ``prior_densities`` : ``(N, Ns)`` sur ``s_grid`` sous l'état initial / prior P^0
        - ``eval_strikes``    : ``(Nk,)`` strikes d'évaluation du smile
        - ``model_ivs``       : ``(Nk,)`` volatilités implicites calibrées (en décimal, à T)
        - ``target_ivs``      : ``(Nk,)`` volatilités implicites cibles (en décimal, à T)
        - ``prior_ivs``       : ``(Nk,)`` volatilités implicites initiales / prior (en décimal, à T)
    """

    solver_code: str
    solver_name: str
    n_iter: int
    converged: bool
    elapsed_time: float
    s_grid: np.ndarray
    densities: np.ndarray
    prior_densities: np.ndarray
    target_marginals: np.ndarray | None
    eval_strikes: np.ndarray
    model_ivs: np.ndarray
    target_ivs: np.ndarray
    prior_ivs: np.ndarray
    final_diagnostics: CalibrationDiagnostics
    history: List[CalibrationDiagnostics] = field(default_factory=list)
    snapshots: Dict[int, np.ndarray] = field(default_factory=dict)
    category: str = "msb"
    fitted_params: Dict[str, float] = field(default_factory=dict)

    @property
    def terminal_density(self) -> np.ndarray:
        """Densité marginale calibrée à l'échéance finale T, de forme ``(Ns,)``."""
        return self.densities[-1]

    @property
    def history_l1(self) -> np.ndarray:
        """Tableau ``(n_iter,)`` de l'erreur L1 marginale au fil des itérations."""
        return np.array([d.max_marginal_l1_err for d in self.history], dtype=float)

    @property
    def history_martingale(self) -> np.ndarray:
        """Tableau ``(n_iter,)`` de l'erreur martingale au fil des itérations."""
        return np.array([d.max_martingale_err for d in self.history], dtype=float)

    @property
    def history_iv_err(self) -> np.ndarray:
        """Tableau ``(n_iter,)`` de l'erreur max de vol implicite (en décimal)."""
        return np.array([d.max_iv_err for d in self.history], dtype=float)

    @property
    def history_rmse_iv(self) -> np.ndarray:
        """Tableau ``(n_iter,)`` de la RMSE de vol implicite (en décimal)."""
        return np.array([d.rmse_iv_err for d in self.history], dtype=float)
