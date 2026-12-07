"""Interface abstraite commune aux solveurs MSB (A, B, C) et aux calibrateurs paramétriques (SABR, Heston, Bergomi)."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from msb.models.base import PriorModelParams
from msb.models.targets import MarketData, default_eval_strikes, normalize_marginals
from msb.types import CalibrationDiagnostics, CalibrationResult
from msb.utils.black_scholes import call_prices_from_density, implied_vol_curve


class BaseMSBSolver(ABC):
    """
    Contrat unifié pour tous les algorithmes de calibration d'options vanilles du repository :
    non-paramétriques entropiques (MSB A, B, C) comme paramétriques (SABR, Heston, Bergomi, rBergomi).

    Conventions communes à toutes les sous-classes :
        - ``params``           : ``PriorModelParams`` (``SABRParams``, ``HestonParams``, ``BergomiParams``, ``RoughBergomiParams``)
        - ``s_grid``           : grille 1D des prix spot, forme ``(Ns,)``
        - ``a_grid``           : grille 1D des volatilités, forme ``(Na,)``
        - ``target_marginals`` : accepté en ``(Ns,)`` ou ``(N, Ns)``, stocké normalisé en ``(N, Ns)``
        - ``eval_strikes``     : strikes d'évaluation des smiles, forme ``(Nk,)``
        - Toutes les volatilités implicites retournées par l'API sont en **décimal** (ex. ``0.20`` = 20 %).
    """

    code: str = ""
    name: str = ""
    category: str = "msb"
    default_iters: int = 25

    def __init__(
        self,
        params: PriorModelParams,
        s_grid: np.ndarray,
        a_grid: np.ndarray,
        target_marginals: Optional[np.ndarray] = None,
        *,
        eval_strikes: Optional[np.ndarray] = None,
    ):
        self.params = params
        self.maturities: Tuple[float, ...] = params.maturities
        self.N: int = params.N

        self.s_grid = np.asarray(s_grid, dtype=float)
        self.a_grid = np.asarray(a_grid, dtype=float)
        if self.s_grid.ndim != 1 or len(self.s_grid) < 2:
            raise ValueError("`s_grid` doit être un tableau 1D d'au moins 2 points.")
        if self.a_grid.ndim != 1 or len(self.a_grid) < 2:
            raise ValueError("`a_grid` doit être un tableau 1D d'au moins 2 points.")

        self.Ns: int = len(self.s_grid)
        self.Na: int = len(self.a_grid)
        self.ds: float = float(self.s_grid[1] - self.s_grid[0])
        self.da: float = float(self.a_grid[1] - self.a_grid[0])

        if target_marginals is not None:
            self.target_marginals: Optional[np.ndarray] = normalize_marginals(target_marginals, self.s_grid)
            if self.target_marginals.shape[0] != self.N:
                raise ValueError(
                    f"`target_marginals` contient {self.target_marginals.shape[0]} maturité(s), "
                    f"mais `params` en déclare {self.N}."
                )
        else:
            self.target_marginals = None

        if eval_strikes is not None:
            self.eval_strikes = np.asarray(eval_strikes, dtype=float)
        elif self.target_marginals is not None:
            self.eval_strikes = default_eval_strikes(self.s_grid, self.target_marginals[-1])
        else:
            self.eval_strikes = np.linspace(0.8 * params.S0, 1.2 * params.S0, 21)

        self.n_iter: int = 0

    @classmethod
    def from_market_data(cls, market: MarketData, **kwargs) -> "BaseMSBSolver":
        """Instancie le calibrateur directement à partir d'un objet ``MarketData``."""
        return cls(
            params=market.params,
            s_grid=market.s_grid,
            a_grid=market.a_grid,
            target_marginals=market.target_marginals,
            eval_strikes=market.eval_strikes,
            **kwargs,
        )

    def _resolve_maturity_idx(self, maturity_idx: int) -> int:
        idx = maturity_idx if maturity_idx >= 0 else self.N + maturity_idx
        if not (0 <= idx < self.N):
            raise IndexError(f"`maturity_idx={maturity_idx}` hors bornes pour N={self.N} maturité(s).")
        return idx

    # ======================================================= Méthodes abstraites
    @abstractmethod
    def iterate(self) -> None:
        """Exécute une itération externe de calibration."""

    @abstractmethod
    def finalize(self) -> None:
        """Post-traitement éventuel en fin de boucle d'optimisation."""

    @abstractmethod
    def is_converged(self) -> bool:
        """Indique si le critère d'arrêt propre au solveur est satisfait."""

    @abstractmethod
    def get_induced_density(self, maturity_idx: int = 0) -> np.ndarray:
        """Densité marginale calibrée ``(Ns,)`` sur ``s_grid`` à l'échéance ``maturity_idx``."""

    @abstractmethod
    def get_prior_density(self, maturity_idx: int = 0) -> np.ndarray:
        """Densité marginale initiale / sous P^0 ``(Ns,)`` sur ``s_grid`` à l'échéance ``maturity_idx``."""

    @abstractmethod
    def price_payoff(self, payoff_fn: Callable[[np.ndarray], np.ndarray], prior: bool = False) -> float:
        """
        Prix espéré de ``payoff_fn(S)``, où ``S`` est de forme ``(N + 1, n_samples)``
        (``S[0] = S0``, ``S[i+1] = S_{t_{i+1}}``, ``S[-1] = S_T``).
        """

    @abstractmethod
    def call_prices(
        self,
        strikes: Optional[np.ndarray] = None,
        maturity_idx: int = -1,
        prior: bool = False,
    ) -> np.ndarray:
        """Vecteur ``(Nk,)`` des prix de calls européens ``E[(S_{t_m} - K)^+]``."""

    @abstractmethod
    def hedge_ratio(self, maturity_idx: int = 0) -> np.ndarray:
        """Multiplicateur martingale ``Delta`` de forme ``(Ns, Na)`` sur ``(s_grid, a_grid)``."""

    @abstractmethod
    def compute_diagnostics(self) -> CalibrationDiagnostics:
        """Retourne un objet ``CalibrationDiagnostics`` au schéma identique pour tous les solveurs."""

    # =================================================== Méthodes concrètes communes
    def get_fitted_params(self) -> Dict[str, float]:
        """Paramètres scalaires calibrés (pour les modèles paramétriques ; vide pour les MSB non-paramétriques)."""
        return {}

    def get_all_induced_densities(self) -> np.ndarray:
        """Densités marginales calibrées sur toutes les échéances, de forme ``(N, Ns)``."""
        return np.vstack([self.get_induced_density(i) for i in range(self.N)])

    def get_all_prior_densities(self) -> np.ndarray:
        """Densités marginales initiales / P^0 sur toutes les échéances, de forme ``(N, Ns)``."""
        return np.vstack([self.get_prior_density(i) for i in range(self.N)])

    def model_ivs(
        self,
        strikes: Optional[np.ndarray] = None,
        maturity_idx: int = -1,
        prior: bool = False,
    ) -> np.ndarray:
        """Vecteur ``(Nk,)`` des volatilités implicites Black-Scholes (en décimal)."""
        m = self._resolve_maturity_idx(maturity_idx)
        k = self.eval_strikes if strikes is None else np.asarray(strikes, dtype=float)
        prices = self.call_prices(k, maturity_idx=m, prior=prior)
        return implied_vol_curve(prices, self.params.S0, k, self.maturities[m])

    def target_ivs(
        self,
        strikes: Optional[np.ndarray] = None,
        maturity_idx: int = -1,
    ) -> np.ndarray:
        """Vecteur ``(Nk,)`` des volatilités implicites cibles (en décimal)."""
        m = self._resolve_maturity_idx(maturity_idx)
        k = self.eval_strikes if strikes is None else np.asarray(strikes, dtype=float)
        if self.target_marginals is None:
            return np.full(len(k), np.nan, dtype=float)
        prices = call_prices_from_density(self.s_grid, self.target_marginals[m], k)
        return implied_vol_curve(prices, self.params.S0, k, self.maturities[m])

    def compute_marginal_l1_err(self) -> float:
        """Erreur ``L^1`` maximale sur les marginales ``max_i int |p_i(s) - mu_i(s)| ds``."""
        if self.target_marginals is None:
            return float("nan")
        errs = [
            float(np.sum(np.abs(self.get_induced_density(i) - self.target_marginals[i])) * self.ds)
            for i in range(self.N)
        ]
        return float(np.max(errs))

    def compute_max_iv_err(
        self, strikes: Optional[np.ndarray] = None, maturity_idx: int = -1
    ) -> float:
        """Erreur absolue maximale de volatilité implicite (en décimal) sur ``strikes``."""
        k = self.eval_strikes if strikes is None else np.asarray(strikes, dtype=float)
        err = np.abs(self.model_ivs(k, maturity_idx=maturity_idx) - self.target_ivs(k, maturity_idx=maturity_idx))
        return float(np.nanmax(err)) if np.any(np.isfinite(err)) else float("nan")

    def compute_rmse_iv_err(
        self, strikes: Optional[np.ndarray] = None, maturity_idx: int = -1
    ) -> float:
        """Erreur quadratique moyenne (RMSE) de volatilité implicite (en décimal) sur ``strikes``."""
        k = self.eval_strikes if strikes is None else np.asarray(strikes, dtype=float)
        diff = self.model_ivs(k, maturity_idx=maturity_idx) - self.target_ivs(k, maturity_idx=maturity_idx)
        valid = np.isfinite(diff)
        return float(np.sqrt(np.mean(diff[valid] ** 2))) if np.any(valid) else float("nan")

    def _build_result(
        self,
        elapsed: float,
        history: List[CalibrationDiagnostics],
        snapshots: Dict[int, np.ndarray],
    ) -> CalibrationResult:
        final_diag = self.compute_diagnostics()
        return CalibrationResult(
            solver_code=self.code,
            solver_name=self.name,
            n_iter=len(history),
            converged=self.is_converged(),
            elapsed_time=elapsed,
            s_grid=self.s_grid.copy(),
            densities=self.get_all_induced_densities(),
            prior_densities=self.get_all_prior_densities(),
            target_marginals=None if self.target_marginals is None else self.target_marginals.copy(),
            eval_strikes=self.eval_strikes.copy(),
            model_ivs=self.model_ivs(self.eval_strikes, maturity_idx=-1, prior=False),
            target_ivs=self.target_ivs(self.eval_strikes, maturity_idx=-1),
            prior_ivs=self.model_ivs(self.eval_strikes, maturity_idx=-1, prior=True),
            final_diagnostics=final_diag,
            history=history,
            snapshots=snapshots,
            category=self.category,
            fitted_params=self.get_fitted_params(),
        )

    def fit(
        self,
        n_iter: Optional[int] = None,
        snapshot_iters: Sequence[int] = (),
        verbose: bool = False,
    ) -> CalibrationResult:
        """Exécute la boucle complète de calibration et retourne un ``CalibrationResult`` standardisé."""
        max_iters = self.default_iters if n_iter is None else int(n_iter)
        snap_set = set(snapshot_iters)
        snapshots: Dict[int, np.ndarray] = {}
        if 0 in snap_set:
            snapshots[0] = self.get_induced_density(-1).copy()

        history: List[CalibrationDiagnostics] = []
        t0 = time.perf_counter()

        for step in range(1, max_iters + 1):
            self.iterate()
            diag = self.compute_diagnostics()
            history.append(diag)
            if step in snap_set:
                snapshots[step] = self.get_induced_density(-1).copy()

            if verbose:
                iv_bp = diag.max_iv_err * 1e4 if np.isfinite(diag.max_iv_err) else float("nan")
                print(
                    f"[{self.code}] iter {self.n_iter:3d} | L1={diag.max_marginal_l1_err:.4f} | "
                    f"Mart={diag.max_martingale_err:.2e} | MaxIV={iv_bp:.1f} bp"
                )
            if self.is_converged():
                break

        self.finalize()
        elapsed = time.perf_counter() - t0
        return self._build_result(elapsed, history, snapshots)


# Alias explicite couvrant aussi bien les solveurs MSB que les modèles paramétriques
BaseCalibrator = BaseMSBSolver
