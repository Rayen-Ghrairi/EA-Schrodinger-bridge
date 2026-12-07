"""Registre et exports unifiés des solveurs MSB (A, B, C) et des calibrateurs paramétriques (SABR, Heston, Bergomi)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple, Type

from msb.models.targets import MarketData
from msb.solvers.base import BaseCalibrator, BaseMSBSolver
from msb.solvers.bergomi_calibrator import BergomiCalibrator, RoughBergomiCalibrator
from msb.solvers.dual_hjb import DualHJBCalibrator, DualHJBSolver
from msb.solvers.dual_mc import DualMCSolver
from msb.solvers.heston_calibrator import HestonCalibrator
from msb.solvers.sabr_calibrator import SABRCalibrator
from msb.solvers.sinkhorn_mc import MartingaleSinkhorn, MartingaleSinkhornMCSolver
from msb.solvers.sinkhorn_pde import PicardSinkhornPDE, PicardSinkhornPDESolver


@dataclass(frozen=True)
class SolverSpec:
    """Métadonnées d'enregistrement d'un solveur ou modèle paramétrique pour les bancs d'essai."""

    code: str
    label: str
    category: str  # "msb" ou "parametric"
    color: str
    linestyle: str
    marker: str
    cls: Type[BaseMSBSolver]
    default_iters: int
    requires_mc_paths: bool = False


MSB_SOLVER_CODES: Tuple[str, ...] = ("A", "B", "C", "D")
PARAMETRIC_MODEL_CODES: Tuple[str, ...] = ("SABR", "HESTON", "BERGOMI", "RBERGOMI")

SOLVER_REGISTRY: Dict[str, SolverSpec] = {
    "A": SolverSpec(
        code="A",
        label=DualHJBSolver.name,
        category="msb",
        color="#27ae60",
        linestyle="-",
        marker="o",
        cls=DualHJBSolver,
        default_iters=DualHJBSolver.default_iters,
        requires_mc_paths=False,
    ),
    "B": SolverSpec(
        code="B",
        label=PicardSinkhornPDESolver.name,
        category="msb",
        color="#8e44ad",
        linestyle="-",
        marker="s",
        cls=PicardSinkhornPDESolver,
        default_iters=PicardSinkhornPDESolver.default_iters,
        requires_mc_paths=False,
    ),
    "C": SolverSpec(
        code="C",
        label=MartingaleSinkhornMCSolver.name,
        category="msb",
        color="#2980b9",
        linestyle="-",
        marker="^",
        cls=MartingaleSinkhornMCSolver,
        default_iters=MartingaleSinkhornMCSolver.default_iters,
        requires_mc_paths=True,
    ),
    "D": SolverSpec(
        code="D",
        label=DualMCSolver.name,
        category="msb",
        color="#c0392b",
        linestyle="-",
        marker="*",
        cls=DualMCSolver,
        default_iters=DualMCSolver.default_iters,
        requires_mc_paths=True,
    ),
    "SABR": SolverSpec(
        code="SABR",
        label=SABRCalibrator.name,
        category="parametric",
        color="#e67e22",
        linestyle="-.",
        marker="D",
        cls=SABRCalibrator,
        default_iters=SABRCalibrator.default_iters,
        requires_mc_paths=False,
    ),
    "HESTON": SolverSpec(
        code="HESTON",
        label=HestonCalibrator.name,
        category="parametric",
        color="#16a085",
        linestyle="-.",
        marker="v",
        cls=HestonCalibrator,
        default_iters=HestonCalibrator.default_iters,
        requires_mc_paths=False,
    ),
    "BERGOMI": SolverSpec(
        code="BERGOMI",
        label=BergomiCalibrator.name,
        category="parametric",
        color="#d35400",
        linestyle=":",
        marker="P",
        cls=BergomiCalibrator,
        default_iters=BergomiCalibrator.default_iters,
        requires_mc_paths=False,
    ),
    "RBERGOMI": SolverSpec(
        code="RBERGOMI",
        label=RoughBergomiCalibrator.name,
        category="parametric",
        color="#34495e",
        linestyle=":",
        marker="X",
        cls=RoughBergomiCalibrator,
        default_iters=RoughBergomiCalibrator.default_iters,
        requires_mc_paths=False,
    ),
}


def create_solver(code: str, market: MarketData, **kwargs) -> BaseMSBSolver:
    """Instancie n'importe quel solveur MSB ou modèle paramétrique à partir d'un ``MarketData``."""
    key = code.strip().upper()
    if key not in SOLVER_REGISTRY:
        raise KeyError(f"Méthode inconnue '{code}'. Choix disponibles : {list(SOLVER_REGISTRY)}.")
    return SOLVER_REGISTRY[key].cls.from_market_data(market, **kwargs)


__all__ = [
    "BaseMSBSolver",
    "BaseCalibrator",
    "DualHJBSolver",
    "DualHJBCalibrator",
    "DualMCSolver",
    "PicardSinkhornPDESolver",
    "PicardSinkhornPDE",
    "MartingaleSinkhornMCSolver",
    "MartingaleSinkhorn",
    "SABRCalibrator",
    "HestonCalibrator",
    "BergomiCalibrator",
    "RoughBergomiCalibrator",
    "SolverSpec",
    "MSB_SOLVER_CODES",
    "PARAMETRIC_MODEL_CODES",
    "SOLVER_REGISTRY",
    "create_solver",
]
