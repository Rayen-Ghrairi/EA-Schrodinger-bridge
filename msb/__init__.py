"""
Bibliothèque MSB unifiée : moteur EDP, cinq calibrateurs interopérables et valorisation sous P*.

    base                  BaseMSBCalibrator, CalibrationResult, simulate_sabr_paths
    msb_common            SABRParams, SABRGrid (EDP en (ln S, ln a)), martingale_projection (HJB)
    optimizer_A           A  — DualHJBCalibrator : dual + Newton + HJB, une maturité (EDP)
    optimizer_2marginals  A2 — TwoMarginalCalibrator : A étendu à N >= 1 maturités (EDP)
    optimizer_B           B  — PicardSinkhornPDE : Sinkhorn / Picard sur la grille EDP
    optimizer             C  — MartingaleSinkhorn : Sinkhorn sur poids Monte-Carlo (densité lissée)
    optimizer_D           D  — DualMCSolver : dual L-BFGS-B sur calls en Monte-Carlo (Guyon / HL19)
    msb_pricing           MSBModel : lois, calls et forward-start sous une MSB calibrée
"""
from .base import BaseMSBCalibrator, CalibrationResult, simulate_sabr_paths
from .msb_common import SABRGrid, SABRParams, bs_call_price, implied_vol_call, martingale_projection
from .msb_pricing import MSBModel, glue_models
from .optimizer import MartingaleSinkhorn
from .optimizer_2marginals import MaturitySlice, TwoMarginalCalibrator, calls_from_density, check_calendar_arbitrage
from .optimizer_A import DualHJBCalibrator
from .optimizer_B import PicardSinkhornPDE
from .optimizer_D import DualMCSolver
from .optimizer_E import ColeHopfSinkhornPDE

CALIBRATORS = {
    "A": DualHJBCalibrator,
    "A2": TwoMarginalCalibrator,
    "B": PicardSinkhornPDE,
    "C": MartingaleSinkhorn,
    "D": DualMCSolver,
    "E": ColeHopfSinkhornPDE,
}


def create_calibrator(code: str, dataset, **kwargs) -> BaseMSBCalibrator:
    """Instancie n'importe quel calibrateur MSB ('A', 'A2', 'B', 'C', 'D') depuis un ``Dataset``."""
    key = code.strip().upper()
    if key not in CALIBRATORS:
        raise KeyError(f"Calibrateur MSB inconnu '{code}'. Choix : {list(CALIBRATORS)}.")
    return CALIBRATORS[key].from_dataset(dataset, **kwargs)


__all__ = [
    "BaseMSBCalibrator",
    "CalibrationResult",
    "simulate_sabr_paths",
    "SABRGrid",
    "SABRParams",
    "bs_call_price",
    "implied_vol_call",
    "martingale_projection",
    "DualHJBCalibrator",
    "TwoMarginalCalibrator",
    "PicardSinkhornPDE",
    "MartingaleSinkhorn",
    "DualMCSolver",
    "ColeHopfSinkhornPDE",
    "MaturitySlice",
    "calls_from_density",
    "check_calendar_arbitrage",
    "MSBModel",
    "glue_models",
    "CALIBRATORS",
    "create_calibrator",
]
