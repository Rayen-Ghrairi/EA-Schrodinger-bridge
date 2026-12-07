"""
Bibliothèque MSB : moteur EDP commun, les quatre calibrateurs et la valorisation sous P*.

    msb_common            SABRParams, SABRGrid (EDP en (ln S, ln a)), martingale_projection (HJB)
    optimizer             C  — MartingaleSinkhorn : Sinkhorn sur poids Monte-Carlo
    optimizer_A           A  — DualHJBCalibrator : dual + Newton + HJB, une maturité
    optimizer_B           B  — PicardSinkhornPDE : itération de Picard sur la grille EDP
    optimizer_2marginals  A2 — TwoMarginalCalibrator : A pour plusieurs maturités
    msb_pricing           MSBModel : lois, calls et forward-start sous une MSB calibrée
"""
from .msb_common import SABRGrid, SABRParams, bs_call_price, implied_vol_call, martingale_projection
from .optimizer import MartingaleSinkhorn
from .optimizer_A import DualHJBCalibrator
from .optimizer_B import PicardSinkhornPDE
from .optimizer_2marginals import MaturitySlice, TwoMarginalCalibrator, calls_from_density
from .msb_pricing import MSBModel, glue_models
