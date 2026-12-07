#!/usr/bin/env python3
"""
Banc d'essai central du projet : compare la calibration par Pont de Schrödinger Martingale
(solveurs A, B, C) face aux modèles à volatilité stochastique paramétriques classiques
(SABR, Heston, Bergomi 1F, Rough Bergomi) sur 5 formes synthétiques de marginales et de smiles
(inspiré de Henry-Labordère 2019 et Guyon SPX).

Génère par défaut :
  1. outputs/models_vs_msb_smiles.png    : densités, convergences et smiles par régime
  2. outputs/models_vs_msb_tradeoff.png  : compromis précision marginale / smile vs martingale
  3. outputs/msb_prior_sensitivity.png   : (avec --study-priors) impact du choix du prior P^0 sur MSB-C

Exemples :
    python scripts/run_models_vs_msb.py --no-show
    python scripts/run_models_vs_msb.py --methods A C SABR HESTON BERGOMI RBERGOMI --configs 2 4 5 --no-show
    python scripts/run_models_vs_msb.py --study-priors --prior-config 5 --no-show
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from msb.benchmarks import (
    build_benchmark_markets,
    plot_comparison_suite,
    plot_marginal_vs_martingale_tradeoff,
    plot_prior_sensitivity,
    run_comparison_suite,
    run_prior_sensitivity_study,
)
from msb.solvers import SOLVER_REGISTRY


def _parse_iters(items: Iterable[str] | None) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for it in items or []:
        k, v = it.split("=")
        out[k.strip().upper()] = int(v)
    return out


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

    parser = argparse.ArgumentParser(
        description="Comparaison globale : Solveurs MSB (A, B, C) vs Modèles paramétriques (SABR, Heston, Bergomi, rBergomi)."
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["D", "C", "HESTON", "BERGOMI", "RBERGOMI", "SABR"],
        choices=list(SOLVER_REGISTRY.keys()),
        help="Méthodes à comparer (défaut : D C HESTON BERGOMI RBERGOMI SABR ; ajouter A B pour les EDP MSB).",
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        type=int,
        default=[1, 2, 3, 4, 5],
        choices=[1, 2, 3, 4, 5],
        help="Régimes synthétiques : 1=VolShift, 2=SkewKrach, 3=FatTails, 4=Bimodale, 5=SPX_SVI.",
    )
    parser.add_argument(
        "--iters",
        nargs="*",
        help="Surcharge d'itérations par méthode, ex. --iters A=20 B=100 HESTON=30",
    )
    parser.add_argument(
        "--paths",
        type=int,
        default=50_000,
        help="Nombre de trajectoires MC pour MSB-C (défaut : 50000).",
    )
    parser.add_argument(
        "--study-priors",
        action="store_true",
        help="Exécute en plus l'étude de sensibilité au prior P^0 (SABR vs Heston vs Bergomi vs rBergomi) pour MSB-C.",
    )
    parser.add_argument(
        "--prior-config",
        type=int,
        default=5,
        choices=[1, 2, 3, 4, 5],
        help="Configuration cible utilisée pour --study-priors (défaut : 5 = SPX SVI).",
    )
    parser.add_argument(
        "--out-dir",
        default="outputs",
        help="Dossier de sauvegarde des figures (défaut : outputs).",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Mode rapide : grilles allégées, SABR en Hagan analytique (sans EDP) et budgets MC réduits.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="N'ouvre pas de fenêtre interactive matplotlib.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    n_paths = min(args.paths, 25_000) if args.fast else args.paths
    solver_kwargs = None
    iters = _parse_iters(args.iters)
    if args.fast:
        fast_iters = {"A": 18, "B": 60, "C": 20, "D": 60, "SABR": 20, "HESTON": 25, "BERGOMI": 8, "RBERGOMI": 8}
        iters = {**fast_iters, **iters}
        solver_kwargs = {
            "A": {"nx": 101, "ny": 30, "nt": 50},
            "B": {"nx": 101, "ny": 30, "nt": 50},
            "SABR": {"exact_pde": False},
            "BERGOMI": {"opt_paths": 8_000, "eval_paths": 20_000, "n_steps_per_period": 25},
            "RBERGOMI": {"opt_paths": 6_000, "eval_paths": 15_000, "n_steps_per_period": 20},
        }

    need_mc = any(SOLVER_REGISTRY[m.upper()].requires_mc_paths for m in args.methods)
    markets = build_benchmark_markets(
        config_ids=tuple(args.configs),
        include_mc_paths=need_mc,
        n_paths=n_paths,
    )

    suite_results = run_comparison_suite(
        algos=tuple(args.methods),
        markets=markets,
        iters=iters,
        solver_kwargs=solver_kwargs,
        n_paths=n_paths,
        verbose=True,
    )

    show = not args.no_show
    plot_comparison_suite(suite_results, out_file=out_dir / "models_vs_msb_smiles.png", show=show)
    plot_marginal_vs_martingale_tradeoff(
        suite_results, out_file=out_dir / "models_vs_msb_tradeoff.png", show=show
    )

    if args.study_priors:
        prior_mkts = build_benchmark_markets(config_ids=(args.prior_config,), include_mc_paths=False)
        target_mkt = next(iter(prior_mkts.values()))
        prior_results = run_prior_sensitivity_study(
            target_mkt, n_paths=args.paths, verbose=True
        )
        plot_prior_sensitivity(
            prior_results,
            title=f"Sensibilité de MSB-D (Dual MC) au choix du prior $P^0$ — {target_mkt.name}",
            out_file=out_dir / "msb_prior_sensitivity.png",
            show=show,
        )


if __name__ == "__main__":
    main()
