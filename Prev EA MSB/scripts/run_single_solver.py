#!/usr/bin/env python3
"""
Visualise l'évolution itération par itération d'un solveur unique (snapshots de densité,
convergence et smile de volatilité implicite) sur les 4 régimes de marché.

Exemples :
    python scripts/run_single_solver.py --algo C --no-show
    python scripts/run_single_solver.py --algo A --snapshots 1 4 --no-show
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from msb.benchmarks import plot_solver_evolution, run_comparison_suite
from msb.solvers import SOLVER_REGISTRY


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

    parser = argparse.ArgumentParser(description="Suivi pas-à-pas d'un solveur MSB sur les 4 cibles.")
    parser.add_argument("--algo", default="C", choices=list(SOLVER_REGISTRY.keys()))
    parser.add_argument("--configs", nargs="+", type=int, default=[1, 2, 3, 4, 5], choices=[1, 2, 3, 4, 5])
    parser.add_argument("--iters", type=int, default=None, help="Nombre maximal d'itérations.")
    parser.add_argument("--snapshots", nargs="*", type=int, default=[1, 4], help="Itérations intermédiaires tracées.")
    parser.add_argument("--paths", type=int, default=60_000, help="Nombre de trajectoires MC (si algo C).")
    parser.add_argument("--out", default=None, help="Chemin du graphique généré.")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()

    algo = args.algo.upper()
    iters = {algo: args.iters} if args.iters is not None else None
    out_file = args.out or f"outputs/msb_evolution_{algo}.png"

    results = run_comparison_suite(
        algos=(algo,),
        config_ids=tuple(args.configs),
        iters=iters,
        n_paths=args.paths,
        snapshot_iters=tuple(args.snapshots),
        verbose=True,
    )
    plot_solver_evolution(results, algo_code=algo, out_file=out_file, show=not args.no_show)


if __name__ == "__main__":
    main()
