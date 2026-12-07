#!/usr/bin/env python3
"""
Script principal : compare les solveurs MSB (A, B, C) sur les régimes de marché de référence.

Exemples :
    python scripts/run_comparison.py
    python scripts/run_comparison.py --algos A C --configs 1 2
    python scripts/run_comparison.py --iters A=20 B=100 C=25 --no-show
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Iterable

# Permet l'exécution directe depuis la racine sans `pip install -e .` préalable
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from msb.benchmarks import plot_comparison_suite, run_comparison_suite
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
        description="Banc d'essai comparatif des algorithmes de calibration MSB (A, B, C)."
    )
    parser.add_argument(
        "--algos",
        nargs="+",
        default=["C", "A", "B"],
        choices=list(SOLVER_REGISTRY.keys()),
        help="Sous-ensemble d'algorithmes à exécuter (défaut : C A B).",
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        type=int,
        default=[1, 2, 3, 4, 5],
        choices=[1, 2, 3, 4, 5],
        help="Identifiants des configurations de marché (1 à 5).",
    )
    parser.add_argument(
        "--iters",
        nargs="*",
        help="Nombre max d'itérations par solveur, ex. --iters A=20 B=100 C=25",
    )
    parser.add_argument(
        "--paths",
        type=int,
        default=60_000,
        help="Nombre de trajectoires Monte-Carlo pour le solveur C (défaut : 60000).",
    )
    parser.add_argument(
        "--out",
        default="outputs/msb_universal_comparison.png",
        help="Chemin du fichier image généré.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="N'ouvre pas de fenêtre interactive matplotlib.",
    )
    args = parser.parse_args()

    results = run_comparison_suite(
        algos=tuple(args.algos),
        config_ids=tuple(args.configs),
        iters=_parse_iters(args.iters),
        n_paths=args.paths,
        verbose=True,
    )
    plot_comparison_suite(results, out_file=args.out, show=not args.no_show)


if __name__ == "__main__":
    main()
