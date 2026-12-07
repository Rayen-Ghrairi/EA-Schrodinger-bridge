"""
Tests d'interopérabilité vérifiant que l'ensemble du dépôt unifié partage des contrats homogènes :
  - les 5 calibrateurs MSB : A, A2, B, C, D (`msb.CALIBRATORS`, `msb.create_calibrator`),
  - les 5 modèles paramétriques : BS, SABR, Heston, Bergomi1F, rBergomi (`models.ALL_BENCHMARKS`),
  - les jeux de données synthétiques et SPX (`marketdata.load_dataset`).

Exécution :
    python -m unittest tests/test_interoperability.py -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from marketdata.market_data import ALL_DATASETS, load_dataset
from models.benchmarks import ALL_BENCHMARKS
from msb import CALIBRATORS, CalibrationResult, create_calibrator, simulate_sabr_paths


class TestUnifiedInteroperability(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ds = load_dataset("synth-term", n_strikes=11)
        cls.S_paths, cls.a_paths = simulate_sabr_paths(
            cls.ds.prior, cls.ds.maturities, n_paths=5_000, steps_per_year=40, seed=42
        )
        cls.test_strikes = np.array([90.0, 100.0, 110.0])
        cls.fs_ks = np.array([0.90, 1.00, 1.10])

    def test_all_msb_calibrators_share_uniform_interface(self) -> None:
        fast_kw = {
            "A": {"nx": 55, "ny": 18, "nt": 25},
            "A2": {"nx": 55, "ny": 18, "nt": 25},
            "B": {"nx": 55, "ny": 18, "nt": 25},
            "C": {"S_paths": self.S_paths, "a_paths": self.a_paths},
            "D": {"S_paths": self.S_paths, "a_paths": self.a_paths},
        }
        T1, T2 = self.ds.maturities[0], self.ds.maturities[-1]

        for code in CALIBRATORS:
            solver = create_calibrator(code, self.ds, **fast_kw[code])
            res = solver.fit(max_iter=4)
            self.assertIsInstance(res, CalibrationResult, msg=code)
            self.assertEqual(res.code, code)

            calls = solver.call_prices(T2, self.test_strikes)
            self.assertEqual(calls.shape, (len(self.test_strikes),), msg=code)
            self.assertTrue(np.all(np.isfinite(calls)), msg=code)

            ivs = solver.model_ivs_on(T2, self.test_strikes)
            self.assertEqual(ivs.shape, (len(self.test_strikes),), msg=code)

            dens = solver.get_induced_density(0)
            self.assertEqual(dens.shape, (len(self.ds.s_grid),), msg=code)

            diag = solver.compute_diagnostics()
            for key in ("max_martingale_err", "dual_value", "ess_ratio"):
                self.assertIn(key, diag, msg=f"{code} missing {key}")

            if code in ("A2", "C", "D"):
                fs = solver.forward_start(T1, T2, self.fs_ks)
                self.assertEqual(fs.shape, (len(self.fs_ks),), msg=code)
                self.assertTrue(np.all(np.isfinite(fs)), msg=code)

    def test_all_benchmark_models_share_uniform_interface(self) -> None:
        fast_kw = {
            "BS": {},
            "SABR": {"exact_pde": False},
            "Heston": {},
            "Bergomi1F": {"n_paths": 4_000, "steps_per_year": 40},
            "rBergomi": {"n_paths": 4_000, "steps_per_year": 30},
        }
        T1, T2 = self.ds.maturities[0], self.ds.maturities[-1]

        for key, cls in ALL_BENCHMARKS.items():
            model = cls.from_dataset(self.ds, **fast_kw[key])
            calls = model.call_prices(T2, self.test_strikes)
            self.assertEqual(calls.shape, (len(self.test_strikes),), msg=key)

            ivs = model.model_ivs(T2, self.test_strikes)
            self.assertEqual(ivs.shape, (len(self.test_strikes),), msg=key)

            fs = model.forward_start(T1, T2, self.fs_ks)
            self.assertEqual(fs.shape, (len(self.fs_ks),), msg=key)
            self.assertTrue(np.all(np.isfinite(fs)), msg=key)

            dens = model.density(T2, self.ds.s_grid)
            self.assertEqual(dens.shape, (len(self.ds.s_grid),), msg=key)

    def test_all_datasets_load_cleanly(self) -> None:
        for name in list(ALL_DATASETS) + ["synth-bimodal"]:
            ds = load_dataset(name, n_strikes=11)
            self.assertEqual(len(ds.maturities), 2, msg=name)
            self.assertEqual(ds.densities.shape, (2, len(ds.s_grid)), msg=name)
            self.assertEqual(len(ds.slices), 2, msg=name)


if __name__ == "__main__":
    unittest.main()
