"""
Expériences de comparaison (voir docs/EXPERIMENT_PLAN.md, section « Experiments run »).

  E1 — Optimiseurs      : A, B, C sur la dernière maturité ; A2 et C sur les deux maturités.
  E2 — Modèles          : MSB (A2) contre Black-Scholes, Heston et Bergomi 1 facteur,
                          sur les vanilles (dans et hors échantillon) et les options forward-start.
  E3 — Joint contre x2  : MSB à deux maturités (A2) contre deux calibrations à une maturité (A)
                          appliquées séparément à T1 et T2, puis recollées.

Chaque jeu de données est traité par un processus indépendant qui écrit results/<jeu>.pkl ;
`--report` fusionne ensuite tous les .pkl en tableaux (results/*.csv, results/REPORT.md) et figures.

Exemples :
    python experiments/run_experiments.py --datasets synth-term              # les 3 expériences sur un jeu
    python experiments/run_experiments.py --datasets spx --exps E2 E3
    python experiments/run_experiments.py --report                           # tableaux + figures
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # racine du projet, pour importer msb/, models/, marketdata/
from typing import Dict, List

import numpy as np

from models.benchmarks import BENCHMARKS, RoughBergomiModel, SABRModel, bs_vega
from marketdata.market_data import ALL_DATASETS, HESTON_TRUE, S0, Dataset, load_dataset, strikes_from_density, heston_calls
from msb.msb_common import SABRGrid, SABRParams, bs_call_price, implied_vol_call
from msb.msb_pricing import MSBModel, glue_models
from msb.optimizer import MartingaleSinkhorn
from msb.optimizer_2marginals import TwoMarginalCalibrator, calls_from_density
from msb.optimizer_A import DualHJBCalibrator
from msb.optimizer_B import PicardSinkhornPDE
from msb.optimizer_D import DualMCSolver

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
FS_KS = np.array([0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15])   # strikes relatifs des forward-start
GRID = dict(nx=161, ny=48, nt=100)


# ==============================================================================
# 0. Outils communs
# ==============================================================================
def ivs(prices, strikes, T, S=S0):
    return np.array([implied_vol_call(c, S, K, T) for c, K in zip(prices, strikes)])


def iv_error_stats(model_iv, target_iv) -> Dict[str, float]:
    """Erreurs en points de base de vol (1 bp = 0.01% de vol)."""
    e = (np.asarray(model_iv) - np.asarray(target_iv)) * 1e4
    e = e[np.isfinite(e)]
    return {"rmse_bp": float(np.sqrt(np.mean(e ** 2))), "max_bp": float(np.max(np.abs(e)))}


def oos_strikes(ds: Dataset, i: int, n: int = 41) -> np.ndarray:
    """Strikes hors échantillon : quantiles 2 %-98 % (les cibles couvrent 5 %-95 %)."""
    return strikes_from_density(ds.densities[i], n, quantiles=(0.02, 0.98))


def true_ivs(ds: Dataset, i: int, strikes) -> np.ndarray:
    """Vérité terrain : densité cible (synthétique) ou lissage SVI (SPX)."""
    T = ds.maturities[i]
    if ds.name == "spx":
        from marketdata.market_data import _svi_total_variance
        w = _svi_total_variance(np.log(np.asarray(strikes) / S0), *ds.quotes[i]["svi"])
        return np.sqrt(np.maximum(w, 1e-8) / T)
    return ivs(calls_from_density(ds.s_grid, ds.densities[i], strikes), strikes, T)


def simulate_sabr(params: SABRParams, maturities, M=60_000, steps_per_year=200, seed=2026):
    """Chemins du prior SABR aux dates 0, T_1, ..., T_N (pour l'algorithme C)."""
    rng = np.random.default_rng(seed)
    S, a = np.full(M, params.S0), np.full(M, params.a0)
    rows_S, rows_a, t_prev = [S.copy()], [a.copy()], 0.0
    sq = np.sqrt(1 - params.rho ** 2)
    for T in maturities:
        n = max(1, int(round((T - t_prev) * steps_per_year)))
        dt = (T - t_prev) / n
        for _ in range(n):
            z1, z2 = rng.standard_normal((2, M))
            S = S * np.exp(-0.5 * a ** 2 * dt + a * np.sqrt(dt) * z1)
            a = a * np.exp(-0.5 * params.nu ** 2 * dt + params.nu * np.sqrt(dt) * (params.rho * z1 + sq * z2))
        rows_S.append(S.copy())
        rows_a.append(a.copy())
        t_prev = T
    return np.vstack(rows_S), np.vstack(rows_a)


def c_kl(solver) -> float:
    """KL(P* | P^0) pour des poids Monte-Carlo : sum_m w_m log(M w_m)."""
    w = solver.weights
    w = w[w > 0]
    return float(np.sum(w * np.log(solver.M * w)))


def _eval_D_single(ds: Dataset, S_paths: np.ndarray, a_paths: np.ndarray) -> Dict:
    T = ds.maturities[-1]
    sl = ds.slices[-1]
    tgt = ds.target_ivs(len(ds.slices) - 1)
    t0 = time.perf_counter()
    D1 = DualMCSolver(
        replace(ds.prior, T=T), [sl], ds.s_grid, ds.a_grid,
        S_paths=S_paths[[0, -1]], a_paths=a_paths[[0, -1]],
    )
    D1.calibrate(max_iter=60, verbose=False)
    elapsed = time.perf_counter() - t0
    diag = D1.compute_diagnostics()
    model_iv = ivs(D1.call_prices(T, sl.strikes), sl.strikes, T)
    return {
        **iv_error_stats(model_iv, tgt),
        "iters": D1.n_iter,
        "time": elapsed,
        "kl": diag["dual_value"],
        "mart_err": diag["max_martingale_err"],
        "err_curve": (model_iv - tgt) * 1e4,
    }


def _eval_D_double(ds: Dataset, S_paths: np.ndarray, a_paths: np.ndarray):
    t0 = time.perf_counter()
    D2 = DualMCSolver(ds.prior, ds.slices, ds.s_grid, ds.a_grid, S_paths=S_paths, a_paths=a_paths)
    D2.calibrate(max_iter=80, verbose=False)
    elapsed = time.perf_counter() - t0
    diag = D2.compute_diagnostics()
    e1_double = {"time": elapsed, "iters": D2.n_iter, "kl": diag["dual_value"], "ess": diag["ess_ratio"], "per_T": []}
    for i, s in enumerate(ds.slices):
        m_iv = ivs(D2.call_prices(s.T, s.strikes), s.strikes, s.T)
        e1_double["per_T"].append({
            **iv_error_stats(m_iv, ds.target_ivs(i)),
            "err_curve": (m_iv - ds.target_ivs(i)) * 1e4,
            "mart_err": diag[f"martingale_err_{i}"],
        })
    e2_entry = {
        **model_report(ds, D2.call_prices, D2.forward_start),
        "time": elapsed,
        "n_params": len(D2.x),
        "kl": diag["dual_value"],
        "ess": diag["ess_ratio"],
    }
    return D2, elapsed, e1_double, e2_entry


def _eval_D_calibrated_prior(ds: Dataset, h_model, b_model, n_paths: int = 60_000):
    """Sélectionne le meilleur prior (Heston vs Bergomi 1F) par RMSE in-sample et calibre D dessus."""
    def _mean_in_rmse(m):
        errs = [
            iv_error_stats(ivs(m.call_prices(sl.T, sl.strikes), sl.strikes, sl.T), ds.target_ivs(i))["rmse_bp"]
            for i, sl in enumerate(ds.slices)
        ]
        return float(np.mean(errs))

    candidates = [("Heston", h_model), ("Bergomi 1F", b_model)]
    best_name, best_model = min(candidates, key=lambda kv: _mean_in_rmse(kv[1]))

    t0 = time.perf_counter()
    S_paths, a_paths = best_model.sample_paths(n_paths=n_paths, seed=2026)
    prior_p = replace(ds.prior, a0=float(a_paths[0, 0]), T=ds.maturities[-1])
    D_star = DualMCSolver(prior_p, ds.slices, ds.s_grid, ds.a_grid, S_paths=S_paths, a_paths=a_paths)
    D_star.calibrate(max_iter=80, verbose=False)
    elapsed = time.perf_counter() - t0 + float(best_model.calib_time)
    diag = D_star.compute_diagnostics()
    entry = {
        **model_report(ds, D_star.call_prices, D_star.forward_start),
        "time": elapsed,
        "n_params": len(D_star.x),
        "kl": diag["dual_value"],
        "ess": diag["ess_ratio"],
        "prior_used": best_name,
    }
    return best_name, diag, entry


def _eval_A_calibrated_prior(ds: Dataset) -> Dict:
    """Calibre SABR (Hagan) sur les deux maturités puis lance A2 (EDP) depuis ce prior pré-calibré."""
    sabr_m = SABRModel(exact_pde=False).calibrate(ds.slices)
    prior_tag = f"SABR(a0={sabr_m.p['a0']:.2f}, nu={sabr_m.p['nu']:.2f}, rho={sabr_m.p['rho']:.2f})"
    print(f"  [A*] {ds.name}: démarrage sur {prior_tag}...", flush=True)
    t0 = time.perf_counter()
    # Grille 101x30x60 (~4-5x plus rapide sur lu.solve tout en gardant la précision au bp près)
    fast_grid = dict(nx=101, ny=30, nt=60)
    A_star = TwoMarginalCalibrator(sabr_m.sabr_params, ds.slices, ds.s_grid, ds.a_grid, **fast_grid)
    A_star.calibrate(max_iter=15, verbose=True)
    elapsed = time.perf_counter() - t0 + float(sabr_m.calib_time)
    msb_a_star = MSBModel.from_two_marginal(A_star, "MSB (A*)")
    return {
        **model_report(ds, msb_a_star.call_prices, msb_a_star.forward_start),
        "time": elapsed,
        "n_params": len(A_star.omega),
        "kl": float(A_star.state["psi"]),
        "prior_used": prior_tag,
    }


def ensure_method_D(res: Dict[str, Dict], save: bool = True) -> Dict[str, Dict]:
    """
    Complète les résultats existants (.pkl) avec :
      - ``D`` dans E1 (1 et 2 maturités) et ``MSB (D)`` dans E2 (prior SABR neutre),
      - ``MSB (D*)`` dans E2 (meilleur prior pré-calibré entre Heston et Bergomi 1F),
      - ``MSB (A*)`` dans E2 (A2 sur prior SABR pré-calibré conjointement),
      - ``Rough Bergomi`` dans E2.
    """
    for name, r in res.items():
        need_e1_1 = "E1" in r and "D" not in r["E1"].get("single", {})
        need_e1_2 = "E1" in r and "D" not in r["E1"].get("double", {})
        need_e2_d = "E2" in r and "MSB (D)" not in r["E2"]
        need_e2_ds = "E2" in r and "MSB (D*)" not in r["E2"]
        need_e2_as = "E2" in r and "MSB (A*)" not in r["E2"]
        need_e2_rb = "E2" in r and "Rough Bergomi" not in r["E2"]
        if not (need_e1_1 or need_e1_2 or need_e2_d or need_e2_ds or need_e2_as or need_e2_rb):
            continue
        ds = load_dataset(name)
        if need_e1_1 or need_e1_2 or need_e2_d:
            S_paths, a_paths = simulate_sabr(ds.prior, ds.maturities)
            if need_e1_1:
                r["E1"]["single"]["D"] = _eval_D_single(ds, S_paths, a_paths)
            if need_e1_2 or need_e2_d:
                _, _, e1_d, e2_d = _eval_D_double(ds, S_paths, a_paths)
                if need_e1_2:
                    r["E1"]["double"]["D"] = e1_d
                if need_e2_d:
                    r["E2"]["MSB (D)"] = e2_d
        if need_e2_ds:
            h_mod = BENCHMARKS["Heston"]().calibrate(ds.slices)
            b_mod = BENCHMARKS["Bergomi1F"]().calibrate(ds.slices)
            best_name, diag, e2_ds = _eval_D_calibrated_prior(ds, h_mod, b_mod)
            r["E2"]["MSB (D*)"] = e2_ds
            print(
                f"  [D*] {name}: prior={best_name} | KL={diag['dual_value']:.4f} | ESS={diag['ess_ratio']:.1%}",
                flush=True,
            )
        if need_e2_as:
            e2_as = _eval_A_calibrated_prior(ds)
            r["E2"]["MSB (A*)"] = e2_as
            print(
                f"  [A*] {name}: prior={e2_as['prior_used']} | KL={e2_as['kl']:.4f} ({e2_as['time']:.1f} s)",
                flush=True,
            )
        if need_e2_rb:
            rb = RoughBergomiModel().calibrate(ds.slices)
            r["E2"]["Rough Bergomi"] = {
                **model_report(ds, rb.call_prices, rb.forward_start),
                "time": rb.calib_time,
                "n_params": rb.n_params,
                "params": {"eta": rb.eta, "H": rb.H, "rho": rb.rho, "xi": list(rb.xis)},
            }
            print(f"  [rBergomi] {name}: H={rb.H:.3f}, eta={rb.eta:.2f}, rho={rb.rho:.2f} ({rb.calib_time:.1f} s)", flush=True)
        if save:
            os.makedirs(RESULTS, exist_ok=True)
            pickle.dump(r, open(os.path.join(RESULTS, f"{name}.pkl"), "wb"))
    return res


# ==============================================================================
# 1. E1 — Comparaison des optimiseurs
# ==============================================================================
def run_E1(ds: Dataset, ctx: Dict) -> Dict:
    out = {"single": {}, "double": {}}
    T = ds.maturities[-1]
    sl = ds.slices[-1]
    tgt = ds.target_ivs(len(ds.slices) - 1)
    params = replace(ds.prior, T=T)

    # --- une maturité : A, B, C
    def finish(name, solver, n_iter, t0, price_fn, kl, mart):
        model_iv = ivs([price_fn(K) for K in sl.strikes], sl.strikes, T)
        out["single"][name] = {**iv_error_stats(model_iv, tgt), "iters": n_iter, "time": time.perf_counter() - t0,
                               "kl": kl, "mart_err": mart, "err_curve": (model_iv - tgt) * 1e4}
        print(f"  E1 {name:3s} 1 mat : rmse {out['single'][name]['rmse_bp']:7.1f} bp  "
              f"max {out['single'][name]['max_bp']:7.1f} bp  {out['single'][name]['time']:6.1f} s", flush=True)

    t0 = time.perf_counter()
    A = DualHJBCalibrator(params, ds.s_grid, ds.a_grid, strikes=sl.strikes, target_calls=sl.target_calls,
                          iv_tol=2e-4, **GRID)
    for _ in range(30):
        A.iterate()
        if A.is_converged():
            break
    finish("A", A, A.n_iter, t0, lambda K: A.price_payoff(lambda S: np.maximum(S[-1] - K, 0.0)),
           A.state["psi"], abs(A.compute_diagnostics()["max_martingale_err"]))
    ctx["A_T2"], ctx["A_T2_time"] = A, out["single"]["A"]["time"]

    t0 = time.perf_counter()
    B = PicardSinkhornPDE(params, ds.s_grid, ds.a_grid, ds.densities[-1][None, :], **GRID)
    for _ in range(150):
        B.iterate()
    B.finalize()
    finish("B", B, 150, t0, lambda K: B.price_payoff(lambda S: np.maximum(S[-1] - K, 0.0)),
           np.nan, B.compute_diagnostics()["max_martingale_err"])

    S_paths, a_paths = ctx["paths"]
    t0 = time.perf_counter()
    C1 = MartingaleSinkhorn(S_paths[[0, -1]], a_paths[[0, -1]], ds.s_grid, ds.a_grid, ds.densities[-1][None, :],
                            eps_s=1.8 * (ds.s_grid[1] - ds.s_grid[0]))
    for _ in range(25):
        C1.iterate(recompute_every=10 ** 9)
    finish("C", C1, 25, t0, lambda K: C1.price_payoff(lambda S: np.maximum(S[-1] - K, 0.0)),
           c_kl(C1), C1.compute_diagnostics()["max_martingale_err"])

    out["single"]["D"] = _eval_D_single(ds, S_paths, a_paths)
    print(f"  E1 D   1 mat : rmse {out['single']['D']['rmse_bp']:7.1f} bp  "
          f"max {out['single']['D']['max_bp']:7.1f} bp  {out['single']['D']['time']:6.1f} s", flush=True)

    # --- deux maturités : A2 (déjà calibré dans ctx), C et D
    A2, t_A2 = ctx["A2"], ctx["A2_time"]
    out["double"]["A2"] = {"time": t_A2, "iters": A2.n_iter, "kl": A2.state["psi"], "per_T": []}
    for i, s in enumerate(ds.slices):
        m_iv = ivs(A2.state["prices"][A2.blocks[i]], s.strikes, s.T)
        out["double"]["A2"]["per_T"].append({**iv_error_stats(m_iv, ds.target_ivs(i)),
                                             "err_curve": (m_iv - ds.target_ivs(i)) * 1e4,
                                             "mart_err": A2.compute_diagnostics()[f"martingale_err_{i}"]})

    t0 = time.perf_counter()
    C2 = MartingaleSinkhorn(S_paths, a_paths, ds.s_grid, ds.a_grid, ds.densities,
                            eps_s=1.8 * (ds.s_grid[1] - ds.s_grid[0]))
    for _ in range(30):
        C2.iterate(recompute_every=10 ** 9)
    diag = C2.compute_diagnostics()
    out["double"]["C"] = {"time": time.perf_counter() - t0, "iters": 30, "kl": c_kl(C2), "ess": diag["ess_ratio"],
                          "per_T": []}
    for i, s in enumerate(ds.slices):
        m_iv = ivs([C2.price_payoff(lambda S, K=K, j=i + 1: np.maximum(S[j] - K, 0.0)) for K in s.strikes],
                   s.strikes, s.T)
        out["double"]["C"]["per_T"].append({**iv_error_stats(m_iv, ds.target_ivs(i)),
                                            "err_curve": (m_iv - ds.target_ivs(i)) * 1e4,
                                            "mart_err": diag["max_martingale_err"]})
    D2, t_D2, e1_D2, e2_D2 = _eval_D_double(ds, S_paths, a_paths)
    ctx["D2"], ctx["D2_time"], ctx["E2_D"] = D2, t_D2, e2_D2
    out["double"]["D"] = e1_D2
    for k in ("A2", "D", "C"):
        r = out["double"][k]
        print(f"  E1 {k:3s} 2 mat : rmse T1 {r['per_T'][0]['rmse_bp']:7.1f}  T2 {r['per_T'][1]['rmse_bp']:7.1f} bp  "
              f"{r['time']:6.1f} s", flush=True)
    return out


# ==============================================================================
# 2. E2 — MSB contre Black-Scholes, Heston, Bergomi 1F
# ==============================================================================
def model_report(ds: Dataset, price_fn, fs_fn) -> Dict:
    """Erreurs dans / hors échantillon par maturité, vols forward implicites, cotations SPX."""
    rep = {"per_T": []}
    for i, sl in enumerate(ds.slices):
        T = sl.T
        m_in = ivs(price_fn(T, sl.strikes), sl.strikes, T)
        if ds.quotes is None:
            K_oos = oos_strikes(ds, i)
            t_oos = true_ivs(ds, i, K_oos)
        else:   # SPX : toutes les cotations OTM de la bande 2 %-98 % (jamais au-delà des strikes cotés)
            band = oos_strikes(ds, i)
            sel = (ds.quotes[i]["k"] >= band[0]) & (ds.quotes[i]["k"] <= band[-1])
            K_oos, t_oos = ds.quotes[i]["k"][sel], ds.quotes[i]["iv_mid"][sel]
        m_oos = ivs(price_fn(T, K_oos), K_oos, T)
        r = {"in": iv_error_stats(m_in, ds.target_ivs(i)), "oos": iv_error_stats(m_oos, t_oos),
             "K_oos": K_oos, "err_oos": (m_oos - t_oos) * 1e4}
        if ds.quotes is not None:                       # SPX : toutes les cotations OTM de la bande 2 %-98 %
            q = ds.quotes[i]
            sel = (q["k"] >= K_oos[0]) & (q["k"] <= K_oos[-1])
            m_q = ivs(price_fn(T, q["k"][sel]), q["k"][sel], T)
            inside = (m_q >= q["iv_bid"][sel]) & (m_q <= q["iv_ask"][sel])
            r["quotes"] = {**iv_error_stats(m_q, q["iv_mid"][sel]), "in_spread": float(np.mean(inside)),
                           "n": int(sel.sum())}
        rep["per_T"].append(r)
    T1, T2 = ds.maturities[0], ds.maturities[-1]
    fs = np.asarray(fs_fn(T1, T2, FS_KS))
    rep["fs_prices"] = fs
    rep["fs_vols"] = ivs(fs, FS_KS, T2 - T1, S=1.0)
    return rep


def run_E2(ds: Dataset, ctx: Dict) -> Dict:
    out = {}
    msb = ctx["msb_A2"]
    out["MSB (A2)"] = {**model_report(ds, msb.call_prices, msb.forward_start), "time": ctx["A2_time"],
                       "n_params": len(ctx["A2"].omega), "kl": ctx["A2"].state["psi"]}
    if "E2_D" in ctx:
        out["MSB (D)"] = ctx["E2_D"]
    else:
        S_paths, a_paths = ctx.get("paths") or simulate_sabr(ds.prior, ds.maturities)
        _, _, _, out["MSB (D)"] = _eval_D_double(ds, S_paths, a_paths)
    prior = MSBModel.prior(ctx["A2"].grid)
    out["Prior SABR"] = {**model_report(ds, prior.call_prices, prior.forward_start), "time": 0.0, "n_params": 4}
    calibrated_bench = {}
    for key, cls in {**BENCHMARKS, "rBergomi": RoughBergomiModel}.items():
        m = cls().calibrate(ds.slices)
        calibrated_bench[key] = m
        out[m.name] = {**model_report(ds, m.call_prices, m.forward_start), "time": m.calib_time,
                       "n_params": m.n_params}
        if key == "Heston":
            out[m.name]["params"] = m.p
        if key == "Bergomi1F":
            out[m.name]["params"] = {"omega": m.omega, "k": m.k, "rho": m.rho, "xi": list(m.xis)}
        if key == "rBergomi":
            out[m.name]["params"] = {"eta": m.eta, "H": m.H, "rho": m.rho, "xi": list(m.xis)}
    out["MSB (A*)"] = _eval_A_calibrated_prior(ds)
    _, _, out["MSB (D*)"] = _eval_D_calibrated_prior(ds, calibrated_bench["Heston"], calibrated_bench["Bergomi1F"])
    if ds.name == "synth-heston":                       # vérité terrain connue pour les forward-start
        from models.benchmarks import HestonModel
        h = HestonModel()
        h.p = dict(HESTON_TRUE)
        fs = h.forward_start(ds.maturities[0], ds.maturities[-1], FS_KS)
        out["_true_fs_vols"] = ivs(fs, FS_KS, ds.maturities[-1] - ds.maturities[0], S=1.0)
    for name, r in out.items():
        if name.startswith("_"):
            continue
        print(f"  E2 {name:12s}: in T1 {r['per_T'][0]['in']['rmse_bp']:7.1f}  T2 {r['per_T'][1]['in']['rmse_bp']:7.1f} | "
              f"oos T1 {r['per_T'][0]['oos']['rmse_bp']:7.1f}  T2 {r['per_T'][1]['oos']['rmse_bp']:7.1f} bp | "
              f"fwd vol ATM {r['fs_vols'][3] * 100:5.2f}%  ({r['time']:.1f} s)", flush=True)
    return out


# ==============================================================================
# 3. E3 — Calibration jointe (A2) contre deux calibrations 1-maturité (A x2)
# ==============================================================================
def run_E3(ds: Dataset, ctx: Dict) -> Dict:
    T1, T2 = ds.maturities[0], ds.maturities[-1]
    out = {}

    # Calibration à la seule maturité T1 : même algorithme A, via le calibrateur multi-maturités avec une
    # seule tranche (il garde le meilleur itéré si Newton dépasse l'optimum, cf. synth-regime).
    t0 = time.perf_counter()
    A1 = TwoMarginalCalibrator(ds.prior, [ds.slices[0]], ds.s_grid, ds.a_grid, **GRID)
    A1.calibrate(max_iter=30, verbose=False)
    t_A1 = time.perf_counter() - t0
    if "A_T2" not in ctx:
        t0 = time.perf_counter()
        A = DualHJBCalibrator(replace(ds.prior, T=T2), ds.s_grid, ds.a_grid, strikes=ds.slices[-1].strikes,
                              target_calls=ds.slices[-1].target_calls, iv_tol=2e-4, **GRID)
        for _ in range(30):
            A.iterate()
            if A.is_converged():
                break
        ctx["A_T2"] = A
        ctx["A_T2_time"] = time.perf_counter() - t0
    A_T2 = ctx["A_T2"]
    t_A2only = ctx.get("A_T2_time", np.nan)

    m1 = MSBModel.from_two_marginal(A1, "A(T1)")
    m2 = MSBModel.from_single(A_T2, "A(T2) seul")
    # Grille recollée : maturités [T1, T2] et pas de temps <= celui des deux calibrations
    glue_grid = SABRGrid(replace(ds.prior, T=T2), ds.s_grid[0], ds.s_grid[-1], ds.a_grid[0], ds.a_grid[-1],
                         GRID["nx"], GRID["ny"], int(np.ceil(T2 / min(A1.grid.dt, A_T2.grid.dt))),
                         maturities=[T1, T2])
    glued = glue_models(glue_grid, m1, m2, T1, "A x2 (recollé)")

    candidates = {
        "A2 (joint)": (ctx["msb_A2"], ctx["A2_time"], ctx["A2"].state["psi"]),
        "A(T2) seul": (m2, t_A2only, A_T2.state["psi"]),
        "A x2 (recollé)": (glued, t_A1 + t_A2only, A1.state["psi"] + A_T2.state["psi"]),
    }
    for name, (m, t, kl) in candidates.items():
        rep = {"per_T": [], "time": t, "kl": kl}
        for i, sl in enumerate(ds.slices):
            m_iv = ivs(m.call_prices(sl.T, sl.strikes), sl.strikes, sl.T)
            rep["per_T"].append({**iv_error_stats(m_iv, ds.target_ivs(i)), "err_curve": (m_iv - ds.target_ivs(i)) * 1e4,
                                 "mart_err": abs(float(np.sum(m.grid.s_flat * m.levels[m.node(sl.T)])) - S0)})
        rep["fs_vols"] = ivs(m.forward_start(T1, T2, FS_KS), FS_KS, T2 - T1, S=1.0)
        out[name] = rep
        print(f"  E3 {name:15s}: T1 {rep['per_T'][0]['rmse_bp']:7.1f}  T2 {rep['per_T'][1]['rmse_bp']:7.1f} bp  "
              f"KL {kl:6.2f}  fwd ATM {rep['fs_vols'][3] * 100:5.2f}%  {t:6.1f} s", flush=True)
    return out


# ==============================================================================
# 4. Pilote : un jeu de données -> results/<jeu>.pkl
# ==============================================================================
def run_dataset(name: str, exps: List[str]) -> Dict:
    print(f"\n=== {name} ===", flush=True)
    ds = load_dataset(name)
    ctx: Dict = {}
    t0 = time.perf_counter()
    A2 = TwoMarginalCalibrator(ds.prior, ds.slices, ds.s_grid, ds.a_grid, **GRID)
    A2.calibrate(max_iter=30, verbose=False)
    ctx["A2"], ctx["A2_time"] = A2, time.perf_counter() - t0
    ctx["msb_A2"] = MSBModel.from_two_marginal(A2)
    print(f"  A2 calibré en {ctx['A2_time']:.1f} s ({A2.n_iter} itérations)", flush=True)
    if "E1" in exps:
        ctx["paths"] = simulate_sabr(ds.prior, ds.maturities)

    res = {"dataset": name, "maturities": ds.maturities, "info": ds.info,
           "strikes": [s.strikes for s in ds.slices], "target_ivs": [ds.target_ivs(i) for i in range(len(ds.slices))]}
    for e, fn in (("E1", run_E1), ("E2", run_E2), ("E3", run_E3)):
        if e in exps:
            res[e] = fn(ds, ctx)
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, f"{name}.pkl")
    old = pickle.load(open(path, "rb")) if os.path.exists(path) else {}
    old.update(res)
    pickle.dump(old, open(path, "wb"))
    return old


# ==============================================================================
# 5. Rapport : tableaux (DataFrames) + figures, partagés par le CLI et le notebook
# ==============================================================================
COLORS = {  # couleur fixe par méthode, dans toutes les figures
    "A2": "#257de0", "MSB (A2)": "#257de0", "A2 (joint)": "#257de0", "MSB (A*)": "#1abc9c",
    "D": "#c0392b", "MSB (D)": "#c0392b", "MSB (D*)": "#8e44ad",
    "C": "#f47230", "A": "#00b894", "A(T2) seul": "#00b894", "B": "#f2a600",
    "Heston": "#ee7fac", "Bergomi 1F": "#008a17", "Rough Bergomi": "#34495e",
    "Black-Scholes": "#6a4ce2", "A x2 (recollé)": "#ec4647", "Prior SABR": "#999999",
}
E2_MODELS = ["MSB (A2)", "MSB (A*)", "MSB (D)", "MSB (D*)", "Heston", "Bergomi 1F", "Rough Bergomi", "Black-Scholes", "Prior SABR"]
E3_METHODS = ["A2 (joint)", "A(T2) seul", "A x2 (recollé)"]


def load_results(names=ALL_DATASETS) -> Dict[str, Dict]:
    res = {}
    for name in names:
        p = os.path.join(RESULTS, f"{name}.pkl")
        if os.path.exists(p):
            res[name] = pickle.load(open(p, "rb"))
    return res


def make_tables(res: Dict[str, Dict]) -> Dict[str, "pd.DataFrame"]:
    """Tous les tableaux de résultats (erreurs en bp de vol, temps en s, vols en %)."""
    import pandas as pd

    t = {k: [] for k in ("E1_single", "E1_double", "E2", "E2_spx_quotes", "E3")}
    for name, r in res.items():
        for algo, v in r.get("E1", {}).get("single", {}).items():
            t["E1_single"].append({"jeu": name, "algo": algo, "RMSE": v["rmse_bp"], "max": v["max_bp"],
                                   "itér.": v["iters"], "temps (s)": v["time"], "KL": v["kl"],
                                   "err. martingale": v["mart_err"]})
        for algo, v in r.get("E1", {}).get("double", {}).items():
            p = v["per_T"]
            t["E1_double"].append({"jeu": name, "algo": algo, "RMSE T1": p[0]["rmse_bp"], "RMSE T2": p[1]["rmse_bp"],
                                   "max T1": p[0]["max_bp"], "max T2": p[1]["max_bp"], "temps (s)": v["time"],
                                   "KL": v["kl"], "ESS (%)": v.get("ess", np.nan) * 100})
        E2 = r.get("E2", {})
        for model, v in E2.items():
            if model.startswith("_"):
                continue
            p = v["per_T"]
            row = {"jeu": name, "modèle": model, "param.": v["n_params"],
                   "RMSE in T1": p[0]["in"]["rmse_bp"], "RMSE in T2": p[1]["in"]["rmse_bp"],
                   "RMSE oos T1": p[0]["oos"]["rmse_bp"], "RMSE oos T2": p[1]["oos"]["rmse_bp"],
                   "max oos T2": p[1]["oos"]["max_bp"], "temps (s)": v["time"]}
            row.update({f"vol fwd {int(k * 100)} (%)": s * 100 for k, s in zip(FS_KS, v["fs_vols"]) if k in (0.9, 1.0, 1.1)})
            t["E2"].append(row)
            if "quotes" in p[0]:
                t["E2_spx_quotes"].append({"modèle": model, "RMSE vs mid T1": p[0]["quotes"]["rmse_bp"],
                                           "RMSE vs mid T2": p[1]["quotes"]["rmse_bp"],
                                           "dans bid-ask T1 (%)": p[0]["quotes"]["in_spread"] * 100,
                                           "dans bid-ask T2 (%)": p[1]["quotes"]["in_spread"] * 100,
                                           "n cotations": p[0]["quotes"]["n"] + p[1]["quotes"]["n"]})
        if "_true_fs_vols" in E2:
            t["E2"].append({"jeu": name, "modèle": "VRAI (Heston générateur)",
                            **{f"vol fwd {int(k * 100)} (%)": s * 100 for k, s in zip(FS_KS, E2["_true_fs_vols"])
                               if k in (0.9, 1.0, 1.1)}})
        for meth, v in r.get("E3", {}).items():
            p = v["per_T"]
            t["E3"].append({"jeu": name, "méthode": meth, "RMSE T1": p[0]["rmse_bp"], "RMSE T2": p[1]["rmse_bp"],
                            "max T1": p[0]["max_bp"], "max T2": p[1]["max_bp"], "KL": v["kl"],
                            "vol fwd ATM (%)": v["fs_vols"][3] * 100, "temps (s)": v["time"]})
    return {k: pd.DataFrame(v).round(2) for k, v in t.items()}


def _style_axes():
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "font.size": 9})


def _error_grid(res, title, getter, methods):
    import matplotlib.pyplot as plt
    _style_axes()
    names = [n for n in res if getter(res[n], methods[0], 0) is not None]
    fig, axes = plt.subplots(len(names), 2, figsize=(11, 2.6 * len(names)), squeeze=False)
    for row, name in enumerate(names):
        r = res[name]
        for i in range(2):
            ax = axes[row, i]
            for meth in methods:
                y = getter(r, meth, i)
                if y is not None:
                    ax.plot(r["strikes"][i], y, "-o", ms=3, lw=2, color=COLORS[meth], label=meth)
            ax.axhline(0, color="#666666", lw=0.8)
            ax.set_yscale("symlog", linthresh=10)
            ax.set_title(f"{name} — T = {r['maturities'][i]:.2f}", fontsize=9)
            ax.set_ylabel("erreur de vol (bp)")
    axes[0, 0].legend(fontsize=8, ncol=2)
    for ax in axes[-1]:
        ax.set_xlabel("strike (S0 = 100)")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def figure_E1(res):
    def get(r, m, i):
        E1 = r.get("E1")
        if E1 is None:
            return None
        if m in E1["double"]:
            return E1["double"][m]["per_T"][i]["err_curve"]
        if m in E1["single"] and i == 1:
            return E1["single"][m]["err_curve"]
        return None
    return _error_grid(res, "E1 — erreur de vol par strike (A, B : dernière maturité ; A2, C, D : deux maturités)", get,
                       ["A2", "D", "C", "A", "B"])


def figure_E3(res):
    return _error_grid(res, "E3 — calibration jointe contre deux calibrations 1-maturité",
                       lambda r, m, i: r["E3"][m]["per_T"][i]["err_curve"] if "E3" in r else None, E3_METHODS)


def figure_E2(res):
    import matplotlib.pyplot as plt
    _style_axes()
    names = [n for n in res if "E2" in res[n]]
    models = [m for m in E2_MODELS if all(m in res[n]["E2"] for n in names)]
    fig, axes = plt.subplots(len(names), 3, figsize=(14, 2.8 * len(names)), squeeze=False)
    for row, name in enumerate(names):
        E2 = res[name]["E2"]
        for i in range(2):
            ax = axes[row, i]
            for m in models:
                p = E2[m]["per_T"][i]
                ax.plot(p["K_oos"], p["err_oos"], "-", lw=2, color=COLORS[m], label=m)
            K = res[name]["strikes"][i]
            ax.axvspan(K[0], K[-1], color="#f2f2f2", zorder=0)
            ax.axhline(0, color="#666666", lw=0.8)
            ax.set_yscale("symlog", linthresh=10)
            ax.set_title(f"{name} — T = {res[name]['maturities'][i]:.2f} (gris = strikes calibrés)", fontsize=9)
            ax.set_ylabel("erreur de vol (bp)")
        ax = axes[row, 2]
        for m in models:
            ax.plot(FS_KS * 100, E2[m]["fs_vols"] * 100, "-o", ms=3, lw=2, color=COLORS[m], label=m)
        if "_true_fs_vols" in E2:
            ax.plot(FS_KS * 100, E2["_true_fs_vols"] * 100, "k--", lw=1.5, label="vrai")
        ax.set_title(f"{name} — smile forward T1 → T2", fontsize=9)
        ax.set_ylabel("vol forward implicite (%)")
    axes[0, 0].legend(fontsize=8)
    axes[0, 2].legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("strike (S0 = 100) / strike relatif (%)")
    fig.suptitle("E2 — MSB (A2, D) contre Black-Scholes / Heston / Bergomi 1F (hors échantillon + smile forward)")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------ graphiques en barres (synthèse)
def _grouped_bars(ax, groups, series, values, log=False, ylabel="", ref=None, ref_label=None):
    """Barres groupées : un groupe par jeu de données, une barre (couleur fixe) par méthode."""
    n = len(series)
    width = 0.8 / n
    x = np.arange(len(groups))
    for j, s in enumerate(series):
        v = np.array([values[s].get(g, np.nan) for g in groups], dtype=float)
        if log:
            v = np.where(np.isfinite(v), np.maximum(v, 0.05), np.nan)
        ax.bar(x - 0.4 + width * (j + 0.5), v, width * 0.92, color=COLORS[s], label=s,
               edgecolor="white", linewidth=0.8, zorder=3)
    if ref is not None:
        ax.axhline(ref, color="#666666", ls="--", lw=1, zorder=2)
        if ref_label:
            ax.text(len(groups) - 0.45, ref, ref_label, ha="right", va="bottom", fontsize=8, color="#666666")
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=8)
    if log:
        ax.set_yscale("log")
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)


def figure_E1_bars(res):
    import matplotlib.pyplot as plt
    _style_axes()
    names = [n for n in res if "E1" in res[n]]
    algos_1 = [a for a in ("A", "B", "C", "D") if all(a in res[n]["E1"]["single"] for n in names)]
    algos_2 = [a for a in ("A2", "D", "C") if all(a in res[n]["E1"]["double"] for n in names)]
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5))
    one = {a: {n: res[n]["E1"]["single"][a]["rmse_bp"] for n in names} for a in algos_1}
    one_t = {a: {n: res[n]["E1"]["single"][a]["time"] for n in names} for a in algos_1}
    two = {a: {n: max(p["rmse_bp"] for p in res[n]["E1"]["double"][a]["per_T"]) for n in names} for a in algos_2}
    two_t = {a: {n: res[n]["E1"]["double"][a]["time"] for n in names} for a in algos_2}
    _grouped_bars(axes[0, 0], names, algos_1, one, log=True, ylabel="RMSE de vol (bp)", ref=2, ref_label="tolérance 2 bp")
    axes[0, 0].set_title("Une maturité : précision (plus bas = mieux)")
    _grouped_bars(axes[0, 1], names, algos_1, one_t, log=True, ylabel="temps (s)")
    axes[0, 1].set_title("Une maturité : temps de calcul")
    _grouped_bars(axes[1, 0], names, algos_2, two, log=True, ylabel="RMSE de la pire maturité (bp)", ref=2, ref_label="tolérance 2 bp")
    axes[1, 0].set_title("Deux maturités : précision")
    _grouped_bars(axes[1, 1], names, algos_2, two_t, log=True, ylabel="temps (s)")
    axes[1, 1].set_title("Deux maturités : temps de calcul")
    axes[0, 0].legend(fontsize=8)
    axes[1, 0].legend(fontsize=8)
    fig.suptitle("E1 — comparaison des optimiseurs (échelles logarithmiques)")
    fig.tight_layout()
    return fig


def figure_E2_bars(res):
    import matplotlib.pyplot as plt
    _style_axes()
    names = [n for n in res if "E2" in res[n]]
    present_all = [m for m in E2_MODELS if all(m in res[n]["E2"] for n in names)]
    models = [m for m in present_all if m != "Prior SABR"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5))
    mean_in = {m: {n: np.mean([p["in"]["rmse_bp"] for p in res[n]["E2"][m]["per_T"]]) for n in names} for m in models}
    mean_oos = {m: {n: np.mean([p["oos"]["rmse_bp"] for p in res[n]["E2"][m]["per_T"]]) for n in names} for m in models}
    _grouped_bars(axes[0, 0], names, models, mean_in, log=True, ylabel="RMSE moyen T1/T2 (bp)")
    axes[0, 0].set_title("Vanilles calibrées (dans l'échantillon)")
    _grouped_bars(axes[0, 1], names, models, mean_oos, log=True, ylabel="RMSE moyen T1/T2 (bp)")
    axes[0, 1].set_title("Vanilles non calibrées (hors échantillon, ailes incluses)")
    axes[0, 0].legend(fontsize=8, ncol=2)

    ax = axes[1, 0]                                  # SPX : part des cotations dans le bid-ask
    if "spx" in res and "E2" in res["spx"]:
        spx = res["spx"]["E2"]
        mats = [f"T = {T:.2f}" for T in res["spx"]["maturities"]]
        vals = {m: {mats[i]: spx[m]["per_T"][i]["quotes"]["in_spread"] * 100 for i in range(2)} for m in models}
        _grouped_bars(ax, mats, models, vals, ylabel="cotations dans le bid-ask (%)")
        ax.set_ylim(0, 100)
        for j, m in enumerate(models):
            for i, g in enumerate(mats):
                v = vals[m][g]
                ax.text(i - 0.4 + 0.8 / len(models) * (j + 0.5), v + 1.5, f"{v:.0f}", ha="center", fontsize=8)
        n_q = sum(p["quotes"]["n"] for p in spx[models[0]]["per_T"])
        ax.set_title(f"SPX : vols modèle dans le spread ({n_q} cotations OTM)")

    ax = axes[1, 1]                                  # vol forward ATM : points (écarts de quelques %)
    x = np.arange(len(names))
    for j, m in enumerate(present_all):
        v = [res[n]["E2"][m]["fs_vols"][3] * 100 for n in names]
        ax.scatter(x - 0.3 + 0.6 * j / max(len(present_all) - 1, 1), v, s=46, color=COLORS[m], label=m, zorder=3,
                   edgecolor="white", linewidth=1)
    for i, n in enumerate(names):
        if "_true_fs_vols" in res[n]["E2"]:
            ax.hlines(res[n]["E2"]["_true_fs_vols"][3] * 100, i - 0.38, i + 0.38, color="black", ls="--", lw=1.2)
            ax.text(i + 0.4, res[n]["E2"]["_true_fs_vols"][3] * 100, "vrai", fontsize=8, va="center")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("vol forward ATM T1 → T2 (%)")
    ax.set_title("Exotique : même vanilles, prix forward-start différents")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=7, ncol=2)
    fig.suptitle("E2 — MSB (A2, D) contre Black-Scholes / Heston / Bergomi 1F")
    fig.tight_layout()
    return fig


def figure_E3_bars(res):
    import matplotlib.pyplot as plt
    _style_axes()
    names = [n for n in res if "E3" in res[n]]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for i in range(2):
        vals = {m: {n: res[n]["E3"][m]["per_T"][i]["rmse_bp"] for n in names} for m in E3_METHODS}
        _grouped_bars(axes[i], names, E3_METHODS, vals, log=True, ylabel="RMSE de vol (bp)", ref=2, ref_label="2 bp")
        axes[i].set_title(f"Erreur à T{i + 1}")
    kl = {m: {n: res[n]["E3"][m]["kl"] for n in names} for m in E3_METHODS}
    _grouped_bars(axes[2], names, E3_METHODS, kl, ylabel="KL(P* | P0)")
    axes[2].set_title("KL au prior (plus bas = moins déformé)")
    axes[0].legend(fontsize=8)
    fig.suptitle("E3 — calibration jointe contre deux calibrations à une maturité")
    fig.tight_layout()
    return fig


# ==============================================================================
# 6. Diagnostics intelligents : SPX Bid-Ask, Exotiques path-dependent & Scorecard
# ==============================================================================
def figure_spx_smiles(res: Dict[str, Dict]):
    """
    Trace les vrais smiles de vol implicite (%) sur le S&P 500 face à la bande [iv_bid, iv_ask]
    du marché réel, pour visualiser exactement où chaque modèle sort du spread.
    """
    import matplotlib.pyplot as plt
    if "spx" not in res or "E2" not in res["spx"]:
        return None
    _style_axes()
    ds = load_dataset("spx")
    E2 = res["spx"]["E2"]
    models = [m for m in ["MSB (A2)", "MSB (A*)", "MSB (D*)", "MSB (D)", "Bergomi 1F", "Rough Bergomi", "Heston", "Prior SABR"]
              if m in E2]

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for i, ax in enumerate(axes):
        q = ds.quotes[i]
        k_q = q["k"]
        ax.fill_between(k_q, q["iv_bid"] * 100.0, q["iv_ask"] * 100.0,
                        color="#dfe6e9", alpha=0.85, label="Spread Bid–Ask SPX")
        ax.plot(k_q, q["iv_mid"] * 100.0, "k.", ms=2.5, alpha=0.55, label="Mid SPX")

        band = oos_strikes(ds, i)
        sel = (k_q >= band[0]) & (k_q <= band[-1])
        k_eval = k_q[sel]
        for m in models:
            p = E2[m]["per_T"][i]
            # Reconstruit le smile modèle à partir de t_oos + err_oos (aucun recalcul lourd)
            t_oos = q["iv_mid"][sel] * 100.0
            m_iv = t_oos + p["err_oos"] / 100.0
            ax.plot(k_eval, m_iv, lw=2.0, color=COLORS[m], label=m)

        ax.set_title(f"SPX réel — Smile à T = {ds.maturities[i]:.2f} an", fontweight="bold")
        ax.set_xlabel("Strike normalisé (Forward = 100)")
        ax.set_ylabel("Volatilité implicite (%)")
    axes[0].legend(fontsize=7.5, loc="upper right", ncol=2)
    fig.suptitle("Test 1 — Smiles modèles vs fourchette Bid–Ask réelle du S&P 500", fontweight="bold")
    fig.tight_layout()
    return fig


def run_path_dependent_comparison(dataset_name: str = "spx", n_paths: int = 30_000, seed: int = 2026):
    """
    Compare à calibration vanille égale le prix d'options path-dependent (Asiatique, Barrière
    Up-and-Out, Down-and-In Put, Variance réalisée) entre MSB-D, MSB-D*, Heston, Bergomi 1F
    et Rough Bergomi. Retourne un DataFrame prêt à afficher.
    """
    import pandas as pd

    ds = load_dataset(dataset_name)
    T1, T2 = ds.maturities[0], ds.maturities[-1]

    # Payoffs path-dependent standardisés sur S_paths de forme (N_dates, M)
    def _eval_exotics(S_paths: np.ndarray, weights: Optional[np.ndarray] = None) -> Dict[str, float]:
        M = S_paths.shape[1]
        w = np.full(M, 1.0 / M) if weights is None else weights
        avg_s = np.mean(S_paths, axis=0)
        max_s = np.max(S_paths, axis=0)
        min_s = np.min(S_paths, axis=0)
        log_rets = np.diff(np.log(np.maximum(S_paths, 1e-8)), axis=0)
        rv_ann = np.sum(log_rets**2, axis=0) / T2

        return {
            "Asiatique Call ATM": float(np.sum(w * np.maximum(avg_s - S0, 0.0))),
            "Barrière Up&Out (K=100, B=115)": float(np.sum(w * np.maximum(S_paths[-1] - 100.0, 0.0) * (max_s < 115.0))),
            "Barrière Down&In Put (K=100, B=90)": float(np.sum(w * np.maximum(100.0 - S_paths[-1], 0.0) * (min_s <= 90.0))),
            "Vol Réalisée (%)": float(np.sqrt(np.sum(w * rv_ann)) * 100.0),
        }

    # Simulation fine (12 dates intermédiaires par tranche) pour observer les barrières
    fine_mats = list(np.linspace(0.0, T1, 13)[1:]) + list(np.linspace(T1, T2, 13)[1:])
    idx_T1, idx_T2 = 12, 24

    rows = []
    # 1. Paramétriques : Heston, Bergomi 1F, Rough Bergomi
    h = BENCHMARKS["Heston"]().calibrate(ds.slices)
    h_old_m = h.maturities
    h.maturities = fine_mats
    S_h, _ = h.sample_paths(n_paths=n_paths, steps_per_year=252, seed=seed)
    h.maturities = h_old_m
    rows.append({"modèle": "Heston", **_eval_exotics(S_h)})

    b = BENCHMARKS["Bergomi1F"](n_paths=n_paths, steps_per_year=200, seed=seed).calibrate(ds.slices)
    rows.append({"modèle": "Bergomi 1F", **_eval_exotics(b.paths)})

    rb = RoughBergomiModel(n_paths=min(n_paths, 20_000), steps_per_year=50, seed=seed).calibrate(ds.slices)
    rows.append({"modèle": "Rough Bergomi", **_eval_exotics(rb.paths)})

    # 2. MSB-D sur Prior SABR (dates [0, T1, T2])
    S_sabr, a_sabr = simulate_sabr(ds.prior, ds.maturities, M=n_paths, seed=seed)
    D_sabr = DualMCSolver(ds.prior, ds.slices, ds.s_grid, ds.a_grid, S_paths=S_sabr, a_paths=a_sabr).calibrate()
    rows.append({"modèle": "MSB (D — SABR)", **_eval_exotics(S_sabr, D_sabr.weights)})

    # 3. MSB-D* sur meilleur prior pré-calibré (Bergomi 1F ou Heston)
    S_b, a_b = b.sample_paths(n_paths=n_paths, seed=seed)
    D_star = DualMCSolver(
        replace(ds.prior, a0=float(a_b[0, 0]), T=T2), ds.slices, ds.s_grid, ds.a_grid, S_paths=S_b, a_paths=a_b
    ).calibrate()
    rows.append({"modèle": "MSB (D* — Bergomi 1F)", **_eval_exotics(S_b, D_star.weights)})

    return pd.DataFrame(rows).round(3)


def make_scorecard(res: Dict[str, Dict]):
    """Tableau décisionnel agrégeant précision in/oos, SPX bid-ask et temps moyen sur tous les jeux."""
    import pandas as pd
    names = [n for n in res if "E2" in res[n]]
    models = [m for m in E2_MODELS if all(m in res[n]["E2"] for n in names)]
    rows = []
    for m in models:
        in_errs = [np.mean([p["in"]["rmse_bp"] for p in res[n]["E2"][m]["per_T"]]) for n in names]
        oos_errs = [np.mean([p["oos"]["rmse_bp"] for p in res[n]["E2"][m]["per_T"]]) for n in names]
        times = [res[n]["E2"][m]["time"] for n in names]
        spx_in = np.nan
        if "spx" in res and m in res["spx"]["E2"]:
            p_spx = res["spx"]["E2"][m]["per_T"]
            spx_in = float(np.mean([p["quotes"]["in_spread"] * 100.0 for p in p_spx]))
        rows.append({
            "Modèle": m,
            "RMSE In-Sample moy (bp)": round(float(np.mean(in_errs)), 2),
            "RMSE OOS moy (bp)": round(float(np.mean(oos_errs)), 2),
            "SPX dans Bid-Ask (%)": round(spx_in, 1),
            "Temps moyen (s)": round(float(np.mean(times)), 2),
        })
    return pd.DataFrame(rows)


def build_report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = load_results()
    tabs = make_tables(res)
    md = ["# Résultats des expériences\n", "Erreurs de vol implicite en points de base (1 bp = 0,01 % de vol). "
          "Notations : voir docs/METRICS_GLOSSARY.md.\n"]
    titles = {"E1_single": "E1 — Optimiseurs, une maturité", "E1_double": "E1 — Optimiseurs, deux maturités",
              "E2": "E2 — MSB contre modèles classiques", "E2_spx_quotes": "E2 — SPX : toutes les cotations OTM",
              "E3": "E3 — Calibration jointe contre deux calibrations 1-maturité"}
    for key, df in tabs.items():
        df.to_csv(os.path.join(RESULTS, f"{key}.csv"), index=False)
        md += [f"\n## {titles[key]}\n", df.to_markdown(index=False)]
    md += ["\n## Données SPX\n"] + [f"- {k} : {v}" for k, v in res.get("spx", {}).get("info", {}).items()]
    open(os.path.join(RESULTS, "REPORT.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    figs = (("E1_optimizers.png", figure_E1), ("E1_bars.png", figure_E1_bars),
            ("E2_models.png", figure_E2), ("E2_bars.png", figure_E2_bars),
            ("E3_joint_vs_twice.png", figure_E3), ("E3_bars.png", figure_E3_bars))
    for fname, fn in figs:
        fig = fn(res)
        fig.savefig(os.path.join(RESULTS, fname), dpi=130)
        plt.close(fig)
    print("\n".join(md))
    print(f"\nÉcrit : {RESULTS}\\REPORT.md, *.csv et les figures E1/E2/E3 (courbes + barres)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=ALL_DATASETS, choices=ALL_DATASETS)
    ap.add_argument("--exps", nargs="+", default=["E1", "E2", "E3"], choices=["E1", "E2", "E3"])
    ap.add_argument("--report", action="store_true", help="fusionne results/*.pkl en tableaux et figures")
    ap.add_argument("--add-D", action="store_true", help="ajoute rapidement la méthode D aux results/*.pkl puis régénère le rapport")
    args = ap.parse_args()
    if args.add_D:
        res = load_results(args.datasets)
        ensure_method_D(res, save=True)
        build_report()
    elif args.report:
        build_report()
    else:
        for d in args.datasets:
            run_dataset(d, args.exps)
