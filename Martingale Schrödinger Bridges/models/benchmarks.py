"""
Modèles de référence auxquels on compare les MSB : Black-Scholes, Heston, Bergomi à un facteur.

Interface commune (taux nuls, S0 = 100, prix forward-normalisés comme dans market_data.py)
------------------------------------------------------------------------------------------
    model.calibrate(slices)                   -> self   (moindres carrés sur toutes les maturités)
    model.call_prices(T, strikes)             -> prix de calls E[(S_T - K)^+]
    model.forward_start(T1, T2, ks)           -> E[(S_T2 / S_T1 - k)^+]  (dépend de la loi JOINTE)
    model.n_params, model.name, model.calib_time

Les résidus de calibration sont des erreurs de prix divisées par le vega Black-Scholes de la cible :
(C_modèle - C_cible) / vega ~ erreur de vol implicite, sans inversion de Black-Scholes à chaque
évaluation (beaucoup plus rapide, même minimiseur au premier ordre).
"""
from __future__ import annotations

import time
from typing import Dict, List, Sequence

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import ncx2, norm

from marketdata.market_data import S0, heston_calls
from msb.msb_common import bs_call_price, implied_vol_call


def bs_vega(S, K, T, sigma):
    d1 = (np.log(S / K) + 0.5 * sigma ** 2 * T) / (sigma * np.sqrt(T))
    return S * norm.pdf(d1) * np.sqrt(T)


def _target_ivs_and_vegas(slices):
    out = []
    for sl in slices:
        iv = np.array([implied_vol_call(c, S0, K, sl.T) for c, K in zip(sl.target_calls, sl.strikes)])
        out.append((iv, np.maximum(bs_vega(S0, sl.strikes, sl.T, iv), 1e-3)))
    return out


# ==============================================================================
# 1. Black-Scholes (une vol par maturité : la structure par terme, pas de smile)
# ==============================================================================
class BlackScholesModel:
    name = "Black-Scholes"

    def calibrate(self, slices):
        t0 = time.perf_counter()
        self.maturities = [sl.T for sl in slices]
        self.vols = []
        for sl, (iv, vega) in zip(slices, _target_ivs_and_vegas(slices)):
            # Meilleure vol plate au sens des moindres carrés pondérés par le vega
            res = least_squares(
                lambda s: (np.array([bs_call_price(S0, K, sl.T, s[0]) for K in sl.strikes]) - sl.target_calls) / vega,
                [np.nanmean(iv)], bounds=([1e-3], [3.0]))
            self.vols.append(float(res.x[0]))
        self.n_params = len(self.vols)
        self.calib_time = time.perf_counter() - t0
        return self

    def _vol(self, T):
        # variance totale interpolée linéairement en T
        w = np.interp(T, [0.0] + self.maturities, [0.0] + [v ** 2 * t for v, t in zip(self.vols, self.maturities)])
        return np.sqrt(w / T)

    def call_prices(self, T, strikes):
        return np.array([bs_call_price(S0, K, T, self._vol(T)) for K in strikes])

    def forward_start(self, T1, T2, ks):
        w1, w2 = self._vol(T1) ** 2 * T1, self._vol(T2) ** 2 * T2
        sig_fwd = np.sqrt(max(w2 - w1, 1e-10) / (T2 - T1))
        return np.array([bs_call_price(1.0, k, T2 - T1, sig_fwd) for k in ks])


# ==============================================================================
# 2. Heston (5 paramètres communs à toutes les maturités)
# ==============================================================================
class HestonModel:
    """dS = S sqrt(v) dW,  dv = kappa (theta - v) dt + xi sqrt(v) dZ,  d<W,Z> = rho dt."""
    name = "Heston"
    n_params = 5
    names = ("v0", "kappa", "theta", "xi", "rho")

    def calibrate(self, slices, x0=(0.04, 1.5, 0.05, 0.8, -0.6)):
        t0 = time.perf_counter()
        ivv = _target_ivs_and_vegas(slices)

        def residuals(p):
            v0, kappa, theta, xi, rho = p
            r = [(heston_calls(S0, sl.strikes, sl.T, v0, kappa, theta, xi, rho) - sl.target_calls) / vega
                 for sl, (_, vega) in zip(slices, ivv)]
            return np.concatenate(r)

        lb = [1e-4, 0.05, 1e-4, 0.05, -0.99]
        ub = [1.0, 15.0, 1.0, 4.0, 0.99]
        res = least_squares(residuals, x0, bounds=(lb, ub), x_scale=[0.02, 1.0, 0.02, 0.5, 0.3])
        self.p = dict(zip(self.names, res.x))
        self.calib_time = time.perf_counter() - t0
        return self

    def call_prices(self, T, strikes):
        return heston_calls(S0, np.asarray(strikes, float), T, **self.p)

    def forward_start(self, T1, T2, ks, n_v: int = 2000):
        """
        Heston est homogène en S : E[(S_T2/S_T1 - k)^+ | F_T1] = C_Heston(S=1, k, T2-T1 ; v0 = v_T1).
        On intègre ce prix conditionnel contre la loi EXACTE de v_T1 (khi-deux non centré),
        échantillonnée par quantiles stratifiés.
        """
        p = self.p
        c = p["xi"] ** 2 * (1 - np.exp(-p["kappa"] * T1)) / (4 * p["kappa"])
        df = 4 * p["kappa"] * p["theta"] / p["xi"] ** 2
        nc = p["v0"] * np.exp(-p["kappa"] * T1) / c
        v_T1 = c * ncx2.ppf((np.arange(n_v) + 0.5) / n_v, df, nc)
        prices = heston_calls(1.0, np.asarray(ks, float), T2 - T1, v_T1, p["kappa"], p["theta"], p["xi"], p["rho"])
        return np.atleast_2d(prices).mean(axis=0)


# ==============================================================================
# 3. Bergomi à un facteur (Monte-Carlo à nombres aléatoires communs)
# ==============================================================================
class Bergomi1FModel:
    """
    Variance forward :  xi_t^u = xi_0^u exp( omega e^{-k(u-t)} X_t - 1/2 omega^2 e^{-2k(u-t)} Var X_t ),
    dX = -k X dt + dB,  dS = S sqrt(xi_t^t) dW,  d<W,B> = rho dt.
    xi_0^u constante par morceaux entre les maturités (une valeur par maturité : elle porte l'ATM),
    omega (vol-of-vol), k (retour à la moyenne) et rho (skew) sont communs à toutes les maturités.
    """
    name = "Bergomi 1F"

    def __init__(self, n_paths: int = 40_000, steps_per_year: int = 250, seed: int = 7):
        self.n_paths, self.spy, self.seed = n_paths, steps_per_year, seed

    def _setup(self, maturities):
        self.maturities = list(maturities)
        times = [0.0]
        for T in self.maturities:
            n = max(2, int(round((T - times[-1]) * self.spy)))
            times += list(np.linspace(times[-1], T, n + 1)[1:])
        self.times = np.array(times)
        self.mat_idx = [int(np.argmin(np.abs(self.times - T))) for T in self.maturities]
        rng = np.random.default_rng(self.seed)
        half = self.n_paths // 2
        z = rng.standard_normal((2, len(self.times) - 1, half))
        self.Z = np.concatenate([z, -z], axis=2)                 # variables antithétiques

    def simulate(self, omega, k, rho, xis):
        """Chemins de S aux dates self.times (shape (n_times, n_paths)), martingale corrigée."""
        dts = np.diff(self.times)
        xi_curve = np.array([xis[np.searchsorted(self.maturities, t, side="right") if t < self.maturities[-1] else -1]
                             for t in self.times[:-1]])
        X = np.zeros(self.Z.shape[2])
        logS = np.zeros_like(X)
        out = [np.full_like(X, S0)]
        sq = np.sqrt(1 - rho ** 2)
        for n, dt in enumerate(dts):
            t = self.times[n]
            var_X = (1 - np.exp(-2 * k * t)) / (2 * k)
            v = xi_curve[n] * np.exp(omega * X - 0.5 * omega ** 2 * var_X)
            dB = self.Z[0, n] * np.sqrt(dt)
            dW = rho * dB + sq * self.Z[1, n] * np.sqrt(dt)
            logS += -0.5 * v * dt + np.sqrt(v) * dW
            # OU exact : X_{t+dt} = e^{-k dt} X_t + bruit de variance (1 - e^{-2k dt}) / 2k (corrélé à dB)
            X = np.exp(-k * dt) * X + np.sqrt((1 - np.exp(-2 * k * dt)) / (2 * k * dt)) * dB
            S = S0 * np.exp(logS)
            out.append(S)
        paths = np.array(out)
        paths *= S0 / paths.mean(axis=1, keepdims=True)          # correction martingale (biais MC)
        return paths

    def calibrate(self, slices, x0=None):
        t0 = time.perf_counter()
        self._setup([sl.T for sl in slices])
        ivv = _target_ivs_and_vegas(slices)
        atm = [float(np.interp(S0, sl.strikes, iv)) for sl, (iv, _) in zip(slices, ivv)]
        # xi_0 initial : variance forward ATM par morceaux
        w = np.array([a ** 2 * T for a, T in zip(atm, self.maturities)])
        xi0 = np.diff(np.concatenate([[0.0], w])) / np.diff(np.concatenate([[0.0], self.maturities]))
        x0 = x0 if x0 is not None else [3.0, 2.0, -0.7] + list(np.maximum(xi0, 1e-3))

        def residuals(p):
            paths = self.simulate(p[0], p[1], p[2], p[3:])
            r = []
            for sl, (_, vega), j in zip(slices, ivv, self.mat_idx):
                ST = paths[j]
                c = np.maximum(ST[:, None] - sl.strikes[None, :], 0.0).mean(axis=0)
                r.append((c - sl.target_calls) / vega)
            return np.concatenate(r)

        n = len(slices)
        lb = [0.05, 0.05, -0.99] + [1e-4] * n
        ub = [12.0, 20.0, 0.5] + [1.0] * n
        res = least_squares(residuals, x0, bounds=(lb, ub), diff_step=1e-3,
                            x_scale=[1.0, 1.0, 0.3] + [0.01] * n)
        self.omega, self.k, self.rho = res.x[:3]
        self.xis = res.x[3:]
        self.paths = self.simulate(self.omega, self.k, self.rho, self.xis)
        self.n_params = 3 + n
        self.calib_time = time.perf_counter() - t0
        return self

    def call_prices(self, T, strikes):
        ST = self.paths[int(np.argmin(np.abs(self.times - T)))]
        return np.maximum(ST[:, None] - np.asarray(strikes)[None, :], 0.0).mean(axis=0)

    def forward_start(self, T1, T2, ks):
        S1 = self.paths[int(np.argmin(np.abs(self.times - T1)))]
        S2 = self.paths[int(np.argmin(np.abs(self.times - T2)))]
        R = S2 / S1
        R = R / R.mean()                                         # E[S_T2/S_T1] = 1 exactement
        return np.maximum(R[:, None] - np.asarray(ks)[None, :], 0.0).mean(axis=0)


BENCHMARKS = {"BS": BlackScholesModel, "Heston": HestonModel, "Bergomi1F": Bergomi1FModel}
