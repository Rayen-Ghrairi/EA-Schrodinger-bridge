"""
Modèles de référence paramétriques comparés aux MSB :
  * Black-Scholes      (BlackScholesModel)
  * SABR lognormal     (SABRModel, beta = 1)
  * Heston             (HestonModel, formule de Lewis + khi-deux non centré)
  * Bergomi 1 facteur  (Bergomi1FModel, OU exact + CRN antithétique)
  * Rough Bergomi      (RoughBergomiModel, Cholesky Volterra exact H in (0, 1/2) + CRN)

Interface commune (taux nuls, S0 = 100, prix forward-normalisés comme dans market_data.py)
------------------------------------------------------------------------------------------
    model.calibrate(slices)          -> self           (moindres carrés pondérés par le vega)
    cls.from_dataset(dataset, **kw)  -> instance calibrée depuis un Dataset
    model.call_prices(T, strikes)    -> ndarray (Nk,)  prix de calls E[(S_T - K)^+]
    model.model_ivs(T, strikes)      -> ndarray (Nk,)  vols implicites Black-Scholes (en décimal)
    model.forward_start(T1, T2, ks)  -> ndarray (Nfs,) E[(S_T2 / S_T1 - k)^+]
    model.density(T, s_grid=S_GRID)  -> ndarray (Ns,)  densité risque-neutre (Breeden-Litzenberger)
    model.n_params, model.name, model.calib_time
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import least_squares
from scipy.stats import ncx2, norm

from marketdata.market_data import S0, S_GRID, density_from_calls, heston_calls
from msb.msb_common import SABRGrid, SABRParams, bs_call_price, implied_vol_call
from msb.msb_pricing import MSBModel


def bs_vega(S, K, T, sigma):
    d1 = (np.log(S / K) + 0.5 * sigma ** 2 * T) / (sigma * np.sqrt(T))
    return S * norm.pdf(d1) * np.sqrt(T)


def _target_ivs_and_vegas(slices):
    out = []
    for sl in slices:
        iv = np.array([implied_vol_call(c, S0, K, sl.T) for c, K in zip(sl.target_calls, sl.strikes)])
        out.append((iv, np.maximum(bs_vega(S0, sl.strikes, sl.T, iv), 1e-3)))
    return out


def hagan_sabr_iv(S: float, strikes: np.ndarray, T: float, a0: float, nu: float, rho: float) -> np.ndarray:
    """Formule asymptotique de Hagan et al. (2002) pour SABR lognormal (beta = 1), en décimal."""
    k = np.asarray(strikes, dtype=float)
    corr = 1.0 + (0.25 * rho * nu * a0 + (2.0 - 3.0 * rho ** 2) / 24.0 * nu ** 2) * T
    if nu < 1e-8:
        return np.full_like(k, a0 * corr, dtype=float)
    z = (nu / a0) * np.log(S / k)
    sq = np.sqrt(np.maximum(1.0 - 2.0 * rho * z + z ** 2, 1e-16))
    chi = np.log((sq + z - rho) / (1.0 - rho))
    ratio = np.where(
        np.abs(z) < 1e-6,
        1.0 - 0.5 * rho * z + (2.0 - 3.0 * rho ** 2) / 12.0 * z ** 2,
        z / np.where(np.abs(chi) < 1e-16, 1.0, chi),
    )
    return a0 * ratio * corr


def rbergomi_cholesky_factor(time_grid: np.ndarray, H: float) -> np.ndarray:
    """Facteur de Cholesky exact (2n, 2n) de la loi jointe (W_tilde_{t_1..t_n}^H, dB_{1..n})."""
    t = np.asarray(time_grid[1:], dtype=float)
    dt = np.diff(time_grid)
    n = len(t)
    cov = np.zeros((2 * n, 2 * n), dtype=float)

    gl_nodes, gl_weights = leggauss(32)
    u_01 = 0.5 * (gl_nodes + 1.0)
    w_01 = 0.5 * gl_weights
    alpha = H + 0.5

    for i in range(n):
        ti = t[i]
        cov[i, i] = ti ** (2.0 * H)
        for j in range(i):
            sj = t[j]
            s_part = (sj ** alpha) / alpha
            u_vals = sj * (1.0 - u_01 ** (1.0 / alpha))
            cov[i, j] = cov[j, i] = 2.0 * H * s_part * float(np.sum(w_01 * (ti - u_vals) ** (H - 0.5)))

    pref = np.sqrt(2.0 * H) / alpha
    t_starts, t_ends = time_grid[:-1], time_grid[1:]
    for i in range(n):
        ti = t[i]
        for j in range(i + 1):
            upper = min(ti, t_ends[j])
            cov[i, n + j] = cov[n + j, i] = pref * ((ti - t_starts[j]) ** alpha - max(ti - upper, 0.0) ** alpha)

    for j in range(n):
        cov[n + j, n + j] = dt[j]

    cov += 1e-13 * np.eye(2 * n)
    return np.linalg.cholesky(cov)


# ==============================================================================
# 0. Socle commun à tous les modèles paramétriques
# ==============================================================================
class BaseBenchmarkModel:
    """Interface commune partagée par BS, SABR, Heston, Bergomi 1F et Rough Bergomi."""

    name: str = ""
    n_params: int = 0
    calib_time: float = 0.0

    @classmethod
    def from_dataset(cls, dataset, **kwargs) -> "BaseBenchmarkModel":
        """Instancie et calibre directement le modèle sur un ``marketdata.Dataset``."""
        return cls(**kwargs).calibrate(dataset.slices)

    def model_ivs(self, T: float, strikes) -> np.ndarray:
        k = np.asarray(strikes, dtype=float)
        prices = self.call_prices(T, k)
        return np.array([implied_vol_call(float(c), S0, float(ki), float(T)) for c, ki in zip(prices, k)])

    def density(self, T: float, s_grid: np.ndarray = S_GRID) -> np.ndarray:
        """Densité risque-neutre sur ``s_grid`` par Breeden-Litzenberger (d2C/dK2)."""
        if np.array_equal(s_grid, S_GRID):
            return density_from_calls(lambda K: self.call_prices(T, K), T)
        h = float(s_grid[1] - s_grid[0])
        K = np.concatenate([[s_grid[0] - h], s_grid, [s_grid[-1] + h]])
        c = self.call_prices(T, K)
        p = np.maximum((c[2:] - 2.0 * c[1:-1] + c[:-2]) / h ** 2, 1e-300)
        return p / np.sum(p * h)


# ==============================================================================
# 1. Black-Scholes (une vol par maturité : la structure par terme, pas de smile)
# ==============================================================================
class BlackScholesModel(BaseBenchmarkModel):
    name = "Black-Scholes"

    def calibrate(self, slices):
        t0 = time.perf_counter()
        self.maturities = [sl.T for sl in slices]
        self.vols = []
        for sl, (iv, vega) in zip(slices, _target_ivs_and_vegas(slices)):
            res = least_squares(
                lambda s: (np.array([bs_call_price(S0, K, sl.T, s[0]) for K in sl.strikes]) - sl.target_calls) / vega,
                [np.nanmean(iv)], bounds=([1e-3], [3.0]))
            self.vols.append(float(res.x[0]))
        self.n_params = len(self.vols)
        self.calib_time = time.perf_counter() - t0
        return self

    def _vol(self, T):
        w = np.interp(T, [0.0] + self.maturities, [0.0] + [v ** 2 * t for v, t in zip(self.vols, self.maturities)])
        return np.sqrt(w / T)

    def call_prices(self, T, strikes):
        return np.array([bs_call_price(S0, K, T, self._vol(T)) for K in strikes])

    def forward_start(self, T1, T2, ks):
        w1, w2 = self._vol(T1) ** 2 * T1, self._vol(T2) ** 2 * T2
        sig_fwd = np.sqrt(max(w2 - w1, 1e-10) / (T2 - T1))
        return np.array([bs_call_price(1.0, k, T2 - T1, sig_fwd) for k in ks])


# ==============================================================================
# 2. SABR lognormal (3 paramètres : a0, nu, rho ; Hagan + EDP exacte optionnelle)
# ==============================================================================
class SABRModel(BaseBenchmarkModel):
    """dS = a S dW, da = nu a dB, d<W,B> = rho dt (beta = 1)."""

    name = "SABR"
    n_params = 3
    names = ("a0", "nu", "rho")

    def __init__(self, exact_pde: bool = False, nx: int = 121, ny: int = 36, nt: int = 80):
        self.exact_pde = exact_pde
        self.nx, self.ny, self.nt = nx, ny, nt
        self._msb_model: Optional[MSBModel] = None

    def calibrate(self, slices, x0=None):
        t0 = time.perf_counter()
        self.maturities = [sl.T for sl in slices]
        ivv = _target_ivs_and_vegas(slices)
        atm = float(np.nanmedian(ivv[0][0]))
        x0 = x0 if x0 is not None else [atm if np.isfinite(atm) else 0.20, 0.45, -0.50]

        def residuals(p):
            a0, nu, rho = p
            r = []
            for sl, (_, vega) in zip(slices, ivv):
                sig = hagan_sabr_iv(S0, sl.strikes, sl.T, a0, nu, rho)
                c = np.array([bs_call_price(S0, K, sl.T, s) for K, s in zip(sl.strikes, sig)])
                r.append((c - sl.target_calls) / vega)
            return np.concatenate(r)

        res = least_squares(residuals, x0, bounds=([0.02, 0.01, -0.97], [1.50, 2.50, 0.97]))
        self.p = dict(zip(self.names, [float(v) for v in res.x]))
        self.sabr_params = SABRParams(S0=S0, a0=self.p["a0"], nu=self.p["nu"], rho=self.p["rho"], T=self.maturities[-1])
        self._msb_model = None
        if self.exact_pde:
            self._build_pde_model()
        self.calib_time = time.perf_counter() - t0
        return self

    def _build_pde_model(self) -> MSBModel:
        if self._msb_model is None:
            a_min = min(0.04, 0.15 * self.sabr_params.a0)
            a_max = max(0.60, 3.50 * self.sabr_params.a0)
            grid = SABRGrid(
                self.sabr_params, S_GRID[0], S_GRID[-1], a_min, a_max,
                nx=self.nx, ny=self.ny, nt=self.nt, maturities=self.maturities,
            )
            self._msb_model = MSBModel.prior(grid, name=self.name)
        return self._msb_model

    def call_prices(self, T, strikes):
        k = np.asarray(strikes, dtype=float)
        if self.exact_pde:
            return self._build_pde_model().call_prices(T, k)
        sig = hagan_sabr_iv(S0, k, T, self.p["a0"], self.p["nu"], self.p["rho"])
        return np.array([bs_call_price(S0, ki, T, s) for ki, s in zip(k, sig)])

    def forward_start(self, T1, T2, ks):
        return self._build_pde_model().forward_start(T1, T2, ks)


# ==============================================================================
# 3. Heston (5 paramètres communs à toutes les maturités)
# ==============================================================================
class HestonModel(BaseBenchmarkModel):
    """dS = S sqrt(v) dW,  dv = kappa (theta - v) dt + xi sqrt(v) dZ,  d<W,Z> = rho dt."""
    name = "Heston"
    n_params = 5
    names = ("v0", "kappa", "theta", "xi", "rho")

    def calibrate(self, slices, x0=(0.04, 1.5, 0.05, 0.8, -0.6)):
        t0 = time.perf_counter()
        self.maturities = [sl.T for sl in slices]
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

    def sample_paths(self, n_paths: int = 60_000, steps_per_year: int = 200, seed: int = 2026):
        """Simule (S_paths, a_paths) de forme (N + 1, n_paths) sous le modèle Heston calibré."""
        rng = np.random.default_rng(seed)
        p = self.p
        S = np.full(n_paths, S0, dtype=float)
        V = np.full(n_paths, float(p["v0"]), dtype=float)
        rows_S, rows_a, t_prev = [S.copy()], [np.sqrt(np.maximum(V, 1e-8))], 0.0
        sq = np.sqrt(1.0 - p["rho"] ** 2)
        for T in self.maturities:
            n = max(1, int(round((T - t_prev) * steps_per_year)))
            dt = (T - t_prev) / n
            sqrt_dt = np.sqrt(dt)
            for _ in range(n):
                z1, z2 = rng.standard_normal((2, n_paths))
                v_pos = np.maximum(V, 0.0)
                sv = np.sqrt(v_pos)
                S = S * np.exp(-0.5 * v_pos * dt + sv * sqrt_dt * z1)
                V = V + p["kappa"] * (p["theta"] - v_pos) * dt + p["xi"] * sv * sqrt_dt * (p["rho"] * z1 + sq * z2)
            rows_S.append(S.copy())
            rows_a.append(np.sqrt(np.maximum(V, 1e-8)))
            t_prev = float(T)
        return np.vstack(rows_S), np.vstack(rows_a)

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
# 4. Bergomi à un facteur (Monte-Carlo à nombres aléatoires communs)
# ==============================================================================
class Bergomi1FModel(BaseBenchmarkModel):
    """
    Variance forward :  xi_t^u = xi_0^u exp( omega e^{-k(u-t)} X_t - 1/2 omega^2 e^{-2k(u-t)} Var X_t ),
    dX = -k X dt + dB,  dS = S sqrt(xi_t^t) dW,  d<W,B> = rho dt.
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
        self.Z = np.concatenate([z, -z], axis=2)

    def simulate(self, omega, k, rho, xis, return_vols: bool = False):
        """Chemins de S (et optionnellement de vol instantanée a = sqrt(v)) aux dates self.times."""
        dts = np.diff(self.times)
        xi_curve = np.array([xis[np.searchsorted(self.maturities, t, side="right") if t < self.maturities[-1] else -1]
                             for t in self.times[:-1]])
        X = np.zeros(self.Z.shape[2])
        logS = np.zeros_like(X)
        out = [np.full_like(X, S0)]
        vols = [np.full_like(X, np.sqrt(max(float(xis[0]), 1e-10)))] if return_vols else None
        sq = np.sqrt(1 - rho ** 2)
        for n, dt in enumerate(dts):
            t = self.times[n]
            var_X = (1 - np.exp(-2 * k * t)) / (2 * k)
            v = xi_curve[n] * np.exp(omega * X - 0.5 * omega ** 2 * var_X)
            dB = self.Z[0, n] * np.sqrt(dt)
            dW = rho * dB + sq * self.Z[1, n] * np.sqrt(dt)
            logS += -0.5 * v * dt + np.sqrt(v) * dW
            X = np.exp(-k * dt) * X + np.sqrt((1 - np.exp(-2 * k * dt)) / (2 * k * dt)) * dB
            S = S0 * np.exp(logS)
            out.append(S)
            if return_vols:
                t_next = self.times[n + 1]
                var_next = (1 - np.exp(-2 * k * t_next)) / (2 * k)
                xi_next = xis[np.searchsorted(self.maturities, t_next, side="right") if t_next < self.maturities[-1] else -1]
                v_next = xi_next * np.exp(omega * X - 0.5 * omega ** 2 * var_next)
                vols.append(np.sqrt(np.maximum(v_next, 1e-10)))
        paths = np.array(out)
        paths *= S0 / paths.mean(axis=1, keepdims=True)
        if return_vols:
            return paths, np.array(vols)
        return paths

    def sample_paths(self, n_paths: int = 60_000, seed: int = 2026):
        """Simule (S_paths, a_paths) de forme (N + 1, n_paths) sous le modèle Bergomi 1F calibré."""
        old_n, old_seed, old_Z = self.n_paths, self.seed, self.Z
        try:
            self.n_paths, self.seed = n_paths, seed
            self._setup(self.maturities)
            paths, vols = self.simulate(self.omega, self.k, self.rho, self.xis, return_vols=True)
            idx = [0] + self.mat_idx
            return paths[idx], vols[idx]
        finally:
            self.n_paths, self.seed, self.Z = old_n, old_seed, old_Z

    def calibrate(self, slices, x0=None):
        t0 = time.perf_counter()
        self._setup([sl.T for sl in slices])
        ivv = _target_ivs_and_vegas(slices)
        atm = [float(np.interp(S0, sl.strikes, iv)) for sl, (iv, _) in zip(slices, ivv)]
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
        R = R / R.mean()
        return np.maximum(R[:, None] - np.asarray(ks)[None, :], 0.0).mean(axis=0)


# ==============================================================================
# 5. Rough Bergomi (Bayer, Friz & Gatheral, 2016 — Cholesky Volterra exact + CRN)
# ==============================================================================
class RoughBergomiModel(BaseBenchmarkModel):
    """
    Rough Bergomi à courbe de variance forward constante par morceaux ``xi_0^u`` et exposant de Hurst ``H`` :
        W_tilde_t^H = sqrt(2 H) int_0^t (t - u)^{H - 1/2} dB_u,
        V_t = xi_0^t exp( eta W_tilde_t^H - 1/2 eta^2 t^{2H} ),
        dS_t = sqrt(V_t) S_t (rho dB_t + sqrt(1 - rho^2) dW_perp_t).
    """

    name = "Rough Bergomi"

    def __init__(self, n_paths: int = 20_000, steps_per_year: int = 60, seed: int = 7):
        self.n_paths, self.spy, self.seed = n_paths, steps_per_year, seed
        self._chol_cache: Dict[float, np.ndarray] = {}

    def _setup(self, maturities):
        self.maturities = list(maturities)
        times = [0.0]
        for T in self.maturities:
            n = max(4, int(round((T - times[-1]) * self.spy)))
            times += list(np.linspace(times[-1], T, n + 1)[1:])
        self.times = np.array(times)
        self.mat_idx = [int(np.argmin(np.abs(self.times - T))) for T in self.maturities]
        n_steps = len(self.times) - 1
        rng = np.random.default_rng(self.seed)
        half = self.n_paths // 2
        zj = rng.standard_normal((2 * n_steps, half))
        zp = rng.standard_normal((n_steps, half))
        self._z_joint = np.concatenate([zj, -zj], axis=1)
        self._z_perp = np.concatenate([zp, -zp], axis=1)
        self._chol_cache.clear()

    def _get_chol(self, H: float) -> np.ndarray:
        key = round(float(H), 10)
        if key not in self._chol_cache:
            self._chol_cache[key] = rbergomi_cholesky_factor(self.times, H)
        return self._chol_cache[key]

    def simulate(self, eta: float, H: float, rho: float, xis) -> np.ndarray:
        n_steps = len(self.times) - 1
        L = self._get_chol(H)
        corr = L @ self._z_joint
        W_tilde, dB = corr[:n_steps], corr[n_steps:]

        dts = np.diff(self.times)[:, None]
        xi_curve = np.array([xis[np.searchsorted(self.maturities, t, side="right") if t < self.maturities[-1] else -1]
                             for t in self.times[:-1]])[:, None]
        t_nodes = self.times[1:, None]
        V_after = xi_curve * np.exp(eta * W_tilde - 0.5 * (eta ** 2) * (t_nodes ** (2.0 * H)))
        V_start = np.vstack([np.full((1, W_tilde.shape[1]), float(xis[0])), V_after[:-1]])

        dW = rho * dB + np.sqrt(1.0 - rho ** 2) * np.sqrt(dts) * self._z_perp
        d_logS = -0.5 * V_start * dts + np.sqrt(V_start) * dW
        logS = np.vstack([np.zeros((1, W_tilde.shape[1])), np.cumsum(d_logS, axis=0)])
        paths = S0 * np.exp(logS)
        paths *= S0 / paths.mean(axis=1, keepdims=True)
        return paths

    def calibrate(self, slices, x0=None):
        t0 = time.perf_counter()
        self._setup([sl.T for sl in slices])
        ivv = _target_ivs_and_vegas(slices)
        atm = [float(np.interp(S0, sl.strikes, iv)) for sl, (iv, _) in zip(slices, ivv)]
        w = np.array([a ** 2 * T for a, T in zip(atm, self.maturities)])
        xi0 = np.diff(np.concatenate([[0.0], w])) / np.diff(np.concatenate([[0.0], self.maturities]))
        x0 = x0 if x0 is not None else [1.8, 0.10, -0.70] + list(np.maximum(xi0, 1e-3))

        def residuals(p):
            paths = self.simulate(p[0], p[1], p[2], p[3:])
            r = []
            for sl, (_, vega), j in zip(slices, ivv, self.mat_idx):
                ST = paths[j]
                c = np.maximum(ST[:, None] - sl.strikes[None, :], 0.0).mean(axis=0)
                r.append((c - sl.target_calls) / vega)
            return np.concatenate(r)

        n = len(slices)
        lb = [0.05, 0.02, -0.99] + [1e-4] * n
        ub = [6.0, 0.48, 0.5] + [1.0] * n
        res = least_squares(residuals, x0, bounds=(lb, ub), diff_step=2e-3, max_nfev=40,
                            x_scale=[0.5, 0.05, 0.3] + [0.01] * n)
        self.eta, self.H, self.rho = [float(v) for v in res.x[:3]]
        self.xis = res.x[3:]
        self.paths = self.simulate(self.eta, self.H, self.rho, self.xis)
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
        R = R / R.mean()
        return np.maximum(R[:, None] - np.asarray(ks)[None, :], 0.0).mean(axis=0)


# Registre d'origine conservé intact pour experiments/run_experiments.py (E2)
BENCHMARKS = {"BS": BlackScholesModel, "Heston": HestonModel, "Bergomi1F": Bergomi1FModel}

# Registre complet incluant SABR et Rough Bergomi
ALL_BENCHMARKS = {
    "BS": BlackScholesModel,
    "SABR": SABRModel,
    "Heston": HestonModel,
    "Bergomi1F": Bergomi1FModel,
    "rBergomi": RoughBergomiModel,
}
