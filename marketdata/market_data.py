"""
Données de marché pour les expériences : un même objet `Dataset` pour les cibles synthétiques et
pour les options réelles sur le S&P 500.

Conventions (identiques au reste du dépôt)
------------------------------------------
* Taux et dividendes nuls après normalisation : on travaille en prix FORWARD-normalisés,
      s = 100 * S_T / F_T,   k = 100 * K / F_T,   c = 100 * C / (D_T F_T),
  de sorte que S est une martingale de valeur initiale S0 = 100 sous la mesure forward.
* Une maturité = une `MaturitySlice` (strikes, prix de calls cibles, densité cible sur s_grid).

Jeux de données
---------------
  synth-term     : lognormales 22% (T1) / 25% (T2)            — structure par terme pure
  synth-merton   : diffusion 15% + sauts (krach)              — skew qui s'aplatit avec T
  synth-regime   : vol 14% ou 32% tirée à t = 0               — smile symétrique
  synth-heston   : smile généré par Heston                    — le benchmark Heston y est EXACT
  spx            : instantané Yahoo Finance des options SPX   — deux échéances mensuelles (~3 et ~6 mois)

La densité d'une tranche SPX est obtenue par Breeden-Litzenberger sur un lissage SVI des vols
implicites (les cotations brutes sont trop bruitées pour une dérivée seconde).
"""
from __future__ import annotations

import datetime as dt
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import norm, poisson

from msb.msb_common import SABRParams, bs_call_price, implied_vol_call
from msb.optimizer_2marginals import MaturitySlice, calls_from_density

S0 = 100.0
S_GRID = np.linspace(35.0, 220.0, 200)        # grille commune des densités (unités normalisées)
A_GRID = np.linspace(0.04, 0.60, 40)          # domaine de vol du prior SABR (EDP et Monte-Carlo)
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "spx")


# ==============================================================================
# 1. Conteneur commun
# ==============================================================================
@dataclass
class Dataset:
    name: str
    maturities: List[float]
    densities: np.ndarray                    # (N, Ns) densités cibles de S_{T_i} sur S_GRID
    slices: List[MaturitySlice]              # strikes + prix de calls cibles par maturité
    prior: SABRParams                        # prior SABR suggéré pour les MSB
    s_grid: np.ndarray = field(default_factory=lambda: S_GRID.copy())
    a_grid: np.ndarray = field(default_factory=lambda: A_GRID.copy())
    # Uniquement pour les données réelles : cotations brutes (k, iv_bid, iv_mid, iv_ask) par maturité
    quotes: Optional[List[Dict[str, np.ndarray]]] = None
    info: Dict[str, str] = field(default_factory=dict)

    def target_ivs(self, i: int) -> np.ndarray:
        sl = self.slices[i]
        return np.array([implied_vol_call(c, S0, K, sl.T) for c, K in zip(sl.target_calls, sl.strikes)])


def _normalize(density: np.ndarray) -> np.ndarray:
    ds = S_GRID[1] - S_GRID[0]
    p = np.maximum(density, 1e-300)
    return p / np.sum(p * ds)


def strikes_from_density(density: np.ndarray, n: int = 21, quantiles=(0.05, 0.95)) -> np.ndarray:
    """n strikes équirépartis entre deux quantiles de la densité."""
    ds = S_GRID[1] - S_GRID[0]
    cdf = np.cumsum(_normalize(density)) * ds
    return np.linspace(*np.interp(quantiles, cdf, S_GRID), n)


def _dataset_from_densities(name, maturities, densities, prior, n_strikes=21) -> Dataset:
    dens = np.array([_normalize(d) for d in densities])
    slices = []
    for T, d in zip(maturities, dens):
        K = strikes_from_density(d, n_strikes)
        slices.append(MaturitySlice(T, K, calls_from_density(S_GRID, d, K), target_density=d))
    return Dataset(name, list(maturities), dens, slices, prior)


# ==============================================================================
# 2. Heston : prix semi-fermés (formule de Lewis), utilisés pour synth-heston et par benchmarks.py
# ==============================================================================
_U = np.linspace(1e-6, 200.0, 4001)            # grille d'intégration en fréquence (trapèzes)
_trapz = getattr(np, "trapezoid", None) or np.trapz   # numpy < 2 : trapz


def heston_cf_coeffs(u: np.ndarray, tau: float, kappa, theta, xi, rho):
    """
    phi(u) = E[exp(i u ln(S_tau / S_0))] = exp(C(u) + D(u) v0)  (forme « little trap » d'Albrecher).
    Retourne (C, D) pour un vecteur u complexe.
    """
    d = np.sqrt((rho * xi * 1j * u - kappa) ** 2 + xi ** 2 * (1j * u + u ** 2))
    g = (kappa - rho * xi * 1j * u - d) / (kappa - rho * xi * 1j * u + d)
    e = np.exp(-d * tau)
    D = (kappa - rho * xi * 1j * u - d) / xi ** 2 * (1 - e) / (1 - g * e)
    C = kappa * theta / xi ** 2 * ((kappa - rho * xi * 1j * u - d) * tau - 2 * np.log((1 - g * e) / (1 - g)))
    return C, D


def heston_calls(S: float, strikes: np.ndarray, tau: float, v0, kappa, theta, xi, rho) -> np.ndarray:
    """
    Formule de Lewis :  C = S - sqrt(S K)/pi * int_0^inf Re[e^{i u k} phi(u - i/2)] / (u^2 + 1/4) du,
    k = ln(S/K). `v0` peut être un vecteur (prix conditionnels, utilisés pour les forward-start).
    """
    strikes = np.atleast_1d(strikes).astype(float)
    v0 = np.atleast_1d(v0).astype(float)
    C, D = heston_cf_coeffs(_U - 0.5j, tau, kappa, theta, xi, rho)
    k = np.log(S / strikes)
    phase = np.exp(1j * np.outer(k, _U))                         # (nK, nU)
    cf = np.exp(C[None, :] + np.outer(v0, D))                    # (nV, nU)
    integrand = np.real(cf[:, None, :] * phase[None, :, :]) / (_U ** 2 + 0.25)
    integral = _trapz(integrand, _U, axis=-1)              # (nV, nK)
    prices = S - np.sqrt(S * strikes)[None, :] / np.pi * integral
    prices = np.maximum(prices, np.maximum(S - strikes, 0.0)[None, :])
    return prices[0] if prices.shape[0] == 1 else prices


def density_from_calls(call_fn, T: float) -> np.ndarray:
    """Breeden-Litzenberger : p(K) = d2C/dK2, sur S_GRID, à partir d'une fonction K -> C(K)."""
    h = S_GRID[1] - S_GRID[0]
    K = np.concatenate([[S_GRID[0] - h], S_GRID, [S_GRID[-1] + h]])
    c = call_fn(K)
    return _normalize((c[2:] - 2 * c[1:-1] + c[:-2]) / h ** 2)


# ==============================================================================
# 3. Jeux synthétiques
# ==============================================================================
# Densités de modèles martingales (taux nuls) : les deux maturités sont automatiquement en ordre convexe.
def lognormal_density(s: np.ndarray, S0: float, vol: float, T: float) -> np.ndarray:
    return norm.pdf(np.log(s / S0), loc=-0.5 * vol ** 2 * T, scale=vol * np.sqrt(T)) / s


def merton_density(s, S0, T, vol=0.15, lam=0.6, jump_mean=-0.15, jump_vol=0.10, k_max=20):
    """Densité de S_T dans le modèle de Merton (taux nul) : mélange de Poisson de lognormales."""
    kappa = np.exp(jump_mean + 0.5 * jump_vol ** 2) - 1.0      # E[e^J] - 1 (compensateur)
    x = np.log(s / S0)
    dens = np.zeros_like(s)
    for k in range(k_max + 1):
        mean = (-lam * kappa - 0.5 * vol ** 2) * T + k * jump_mean
        std = np.sqrt(vol ** 2 * T + k * jump_vol ** 2)
        dens += poisson.pmf(k, lam * T) * norm.pdf(x, loc=mean, scale=std)
    return dens / s


def regime_mixture_density(s, S0, T, vols=(0.14, 0.32), weights=(0.7, 0.3)):
    """Vol tirée une fois pour toutes à t = 0 : mélange de lognormales de même moyenne S0."""
    return sum(w * lognormal_density(s, S0, v, T) for v, w in zip(vols, weights))


def bimodal_density(s, S0, T, m_up=112.0, m_dn=88.0, vol=0.09):
    """Événement binaire à t = 0 (+/- 12 %) suivi d'une diffusion lognormale : martingale exacte en ordre convexe."""
    p_up = (S0 - m_dn) / (m_up - m_dn)
    return p_up * lognormal_density(s, m_up, vol, T) + (1.0 - p_up) * lognormal_density(s, m_dn, vol, T)


SYNTH_MATURITIES = [0.25, 0.50]
HESTON_TRUE = dict(v0=0.04, kappa=1.5, theta=0.06, xi=0.8, rho=-0.7)


def synthetic_dataset(kind: str, n_strikes: int = 21) -> Dataset:
    T1, T2 = SYNTH_MATURITIES
    prior = SABRParams(S0=S0, a0=0.18, nu=0.35, rho=-0.30, T=T2)
    s = S_GRID
    if kind == "synth-term":
        dens = [lognormal_density(s, S0, 0.22, T1), lognormal_density(s, S0, 0.25, T2)]
    elif kind == "synth-merton":
        dens = [merton_density(s, S0, T1), merton_density(s, S0, T2)]
    elif kind == "synth-regime":
        dens = [regime_mixture_density(s, S0, T1), regime_mixture_density(s, S0, T2)]
    elif kind == "synth-heston":
        p = HESTON_TRUE
        dens = [density_from_calls(lambda K, T=T: heston_calls(S0, K, T, **p), T) for T in (T1, T2)]
        prior = SABRParams(S0=S0, a0=np.sqrt(p["v0"]), nu=0.35, rho=-0.30, T=T2)
    elif kind == "synth-bimodal":
        dens = [bimodal_density(s, S0, T1), bimodal_density(s, S0, T2)]
    else:
        raise ValueError(f"Jeu synthétique inconnu : {kind}")
    return _dataset_from_densities(kind, SYNTH_MATURITIES, dens, prior, n_strikes)


# ==============================================================================
# 4. S&P 500 : téléchargement, nettoyage, normalisation
# ==============================================================================
def _third_friday(year: int, month: int) -> dt.date:
    d = dt.date(year, month, 15)
    return d + dt.timedelta(days=(4 - d.weekday()) % 7)


def _pick_monthly(expiries: Sequence[str], today: dt.date, months_ahead: float) -> str:
    """Échéance mensuelle (3e vendredi) cotée la plus proche de `months_ahead` mois."""
    target = today + dt.timedelta(days=365.25 * months_ahead / 12)
    monthly = [e for e in expiries
               if dt.date.fromisoformat(e) == _third_friday(*map(int, e.split("-")[:2]))]
    return min(monthly, key=lambda e: abs((dt.date.fromisoformat(e) - target).days))


def fetch_spx_snapshot(months=(3, 6), cache: bool = True) -> "pandas.DataFrame":
    """
    Télécharge (ou relit depuis data/) les chaînes de calls et puts SPX pour deux échéances mensuelles.
    Colonnes : expiry, type ('C'/'P'), strike, bid, ask, root ('SPX' AM ou 'SPXW' PM), asof.
    """
    import pandas as pd

    os.makedirs(DATA_DIR, exist_ok=True)
    today = dt.date.today()
    path = os.path.join(DATA_DIR, f"spx_options_{today:%Y%m%d}.csv")
    # cache=True : on relit l'instantané le plus récent déjà enregistré (résultats reproductibles) ;
    # cache=False : nouveau téléchargement (le fichier du jour est écrasé).
    saved = sorted(f for f in os.listdir(DATA_DIR) if f.startswith("spx_options_") and f.endswith(".csv"))
    if cache and saved:
        return pd.read_csv(os.path.join(DATA_DIR, saved[-1]))

    import yfinance as yf

    tk = yf.Ticker("^SPX")
    rows = []
    for m in months:
        expiry = _pick_monthly(tk.options, today, m)
        chain = tk.option_chain(expiry)
        for typ, df in (("C", chain.calls), ("P", chain.puts)):
            sub = df[["contractSymbol", "strike", "bid", "ask"]].copy()
            sub["root"] = sub["contractSymbol"].str.extract(r"^([A-Z]+)")[0]
            sub["type"] = typ
            sub["expiry"] = expiry
            rows.append(sub.drop(columns="contractSymbol"))
    out = pd.concat(rows, ignore_index=True)
    out["asof"] = dt.datetime.now().isoformat(timespec="minutes")
    out.to_csv(path, index=False)
    return out


def _svi_total_variance(k, a, b, rho, m, sig):
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sig ** 2))


def fit_svi(logk: np.ndarray, ivs: np.ndarray, T: float, weights: Optional[np.ndarray] = None):
    """Paramétrisation SVI brute (Gatheral) de la variance totale w(k) = sigma_imp(k)^2 T."""
    w_obs = ivs ** 2 * T
    wts = np.ones_like(w_obs) if weights is None else weights
    x0 = [w_obs.min() * 0.9, 0.1, -0.5, 0.0, 0.1]
    lb = [-1.0, 1e-4, -0.999, -1.0, 1e-3]
    ub = [1.0, 5.0, 0.999, 1.0, 2.0]
    res = least_squares(lambda p: wts * (_svi_total_variance(logk, *p) - w_obs), x0, bounds=(lb, ub))
    return res.x


def spx_dataset(months=(3, 6), n_strikes: int = 21, max_rel_spread: float = 0.25,
                k_range=(60.0, 135.0), cache: bool = True) -> Dataset:
    """
    Pipeline de nettoyage (voir EXPERIMENT_PLAN.md, section « SPX data ») :
      1. racine AM mensuelle 'SPX' si présente (sinon SPXW), bid > 0, spread relatif < max_rel_spread ;
      2. parité call-put sur les strikes proches de la monnaie :  C - P = D (F - K)  -> D et F par MCO ;
      3. normalisation k = 100 K/F, prix /(D F) * 100 ; on garde les options OUT-of-the-money
         (puts sous F, calls au-dessus) puis on convertit les puts en calls par la parité ;
      4. vols implicites bid / mid / ask, lissage SVI de la vol mid, densité par Breeden-Litzenberger ;
      5. cibles : prix MID du marché à n_strikes strikes cotés (quantiles 5%-95% de la densité SVI) ;
         la densité SVI ne sert qu'aux algorithmes qui demandent une densité (B, C).
    """
    snap = fetch_spx_snapshot(months, cache)
    asof = dt.datetime.fromisoformat(str(snap["asof"].iloc[0]))
    slices, dens_all, quotes, maturities, info = [], [], [], [], {"asof": str(asof)}

    for expiry, grp in snap.groupby("expiry"):
        roots = set(grp["root"])
        grp = grp[grp["root"] == ("SPX" if "SPX" in roots else "SPXW")]
        # Expiration AM du vendredi (~9h30 ET = 14h30 UTC) ; maturité ACT/365
        T = ((dt.datetime.fromisoformat(expiry) + dt.timedelta(hours=14.5)) - asof).total_seconds() / (365 * 86400)

        calls = grp[grp["type"] == "C"].set_index("strike")
        puts = grp[grp["type"] == "P"].set_index("strike")
        both = calls.join(puts, lsuffix="_c", rsuffix="_p", how="inner")
        both = both[(both["bid_c"] > 0) & (both["bid_p"] > 0)]
        mid_c = 0.5 * (both["bid_c"] + both["ask_c"])
        mid_p = 0.5 * (both["bid_p"] + both["ask_p"])
        K_all = both.index.values.astype(float)
        diff = (mid_c - mid_p).values
        near = np.argsort(np.abs(diff))[:20]                    # 20 strikes les plus proches de la monnaie
        slope, intercept = np.polyfit(K_all[near], diff[near], 1)
        D = -slope
        F = intercept / D

        q = grp.copy()
        q = q[(q["bid"] > 0) & (q["ask"] > q["bid"])]
        q = q[(q["ask"] - q["bid"]) / (0.5 * (q["ask"] + q["bid"])) < max_rel_spread]
        q = q[((q["type"] == "P") & (q["strike"] < F)) | ((q["type"] == "C") & (q["strike"] >= F))]
        k = 100.0 * q["strike"].values / F
        sign = np.where(q["type"].values == "P", 1.0, 0.0)      # put -> call : C = P + D (F - K)
        conv = lambda px: 100.0 * (px / D + sign * (F - q["strike"].values)) / F
        c_bid, c_ask = conv(q["bid"].values), conv(q["ask"].values)
        keep = (k > k_range[0]) & (k < k_range[1])
        k, c_bid, c_ask = k[keep], c_bid[keep], c_ask[keep]
        order = np.argsort(k)
        k, c_bid, c_ask = k[order], c_bid[order], c_ask[order]
        c_mid = 0.5 * (c_bid + c_ask)
        iv = lambda c: np.array([implied_vol_call(ci, S0, ki, T) for ci, ki in zip(c, k)])
        iv_bid, iv_mid, iv_ask = iv(c_bid), iv(c_mid), iv(c_ask)
        ok = np.isfinite(iv_mid) & np.isfinite(iv_bid) & np.isfinite(iv_ask)
        k, iv_bid, iv_mid, iv_ask, c_mid = k[ok], iv_bid[ok], iv_mid[ok], iv_ask[ok], c_mid[ok]

        svi = fit_svi(np.log(k / S0), iv_mid, T)
        svi_iv = lambda KK: np.sqrt(np.maximum(_svi_total_variance(np.log(KK / S0), *svi), 1e-8) / T)
        dens = density_from_calls(lambda KK: np.array([bs_call_price(S0, x, T, v) for x, v in zip(KK, svi_iv(KK))]), T)

        lo, hi = np.interp([0.05, 0.95], np.cumsum(dens) * (S_GRID[1] - S_GRID[0]), S_GRID)
        inside = np.where((k >= lo) & (k <= hi))[0]
        pick = inside[np.unique(np.linspace(0, len(inside) - 1, n_strikes).round().astype(int))]
        K_t, C_t = k[pick], c_mid[pick]          # cibles = prix mid du marché (pas le lissage SVI)

        maturities.append(T)
        dens_all.append(dens)
        slices.append(MaturitySlice(T, K_t, C_t, target_density=dens))
        quotes.append({"k": k, "iv_bid": iv_bid, "iv_mid": iv_mid, "iv_ask": iv_ask, "svi": svi})
        info[f"T={T:.3f}"] = f"expiry {expiry}, F={F:.2f}, D={D:.5f}, {len(k)} quotes OTM"

    atm = float(np.sqrt(_svi_total_variance(0.0, *quotes[0]["svi"]) / maturities[0]))
    prior = SABRParams(S0=S0, a0=atm, nu=0.35, rho=-0.30, T=maturities[-1])
    ds = Dataset("spx", maturities, np.array(dens_all), slices, prior, quotes=quotes, info=info)
    return ds


def load_dataset(name: str, **kw) -> Dataset:
    return spx_dataset(**kw) if name == "spx" else synthetic_dataset(name, **kw)


ALL_DATASETS = ["synth-term", "synth-merton", "synth-regime", "synth-heston", "spx"]


if __name__ == "__main__":   # depuis la racine : python -m marketdata.market_data
    for name in ALL_DATASETS:
        d = load_dataset(name)
        print(f"{name:14s} T={['%.3f' % t for t in d.maturities]}  a0={d.prior.a0:.3f}  "
              f"ATM IV={[round(float(np.interp(S0, s.strikes, d.target_ivs(i))) * 100, 2) for i, s in enumerate(d.slices)]}")
        for k, v in d.info.items():
            print("   ", k, v)
