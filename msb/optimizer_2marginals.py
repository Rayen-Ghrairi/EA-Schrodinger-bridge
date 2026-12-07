"""
Calibration MSB sur DEUX maturités (deux marginales) — extension de l'algorithme A.

Problème
--------
    min_P KL(P | P^0)   s.c.   S martingale sous P,
                               E_P[(S_{T_1} - K)^+] = C_1(K)   pour les strikes cotés à T_1,
                               E_P[(S_{T_2} - K)^+] = C_2(K)   pour les strikes cotés à T_2.

Dual
----
Un poids omega par option. Le potentiel terminal devient phi = sum_{T_1} omega g + sum_{T_2} omega g,
et la fonction valeur u résout la même EDP HJB que l'algorithme A, avec un SAUT à T_1 :

    d_t u + L0 u - 1/2 (1 - rho^2) nu^2 (d_y u)^2 = 0     sur [0, T_1) et (T_1, T_2]
    u(T_2)   = sum_{options T_2} omega_a g_a
    u(T_1-)  = u(T_1+) + sum_{options T_1} omega_a g_a

La duale Psi(omega) = u(0, x0, y0) - omega . C est concave ; gradient = prix modèle - prix cibles,
hessien = -E[ int (1-rho^2) nu^2 d_y G_a d_y G_b dt ] (G_a = prix de l'option a, nul après sa maturité).
On la maximise par Newton amorti (Levenberg-Marquardt + recherche d'Armijo), comme dans optimizer_A.py.

Condition nécessaire sur les données : les cibles doivent être en ordre convexe (pas d'arbitrage
calendaire), c.-à-d. C_2(K) >= C_1(K) pour tout K. `check_calendar_arbitrage` le vérifie.

Organisation du fichier
-----------------------
    MaturitySlice                 les données d'une maturité (strikes, prix cibles, vols implicites)
    check_calendar_arbitrage      contrôle C_2 >= C_1 sur les strikes communs
    TwoMarginalCalibrator         le calibrateur (niveau interne HJB + Newton externe)
      .from_densities(...)        construit les cibles à partir de densités (données synthétiques)
      .iterate() / .calibrate()   une itération de Newton / boucle complète
      .compute_diagnostics()      erreurs par maturité
      .price_european(fn, i)      prix d'un payoff européen à la maturité i
"""
import warnings
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .base import BaseMSBCalibrator
from .msb_common import SABRParams, SABRGrid, implied_vol_call, martingale_projection


# ==============================================================================
# 1. Données d'une maturité
# ==============================================================================
@dataclass
class MaturitySlice:
    """Les options cotées à une maturité T (calls, taux nuls / prix forward-normalisés)."""
    T: float
    strikes: np.ndarray
    target_calls: np.ndarray
    target_density: Optional[np.ndarray] = None   # densité de S_T sur s_grid, si connue (synthétique)
    target_ivs: np.ndarray = field(init=False)

    def __post_init__(self):
        self.strikes = np.asarray(self.strikes, dtype=float)
        self.target_calls = np.asarray(self.target_calls, dtype=float)
        self.target_ivs = np.full(len(self.strikes), np.nan)   # rempli par le calibrateur (S0 connu)


def calls_from_density(s_grid: np.ndarray, density: np.ndarray, strikes: np.ndarray) -> np.ndarray:
    """Prix de calls E[(S - K)^+] par quadrature d'une densité sur s_grid."""
    ds = s_grid[1] - s_grid[0]
    p = np.maximum(density, 0.0)
    p = p / np.sum(p * ds)
    return np.array([np.sum(np.maximum(s_grid - K, 0.0) * p * ds) for K in strikes])


def check_calendar_arbitrage(slices: Sequence[MaturitySlice], tol: float = 1e-6) -> List[str]:
    """
    Vérifie l'ordre convexe entre maturités successives : C_{i+1}(K) >= C_i(K) sur les strikes de
    T_{i+1} couverts par T_i (interpolation linéaire de C_i). Retourne la liste des violations.
    """
    problems = []
    for i in range(len(slices) - 1):
        a, b = slices[i], slices[i + 1]
        inside = (b.strikes >= a.strikes.min()) & (b.strikes <= a.strikes.max())
        c_a = np.interp(b.strikes[inside], a.strikes, a.target_calls)
        gap = b.target_calls[inside] - c_a
        for K, g in zip(b.strikes[inside], gap):
            if g < -tol:
                problems.append(f"T={a.T:g} -> T={b.T:g}, K={K:.2f} : C_2 - C_1 = {g:.2e} < 0")
    return problems


# ==============================================================================
# 2. Calibrateur
# ==============================================================================
class TwoMarginalCalibrator(BaseMSBCalibrator):
    code = "A2"
    name = "MSB (A2 — Dual HJB multi-maturités)"
    default_iters = 30
    """
    Calibrateur MSB par dualité sur les calls de deux maturités (fonctionne aussi pour N >= 1).

    Paramètres principaux
    ---------------------
    params  : prior SABR (S0, a0, nu, rho). params.T est remplacé par la dernière maturité.
    slices  : une MaturitySlice par maturité, triées par T croissant.
    s_grid  : grille 1D des prix (sert au domaine EDP en S, aux densités et aux diagnostics).
    a_grid  : grille 1D des vols (domaine EDP en y = ln a).
    """

    def __init__(
        self,
        params: SABRParams,
        slices: Sequence[MaturitySlice],
        s_grid: np.ndarray,
        a_grid: np.ndarray,
        nx: int = 161, ny: int = 48, nt: int = 100,
        # Arrêt : max |erreur de vol implicite| < iv_tol. 2 bp par défaut : le dernier bp coûte très cher en
        # entropie (KL x3 sur la structure par terme 22%/25%) pour une précision bien inférieure au bid-ask.
        iv_tol: float = 2e-4,
        max_line_search: int = 12,
    ):
        self.slices = sorted(slices, key=lambda sl: sl.T)
        self.maturities = [sl.T for sl in self.slices]
        self.N = len(self.slices)
        self.params = replace(params, T=self.maturities[-1])
        self.s_grid = s_grid
        self.ds = float(s_grid[1] - s_grid[0])
        self.iv_tol = iv_tol
        self.max_line_search = max_line_search

        # Contrôle des données : arbitrage calendaire
        problems = check_calendar_arbitrage(self.slices)
        if problems:
            warnings.warn("Cibles non ordonnées convexement (arbitrage calendaire) :\n  " + "\n  ".join(problems))

        # Grille EDP dont le temps tombe exactement sur chaque maturité
        self.grid = SABRGrid(
            self.params, s_grid[0], s_grid[-1], a_grid[0], a_grid[-1], nx, ny, nt,
            maturities=self.maturities,
        )
        g = self.grid

        # Payoffs g_a sur la grille, et position de chaque maturité dans le vecteur omega
        self.payoffs = [np.maximum(g.s_flat[:, None] - sl.strikes[None, :], 0.0) for sl in self.slices]
        sizes = [len(sl.strikes) for sl in self.slices]
        bounds = np.concatenate([[0], np.cumsum(sizes)])
        self.blocks = [slice(bounds[i], bounds[i + 1]) for i in range(self.N)]
        self.target_calls = np.concatenate([sl.target_calls for sl in self.slices])
        for sl in self.slices:
            sl.target_ivs = self._ivs(sl.target_calls, sl)

        self.c = (1.0 - self.params.rho ** 2) * self.params.nu ** 2
        self.omega = np.zeros(int(bounds[-1]))
        self.lam = 1e-3            # amortissement Levenberg-Marquardt
        self.n_iter = 0
        self.history: List[Dict[str, float]] = []

        self.state = self._solve_inner(self.omega, with_hessian=True)
        self.prior_state = self.state

    # ------------------------------------------------------------------ helpers
    @classmethod
    def from_dataset(cls, dataset, **kwargs) -> "TwoMarginalCalibrator":
        """Instancie A2 directement depuis un ``marketdata.Dataset``."""
        return cls(dataset.prior, dataset.slices, dataset.s_grid, dataset.a_grid, **kwargs)

    @classmethod
    def from_densities(
        cls,
        params: SABRParams,
        maturities: Sequence[float],
        densities: np.ndarray,          # forme (N, Ns) : densité cible de S_{T_i} sur s_grid
        s_grid: np.ndarray,
        a_grid: np.ndarray,
        n_strikes: int = 21,
        quantiles=(0.03, 0.97),
        **kwargs,
    ) -> "TwoMarginalCalibrator":
        """Données synthétiques : strikes entre deux quantiles de chaque densité, prix par quadrature."""
        ds = s_grid[1] - s_grid[0]
        slices = []
        for T, dens in zip(maturities, densities):
            p = np.maximum(dens, 0.0)
            p = p / np.sum(p * ds)
            cdf = np.cumsum(p) * ds
            lo, hi = np.interp(quantiles, cdf, s_grid)
            strikes = np.linspace(lo, hi, n_strikes)
            slices.append(MaturitySlice(T, strikes, calls_from_density(s_grid, p, strikes), target_density=p))
        return cls(params, slices, s_grid, a_grid, **kwargs)

    def _ivs(self, prices: np.ndarray, sl: MaturitySlice) -> np.ndarray:
        return np.array([implied_vol_call(c, self.params.S0, K, sl.T) for c, K in zip(prices, sl.strikes)])

    def _potentials(self, omega: np.ndarray):
        """omega -> (potentiel terminal à T_N, sauts {noeud de T_i : potentiel de T_i} pour i < N)."""
        terminal = self.payoffs[-1] @ omega[self.blocks[-1]]
        jumps = {
            self.grid.maturity_nodes[i]: self.payoffs[i] @ omega[self.blocks[i]]
            for i in range(self.N - 1)
        }
        return terminal, jumps

    # ------------------------------------------------------------- niveau interne
    def _solve_inner(self, omega: np.ndarray, with_hessian: bool = False) -> Optional[Dict]:
        """
        Pour omega fixé : HJB rétrograde (avec saut à T_1), lois de S aux maturités par la passe
        adjointe, prix modèle, Psi et gradient. Avec with_hessian : passe rétrograde des G_a et hessien.
        """
        g = self.grid
        terminal, jumps = self._potentials(omega)
        proj = martingale_projection(g, terminal, store_levels=True, jumps=jumps)
        if proj is None:
            return None
        levels = proj["levels"]
        laws = [levels[k] for k in g.maturity_nodes]                    # loi de (S, a) à chaque T_i
        prices = np.concatenate([P.T @ q for P, q in zip(self.payoffs, laws)])

        state = {
            "omega": omega.copy(),
            "psi": float(proj["u0"][g.idx0] - omega @ self.target_calls),
            "grad": prices - self.target_calls,
            "prices": prices,
            "mass_x": [g.x_marginal(q) for q in laws],
            "u0": proj["u0"],
        }
        if with_hessian:
            state["hessian"] = self._hessian(proj["drift"], proj["b_max"], levels)
        return state

    def _hessian(self, drift, b_max, levels) -> np.ndarray:
        """
        d2 Psi / d omega^2 = -E[ int c d_y G_a d_y G_b dt ]. Toutes les options sont propagées dans une
        seule passe rétrograde : la colonne d'une option de T_1 vaut 0 sur (T_1, T_2] puis reçoit son
        payoff en saut à T_1.
        """
        g = self.grid
        n_opt = len(self.omega)
        terminal = np.zeros((g.n_nodes, n_opt))
        terminal[:, self.blocks[-1]] = self.payoffs[-1]
        jumps = {}
        for i in range(self.N - 1):
            J = np.zeros((g.n_nodes, n_opt))
            J[:, self.blocks[i]] = self.payoffs[i]
            jumps[g.maturity_nodes[i]] = J

        M = np.zeros((n_opt, n_opt))

        def accumulate(n, V):
            dyG = g.Dy @ V
            active = np.abs(drift[n]) < b_max       # là où la borne de contrôle est inactive
            w = self.c * g.dts[n] * levels[n + 1] * active
            M[:] += dyG.T @ (w[:, None] * dyG)

        g.backward(
            terminal,
            explicit=lambda n, V: drift[n][:, None] * (g.Dy @ V),
            callback=accumulate,
            jumps=jumps,
        )
        return -0.5 * (M + M.T)

    # ------------------------------------------------------------- niveau externe
    def iterate(self):
        """Une itération de Newton-Levenberg-Marquardt sur la duale concave Psi(omega)."""
        if self.is_converged():
            return
        grad = self.state["grad"]
        M = -self.state["hessian"]
        scale = np.mean(np.diag(M)) + 1e-300

        for _ in range(self.max_line_search):
            A = M + self.lam * np.diag(np.diag(M)) + (1e-10 + 1e-6 * self.lam) * scale * np.eye(len(grad))
            step = np.linalg.solve(A, grad)
            trial = self._solve_inner(self.omega + step)
            if trial is not None and trial["psi"] >= self.state["psi"] + 1e-4 * (grad @ step):
                self.lam = max(self.lam / 3.0, 1e-8)
                self.omega = trial["omega"]
                self.state = self._solve_inner(self.omega, with_hessian=True)
                break
            self.lam *= 10.0
        self.n_iter += 1
        self.history.append(self.compute_diagnostics())

    def calibrate(self, max_iter: int = 30, verbose: bool = True) -> "TwoMarginalCalibrator":
        """Boucle complète, arrêtée quand toutes les vols implicites sont à moins de iv_tol."""
        # Garde-fou : si les cibles sont presque inatteignables depuis le prior (drift de vol borné), Newton
        # peut dépasser l'optimum puis s'enliser. On garde le meilleur itéré (erreur max la plus faible)
        # et on s'arrête quand la recherche linéaire ne progresse plus.
        best_err, best = self._worst_err(), (self.omega.copy(), self.state)
        for _ in range(max_iter):
            if self.is_converged() or self.lam > 1e8:
                break
            self.iterate()
            err = self._worst_err()
            if err < best_err:
                best_err, best = err, (self.omega.copy(), self.state)
            if verbose:
                d = self.history[-1]
                errs = "  ".join(f"T={T:g}: {d[f'max_iv_err_{i}'] * 1e4:6.2f} bp" for i, T in enumerate(self.maturities))
                print(f"iter {self.n_iter:2d} | {errs} | KL = {d['dual_value']:.4f}")
        if self._worst_err() > best_err:
            self.omega, self.state = best
            if verbose:
                print(f"retour au meilleur itéré : erreur max {best_err * 1e4:.2f} bp")
        return self

    def _worst_err(self) -> float:
        return max(self.max_iv_err(i) for i in range(self.N))

    def finalize(self):
        pass

    # -------------------------------------------------------------- résultats
    def model_ivs(self, i: int) -> np.ndarray:
        return self._ivs(self.state["prices"][self.blocks[i]], self.slices[i])

    def max_iv_err(self, i: int) -> float:
        err = np.abs(self.model_ivs(i) - self.slices[i].target_ivs)
        return float(np.nanmax(err)) if np.any(np.isfinite(err)) else float("inf")

    def is_converged(self) -> bool:
        return max(self.max_iv_err(i) for i in range(self.N)) < self.iv_tol

    def get_induced_density(self, i: int = 0, prior: bool = False) -> np.ndarray:
        """Densité de S_{T_i} sur s_grid (sous P* ou sous le prior)."""
        st = self.prior_state if prior else self.state
        return self.grid.density_on(st["mass_x"][i], self.s_grid)

    def price_european(self, payoff_fn: Callable[[np.ndarray], np.ndarray], i: int, prior: bool = False) -> float:
        """Prix de payoff_fn(S_{T_i}) (fonction vectorisée du prix)."""
        st = self.prior_state if prior else self.state
        return float(np.sum(st["mass_x"][i] * payoff_fn(self.grid.s_nodes)))

    def call_prices(self, T: float, strikes, prior: bool = False) -> np.ndarray:
        """Prix de calls E[(S_T - K)^+] (interface commune avec MSBModel et BENCHMARKS)."""
        i = int(np.argmin(np.abs(np.asarray(self.maturities) - T)))
        st = self.prior_state if prior else self.state
        k = np.asarray(strikes, dtype=float)
        return np.maximum(self.grid.s_nodes[:, None] - k[None, :], 0.0).T @ st["mass_x"][i]

    def forward_start(self, T1: float, T2: float, ks) -> np.ndarray:
        """Prix d'options forward-start E[(S_{T2}/S_{T1} - k)^+] via MSBModel."""
        from .msb_pricing import MSBModel
        return MSBModel.from_two_marginal(self).forward_start(T1, T2, ks)

    def compute_diagnostics(self) -> Dict[str, float]:
        g = self.grid
        diag = {"dual_value": self.state["psi"], "ess_ratio": float("nan")}   # = KL(P* | P^0) à l'optimum
        mart_errs, iv_errs, l1_errs = [], [], []
        for i, sl in enumerate(self.slices):
            mass = self.state["mass_x"][i]
            iv_e = self.max_iv_err(i)
            m_e = float(abs(g.s_nodes @ mass - self.params.S0))
            diag[f"max_iv_err_{i}"] = iv_e
            diag[f"martingale_err_{i}"] = m_e
            iv_errs.append(iv_e)
            mart_errs.append(m_e)
            if sl.target_density is not None:
                p = self.get_induced_density(i)
                l1 = float(np.sum(np.abs(p - sl.target_density)) * self.ds)
                diag[f"marginal_l1_err_{i}"] = l1
                l1_errs.append(l1)
        diag["max_iv_err"] = float(max(iv_errs)) if iv_errs else float("nan")
        diag["max_martingale_err"] = float(max(mart_errs)) if mart_errs else float("nan")
        diag["max_marginal_l1_err"] = float(max(l1_errs)) if l1_errs else float("nan")
        return diag
