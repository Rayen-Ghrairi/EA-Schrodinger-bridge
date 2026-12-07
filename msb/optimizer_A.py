import numpy as np
from scipy import sparse
from typing import Callable, Dict, Optional

from .base import BaseMSBCalibrator
from .msb_common import SABRParams, SABRGrid, implied_vol_call, martingale_projection


class DualHJBCalibrator(BaseMSBCalibrator):
    code = "A"
    name = "MSB (A — Dual HJB)"
    default_iters = 30
    """
    Algorithme A : calibration MSB par dualité sur un nombre FINI de calls.

    Problème primal (sur la classe des mesures P ~ P^0 sous lesquelles S reste martingale) :
        min_P  KL(P | P^0)    s.c.   E_P[(S_T - K_a)^+] = C_tgt_a,   a = 1..n

    Niveau interne (contrainte martingale EXACTE pour omega fixé) : seule la partie de dB orthogonale
    à dW peut recevoir un drift (sinon S perdrait sa propriété de martingale). La valeur
        u(t,x,y) = inf_theta E[ sum_a omega_a g_a(S_T) + 1/2 int_t^T theta^2 ds ]
    vérifie l'EDP HJB
        d_t u + L0 u - 1/2 (1 - rho^2) nu^2 (d_y u)^2 = 0,     u(T) = sum_a omega_a g_a,
    et le contrôle optimal ajoute au log-vol y le drift  -(1 - rho^2) nu^2 d_y u.

    Niveau externe : la fonction duale  Psi(omega) = u(0, x0, y0) - omega . C_tgt  est concave, avec
        gradient  dPsi/domega_a        = G_a(0) - C_tgt_a               (théorème de l'enveloppe)
        hessien   d2Psi/domega_a omega_b = -E_{P*}[ int_0^T (1-rho^2) nu^2 d_y G_a d_y G_b dt ]
    (moins la covariance de la partie NON couvrable des payoffs). On la maximise par Newton amorti
    de type Levenberg-Marquardt avec recherche linéaire d'Armijo.

    Le gradient discret est EXACT : G_a résout la linéarisation exacte du schéma HJB discret. Les
    prix sont lus via la passe adjointe (mêmes nombres que G_a(0), à la précision machine).
    """

    def __init__(
        self,
        params: SABRParams,
        s_grid: np.ndarray,              # Grille 1D des prix (Ns,) — sert aux densités et diagnostics
        a_grid: np.ndarray,              # Grille 1D des vols (Na,) — fixe le domaine EDP en y
        target_marginals: Optional[np.ndarray] = None,  # Densité cible (1, Ns), optionnelle
        strikes: Optional[np.ndarray] = None,           # Strikes K_1..K_n calibrés
        target_calls: Optional[np.ndarray] = None,      # Prix cibles C_tgt (sinon déduits de la densité)
        nx: int = 161, ny: int = 48, nt: int = 100,
        iv_tol: float = 1e-4,            # Tolérance sur l'erreur de vol implicite (1 bp de vol)
        max_line_search: int = 12,
    ):
        self.params = params
        self.N = 1
        self.s_grid = s_grid
        self.ds = float(s_grid[1] - s_grid[0])
        self.iv_tol = iv_tol
        self.max_line_search = max_line_search

        if target_marginals is not None:
            if target_marginals.shape[0] != 1:
                raise ValueError("L'algorithme A est formulé pour une seule maturité (N = 1).")
            self.target_marginals = np.maximum(target_marginals.copy(), 1e-12)
            self.target_marginals[0] /= np.sum(self.target_marginals[0] * self.ds)
        else:
            self.target_marginals = None

        # Strikes par défaut : 21 strikes entre les quantiles 3% et 97% de la densité cible
        if strikes is None:
            if self.target_marginals is None:
                raise ValueError("Fournir `strikes` ou `target_marginals`.")
            cdf = np.cumsum(self.target_marginals[0]) * self.ds
            lo, hi = np.interp([0.03, 0.97], cdf, s_grid)
            strikes = np.linspace(lo, hi, 21)
        self.strikes = np.asarray(strikes, dtype=float)

        if target_calls is None:
            if self.target_marginals is None:
                raise ValueError("Fournir `target_calls` ou `target_marginals`.")
            target_calls = np.array([
                np.sum(np.maximum(s_grid - K, 0.0) * self.target_marginals[0] * self.ds) for K in self.strikes
            ])
        self.target_calls = np.asarray(target_calls, dtype=float)
        self.target_ivs = np.array([
            implied_vol_call(c, params.S0, K, params.T) for c, K in zip(self.target_calls, self.strikes)
        ])

        self.grid = SABRGrid(params, s_grid[0], s_grid[-1], a_grid[0], a_grid[-1], nx, ny, nt)
        g = self.grid
        self.payoffs = np.maximum(g.s_flat[:, None] - self.strikes[None, :], 0.0)  # g_a sur la grille
        self.c = (1.0 - params.rho ** 2) * params.nu ** 2

        self.omega = np.zeros(len(self.strikes))
        self.lam = 1e-3            # Amortissement Levenberg-Marquardt
        self.n_iter = 0
        self.n_evals = 0
        self.stalled = False
        self.maturities = [float(params.T)]
        self.state = self._evaluate(self.omega, with_hessian=True)
        self._prior_mass_x = self.state["mass_x"].copy()

    @classmethod
    def from_dataset(cls, dataset, **kwargs) -> "DualHJBCalibrator":
        """Instancie A sur la dernière maturité d'un ``marketdata.Dataset``."""
        from dataclasses import replace
        sl = dataset.slices[-1]
        p = replace(dataset.prior, T=sl.T)
        return cls(
            p, dataset.s_grid, dataset.a_grid,
            target_marginals=dataset.densities[-1][None, :],
            strikes=sl.strikes, target_calls=sl.target_calls,
            **kwargs,
        )

    # ------------------------------------------------------------- niveau interne
    def _evaluate(self, omega: np.ndarray, with_hessian: bool = False) -> Optional[Dict]:
        """
        Résout le niveau interne pour omega : u, densité terminale, prix, Psi, gradient (et hessien).
        Retourne None si le schéma explicite sort de sa zone de stabilité (pas rejeté).
        """
        g = self.grid
        self.n_evals += 1
        # HJB rétrograde (u(T) = sum omega_a g_a) puis loi de S_T sous P* par la passe adjointe
        proj = martingale_projection(g, self.payoffs @ omega, store_levels=with_hessian)
        if proj is None:
            return None
        u0, drift, q, levels = proj["u0"], proj["drift"], proj["q"], proj["levels"]
        b_max = proj["b_max"]
        prices = self.payoffs.T @ q
        st = {
            "omega": omega.copy(),
            "psi": float(u0[g.idx0] - omega @ self.target_calls),
            "grad": prices - self.target_calls,  # dPsi / domega
            "prices": prices,
            "q": q,
            "mass_x": g.x_marginal(q),
            "u0": u0,
        }

        if with_hessian:
            # Passe rétrograde batchée des G_a (algorithme A tel qu'écrit) + accumulation du hessien
            n_k = len(omega)
            Mh = np.zeros((n_k, n_k))

            def explicit_G(n, V):
                return drift[n][:, None] * (g.Dy @ V)

            def accumulate(n, V):
                dyG = g.Dy @ V
                active = np.abs(drift[n]) < b_max          # H''(p) = -c là où la borne est inactive, 0 sinon
                w = self.c * g.dts[n] * levels[n + 1] * active
                Mh[:] += dyG.T @ (w[:, None] * dyG)

            G0 = g.backward(self.payoffs, explicit=explicit_G, callback=accumulate)
            st["hessian"] = -0.5 * (Mh + Mh.T)       # d2Psi / domega^2 (semi-définie négative)
            st["prices_backward"] = G0[g.idx0]      # = prices (contrôle de cohérence)
        return st

    # ------------------------------------------------------------- niveau externe
    def iterate(self):
        """Une itération de Newton-Levenberg-Marquardt sur la duale concave Psi(omega)."""
        if self.is_converged():
            return
        st = self.state
        grad = st["grad"]
        M = -st["hessian"]
        scale = np.mean(np.diag(M)) + 1e-300

        for _ in range(self.max_line_search):
            A = M + self.lam * np.diag(np.diag(M)) + (1e-10 + 1e-6 * self.lam) * scale * np.eye(len(grad))
            step = np.linalg.solve(A, grad)          # direction de montée de Newton
            trial = self._evaluate(self.omega + step)
            if trial is not None and trial["psi"] >= st["psi"] + 1e-4 * (grad @ step):
                self.lam = max(self.lam / 3.0, 1e-8)
                self.omega = trial["omega"]
                self.state = self._evaluate(self.omega, with_hessian=True)
                self.n_iter += 1
                return
            self.lam *= 10.0
        self.stalled = True

    def finalize(self):
        """Pas de post-traitement : l'état courant est déjà cohérent."""
        pass

    # -------------------------------------------------------------- diagnostics
    def model_ivs(self) -> np.ndarray:
        return np.array([
            implied_vol_call(c, self.params.S0, K, self.params.T)
            for c, K in zip(self.state["prices"], self.strikes)
        ])

    def max_iv_err(self) -> float:
        err = np.abs(self.model_ivs() - self.target_ivs)
        return float(np.nanmax(err)) if np.any(np.isfinite(err)) else float("inf")

    def is_converged(self) -> bool:
        return self.stalled or self.max_iv_err() < self.iv_tol

    def get_induced_density(self, maturity_idx: int = 0, prior: bool = False) -> np.ndarray:
        mass = self._prior_mass_x if prior else self.state["mass_x"]
        return self.grid.density_on(mass, self.s_grid)

    def call_prices(self, T: float, strikes, prior: bool = False) -> np.ndarray:
        """Prix de calls E[(S_T - K)^+] (interface commune avec MSBModel et BENCHMARKS)."""
        mass = self._prior_mass_x if prior else self.state["mass_x"]
        k = np.asarray(strikes, dtype=float)
        return np.maximum(self.grid.s_nodes[:, None] - k[None, :], 0.0).T @ mass

    def compute_diagnostics(self) -> Dict[str, float]:
        g = self.grid
        mass = self.state["mass_x"]
        diag = {
            "max_martingale_err": float(abs(g.s_nodes @ mass - self.params.S0)),
            "max_iv_err": self.max_iv_err(),
            "dual_value": self.state["psi"],  # = KL(P*|P^0) à l'optimum (dualité forte)
            "ess_ratio": float("nan"),
        }
        if self.target_marginals is not None:
            p = self.get_induced_density(0)
            diag["max_marginal_l1_err"] = float(np.sum(np.abs(p - self.target_marginals[0])) * self.ds)
        return diag

    def price_payoff(self, payoff_fn: Callable[[np.ndarray], np.ndarray], prior: bool = False) -> float:
        """Prix d'un payoff européen écrit comme pour S_paths (utiliser S[-1] ou S[1] pour S_T)."""
        mass = self._prior_mass_x if prior else self.state["mass_x"]
        return float(np.sum(mass * payoff_fn(self.grid.pseudo_paths())))

    # ------------------------------------------------------------------ sorties
    def extra_vol_drift(self) -> np.ndarray:
        """Drift additionnel du log-vol à t = 0 : -(1 - rho^2) nu^2 d_y u (borné), forme (nx, ny)."""
        g = self.grid
        b_max = 0.9 * g.dy / g.dt
        return np.clip(-self.c * (g.Dy @ self.state["u0"]), -b_max, b_max).reshape(g.nx, g.ny)

    def hedge_ratio(self) -> np.ndarray:
        """Multiplicateur de la contrainte martingale à t = 0 : Delta* = -(d_x u + rho nu e^{-y} d_y u) / s."""
        g, p = self.grid, self.params
        u = self.state["u0"]
        delta = -(g.Dx @ u + p.rho * p.nu / g.a_flat * (g.Dy @ u)) / g.s_flat
        return delta.reshape(g.nx, g.ny)
