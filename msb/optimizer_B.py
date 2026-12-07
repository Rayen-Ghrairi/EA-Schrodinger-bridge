import numpy as np
from scipy import sparse
from typing import Callable, Dict, Optional

from .base import BaseMSBCalibrator
from .msb_common import SABRParams, SABRGrid, martingale_projection


class PicardSinkhornPDE(BaseMSBCalibrator):
    code = "B"
    name = "MSB (B — Picard EDP)"
    default_iters = 150
    """
    Algorithme B : Sinkhorn martingale en temps continu, résolu par EDP.

    La mesure calibrée a la forme duale
        dP/dP^0  ∝  exp( -f(S_T) - int_0^T Delta(t, S_t, a_t) dS_t )
    et l'on alterne deux projections :

    (M) étape martingale, f gelé : U(t,s,a) = E0[ exp(-f(S_T) - int_t^T Delta dS) | S_t = s, a_t = a ],
        Delta = (d_s + rho nu / s * d_a) ln U. S est martingale sous P ssi cette relation tient avec le
        MÊME Delta des deux côtés : c'est un point fixe.
          - m_step="picard" : l'algorithme tel qu'écrit. Une (ou n_picard) passe(s) de l'EDP LINÉAIRE de U
            avec l'ancien Delta, puis mise à jour de Delta. Converge quadratiquement à f fixé, mais couplé à
            (C) il est fragile : le potentiel +1/2 delta^2 a^2 amplifie les queues et les bords. Gardé comme
            référence ; sur les cibles du banc d'essai il diverge en ~10 itérations.
          - m_step="exact" (défaut) : on résout directement le point fixe. Avec u = -ln U, il équivaut à
                d_t u + L0 u - 1/2 (1 - rho^2) nu^2 (d_y u)^2 = 0,   u(T) = f
            (même EDP HJB que l'algorithme A), et Delta = -(d_s + rho nu/s d_a) u.

    (C) étape de calibration, Delta gelé : la loi de S_T est exp(-f) nu_Delta / Z, où nu_Delta est la loi
        de S_T sous exp(-int Delta dS) P^0 ; f = ln(nu_Delta / mu) rend la marginale exactement égale à la
        cible. Comme loi_courante = exp(-f_old) nu_Delta / Z, cela s'écrit aussi
            f_new = f_old + ln(p_courante / mu)        (pas de Sinkhorn / montée duale de taille 1).

    Coordonnées x = ln S, y = ln a, et delta = s * Delta (couverture par unité de log-prix). En mode
    Picard, l'EDP linéaire de U est
        d_t U + L0 U - delta a^2 d_x U - rho nu delta a d_y U + 1/2 delta^2 a^2 U = 0,   U(T) = e^{-f},
    avec la mise à jour delta = (d_x + rho nu e^{-y} d_y) ln U.
    """

    def __init__(
        self,
        params: SABRParams,
        s_grid: np.ndarray,              # Grille 1D des prix (Ns,)
        a_grid: np.ndarray,              # Grille 1D des vols (Na,) — fixe le domaine EDP en y
        target_marginals: np.ndarray,    # Densité cible mu(s_grid), forme (1, Ns)
        nx: int = 161, ny: int = 48, nt: int = 100,
        m_step: str = "exact",           # "exact" (point fixe résolu par HJB) ou "picard" (tel qu'écrit)
        n_picard: int = 1,               # Passes de Picard par étape (M) en mode "picard"
        damping: float = 1.0,            # Amortissement de Picard sur delta
        max_potential: float = 1000.0,   # Garde-fou sur |f| (le f optimal peut valoir des centaines)
        delta_bound: float = 200.0,      # Garde-fou numérique sur |delta| = |s Delta| (mode picard)
        tail_tol: float = 1e-5,          # Masse relative (au pic) sous laquelle f est gelé (et Delta = 0)
    ):
        if target_marginals.shape[0] != 1:
            raise ValueError("L'algorithme B est formulé pour une seule maturité (N = 1).")
        if m_step not in ("exact", "picard"):
            raise ValueError("m_step doit valoir 'exact' ou 'picard'.")
        self.params = params
        self.N = 1
        self.s_grid = s_grid
        self.ds = float(s_grid[1] - s_grid[0])
        self.m_step = m_step
        self.n_picard = n_picard
        self.damping = damping
        self.max_potential = max_potential
        self.delta_bound = delta_bound
        self.tail_tol = tail_tol

        self.target_marginals = np.maximum(target_marginals.copy(), 1e-12)
        self.target_marginals[0] /= np.sum(self.target_marginals[0] * self.ds)

        self.grid = SABRGrid(params, s_grid[0], s_grid[-1], a_grid[0], a_grid[-1], nx, ny, nt)
        g = self.grid
        self.target_mass = g.mass_from_density(s_grid, self.target_marginals[0])

        # Opérateur delta = (d_x + rho nu e^{-y} d_y) ln U, et potentiels duaux
        self.K_hedge = (g.Dx + sparse.diags(params.rho * params.nu / g.a_flat) @ g.Dy).tocsr()
        self.f = np.zeros(g.nx)
        self.delta = np.zeros((g.nt, g.n_nodes)) if m_step == "picard" else None
        self.hedge_mask = np.ones(g.n_nodes)
        self.u0 = np.zeros(g.n_nodes)

        # État initial (f = 0, Delta = 0) : loi a priori
        self._levels = None
        self._nu = None
        self.mass_x = None
        self.martingale_residual = float("nan")
        if m_step == "exact":
            self._project()
        else:
            self._forward_sweep()
        self._prior_mass_x = self.mass_x.copy()
        self.maturities = [float(params.T)]
        self.n_iter = 0
        self.stalled = False
        self.last_step = 1.0

    @classmethod
    def from_dataset(cls, dataset, **kwargs) -> "PicardSinkhornPDE":
        """Instancie B sur la dernière maturité d'un ``marketdata.Dataset``."""
        from dataclasses import replace
        p = replace(dataset.prior, T=dataset.maturities[-1])
        return cls(p, dataset.s_grid, dataset.a_grid, dataset.densities[-1][None, :], **kwargs)

    # ===================================================== mode "exact" (défaut)
    def _project(self) -> bool:
        """(M) exact : mesure martingale associée au potentiel f (HJB + passe adjointe)."""
        g = self.grid
        proj = martingale_projection(g, np.repeat(self.f, g.ny))
        if proj is None:
            return False
        self.u0 = proj["u0"]
        self.mass_x = g.x_marginal(proj["q"])
        # La martingale est exacte par construction (seule la vol reçoit un drift) : on contrôle E[S_T].
        self.martingale_residual = float(abs(g.s_nodes @ self.mass_x - self.params.S0))
        return True

    # ============================================ mode "picard" (tel qu'écrit)
    def _implicit_op(self, n: int) -> Optional[sparse.spmatrix]:
        """Termes de couverture au pas n : -delta a^2 d_x - rho nu delta a d_y + 1/2 delta^2 a^2."""
        d = self.delta[n]
        if not np.any(d):
            return None
        g, p = self.grid, self.params
        a = g.a_flat
        return (
            sparse.diags(-d * a ** 2) @ g.Dx
            + sparse.diags(-p.rho * p.nu * d * a) @ g.Dy
            + sparse.diags(g.mask * 0.5 * d ** 2 * a ** 2)
        )

    def _forward_sweep(self):
        """Loi (non normalisée) de S_T sous exp(-int Delta dS) P^0, puis loi courante exp(-f) nu / Z."""
        g = self.grid
        q, levels = g.forward(implicit_op=self._implicit_op, store_levels=True, renormalize=True)
        self._levels = levels
        self._nu = g.x_marginal(q)
        w = np.exp(-self.f) * self._nu
        self.mass_x = w / np.sum(w)

    def _picard_sweep(self):
        """Une passe rétrograde linéaire pour U, puis delta <- (d_x + rho nu e^{-y} d_y) ln U."""
        g = self.grid
        new_delta = np.empty_like(self.delta)
        cond_err = np.zeros(g.nt)

        # Deux colonnes dans la même passe : U = E0[e^{-f - int Delta dS} | .] et V = E0[S_T e^{-f - ...} | .].
        # V / U = E_P[S_T | S_t, a_t] : test direct (invariant de jauge) de la propriété de martingale.
        def capture(n, V):
            U = np.maximum(V[:, 0], 1e-300)
            new_delta[n] = self.hedge_mask * np.clip(
                self.K_hedge @ np.log(U), -self.delta_bound, self.delta_bound
            )
            w = np.maximum(self._levels[n + 1], 0.0) * U * g.mask
            cond_err[n] = np.sum(w * np.abs(V[:, 1] / U - g.s_flat)) / np.sum(w)

        e_f = np.exp(-np.repeat(self.f, g.ny))
        terminal = np.column_stack([e_f, g.s_flat * e_f])
        g.backward(terminal, implicit_op=self._implicit_op, callback=capture, renormalize=True)

        # max_t E_P|E_P[S_T | F_t] - S_t| pour la mesure avant cette mise à jour (unités de prix)
        self.martingale_residual = float(np.max(cond_err))
        self.delta = self.delta + self.damping * (new_delta - self.delta)
        self._forward_sweep()

    # ================================================================ étapes
    def step_martingale(self):
        """(M) : rend S martingale à f fixé."""
        if self.m_step == "exact":
            if not self._project():
                raise FloatingPointError("Projection HJB instable (CFL) : augmenter nt ou borner f.")
        else:
            for _ in range(self.n_picard):
                self._picard_sweep()

    def step_calibration(self, step: float = 1.0):
        """
        (C) : f <- f + ln(p_courante / mu) = ln(nu_Delta / mu), marginale terminale exacte à Delta fixé.
        `step` < 1 n'est utilisé que comme garde-fou (pas réduit si la projection suivante est instable).
        """
        g = self.grid
        p, mu = self.mass_x, self.target_mass
        ok = (p > self.tail_tol * p.max()) & (mu > self.tail_tol * mu.max())
        idx = np.flatnonzero(ok)
        lo, hi = idx[0], idx[-1]

        f_old = self.f
        f = f_old.copy()
        f[lo:hi + 1] += step * (np.log(np.maximum(p[lo:hi + 1], 1e-300)) - np.log(np.maximum(mu[lo:hi + 1], 1e-300)))
        # Hors de la zone utile, ln(p/mu) n'est que du bruit : f est prolongé par une constante (pente nulle,
        # donc pas de couverture artificielle dans les queues).
        f[:lo] = f[lo]
        f[hi + 1:] = f[hi]
        self.f = np.clip(f - f[g.ix0], -self.max_potential, self.max_potential)

        hm = np.zeros(g.nx)
        hm[max(lo, 1):min(hi + 1, g.nx - 1)] = 1.0
        self.hedge_mask = np.repeat(hm, g.ny)

        # Loi de S_T juste après (C), à Delta fixé : exp(-(f_new - f_old)) * loi courante
        w = self.mass_x * np.exp(-(self.f - f_old))
        self.mass_x = w / np.sum(w)

    def iterate(self):
        """
        Une itération externe. Ordre de l'algorithme B : (M) puis (C) avec f^(0) = 0, Delta^(0) = 0.
        En mode "exact", le premier (M) est trivial (prior) : on exécute donc (C) puis (M), ce qui donne la
        même suite et laisse l'état sur une mesure martingale (diagnostics comparables à A).
        """
        if self.m_step == "exact":
            f_old, mass_old = self.f.copy(), self.mass_x.copy()
            step = 1.0
            for _ in range(8):
                self.step_calibration(step)
                if self._project():
                    break
                # Projection instable (CFL du terme HJB explicite) : on réduit le pas de (C)
                self.f, self.mass_x = f_old.copy(), mass_old.copy()
                step *= 0.5
            else:
                self.stalled = True
            self.last_step = step
        else:
            self.step_martingale()
            self.step_calibration()
        self.n_iter += 1

    def finalize(self):
        pass

    def is_converged(self) -> bool:
        return self.stalled

    # ============================================================ diagnostics
    def get_induced_density(self, maturity_idx: int = 0, prior: bool = False) -> np.ndarray:
        mass = self._prior_mass_x if prior else self.mass_x
        return self.grid.density_on(mass, self.s_grid)

    def call_prices(self, T: float, strikes, prior: bool = False) -> np.ndarray:
        """Prix de calls E[(S_T - K)^+] (interface commune avec MSBModel et BENCHMARKS)."""
        mass = self._prior_mass_x if prior else self.mass_x
        k = np.asarray(strikes, dtype=float)
        return np.maximum(self.grid.s_nodes[:, None] - k[None, :], 0.0).T @ mass

    def compute_diagnostics(self) -> Dict[str, float]:
        p = self.get_induced_density(0)
        return {
            # mode exact : |E[S_T] - S0| (martingale exacte par construction) ;
            # mode picard : max_t E_P|E_P[S_T | F_t] - S_t| (erreur conditionnelle, en unités de prix).
            "max_martingale_err": self.martingale_residual,
            "max_marginal_l1_err": float(np.sum(np.abs(p - self.target_marginals[0])) * self.ds),
            "ess_ratio": float("nan"),
        }

    def price_payoff(self, payoff_fn: Callable[[np.ndarray], np.ndarray], prior: bool = False) -> float:
        """Prix d'un payoff européen écrit comme pour S_paths (utiliser S[-1] ou S[1] pour S_T)."""
        mass = self._prior_mass_x if prior else self.mass_x
        return float(np.sum(mass * payoff_fn(self.grid.pseudo_paths())))

    def hedge_ratio(self, n: int = 0) -> np.ndarray:
        """Delta à t = 0 (mode exact : -(d_s + rho nu/s d_a) u ; mode picard : delta[n] / s), forme (nx, ny)."""
        g, p = self.grid, self.params
        if self.m_step == "exact":
            u = self.u0
            d = -(g.Dx @ u + p.rho * p.nu / g.a_flat * (g.Dy @ u)) / g.s_flat
        else:
            d = self.delta[n] / g.s_flat
        return d.reshape(g.nx, g.ny)
