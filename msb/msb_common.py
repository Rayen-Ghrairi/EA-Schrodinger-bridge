import numpy as np
from dataclasses import dataclass
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.stats import norm
from scipy.optimize import brentq
from typing import Callable, Dict, Optional, Sequence


# ==============================================================================
# Paramètres du modèle a priori P^0 (SABR lognormal, beta = 1)
# ==============================================================================
@dataclass(frozen=True)
class SABRParams:
    S0: float = 100.0   # Spot initial
    a0: float = 0.18    # Volatilité initiale
    nu: float = 0.35    # Vol-of-vol
    rho: float = -0.30  # Corrélation spot / vol
    T: float = 0.50     # Maturité (années)


# ==============================================================================
# Moteur EDP partagé par les algorithmes A et B
# ==============================================================================
class SABRGrid:
    """
    Grille EDP 2D en coordonnées logarithmiques x = ln S, y = ln a.

    Dynamique a priori P^0 :
        dx = -1/2 e^{2y} dt + e^y dW,      dy = -1/2 nu^2 dt + nu dB,      d<W, B> = rho dt
    Générateur :
        L0 = 1/2 e^{2y} (d_xx - d_x) + rho nu e^y d_xy + 1/2 nu^2 (d_yy - d_y)

    Grille en temps : uniforme sur [0, T] par défaut. Avec `maturities = [T_1, ..., T_N]`, chaque
    segment [T_{i-1}, T_i] reçoit un nombre entier de pas (proportionnel à sa longueur), de sorte que
    chaque maturité tombe exactement sur un noeud : maturity_nodes[i] est l'indice de T_i.

    Schéma en temps : theta-schéma (Crank-Nicolson + démarrage de Rannacher en Euler implicite,
    relancé juste avant chaque maturité, là où un payoff anguleux est ajouté).
      - L0 (et un opérateur linéaire optionnel E_n) est traité implicitement,
      - un terme supplémentaire optionnel est traité explicitement.
    Pas rétrograde n : V^{n+1} -> V^n,
        (I - th dt (L0 + E_n)) V^n = (I + (1 - th) dt (L0 + E_n)) V^{n+1} + dt * explicite(n, V^{n+1})

    La passe "forward" est l'ADJOINT DISCRET EXACT de la passe rétrograde : pour tout payoff g,
        sum(q_T * g) == valeur rétrograde de g au point (x0, y0), à la précision machine.
    Les densités et les prix sont donc toujours cohérents entre eux.

    Bords : en y, l'EDP est résolue sans diffusion en y avec une dérivée décentrée (condition
    "dégénérée" classique en vol stochastique). En x : Dirichlet par défaut (les noeuds du bord gardent
    leur valeur terminale, exact pour des calls), ou "degenerate" comme en y (pour des fonctions comme
    U = E[e^{-f - int Delta dS}] dont la valeur au bord n'est pas connue).
    """

    def __init__(
        self,
        params: SABRParams,
        s_min: float, s_max: float,
        a_min: float, a_max: float,
        nx: int = 161, ny: int = 48, nt: int = 100,
        rannacher_steps: int = 4,
        x_boundary: str = "dirichlet",   # "dirichlet" (prix de calls) ou "degenerate" (potentiels de B)
        maturities: Optional[Sequence[float]] = None,  # [T_1, ..., T_N] ; par défaut [params.T]
    ):
        self.params = params
        self.rannacher_steps = rannacher_steps

        # Grille en temps : nt pas au total, répartis entre les segments [T_{i-1}, T_i]
        self.maturities = np.asarray(maturities if maturities is not None else [params.T], dtype=float)
        if np.any(np.diff(np.concatenate([[0.0], self.maturities])) <= 0.0):
            raise ValueError("Les maturités doivent être strictement croissantes et positives.")
        T_end = self.maturities[-1]
        dts, nodes, t_prev = [], [], 0.0
        for T_i in self.maturities:
            n_seg = max(2, int(round(nt * (T_i - t_prev) / T_end)))
            dts += [(T_i - t_prev) / n_seg] * n_seg
            nodes.append(len(dts))
            t_prev = T_i
        self.dts = np.array(dts)
        self.nt = len(dts)
        self.times = np.concatenate([[0.0], np.cumsum(self.dts)])
        self.maturity_nodes = nodes             # indice du noeud de temps de chaque maturité
        self.dt = float(np.max(self.dts))       # pas le plus grand (pour les bornes de stabilité)

        # Grilles uniformes en (x, y), décalées pour que (x0, y0) soit exactement un noeud
        x0, y0 = np.log(params.S0), np.log(params.a0)
        self.dx = (np.log(s_max) - np.log(s_min)) / (nx - 1)
        self.dy = (np.log(a_max) - np.log(a_min)) / (ny - 1)
        self.ix0 = int(round((x0 - np.log(s_min)) / self.dx))
        self.iy0 = int(round((y0 - np.log(a_min)) / self.dy))
        self.x = x0 + self.dx * (np.arange(nx) - self.ix0)
        self.y = y0 + self.dy * (np.arange(ny) - self.iy0)
        self.nx, self.ny = nx, ny
        self.n_nodes = nx * ny
        self.s_nodes = np.exp(self.x)
        self.a_nodes = np.exp(self.y)

        # Indexation aplatie C-order : idx = i * ny + j
        self.a_flat = np.tile(self.a_nodes, nx)
        self.s_flat = np.repeat(self.s_nodes, ny)
        self.idx0 = self.ix0 * ny + self.iy0

        # Bords en y : EDP dégénérée (pas de diffusion en y, dérivée première décentrée), ce qui évite une
        # couche limite artificielle sur la vol. Bords en x : Dirichlet (lignes nulles) ou dégénérés.
        if x_boundary not in ("dirichlet", "degenerate"):
            raise ValueError("x_boundary doit valoir 'dirichlet' ou 'degenerate'.")
        x_deg = x_boundary == "degenerate"
        interior = np.zeros((nx, ny), dtype=bool)
        interior[(0 if x_deg else 1):(nx if x_deg else -1), :] = True
        self.mask = interior.ravel().astype(float)
        Mk = sparse.diags(self.mask)

        def d1(n, h, one_sided_ends=False):
            D = sparse.diags([-np.ones(n - 1), np.ones(n - 1)], [-1, 1]).tolil() / (2.0 * h)
            if one_sided_ends:
                D[0, 0], D[0, 1] = -1.0 / h, 1.0 / h
                D[n - 1, n - 2], D[n - 1, n - 1] = -1.0 / h, 1.0 / h
            return D.tocsr()

        def d2(n, h, zero_ends=False):
            D = sparse.diags([np.ones(n - 1), -2.0 * np.ones(n), np.ones(n - 1)], [-1, 0, 1]).tolil() / h ** 2
            if zero_ends:
                D[0, :] = 0.0
                D[n - 1, :] = 0.0
            return D.tocsr()

        Ix, Iy = sparse.identity(nx), sparse.identity(ny)
        D1y = d1(ny, self.dy, one_sided_ends=True)
        D1x = d1(nx, self.dx, one_sided_ends=x_deg)
        Dx = sparse.kron(D1x, Iy)
        Dy = sparse.kron(Ix, D1y)
        Dxx = sparse.kron(d2(nx, self.dx, zero_ends=x_deg), Iy)
        Dyy = sparse.kron(Ix, d2(ny, self.dy, zero_ends=True))
        Dxy = sparse.kron(D1x, D1y)

        # Dérivées masquées (nulles sur les bords) au format CSR
        self.Dx = (Mk @ Dx).tocsr()
        self.Dy = (Mk @ Dy).tocsr()

        nu, rho = params.nu, params.rho
        a2 = self.a_flat ** 2
        # Correction martingale discrète exacte : (0.5 * Dxx - alpha_mart * Dx)(e^x) == 0
        # à la précision machine en tout nœud intérieur (élimine le biais O(dx^2) sur E[S_T]).
        alpha_mart = (np.cosh(self.dx) - 1.0) / (self.dx * np.sinh(self.dx))
        L0 = (
            sparse.diags(a2) @ (0.5 * Dxx - alpha_mart * Dx)
            + sparse.diags(rho * nu * self.a_flat) @ Dxy
            + 0.5 * nu ** 2 * (Dyy - Dy)
        )
        self.L0 = (Mk @ L0).tocsr()
        self.I = sparse.identity(self.n_nodes, format="csr")

        # Factorisations LU de L0 seul, mises en cache par (theta, dt) (peu de valeurs distinctes)
        self._cache = {}

    # ------------------------------------------------------------------ schéma
    def theta(self, n: int) -> float:
        """Rannacher : Euler implicite sur les premiers pas rétrogrades après chaque maturité, puis CN."""
        for k in self.maturity_nodes:
            if k - self.rannacher_steps <= n < k:
                return 1.0
        return 0.5

    def _operators(self, n: int, E: Optional[sparse.spmatrix]):
        th, dt = self.theta(n), float(self.dts[n])
        if E is None:
            key = (th, round(dt, 14))
            if key not in self._cache:
                self._cache[key] = (
                    splu((self.I - th * dt * self.L0).tocsc()),
                    (self.I + (1.0 - th) * dt * self.L0).tocsr(),
                )
            return self._cache[key]
        L = self.L0 + E
        lu = splu((self.I - th * dt * L).tocsc())
        R = (self.I + (1.0 - th) * dt * L).tocsr()
        return lu, R

    def backward(
        self,
        terminal: np.ndarray,
        implicit_op: Optional[Callable[[int], sparse.spmatrix]] = None,
        explicit: Optional[Callable[[int, np.ndarray], np.ndarray]] = None,
        callback: Optional[Callable[[int, np.ndarray], None]] = None,
        renormalize: bool = False,
        jumps: Optional[Dict[int, np.ndarray]] = None,
        stop_at: int = 0,
    ) -> np.ndarray:
        """
        Résout rétrogradement de T à 0 (ou jusqu'au noeud `stop_at`, dont la valeur est alors retournée). `terminal` de forme (n_nodes,) ou (n_nodes, k).
        jumps = {noeud k: phi_k} ajoute phi_k à V en arrivant au niveau k (payoff d'une maturité
        intermédiaire : V(T_k-) = V(T_k+) + phi_k).
        callback(n, V) est appelé avec V au niveau n+1 (après un éventuel saut), avant le pas n.
        renormalize=True divise V par son max à chaque pas (utile quand seul ln V importe).
        """
        jumps = jumps or {}
        V = np.array(terminal, dtype=float, copy=True)
        for n in range(self.nt - 1, stop_at - 1, -1):
            if (n + 1) in jumps and (n + 1) != self.nt:
                V = V + jumps[n + 1]
            if callback is not None:
                callback(n, V)
            E = implicit_op(n) if implicit_op is not None else None
            lu, R = self._operators(n, E)
            rhs = R @ V
            if explicit is not None:
                rhs = rhs + self.dts[n] * explicit(n, V)
            V = lu.solve(rhs)
            if renormalize:
                V /= np.max(np.abs(V))
        return V

    def forward(
        self,
        implicit_op: Optional[Callable[[int], sparse.spmatrix]] = None,
        explicit_lin: Optional[Callable[[int], sparse.spmatrix]] = None,
        store_levels: bool = False,
        renormalize: bool = False,
    ):
        """
        Adjoint discret de `backward` (pour la partie linéaire) en partant de la masse de Dirac
        en (x0, y0). Retourne q_T (masses aux noeuds) et, optionnellement, tous les niveaux
        (levels[k] = loi au noeud de temps k ; levels[maturity_nodes[i]] = loi à la maturité T_i).
        """
        q = np.zeros(self.n_nodes)
        q[self.idx0] = 1.0
        levels = [q.copy()] if store_levels else None
        for n in range(self.nt):
            E = implicit_op(n) if implicit_op is not None else None
            lu, R = self._operators(n, E)
            z = lu.solve(q, trans="T")
            q_new = R.T @ z
            if explicit_lin is not None:
                q_new = q_new + self.dts[n] * (explicit_lin(n).T @ z)
            q = q_new
            if renormalize:
                q /= np.sum(q)
            if store_levels:
                levels.append(q.copy())
        return q, levels

    # --------------------------------------------------------------- marginales
    def x_marginal(self, q: np.ndarray) -> np.ndarray:
        """Masses par noeud en x (somme sur la vol)."""
        return q.reshape(self.nx, self.ny).sum(axis=1)

    def density_on(self, mass_x: np.ndarray, s_grid: np.ndarray) -> np.ndarray:
        """Convertit des masses nodales en x en densité en s sur la grille utilisateur (normalisée)."""
        dens = mass_x / (self.s_nodes * self.dx)
        p = np.interp(s_grid, self.s_nodes, dens, left=0.0, right=0.0)
        p = np.maximum(p, 1e-12)
        return p / np.sum(p * (s_grid[1] - s_grid[0]))

    def mass_from_density(self, s_grid: np.ndarray, mu: np.ndarray) -> np.ndarray:
        """Convertit une densité en s (grille utilisateur) en masses nodales en x (normalisées)."""
        mu_nodes = np.interp(self.s_nodes, s_grid, mu, left=0.0, right=0.0)
        m = np.maximum(mu_nodes * self.s_nodes * self.dx, 0.0)
        return m / np.sum(m)

    def pseudo_paths(self) -> np.ndarray:
        """Tableau (2, nx) [S0, S_T] permettant d'appeler les payoffs écrits pour S_paths (S[1] ou S[-1])."""
        return np.vstack([np.full(self.nx, self.params.S0), self.s_nodes])


# ==============================================================================
# Projection martingale exacte (niveau interne commun à A et B)
# ==============================================================================
def martingale_projection(
    grid: SABRGrid,
    terminal: np.ndarray,
    store_levels: bool = False,
    cfl: float = 0.9,
    jumps: Optional[Dict[int, np.ndarray]] = None,
) -> Optional[dict]:
    """
    Pour un potentiel terminal phi (= sum omega_a g_a dans A, = f dans B), calcule la mesure martingale
    la plus proche de P^0 parmi celles de densité ∝ exp(-phi(S_T) - int Delta dS) :
        d_t u + L0 u + H(d_y u) = 0,   u(T) = phi,
        H(p) = inf_{|b| <= b_max} [ b p + b^2 / (2c) ],   c = (1 - rho^2) nu^2,
    puis la loi de (S, a) sous cette mesure (drift additionnel du log-vol : b* = clip(-c d_y u, ±b_max))
    par la passe adjointe. Avec plusieurs maturités, `jumps` = {noeud de T_i : phi_i} ajoute le potentiel
    de chaque maturité intermédiaire (u(T_i-) = u(T_i+) + phi_i).

    Sans borne, H(p) = -1/2 c p^2 (EDP de l'algorithme A). La borne b_max = cfl * dy / dt sur le drift de
    la vol (contrôle borné) donne un hamiltonien de Huber, lipschitzien : le schéma explicite est alors
    stable par construction. Elle n'est active que là où |c d_y u| > b_max (~10 / an en log-vol), c.-à-d.
    dans des zones de masse négligeable. La mesure reste exactement martingale (seule la vol dérive).
    """
    p = grid.params
    c = (1.0 - p.rho ** 2) * p.nu ** 2
    b_max = cfl * grid.dy / grid.dt
    drift = [None] * grid.nt

    def explicit(n, V):
        grad_y = grid.Dy @ V
        b = np.clip(-c * grad_y, -b_max, b_max)
        drift[n] = b
        return b * grad_y + b ** 2 / (2.0 * c)   # = -1/2 c (d_y u)^2 là où la borne est inactive

    with np.errstate(over="ignore", invalid="ignore"):
        u0 = grid.backward(terminal, explicit=explicit, jumps=jumps)
    if not np.all(np.isfinite(u0)):
        return None

    def lin(n):  # linéarisation exacte de H : H'(p) = b*(p)
        return sparse.diags(drift[n]) @ grid.Dy

    q, levels = grid.forward(explicit_lin=lin, store_levels=store_levels)
    return {"u0": u0, "drift": drift, "q": q, "levels": levels, "c": c, "b_max": b_max}


# ==============================================================================
# Outils financiers (Black-Scholes, taux nuls)
# ==============================================================================
def bs_call_price(S: float, K: float, T: float, sigma: float) -> float:
    d1 = (np.log(S / K) + 0.5 * sigma ** 2 * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return float(S * norm.cdf(d1) - K * norm.cdf(d2))


def implied_vol_call(price: float, S: float, K: float, T: float) -> float:
    intrinsic = max(S - K, 0.0)
    if price <= intrinsic + 1e-7:
        return np.nan
    try:
        return brentq(lambda sig: bs_call_price(S, K, T, sig) - price, 1e-4, 3.0)
    except ValueError:
        return np.nan
