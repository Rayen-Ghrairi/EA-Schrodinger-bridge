import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import norm
from scipy.interpolate import RegularGridInterpolator
from dataclasses import dataclass, field
from typing import List, Dict, Callable


class MartingaleSinkhorn:
    """
    Encapsule l'état, les noyaux gaussiens creux (1D et 2D) et les pas de mise à jour
    élémentaires (f_i et h_i) pour le Pont de Schrödinger Martingale.
    """

    def __init__(
        self,
        S_paths: np.ndarray,          # Forme (N + 1, M) : prix aux dates t_0, ..., t_N
        a_paths: np.ndarray,          # Forme (N + 1, M) : volatilités aux dates t_0, ..., t_N
        s_grid: np.ndarray,           # Grille 1D des prix (Ns,)
        a_grid: np.ndarray,           # Grille 1D des volatilités (Na,)
        target_marginals: np.ndarray, # Densités cibles mu_i(s_grid) de forme (N, Ns)
        eps_s: float = None,          # Bandwidth gaussienne en spot
        eps_a: float = None           # Bandwidth gaussienne en vol
    ):
        self.S_paths = S_paths
        self.a_paths = a_paths
        self.N = S_paths.shape[0] - 1  # Nombre de maturités de calibration
        self.M = S_paths.shape[1]      # Nombre de trajectoires Monte-Carlo

        self.s_grid = s_grid
        self.a_grid = a_grid
        self.Ns = len(s_grid)
        self.Na = len(a_grid)
        self.ds = s_grid[1] - s_grid[0]
        self.da = a_grid[1] - a_grid[0]

        # Normalisation des densités cibles sur la grille
        self.target_marginals = target_marginals.copy()
        for i in range(self.N):
            self.target_marginals[i] /= np.sum(self.target_marginals[i] * self.ds)

        # Largeurs de bande par défaut (1.5x le pas de grille)
        self.eps_s = eps_s if eps_s is not None else 1.5 * self.ds
        self.eps_a = eps_a if eps_a is not None else 1.5 * self.da

        # Incréments de spot dS_i = S_{t_{i+1}} - S_{t_i} de forme (N, M)
        self.dS = np.diff(self.S_paths, axis=0)

        # Initialisation des potentiels duaux
        self.f = np.zeros((self.N, self.Ns))             # f_1, ..., f_N
        self.h = np.zeros((self.N, self.Ns, self.Na))    # h_0, ..., h_{N-1}

        # Poids initiaux uniformes sous P^0
        self.weights = np.full(self.M, 1.0 / self.M)

        # Pré-calcul des matrices creuses de noyaux gaussiens (Phase 0 : une seule fois)
        self.K_1d_list: List[csr_matrix] = []
        self.K_2d_list: List[csr_matrix] = []
        self._precompute_kernels()

    def _precompute_kernels(self):
        """Pré-calcule les noyaux gaussiens 1D (pour f_i) et 2D séparables (pour h_i)."""
        # 1. Noyaux 1D aux dates t_1, ..., t_N pour estimer la densité marginale
        for i in range(1, self.N + 1):
            dist_s = np.abs(self.s_grid[:, None] - self.S_paths[i][None, :])
            K1 = np.where(
                dist_s <= 3.5 * self.eps_s,
                np.exp(-0.5 * (dist_s / self.eps_s) ** 2) / (np.sqrt(2.0 * np.pi) * self.eps_s),
                0.0
            )
            self.K_1d_list.append(csr_matrix(K1))

        # 2. Noyaux 2D séparables aux dates t_0, ..., t_{N-1} pour la régression conditionnelle
        for i in range(self.N):
            if i == 0:
                # À t_0, toutes les trajectoires partent de (S_0, a_0) : pas besoin de grille 2D
                self.K_2d_list.append(None)
                continue

            dist_s = np.abs(self.s_grid[:, None] - self.S_paths[i][None, :])
            Ks = np.where(dist_s <= 3.0 * self.eps_s, np.exp(-0.5 * (dist_s / self.eps_s) ** 2), 0.0)

            dist_a = np.abs(self.a_grid[:, None] - self.a_paths[i][None, :])
            Ka = np.where(dist_a <= 3.0 * self.eps_a, np.exp(-0.5 * (dist_a / self.eps_a) ** 2), 0.0)

            # Produit tensoriel aplati en (Ns * Na, M)
            K2 = (Ks[:, None, :] * Ka[None, :, :]).reshape(self.Ns * self.Na, self.M)
            self.K_2d_list.append(csr_matrix(K2))

    def recompute_global_weights(self):
        """Recalcule l'intégralité du vecteur des poids normalisés depuis f et h."""
        log_w = np.zeros(self.M)

        for i in range(self.N):
            # Contribution de -f_{i+1}(S_{t_{i+1}})
            f_vals = np.interp(self.S_paths[i + 1], self.s_grid, self.f[i])
            log_w -= f_vals

            # Contribution de -h_i(S_{t_i}, a_{t_i}) * dS_i
            if i == 0:
                # À t_0, h_0 est constant égal à la valeur au point (S_0, a_0)
                interp_h0 = RegularGridInterpolator(
                    (self.s_grid, self.a_grid), self.h[0], bounds_error=False, fill_value=None
                )
                h0_val = float(interp_h0([[self.S_paths[0, 0], self.a_paths[0, 0]]])[0])
                log_w -= h0_val * self.dS[0]
            else:
                interp_hi = RegularGridInterpolator(
                    (self.s_grid, self.a_grid), self.h[i], bounds_error=False, fill_value=None
                )
                pts = np.column_stack((self.S_paths[i], self.a_paths[i]))
                hi_vals = interp_hi(pts)
                log_w -= hi_vals * self.dS[i]

        # Stabilisation numérique Log-Sum-Exp
        log_w -= np.max(log_w)
        w = np.exp(log_w)
        self.weights = w / np.sum(w)

    def step_martingale_h(self, n_newton: int = 4, damping: float = 1.0):
        """
        Balayage rétrograde i = N-1 -> 0 pour annuler le drift conditionnel E^*[dS_i | S_i, a_i] = 0
        via Newton-Raphson vectorisé sur matrice creuse.
        """
        for i in range(self.N - 1, -1, -1):
            dS_i = self.dS[i]

            if i == 0:
                # Cas t_0 : h_0 est un simple scalaire (tous les chemins partent de S_0, a_0)
                dh = 0.0
                for _ in range(n_newton):
                    w_loc = self.weights * np.exp(-dh * dS_i)
                    w_loc /= np.sum(w_loc)
                    mu = np.sum(w_loc * dS_i)
                    var = np.sum(w_loc * (dS_i - mu) ** 2)
                    dh += mu / (var + 1e-12)

                dh *= damping
                self.h[0] += dh
                # Mise à jour immédiate des poids globaux
                self.weights *= np.exp(-dh * dS_i)
                self.weights /= np.sum(self.weights)

            else:
                # Cas t_i (i >= 1) : résolution parallèle sur toute la grille 2D (Ns * Na)
                K_csr = self.K_2d_list[i]
                W = K_csr.multiply(self.weights[None, :])
                dh_flat = np.zeros(self.Ns * self.Na)

                # Première itération de Newton (dh = 0)
                denom = np.asarray(W.sum(axis=1)).ravel() + 1e-15
                mu = (W @ dS_i) / denom
                var = (W @ (dS_i ** 2)) / denom - mu ** 2
                # On ne met à jour que les nœuds suffisamment peuplés par des trajectoires
                active = denom > 1e-10
                dh_flat[active] += mu[active] / (var[active] + 1e-12)

                # Itérations suivantes sur les entrées non nulles uniquement (format COO)
                W_coo = W.tocoo()
                for _ in range(n_newton - 1):
                    mod_data = W_coo.data * np.exp(-dh_flat[W_coo.row] * dS_i[W_coo.col])
                    W_mod = csr_matrix((mod_data, (W_coo.row, W_coo.col)), shape=W.shape)
                    denom = np.asarray(W_mod.sum(axis=1)).ravel() + 1e-15
                    mu = (W_mod @ dS_i) / denom
                    var = (W_mod @ (dS_i ** 2)) / denom - mu ** 2
                    dh_flat[active] += mu[active] / (var[active] + 1e-12)

                dh_grid = (damping * dh_flat).reshape(self.Ns, self.Na)
                self.h[i] += dh_grid

                # Interpolation de dh sur les trajectoires et mise à jour des poids globaux
                interp_dh = RegularGridInterpolator(
                    (self.s_grid, self.a_grid), dh_grid, bounds_error=False, fill_value=0.0
                )
                dh_paths = interp_dh(np.column_stack((self.S_paths[i], self.a_paths[i])))
                self.weights *= np.exp(-dh_paths * dS_i)
                self.weights /= np.sum(self.weights)

    def step_marginal_f(self, damping: float = 1.0):
        """
        Balayage i = 1 -> N pour calibrer chaque marginale S_{t_i} sur la densité cible mu_i.
        """
        for i in range(self.N):
            K1_csr = self.K_1d_list[i]
            # Estimation par noyau gaussien de la densité courante p_i(s_grid)
            p_induced = K1_csr @ self.weights
            p_induced = np.maximum(p_induced, 1e-14)
            p_induced /= np.sum(p_induced * self.ds)

            # Correction de Sinkhorn dans le domaine log
            df = damping * np.log(p_induced / self.target_marginals[i])
            # Centrage pour éviter la dérive additive globale des potentiels
            df -= np.mean(df)
            self.f[i] += df

            # Mise à jour immédiate des poids globaux
            df_paths = np.interp(self.S_paths[i + 1], self.s_grid, df)
            self.weights *= np.exp(-df_paths)
            self.weights /= np.sum(self.weights)

    def compute_diagnostics(self) -> Dict[str, float]:
        """Mesure les erreurs résiduelles sur les contraintes de martingale et de marginales."""
        # 1. Erreur martingale globale E^*[S_{t_{i+1}} - S_{t_i}]
        martingale_errors = [np.abs(np.sum(self.weights * self.dS[i])) for i in range(self.N)]

        # 2. Distance L1 entre densités induites et densités cibles
        marginal_l1_errors = []
        for i in range(self.N):
            p_induced = self.K_1d_list[i] @ self.weights
            p_induced /= np.sum(p_induced * self.ds)
            l1_err = np.sum(np.abs(p_induced - self.target_marginals[i])) * self.ds
            marginal_l1_errors.append(l1_err)

        # 3. Taille d'échantillon effective (ESS) pour surveiller la dégénérescence des poids
        ess = 1.0 / np.sum(self.weights ** 2)

        return {
            "max_martingale_err": float(np.max(martingale_errors)),
            "max_marginal_l1_err": float(np.max(marginal_l1_errors)),
            "ess_ratio": float(ess / self.M)
        }

    def price_payoff(self, payoff_fn: Callable[[np.ndarray], np.ndarray]) -> float:
        """Évalue le prix calibré d'un produit dérivé quelconque Phi(S)."""
        payoffs = payoff_fn(self.S_paths)
        return float(np.sum(self.weights * payoffs))


@dataclass
class SinkhornOptimizer:
    """
    Orchestre les itérations alternées de Sinkhorn Martingale, gère la convergence,
    le damping adaptatif et l'historique des métriques.
    """
    solver: MartingaleSinkhorn
    max_iter: int = 25
    tol_martingale: float = 1e-4
    tol_marginal: float = 1e-3
    damping: float = 0.8
    verbose: bool = True
    history: List[Dict[str, float]] = field(default_factory=list)

    def optimize(self) -> MartingaleSinkhorn:
        self.history.clear()

        for it in range(1, self.max_iter + 1):
            # 1. Projection sur la contrainte de martingale (h_i)
            self.solver.step_martingale_h(n_newton=4, damping=self.damping)

            # 2. Projection sur les contraintes marginales (f_i)
            self.solver.step_marginal_f(damping=self.damping)

            # 3. Recalcul propre des poids tous les 5 pas pour éviter toute dérive d'arrondi
            if it % 5 == 0:
                self.solver.recompute_global_weights()

            # 4. Diagnostics et critère d'arrêt
            diag = self.solver.compute_diagnostics()
            diag["iteration"] = it
            self.history.append(diag)

            if self.verbose:
                print(
                    f"Iter {it:02d} | Err Martingale: {diag['max_martingale_err']:.2e} | "
                    f"Err Marginale L1: {diag['max_marginal_l1_err']:.4f} | "
                    f"ESS: {diag['ess_ratio']:.1%}"
                )

            if (
                diag["max_martingale_err"] < self.tol_martingale
                and diag["max_marginal_l1_err"] < self.tol_marginal
            ):
                if self.verbose:
                    print(f"Convergence atteinte à l'itération {it}.")
                break

        self.solver.recompute_global_weights()
        return self.solver


# ==============================================================================
# Exemple complet : Calibration d'un modèle SABR a priori sur 2 maturités
# ==============================================================================
if __name__ == "__main__":
    rng = np.random.default_rng(42)

    # Paramètres du modèle a priori P^0 (SABR avec vol initiale 18%)
    S0, a0 = 100.0, 0.18
    nu, rho = 0.35, -0.5
    maturities = [0.25, 0.50]  # t_1 = 3 mois, t_2 = 6 mois
    N = len(maturities)
    M = 40_000
    steps_per_period = 40

    # Simulation des trajectoires du prior P^0
    S_paths = np.zeros((N + 1, M))
    a_paths = np.zeros((N + 1, M))
    S_paths[0] = S0
    a_paths[0] = a0

    one_m_rho2 = np.sqrt(1.0 - rho ** 2)
    t_prev = 0.0
    for i, t_curr in enumerate(maturities):
        dt = (t_curr - t_prev) / steps_per_period
        S_curr = S_paths[i].copy()
        a_curr = a_paths[i].copy()

        for _ in range(steps_per_period):
            z1 = rng.standard_normal(M)
            z2 = rng.standard_normal(M)
            dw_s = np.sqrt(dt) * z1
            dw_a = np.sqrt(dt) * (rho * z1 + one_m_rho2 * z2)

            S_curr *= np.exp(-0.5 * a_curr ** 2 * dt + a_curr * dw_s)
            a_curr *= np.exp(-0.5 * nu ** 2 * dt + nu * dw_a)

        S_paths[i + 1] = S_curr
        a_paths[i + 1] = a_curr
        t_prev = t_curr

    # Grilles d'état et marginales cibles de marché (ex. volatilités implicites 22% et 25%)
    s_grid = np.linspace(55.0, 155.0, 80)
    a_grid = np.linspace(0.05, 0.55, 40)

    target_vols = [0.22, 0.25]
    target_marginals = np.zeros((N, len(s_grid)))
    for i, (T_i, sig_i) in enumerate(zip(maturities, target_vols)):
        # Densité log-normale risque-neutre cible
        target_marginals[i] = (
            norm.pdf(np.log(s_grid / S0), loc=-0.5 * sig_i ** 2 * T_i, scale=sig_i * np.sqrt(T_i))
            / s_grid
        )

    # Instanciation et exécution
    sinkhorn_model = MartingaleSinkhorn(S_paths, a_paths, s_grid, a_grid, target_marginals)
    optimizer = SinkhornOptimizer(sinkhorn_model, max_iter=20, damping=0.85, verbose=True)
    calibrated_model = optimizer.optimize()

    # Vérification finale : pricing d'un Call ATM à t_2 = 0.50
    K = 100.0
    call_price_msb = calibrated_model.price_payoff(lambda S: np.maximum(S[2] - K, 0.0))
    d1 = (np.log(S0 / K) + 0.5 * target_vols[1] ** 2 * maturities[1]) / (target_vols[1] * np.sqrt(maturities[1]))
    d2 = d1 - target_vols[1] * np.sqrt(maturities[1])
    call_price_mkt = S0 * norm.cdf(d1) - K * norm.cdf(d2)

    print(f"\nPrix Call ATM t_2 (Modèle calibré MSB) : {call_price_msb:.4f}")
    print(f"Prix Call ATM t_2 (Cible Marché)       : {call_price_mkt:.4f}")
