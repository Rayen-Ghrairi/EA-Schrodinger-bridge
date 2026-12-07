import numpy as np
from scipy.sparse import csr_matrix
from scipy.interpolate import RegularGridInterpolator
from typing import List, Dict, Callable, Optional, Sequence

from .base import BaseMSBCalibrator, simulate_sabr_paths


class MartingaleSinkhorn(BaseMSBCalibrator):
    """
    Moteur de calibration du Pont de Schrödinger Martingale (MSB) sur Monte-Carlo
    via noyaux gaussiens creux séparables et descente de coordonnées alternée.
    """

    code = "C"
    name = "MSB (C — Sinkhorn MC)"
    default_iters = 25

    def __init__(
        self,
        S_paths: np.ndarray,          # Forme (N + 1, M) : prix aux dates t_0, ..., t_N
        a_paths: np.ndarray,          # Forme (N + 1, M) : volatilités aux dates t_0, ..., t_N
        s_grid: np.ndarray,           # Grille 1D des prix (Ns,)
        a_grid: np.ndarray,           # Grille 1D des volatilités (Na,)
        target_marginals: np.ndarray, # Densités cibles mu_i(s_grid) de forme (N, Ns)
        eps_s: float = None,          # Bandwidth gaussienne en spot
        eps_a: float = None,          # Bandwidth gaussienne en vol
        max_potential: float = 15.0,  # Borne de sécurité sur |f_i| et |h_i * dS|
        maturities: Optional[Sequence[float]] = None,
        params=None,
    ):
        self.S_paths = S_paths
        self.a_paths = a_paths
        self.N = S_paths.shape[0] - 1
        self.M = S_paths.shape[1]

        self.s_grid = s_grid
        self.a_grid = a_grid
        self.Ns = len(s_grid)
        self.Na = len(a_grid)
        self.ds = float(s_grid[1] - s_grid[0])
        self.da = float(a_grid[1] - a_grid[0])
        self.max_potential = max_potential

        # Normalisation stricte des densités cibles sur la grille
        self.target_marginals = np.maximum(target_marginals.copy(), 1e-12)
        for i in range(self.N):
            self.target_marginals[i] /= np.sum(self.target_marginals[i] * self.ds)

        # Largeurs de bande par défaut (2.0x le pas de grille pour lisser les queues)
        self.eps_s = float(eps_s) if eps_s is not None else 2.0 * self.ds
        self.eps_a = float(eps_a) if eps_a is not None else 2.0 * self.da

        # Incréments de spot dS_i = S_{t_{i+1}} - S_{t_i} de forme (N, M)
        self.dS = np.diff(self.S_paths, axis=0)

        # Initialisation des potentiels duaux
        self.f = np.zeros((self.N, self.Ns))          # f_1, ..., f_N
        self.h = np.zeros((self.N, self.Ns, self.Na)) # h_0, ..., h_{N-1}

        # Poids initiaux uniformes sous P^0
        self._prior_weights = np.full(self.M, 1.0 / self.M)
        self.weights = self._prior_weights.copy()
        self.maturities = list(maturities) if maturities is not None else list(range(1, self.N + 1))
        self.params = params
        self.n_iter = 0

        # Pré-calcul des matrices creuses de noyaux gaussiens (au format CSR)
        self.K_1d_list: List[csr_matrix] = []
        self.K_2d_list: List[csr_matrix] = []
        self._precompute_kernels()

    @classmethod
    def from_dataset(
        cls,
        dataset,
        S_paths: Optional[np.ndarray] = None,
        a_paths: Optional[np.ndarray] = None,
        n_paths: int = 60_000,
        steps_per_year: int = 200,
        seed: int = 2026,
        eps_s: Optional[float] = None,
        **kwargs,
    ) -> "MartingaleSinkhorn":
        """Instancie C directement depuis un ``marketdata.Dataset``."""
        if S_paths is None or a_paths is None:
            S_paths, a_paths = simulate_sabr_paths(
                dataset.prior, dataset.maturities, n_paths=n_paths, steps_per_year=steps_per_year, seed=seed
            )
        ds = float(dataset.s_grid[1] - dataset.s_grid[0])
        return cls(
            S_paths, a_paths, dataset.s_grid, dataset.a_grid, dataset.densities,
            eps_s=1.8 * ds if eps_s is None else eps_s,
            maturities=dataset.maturities,
            params=dataset.prior,
            **kwargs,
        )

    def _precompute_kernels(self):
        """Pré-calcule les noyaux gaussiens creux 1D et 2D séparables au format CSR."""
        for i in range(1, self.N + 1):
            dist_s = np.abs(self.s_grid[:, None] - self.S_paths[i][None, :])
            K1 = np.where(
                dist_s <= 3.5 * self.eps_s,
                np.exp(-0.5 * (dist_s / self.eps_s) ** 2) / (np.sqrt(2.0 * np.pi) * self.eps_s),
                0.0
            )
            self.K_1d_list.append(csr_matrix(K1))

        for i in range(self.N):
            if i == 0:
                self.K_2d_list.append(None)
                continue

            dist_s = np.abs(self.s_grid[:, None] - self.S_paths[i][None, :])
            Ks = np.where(dist_s <= 3.0 * self.eps_s, np.exp(-0.5 * (dist_s / self.eps_s) ** 2), 0.0)

            dist_a = np.abs(self.a_grid[:, None] - self.a_paths[i][None, :])
            Ka = np.where(dist_a <= 3.0 * self.eps_a, np.exp(-0.5 * (dist_a / self.eps_a) ** 2), 0.0)

            K2 = (Ks[:, None, :] * Ka[None, :, :]).reshape(self.Ns * self.Na, self.M)
            self.K_2d_list.append(csr_matrix(K2))

    def get_induced_density(self, maturity_idx: int = 0, prior: bool = False) -> np.ndarray:
        """Retourne la densité marginale p_{t_{i+1}}(s_grid) sous les poids courants ou sous P^0."""
        w = self._prior_weights if prior else self.weights
        p = self.K_1d_list[maturity_idx] @ w
        p = np.maximum(p, 1e-12)
        return p / np.sum(p * self.ds)

    def _safe_normalize_weights(self, log_updates: np.ndarray):
        """Met à jour les poids multiplicativement en domaine log sans overflow ni NaN."""
        clipped_updates = np.clip(log_updates, -25.0, 25.0)
        log_w = np.log(np.maximum(self.weights, 1e-300)) + clipped_updates
        log_w -= np.max(log_w)
        w = np.exp(log_w)
        total = np.sum(w)
        if total > 0.0 and np.isfinite(total):
            self.weights = w / total

    def recompute_global_weights(self):
        """Recalcule proprement les poids globaux à partir des potentiels courants f et h."""
        log_w = np.zeros(self.M)

        for i in range(self.N):
            # Contribution de -f_{i+1}(S_{t_{i+1}}) (np.interp borne automatiquement aux extrémités)
            f_vals = np.interp(self.S_paths[i + 1], self.s_grid, self.f[i])
            log_w -= f_vals

            # Contribution de -h_i(S_{t_i}, a_{t_i}) * dS_i
            if i == 0:
                interp_h0 = RegularGridInterpolator(
                    (self.s_grid, self.a_grid), self.h[0], bounds_error=False, fill_value=0.0
                )
                h0_val = float(interp_h0([[self.S_paths[0, 0], self.a_paths[0, 0]]])[0])
                log_w -= np.clip(h0_val * self.dS[0], -self.max_potential, self.max_potential)
            else:
                interp_hi = RegularGridInterpolator(
                    (self.s_grid, self.a_grid), self.h[i], bounds_error=False, fill_value=0.0
                )
                pts = np.column_stack((self.S_paths[i], self.a_paths[i]))
                hi_vals = interp_hi(pts)
                log_w -= np.clip(hi_vals * self.dS[i], -self.max_potential, self.max_potential)

        log_w -= np.max(log_w)
        w = np.exp(log_w)
        total = np.sum(w)
        if total > 0.0 and np.isfinite(total):
            self.weights = w / total

    def step_martingale_h(self, n_newton: int = 4, damping: float = 0.85):
        """
        Balayage rétrograde i = N-1 -> 0 pour annuler le drift conditionnel E^*[dS_i | S_i, a_i] = 0
        via Newton-Raphson amorti et borné sur matrice creuse CSR.
        """
        h_bound = 0.5  # Borne sur |h_i| (unité : inverse du prix)

        for i in range(self.N - 1, -1, -1):
            dS_i = self.dS[i]

            if i == 0:
                dh = 0.0
                for _ in range(n_newton):
                    exponents = np.clip(-dh * dS_i, -20.0, 20.0)
                    log_loc = np.log(np.maximum(self.weights, 1e-300)) + exponents
                    log_loc -= np.max(log_loc)
                    w_loc = np.exp(log_loc)
                    w_loc /= np.sum(w_loc)

                    mu = np.sum(w_loc * dS_i)
                    var = np.sum(w_loc * (dS_i - mu) ** 2)
                    step = np.clip(mu / (var + 1e-6), -0.1, 0.1)
                    dh += step

                dh *= damping
                self.h[0] = np.clip(self.h[0] + dh, -h_bound, h_bound)
                self._safe_normalize_weights(-dh * dS_i)

            else:
                # .tocsr() indispensable car .multiply() retourne un coo_matrix non indexable
                W = self.K_2d_list[i].multiply(self.weights[None, :]).tocsr()
                dh_flat = np.zeros(self.Ns * self.Na)

                denom = np.asarray(W.sum(axis=1)).ravel()
                # Seuil minimum de masse dans la cellule pour éviter l'instabilité dans les queues
                active = denom > (15.0 / self.M)
                if not np.any(active):
                    continue

                W_act = W[active]
                denom_act = denom[active]
                mu = (W_act @ dS_i) / denom_act
                var = (W_act @ (dS_i ** 2)) / denom_act - mu ** 2
                dh_flat[active] += np.clip(mu / (var + 1e-3), -0.1, 0.1)

                W_coo = W.tocoo()
                for _ in range(n_newton - 1):
                    exponents = np.clip(-dh_flat[W_coo.row] * dS_i[W_coo.col], -20.0, 20.0)
                    mod_data = W_coo.data * np.exp(exponents)
                    W_mod = csr_matrix((mod_data, (W_coo.row, W_coo.col)), shape=W.shape)

                    denom_m = np.asarray(W_mod.sum(axis=1)).ravel()
                    act_m = active & (denom_m > 1e-10)
                    if not np.any(act_m):
                        break

                    W_mod_act = W_mod[act_m]
                    denom_mod_act = denom_m[act_m]
                    mu_m = (W_mod_act @ dS_i) / denom_mod_act
                    var_m = (W_mod_act @ (dS_i ** 2)) / denom_mod_act - mu_m ** 2
                    dh_flat[act_m] += np.clip(mu_m / (var_m + 1e-3), -0.1, 0.1)

                dh_grid = (damping * dh_flat).reshape(self.Ns, self.Na)
                self.h[i] = np.clip(self.h[i] + dh_grid, -h_bound, h_bound)

                interp_dh = RegularGridInterpolator(
                    (self.s_grid, self.a_grid), dh_grid, bounds_error=False, fill_value=0.0
                )
                dh_paths = interp_dh(np.column_stack((self.S_paths[i], self.a_paths[i])))
                self._safe_normalize_weights(-dh_paths * dS_i)

    def step_marginal_f(self, damping: float = 0.85):
        """
        Balayage i = 1 -> N pour calibrer chaque marginale S_{t_i} sur la densité cible mu_i.
        """
        for i in range(self.N):
            p_induced = self.get_induced_density(i)
            raw_ratio = np.log(p_induced / self.target_marginals[i])
            df = damping * np.clip(raw_ratio, -1.0, 1.0)
            df -= np.mean(df)

            self.f[i] = np.clip(self.f[i] + df, -self.max_potential, self.max_potential)

            df_paths = np.interp(self.S_paths[i + 1], self.s_grid, df)
            self._safe_normalize_weights(-df_paths)

    def iterate(
        self,
        damping_f: float = 0.85,
        damping_h: float = 1.0,
        n_newton: int = 5,
        recompute_every: int = 5,
    ):
        """
        Une itération externe (interface commune avec les algorithmes A et B) :
        marginales (f) puis martingale (h), avec recalcul global des poids tous les `recompute_every` pas.
        """
        self.n_iter = getattr(self, "n_iter", 0) + 1
        self.step_marginal_f(damping=damping_f)
        self.step_martingale_h(n_newton=n_newton, damping=damping_h)
        if self.n_iter % recompute_every == 0:
            self.recompute_global_weights()

    def finalize(self):
        """Recalcul propre des poids à partir des potentiels finaux."""
        self.recompute_global_weights()

    def compute_diagnostics(self) -> Dict[str, float]:
        """Mesure les erreurs résiduelles sur les contraintes de martingale et de marginales."""
        martingale_errors = [np.abs(np.sum(self.weights * self.dS[i])) for i in range(self.N)]
        marginal_l1_errors = []
        for i in range(self.N):
            p_induced = self.get_induced_density(i)
            l1_err = np.sum(np.abs(p_induced - self.target_marginals[i])) * self.ds
            marginal_l1_errors.append(l1_err)
        ess = 1.0 / np.sum(self.weights ** 2)
        pos = self.weights > 1e-300
        kl = float(np.sum(self.weights[pos] * np.log(self.M * self.weights[pos])))
        return {
            "max_martingale_err": float(np.max(martingale_errors)),
            "max_marginal_l1_err": float(np.max(marginal_l1_errors)),
            "ess_ratio": float(ess / self.M),
            "dual_value": kl,
        }

    def price_payoff(
        self,
        payoff_fn: Callable[[np.ndarray], np.ndarray],
        weights: np.ndarray = None,
        prior: bool = False,
    ) -> float:
        """Évalue le prix calibré (ou a priori si prior=True) d'un produit dérivé quelconque Phi(S)."""
        w = weights if weights is not None else (self._prior_weights if prior else self.weights)
        return float(np.sum(w * payoff_fn(self.S_paths)))

    def _mat_index(self, T: float) -> int:
        return int(np.argmin(np.abs(np.asarray(self.maturities, dtype=float) - T)))

    def call_prices(self, T: float, strikes, prior: bool = False) -> np.ndarray:
        """Prix de calls E[(S_T - K)^+] (interface commune avec MSBModel et BENCHMARKS)."""
        i = self._mat_index(T)
        k = np.asarray(strikes, dtype=float)
        w = self._prior_weights if prior else self.weights
        return np.maximum(self.S_paths[i + 1][:, None] - k[None, :], 0.0).T @ w

    def forward_start(self, T1: float, T2: float, ks) -> np.ndarray:
        """Prix d'options forward-start E[(S_{T2}/S_{T1} - k)^+] sur les chemins repondérés."""
        i1, i2 = self._mat_index(T1), self._mat_index(T2)
        R = self.S_paths[i2 + 1] / self.S_paths[i1 + 1]
        R = R / float(np.sum(self.weights * R))
        ks_arr = np.asarray(ks, dtype=float)
        return np.maximum(R[:, None] - ks_arr[None, :], 0.0).T @ self.weights
