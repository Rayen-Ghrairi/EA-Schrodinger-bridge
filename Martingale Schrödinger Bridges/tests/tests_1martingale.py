import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import csr_matrix
from scipy.stats import norm, t as student_t
from scipy.optimize import brentq
from scipy.interpolate import RegularGridInterpolator
from typing import List, Dict, Callable


# ==============================================================================
# 1. Classe MartingaleSinkhorn (version corrigée et stabilisée)
# ==============================================================================
class MartingaleSinkhorn:
    def __init__(
        self,
        S_paths: np.ndarray,
        a_paths: np.ndarray,
        s_grid: np.ndarray,
        a_grid: np.ndarray,
        target_marginals: np.ndarray,
        eps_s: float = None,
        eps_a: float = None,
        max_potential: float = 15.0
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

        self.target_marginals = np.maximum(target_marginals.copy(), 1e-12)
        for i in range(self.N):
            self.target_marginals[i] /= np.sum(self.target_marginals[i] * self.ds)

        self.eps_s = float(eps_s) if eps_s is not None else 2.0 * self.ds
        self.eps_a = float(eps_a) if eps_a is not None else 2.0 * self.da
        self.dS = np.diff(self.S_paths, axis=0)

        self.f = np.zeros((self.N, self.Ns))
        self.h = np.zeros((self.N, self.Ns, self.Na))
        self.weights = np.full(self.M, 1.0 / self.M)

        self.K_1d_list: List[csr_matrix] = []
        self.K_2d_list: List[csr_matrix] = []
        self._precompute_kernels()

    def _precompute_kernels(self):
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

    def get_induced_density(self, maturity_idx: int) -> np.ndarray:
        p = self.K_1d_list[maturity_idx] @ self.weights
        p = np.maximum(p, 1e-12)
        return p / np.sum(p * self.ds)

    def _safe_normalize_weights(self, log_updates: np.ndarray):
        clipped_updates = np.clip(log_updates, -25.0, 25.0)
        log_w = np.log(np.maximum(self.weights, 1e-300)) + clipped_updates
        log_w -= np.max(log_w)
        w = np.exp(log_w)
        total = np.sum(w)
        if total > 0.0 and np.isfinite(total):
            self.weights = w / total

    def recompute_global_weights(self):
        log_w = np.zeros(self.M)
        for i in range(self.N):
            log_w -= np.interp(self.S_paths[i + 1], self.s_grid, self.f[i])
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
                log_w -= np.clip(interp_hi(pts) * self.dS[i], -self.max_potential, self.max_potential)

        log_w -= np.max(log_w)
        w = np.exp(log_w)
        total = np.sum(w)
        if total > 0.0 and np.isfinite(total):
            self.weights = w / total

    def step_martingale_h(self, n_newton: int = 5, damping: float = 0.85):
        h_bound = 0.5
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
                W = self.K_2d_list[i].multiply(self.weights[None, :]).tocsr()
                dh_flat = np.zeros(self.Ns * self.Na)
                denom = np.asarray(W.sum(axis=1)).ravel()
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
        for i in range(self.N):
            p_induced = self.get_induced_density(i)
            raw_ratio = np.log(p_induced / self.target_marginals[i])
            df = damping * np.clip(raw_ratio, -1.0, 1.0)
            df -= np.mean(df)
            self.f[i] = np.clip(self.f[i] + df, -self.max_potential, self.max_potential)

            df_paths = np.interp(self.S_paths[i + 1], self.s_grid, df)
            self._safe_normalize_weights(-df_paths)

    def compute_diagnostics(self) -> Dict[str, float]:
        martingale_errors = [np.abs(np.sum(self.weights * self.dS[i])) for i in range(self.N)]
        marginal_l1_errors = []
        for i in range(self.N):
            p_induced = self.get_induced_density(i)
            l1_err = np.sum(np.abs(p_induced - self.target_marginals[i])) * self.ds
            marginal_l1_errors.append(l1_err)
        ess = 1.0 / np.sum(self.weights ** 2)
        return {
            "max_martingale_err": float(np.max(martingale_errors)),
            "max_marginal_l1_err": float(np.max(marginal_l1_errors)),
            "ess_ratio": float(ess / self.M),
        }

    def price_payoff(self, payoff_fn: Callable[[np.ndarray], np.ndarray], weights: np.ndarray = None) -> float:
        w = self.weights if weights is None else weights
        return float(np.sum(w * payoff_fn(self.S_paths)))


# ==============================================================================
# 2. Outils financiers (Volatilité implicite Black-Scholes)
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


# ==============================================================================
# 3. Benchmark sur 1 marginale : 4 configurations de marché
# ==============================================================================
def run_single_marginal_suite():
    rng = np.random.default_rng(2026)

    # Simulation du modèle a priori P^0 (SABR avec vol initiale 18%) sur T = 0.50 an
    S0, a0 = 100.0, 0.18
    nu, rho = 0.35, -0.30
    T = 0.50
    M = 60_000
    n_steps = 50
    dt = T / n_steps

    S_curr = np.full(M, S0)
    a_curr = np.full(M, a0)
    one_m_rho2 = np.sqrt(1.0 - rho ** 2)

    for _ in range(n_steps):
        z1 = rng.standard_normal(M)
        z2 = rng.standard_normal(M)
        dw_s = np.sqrt(dt) * z1
        dw_a = np.sqrt(dt) * (rho * z1 + one_m_rho2 * z2)
        S_curr *= np.exp(-0.5 * a_curr ** 2 * dt + a_curr * dw_s)
        a_curr *= np.exp(-0.5 * nu ** 2 * dt + nu * dw_a)

    S_paths = np.vstack([np.full(M, S0), S_curr])
    a_paths = np.vstack([np.full(M, a0), a_curr])

    s_grid = np.linspace(35.0, 220.0, 200)
    a_grid = np.linspace(0.04, 0.60, 40)
    ds = s_grid[1] - s_grid[0]

    # Construction des 4 densités cibles (toutes centrées exactement sur E[S_T] = S0)
    configs = {}

    # Config 1 : Décalage pur de volatilité (24% vs 18% prior)
    sig1 = 0.24
    mu_1 = norm.pdf(np.log(s_grid / S0), loc=-0.5 * sig1 ** 2 * T, scale=sig1 * np.sqrt(T)) / s_grid
    configs["1. Vol Shift (24% vs 18%)"] = mu_1

    # Config 2 : Skew négatif fort (mélange 82% régime calme 19% + 18% krach 38%)
    w_c = 0.18
    mu_c = -0.08
    m2 = np.exp(mu_c)
    mu_n = np.log((1.0 - w_c * m2) / (1.0 - w_c))
    pdf_n = norm.pdf(np.log(s_grid / S0), loc=mu_n - 0.5 * 0.19 ** 2 * T, scale=0.19 * np.sqrt(T)) / s_grid
    pdf_c = norm.pdf(np.log(s_grid / S0), loc=mu_c - 0.5 * 0.38 ** 2 * T, scale=0.38 * np.sqrt(T)) / s_grid
    configs["2. Skew Négatif (Krach)"] = (1.0 - w_c) * pdf_n + w_c * pdf_c

    # Config 3 : Queues épaisses symétriques (Student-t df=4)
    df_t = 4.0
    scale_t = 0.14 * np.sqrt(T)
    log_ret = np.log(s_grid / S0)
    raw_t = student_t.pdf(log_ret / scale_t, df=df_t) / (s_grid * scale_t)
    # Recentrage de la moyenne sur S0 par décalage exponentiel (Esscher tilting)
    raw_t /= np.sum(raw_t * ds)
    mean_raw = np.sum(s_grid * raw_t * ds)
    raw_t *= (S0 / mean_raw) ** ((s_grid - S0) / 10.0)
    configs["3. Fat Tails (Smile Convexe)"] = raw_t

    # Config 4 : Distribution Bimodale (Scénario binaire +/- 12%)
    m_up, m_dn = 112.0, 88.0
    p_up = (S0 - m_dn) / (m_up - m_dn)  # Poids exact pour E[S_T] = 100
    sig_b = 0.09
    pdf_up = norm.pdf(np.log(s_grid / m_up), loc=-0.5 * sig_b ** 2 * T, scale=sig_b * np.sqrt(T)) / s_grid
    pdf_dn = norm.pdf(np.log(s_grid / m_dn), loc=-0.5 * sig_b ** 2 * T, scale=sig_b * np.sqrt(T)) / s_grid
    configs["4. Bimodale (Événement Binaire)"] = p_up * pdf_up + (1.0 - p_up) * pdf_dn

    # ==========================================================================
    # Exécution de Sinkhorn et tracé comparatif (4 lignes x 3 colonnes)
    # ==========================================================================
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(4, 3, figsize=(16, 16))
    fig.suptitle(
        "Calibration Sinkhorn Martingale (1 Marginale, T = 0.5 an) — 4 Régimes de Marché",
        fontsize=15, fontweight="bold", y=0.99
    )

    strikes = np.linspace(80.0, 122.0, 16)
    w_uniform = np.full(M, 1.0 / M)

    for row, (title, mu_target) in enumerate(configs.items()):
        solver = MartingaleSinkhorn(
            S_paths, a_paths, s_grid, a_grid, mu_target[None, :], eps_s=1.8 * ds
        )

        # Sauvegarde des densités intermédiaires
        snaps = {0: solver.get_induced_density(0)}
        hist_l1, hist_mart, hist_ess = [], [], []

        for it in range(1, 26):
            solver.step_marginal_f(damping=0.85)
            solver.step_martingale_h(n_newton=5, damping=1)
            if it % 5 == 0:
                solver.recompute_global_weights()

            diag = solver.compute_diagnostics()
            hist_l1.append(diag["max_marginal_l1_err"])
            hist_mart.append(max(diag["max_martingale_err"], 1e-16))
            hist_ess.append(diag["ess_ratio"] * 100.0)

            if it in [1, 4]:
                snaps[it] = solver.get_induced_density(0)

        solver.recompute_global_weights()
        snaps["final"] = solver.get_induced_density(0)
        final_diag = solver.compute_diagnostics()

        print(
            f"{title:<32} | Err L1: {final_diag['max_marginal_l1_err']:.4f} | "
            f"Err Martingale: {final_diag['max_martingale_err']:.2e} | "
            f"ESS: {final_diag['ess_ratio']:.1%}"
        )

        # Colonne 1 : Évolution de la densité
        ax_d = axes[row, 0]
        ax_d.plot(s_grid, snaps[0], "--", color="#7f8c8d", lw=1.8, label="Itér. 0 (Prior)")
        ax_d.plot(s_grid, snaps[1], ":", color="#f39c12", lw=1.8, label="Itér. 1")
        ax_d.plot(s_grid, snaps[4], ":", color="#8e44ad", lw=1.8, label="Itér. 4")
        ax_d.plot(s_grid, snaps["final"], "-", color="#2980b9", lw=2.5, label="Final (MSB)")
        ax_d.plot(s_grid, solver.target_marginals[0], "--", color="#c0392b", lw=2.0, label="Cible Marché")
        ax_d.set_title(f"{title} — Densité", fontweight="bold", fontsize=10)
        ax_d.set_xlim(65, 140)
        if row == 0:
            ax_d.legend(fontsize=8, loc="upper right")

        # Colonne 2 : Courbe de convergence (Log)
        ax_c = axes[row, 1]
        iters = np.arange(1, 26)
        ax_c.semilogy(iters, hist_l1, "o-", color="#2980b9", markersize=4, lw=1.8, label="Erreur Marginale $L^1$")
        ax_c.semilogy(iters, hist_mart, "s-", color="#27ae60", markersize=4, lw=1.8, label="Erreur Martingale")
        ax_c.set_title(f"Convergence (ESS final = {final_diag['ess_ratio']:.1%})", fontweight="bold", fontsize=10)
        ax_c.set_ylim(1e-16, 1.0)
        if row == 0:
            ax_c.legend(fontsize=8, loc="upper right")

        # Colonne 3 : Smile de Volatilité Implicite
        ax_s = axes[row, 2]
        iv_p, iv_c, iv_m = [], [], []
        for K in strikes:
            cp = solver.price_payoff(lambda S, k=K: np.maximum(S[1] - k, 0.0), weights=w_uniform)
            cc = solver.price_payoff(lambda S, k=K: np.maximum(S[1] - k, 0.0))
            cm = np.sum(np.maximum(s_grid - K, 0.0) * solver.target_marginals[0] * ds)
            iv_p.append(implied_vol_call(cp, S0, K, T) * 100.0)
            iv_c.append(implied_vol_call(cc, S0, K, T) * 100.0)
            iv_m.append(implied_vol_call(cm, S0, K, T) * 100.0)

        ax_s.plot(strikes, iv_p, "--", color="#7f8c8d", lw=1.8, label="Prior")
        ax_s.plot(strikes, iv_c, "o-", color="#2980b9", markersize=4, lw=2.0, label="Calibré MSB")
        ax_s.plot(strikes, iv_m, "x--", color="#c0392b", markersize=5, lw=1.8, label="Cible Marché")
        ax_s.set_title("Smile de Volatilité Implicite (%)", fontweight="bold", fontsize=10)
        if row == 0:
            ax_s.legend(fontsize=8, loc="upper right")

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "figures", "msb_1marginal_4configs.png"), dpi=150)
    plt.show()


if __name__ == "__main__":
    run_single_marginal_suite()
