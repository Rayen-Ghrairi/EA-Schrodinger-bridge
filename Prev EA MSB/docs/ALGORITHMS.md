# Martingale Schrödinger Bridges — three algorithms, one problem

This note explains the three calibration algorithms in the `msb` package, why each works and where each runs into trouble. It ties every result directly to the code.

| Code | Module | Class | Solves |
| :---: | :--- | :--- | :--- |
| **A** | `msb/solvers/dual_hjb.py` | `DualHJBSolver` | Dual on finitely many calls, Newton-LM, PDE |
| **B** | `msb/solvers/sinkhorn_pde.py` | `PicardSinkhornPDESolver` | Alternating hedge / tilt (Sinkhorn), PDE |
| **C** | `msb/solvers/sinkhorn_mc.py` | `MartingaleSinkhornMCSolver` | Alternating hedge / tilt (Sinkhorn), Monte Carlo |

* `msb/models/` holds `SABRParams`, path simulation (`simulate_sabr_paths`) and `MarketData` / target generators.
* `msb/pde/` holds the 2D PDE engine (`SABRGrid`) and bounded-control HJB solver (`martingale_projection`) shared by **A** and **B**.
* `msb/solvers/base.py` defines `BaseMSBSolver`, enforcing identical inputs, units, methods and `CalibrationResult` / `CalibrationDiagnostics` outputs across all three solvers.
* `scripts/run_comparison.py` runs all three on the same `MarketData` targets.

---

## 0. The common problem

**Prior.** The prior $P^0$ is lognormal SABR ($\beta = 1$). In log coordinates $x = \ln S$, $y = \ln a$:

$$
dx = -\tfrac12 e^{2y}dt + e^{y}dW,\qquad dy = -\tfrac12\nu^2dt + \nu\,dB,\qquad d\langle W,B\rangle = \rho\,dt,
$$

with generator

$$
\mathcal L_0 = \tfrac12 e^{2y}(\partial_{xx}-\partial_x) + \rho\nu e^{y}\partial_{xy} + \tfrac12\nu^2(\partial_{yy}-\partial_y).
$$

**Primal problem.** Among all measures $P \ll P^0$, find the one closest to the prior in relative entropy such that:

1. $S$ is a $P$-martingale (no arbitrage, zero rates), and
2. $S_T \sim \mu$ under $P$ (the market's risk-neutral law). Algorithm A instead asks for finitely many call prices $E_P[(S_T-K_a)^+] = C_a$.

$$
\min_P\ \mathrm{KL}(P\,|\,P^0) \quad\text{s.t.}\quad S \text{ martingale},\quad \mathrm{Law}_P(S_T) = \mu .
$$

**Why entropy?** Three reasons:
- KL is strictly convex, so the solution is unique.
- It changes the prior as little as possible: SABR's vol-of-vol, correlation and path behaviour are kept wherever the market says nothing.
- It gives a Gibbs-form dual. This is the Schrödinger-bridge idea with a martingale constraint added.

**Dual.** Write the constraints with multipliers:
- $f(S_T)$ for the marginal;
- a predictable process $\Delta_t$ for the martingale constraint, because $S$ is a martingale iff $E_P[\int\Delta\,dS] = 0$ for every bounded predictable $\Delta$.

The Donsker–Varadhan formula $\inf_P\{\mathrm{KL}(P|P^0) + E_P[F]\} = -\ln E^0[e^{-F}]$ then gives

$$
\boxed{\;\frac{dP^*}{dP^0} \;=\; \frac{\exp\!\big(-f(S_T) - \int_0^T \Delta_t\,dS_t\big)}{Z}\;}
\qquad
D(f,\Delta) = -\ln E^0\!\left[e^{-f(S_T)-\int\Delta\,dS}\right] - \int f\,d\mu .
$$

$D$ is concave. Its two first-order conditions are exactly the two constraints:
- $\partial_f D = 0$ $\Leftrightarrow$ the law of $S_T$ is $\mu$;
- $\partial_\Delta D = 0$ $\Leftrightarrow$ $S$ is a martingale.

In financial terms, $\Delta$ is a dynamic hedge. The optimal measure tilts the prior by a static payoff $f(S_T)$ and by a self-financing trading gain $\int\Delta\,dS$.

**All three algorithms maximise this one dual.** They differ in four ways:

| | How $f$ is parameterised | How $\Delta$ is found | Optimiser | Representation |
| :---: | :--- | :--- | :--- | :--- |
| **A** | $f = \sum_a \omega_a (S_T-K_a)^+$ (finite) | Exactly, for each $\omega$ (HJB) | Newton on $\omega$ | PDE, continuous time |
| **B** | Any function of $S_T$ | Exact HJB (default) or Picard step | Coordinate ascent (Sinkhorn) | PDE, continuous time |
| **C** | Any function of each $S_{t_i}$ | Newton per $(s,a)$ cell | Coordinate ascent (Sinkhorn) | Monte Carlo, dates $t_i$ only |

**Gauge freedom.** Under any martingale measure,
$(f + \alpha + \beta(S_T - S_0),\ \Delta - \beta)$ defines the same $P$, because $\beta(S_T-S_0) = \int\beta\,dS$. So the potentials are not unique. Compare measures (densities, prices, KL divergence) across algorithms, never raw potentials: B's $f$ can range over hundreds while C's stays bounded, yet they target the same measure.

---

## 1. Algorithm C — Sinkhorn martingale on Monte Carlo (`msb/solvers/sinkhorn_mc.py`)

### Discretisation of the dual

Only the dates $t_0 < \dots < t_N$ are kept, and the hedge is piecewise constant: $\int\Delta\,dS \approx \sum_i h_i(S_{t_i}, a_{t_i})\,\Delta S_i$. The prior is replaced by $M$ equally weighted simulated paths. The calibrated measure is therefore a reweighting:

$$
w_m \;\propto\; \exp\Big(-\sum_{i} f_i(S^m_{t_{i+1}}) - \sum_i h_i(S^m_{t_i}, a^m_{t_i})\,\Delta S^m_i\Big).
$$

This is `recompute_global_weights`. Each paths-to-grid map uses a sparse Gaussian kernel, because a finite sample cannot condition on an exact continuous state.

### Block-coordinate ascent = alternating I-projections (IPFP)

Maximising $D$ over one block while holding the other fixed is a Bregman (I-)projection onto one constraint set. For linear constraints, cycling these projections converges to the joint I-projection (Csiszár's IPFP).

* **Marginal step** (`step_marginal_f`). With $h$ fixed, the exact maximiser is $f_i \leftarrow f_i + \ln(p_i/\mu_i)$, where $p_i$ is the current law of $S_{t_{i+1}}$ (the classical Sinkhorn update). The code damps it (`damping_f=0.85`), clips it to $\pm 1$, and estimates $p_i$ by a kernel density (`K_1d_list`).
* **Martingale step** (`step_martingale_h`), run backward in time. For each cell, $h$ solves the scalar concave problem
  $E_w[\Delta S_i\, e^{-h\Delta S_i}\mid\text{cell}] = 0$.
  The derivative of the left side is $-\mathrm{Var}$, so the Newton step is $h \mathrel{+}= \text{mean}/\text{var}$.
  - Cells are soft: `K_2d_list` is a separable Gaussian kernel in $(s,a)$, i.e. Nadaraya–Watson regression.
  - Thin cells (mass below $15/M$) are skipped.
  - At $i=0$ the state is deterministic, so $h_0$ is a single number.
* **Stabilisers.** Updates are applied in log space and clipped, a full recompute every `recompute_every=5` iterations removes drift from incremental updates, and the potentials are bounded.

### Why it works, and its limits

* **ESS.** Whatever the data, the result is a reweighting of the prior's paths. $\mathrm{KL}(w|\text{uniform}) \approx \ln(M/\mathrm{ESS})$, so a target far from the prior collapses the effective sample size.
* **Only dates.** The martingale property holds only between the stored dates. **With one maturity ($N = 1$) the martingale constraint reduces to $E[S_T] = S_0$.** C therefore solves a weaker problem than A and B, which enforce the martingale property at every instant.
* **Kernel bias.** The bandwidths `eps_s` and `eps_a` trade bias (too wide) against noise (too narrow).

---

## 2. Algorithm B — continuous-time Sinkhorn by PDE (`msb/solvers/sinkhorn_pde.py`)

B is C's alternating scheme in continuous time, solved by PDE.

### (M) The martingale step, $f$ frozen

Define $U(t,s,a) = E^0[\exp(-f(S_T) - \int_t^T\Delta\,dS)\mid S_t=s, a_t=a]$.

**PDE for $U$.** Write $\delta = s\Delta$, the hedge per unit of log-price. Then

$$
e^{-\int\Delta dS} = \underbrace{e^{-\int \delta a\,dW - \frac12\int\delta^2a^2dt}}_{\text{Girsanov}}\;\cdot\; e^{+\frac12\int \delta^2a^2dt},
$$

and Feynman–Kac under the shifted measure gives

$$
\partial_tU + \mathcal L_0U - \delta a^2\,\partial_xU - \rho\nu\delta a\,\partial_yU + \tfrac12\delta^2a^2\,U = 0,\qquad U(T) = e^{-f}.
$$

**Martingale condition.** Under $P$ the density process is $M_t = e^{-\int_0^t\Delta dS}\,U(t,S_t,a_t)$, so the drift of $S$ under $P$ is $d\langle \ln M, S\rangle/dt$:

$$
s^2a^2\Big(-\Delta + \partial_s\ln U + \tfrac{\rho\nu}{s}\partial_a\ln U\Big).
$$

$S$ is a $P$-martingale iff $\Delta = (\partial_s + \tfrac{\rho\nu}{s}\partial_a)\ln U$, i.e. $\delta = (\partial_x + \rho\nu e^{-y}\partial_y)\ln U$. The same $\Delta$ appears on both sides, so this is a **fixed point**, and B in literal form solves it by **Picard iteration**: compute $U$ with $\Delta^{(n-1)}$, then set $\Delta^{(n)}$ from $\ln U$.

**Why Picard converges fast at fixed $f$.** Put $u = -\ln U$. The Hopf–Cole transform turns the linear PDE into

$$
\partial_t u + \mathcal L_0 u - \tfrac12(1-\rho^2)\nu^2(\partial_yu)^2 \;-\; \tfrac12 a^2\big(\delta^{\text{old}} - \delta^{\text{new}}\big)^2 = 0 .
$$

The Picard error enters only **quadratically**. Its limit, with the last term at 0, is the **HJB equation of algorithm A with terminal condition $f$**. This identity is what `m_step="exact"` uses via `martingale_projection`: it solves the fixed point directly instead of iterating Picard.

### (C) The calibration step, $\Delta$ frozen

The law of $S_T$ under $P$ is $e^{-f}\nu_\Delta/Z$, where $\nu_\Delta$ is the law of $S_T$ under $e^{-\int\Delta dS}P^0$. Setting $f = \ln(\nu_\Delta/\mu)$ makes the marginal exact:

$$
f \leftarrow f + \ln\frac{p_{\text{current}}}{\mu}.
$$

### Why B converges slowly: the central lesson

(C) is a unit step $f \mathrel{+}= \ln(p/\mu)$. That step is exact only if $p$ reacts to $f$ with the full curvature ($\partial p/\partial f \approx -\mathrm{Cov}$).

But the next (M) step **hedges away** the part of $f(S_T)$ that is replicable by trading $S$. What survives is the unhedgeable, vol-driven part, so the real curvature is the much smaller unhedgeable covariance. Each B iteration therefore moves the measure by only that small fraction:
- $f$ grows almost linearly from one iteration to the next;
- the optimal $|f|$ reaches the hundreds;
- convergence is linear at about 4% per iteration.

### What failed in the literal Picard version (`m_step="picard"`)

This mode is kept for reference and research comparisons. When coupled with (C):
1. **The potential $+\tfrac12\delta^2a^2U$ amplifies tails and edges** exponentially wherever $\delta$ is large.
2. **Dirichlet boundary layers** send $\delta$ to its bound, and the saturated band spreads inward.
3. **Tails of $f$**: where both laws are tiny, $\ln(\nu/\mu)$ is numerical noise, so the code freezes $f$ at a constant outside `tail_tol` and switches the hedge off there.

The default `m_step="exact"` avoids 1–2 entirely: there is no potential term and only the vol gets a drift.

---

## 3. Algorithm A — dual HJB on finitely many calls (`msb/solvers/dual_hjb.py`)

### Idea

Only call prices are given, so $f$ is restricted to their span: $f = \sum_a\omega_a g_a$ with $g_a = (S_T-K_a)^+$. The dual is now finite-dimensional, allowing a proper second-order Newton method. The martingale constraint is satisfied **exactly** inside, by construction of the control set.

### Inner level: the best martingale measure for a given $\omega$

Write $dB = \rho\,dW + \sqrt{1-\rho^2}\,dZ$. Since $S$ must stay driftless, $W$ gets **zero drift**, and only $Z$ can be shifted by some $\theta$, adding $\nu\sqrt{1-\rho^2}\,\theta$ to the drift of $y$ at entropy cost $\mathrm{KL} = \tfrac12E\int\theta^2dt$.

The value function $u(t,x,y) = \inf_\theta E[\sum_a\omega_a g_a(S_T) + \tfrac12\int_t^T\theta^2]$ solves the HJB equation:

$$
\partial_tu + \mathcal L_0u - \tfrac12(1-\rho^2)\nu^2(\partial_yu)^2 = 0 .
$$

- Optimal extra drift of $y$: $-(1-\rho^2)\nu^2\partial_yu$.
- Martingale multiplier / hedge ratio: $\Delta^* = -(\partial_xu + \rho\nu e^{-y}\partial_yu)/s$.

### Outer level: Newton on the concave dual

$\Psi(\omega) = u_\omega(0,x_0,y_0) - \omega\cdot C_{\text{tgt}}$ is concave, with $\max\Psi = \mathrm{KL}(P^*|P^0)$ (`dual_value`).

- **Gradient** (envelope theorem): $\partial_{\omega_a}\Psi = G_a(0) - C_a$, where $\partial_tG_a + \mathcal L_0G_a - (1-\rho^2)\nu^2\,\partial_yu\,\partial_yG_a = 0$ and $G_a(T) = g_a$.
- **Hessian**:
  $$
  \partial^2_{\omega_a\omega_b}\Psi = -E_{P^*}\Big[\int_0^T(1-\rho^2)\nu^2\,\partial_yG_a\,\partial_yG_b\,dt\Big],
  $$
  minus the covariance of the **unhedgeable** parts of the payoffs — the exact curvature that B's unit Sinkhorn step misses. `DualHJBSolver` uses Levenberg–Marquardt damping with an Armijo line search and converges in 7–19 iterations to ~1–3 bp of implied vol.

---

## 4. Numerical engine (`msb/pde/grid.py` & `msb/pde/hjb.py`)

* **Grid (`SABRGrid`).** Uniform grid in $(x, y) = (\ln S, \ln a)$, 161 × 48 by default, shifted so $(S_0, a_0)$ is an exact node. Time stepping is Crank–Nicolson with 4 Rannacher (implicit-Euler) start-up steps. Sparse LU factorisations of $\mathcal L_0$ are cached.
* **Exact discrete adjoint.** `forward()` is the exact transpose of `backward()`, so for any payoff $\sum q_T\,g$ equals the backward value of $g$ at $(x_0, y_0)$ to machine precision.
* **Boundaries.** Dirichlet in $x$ (exact for calls). Degenerate in $y$ (zero $y$-diffusion and one-sided derivatives at the edges) to prevent artificial vol boundary layers.
* **Bounded control (`martingale_projection`).** Restricting the log-vol drift to $|b| \le b_{\max} = 0.9\,\Delta y/\Delta t$ produces a Lipschitz Huber Hamiltonian, making the explicit HJB step unconditionally CFL-stable while preserving the exact martingale property and exact discrete gradient.

---

## 5. Which one to use

| | Martingale property | Fits | Convergence | Cost / iter | Path-dependent & $N>1$ |
| :---: | :--- | :--- | :--- | :---: | :---: |
| **A** | Exact, continuous time | Finitely many calls | Quadratic (Newton) | ~2.5 s | No ($N=1$ European PDE) |
| **B** | Exact, continuous time | Full terminal density | Linear (Sinkhorn) | ~0.2 s | No ($N=1$ European PDE) |
| **C** | At stored dates $t_i$ only | Full densities $\mu_1,\dots,\mu_N$ | Fast on coarse dates | ~10 ms | **Yes** (reweighted paths) |

* **For market calibration to quoted calls ($N=1$), use A (`DualHJBSolver`).**
* **B (`PicardSinkhornPDESolver`)** is the theoretical continuous-time bridge between C and A.
* **C (`MartingaleSinkhornMCSolver`)** is the tool for multi-maturity ($N \ge 1$) and path-dependent payoffs, provided `ess_ratio` stays healthy.

---

## 6. Parametric Stochastic Volatility Baselines (`SABR`, `HESTON`, `BERGOMI`, `RBERGOMI`)

Following the perspective of Pierre Henry-Labordère (2019) and Julien Guyon's SPX studies, the fundamental tension in vanilla option modelling lies between **parametric stochastic volatility models** and **non-parametric Martingale Schrödinger Bridges**:

* **Parametric models** enforce the martingale condition by their stochastic differential equation, optimising a low-dimensional vector $\theta$ via Vega-weighted least squares (`scipy.optimize.least_squares`):
  - **`SABRCalibrator`** (`msb/solvers/sabr_calibrator.py`): fits $\theta = (a_0, \nu, \rho)$ with a Hagan (2002) warm-start followed by exact 2D `SABRGrid` PDE refinement (eliminating Hagan wing approximations).
  - **`HestonCalibrator`** (`msb/solvers/heston_calibrator.py`): fits $\theta = (v_0, \kappa, \theta_{\text{var}}, \xi, \rho)$ using the branch-cut-free *Little Heston Trap* characteristic function (Albrecher et al., 2007) and the exact Fang–Oosterlee (2008) Fourier-cosine (`COS`) expansion.
  - **`BergomiCalibrator`** (`msb/solvers/bergomi_calibrator.py`): fits the 1-factor Markovian Bergomi model $\theta = (\xi_0, \eta, k, \rho)$ ($V_t = \xi_0 \mathcal E(\eta X_t)$) using exact Ornstein–Uhlenbeck transitions and antithetic Common Random Numbers (CRN).
  - **`RoughBergomiCalibrator`** (`msb/solvers/bergomi_calibrator.py`): fits Bayer, Friz & Gatheral's (2016) rough volatility model $\theta = (\xi_0, \eta, H, \rho)$ ($H \in (0, \tfrac12)$) using exact Cholesky factorisation of the joint Volterra covariance matrix $(\widetilde W^H, \Delta B)$ and antithetic CRN.

* **Structural comparison across synthetic regimes** (`scripts/run_models_vs_msb.py`):
  1. On smooth, unimodal smiles close to a diffusion manifold (*1. Vol Shift*, *5. SPX SVI*), Heston and Rough Bergomi capture much of the skew/curvature with exact (or MC-accurate) martingale preservation, leaving only a small residual error — which also makes them **ideal priors $P^0$** for MSB-C (yielding minimal $\mathrm{KL}(P^*\|P^0)$ and high `ess_ratio`, tested via `--study-priors`).
  2. On multi-regime or event-driven marginals (*2. Crash Skew*, *3. Student-t Fat Tails*, *4. Bimodal Binary Event*), finite-dimensional diffusions hit a hard structural error floor (tens to hundreds of bps in IV), whereas **MSB-A (`DualHJBSolver`)** simultaneously satisfies the continuous-time martingale constraint and reprices the smile within ~1–3 bp.

---

## 7. Reference MSB benchmark (`python scripts/run_comparison.py --configs 1 2 3 4 --no-show`)

Prior: `SABRParams(S0=100.0, a0=0.18, nu=0.35, rho=-0.30, T=0.50)`. Evaluation strikes: 16 strikes in `[80, 122]`.

| Target | Algo | Iter | L1 density | Martingale err | Max \|IV err\| | ESS |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| 1. Vol shift 24% | C | 25 | 0.0044 | ~1e-15 | ~33.5 bp | 76.0% |
| | A | 12 | 0.0037 | 1.6e-05 | **1.2 bp** | – |
| | B | 150 | **0.0014** | 1.6e-05 | 4.1 bp | – |
| 2. Crash skew | C | 25 | 0.0075 | ~1e-16 | ~74.3 bp | 61.6% |
| | A | 14 | 0.0065 | 1.6e-05 | **1.3 bp** | – |
| | B | 150 | 0.0146 | 1.7e-05 | 162 bp | – |
| 3. Fat tails | C | 25 | 0.0335 | ~1e-15 | ~678 bp | 89.8% |
| | A | 19 | 0.0599 | 1.5e-05 | **2.7 bp** | – |
| | B | 150 | 0.0679 | 1.3e-05 | 495 bp | – |
| 4. Bimodal | C | 25 | **0.0002** | ~1e-10 | ~62.1 bp | 74.5% |
| | A | 7 | 0.0347 | 1.0e-05 | **3.2 bp** | – |
| | B | 150 | 0.1086 | 9.8e-06 | 82.3 bp | – |
