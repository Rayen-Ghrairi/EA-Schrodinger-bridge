# Martingale Schrödinger Bridges — four algorithms, one problem

This note explains the calibration algorithms in this repository, why each works and where each runs into trouble. It ties every result to the code.

| | File | Class | Solves |
|---|---|---|---|
| **A** | `msb/optimizer_A.py` | `DualHJBCalibrator` | dual on finitely many calls, Newton, PDE ($N=1$) |
| **A2** | `msb/optimizer_2marginals.py` | `TwoMarginalCalibrator` | dual on finitely many calls, Newton, PDE ($N\ge 1$) |
| **B** | `msb/optimizer_B.py` | `PicardSinkhornPDE` | alternating hedge / tilt (Sinkhorn), PDE |
| **C** | `msb/optimizer.py` | `MartingaleSinkhorn` | alternating hedge / tilt (Sinkhorn), Monte Carlo |
| **D** | `msb/optimizer_D.py` | `DualMCSolver` | **dual on finitely many calls, L-BFGS-B, Monte Carlo ($N\ge 1$)** |

`msb/msb_common.py` holds the SABR prior, the PDE engine shared by A and B, and the Black–Scholes utilities. `tests/tests_universal.py` runs all three on the same market targets. 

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
- $\partial_f D = 0$ ⇔ the law of $S_T$ is $\mu$;
- $\partial_\Delta D = 0$ ⇔ $S$ is a martingale.

In financial terms, $\Delta$ is a dynamic hedge. The optimal measure tilts the prior by a static payoff $f(S_T)$ and by a self-financing trading gain $\int\Delta\,dS$.

**All four algorithms maximise this one dual.** They differ in four ways:

| | how $f$ is parameterised | how $\Delta$ is found | optimiser | representation |
|---|---|---|---|---|
| **A / A2** | $f_i = \sum_a \omega_{i,a} (S_{T_i}-K_a)^+$ (finite) | exactly, for each $\omega$ (HJB) | Newton on $\omega$ | PDE, continuous time |
| **B** | any function of $S_T$ | Picard step (as written) or exact HJB | coordinate ascent (Sinkhorn) | PDE, continuous time |
| **C** | any function of each $S_{t_i}$ | Newton per $(s,a)$ cell | coordinate ascent (Sinkhorn) | Monte Carlo, dates $t_i$ only |
| **D** | $f_i = \sum_a \omega_{i,a} (S_{T_i}-K_a)^+$ (finite) | polynomial basis in $(\ln S, \ln a)$ | L-BFGS-B on $(\omega, \theta)$ | Monte Carlo, dates $t_i$ only |

**Gauge freedom.** Under any martingale measure,
$(f + \alpha + \beta(S_T - S_0),\ \Delta - \beta)$ defines the same $P$, because $\beta(S_T-S_0) = \int\beta\,dS$. So the potentials are not unique. Compare measures (densities, prices) across algorithms, never potentials: A's $f$ ranges over hundreds while B's stays near zero, and they describe the same measure.

---

## 1. Algorithm C — Sinkhorn martingale on Monte Carlo (`msb/optimizer.py`)

### Discretisation of the dual

Only the dates $t_0 < \dots < t_N$ are kept, and the hedge is piecewise constant: $\int\Delta\,dS \approx \sum_i h_i(S_{t_i}, a_{t_i})\,\Delta S_i$. The prior is replaced by $M$ equally weighted simulated paths. The calibrated measure is therefore a reweighting:

$$
w_m \;\propto\; \exp\Big(-\sum_{i} f_i(S^m_{t_{i+1}}) - \sum_i h_i(S^m_{t_i}, a^m_{t_i})\,\Delta S^m_i\Big).
$$

This is `recompute_global_weights`. Each paths-to-grid map uses a sparse Gaussian kernel, because a finite sample cannot condition on an exact continuous state.

### Block-coordinate ascent = alternating I-projections (IPFP)

Maximising $D$ over one block while holding the other fixed is a Bregman (I-)projection onto one constraint set. For linear constraints, cycling these projections converges to the joint I-projection (Csiszár's IPFP).

* **Marginal step** (`step_marginal_f`). With $h$ fixed, the exact maximiser is $f_i \leftarrow f_i + \ln(p_i/\mu_i)$, where $p_i$ is the current law of $S_{t_i}$ (the classical Sinkhorn update). The code damps it (×0.85), clips it to ±1, and estimates $p_i$ by a kernel density (`K_1d_list`).
* **Martingale step** (`step_martingale_h`), run backward in time. For each cell, $h$ solves the scalar concave problem
  $E_w[\Delta S_i\, e^{-h\Delta S_i}\mid\text{cell}] = 0$.
  The derivative of the left side is $-\mathrm{Var}$, so the Newton step is $h \mathrel{+}= \text{mean}/\text{var}$.
  - Cells are soft: `K_2d_list` is a separable Gaussian kernel in $(s,a)$, i.e. Nadaraya–Watson regression.
  - Thin cells (mass below $15/M$) are skipped.
  - At $i=0$ the state is deterministic, so $h_0$ is a single number.
* **Stabilisers.** Updates are applied in log space and clipped, a full recompute every 5 iterations removes drift from the incremental updates, and the potentials are bounded.

### Why it works, and its limits

* **ESS.** Whatever the data, the result is a reweighting of the prior's paths. $\mathrm{KL}(w|\text{uniform}) \approx \ln(M/\mathrm{ESS})$, so a target far from the prior collapses the effective sample size. The ESS column shows this: 76% for the vol shift, much lower for harder targets.
* **Only dates.** The martingale property holds only between the stored dates. **With one maturity ($N = 1$, as in the tests) the martingale constraint reduces to $E[S_T] = S_0$.** C therefore solves a much weaker problem than A and B, which enforce the martingale property at every instant.
* **Kernel bias.** The bandwidths `eps_s` and `eps_a` trade bias (too wide) against noise (too narrow).

---

## 2. Algorithm B — continuous-time Sinkhorn by PDE (`msb/optimizer_B.py`)

B is C's alternating scheme in continuous time, solved by PDE.

### (M) The martingale step, f frozen

Define $U(t,s,a) = E^0[\exp(-f(S_T) - \int_t^T\Delta\,dS)\mid S_t=s, a_t=a]$.

**PDE for U.** Write $\delta = s\Delta$, the hedge per unit of log-price. Then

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

$S$ is a $P$-martingale iff $\Delta = (\partial_s + \tfrac{\rho\nu}{s}\partial_a)\ln U$, i.e. $\delta = (\partial_x + \rho\nu e^{-y}\partial_y)\ln U$. The same $\Delta$ appears on both sides, so this is a **fixed point**, and B as written solves it by **Picard iteration**: compute $U$ with $\Delta^{(n-1)}$, then set $\Delta^{(n)}$ from $\ln U$.

**Why Picard converges fast at fixed f.** Put $u = -\ln U$. A short computation (the Hopf–Cole transform) turns the linear PDE into

$$
\partial_t u + \mathcal L_0 u - \tfrac12(1-\rho^2)\nu^2(\partial_yu)^2 \;-\; \tfrac12 a^2\big(\delta^{\text{old}} - \delta^{\text{new}}\big)^2 = 0 .
$$

The Picard error therefore enters only **quadratically**, so the iteration converges quadratically. Numerically, at fixed $f$ the conditional martingale error goes 2.55 → 0.25 → 0.012 → 0.0048, the last value being the grid's discretisation floor.

Its limit, with the last term at 0, is the **HJB equation of algorithm A with terminal condition $f$**. This identity is what `m_step="exact"` uses: it solves the fixed point directly instead of iterating Picard.

### (C) The calibration step, Δ frozen

The law of $S_T$ under $P$ is $e^{-f}\nu_\Delta/Z$, where $\nu_\Delta$ is the law of $S_T$ under $e^{-\int\Delta dS}P^0$. Setting $f = \ln(\nu_\Delta/\mu)$ makes the marginal exact. Since the current law is $e^{-f_{\text{old}}}\nu_\Delta/Z$, this is the same as

$$
f \leftarrow f + \ln\frac{p_{\text{current}}}{\mu}.
$$

The code computes $\nu_\Delta$ with the exact discrete adjoint of the backward scheme (§4).

### Why B converges slowly: the central lesson

(C) is a unit step $f \mathrel{+}= \ln(p/\mu)$. That step is exact only if $p$ reacts to $f$ with the full curvature ($\partial p/\partial f \approx -\mathrm{Cov}$).

But the next (M) step **hedges away** the part of $f(S_T)$ that is replicable by trading $S$. What survives is the unhedgeable, vol-driven part, so the real curvature is the much smaller unhedgeable covariance. Each B iteration therefore moves the measure by only that small fraction:
- $f$ grows almost linearly from one iteration to the next;
- the optimal $f$ is large (|f| in the hundreds here);
- convergence is linear at about 4% per iteration (L1 0.28 → 0.0014 in 150 iterations on the vol shift).

The more complete the market (large $|\rho|$, small $\nu$), the slower B gets. C has the same structure, but with $N=1$ its martingale step is almost empty, which is why it looks fast.

### What failed in the literal Picard version, and why (`m_step="picard"`)

This mode is kept for reference. It is fragile when coupled with (C):

1. **The potential amplifies tails and edges.** The term $+\tfrac12\delta^2a^2U$ makes $U$ grow exponentially wherever $\delta$ is large (wings, high vol).
2. **Dirichlet boundary layers.** At the $S$-edges $U$ is pinned while the interior grows, so $\ln U$ becomes steep there. That sends $\delta$ to its bound, and the saturated band spreads inward over the iterations.
3. **Tails of f.** Where both laws are about $10^{-30}$, $\ln(\nu/\mu)$ is numerical noise. A linear extrapolation of $f$ feeds back through $\delta(T) = -f'$, so the code freezes $f$ at a constant there and switches the hedge off.
4. **Over-relaxation ($\kappa>1$) diverges** at the first step, because before any hedge exists the curvature really is the full one.

The default `m_step="exact"` avoids 1–2 entirely: there is no potential term and only the vol gets a drift.

---

## 3. Algorithm A — dual HJB on finitely many calls (`msb/optimizer_A.py`)

### Idea

Only call prices are given, so $f$ is restricted to their span: $f = \sum_a\omega_a g_a$ with $g_a = (S_T-K_a)^+$. The dual is now finite-dimensional, which allows a proper Newton method. The martingale constraint is satisfied **exactly** inside, by construction of the control set.

### Inner level: the best martingale measure for a given ω

**Control set.** Write $dB = \rho\,dW + \sqrt{1-\rho^2}\,dZ$. A measure $P\sim P^0$ shifts $W$ and $Z$ by drifts.
- $S$ must stay driftless, which forces **zero drift on $W$**.
- Only $Z$ can be shifted, by some $\theta$, which adds $\nu\sqrt{1-\rho^2}\,\theta$ to the drift of $y$.
- The entropy cost is $\mathrm{KL} = \tfrac12E\int\theta^2dt$.

**Value function.**

$$
u(t,x,y) = \inf_\theta E\Big[\textstyle\sum_a\omega_a g_a(S_T) + \tfrac12\int_t^T\theta^2\Big]
$$

solves the HJB equation

$$
\partial_tu + \mathcal L_0u + \inf_\theta\big(\nu\sqrt{1-\rho^2}\,\theta\,\partial_yu + \tfrac12\theta^2\big) = \partial_tu + \mathcal L_0u - \tfrac12(1-\rho^2)\nu^2(\partial_yu)^2 = 0 .
$$

**Outputs.**
- The optimal extra drift of $y$ is $-(1-\rho^2)\nu^2\partial_yu$.
- $\Delta^* = -(\partial_xu + \rho\nu e^{-y}\partial_yu)/s$. This is the $W$-component of the full Hopf–Cole gradient, i.e. the multiplier that the martingale constraint cancels. It agrees with B's formula for $\Delta$.

### Outer level: Newton on the concave dual

$\Psi(\omega) = u_\omega(0,x_0,y_0) - \omega\cdot C_{\text{tgt}}$ is concave (an infimum of affine functions of $\omega$). By strong duality, $\max\Psi = \mathrm{KL}(P^*|P^0)$, so the `dual_value` diagnostic is that KL.

**Gradient.** By the envelope theorem, $\partial_{\omega_a}\Psi = E_{P^*}[g_a] - C_a = G_a(0) - C_a$, where
$\partial_tG_a + \mathcal L_0G_a - (1-\rho^2)\nu^2\,\partial_yu\,\partial_yG_a = 0$ and $G_a(T) = g_a$.

**Hessian.** Differentiating the $G_a$ equation in $\omega_b$, with $\partial u/\partial\omega_b = G_b$, gives

$$
\partial^2_{\omega_a\omega_b}\Psi = -E_{P^*}\Big[\int_0^T(1-\rho^2)\nu^2\,\partial_yG_a\,\partial_yG_b\,dt\Big],
$$

minus the covariance of the **unhedgeable** parts of the payoffs. This is exactly the curvature that B's unit Sinkhorn step gets wrong. A uses it, damped Levenberg–Marquardt style with an Armijo line search, and converges in 11–14 iterations to below 1 bp of implied vol.

### Checks done during implementation

* The discrete gradient is **exact**: $G_a$ is integrated with the exact linearisation of the discrete HJB step. A centred finite difference of $\Psi$ agrees to 6 digits.
* The Hessian formula matches finite differences to about 1%.
* Prices from the batched backward $G_a$ sweep (the algorithm as written) equal the adjoint-density prices to $10^{-13}$.

---

## 4. Algorithm D — dual Monte Carlo on finitely many calls (`msb/optimizer_D.py`)

### Idea (Guyon / Henry-Labordère)

Algorithm C suffers from a systematic downward smile bias because it matches a **kernel-smoothed** density ($K_{\varepsilon_s} * w \approx \mu$): adding kernel variance $\varepsilon_s^2$ forces the discrete path weights to shrink their own variance, depressing OTM option prices.

Algorithm D keeps the exact same Monte Carlo representation as C ($M$ simulated paths at dates $0 = t_0 < t_1 < \dots < t_N$, compatible with **any** prior $P^0$ such as SABR, Heston or Bergomi 1F), but switches to the **finite-call dual** of A / A2:

* **Static potentials:** $f_i(S_{t_{i+1}}) = \sum_a \omega_{i,a}\,g_{i,a}(S_{t_{i+1}})$ with normalised call payoffs $g_{i,a}(S) = (S - K_a)^+/S_0$ (zero kernel smoothing in the objective).
* **Dynamic hedge basis:** at $t_0$, $h_0$ is a scalar $\theta_0$; at each intermediate date $t_i$ ($i \ge 1$), $h_i(S_{t_i}, a_{t_i}; \theta_i)$ is parameterised on a standardised quadratic polynomial basis $[1, \tilde{x}, \tilde{y}, \tilde{x}^2-1, \tilde{x}\tilde{y}, \tilde{y}^2-1]$ in $(\ln S, \ln a)$.

### Unconstrained convex dual & exact gradient

Minimising the convex dual with tiny Tikhonov regularisation ($\lambda_{\text{reg}} = 10^{-8}$):

$$
J(\omega, \theta) = \ln\!\left(\frac{1}{M}\sum_{m=1}^M e^{-F_m(\omega,\theta)}\right) + \sum_{i,a} \omega_{i,a}\,\tilde{C}^{\text{tgt}}_{i,a} + \frac{\lambda_{\text{reg}}}{2}\left(\|\omega\|^2 + \|\theta\|^2\right),
$$

where $F_m = \sum_i \omega_i^\top g_i(S^m_{t_{i+1}}) + \sum_i h_i(S^m_{t_i}, a^m_{t_i}; \theta_i)\,\Delta S^m_i/S_0$, gives the exact Gibbs weights $w_m \propto e^{-F_m}$ and analytical gradients:

$$
\nabla_\omega J = \tilde{C}^{\text{tgt}} - \mathbb{E}_w[g] + \lambda_{\text{reg}}\,\omega, \qquad \nabla_\theta J = -\mathbb{E}_w[\phi \cdot \Delta S/S_0] + \lambda_{\text{reg}}\,\theta.
$$

Each `L-BFGS-B` step requires only two dense matrix-vector products, so multi-maturity calibration converges in seconds. At the optimum, $-J_{\text{unreg}}(\omega^*, \theta^*) = \mathrm{KL}(P^*|P^0)$.

### Pre-calibrated prior (`D*`) vs uncalibrated prior (`D`)

Because Monte Carlo reweighting cannot create paths in regions where $P^0$ has negligible mass, starting D from a generic SABR prior on extreme smiles (such as `spx` or `synth-heston`) lowers the ESS and degrades out-of-sample wings and forward-start prices. Running D on paths sampled from a **pre-calibrated stochastic volatility prior** (`Heston` or `Bergomi 1F`, denoted `MSB (D*)` in `experiments/Experiments.ipynb`) keeps the ESS high, minimises $\mathrm{KL}(P^*|P^0)$, and aligns out-of-sample and exotic prices with the continuous-time PDE reference `A2`.

---

## 5. Numerical engine (`msb/msb_common.py`)

* **Grid.** Uniform grid in $(x, y) = (\ln S, \ln a)$, 161 × 48, shifted so that $(S_0, a_0)$ is a node. Time stepping is Crank–Nicolson with 4 Rannacher (implicit-Euler) start-up steps. $\mathcal L_0$ is implicit, with sparse LU factorisations cached.
* **Exact discrete adjoint.** `forward()` is the transpose of `backward()`, so for any payoff $\sum q_T\,g$ equals the backward value of $g$ to machine precision. Densities and prices are therefore always consistent, and the prior matches Monte Carlo (ATM call 5.079 vs 5.092 ± MC noise).
* **Boundaries.** Dirichlet in $x$, exact for calls. In $y$ the PDE is solved without $y$-diffusion and with one-sided derivatives. A Dirichlet condition in $y$ created an artificial boundary layer that made $\partial_yu$ blow up.
* **Bounded control (Huber Hamiltonian).** The vol drift is restricted to $|b| \le b_{\max} = 0.9\,\Delta y/\Delta t$, which is about 10 per year in log-vol. The HJB then becomes
  $\partial_tu + \mathcal L_0u + \inf_{|b|\le b_{\max}}[b\,\partial_yu + b^2/2c] = 0$, which:
  - equals the quadratic Hamiltonian wherever the bound is inactive;
  - is Lipschitz, so the explicit scheme is stable by construction;
  - still defines an exact martingale measure (only the vol drifts), and A's gradient stays exact.
  The bound is active only in negligible-mass regions. Without it, the step size of B collapsed to 1/256 on the skew, fat-tail and bimodal targets.

---

## 6. Which one to use

| | Martingale property | Fits | Convergence | Cost per run | Path-dependent & $N>1$ |
|---|---|---|---|---|---|
| **A / A2** | exact, continuous time | finitely many calls (market data) | quadratic (Newton) | 30–280 s | `A2` handles $N>1$ & forward-start |
| **B** | exact, continuous time | the whole density | linear (Sinkhorn) | 30–75 s | no ($N=1$ only) |
| **C** | at the dates only ($N=1$: mean only) | the whole density (kernel-smoothed) | fast, but kernel bias | 0.6–70 s | **yes** (reweighted paths) |
| **D / D*** | at the dates only | finitely many calls (zero kernel bias) | quasi-Newton (`L-BFGS-B`) | **5–14 s** | **yes** (reweighted paths, any prior $P^0$) |

* **For highest accuracy up to 2 maturities, use A / A2.** It solves the continuous-time HJB PDE without Monte Carlo sampling error.
* **For multi-maturity ($N \ge 3$) or non-PDE priors (`Heston`, `Bergomi`, `rBergomi`), use D (ideally D* with a pre-calibrated prior).** It eliminates C's downward smile bias while keeping full Monte Carlo flexibility.
* **B** is the conceptual bridge: it is C in continuous time, and its fixed point is A's HJB.

---

## 7. The universal test (`tests/tests_universal.py`)

One file runs every algorithm through the same interface:

```text
iterate() · finalize() · get_induced_density(0) · compute_diagnostics() · price_payoff(fn) · target_marginals
```

`msb/optimizer.py` gained `iterate()` and `finalize()`, which reproduce the loop that `tests/tests_1martingale.py` used inline. Nothing else in that file changed. Payoffs are written as for `S_paths`, using `S[-1]` for $S_T$. The PDE solvers pass a `(2, n)` array of `[S0, S_T nodes]`, so the same lambda works for all three.

A single universal file is better than three edited copies: the market setup, the targets and the plots exist once, and adding an algorithm takes one entry in the `ALGORITHMS` registry.

```text
python tests/tests_universal.py                           # all algorithms, 4 targets, figure msb_universal_comparison.png
python tests/tests_universal.py --algos A C --configs 1 2
python tests/tests_universal.py --iters B=300 --no-show
```

**The "martingale error" column means different things**, each the honest measure for its method:
- **C:** $|E_w[S_T - S_0]|$, weighted.
- **A** and **B (exact):** $|E[S_T]-S_0|$ under a measure that is a martingale by construction, so this is pure discretisation error.
- **B (picard):** $\max_t E_P|E_P[S_T|\mathcal F_t] - S_t|$, a genuine conditional test.

`tests/tests_1martingale.py` is unchanged and still runs on its own.

## 8. Results (`python tests/tests_universal.py --no-show`)

Prior: SABR (S0 = 100, a0 = 18%, ν = 0.35, ρ = −0.3), T = 0.5. "Max |IV err|" is measured on the 16 plotted strikes, 80–122.

| Target | Algo | Iter | L1 density | Martingale err | Max \|IV err\| | ESS | Time |
|---|---|---|---|---|---|---|---|
| 1. Vol shift 24% | C | 25 | 0.0044 | 1.6e-15 | 33.5 bp | 76.0% | 0.2 s |
| | A | 12 | 0.0037 | 1.6e-05 | **1.2 bp** | – | 30 s |
| | B | 150 | **0.0014** | 1.6e-05 | 4.1 bp | – | 29 s |
| 2. Crash skew | C | 25 | 0.0075 | 2.1e-17 | 74.3 bp | 61.6% | 0.2 s |
| | A | 14 | 0.0065 | 1.6e-05 | **1.3 bp** | – | 36 s |
| | B | 150 | 0.0146 | 1.7e-05 | 162 bp | – | 32 s |
| 3. Fat tails | C | 25 | 0.0335 | 1.3e-15 | 678 bp | 89.8% | 0.2 s |
| | A | 19 | 0.0599 | 1.5e-05 | **2.7 bp** | – | 48 s |
| | B | 150 | 0.0679 | 1.3e-05 | 495 bp | – | 29 s |
| 4. Bimodal | C | 25 | **0.0002** | 9.5e-11 | 62.1 bp | 74.5% | 0.2 s |
| | A | 7 | 0.0347 | 1.0e-05 | **3.2 bp** | – | 17 s |
| | B | 150 | 0.1086 | 9.8e-06 | 82.3 bp | – | 29 s |

What the numbers say:

* **A reprices every smile to within about 3 bp of vol** in 7–19 Newton steps, on all four targets. Its density L1 can be larger (fat tails: 0.06) because A only constrains calls between the 3% and 97% quantiles. Outside that band the minimum-entropy density is not pinned down; in the fat-tail case it collapses below about 80.
* **A small density L1 does not mean a correct smile.** On the fat tails, C reaches L1 = 0.03 but is about 1.7 vol points low at the money and 6.8 points low at K = 80. It fits the peaked centre of the Student-t density but cannot fatten the tails, which would require up-weighting rare paths. Part of the gap is also kernel bias: C fits the *smoothed* density. On the bimodal target, C has the best L1 (0.0002) but still a 62 bp IV error, for the same reason.
* **B is accurate when the target is smooth and close to the prior** (vol shift: best L1, 4 bp). Elsewhere it is limited by its linear Sinkhorn rate and by the bounded vol-drift control. To fit the whole density down into the tails, the bimodal and fat-tail targets need vol dynamics more extreme than the bound allows. On the skew, L1 bottoms out near iteration 100 and then drifts back up, the usual sign of a nearly infeasible dual.
* **C's near-zero martingale error is misleading.** With one maturity it only enforces $E[S_T] = S_0$. A and B enforce the martingale property at every instant; their error of about $10^{-5}$ is grid discretisation.
