# Experiment plan — MSB calibration on synthetic data and real S&P 500 options

Status: E1–E3 run on 2026-12-07 (see §6). Tick boxes as experiments are done; add your own at the end.

**Reference papers**
- [HL19] P. Henry-Labordère (2019), *From (Martingale) Schrödinger Bridges to a new class of Stochastic Volatility Models*, arXiv:1904.04554.
- [Guy22] J. Guyon (2025), *Dispersion-Constrained Martingale Schrödinger Bridges: Joint Entropic Calibration of Stochastic Volatility Models to S&P 500 and VIX Smiles*, SIAM J. Financial Math. 16(3), 834–874 (SSRN 4165057).

Notation and metrics are explained in [METRICS_GLOSSARY.md](METRICS_GLOSSARY.md).

## 0. Questions we want to answer

1. **Fit.** Can the two-maturity calibrator (`optimizer_2marginals.py`) reprice real SPX smiles at two expiries to within the bid-ask spread, and how much entropy (KL) does that cost?
2. **What the joint law adds.** Two marginals do not determine the joint law of $(S_{T_1}, S_{T_2})$. MSB picks one, the closest to the prior. How different are forward-start and other path-dependent prices across priors and algorithms?
3. **Robustness.** How sensitive are the results to the prior (SABR parameters), the grid, the strike range, quote noise, and the fit tolerance?
4. **Method comparison.** For the same data, how do A2 (PDE, continuous-time martingale) and C (Monte Carlo, martingale at the dates only) compare on fit, speed and exotic prices?

## 1. Synthetic data (ground truth known)

Synthetic targets must come from a **martingale model**. That way the two marginals are automatically in convex order, i.e. free of calendar arbitrage. `tests_2marginals.py` already does this for three models.

| Generator | Why | Status |
|---|---|---|
| Lognormal term structure (22% → 25%) | smooth sanity case | in `tests_2marginals.py` |
| Merton jumps (crash skew) | skew that flattens with maturity | in `tests_2marginals.py` |
| Regime mixture (14% / 32%) | symmetric smile, persistent | in `tests_2marginals.py` |
| Prior itself (SABR, same params) | identity test: KL must be 0 | checked once, should be automated |
| SABR with *other* parameters | prior misspecification with a known answer | to do |
| Heston (Lewis formula, `synth-heston`) | realistic equity smile, true forward-start known | done (E2) |
| Bates (Heston + jumps) | jumps on top of stochastic vol | to do |
| Local vol (Dupire) from a smooth surface | a different joint law with the same marginals | to do |

**Noise layer**, applied on top of any generator to mimic real quotes:
- a bid-ask spread in vol, e.g. 0.5–3 vol points, wider in the wings;
- a discrete strike grid (5-point SPX spacing) and missing deep wings;
- optional deliberate arbitrage (a calendar or butterfly violation), to test the data checks.

**Why synthetic first:** the true joint law is known, so forward-start prices can be compared with the truth. That is impossible with market data.

## 2. Real data: SPX options

### 2.1 Sources (check access and licence before relying on one)

| Source | History | Cost | Notes |
|---|---|---|---|
| WRDS / OptionMetrics IvyDB US | yes, end of day | academic licence | standard in research; SPX is in the index options table (check the secid in WRDS) |
| Cboe DataShop | yes, end of day / intraday | paid | official exchange data |
| ThetaData, Databento, Polygon | yes | paid API | check SPX index-option coverage |
| `yfinance` (`^SPX` chain) | **no**, today's snapshot only | free | fine for prototyping the pipeline; data quality not guaranteed |

**Contract choice:** SPX options are European and cash-settled, which matches the model's European calls.
- Do not mix contract types: standard monthlies (AM-settled, third Friday) and SPXW (PM-settled weeklies/dailies) have different settlement times.
- Start with two **standard monthly** expiries, about 1 month and 3 months out. Skip expiries under 7 days.

### 2.2 Raw schema to store (one CSV or parquet per quote date)

```text
quote_date, expiry, settlement(AM/PM), type(C/P), strike, bid, ask, volume, open_interest, underlying_price
```

### 2.3 Cleaning pipeline (implemented in `marketdata/market_data.py`, `spx_dataset`)

1. **Mid prices.** Use $(bid+ask)/2$. Drop zero bids, crossed or locked quotes, and quotes whose relative spread exceeds X% (a parameter).
2. **Forward and discount per expiry, from put–call parity.** Regress $C - P = D\,(F - K)$ on near-ATM strikes. The intercept and slope give the discount factor $D$ and the forward $F$, which removes the need to estimate rates and dividends separately.
3. **Normalise to the model's units** (zero rates, $S_0 = 100$):
   $c = 100\,C/(D F)$, $k = 100\,K/F$.
   This assumes deterministic rates and dividends, under which $S_t/F(0,t)$ is a martingale. State this assumption in the write-up.
4. **Use out-of-the-money quotes only.** Puts below the forward, calls above it, with puts converted to calls via $c = p + (100 - k)$. OTM quotes are the liquid side.
5. **Static arbitrage checks**, per expiry and across expiries:
   - per expiry, call prices decrease in $k$ and are convex in $k$;
   - across expiries, $c_{T_2}(k) \ge c_{T_1}(k)$, checked by `check_calendar_arbitrage`.
   Log every quote dropped and the reason.
6. **Time to expiry.** Use calendar days / 365 at the settlement time (AM vs PM). Write down the convention used.

### 2.4 Prior choice

The prior $P^0$ is SABR $(a_0, \nu, \rho)$. Candidates, from simplest to best:
- (a) a fixed generic prior: $a_0$ = ATM vol, $\nu = 0.5$, $\rho = -0.7$;
- (b) a SABR fit to the short expiry (Hagan's formula, least squares on vols);
- (c) a SABR fit to both expiries jointly.

MSB then corrects whatever the prior misses. The KL tells you how far it had to move the prior.

### 2.5 Bid-ask handling

Requiring an exact fit to the mids over-fits: the last basis point of vol is very expensive in KL, as `optimizer_2marginals.py` shows on synthetic data. Two options:
- **Simple:** stop when every model price is inside its bid-ask spread (implemented as a tolerance check).
- **Principled:** replace equality constraints with interval constraints $bid \le E[g] \le ask$. In the dual this adds a penalty $-\sum_a |\omega_a|\,\text{halfspread}_a$, so $\Psi$ stays concave but becomes non-smooth. It needs a proximal or smoothed Newton step. This is a method extension to write.

## 3. Metrics (record for every run)

**Fit**
- max and RMS |IV error| per expiry, in bp of vol, vega-weighted;
- the share of options priced inside their bid-ask spread.

**Martingale**
- $|E[S_{T_i}] - S_0|$;
- for C, the conditional martingale error between dates.

**Entropy**
- the dual value $\Psi$ = KL$(P^*|P^0)$.

**Exotics**, which are the point of having two marginals:
- forward-start call $(S_{T_2}/S_{T_1} - k)^+$;
- the forward-implied vol between $T_1$ and $T_2$;
- for C, a barrier or Asian option.

**Cost and stability**
- wall time, Newton iterations, and whether the run converged;
- how much the calibrated parameters move from one quote date to the next.

## 4. Experiment TODO list

IDs: S = synthetic, R = real data, M = method or engineering.

### Synthetic
- [ ] **S1.** Automate the identity test: prior marginals in, expect KL = 0 and zero iterations.
- [x] **S2.** Run the 3 existing configs (`tests_2marginals.py`) and record the fit, KL and time tables.
- [ ] **S3.** Accuracy versus entropy: sweep `iv_tol` from 0.5 to 20 bp and plot KL against the error.
- [ ] **S4.** Strike coverage: 5 / 11 / 21 / 41 strikes per expiry, and wing cut-offs (quantiles 1–99% versus 10–90%).
- [ ] **S5.** Noise: add bid-ask noise (S5a) and missing wings (S5b), and fit with the "inside the spread" stop.
- [ ] **S6.** Prior misspecification: generate from SABR(ν=0.6, ρ=−0.7) and calibrate from the default prior.
- [x] **S7.** Heston/Bates generator: compare MSB forward-start prices with the true model's.
- [ ] **S8.** Same marginals, different joint laws (local vol versus Heston): how far apart are MSB's exotic prices?
- [ ] **S9.** Grid convergence: nx, ny, nt ×2 and the effect on prices and KL. Also test the vol-drift bound `b_max`.
- [ ] **S10.** Feed a deliberate calendar-arbitrage target and check that the warning fires and what the calibrator does.

### Real SPX data
- [ ] **R1.** SPX loader in `marketdata/market_data.py`: load, clean, parity forward/discount, normalise — done. Still missing: per-expiry butterfly checks and a log of dropped quotes (calendar check runs in the calibrator).
- [x] **R2.** Prototype on a `yfinance` snapshot (one date, two monthly expiries).
- [ ] **R3.** Get historical data (WRDS/OptionMetrics or another source) and choose the dates, e.g. calm vs stressed: a quiet 2017 day, March 2020, 2022.
- [ ] **R4.** Prior fit: options (a), (b) and (c) from §2.4, compared on KL and fit.
- [ ] **R5.** Calibrate the two-expiry smile on each date and report the fit inside the spread, the KL and the time.
- [x] **R6.** Forward-start smile implied by MSB versus the forward variance implied by the two expiries.
- [ ] **R7.** Stability: calibrate on consecutive days and track the KL and the forward-start prices over time.
- [x] **R8.** A2 versus C on the same real data, comparing exotics.

### Method / engineering
- [x] **M1.** A forward-start pricer under P*: a backward solve from $T_2$ to $T_1$ for each $S_{T_1}$ node, then integrate against the law at $T_1$.
- [ ] **M2.** Bid-ask interval constraints in the dual (§2.5).
- [ ] **M3.** Vega-weighted stopping and diagnostics.
- [ ] **M4.** A SABR prior fit (Hagan formula) as a module `prior_fit.py`.
- [ ] **M5.** Speed: reuse the Hessian across Newton steps, and use a coarser grid for the first iterations.
- [ ] **M6.** Save each run (inputs, ω, diagnostics) to `results/` as JSON so it can be reproduced.
- [ ] **M7.** Fix C's `recompute_global_weights` for N ≥ 2: it rebuilds weights from h clipped to |h| ≤ 0.5 (and interpolated with fill 0), while the incremental updates used the unclipped dh. Once h saturates the two disagree and ESS drops to ~1%. Either clip dh before updating the weights, or drop the periodic recompute.

- [ ] **M8.** Add the best-iterate safeguard of `TwoMarginalCalibrator.calibrate` to `DualHJBCalibrator` (A at T1 on `synth-regime` overshot and ended at ~1000 bp before the fix).
- [ ] **M9.** B does not converge in 150 Picard iterations on strong smiles (41 bp regime, 64 bp Heston, 800 bp SPX): add acceleration (Anderson) or switch its M-step to Newton.
- [ ] **E4.** Prior sensitivity of the forward smile: rerun E2 with a SABR prior fitted to T1 (M4); on `synth-heston` the MSB forward smile is too low on the downside (23.0 vs 24.3 % at k = 90) and too high on the upside (20.8 vs 18.0 % at k = 110), because the prior has ρ = −0.3 instead of −0.7.
- [ ] **E5.** Stop A2 when every model vol is inside the bid-ask (§2.5) and compare KL with the 2 bp stop on SPX.

### Your experiments
- [ ] 

## 5. Folder layout

See the project [README](../README.md). Data snapshots go in `data/spx/`, experiment outputs in `experiments/results/`.

## 6. Experiments run (2026-12-07)

Code: `experiments/run_experiments.py`; full write-up with tables, figures and interpretation: `experiments/Experiments.ipynb`;
raw tables: `experiments/results/REPORT.md` and `*.csv`. Datasets: `synth-term`, `synth-merton`, `synth-regime`, `synth-heston`,
`spx` (Yahoo snapshot, expiries 2027-03-19 and 2027-05-21, 447 OTM quotes).

| Exp. | Question | Main result |
|---|---|---|
| **E1** | Which optimizer? A, B, C (one maturity); A2, C (two) | A ≤ 1 bp and A2 ≤ 3.2 bp everywhere (30 s – 5 min). B fails on strong smiles (up to 800 bp on SPX). C takes ~1 s but stays at 17–195 bp. |
| **E2** | MSB vs Black-Scholes, Heston, Bergomi 1F | MSB reprices calibrated vanillas to ≤ 3.2 bp and puts 89 % / 87 % of SPX quotes inside the bid-ask (Bergomi 82 / 55 %, Heston 24 / 42 %). Out of sample it is not always best (Heston wins on `synth-regime`, Bergomi at T1 on SPX). Forward ATM vol on SPX ranges 16.1–18.3 % across models that fit the same vanillas. |
| **E3** | Joint two-maturity MSB vs the one-maturity MSB applied twice | Joint fits both maturities (≤ 3.2 bp). A(T2) alone misses T1 by 178–246 bp; the two calibrations glued together miss T2 by 43–234 bp and cost up to 3× the KL. |
