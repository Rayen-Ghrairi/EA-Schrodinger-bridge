# Glossaire des notations et des métriques

Ce fichier explique les symboles et les métriques utilisés dans `experiments.py`, `results/REPORT.md`
et `EXPERIMENT_PLAN.md`. Les références de base sont :

- **[HL19]** P. Henry-Labordère (2019), *From (Martingale) Schrödinger Bridges to a new class of
  Stochastic Volatility Models*, arXiv:1904.04554.
- **[Guy22]** J. Guyon (2025), *Dispersion-Constrained Martingale Schrödinger Bridges: Joint Entropic
  Calibration of Stochastic Volatility Models to S&P 500 and VIX Smiles*, SIAM J. Financial Math. 16(3),
  834–874 (SSRN 4165057).

## 1. Notations du modèle

| Symbole | Signification |
|---|---|
| $S_t$ | prix du sous-jacent, **normalisé** : $S_0 = 100$, taux et dividendes nuls (on divise par le forward) |
| $a_t$, $y_t = \ln a_t$ | volatilité instantanée du prior SABR et son logarithme |
| $P^0$ | **prior** (mesure de référence) : ici SABR lognormal $dS = aS\,dW$, $da = \nu a\,dB$, $d\langle W,B\rangle = \rho\,dt$ |
| $a_0, \nu, \rho$ | vol initiale, vol de la vol (*vol-of-vol*), corrélation spot/vol du prior |
| $P^*$ | mesure **calibrée** : la plus proche de $P^0$ au sens de KL, qui reprice les options et garde $S$ martingale |
| $T_1, T_2$ | maturités des deux tranches d'options |
| $K$, $k$ | strike absolu, strike normalisé $k = 100\,K/F$ (ou relatif pour un forward-start, ex. $k = 1.0$ = ATM) |
| $F$, $D$ | forward et facteur d'actualisation de l'échéance, estimés par la parité call-put $C - P = D(F - K)$ |
| $C(K,T)$ | prix d'un call $E[(S_T - K)^+]$ |
| $\sigma_{imp}(K,T)$ | **vol implicite** : la vol à mettre dans Black-Scholes pour retrouver le prix $C(K,T)$ |
| $\omega_a$ | multiplicateur de Lagrange (« poids ») de l'option $a$ dans le dual |
| $\Delta_t$ | multiplicateur de la contrainte martingale = stratégie de couverture dynamique |
| $u(t,x,y)$ | fonction valeur de l'EDP HJB : $\partial_t u + L^0 u - \tfrac12(1-\rho^2)\nu^2(\partial_y u)^2 = 0$ |
| $b^*$ | drift ajouté au log-vol sous $P^*$ : $b^* = -(1-\rho^2)\nu^2\,\partial_y u$ — c'est la seule chose que la calibration change ([HL19] : la vol-of-vol du prior n'est pas modifiée) |
| $\Psi(\omega)$ | fonction duale $u(0) - \omega\cdot C^{mkt}$ ; à l'optimum $\Psi = \mathrm{KL}(P^*\,|\,P^0)$ |

## 2. Métriques de qualité d'ajustement

| Métrique | Définition | Lecture |
|---|---|---|
| **bp de vol** | 1 point de base = 0,01 % de vol. 20,00 % → 20,05 % = 5 bp | unité standard des erreurs de smile |
| **RMSE (bp)** | $\sqrt{\tfrac1n\sum_a(\sigma^{mod}_a - \sigma^{cible}_a)^2}\times 10^4$ | erreur moyenne quadratique : qualité globale |
| **Max (bp)** | $\max_a \lvert\sigma^{mod}_a - \sigma^{cible}_a\rvert\times 10^4$ | pire strike (souvent une aile) |
| **in / dans l'échantillon** | erreurs aux strikes utilisés pour calibrer (21 strikes, quantiles 5 %–95 %) | ce que l'optimiseur a vu |
| **oos / hors échantillon** | erreurs sur 41 strikes des quantiles 2 %–98 % (ailes incluses) | capacité à interpoler et extrapoler |
| **RMSE vs mid** (SPX) | erreur contre la vol implicite du milieu $(bid+ask)/2$ de **toutes** les cotations OTM | ajustement au marché réel, pas au lissage |
| **Dans le bid-ask** (SPX) | part des cotations où $\sigma^{bid} \le \sigma^{mod} \le \sigma^{ask}$ | le critère pratique : au-delà, l'erreur n'a plus de sens économique |
| **Vega** | $\partial C/\partial\sigma$. Diviser une erreur de prix par le vega donne ≈ une erreur de vol | pondération « vega-weighted » des moindres carrés |

## 3. Métriques propres aux MSB

| Métrique | Définition | Lecture |
|---|---|---|
| **KL** $(P^*\,|\,P^0)$ | entropie relative $E_{P^*}[\ln dP^*/dP^0]$ | « distance » au prior : combien la calibration a dû déformer le modèle. 0 = prior inchangé |
| **Erreur martingale** | $\lvert E[S_{T_i}] - S_0\rvert$ (A, A2, B) ; pour C : $\lvert E[S_{t_{i+1}} - S_{t_i}]\rvert$ pondéré | doit être ≈ 0 : sinon le modèle offre un arbitrage |
| **ESS** (C) | *effective sample size* $1/(M\sum_m w_m^2)$, en % du nombre de chemins $M$ | 100 % = poids uniformes ; < 5 % = quelques chemins portent tout, prix très bruités |
| **L1 marginale** | $\int \lvert p^{mod}(s) - p^{cible}(s)\rvert\,ds$ | écart entre densités (0 = identiques, 2 = disjointes) |
| **Itér.** | itérations de l'optimiseur externe (Newton pour A/A2, Picard pour B, Sinkhorn pour C) | coût |

## 4. Produits exotiques (pourquoi deux maturités)

| Métrique | Définition | Lecture |
|---|---|---|
| **Forward-start** | $E[(S_{T_2}/S_{T_1} - k)^+]$ | dépend de la loi **jointe** de $(S_{T_1}, S_{T_2})$, que les vanilles ne fixent pas |
| **Vol forward implicite** | vol Black-Scholes qui reprice le forward-start (spot 1, strike $k$, maturité $T_2 - T_1$) | « smile forward ». Des modèles qui repricent les **mêmes** vanilles donnent des vols forward **différentes** : c'est le risque de modèle |
| **Vol forward BS** | $\sqrt{(\sigma_2^2T_2 - \sigma_1^2T_1)/(T_2-T_1)}$ | ce que donne Black-Scholes : un smile forward plat |
| **Arbitrage calendaire** | $C(K,T_2) \ge C(K,T_1)$ pour tout $K$ (ordre convexe) | condition nécessaire pour qu'une martingale existe |

## 5. Modèles de comparaison

| Modèle | Dynamique | Paramètres |
|---|---|---|
| **Black-Scholes** | vol déterministe, une par maturité | $\sigma_1, \sigma_2$ (2) |
| **Heston** | $dv = \kappa(\theta - v)dt + \xi\sqrt v\,dZ$, $dS = S\sqrt v\,dW$ | $v_0$ (variance initiale), $\kappa$ (vitesse de retour), $\theta$ (variance long terme), $\xi$ (vol de la variance), $\rho$ (5) |
| **Bergomi 1 facteur** | variance forward $\xi_t^u = \xi_0^u\,e^{\omega e^{-k(u-t)}X_t - \frac12\omega^2 e^{-2k(u-t)}\mathrm{Var}X_t}$, $dX = -kX\,dt + dB$ | $\omega$ (vol-of-vol), $k$ (retour à la moyenne), $\rho$, et $\xi_0$ par maturité (3 + 2) |
| **MSB (A2)** | prior SABR + drift de vol $b^*$ calibré | un $\omega_a$ par option (42) — non paramétrique |
| **A ×2 (recollé)** | calibration MSB à une maturité faite séparément à $T_1$ et à $T_2$, drifts mis bout à bout | 21 + 21 |
