# Obstacles numériques rencontrés et solutions apportées

Le passage de la formulation duale du MSB à des solveurs stables a mis en évidence plusieurs difficultés
numériques concrètes. Elles concernent :
- les solveurs EDP : A (dual + HJB), B (Picard) et A2 (deux maturités) ;
- l'extension de C à deux dates ;
- la valorisation sous $P^*$ ;
- les modèles de comparaison ;
- les données réelles SPX.

Les solveurs ont été testés sur cinq régimes : structure par terme, sauts de Merton, mélange de régimes,
Heston, et options SPX réelles. Les obstacles et les remèdes sont les suivants.

## A. Solveurs EDP (algorithmes A, A2, B)

**1. Instabilité du terme quadratique de l'équation HJB.**
L'équation de la valeur
$\partial_t u + L^0 u - \tfrac12 (1-\rho^2)\nu^2 (\partial_y u)^2 = 0$
contient un terme non linéaire, traité de façon explicite. Il agit comme une advection en $y$ de vitesse
$b = -(1-\rho^2)\nu^2\,\partial_y u$. Quand les poids $\omega$ deviennent grands, $|b|$ dépasse la borne
CFL $\Delta y/\Delta t$. Le schéma explose alors : valeurs $+\infty$ ou NaN pendant la recherche linéaire,
et pas de Newton rejetés en série.

*Remède :*
- Borner le contrôle, $|b| \le b_{\max} = 0{,}9\,\Delta y/\Delta t$. L'hamiltonien devient une fonction de Huber
  $H(p) = \inf_{|b|\le b_{\max}} \big[b\,p + b^2/(2c)\big]$, avec $c = (1-\rho^2)\nu^2$.
  Il vaut $-\tfrac12 c\,p^2$ là où la borne est inactive (le cas ordinaire) et devient linéaire au-delà.
- Avec cette borne, le schéma est stable par construction.
- La borne n'est active que pour un drift de log-vol supérieur à environ $10\,\text{an}^{-1}$.
  Le hessien du dual n'est accumulé que sur les nœuds où la borne est inactive.
- Garde-fou supplémentaire : tout état non fini est rejeté par la recherche linéaire.

**2. Couche limite artificielle au bord en volatilité.**
Avec des conditions de Dirichlet en $y = \ln a$, une couche limite se forme près de $a_{\min}$ et $a_{\max}$.
Le gradient $\partial_y u$ y devient très grand, ce qui active la borne CFL en permanence et bloque Newton.

*Remède :* remplacer ces conditions par des bords dégénérés en $y$ : aucune valeur n'est imposée au bord,
l'équation y est appliquée elle-même. Les bords de Dirichlet sont conservés en
$x = \ln S$ : la valeur d'un call y est connue.

**3. Gradient et hessien du dual : exactitude discrète.**
Un gradient approché, par différences finies ou par un adjoint continu discrétisé à part, ne suffit pas.
Les dernières itérations de Newton visent des erreurs de l'ordre du bp de vol, et un gradient inexact
dégrade la convergence quadratique.

*Remède :*
- La passe avant (loi de $(S,a)$ sous $P^*$) est construite comme la **transposée exacte** de la passe
  rétrograde : mêmes opérateurs, mêmes factorisations LU, systèmes résolus en `trans="T"`.
- Le gradient $\partial_\omega \Psi = C^{\text{mod}} - C^{\text{cible}}$ est ainsi exact à la précision machine :
  il vaut $4\cdot 10^{-14}$ au test d'identité.
- Il concorde avec les différences finies à 6 chiffres près, et le hessien
  $-E\!\int c\,\partial_y G_a\,\partial_y G_b\,dt$ à environ 2 %.
- Toutes les colonnes $G_a$ sont propagées dans **une seule** passe rétrograde batchée.
- Les factorisations LU sont mises en cache par couple $(\theta, \Delta t)$.

**4. Choix de l'optimiseur externe.**
Un premier essai en BFGS s'est montré lent et fragile : l'approximation du hessien est mauvaise dans
les directions peu couvrables. Le dual est concave mais très mal conditionné, car les options proches
de la monnaie sont presque colinéaires.

*Remède :*
- Newton avec le **hessien exact**, amorti à la Levenberg-Marquardt :
  $(M + \lambda\,\mathrm{diag}\,M)\,\delta = \nabla\Psi$.
- Recherche linéaire d'Armijo.
- $\lambda$ est divisé par 3 après un pas accepté et multiplié par 10 après un rejet.

**5. Dépassement de l'optimum quand la cible est presque inatteignable.**
Sur le mélange de régimes, l'algorithme A2 atteint 5 bp à l'itération 12, puis l'erreur remonte à
1 200 bp, et la recherche linéaire échoue ensuite à chaque itération.

Explication probable : la vol y est tirée à $t=0$, une loi que le prior SABR ne peut approcher qu'avec un drift de vol
énorme dès le départ. Avec le contrôle borné, la cible est à la limite de l'atteignable. Dans la partie
linéaire de l'hamiltonien de Huber, le dual continue d'augmenter (le pas passe le test d'Armijo) alors
que les prix s'éloignent de la cible.

*Remède :*
- `calibrate()` conserve le **meilleur itéré**, au sens de l'erreur de vol maximale, et le restaure à la fin.
- La boucle s'arrête quand $\lambda > 10^8$, c'est-à-dire quand la recherche linéaire stagne.
- Résultat : 3,2 / 2,9 bp au lieu de 1 198 / 1 443 bp.
- Le même garde-fou est utilisé pour la calibration à une seule maturité de l'expérience E3.

**6. Coût entropique de la précision.**
Forcer l'erreur sous 1 bp fait passer la KL de 2,69 à 7,6 sur la structure par terme, et fait osciller
les erreurs. Le dernier point de base « coûte » une déformation du prior sans intérêt économique : il est
bien en dessous du bid-ask.

*Remède :* tolérance d'arrêt par défaut fixée à 2 bp de vol sur toutes les options. Un arrêt
« dans le bid-ask » est prévu pour les données réelles.

**7. Deux maturités : un payoff intermédiaire dans la grille de temps.**
Les calls de $T_1$ apparaissent au milieu de la passe rétrograde. Le schéma de Crank-Nicolson, non
amorti, propage alors les oscillations dues au coude du payoff $(S-K)^+$.

*Remède :*
- Un saut $u(T_1^-) = u(T_1^+) + \sum_a \omega_a g_a$ est appliqué au nœud de $T_1$.
- Des **pas de Rannacher** (Euler implicite, $\theta = 1$) sont faits juste avant chaque nœud de maturité,
  pas seulement en $T$.
- Chaque segment $[T_{i-1}, T_i]$ reçoit un nombre de pas proportionnel à sa longueur (au moins 2), pour
  que chaque maturité tombe exactement sur un nœud.
- Le hessien couplé entre maturités reste calculé en une passe : une option de $T_1$ vaut 0 sur
  $(T_1, T_2]$ puis reçoit son payoff au saut.

**8. Algorithme B : divergence puis convergence lente de l'itération de Picard.**
Telle qu'écrite, l'itération de Picard diverge pour deux raisons :
- le potentiel $f$ explose dans les queues, où la masse est quasi nulle et $\ln(p/\mu)$ n'est pas défini ;
- la sur-relaxation ($\kappa > 1$) amplifie les oscillations.

*Remède :*
- $f$ est gelé hors de la zone qui porte de la masse (seuil relatif $10^{-5}$), avec un masque de
  couverture associé.
- L'étape martingale est résolue **exactement par HJB**, ce qui est le mode par défaut.
- L'étape de calibration est protégée par des demi-pas.

*Limite restante :* la convergence reste linéaire, car la couverture annule à chaque pas la partie
couvrable de l'inclinaison. En 150 itérations, B atteint 3 bp sur des smiles doux mais seulement 41 bp
(régimes), 64 bp (Heston) et 800 bp (SPX). Ce point est noté comme TODO M9.

## B. Algorithme C (Monte-Carlo) à deux maturités

**9. Recalcul global des poids incohérent avec les mises à jour incrémentales.**
À deux dates, les poids s'effondrent : l'ESS tombe à environ 1 % et l'erreur martingale à 2–31.
Une trace pas à pas montre pourtant une convergence régulière tant que le recalcul périodique
(`recompute_global_weights`, toutes les 5 itérations et dans `finalize`) n'intervient pas.

Pourquoi :
- les mises à jour incrémentales appliquent l'incrément $\delta h$ **non borné** ;
- le recalcul reconstruit les poids à partir de $h$ **tronqué** à $|h| \le 0{,}5$, interpolé avec une
  valeur nulle hors de la grille.

Dès que $h$ sature, vers l'itération 6, les deux versions divergent. À chaque recalcul, les poids sautent
(ESS de 44 % à 1 %).

*Remède dans le banc d'essai :* le recalcul périodique est désactivé (`recompute_every` très grand).
Le correctif dans C lui-même est laissé en TODO M7 : borner $\delta h$ avant la mise à jour des poids, ou
supprimer le recalcul. C reste rapide (~1 s à une maturité) mais limité à 17–195 bp. Le lissage par noyau
et le bruit Monte-Carlo en sont la cause, et la martingale n'est imposée qu'aux dates.

## C. Valorisation sous $P^*$ et modèles de comparaison

**10. Options forward-start sur la grille EDP.**
Le prix $E[(S_{T_2}/S_{T_1} - k)^+]$ dépend de la loi **jointe** de $(S_{T_1}, S_{T_2})$, alors que la passe
avant ne donne que les lois marginales. Le payoff dépend en plus de $S_{T_1}$, qui n'est pas une variable
d'état à $T_2$.

*Remède :*
- Pour chaque nœud spot $s_j$, on propage $(S_{T_2} - k\,s_j)^+$ de $T_2$ à $T_1$ sous le drift calibré.
  Toutes les colonnes partent en **une seule** passe batchée.
- On lit la valeur au nœud $(s_j, a)$, on la divise par $s_j$ (homogénéité), puis on intègre contre la loi
  de $(S_{T_1}, a_{T_1})$.
- Deux optimisations : un arrêt anticipé de la passe au nœud de $T_1$, et ne garder que les nœuds qui
  portent de la masse. Le temps passe de 45 s à 16 s.
- Validation contre 200 000 chemins Monte-Carlo du prior : accord à 3 décimales
  (0,1061 / 0,0358 / 0,0069 contre 0,1061 / 0,0360 / 0,0070).

**11. Calibration bruitée du modèle de Bergomi par Monte-Carlo.**
Recalibrer un modèle par Monte-Carlo avec de nouveaux tirages à chaque évaluation rend la fonction
objectif bruitée. Les différences finies du jacobien sont alors inutilisables.

*Remède :*
- **Nombres aléatoires communs** (mêmes gaussiennes pour toutes les évaluations) et variables antithétiques.
- Simulation exacte du facteur d'Ornstein-Uhlenbeck.
- Correction martingale $S \leftarrow S \cdot S_0 / \overline{S}$.
- Résidus en prix divisés par le vega, ce qui évite d'inverser Black-Scholes à chaque évaluation.
- Le bruit résiduel, d'environ 10 bp à l'ATM avec 40 000 chemins, est signalé dans les résultats.

**12. Forward-start dans Heston sans Monte-Carlo.**
Simuler Heston (schéma d'Euler, variance tronquée) introduit un biais de discrétisation sur les prix
forward-start.

*Remède :* exploiter l'homogénéité de Heston :
$E[(S_{T_2}/S_{T_1}-k)^+ \mid \mathcal F_{T_1}] = C^{\text{Heston}}(1, k, T_2-T_1;\, v_0 = v_{T_1})$.
- On intègre ce prix conditionnel, obtenu par la formule de Lewis, contre la loi **exacte** de $v_{T_1}$
  (khi-deux non centré), échantillonnée par 2 000 quantiles stratifiés.
- Accord avec 200 000 chemins Monte-Carlo à $10^{-4}$ près.

## D. Données réelles SPX

**13. Extrapolation du lissage pris pour une vérité.**
Les premiers résultats donnaient plus de 1 000 bp d'erreur hors échantillon pour **tous** les modèles.

Pourquoi : la bande hors échantillon était définie par les quantiles 2 %–98 % de la densité SVI. Les ailes
linéaires du SVI produisent une queue droite épaisse, si bien que la bande montait jusqu'à $k = 169$,
alors que le dernier strike coté est à $k = 116$. On comparait donc les modèles à une extrapolation sans
contenu de marché.

*Remède :* l'erreur hors échantillon SPX est mesurée sur les **cotations réelles** de la bande, et jamais
au-delà des strikes cotés. Elle est complétée par la part des vols modèle comprises dans le bid-ask.

**14. Lissage qui biaise les cibles.**
Le lissage SVI à 5 paramètres est à 21 bp des mids sur l'échéance courte, bien plus que le spread proche
de la monnaie. En calibrant la MSB sur les prix SVI, seules 20 à 40 % des cotations tombaient dans le
bid-ask, alors que le fit des cibles était parfait.

*Remède :*
- Les cibles des MSB sont les **prix mid du marché** aux strikes retenus.
- Le SVI ne sert plus qu'à fournir une densité aux algorithmes qui en ont besoin (B et C).
- Résultat : 89 % et 87 % des cotations dans le bid-ask.

**15. Normalisation et conventions de marché.**
Les taux et les dividendes sont inconnus, les règlements AM (mensuelles) et PM (SPXW) coexistent, et
certaines échéances mensuelles ne tombent pas le 3ᵉ vendredi (juin 2027 : jour férié de Juneteenth).

*Remède :*
- $D$ et $F$ sont estimés par régression de la parité $C - P = D(F-K)$ sur les 20 strikes les plus proches
  de la monnaie.
- Normalisation $k = 100K/F$, $c = 100\,C/(DF)$, qui donne une martingale sous la mesure forward.
- Seules les options hors de la monnaie sont gardées ; les puts sont convertis en calls par la parité.
- Une seule racine est utilisée par échéance (AM si disponible).
- La maturité est comptée en ACT/365 jusqu'à 9 h 30 ET le jour de l'échéance.
- Les instantanés sont mis en cache pour que les résultats restent reproductibles.

---

*Synthèse.* La plupart des obstacles viennent de trois sources :
1. le terme quadratique de l'équation HJB, maîtrisé par le contrôle borné (hamiltonien de Huber) et
   l'adjoint discret exact ;
2. des cibles à la limite de l'atteignable depuis le prior, gérées par le meilleur itéré, la tolérance à
   2 bp et le choix du prior ;
3. la qualité de la référence elle-même : extrapolation SVI, lissage contre mid, conventions SPX.
