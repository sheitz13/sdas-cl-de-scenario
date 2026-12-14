# Sélection de capteurs : critères et méthodes — théorie

Ce document justifie **pourquoi** on choisit un capteur à retirer selon un
critère scalaire de la BCR (A-, I-, D-, E-optimalité), ce que garantit le
retrait glouton, et quelles sont les alternatives (oracle Monte-Carlo,
critères géométriques). Le retrait d'un capteur par la BCR par la définition
est détaillé dans [`theorie_retrait_capteurs.md`](theorie_retrait_capteurs.md) ;
le modèle et les équations sont dans [`Estimation_de_alpha.pdf`](Estimation_de_alpha.pdf)
(éq. numérotées comme dans le PDF) et [`probleme.md`](probleme.md).

---

## 1. Rappel : que mesure la BCR ?

Pour le modèle `X = H·alpha` avec bruit exponentiel d'espérance `(H alpha)_m`,
l'information de Fisher vaut (éq. (12) du PDF) :

```
I(alpha) = H^T W H,   W = diag(1 / h_r[m]^2),   h_r = H alpha_reel
```

et tout estimateur sans biais vérifie `Cov(alpha_hat) >= BCR = I(alpha)^-1`
(éq. (13)). Retirer le capteur `i`, c'est supprimer la ligne `h_i` de `H`,
soit le terme rang-1 `h_i h_i^T / h_r[i]^2` de `I` ; la BCR sans le capteur
est recalculée par la définition : `BCR_{-i} = (I - h_i h_i^T / h_r[i]^2)^-1`.

**Choisir le capteur à retirer = choisir le sous-ensemble de capteurs dont
la BCR résume le mieux la précision.** Mais une matrice P×P se résume de
plusieurs façons — d'où les critères d'optimalité ci-dessous.

## 2. Les quatre critères scalaires (tous à minimiser sur la BCR)

| Critère (code) | Formule | Nom classique | Ce qu'il privilégie |
| --- | --- | --- | --- |
| `h_r` | `trace(H BCR H^T)` | **I-optimalité** | précision de **prédiction** de `h_r` (hauteur d'eau) |
| `trace` | `trace(BCR)` | **A-optimalité** | EQM **moyenne** sur `alpha` (éq. (14)) |
| `det` | `log det(BCR)` | **D-optimalité** | **volume** de l'ellipsoïde de confiance `alpha_hat +- 2 sqrt(BCR)` |
| `lambda_max` | `lambda_max(BCR)` | **E-optimalité** | précision dans la **pire direction** (minimiser `lambda_max(BCR)` = maximiser `lambda_min(I)`) |

Remarques :

- `det` et `lambda_max` s'expriment sur `BCR` directement : comme
  `BCR = I^-1`, `det(BCR) = 1/det(I)` et `lambda_max(BCR) = 1/lambda_min(I)`,
  donc **minimiser** `log det(BCR)` ou `lambda_max(BCR)` revient à
  **maximiser** `det(I)` ou `lambda_min(I)`.
- Les critères ne coïncident pas en général : un capteur peut être crucial
  pour `alpha_1` et inutile pour `alpha_2`. La D-optimalité est le critère
  « le plus global » (toutes les directions pondérées), la E-optimalité le
  plus pessimiste.
- Coût : `trace` et `h_r` en O(M P^2) ; `det` et `lambda_max` demandent un
  `slogdet`/une décomposition spectrale de la BCR, en O(P^3) par capteur.

## 3. Pourquoi le glouton ? La sous-modularité de log det

Le problème exact — choisir le meilleur sous-ensemble de `k` capteurs parmi
`M` — est **NP-difficile** (c'est un *maximum coverage* déguisé). Le retrait
glouton (retirer le capteur de critère minimal, recalculer, recommencer) est
l'heuristique standard, et pour le critère **D (log det)** elle a une
**garantie théorique forte** :

> `log det(I)` est une fonction **sous-modulaire** et croissante de
> l'ensemble de capteurs gardés. Le glouton atteint alors au moins
> **(1 - 1/e) ≈ 63 %** de l'optimal (résultat classique de Nemhauser et al.,
> 1978).

Pour les autres critères (trace, lambda_max, trace(H BCR H^T)), la
sous-modularité n'est pas garantie, mais le glouton reste une excellente
heuristique en pratique — on peut le vérifier par l'exhaustif
(`--courbe-bcr`) quand M est petit.

## 4. L'oracle Monte-Carlo (vérité terrain)

La BCR est une borne **théorique** (asymptotique, estimateur sans biais
idéal). En simulation, `alpha_reel` est connu : on peut mesurer directement
l'**EQM empirique** `E ||alpha_hat - alpha_reel||^2` de chaque estimateur
avec et sans le capteur `i` (éq. (14) du PDF). Le capteur à retirer est
alors celui dont l'absence dégrade le **moins** l'EQM en pratique.

C'est la méthode `--oracle N` du programme. Coût : `N x M` estimations
(cher), mais elle intègre le bruit réel et l'estimateur choisi — c'est la
référence pour valider le classement par BCR.

## 5. Alternatives géométriques (sans BCR)

- **Similarité des capteurs** : deux lignes de `H` presque colinéaires
  (cosinus ≈ 1) mesurent la même chose ; retirer l'un des deux ne coûte
  presque rien. Clustering hiérarchique des lignes de `H`.
- **Conditionnement** : garder les capteurs qui minimisent
  `kappa(H_{-i}) = sigma_max / sigma_min` — un `H` mal conditionné rend
  l'estimation instable (divergence de la BCR quand `beta -> 0`).
- **PCA des mesures** : le rang effectif des mesures dit combien de
  directions indépendantes les capteurs couvrent réellement.

## 6. Variance empirique de l'estimateur le long du retrait glouton

Sur le graphe BCR vs nombre de capteurs (`--courbe-glouton` + `var_mc = K`), on
superpose la **variance empirique** de chaque estimateur le long du seul chemin
glouton : à chaque étape (m capteurs restants, sous-ensemble S), avec
`alpha_reel` fixé à `1/P` et `h_r = H alpha_reel`, on tire `K` réalisations du
bruit `x ~ Exp(h_r[S])` et on estime `alpha_hat` :

```
Var_tot(m) = E ||alpha_hat - E[alpha_hat]||^2 = somme_p Var(alpha_hat_p)
biais(m)   = ||E[alpha_hat] - alpha_reel||
```

C'est la variance **propre de l'estimateur** (alpha_reel fixé), directement
comparable à la BCR : en théorie `Var >= trace(BCR)` (éq. (14)), et les deux
courbes doivent donc avoir la même allure — décroissance avec m, explosion
quand `m -> P` (H_S devient mal conditionnée). Coût maîtrisé : un seul
parcours glouton, `(M-P+1) x K x nb_methodes` estimations.

## 7. Récapitulatif des choix implémentés

| Méthode | Code | Coût | Garantie / usage |
| --- | --- | --- | --- |
| BCR, 4 critères, classement | `--capteurs --critere {h_r,trace,det,lambda_max}` | O(M P^3) | théorie exacte, rapide |
| Retrait glouton (re-ordonnancement à chaque étape) | `--retirer K` | O(K M P^3) | glouton ; (1-1/e) garanti pour `det` |
| Exhaustif (tous les sous-ensembles) | `--courbe-bcr` (M <= 18) | ~2^M | optimum exact, petit M |
| Courbe le long du glouton | `--courbe-glouton` | O(M^2 P^3) | courbe BCR vs nb de capteurs, tout M |
| Oracle Monte-Carlo | `--oracle N` | N x M estimations | vérité terrain, intègre le bruit |
