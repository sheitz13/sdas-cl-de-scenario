# Retrait optimal d'un capteur : théorie et modifications proposées

Ce document explique en deux parties :

1. la **théorie** derrière la méthode proposée pour choisir quel capteur retirer
   tout en gardant la meilleure précision sur la hauteur de l'eau ;
2. les **modifications concrètes** à apporter au code du projet pour
   implémenter cette méthode.

La spécification du problème est dans [`probleme.md`](probleme.md), le rapport
théorique dans [`Estimation_de_alpha.pdf`](Estimation_de_alpha.pdf).

---

## Partie 1 — Théorie

### 1.1 Modèle physique

On dispose de `M` capteurs et de `P` scénarios de référence (`M >= P`). Chaque
scénario `Sj` est décrit par le `M`-uplet des valeurs que les capteurs
relieraient s'il était réalisé, rassemblées dans la matrice `H` (`M x P`) :

```
H[i, j] = h[i, j] = h0[i] * U[i, j]**beta,   U[i, j] ~ U[0, 1]
```

(`h0[i]` est l'échelle propre au capteur `i`, cf. éq. (1) du PDF ; dans le code
actuel `h0 = 1` partout.)

L'état réel du système — par exemple la **hauteur d'eau** vue par chaque
capteur — est une combinaison convexe des scénarios de référence :

```
h_r = H · alpha_reel,   avec alpha_reel >= 0 et sum(alpha_reel) = 1
```

`h_r[i]` est donc la hauteur d'eau que le capteur `i` lirait **sans bruit**.

Chaque capteur fournit une mesure bruitée `x[i]`, tirée selon une loi
exponentielle d'espérance `h_r[i]` (éq. (3) du PDF) :

```
p(x[i] | alpha) = (1 / (H·alpha)[i]) * exp(-x[i] / (H·alpha)[i]))
```

Conséquence importante : l'écart-type du bruit vaut **exactement la moyenne**,
`sigma_x[i] = h_r[i]` — le bruit est proportionnel au signal (hétéroscédasticité).

![Schéma du modèle](schemas/fig1_modele.png)

![Simplexe pour P=3](schemas/fig6_simplexe.png)

La valeur de `beta` contrôle la loi des `h[i,j] = V^beta` et donc la forme des
scénarios : `beta` grand -> scénarios creux et bien discriminants ; `beta` proche
de 0 -> tous les scénarios proches de `(1,...,1)`, `H` mal conditionné :

![Loi de V = U^beta selon beta](schemas/fig2_loi_beta.png)

### 1.2 Précision théorique : information de Fisher et borne de Cramér-Rao

La log-vraisemblance du modèle s'écrit (éq. (6) du PDF) :

```
l(alpha) = - sum_i [ ln((H·alpha)[i]) + x[i] / (H·alpha)[i] ]
```

L'opposé de l'espérance de sa hessienne donne la **matrice d'information de
Fisher** (éq. (12) du PDF) :

```
I(alpha) = H^T W H,   avec W = diag(1 / h_r[i]**2)
```

La **borne de Cramér-Rao (BCR)** — borne inférieure, au sens de l'ordre de
Löwner, sur la covariance de tout estimateur sans biais de `alpha` — est :

```
BCR(alpha) = I(alpha)^-1 = (H^T W H)^-1                (éq. (13) du PDF)
```

et l'erreur quadratique moyenne globale vérifie (éq. (14)) :

```
EQM(alpha_hat) = E[ ||alpha_hat - alpha||^2 ]  >=  trace(BCR(alpha))
```

**La BCR ne dépend que du modèle (H, h_r), pas de l'estimateur choisi** : c'est
un critère de précision purement théorique, idéal pour comparer des
configurations de capteurs *avant* même de lancer une estimation.

![Information de Fisher et contribution par capteur](schemas/fig3_fisher.png)

Version contrainte sur le simplexe (éq. (15) du PDF), utile car la contrainte
`sum alpha = 1` réduit les degrés de liberté de `P` à `P-1` :

```
BCR_cont = I^-1 - (I^-1 1 1^T I^-1) / (1^T I^-1 1)
```

### 1.3 Retirer un capteur = retirer une ligne de H

Enlever le capteur `i`, c'est supprimer la mesure `x[i]` et la ligne `h_i` de
`H`. Comme `I` est une somme de contributions **indépendantes par capteur** :

```
I = sum_i  h_i h_i^T / h_r[i]**2
```

l'information sans le capteur `i` s'obtient en retirant un seul terme rang-1 :

```
I_{-i} = I - h_i h_i^T / h_r[i]**2
```

### 1.4 Mise à jour de la BCR : recalcul direct par la définition

On applique directement la **définition** de la BCR (éq. (13) du PDF) :
`BCR_{-i}` est l'inverse de l'information de Fisher sans le capteur `i`,
c'est-à-dire de `I_{-i} = I - h_i h_i^T / h_r[i]**2` (cf. 1.3) :

```
BCR_{-i} = I_{-i}^-1 = (I - h_i h_i^T / h_r[i]**2)^-1
```

(Équivalent : reconstruire `I_{-i}` comme la somme des contributions
`h_j h_j^T / h_r[j]**2` des `M-1` capteurs restants, puis inverser.)

Coût : une inversion `P x P` par capteur, soit `O(M P^3)` au total pour
classer les `M` capteurs. C'est plus coûteux qu'une formule de mise à jour
rapide type Sherman-Morrison (`O(M P^2)`), mais la formule de la définition
est directe — aucune identité matricielle intermédiaire à connaître — et
donne exactement le même résultat. `I_{-i}` reste définie positive tant que
`M - 1 >= P`, donc l'inverse existe.

### 1.5 Quel capteur enlever ? Le critère

On calcule `BCR_{-i}` pour **chaque** capteur `i`, puis on choisit celui qui
« garde la BCR la plus petite ». Comme une matrice ne se compare pas
naturellement, on la résume par un scalaire. Deux critères naturels :

- **EQM sur alpha** (éq. (14) du PDF) :

  ```
  i* = argmin_i  trace(BCR_{-i})
  ```

- **Précision sur la hauteur d'eau** `h_r = H·alpha` (notre cible) : la variance
  de prédiction de `h_r` sachant `alpha` estimé vaut
  `Cov(h_r_hat) = H · BCR · H^T`, donc :

  ```
  i* = argmin_i  trace(H · BCR_{-i} · H^T) = sum_j Var_pred(h_r[j] sans capteur i)
  ```

Le capteur retenu est celui dont le retrait dégrade **le moins** la précision
théorique : c'est le capteur le plus « redondant » avec les autres. À l'inverse,
un capteur à forte contribution (`h_i h_i^T / h_r[i]^2` grand, capteur peu bruité
relativement à son signal) verra sa `BCR_{-i}` exploser : il est critique et il
faut le garder.

![BCR sans chaque capteur — critère trace(BCR₋ᵢ)](schemas/fig4_bcr_sans_capteur.png)

![Variance de prédiction de la hauteur d'eau sans chaque capteur](schemas/fig5_var_h_r_sans_capteur.png)

> Les figures 4 et 5 sont produites par [`schemas/generer_schemas.py`](schemas/generer_schemas.py)
> (`uv run python schemas/generer_schemas.py`, graine fixée à 42 pour la
> reproductibilité) à partir d'une simulation `P=3, M=10, beta=2`.

On peut itérer : retirer le meilleur candidat, recalculer le classement sur les
`M-1` capteurs restants, et ainsi de suite (retrait **glouton** capteur par
capteur), jusqu'à atteindre le nombre de capteurs désiré.

### 1.6 Moyenne Monte-Carlo

`H` et `alpha_reel` sont aléatoires : la BCR l'est donc aussi. Pour un résultat
robuste, on moyenne le classement (ou la BCR) sur plusieurs tirages :

```
E[BCR] = (1/N) sum_k BCR(H_k, h_r_k)
```

(c'est déjà le principe de `monte_carlo_crlb` dans `experiments.py`).

---

## Partie 2 — Modifications proposées au code

### 2.1 Nouveau module `src/sdas/capteurs.py`

- `contribution_fisher(H, h_r, i)` : le rang-1 `h_i h_i^T / h_r[i]**2` du capteur `i`.
- `bcr_sans_capteur(H, h_r, i)` : `BCR_{-i}` par la définition, c'est-à-dire
  `(I - h_i h_i^T / h_r[i]^2)^-1` (recalcul direct de l'inverse, sans formule
  de Sherman-Morrison).
- `classement_capteurs(H, h_r, critere="trace" | "h_r")` : pour chaque capteur,
  la valeur du critère avec et sans ce capteur, triée du capteur le plus sûr à
  retirer au plus critique. Retourne aussi `i*` = argmin.
- `retrait_glouton(H, h_r, k, critere=...)` : retire successivement les `k`
  meilleurs candidats en reclculant le classement à chaque étape.

### 2.2 `src/sdas/model.py`

- Ajouter `cramer_rao_bound_contraint(H, h_r)` : BCR contrainte simplexe, éq. (15)
  du PDF (actuellement seule la version non contrainte existe).
- Remplacer `np.linalg.inv` par `np.linalg.solve` / `pinv` pour la robustesse
  numérique quand `H` est mal conditionné (`beta -> 0`, BCR qui diverge).

### 2.3 `src/sdas/experiments.py`

- `monte_carlo_classement_capteurs(config, n_simulations, critere, seed=None)` :
  moyenne du classement des capteurs sur `N` tirages. Paramètre `seed`
  **optionnel** (None = comportement actuel, tirages nouveaux à chaque appel).

### 2.4 `src/sdas/cli.py`

- `--capteurs` : affiche le classement complet des `M` capteurs avec la valeur
  du critère avant/après retrait de chacun, et le capteur recommandé `i*`.
- `--retirer k` : applique le retrait glouton de `k` capteurs et affiche la BCR
  et la variance de prédiction de `h_r` (`diag(H BCR H^T)`) après retrait.
- `--critere {trace,h_r}` : choix du critère (défaut : `h_r`, la hauteur d'eau).

### 2.5 `src/sdas/simulation.py` / `config.py`

- Ajouter le paramètre `h0` (échelle par capteur, éq. (1) du PDF) :
  `H[i,j] = h0[i] * U[i,j]**beta`, avec `h0 = 1` par défaut (rétrocompatible).

### 2.6 `src/sdas/estimation.py`

- Ajouter l'**EMV par Newton-Raphson** initialisé par MCO projeté sur le
  simplexe (éq. (6)-(9) du PDF), afin de comparer l'erreur réelle de
  l'estimation à la BCR prédite ; éventuellement ensuite MCNL-log (éq. (10)) et
  MAP Dirichlet (éq. (11)).

### 2.7 Tests — nouveau `tests/test_capteurs.py`

- `bcr_sans_capteur` == inverse directe de la somme des contributions des
  capteurs restants (`I_{-i}^-1`) sur des données aléatoires ;
- `i*` = argmin du critère, et `trace(BCR_{-i*}) <= trace(BCR_{-i})` pour tout `i` ;
- `bcr_sans_capteur` reste symétrique définie positive ;
- retrait glouton : `M-k >= P` exigé, classement cohérent ;
- test du Monte-Carlo avec `seed` fixé (reproductible) et sans (tirages différents).

### 2.8 Ordre de développement proposé

1. `capteurs.py` + `tests/test_capteurs.py` (cœur de la question) ;
2. options `--capteurs` / `--retirer` dans `cli.py` ;
3. Monte-Carlo du classement dans `experiments.py` ;
4. BCR contrainte + `solve`/`pinv` dans `model.py` ;
5. `h0` dans la simulation, puis EMV/MCNL/MAP dans `estimation.py`.
