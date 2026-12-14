# sdas-cl-de-scenario

Simulation de données et estimation de coefficients de mélange : on cherche à
reconstruire un scénario observé (« réel ») comme **combinaison convexe de `P`
scénarios de référence**, à partir des mesures bruitées de `M` capteurs (`M >= P`).

La spécification complète du problème est dans [`probleme.md`](probleme.md).

## Installation et exécution (avec uv)

Toutes les commandes uv utiles sont listées dans [`uv.md`](uv.md).

```bash
uv sync                                          # crée .venv et installe les dépendances
uv run sdas                                      # simulation avec les paramètres par défaut
uv run sdas --P 4 --M 12 --beta 5               # simulation avec tes paramètres
uv run sdas --P 4 --M 12 --beta 5 --mc 200       # + CRLB moyennée sur 200 simulations (Monte-Carlo)
uv run sdas --P 3 --M 10 --capteurs              # classement des capteurs à retirer (i* recommandé)
uv run sdas --P 3 --M 10 --retirer 3             # retrait glouton de 3 capteurs + BCR après retrait
uv run sdas --P 3 --M 10 --courbe-bcr            # courbe BCR vs nb de capteurs (toutes les possibilités, M <= 18)
uv run sdas --P 10 --M 100 --courbe-glouton      # courbe BCR vs nb de capteurs le long du retrait glouton (tout M)
uv run pytest                                    # lance les tests
uv run ruff check . && uv run ruff format .      # lint + formatage
```

## Fichier de configuration (`config.toml`) — obligatoire

Toutes les options tiennent dans [`config.toml`](config.toml) à la racine, chargé
**automatiquement** (`uv run sdas` le lit ; `uv run sdas --config autre.toml` pour
un autre fichier). **Il n'y a plus de valeurs par défaut dans le code** : sans
fichier, `sdas` refuse de démarrer avec une erreur explicite. Priorité :
**option CLI > fichier** — ex. `--P 4` écrase le `P` du fichier.
Sections : `[simulation]` (P, M, beta, modele, dirichlet_alpha, h0),
`[estimation]` (methode, gamma), `[experiences]` (mc, capteurs, retirer,
critere, courbe_bcr, courbe_glouton, comparer, methodes), `[affichage]` (png,
fenetre). Exemple pour tout lancer d'un coup :

```toml
[simulation]
P = 10
M = 100
beta = 2.0

[estimation]
methode = "emv_newton"

[experiences]
courbe_glouton = true
comparer = 200
methodes = ["lstsq", "emv_newton"]   # estimateurs comparés (MCO + EMV Newton)
stats = 200          # E[alpha_hat], Var(alpha_hat) de MCO et EMV Newton vs BCR

[affichage]
fenetre = true        # ou png = "ma_figure.png"
```

```bash
uv run sdas            # exécute exactement ce qui est dans config.toml
```

Le retrait de capteurs suit [`theorie_retrait_capteurs.md`](theorie_retrait_capteurs.md) :
`BCR_{-i} = (I - h_i h_i^T / h_r[i]^2)^-1` est calculée **par la définition**
(recalcul direct de l'inverse, sans formule de Sherman-Morrison). Le choix du
capteur à retirer utilise un critère scalaire de la BCR (tous à minimiser),
voir [`theorie_criteres_selection.md`](theorie_criteres_selection.md) pour la
théorie (A/I/D/E-optimalité, garantie du glouton, oracle) :

- `--critere h_r` (défaut) : I-optimalité, `trace(H BCR H^T)` = variance de prédiction de `h_r` ;
- `--critere trace` : A-optimalité, `trace(BCR)` = EQM sur alpha (éq. (14) du PDF) ;
- `--critere det` : D-optimalité, `log det(BCR)` (volume de l'ellipsoïde de confiance) ;
- `--critere lambda_max` : E-optimalité, pire valeur propre de `BCR`.

Autres façons de choisir (toutes dans `config.toml`, section `[experiences]`) :
`--capteurs` (classement BCR + i*), `--retirer K` (glouton), `--oracle N`
(classement **oracle** : EQM empirique de l'estimateur sans chaque capteur sur
N simulations Monte-Carlo — vérité terrain qui intègre le bruit ; coût N×M
estimations).

L'option `--courbe-bcr` explore **toutes les possibilités** : pour chaque nombre
de capteurs restants `m` (de `M` à `P`), elle évalue le critère pour tous les
sous-ensembles de `m` capteurs et trace la courbe du **minimum** atteignable,
avec le chemin du retrait glouton superposé en pointillé. Échelle linéaire sur l'axe
des ordonnées. Coût exponentiel (somme des C(M, m) évaluations) : à réserver aux
`M` modestes (ex. `M <= 16`).

Affichage : par défaut la courbe est sauvegardée en PNG
(`schemas/bcr_vs_capteurs.png`, ou le chemin donné par `--png`) — fiable même
sans écran (SSH/headless) ; avec `--fenetre`, sur une machine avec écran, la
courbe s'ouvre dans une fenêtre matplotlib interactive :

```bash
uv run sdas --P 3 --M 10 --courbe-bcr                  # PNG dans schemas/
uv run sdas --P 3 --M 10 --courbe-bcr --png out.png    # sauvegarde dans out.png
uv run sdas --P 3 --M 10 --courbe-bcr --fenetre        # fenêtre interactive
uv run sdas --P 3 --M 10 --courbe-bcr --critere trace  # critère trace(BCR)
```

À grand `M` (ex. `--P 10 --M 100`), l'exhaustif est impossible (~2^M
possibilités) : `--courbe-bcr` est alors refusé et on utilise
**`--courbe-glouton`**, qui trace la même courbe le long du seul chemin de
retrait glouton (de M à P capteurs restants) pour un coût d'environ M²/2
calculs de BCR — immédiat même à M=100 :

```bash
uv run sdas --P 10 --M 100 --courbe-glouton            # PNG dans schemas/
uv run sdas --P 10 --M 100 --courbe-glouton --fenetre   # fenêtre interactive
```

Avec `var_mc = K > 0` dans `[experiences]` (défaut 30, ou `--var-mc K`), le
même graphe superpose aussi la **variance empirique ± son erreur standard**
(`se = écart-type des variances individuelles / sqrt(K)`) des estimateurs (MCO
et EMV Newton) en fonction du nombre de capteurs restants — calculée uniquement
le long du chemin de retrait glouton (coût `(M-P+1) × K × 2` estimations), avec
`alpha_reel` fixé à `1/P` et `K` tirages de bruit par étape. La variance se lit
sur l'axe de droite (pointillés, avec barres d'erreur) : elle suit la BCR et
explose près de `m = P`.

Les graphiques vont par défaut dans `schemas/bcr_vs_capteurs.png` (courbes BCR)
et `schemas/comparaison_methodes.png` (comparaison des estimateurs) ; si
plusieurs graphiques sont produits avec `--png out.png`, ils sont suffixés :
`out-courbe.png`, `out-comparer.png`. Avec `fenetre = true`, **toutes les
figures s'ouvrent en même temps à la fin** (un seul `plt.show()`) ;
`--no-fenetre` force la sortie PNG même si le fichier dit `fenetre = true`.

> Pas d'option `--seed` : chaque exécution produit de nouveaux tirages aléatoires.

## Estimation de `alpha` (`--methode`, éq. du PDF `Estimation_de_alpha.pdf`)

| Méthode | Éq. | Quand l'utiliser |
| --- | --- | --- |
| `lstsq_simplexe` (défaut) | — | moindres carrés sous contrainte simplexe |
| `lstsq` | (5) | référence MCO sans contrainte |
| `emv_newton` | (6)-(9) | EMV par Newton-Raphson, asymptotiquement optimal |
| `mcnl` | (10) | régression sur `ln x_m` : robuste aux pics de bruit |
| `map` | (11) | a priori Dirichlet `--gamma` (défaut 2) : régularise si `beta` petit |

```bash
uv run sdas --P 10 --M 100 --methode emv_newton
uv run sdas --P 10 --M 100 --methode mcnl
uv run sdas --P 4 --M 12 --beta 0.3 --methode map --gamma 5   # H mal conditionnée
```

À chaque run, la sortie affiche **les deux estimateurs du TP** (MCO et EMV
Newton) avec `alpha_estime`, `|erreur|` et EQM de chacun, puis **deux BCR côte à
côte** : la BCR au vrai alpha (`h_r = H @ alpha_reel`) et la **BCR indépendante
de alpha**, évaluée au point `alpha = (1/P, ..., 1/P)` donc `h_r0 = H @ (1/P)`
(= moyenne des colonnes de H) — c'est la BCR de référence utilisée par `--stats`
pour comparer les performances des estimateurs. Pour chacune :
`écart-type minimal de alpha_p = sqrt(diag BCR)` (éq. (14)) et `trace(BCR)` /
`trace(BCR contrainte)` (bornes sur l'EQM, éq. (14)/(16) — explications dans
[`theorie_estimation.md`](theorie_estimation.md)). Les vecteurs
longs (`h_r`, `x` à M=100) sont tronqués, les matrices P×P ne s'affichent que si
P ≤ 6.

**Comparer les deux estimateurs du TP** (`--comparer N`, Monte-Carlo de N
simulations, défaut 200) : **MCO (moindres carrés)** et **EMV Newton-Raphson
(init. MCO)** — tableau avec **biais** (`||E[alpha_estime − alpha_reel]||`),
**variance** de l'erreur et EQM (= Var + biais²), confrontés à `trace(BCR)`
(éq. (14)) et `trace(BCR contrainte)` (éq. (16)). Le graphe a deux panneaux,
avec **barres d'erreur = erreur standard Monte-Carlo** (`se = écart-type/sqrt(N)`)
sur chacun : **biais** par estimateur (0 = sans biais → on peut se référer à la
BCR) et **variance empirique vs BCR** :

```bash
uv run sdas --P 10 --M 100 --comparer 200                          # MCO + EMV Newton
uv run sdas --P 10 --M 100 --comparer 200 --methodes lstsq,emv_newton,mcnl
uv run sdas --P 10 --M 100 --comparer 50 --png comp.png              # PNG personnalisé
uv run sdas --P 4 --M 12 --comparer 50 --fenetre                   # fenêtre interactive
```

**Espérance et variance des estimateurs vs BCR** (`--stats N`, défaut 200,
théorie dans [`theorie_estimation.md`](theorie_estimation.md)) : `alpha_reel`
fixé à `1/P`, seuls `H` et `x` varient ; tableau `E[alpha_hat] | Var(alpha_hat) |
E[BCR_pp]` par composante (éq. (14) : `Var >= BCR_pp`) pour **MCO** et **EMV
Newton-Raphson**, + graphique en barres `Var empirique` vs ligne `E[BCR_pp]` :

```bash
uv run sdas --stats 200        # MCO + EMV Newton, 200 simulations (alpha_reel fixé)
```

## Paramètres de la simulation

Tous les paramètres sont fixés en début de programme (classe `SimulationConfig` dans
`src/sdas/config.py`, ou en ligne de commande via `sdas --help`) :

| Paramètre | Rôle |
| --- | --- |
| `P` / `M` | nombre de scénarios de référence / nombre de capteurs (`M >= P`) |
| `beta` | dispersion des scénarios de référence : `h[i,j] = h0[i] * U**beta` avec `U ~ U[0,1]` (`beta` grand = scénarios creux, bien discriminants ; `beta` proche de 0 = tous les scénarios proches de `(1,...,1)`, donc mal identifiables) |
| `modele` | loi de `alpha_reel` sur le simplexe (pour l'instant, seul `modele = 1` est défini) |
| `dirichlet_alpha` | concentration de la loi de Dirichlet de `alpha_reel` (voir ci-dessous) |
| `h0` | échelle propre à chaque capteur (éq. (1) du PDF) : scalaire appliqué à tous les capteurs, ou vecteur de taille `M` (défaut : 1, rétrocompatible) |

### À quoi correspond `dirichlet_alpha` ?

Avec `modele = 1`, les vrais coefficients de mélange sont tirés selon
`Dirichlet(dirichlet_alpha, ..., dirichlet_alpha)` (`P` composantes) :

- **`dirichlet_alpha = 1.0` (défaut)** : loi **uniforme sur le simplexe** — tous les
  vecteurs `alpha >= 0` de somme 1 sont équiprobables, c'est-à-dire tous les mélanges
  convexes des scénarios de référence sont possibles ;
- **`dirichlet_alpha < 1`** (ex. `0.1`) : `alpha_reel` devient **creux** — presque tout
  le poids est sur un ou deux scénarios (concentration vers les sommets du simplexe) ;
- **`dirichlet_alpha > 1`** (ex. `5`) : `alpha_reel` est resserré autour du centre
  `(1/P, ..., 1/P)` — les `P` scénarios sont mélangés à parts à peu près égales.

Dans tous les cas, `E[alpha[j]] = 1/P` : la moyenne ne change pas, seule la dispersion
change. Marginalement, `alpha[j] ~ Beta(dirichlet_alpha, (P-1) * dirichlet_alpha)`.

Exemple : `uv run sdas --P 4 --M 12 --beta 5 --dirichlet-alpha 0.3` (mélange creux).

## Structure du projet

```
sdas-cl-de-scenario/
├── config.toml          # configuration de base (simulation, estimation, expériences, affichage)
├── probleme.md          # spécification du problème
├── theorie_retrait_capteurs.md   # théorie du retrait par la BCR (définition)
├── theorie_criteres_selection.md # théorie des critères de sélection (A/I/D/E, glouton, oracle)
├── theorie_estimation.md         # théorie des estimateurs (MCO, EMV Newton) et comparaison E/Var vs BCR
├── uv.md                # commandes uv utiles
├── pyproject.toml       # métadonnées, dépendances, config ruff/pytest
├── src/sdas/            # code source (layout src)
│   ├── config.py        # paramètres de la simulation + chargement du fichier TOML (config.toml)
│   ├── simulation.py    # génération des données : H, alpha_reel, h_r, x
│   ├── model.py         # information de Fisher et borne de Cramér-Rao (indépendante de l'estimateur)
│   ├── capteurs.py      # retrait optimal d'un capteur : BCR_{-i} par la définition, classement, retrait glouton, courbe exhaustive
│   ├── experiments.py   # Monte-Carlo : CRLB moyenne, classement des capteurs, comparaison EQM des estimateurs vs BCR
│   ├── estimation.py    # estimateurs de alpha sur le simplexe : MCO, MC contraints, EMV Newton (éq. 6-9), MCNL log (éq. 10), MAP Dirichlet (éq. 11)
│   ├── cli.py           # point d'entrée `sdas` (ligne de commande)
│   └── __main__.py      # permet `python -m sdas`
└── tests/               # tests unitaires (pytest)
```

## Modèle en deux lignes

- contrainte : `alpha >= 0` et `sum alpha = 1` — `alpha` vit sur le **simplexe** ;
- état réel : `h_r = H · alpha_reel` (combinaison **convexe** des scénarios) ; mesures :
  `x[i] ~ exponentielle d'espérance h_r[i]`, soit `X ≈ H · alpha` avec du bruit.

Objectif : estimer `alpha` à partir de `X` et `H` (sous contrainte), comparer à
`alpha_reel`, et confronter l'erreur à la borne de Cramér-Rao.
