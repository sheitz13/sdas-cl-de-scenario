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

Le retrait de capteurs suit [`theorie_retrait_capteurs.md`](theorie_retrait_capteurs.md) :
`BCR_{-i} = (I - h_i h_i^T / h_r[i]^2)^-1` est calculée **par la définition**
(recalcul direct de l'inverse, sans formule de Sherman-Morrison). Options :
`--critere {h_r,trace}` (défaut `h_r` : variance de prédiction de la hauteur
d'eau ; `trace` : EQM sur alpha).

L'option `--courbe-bcr` explore **toutes les possibilités** : pour chaque nombre
de capteurs restants `m` (de `M` à `P`), elle évalue le critère pour tous les
sous-ensembles de `m` capteurs et trace la courbe du **minimum** atteignable,
avec le chemin du retrait glouton superposé en pointillé. Échelle log sur l'axe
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

> Pas d'option `--seed` : chaque exécution produit de nouveaux tirages aléatoires.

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
├── probleme.md          # spécification du problème
├── uv.md                # commandes uv utiles
├── pyproject.toml       # métadonnées, dépendances, config ruff/pytest
├── src/sdas/            # code source (layout src)
│   ├── config.py        # paramètres de la simulation (P, M, beta, modele, dirichlet_alpha, h0...)
│   ├── simulation.py    # génération des données : H, alpha_reel, h_r, x
│   ├── model.py         # information de Fisher et borne de Cramér-Rao (indépendante de l'estimateur)
│   ├── capteurs.py      # retrait optimal d'un capteur : BCR_{-i} par la définition, classement, retrait glouton, courbe exhaustive
│   ├── experiments.py   # Monte-Carlo de la CRLB et du classement des capteurs
│   ├── estimation.py    # méthodes d'estimation de alpha sous contrainte simplexe (MC simplexe, EMV Newton)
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
