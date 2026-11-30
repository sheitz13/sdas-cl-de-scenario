# sdas-cl-de-scenario

Simulation de données et estimation de coefficients de mélange : on cherche à
reconstruire un scénario observé (« réel ») comme **combinaison linéaire de `P`
scénarios de référence**, à partir des mesures bruitées de `M` capteurs (`M >= P`).

La spécification complète du problème est dans [`Propre.md`](Propre.md).

## Installation et exécution (avec uv)

Toutes les commandes uv utiles sont listées dans [`uv.md`](uv.md).

```bash
uv sync                                          # crée .venv et installe les dépendances
uv run sdas                                      # simulation avec les paramètres par défaut
uv run sdas --P 4 --M 12 --beta 5 --seed 1       # simulation avec tes paramètres
uv run sdas --P 4 --M 12 --beta 5 --mc 200       # + CRLB moyennée sur 200 simulations (Monte-Carlo)
uv run pytest                                    # lance les tests
uv run ruff check . && uv run ruff format .      # lint + formatage
```

## Structure du projet

```
sdas-cl-de-scenario/
├── Propre.md            # spécification du problème
├── uv.md                # commandes uv utiles
├── pyproject.toml       # métadonnées, dépendances, config ruff/pytest
├── src/sdas/            # code source (layout src)
│   ├── config.py        # paramètres de la simulation (P, M, beta, modele, seed...)
│   ├── simulation.py    # génération des données : H, alpha_reel, h_r, x
│   ├── model.py         # information de Fisher et borne de Cramér-Rao (indépendante de l'estimateur)
│   ├── experiments.py   # Monte-Carlo de la CRLB (moyenne sur plusieurs tirages)
│   ├── estimation.py    # méthodes d'estimation de alpha sous contrainte simplexe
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
