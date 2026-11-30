# Commandes uv pour ce projet

[uv](https://docs.astral.sh/uv/) gère l'environnement virtuel, les dépendances et
l'exécution du code. Toutes les commandes ci-dessous se tapent **à la racine du
projet** (`/home/nixos/projet_sdas/sdas-cl-de-scenario`).

> Raccourci utile : `uv run <commande>` synchronise automatiquement `.venv` avant
> d'exécuter, donc pas besoin de faire `uv sync` à la main à chaque fois.

## 1. Installation / synchronisation

| Commande | À quoi ça sert |
| --- | --- |
| `uv sync` | Crée `.venv/` et installe les dépendances de `pyproject.toml` en respectant `uv.lock`. **À faire après un `git pull` ou un changement de dépendances.** |
| `uv sync --frozen` | Installe exactement ce qui est dans `uv.lock`, sans le modifier. |
| `uv lock` | (Re)génère `uv.lock` à partir de `pyproject.toml`. |
| `uv lock --upgrade` | Met à jour toutes les dépendances vers leurs dernières versions compatibles. |

## 2. Exécuter le projet

| Commande | À quoi ça sert |
| --- | --- |
| `uv run sdas` | Lance la simulation avec les paramètres par défaut. |
| `uv run sdas --P 4 --M 12 --beta 5 --seed 1` | Lance la simulation avec tes paramètres (`--help` pour la liste complète). |
| `uv run python -m sdas --help` | Pareil, via le module Python. |
| `uv run pytest` | Lance les tests unitaires. |
| `uv run pytest -q` | Lance les tests en mode silencieux. |
| `uv run ruff check .` | Vérifie le style du code (erreurs). |
| `uv run ruff format .` | Reformate automatiquement le code. |
| `uv run ruff check . --fix` | Corrige automatiquement ce qui peut l'être. |

## 3. Gérer les dépendances

| Commande | À quoi ça sert |
| --- | --- |
| `uv add numpy` | Ajoute une dépendance au projet (met à jour `pyproject.toml`, `uv.lock` et installe). |
| `uv add --dev pytest` | Ajoute une dépendance de développement (groupe `dev` : tests, lint...). |
| `uv remove numpy` | Retire une dépendance. |
| `uv tree` | Affiche l'arbre des dépendances réellement installées. |

## 4. Gérer Python

| Commande | À quoi ça sert |
| --- | --- |
| `uv python list` | Liste les versions de Python disponibles (installées ou téléchargeables). |
| `uv python install 3.13` | Installe une version de Python gérée par uv. |
| `uv venv` | Crée un environnement virtuel `.venv/` (version de `.python-version` si présent). |
| `uv venv --python 3.13` | Crée `.venv/` avec une version de Python précise. |

## 5. Build et publication

| Commande | À quoi ça sert |
| --- | --- |
| `uv build` | Construit le wheel et le sdist dans `dist/`. |
| `uv publish` | Publie le package sur PyPI (nécessite un token, ex. `PYPI_API_TOKEN`). |

## 6. Divers

| Commande | À quoi ça sert |
| --- | --- |
| `uv pip install <paquet>` | Installe un paquet dans `.venv` (interface « pip » de uv, utile en dépannage). |
| `uv pip list` / `uv pip freeze` | Liste les paquets installés dans `.venv`. |
| `uvx ruff check .` | Exécute un outil **sans l'installer dans le projet** (`uvx` = `uv tool run`). |
| `uv cache clean` | Vide le cache de uv (utile si un téléchargement semble corrompu). |
| `uv self update` | Met à jour uv lui-même. |

## Récapitulatif du quotidien

```bash
uv sync                          # après un pull
uv run sdas --P 4 --M 12         # lancer une simulation
uv run pytest                    # vérifier que tout marche
uv run ruff check . --fix        # nettoyer le code
uv add <paquet>                  # ajouter une dépendance
```
