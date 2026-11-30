# Objectif du projet

## Contexte

Le problème consiste à reconstruire un scénario observé (dit « réel ») à partir d'un ensemble de scénarios de référence connus, à l'aide de mesures bruitées fournies par plusieurs capteurs.

## Notations

| Symbole    | Description                                                                                          |
| ---------- | ---------------------------------------------------------------------------------------------------- |
| `P`        | Nombre de scénarios de référence connus : `S1, S2, ..., SP`                                          |
| `M`        | Nombre de capteurs, avec `M ≥ P` : `C1, C2, ..., CM`                                                 |
| `i`        | Indice de capteur, de `1` à `M`                                                                      |
| `j`        | Indice de scénario, de `1` à `P`                                                                     |
| `h[i,j]`   | Valeur que le capteur `Ci` relèverait si le scénario `Sj` était réalisé (M valeurs par scénario)     |
| `x[i]`     | Mesure effectivement relevée par le capteur `Ci`                                                     |
| `alpha[j]` | Coefficient de mélange associé au scénario `Sj` : `alpha[j] >= 0` et `alpha[1] + ... + alpha[P] = 1` |
| `h_r[i]`   | Valeur que le capteur `Ci` mesurerait s'il n'y avait pas de bruit (état réel du système)             |

`P` et `M` sont tous deux des paramètres fixés au début du code, avec `P ≤ M`.

Chaque scénario `Sj` est donc entièrement décrit par un `M`-uplet, c'est-à-dire par les `M` valeurs que les `M` capteurs relèveraient si ce scénario était réalisé :

```
Sj = (h[1,j], h[2,j], ..., h[M,j])
```

et le scénario mesuré par le `M`-uplet :

```
X = (x[1], x[2], ..., x[M])
```

Il y a donc `P` coefficients de mélange (un par scénario) et `M` valeurs par scénario.

## Modèle

L'état réel du système est supposé être une **combinaison convexe des `P` scénarios de référence** : il existe un vecteur `alpha_reel` de `P` coefficients tel que

```
h_r[i] = alpha_reel[1] * h[i,1] + alpha_reel[2] * h[i,2] + ... + alpha_reel[P] * h[i,P]
         pour i = 1, ..., M
```

avec la **contrainte physique** :

```
alpha[j] >= 0  pour tout j,   et   alpha[1] + alpha[2] + ... + alpha[P] = 1
```

Autrement dit, `alpha` est un vecteur de probabilités : il vit sur le **simplexe**. Conséquence : `h_r = H · alpha_reel` appartient à l'enveloppe convexe des colonnes de `H` — le scénario réel est une « moyenne » des scénarios de référence, il en est donc proche.

Les mesures `x[i]` correspondent à cet état réel, auquel s'ajoute un bruit de mesure (décrit dans le protocole ci-dessous). En négligeant le bruit, on cherchera donc à résoudre le système linéaire suivant **sous contrainte** :

```
x[i] = alpha[1] * h[i,1] + alpha[2] * h[i,2] + ... + alpha[P] * h[i,P]
        pour i = 1, ..., M,   avec alpha[j] >= 0 et sum_j alpha[j] = 1
```

Sous forme matricielle, avec `H` la matrice `M × P` des scénarios et `alpha` le vecteur des `P` coefficients de mélange :

```
X = H · alpha        (avec alpha sur le simplexe)
```

## Objectif

1. **Simuler les données** : générer des scénarios de référence aléatoires, tirer les vrais coefficients de mélange sur le simplexe, puis générer les mesures des capteurs.
2. **Estimer les coefficients de mélange** `alpha` (sur le simplexe) qui expriment le scénario mesuré comme combinaison convexe des scénarios de référence.

Avant même d'estimer les coefficients de mélange selon une méthode à définir, on **calcule** la borne de Cramér-Rao — elle ne dépend que du modèle, pas de l'estimateur choisi (version non contrainte pour l'instant ; une version contrainte sur le simplexe pourra être ajoutée plus tard) :

```
I(alpha) = H^T diag(1 / h_r[i]^2) H        et        CRLB = I(alpha)^-1
```

Comme `H` et `h_r` sont aléatoires, on peut aussi moyenner la CRLB sur plusieurs tirages (Monte-Carlo) pour étudier son comportement en fonction de `beta`, `P`, `M`...

## Protocole de génération des données

### Étape 1 — Scénarios de référence

On introduit :

- `U`, une variable aléatoire uniforme sur `[0, 1]` ;
- `beta`, un coefficient fixé avant le lancement de la simulation ;
- `V = U^beta`, la variable aléatoire suivie par les tirages.

Les valeurs `h[i,j]` sont ensuite tirées aléatoirement selon la loi de `V`. La valeur de `beta` contrôle la loi des `h[i,j]`, et donc la forme des scénarios :

- si `beta = 1`, alors `V = U` : les valeurs sont uniformément réparties sur `[0, 1]` ;
- si `beta` est grand, la masse de `V` est concentrée vers 0 (`E[V] = 1/(beta+1)` tend vers 0) : beaucoup de valeurs sont nulles et parfois une valeur est proche de 1 ;
- si `beta` est proche de 0, la masse de `V` est concentrée vers 1 : beaucoup de valeurs sont proches de 1 et parfois une valeur est proche de 0.

Une valeur de `beta` très grande permet de créer des scénarios très discriminants (valeurs presque toutes nulles, avec des pics à des positions différentes : les colonnes de `H` sont alors presque orthogonales). À l'inverse, un `beta` proche de 0 rend tous les scénarios proches du vecteur `(1, ..., 1)` : ils se ressemblent, `H` est mal conditionné et les coefficients de mélange sont mal identifiables (la borne de Cramér-Rao diverge dans ce régime).

### Étape 2 — Coefficients réels et état réel

On tire d'abord `alpha_reel` **sur le simplexe** `{alpha >= 0, sum alpha = 1}` :

- `modele = 1` : loi uniforme sur le simplexe, obtenue par une loi de Dirichlet `Dirichlet(dirichlet_alpha, ..., dirichlet_alpha)` avec `dirichlet_alpha = 1` ;
- d'autres lois (plus ou moins dispersées) pourront être ajoutées plus tard en définissant d'autres valeurs de `modele`.

Puis on pose l'état réel sans bruit :

```
h_r = H · alpha_reel
```

Comme les `h[i,j]` sont dans `[0, 1]` et que `alpha_reel` est une combinaison convexe, on a `h_r[i] ∈ [0, 1]`.

### Étape 3 — Mesures

Chaque `x[i]` est tiré selon une loi exponentielle **d'espérance `h_r[i]`** (c'est-à-dire de paramètre `1/h_r[i]` au sens usuel : densité `λ e^(-λx)` avec `λ = 1/h_r[i]`), avec un tirage par capteur.

## Exploitation des résultats

- la borne de Cramér-Rao `CRLB = (H^T diag(1/h_r[i]^2) H)^-1` est calculée à chaque simulation (elle est indépendante de l'estimateur), et peut être moyennée en Monte-Carlo ;
- `alpha_reel` est connu par construction (tiré à l'étape 2) ;
- connaissant `x[i]` et `h[i,j]`, on calcule des coefficients de mélange **estimés** `alpha_estime` par une méthode d'estimation **sous contrainte** (`alpha_estime[j] >= 0`, somme égale à 1) — par exemple des moindres carrés contraints.

Il reste à définir les méthodes d'estimation, puis à comparer `alpha_estime` à `alpha_reel` afin de juger de la qualité de l'estimation.

## Paramètres de la simulation

| Paramètre         | Rôle                                                                  |
| ----------------- | --------------------------------------------------------------------- |
| `P`               | Nombre de scénarios de référence                                      |
| `M`               | Nombre de capteurs, avec `M ≥ P`                                      |
| `beta`            | Contrôle la dispersion des scénarios de référence                     |
| `modele`          | Loi de `alpha_reel` sur le simplexe (1 = uniforme, via Dirichlet)     |
| `dirichlet_alpha` | Paramètre de concentration de la loi de Dirichlet de `alpha_reel`     |
| `Loi des x[i]`    | Exponentielle d'espérance `h_r[i] = (H · alpha_reel)[i]`              |

Tous ces paramètres sont fixés au début du programme, avant toute génération de données.

Remarque : aucune graine aléatoire (`seed`) n'est fixée, à dessein — chaque exécution du programme produit de nouveaux tirages (H, `alpha_reel`, x).
