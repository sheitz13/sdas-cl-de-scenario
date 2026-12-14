# Estimation de `alpha` : les deux estimateurs du TP et la comparaison à la BCR

Document scientifique derrière le mode `--stats` du programme. Le modèle est
défini dans [`probleme.md`](probleme.md) ; les équations sont celles du rapport
[`Estimation_de_alpha.pdf`](Estimation_de_alpha.pdf) (numérotées comme là-bas).

---

## 1. Les deux estimateurs retenus

### 1.1 MCO — Moindres Carrés Ordinaires (éq. (5))

L'estimateur MCO minimise la distance euclidienne entre les mesures `x` et
l'espérance `H alpha` :

```
alpha_MCO = argmin ||x - H alpha||^2 = (H^T H)^-1 H^T x
```

- **Forme close** (pas d'itération), **sans biais** : `E[alpha_MCO] = alpha`
  car `E[x] = H alpha` et l'estimateur est linéaire en `x`.
- **Limites** : ignore l'hétéroscédasticité du bruit (`sigma_x[m] = (H alpha)_m`,
  éq. (4)) et ne respecte pas nativement le simplexe `alpha >= 0, sum = 1`
  (des composantes peuvent sortir de `[0, 1]`).

Dans le code : `lstsq` (`least_squares`), affiché **« MCO (moindres carrés) »**.

### 1.2 EMV par Newton-Raphson initialisé par MCO (éq. (6)-(9))

La log-vraisemblance (bruit exponentiel indépendant par capteur, éq. (3)-(6)) :

```
l(alpha) = -sum_m [ ln(H alpha)_m + x_m / (H alpha)_m ]
```

n'admet pas de solution analytique et n'est pas globalement concave, d'où la
résolution itérative (éq. (9)) :

```
alpha^(t+1) = P_{Delta_P}( alpha^(t) - [Hess l(alpha^(t))]^-1 grad l(alpha^(t)) )
```

avec le score `grad = H^T ((x - H alpha) / (H alpha)^2)` (éq. (7)), la hessienne
(éq. (8)), l'initialisation `alpha^(0) = P_{Delta_P}(alpha_MCO)` (projection
euclidienne sur le simplexe), et l'arrêt quand `||alpha^(t+1) - alpha^(t)||_inf < tol`.

- **Propriété clé** : l'EMV est **asymptotiquement efficace** — quand `M` est
  grand, `Cov(alpha_EMV) -> BCR = I(alpha)^-1` (éq. (13)). C'est l'estimateur
  qui « touche » la borne de Cramér-Rao.
- Il respecte le simplexe par construction (projection à chaque itération).

**Pourquoi Newton peut ne pas converger, et remèdes.** La log-vraisemblance
n'est **pas globalement concave** (cf. PDF) : la hessienne (éq. (8)) peut avoir
des valeurs propres négatives, le pas de Newton pur `Hess^-1 grad` peut alors
**monter** au lieu de descendre, et la projection sur le simplexe peut faire
osciller ou coller l'itéré au bord (sommet du simplexe). Quand `H` est mal
conditionnée (`beta` petit, ou peu de capteurs restants), `Hess` est
quasi-singulière et le pas explose. Remèdes implémentés : **line search** (le
pas projeté `t·step` n'est accepté que s'il diminue `-l`, avec `t` divisé par 2
jusqu'à 30 fois), arrêt sur **stagnation** (`-l` n'améliore plus), et
`max_iter = 500` ; un `warning` est émis si aucune convergence.

Dans le code : `emv_newton` (`maximum_vraisemblance_newton`), affiché
**« EMV Newton-Raphson (init. MCO) »**.

## 2. Espérance et variance empiriques (Monte-Carlo) vs BCR

### 2.1 Pourquoi fixer `alpha_reel` ?

La BCR borne la **covariance de l'estimateur** autour de la vraie valeur :
`Cov(alpha_hat) >= BCR` (éq. (13)), donc composante par composante (éq. (14)) :

```
Var(alpha_hat_p) >= [BCR]_pp = [I(alpha)^-1]_pp
```

Pour mesurer `Var(alpha_hat)` proprement, il faut que la « vraie valeur » ne
bouge pas : dans le mode `--stats`, on fixe **`alpha_reel = (1/P, ..., 1/P)`**
et à chaque tirage seuls `H` et le bruit `x` sont re-tirés. Sinon la variance
empirique de `alpha_hat` contiendrait aussi la dispersion de la loi de
`alpha_reel`, et ne se comparerait plus à la BCR.

### 2.2 Estimateurs Monte-Carlo

Sur `N` simulations (`alpha_reel` fixé) :

```
E[alpha_hat]   ~= (1/N) sum_t alpha_hat^(t)          (biais = E[alpha_hat] - alpha_reel)
Var(alpha_hat)_p ~= (1/N) sum_t (alpha_hat_p^(t))^2 - E[alpha_hat_p]^2
E[BCR]_pp      ~= (1/N) sum_t [I(alpha_reel)^-1]_pp   (I ne dépend que de H, h_r)
```

**Lecture** (éq. (14)) : on doit observer `Var(alpha_hat_p) >= E[BCR]_pp` pour
tout estimateur **sans biais** (le MCO l'est théoriquement ; l'EMV contraint est
biaisé, il peut descendre sous la BCR). Le biais se lit directement sur le
graphe de comparaison : `biais = E[alpha_hat - alpha_reel]` ; **biais nul =>
l'estimateur est sans biais => la BCR (éq. (13)-(14)) est la bonne référence**
pour sa variance. C'est exactement ce que trace le panneau « biais » produit
par `--comparer` (barres `||biais||`). L'EMV
doit s'en rapprocher quand `M` augmente (efficacité asymptotique). C'est
exactement ce que trace le graphe produit par
`--stats` : barres `Var empirique` par composante et par estimateur, ligne
`E[BCR_pp]`.

### 2.3 Variante contrainte (éq. (15)-(16))

Si l'estimateur respecte `sum alpha = 1` (EMV projeté, MC contraints), la borne
pertinente est la **BCR contrainte** (éq. (15)) :

```
BCR_cont = I^-1 - (I^-1 1 1^T I^-1) / (1^T I^-1 1),    EQM >= trace(BCR_cont)  (éq. (16))
```

Elle est toujours `<= BCR` au sens de Löwner : la contrainte `1^T alpha = 1`
retire un degré de liberté (P -> P-1).

## 3. Utilisation dans le programme

```bash
uv run sdas --stats 200          # MCO + EMV Newton, 200 simulations, alpha_reel fixé
```

(ou `stats = 200` dans `[experiences]` de `config.toml`)

Sortie : tableau `E[alpha_hat] | Var(alpha_hat) | E[BCR_pp]` par composante et
par estimateur + figure `schemas/stats_estimateurs.png` (barres Var vs ligne
BCR, échelle linéaire ; fenêtre si `fenetre = true`).
