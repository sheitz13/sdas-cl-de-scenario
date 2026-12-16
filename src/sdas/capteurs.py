"""Retrait optimal d'un capteur : classement et retrait glouton.

Théorie dans `theorie_retrait_capteurs.md` : retirer le capteur `i`, c'est
supprimer la ligne `h_i` de `H`, donc retirer le terme rang-1
`h_i h_i^T / h_r[i]**2` de l'information de Fisher. La BCR sans le capteur
`i` est calculée **par la définition** (éq. (13) du PDF) :

    BCR_{-i} = I_{-i}^-1 = (I - h_i h_i^T / h_r[i]**2)^-1

c'est-à-dire par un recalcul direct de l'inverse — on n'utilise pas la formule
de Sherman-Morrison. Coût : une inversion P x P par capteur, O(M P^3) au total.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from sdas.model import cramer_rao_bound, fisher_information, inverse_robuste

CRITERES = ("trace", "h_r", "det", "lambda_max")
"""Critères de précision d'une BCR, tous à MINIMISER pour choisir le capteur à
retirer (le plus « redondant ») :

- `trace`      : A-optimalité, trace(BCR) = EQM sur alpha (éq. (14) du PDF) ;
- `h_r`        : I-optimalité, trace(H BCR H^T) = variance de prédiction de h_r ;
- `det`        : D-optimalité, log det(BCR) (minimiser log det BCR = maximiser
                 det I, volume de l'ellipsoïde de confiance) ;
- `lambda_max` : E-optimalité, plus grande valeur propre de BCR (la minimiser =
                 maximiser lambda_min(I), précision dans la pire direction).
"""


def contribution_fisher(H: np.ndarray, h_r: np.ndarray, i: int) -> np.ndarray:
    """Contribution rang-1 du capteur `i` à l'information de Fisher.

    I(alpha) = sum_i h_i h_i^T / h_r[i]**2, donc la contribution du capteur i
    vaut h_i h_i^T / h_r[i]**2 (matrice P x P de rang 1).
    """
    h_i = H[i]
    return np.outer(h_i, h_i) / h_r[i] ** 2


def bcr_sans_capteur(H: np.ndarray, h_r: np.ndarray, i: int) -> np.ndarray:
    """BCR après retrait du capteur `i`, par la définition : I_{-i}^-1.

    I_{-i} = I - h_i h_i^T / h_r[i]**2 (retrait d'un seul terme rang-1), puis
    inversion directe (équivalent : sommer les contributions des M-1 capteurs
    restants, puis inverser). Reste définie positive tant que M - 1 >= P.
    """
    I_moins_i = fisher_information(H, h_r) - contribution_fisher(H, h_r, i)
    return inverse_robuste(I_moins_i)


def valeur_critere(H: np.ndarray, bcr: np.ndarray, critere: str) -> float:
    """Valeur scalaire du critère de précision associé à une BCR (à minimiser).

    - `"trace"`      : EQM sur alpha, trace(BCR) (éq. (14) du PDF) — A-optimalité ;
    - `"h_r"`        : variance de prédiction de la hauteur d'eau,
                       trace(H BCR H^T) = somme des Var_pred(h_r[j]) — I-optimalité ;
    - `"det"`        : log det(BCR) — D-optimalité (minimiser = maximiser det I,
                       i.e. minimiser le volume de l'ellipsoïde de confiance) ;
    - `"lambda_max"` : plus grande valeur propre de BCR — E-optimalité
                       (minimiser = maximiser lambda_min(I), pire direction).
    """
    if critere == "trace":
        return float(np.trace(bcr))
    if critere == "h_r":
        return float(np.trace(H @ bcr @ H.T))
    if critere == "det":
        signe, logdet = np.linalg.slogdet(bcr)
        return float(signe * logdet) if signe > 0 else float("inf")
    if critere == "lambda_max":
        return float(np.linalg.eigvalsh(bcr)[-1])
    raise ValueError(f"critère inconnu : {critere!r} (attendu : {CRITERES})")


@dataclass(frozen=True)
class ClassementCapteurs:
    """Résultat du classement des capteurs pour le retrait.

    Attributes:
        critere: critère utilisé (voir CRITERES : "trace", "h_r", "det", "lambda_max").
        capteurs: indices des capteurs triés du plus sûr à retirer (critère
            minimal) au plus critique (critère maximal).
        valeurs_sans: valeur du critère après retrait de chaque capteur,
            dans le même ordre que `capteurs`.
        valeur_avec: valeur du critère avec tous les capteurs (identique pour
            tous les capteurs, c'est la BCR complète).
        i_star: capteur recommandé = argmin_i de la valeur du critère sans i.
    """

    critere: str
    capteurs: np.ndarray
    valeurs_sans: np.ndarray
    valeur_avec: float
    i_star: int


def classement_capteurs(H: np.ndarray, h_r: np.ndarray, critere: str = "h_r") -> ClassementCapteurs:
    """Calcule BCR_{-i} pour chaque capteur et classe les capteurs à retirer.

    Le capteur retenu pour le retrait est celui dont le retrait dégrade le
    moins la précision théorique (critère minimal) : c'est le plus
    « redondant ». Un capteur critique (forte contribution à I) voit sa
    BCR_{-i} exploser : il est classé en dernier.
    """
    M = H.shape[0]
    bcr = cramer_rao_bound(H, h_r)
    v_avec = valeur_critere(H, bcr, critere)
    valeurs = np.array([valeur_critere(H, bcr_sans_capteur(H, h_r, i), critere) for i in range(M)])
    ordre = np.argsort(valeurs, kind="stable")  # croissant : le plus petit d'abord
    return ClassementCapteurs(
        critere=critere,
        capteurs=ordre,
        valeurs_sans=valeurs[ordre],
        valeur_avec=v_avec,
        i_star=int(ordre[0]),
    )


def retrait_glouton(
    H: np.ndarray, h_r: np.ndarray, k: int, critere: str = "h_r"
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Retrait glouton de `k` capteurs : on retire le meilleur candidat, on
    recalcule le classement sur les capteurs restants, et ainsi de suite.

    Exige M - k >= P (sinon I_{-i} n'est plus définie positive). Retourne
    (H_reste, h_r_reste, retires) où `retires` contient les indices des
    capteurs retirés **dans la matrice d'origine**, dans l'ordre du retrait.
    """
    M, P = H.shape
    if not 0 <= k <= M - P:
        raise ValueError(f"k={k} invalide : il faut M - k >= P, donc k <= {M - P} (M={M}, P={P})")
    restants = list(range(M))
    retires: list[int] = []
    for _ in range(k):
        H_c = H[restants]
        h_c = h_r[restants]
        i_local = classement_capteurs(H_c, h_c, critere=critere).i_star
        retires.append(restants[i_local])
        del restants[i_local]
    return H[restants], h_r[restants], retires


def courbe_bcr_exhaustive(
    H: np.ndarray, h_r: np.ndarray, critere: str = "h_r"
) -> list[tuple[int, float]]:
    """Critère minimal atteignable pour chaque nombre de capteurs restants.

    Pour chaque `m` de M jusqu'à P, évalue le critère pour **tous** les
    sous-ensembles de `m` capteurs (toutes les possibilités de retrait à
    chaque étape, et ainsi de suite) et retient le minimum : c'est la meilleure
    précision théorique atteignable en gardant `m` capteurs.

    Coût exponentiel : sum_m C(M, m) inversions P x P — à réserver aux M
    modestes (M <= ~16).

    Retourne une liste de couples (m, valeur_min) avec m décroissant de M à P.
    """
    M, P = H.shape
    if M < P:
        raise ValueError(f"M ({M}) doit être >= P ({P})")
    points: list[tuple[int, float]] = []
    for m in range(M, P - 1, -1):
        valeurs = []
        for ss in combinations(range(M), m):
            indices = list(ss)
            bcr_sub = cramer_rao_bound(H[indices], h_r[indices])  # BCR par la définition
            # critère évalué avec le H COMPLET : comparable entre sous-ensembles
            # de tailles différentes (variance de prédiction sur tous les capteurs)
            valeurs.append(valeur_critere(H, bcr_sub, critere))
        points.append((m, float(min(valeurs))))
    return points


def chemin_glouton(H: np.ndarray, h_r: np.ndarray, critere: str = "h_r") -> list[list[int]]:
    """Chemin du retrait glouton : sous-ensembles de capteurs restants à chaque étape.

    `chemin[k]` = indices (dans H d'origine) des capteurs restants après k
    retraits ; les tailles vont de M à P (décroissant). Le choix du capteur
    retiré à chaque étape est piloté par `h_r` (et `critere`).
    """
    M, P = H.shape
    restants = list(range(M))
    chemin = [list(restants)]
    while len(restants) > P:
        i_local = classement_capteurs(H[restants], h_r[restants], critere=critere).i_star
        del restants[i_local]
        chemin.append(list(restants))
    return chemin


def courbe_bcr_sur_chemin(
    H: np.ndarray, chemin: list[list[int]], h_r: np.ndarray, critere: str = "h_r"
) -> list[tuple[int, float]]:
    """Valeurs du critère BCR le long d'un chemin de retrait donné, pour un `h_r` donné.

    Permet de comparer plusieurs BCR (ex. alpha_reel vs alpha = 1/P) sur le
    MÊME sous-ensemble de capteurs à chaque étape. Le critère est évalué avec
    le H complet, comme dans `classement_capteurs`. Retourne une liste de
    couples (m, valeur) avec m décroissant de M à P.
    """
    return [(len(s), valeur_critere(H, cramer_rao_bound(H[s], h_r[s]), critere)) for s in chemin]


def courbe_bcr_gloutonne(
    H: np.ndarray, h_r: np.ndarray, critere: str = "h_r"
) -> list[tuple[int, float]]:
    """Valeurs du critère le long du chemin de retrait glouton.

    À chaque étape on retire le meilleur candidat (i*) sur les capteurs
    restants et on évalue le critère avec la BCR recalculée par la définition.
    Retourne une liste de couples (m, valeur) avec m décroissant de M à P.
    """
    return courbe_bcr_sur_chemin(H, chemin_glouton(H, h_r, critere), h_r, critere)
