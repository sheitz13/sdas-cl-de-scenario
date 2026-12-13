"""Modèle linéaire X = H · alpha : information de Fisher et borne de Cramér-Rao.

La borne de Cramér-Rao ne dépend que du modèle de vraisemblance (H, loi du bruit),
pas de l'estimateur : on peut donc la calculer avant même de choisir une méthode
d'estimation.
"""

from __future__ import annotations

import numpy as np


def fisher_information(H: np.ndarray, h_r: np.ndarray) -> np.ndarray:
    """Matrice d'information de Fisher I(alpha) du modèle, évaluée au vrai alpha.

    Bruit : x[i] indépendants, x[i] ~ Exp(espérance mu_i = (H·alpha)_i), avec mu = h_r.
    Log-vraisemblance : l(alpha) = sum_i ( -log mu_i - x_i / mu_i ), donc pour chaque i
    l'information sur mu_i vaut 1/mu_i^2 (car Var(x_i) = mu_i^2). Par la règle de la
    chaîne : I(alpha) = H^T diag(1 / h_r[i]**2) H.
    """
    W = 1.0 / np.square(h_r)
    return (H * W[:, np.newaxis]).T @ H


def inverse_robuste(A: np.ndarray) -> np.ndarray:
    """Inverse de la matrice symétrique A, calculée de façon robuste.

    On utilise `solve(A, Id)` plutôt que `inv(A)` (plus stable numériquement) ;
    si A est singulière (H mal conditionné, par ex. beta -> 0), on retombe
    sur le pseudo-inverse `pinv`.
    """
    try:
        return np.linalg.solve(A, np.eye(A.shape[0]))
    except np.linalg.LinAlgError:
        return np.linalg.pinv(A)


def cramer_rao_bound(H: np.ndarray, h_r: np.ndarray) -> np.ndarray:
    """Borne de Cramér-Rao : CRLB = I(alpha)^-1 (éq. (13) du PDF).

    Tout estimateur sans biais de alpha a une matrice de covariance >= CRLB
    (au sens de l'ordre de Löwner). La borne ne dépend pas de l'estimateur,
    seulement du modèle (H, h_r).

    Remarque : CRLB classique, sans la contrainte du simplexe (alpha >= 0,
    somme = 1) ; pour un alpha_reel à l'intérieur du simplexe, elle reste
    valable localement. Voir `cramer_rao_bound_contraint` pour la version
    contrainte.
    """
    return inverse_robuste(fisher_information(H, h_r))


def cramer_rao_bound_contraint(H: np.ndarray, h_r: np.ndarray) -> np.ndarray:
    """BCR sous la contrainte du simplexe 1^T alpha = 1 (éq. (15) du PDF).

    La contrainte d'égalité réduit les degrés de liberté de P à P-1 :

        BCR_cont = I^-1 - (I^-1 1 1^T I^-1) / (1^T I^-1 1)

    et l'EQM d'un estimateur sans biais respectant sum(alpha) = 1 vérifie
    EQM >= trace(BCR_cont) (éq. (16)). On a BCR_cont @ 1 = 0.
    """
    P = H.shape[1]
    I_inv = cramer_rao_bound(H, h_r)
    ones = np.ones(P)
    v = I_inv @ ones
    denom = float(ones @ v)
    return I_inv - np.outer(v, v) / denom
