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


def cramer_rao_bound(H: np.ndarray, h_r: np.ndarray) -> np.ndarray:
    """Borne de Cramér-Rao : CRLB = I(alpha)^-1.

    Tout estimateur sans biais de alpha a une matrice de covariance >= CRLB
    (au sens de l'ordre des matrices symétriques). La borne ne dépend pas de
    l'estimateur, seulement du modèle (H, h_r).

    Remarque : CRLB classique, sans la contrainte du simplexe (alpha >= 0,
    somme = 1) ; pour un alpha_reel à l'intérieur du simplexe, elle reste
    valable localement. Une version contrainte pourra être ajoutée plus tard.
    """
    return np.linalg.inv(fisher_information(H, h_r))
