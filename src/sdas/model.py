"""Modèle linéaire X = H · alpha : borne de Cramér-Rao."""

from __future__ import annotations

import numpy as np


def cramer_rao_bound(H: np.ndarray, h_r: np.ndarray) -> np.ndarray:
    """Borne de Cramér-Rao sur la matrice de covariance de tout estimateur sans biais de alpha.

    Bruit : x[i] indépendants, x[i] ~ Exp(espérance h_r[i]) avec h_r = H · alpha.
    Information de Fisher : I(alpha) = H^T diag(1 / h_r[i]**2) H, d'où CRLB = I(alpha)^-1.

    Remarque : c'est la CRLB classique, sans la contrainte du simplexe
    (alpha >= 0, somme = 1). Une version contrainte pourra être ajoutée plus tard.
    """
    W = 1.0 / np.square(h_r)
    fisher = (H * W[:, np.newaxis]).T @ H
    return np.linalg.inv(fisher)
