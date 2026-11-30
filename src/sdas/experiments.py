"""Expériences possibles dès maintenant, sans même choisir d'estimateur.

La borne de Cramér-Rao ne dépend que du modèle (H, h_r), pas de l'estimateur :
on peut donc déjà l'étudier, par exemple en la moyennant sur plusieurs tirages
(Monte-Carlo) pour voir son comportement en fonction de `beta`, `P`, `M`...
"""

from __future__ import annotations

import numpy as np

from sdas.config import SimulationConfig
from sdas.model import cramer_rao_bound
from sdas.simulation import simulate


def monte_carlo_crlb(config: SimulationConfig, n_simulations: int) -> np.ndarray:
    """Moyenne de la CRLB sur `n_simulations` tirages aléatoires (H, alpha_reel, h_r, x).

    Aucune graine n'est fixée : chaque appel produit de nouveaux tirages.
    Retourne la matrice moyenne E[CRLB], de taille P x P.
    """
    if n_simulations < 1:
        raise ValueError("n_simulations doit être >= 1")
    rng = np.random.default_rng()
    total = np.zeros((config.P, config.P))
    for _ in range(n_simulations):
        data = simulate(config, rng=rng)
        total += cramer_rao_bound(data.H, data.h_r)
    return total / n_simulations
