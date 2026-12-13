"""Expériences possibles dès maintenant, sans même choisir d'estimateur.

La borne de Cramér-Rao ne dépend que du modèle (H, h_r), pas de l'estimateur :
on peut donc déjà l'étudier, par exemple en la moyennant sur plusieurs tirages
(Monte-Carlo) pour voir son comportement en fonction de `beta`, `P`, `M`...
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sdas.capteurs import CRITERES, classement_capteurs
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


@dataclass(frozen=True)
class MonteCarloClassement:
    """Moyenne du classement des capteurs sur plusieurs tirages Monte-Carlo.

    Attributes:
        critere: critère utilisé ("trace" ou "h_r").
        n_simulations: nombre de tirages moyennés.
        valeurs_moyennes: valeur moyenne du critère sans chaque capteur
            (indicée par capteur, 0..M-1) — le plus petit = à retirer.
        frequences_i_star: fréquence d'apparition de chaque capteur comme
            capteur recommandé i* sur les tirages.
        i_star: capteur recommandé en moyenne = argmin de `valeurs_moyennes`.
    """

    critere: str
    n_simulations: int
    valeurs_moyennes: np.ndarray
    frequences_i_star: np.ndarray
    i_star: int


def monte_carlo_classement_capteurs(
    config: SimulationConfig,
    n_simulations: int,
    critere: str = "h_r",
    seed: int | None = None,
) -> MonteCarloClassement:
    """Moyenne du classement des capteurs sur `n_simulations` tirages.

    H et h_r (donc la BCR) étant aléatoires, on moyenne le critère sans
    chaque capteur et on compte à quelle fréquence chaque capteur est le
    recommandé i*.

    `seed` est **optionnel** : None = comportement actuel (tirages nouveaux à
    chaque appel) ; une valeur fixée donne un résultat reproductible.
    """
    if n_simulations < 1:
        raise ValueError("n_simulations doit être >= 1")
    if critere not in CRITERES:
        raise ValueError(f"critère inconnu : {critere!r} (attendu : {CRITERES})")
    rng = np.random.default_rng(seed)
    M = config.M
    somme_valeurs = np.zeros(M)
    compte_etoile = np.zeros(M)
    for _ in range(n_simulations):
        data = simulate(config, rng=rng)
        cl = classement_capteurs(data.H, data.h_r, critere=critere)
        valeurs_par_capteur = np.empty(M)
        valeurs_par_capteur[cl.capteurs] = cl.valeurs_sans
        somme_valeurs += valeurs_par_capteur
        compte_etoile[cl.i_star] += 1.0
    valeurs_moy = somme_valeurs / n_simulations
    return MonteCarloClassement(
        critere=critere,
        n_simulations=n_simulations,
        valeurs_moyennes=valeurs_moy,
        frequences_i_star=compte_etoile / n_simulations,
        i_star=int(np.argmin(valeurs_moy)),
    )
