"""Génération des données selon le protocole décrit dans probleme.md."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sdas.config import SimulationConfig

# Borne de sécurité : l'échelle d'une loi exponentielle doit être strictement positive.
_H_R_EPS = 1e-12


@dataclass(frozen=True)
class SimulationData:
    """Données générées pour une simulation.

    Attributes:
        config: paramètres utilisés pour la simulation.
        H: matrice M x P des scénarios de référence, H[i, j] = h[i, j].
        alpha_reel: vecteur de taille P, vrais coefficients de mélange (sur le simplexe).
        h_r: vecteur de taille M, état réel sans bruit, h_r = H @ alpha_reel.
        x: vecteur de taille M, mesures bruitées x[i] relevées par les capteurs.
    """

    config: SimulationConfig
    H: np.ndarray
    alpha_reel: np.ndarray
    h_r: np.ndarray
    x: np.ndarray


def sample_H(config: SimulationConfig, rng: np.random.Generator) -> np.ndarray:
    """Étape 1 — matrice H (M x P) des scénarios, éq. (1) du PDF.

    h[i, j] = h0[i] * U[i, j]**beta avec U ~ U[0, 1] (h0 = 1 partout par défaut).
    """
    U = rng.uniform(0.0, 1.0, size=(config.M, config.P))
    return config.h0[:, np.newaxis] * U**config.beta


def sample_alpha_reel(config: SimulationConfig, rng: np.random.Generator) -> np.ndarray:
    """Étape 2 — tire alpha_reel sur le simplexe {alpha >= 0, sum alpha = 1}.

    `modele = 1` : loi uniforme sur le simplexe, c'est-à-dire
    Dirichlet(dirichlet_alpha, ..., dirichlet_alpha).
    """
    if config.modele == 1:
        return rng.dirichlet(np.full(config.P, config.dirichlet_alpha))
    raise ValueError(f"modele={config.modele} : loi de alpha_reel non définie pour le moment")


def sample_x(h_r: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Étape 3 — mesures x[i] ~ exponentielle d'espérance h_r[i] (un tirage par capteur)."""
    return rng.exponential(scale=h_r)


def simulate(
    config: SimulationConfig,
    rng: np.random.Generator | None = None,
    alpha_reel: np.ndarray | None = None,
) -> SimulationData:
    """Lance une simulation complète et retourne les données générées.

    Si `rng` est fourni, il est utilisé ; sinon un nouveau générateur est créé
    depuis l'entropie du système. Aucune graine n'étant fixée, chaque appel
    produit de nouveaux tirages.

    `alpha_reel` : si fourni, il est utilisé tel quel (utile pour les
    statistiques Monte-Carlo de l'estimateur, où alpha_reel est fixé et seuls
    H et x varient) ; sinon il est tiré sur le simplexe (étape 2).
    """
    if rng is None:
        rng = np.random.default_rng()
    H = sample_H(config, rng)
    if alpha_reel is None:
        alpha_reel = sample_alpha_reel(config, rng)
    else:
        alpha_reel = np.asarray(alpha_reel, dtype=float)
    # État réel : combinaison convexe des scénarios de référence (h_r dans [0, 1]).
    h_r = np.clip(H @ alpha_reel, _H_R_EPS, None)
    x = sample_x(h_r, rng)
    return SimulationData(config=config, H=H, alpha_reel=alpha_reel, h_r=h_r, x=x)
